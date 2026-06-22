from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SyncRewardV1CriterionConfig:
    noise_offset: float = 0.0
    offset_ce_weight: float = 1.0
    pair_rank_weight: float = 0.5
    noise_consistency_weight: float = 0.05
    pair_temperature: float = 0.10


class SyncRewardV1Criterion:
    """Multi-offset classification objective for HALLO2 sync reward v1."""

    def __init__(self, cfg: SyncRewardV1CriterionConfig):
        self.cfg = cfg

    @staticmethod
    def _move_value(value, device):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, list):
            return [SyncRewardV1Criterion._move_value(item, device) for item in value]
        return value

    @classmethod
    def move_batch(cls, batch: dict, device) -> dict:
        return {key: cls._move_value(value, device) for key, value in batch.items()}

    def _build_noise(self, z0: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(z0)
        if float(self.cfg.noise_offset) > 0:
            noise = noise + float(self.cfg.noise_offset) * torch.randn(
                z0.shape[0],
                z0.shape[1],
                1,
                1,
                1,
                device=z0.device,
                dtype=z0.dtype,
            )
        return noise

    def _build_noisy_latents(self, model, batch: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z0 = model.encode_video_to_latents(batch["pixel_values_vid"])
        timesteps = batch["timestep"].to(device=z0.device, dtype=torch.long)
        zt_a = model.noise_scheduler.add_noise(z0, self._build_noise(z0), timesteps)
        zt_b = model.noise_scheduler.add_noise(z0, self._build_noise(z0), timesteps)
        return zt_a, zt_b, timesteps

    @staticmethod
    def _score_offsets(model, noisy_latents: torch.Tensor, timesteps: torch.Tensor, batch: dict) -> torch.Tensor:
        if hasattr(model, "scores_for_audio_offsets"):
            return model.scores_for_audio_offsets(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                pixel_values_ref_img=batch["pixel_values_ref_img"],
                face_emb=batch["face_emb"],
                audio_tensor_offsets=batch["audio_tensor_offsets"],
                target_offset_index=batch["target_offset_index"],
                pixel_values_mask=batch["pixel_values_mask"],
                pixel_values_full_mask=batch["pixel_values_full_mask"],
                pixel_values_face_mask=batch["pixel_values_face_mask"],
                pixel_values_lip_mask=batch["pixel_values_lip_mask"],
                enable_grad=False,
            )
        scores = []
        for offset_index in range(batch["audio_tensor_offsets"].shape[1]):
            scores.append(
                model.score(
                    noisy_latents=noisy_latents,
                    timesteps=timesteps,
                    pixel_values_ref_img=batch["pixel_values_ref_img"],
                    face_emb=batch["face_emb"],
                    audio_tensor=batch["audio_tensor_offsets"][:, offset_index],
                    pixel_values_mask=batch["pixel_values_mask"],
                    pixel_values_full_mask=batch["pixel_values_full_mask"],
                    pixel_values_face_mask=batch["pixel_values_face_mask"],
                    pixel_values_lip_mask=batch["pixel_values_lip_mask"],
                )
            )
        return torch.stack(scores, dim=-1)

    def _pair_rank_loss_and_accuracy(
        self,
        scores: torch.Tensor,
        target_offset_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = scores.gather(1, target_offset_index[:, None])
        negative_mask = torch.ones_like(scores, dtype=torch.bool)
        negative_mask.scatter_(1, target_offset_index[:, None], False)
        negatives = scores[negative_mask].view(scores.shape[0], scores.shape[1] - 1)
        temperature = max(float(self.cfg.pair_temperature), 1.0e-6)
        margins = pos - negatives
        loss = F.softplus(-margins / temperature).mean()
        accuracy = (margins > 0).float().mean()
        best_negative = negatives.max(dim=-1).values
        return loss, accuracy, (pos.squeeze(1) - best_negative)

    @staticmethod
    def _offset_abs_error(scores: torch.Tensor, offsets: torch.Tensor, target_offset_index: torch.Tensor) -> torch.Tensor:
        pred_index = scores.argmax(dim=-1)
        pred_offset = offsets.gather(1, pred_index[:, None]).squeeze(1).float()
        target_offset = offsets.gather(1, target_offset_index[:, None]).squeeze(1).float()
        return (pred_offset - target_offset).abs().mean()

    def loss_and_metrics(self, model, batch: dict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        batch = self.move_batch(batch, device)
        zt_a, zt_b, timesteps = self._build_noisy_latents(model, batch)

        scores = self._score_offsets(model, zt_a, timesteps, batch)
        target = batch["target_offset_index"].to(device=scores.device, dtype=torch.long)

        offset_ce_loss = F.cross_entropy(scores, target)
        pair_rank_loss, pair_rank_accuracy, margin_pos_best_neg = self._pair_rank_loss_and_accuracy(scores, target)

        scores_b = self._score_offsets(model, zt_b, timesteps, batch)
        pos_scores = scores.gather(1, target[:, None]).squeeze(1)
        pos_scores_b = scores_b.gather(1, target[:, None]).squeeze(1)
        noise_consistency_loss = F.mse_loss(pos_scores_b, pos_scores.detach())

        loss = (
            float(self.cfg.offset_ce_weight) * offset_ce_loss
            + float(self.cfg.pair_rank_weight) * pair_rank_loss
            + float(self.cfg.noise_consistency_weight) * noise_consistency_loss
        )

        pred_index = scores.argmax(dim=-1)
        offsets = batch["offsets"].to(device=scores.device)
        metrics = {
            "loss": loss.detach(),
            "offset_ce_loss": offset_ce_loss.detach(),
            "pair_rank_loss": pair_rank_loss.detach(),
            "noise_consistency_loss": noise_consistency_loss.detach(),
            "offset_top1_accuracy": (pred_index == target).float().mean().detach(),
            "offset_abs_error_mean": self._offset_abs_error(scores.detach(), offsets, target).detach(),
            "pair_rank_accuracy": pair_rank_accuracy.detach(),
            "margin_pos_best_neg_mean": margin_pos_best_neg.detach().mean(),
            "score_aligned_mean": pos_scores.detach().mean(),
            "score_nonzero_mean": scores.detach()[offsets != 0].mean(),
            "noise_consistency_abs": (pos_scores_b.detach() - pos_scores.detach()).abs().mean(),
            "timestep_mean": timesteps.float().mean().detach(),
            "offset_count": torch.tensor(float(scores.shape[1]), device=scores.device),
        }
        return loss, metrics

    def __call__(self, model, batch: dict) -> torch.Tensor:
        loss, _ = self.loss_and_metrics(model, batch)
        return loss
