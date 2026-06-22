from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class PairwiseRewardCriterionConfig:
    noise_offset: float = 0.0


class PairwiseRewardCriterion:
    """Pairwise loss for same-condition positive/negative HALLO2 latents."""

    def __init__(self, cfg: PairwiseRewardCriterionConfig):
        self.cfg = cfg

    @staticmethod
    def _move_value(value, device):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, list):
            return [PairwiseRewardCriterion._move_value(item, device) for item in value]
        return value

    @classmethod
    def move_batch(cls, batch: dict, device) -> dict:
        return {key: cls._move_value(value, device) for key, value in batch.items()}

    def _build_noisy_latents(self, model, batch: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z0_pos = model.encode_video_to_latents(batch["pixel_values_vid_pos"])
        z0_neg = model.encode_video_to_latents(batch["pixel_values_vid_neg"])
        timesteps = batch["timestep"].to(device=z0_pos.device, dtype=torch.long)
        noise_pos = torch.randn_like(z0_pos)
        noise_neg = torch.randn_like(z0_neg)
        if float(self.cfg.noise_offset) > 0:
            noise_pos = noise_pos + float(self.cfg.noise_offset) * torch.randn(
                z0_pos.shape[0],
                z0_pos.shape[1],
                1,
                1,
                1,
                device=z0_pos.device,
                dtype=z0_pos.dtype,
            )
            noise_neg = noise_neg + float(self.cfg.noise_offset) * torch.randn(
                z0_neg.shape[0],
                z0_neg.shape[1],
                1,
                1,
                1,
                device=z0_neg.device,
                dtype=z0_neg.dtype,
            )
        zt_pos = model.noise_scheduler.add_noise(z0_pos, noise_pos, timesteps)
        zt_neg = model.noise_scheduler.add_noise(z0_neg, noise_neg, timesteps)
        return zt_pos, zt_neg, timesteps

    def loss_and_metrics(self, model, batch: dict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        batch = self.move_batch(batch, device)
        zt_pos, zt_neg, timesteps = self._build_noisy_latents(model, batch)
        score_pos, score_neg, video_pos, video_neg, ref_feature = model.forward_pair(
            noisy_latents_pos=zt_pos,
            noisy_latents_neg=zt_neg,
            timesteps=timesteps,
            pixel_values_ref_img=batch["pixel_values_ref_img"],
            face_emb=batch["face_emb"],
            audio_tensor=batch["audio_tensor"],
            pixel_values_mask=batch["pixel_values_mask"],
            pixel_values_full_mask=batch["pixel_values_full_mask"],
            pixel_values_face_mask=batch["pixel_values_face_mask"],
            pixel_values_lip_mask=batch["pixel_values_lip_mask"],
            return_features=True,
        )
        margin = score_pos - score_neg
        loss = F.softplus(-margin).mean()
        metrics = {
            "loss": loss.detach(),
            "pair_accuracy": (margin > 0).float().mean().detach(),
            "score_pos_mean": score_pos.detach().mean(),
            "score_neg_mean": score_neg.detach().mean(),
            "margin_mean": margin.detach().mean(),
            "timestep_mean": timesteps.float().mean().detach(),
            "video_pos_norm": video_pos.detach().norm(dim=-1).mean(),
            "video_neg_norm": video_neg.detach().norm(dim=-1).mean(),
            "ref_norm": ref_feature.detach().norm(dim=-1).mean(),
        }
        return loss, metrics

    def __call__(self, model, batch: dict) -> torch.Tensor:
        loss, _ = self.loss_and_metrics(model, batch)
        return loss
