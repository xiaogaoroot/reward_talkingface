from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class IdentityRewardV21CriterionConfig:
    noise_offset: float = 0.0
    listwise_weight: float = 1.0
    pair_soft_weight: float = 0.5
    teacher_reg_weight: float = 0.2
    noise_consistency_weight: float = 0.05
    teacher_temperature: float = 0.07
    pair_temperature: float = 0.10
    min_teacher_gap_for_pair: float = 0.05
    score_chunk_size: int = 2


class IdentityRewardV21Criterion:
    """Candidate-list identity reward objective for HALLO2 LRM v2.1."""

    def __init__(self, cfg: IdentityRewardV21CriterionConfig):
        self.cfg = cfg

    @staticmethod
    def _move_value(value, device):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, list):
            return [IdentityRewardV21Criterion._move_value(item, device) for item in value]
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

    def _encode_candidate_latents(self, model, pixel_values_vid_candidates: torch.Tensor) -> torch.Tensor:
        batch_size, candidate_count = pixel_values_vid_candidates.shape[:2]
        encoded = []
        for candidate_index in range(candidate_count):
            encoded.append(model.encode_video_to_latents(pixel_values_vid_candidates[:, candidate_index]))
        return torch.stack(encoded, dim=1).reshape(batch_size * candidate_count, *encoded[0].shape[1:])

    def _build_noisy_latents(
        self,
        model,
        batch: dict,
        *,
        build_second_noise: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        pixel_values = batch["pixel_values_vid_candidates"]
        batch_size, candidate_count = pixel_values.shape[:2]
        z0 = self._encode_candidate_latents(model, pixel_values)
        timesteps = batch["timestep"].to(device=z0.device, dtype=torch.long)
        timesteps_flat = timesteps.repeat_interleave(candidate_count)
        noise_a = self._build_noise(z0)
        zt_a = model.noise_scheduler.add_noise(z0, noise_a, timesteps_flat)
        zt_b = None
        if build_second_noise:
            noise_b = self._build_noise(z0)
            zt_b = model.noise_scheduler.add_noise(z0, noise_b, timesteps_flat)
        return zt_a, zt_b, timesteps_flat, batch_size, candidate_count

    @staticmethod
    def _repeat_tensor(value: torch.Tensor, repeat_count: int) -> torch.Tensor:
        return value.repeat_interleave(repeat_count, dim=0)

    @classmethod
    def _repeat_condition(cls, batch: dict, repeat_count: int) -> dict:
        return {
            "pixel_values_ref_img": cls._repeat_tensor(batch["pixel_values_ref_img"], repeat_count),
            "face_emb": cls._repeat_tensor(batch["face_emb"], repeat_count),
            "audio_tensor": cls._repeat_tensor(batch["audio_tensor"], repeat_count),
            "pixel_values_mask": cls._repeat_tensor(batch["pixel_values_mask"], repeat_count),
            "pixel_values_full_mask": [
                cls._repeat_tensor(mask, repeat_count) for mask in batch["pixel_values_full_mask"]
            ],
            "pixel_values_face_mask": [
                cls._repeat_tensor(mask, repeat_count) for mask in batch["pixel_values_face_mask"]
            ],
            "pixel_values_lip_mask": [
                cls._repeat_tensor(mask, repeat_count) for mask in batch["pixel_values_lip_mask"]
            ],
        }

    @staticmethod
    def _slice_condition(condition: dict, start: int, end: int) -> dict:
        sliced = {}
        for key, value in condition.items():
            if isinstance(value, list):
                sliced[key] = [item[start:end] for item in value]
            else:
                sliced[key] = value[start:end]
        return sliced

    def _score_flat_latents(
        self,
        model,
        noisy_latents: torch.Tensor,
        timesteps_flat: torch.Tensor,
        batch: dict,
        batch_size: int,
        candidate_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del batch_size
        flat_count = noisy_latents.shape[0]
        repeated_condition = self._repeat_condition(batch, candidate_count)
        ref_features = model.ref_features(repeated_condition["face_emb"])
        video_features = []
        chunk_size = max(1, int(self.cfg.score_chunk_size))
        for start in range(0, flat_count, chunk_size):
            end = min(flat_count, start + chunk_size)
            cond = self._slice_condition(repeated_condition, start, end)
            video_features.append(
                model.video_features(
                    noisy_latents[start:end],
                    timesteps_flat[start:end],
                    cond["pixel_values_ref_img"],
                    cond["face_emb"],
                    cond["audio_tensor"],
                    cond["pixel_values_mask"],
                    cond["pixel_values_full_mask"],
                    cond["pixel_values_face_mask"],
                    cond["pixel_values_lip_mask"],
                )
            )
        video_features_flat = torch.cat(video_features, dim=0)
        reward_cosine_flat = (video_features_flat * ref_features).sum(dim=-1)
        scores_flat = model.logit_scale.exp() * reward_cosine_flat
        return scores_flat, reward_cosine_flat, video_features_flat, ref_features

    @staticmethod
    def _zero(device: torch.device) -> torch.Tensor:
        return torch.zeros((), device=device)

    def _listwise_loss(self, scores: torch.Tensor, teacher_scores: torch.Tensor) -> torch.Tensor:
        temperature = max(float(self.cfg.teacher_temperature), 1.0e-6)
        target = F.softmax(teacher_scores / temperature, dim=-1).detach()
        student_log_probs = F.log_softmax(scores / temperature, dim=-1)
        return -(target * student_log_probs).sum(dim=-1).mean()

    def _pair_soft_loss_and_accuracy(
        self,
        scores: torch.Tensor,
        teacher_scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        teacher_delta = teacher_scores.unsqueeze(2) - teacher_scores.unsqueeze(1)
        score_delta = scores.unsqueeze(2) - scores.unsqueeze(1)
        mask = teacher_delta > float(self.cfg.min_teacher_gap_for_pair)
        if not bool(mask.any()):
            zero = self._zero(scores.device)
            return zero, zero
        weights = teacher_delta.clamp_min(0.0) * mask.float()
        pair_temperature = max(float(self.cfg.pair_temperature), 1.0e-6)
        losses = F.softplus(-score_delta / pair_temperature)
        loss = (losses * weights).sum() / weights.sum().clamp_min(1.0e-6)
        accuracy = (score_delta[mask] > 0).float().mean()
        return loss, accuracy

    @staticmethod
    def _spearman(scores: torch.Tensor, teacher_scores: torch.Tensor) -> torch.Tensor:
        score_rank = torch.argsort(torch.argsort(scores, dim=-1), dim=-1).float()
        teacher_rank = torch.argsort(torch.argsort(teacher_scores, dim=-1), dim=-1).float()
        score_rank = score_rank - score_rank.mean(dim=-1, keepdim=True)
        teacher_rank = teacher_rank - teacher_rank.mean(dim=-1, keepdim=True)
        denom = score_rank.norm(dim=-1) * teacher_rank.norm(dim=-1)
        corr = (score_rank * teacher_rank).sum(dim=-1) / denom.clamp_min(1.0e-6)
        return corr.mean()

    def loss_and_metrics(self, model, batch: dict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        batch = self.move_batch(batch, device)
        use_noise_consistency = float(self.cfg.noise_consistency_weight) > 0
        zt_a, zt_b, timesteps_flat, batch_size, candidate_count = self._build_noisy_latents(
            model,
            batch,
            build_second_noise=use_noise_consistency,
        )

        scores_flat, reward_cosine_flat, video_feature, ref_feature = self._score_flat_latents(
            model,
            zt_a,
            timesteps_flat,
            batch,
            batch_size,
            candidate_count,
        )
        scores = scores_flat.view(batch_size, candidate_count)
        reward_cosine = reward_cosine_flat.view(batch_size, candidate_count)
        teacher_scores = batch["teacher_scores"].to(device=scores.device, dtype=scores.dtype)
        candidate_is_positive = batch["candidate_is_positive"].to(device=scores.device).bool()

        listwise_loss = self._listwise_loss(scores, teacher_scores)
        pair_soft_loss, filtered_pair_accuracy = self._pair_soft_loss_and_accuracy(scores, teacher_scores)
        teacher_reg_loss = F.mse_loss(reward_cosine, teacher_scores)

        if use_noise_consistency:
            scores_b_flat, _, _, _ = self._score_flat_latents(
                model,
                zt_b,
                timesteps_flat,
                batch,
                batch_size,
                candidate_count,
            )
            scores_b = scores_b_flat.view(batch_size, candidate_count)
            noise_consistency_loss = F.mse_loss(scores_b, scores.detach())
            noise_consistency_abs = (scores_b.detach() - scores.detach()).abs().mean()
        else:
            noise_consistency_loss = self._zero(scores.device)
            noise_consistency_abs = self._zero(scores.device)

        loss = (
            float(self.cfg.listwise_weight) * listwise_loss
            + float(self.cfg.pair_soft_weight) * pair_soft_loss
            + float(self.cfg.teacher_reg_weight) * teacher_reg_loss
            + float(self.cfg.noise_consistency_weight) * noise_consistency_loss
        )

        top_indices = scores.argmax(dim=-1, keepdim=True)
        candidate_top1_positive = candidate_is_positive.gather(1, top_indices).float().mean()
        score_top1_teacher = teacher_scores.gather(1, top_indices).mean()
        teacher_top1_positive = candidate_is_positive.gather(
            1,
            teacher_scores.argmax(dim=-1, keepdim=True),
        ).float().mean()

        metrics = {
            "loss": loss.detach(),
            "listwise_loss": listwise_loss.detach(),
            "pair_soft_loss": pair_soft_loss.detach(),
            "teacher_reg_loss": teacher_reg_loss.detach(),
            "noise_consistency_loss": noise_consistency_loss.detach(),
            "candidate_top1_positive": candidate_top1_positive.detach(),
            "teacher_top1_positive": teacher_top1_positive.detach(),
            "filtered_pair_accuracy": filtered_pair_accuracy.detach(),
            "reward_teacher_spearman": self._spearman(scores.detach(), teacher_scores.detach()).detach(),
            "score_mean": scores.detach().mean(),
            "score_positive_mean": scores.detach()[candidate_is_positive].mean()
            if bool(candidate_is_positive.any())
            else self._zero(scores.device),
            "score_negative_mean": scores.detach()[~candidate_is_positive].mean()
            if bool((~candidate_is_positive).any())
            else self._zero(scores.device),
            "score_top1_teacher": score_top1_teacher.detach(),
            "teacher_score_mean": teacher_scores.detach().mean(),
            "noise_consistency_abs": noise_consistency_abs.detach(),
            "timestep_mean": timesteps_flat.float().mean().detach(),
            "video_norm": video_feature.detach().norm(dim=-1).mean(),
            "ref_norm": ref_feature.detach().norm(dim=-1).mean(),
        }
        return loss, metrics

    def __call__(self, model, batch: dict) -> torch.Tensor:
        loss, _ = self.loss_and_metrics(model, batch)
        return loss
