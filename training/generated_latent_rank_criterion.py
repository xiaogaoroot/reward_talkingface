from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class GeneratedLatentRankCriterionConfig:
    listwise_weight: float = 1.0
    pair_weight: float = 1.0
    teacher_reg_weight: float = 0.1
    teacher_temperature: float = 0.05
    pair_temperature: float = 0.10
    min_teacher_gap_for_pair: float = 0.001
    score_chunk_size: int = 2
    use_motion_scale: bool = True


class GeneratedLatentRankCriterion:
    """Rank captured HALLO2 inference latents by final-video identity score."""

    def __init__(self, cfg: GeneratedLatentRankCriterionConfig):
        self.cfg = cfg

    @staticmethod
    def _move_value(value, device):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, list):
            return [GeneratedLatentRankCriterion._move_value(item, device) for item in value]
        return value

    @classmethod
    def move_batch(cls, batch: dict, device) -> dict:
        return {key: cls._move_value(value, device) for key, value in batch.items()}

    @staticmethod
    def _repeat_tensor(value: torch.Tensor, repeat_count: int) -> torch.Tensor:
        return value.repeat_interleave(repeat_count, dim=0)

    @classmethod
    def _repeat_condition(cls, batch: dict, repeat_count: int) -> dict:
        return {
            "pixel_values_ref_img": cls._repeat_tensor(batch["pixel_values_ref_img"], repeat_count),
            "condition_face_emb": cls._repeat_tensor(batch["condition_face_emb"], repeat_count),
            "ref_face_emb": cls._repeat_tensor(batch["ref_face_emb"], repeat_count),
            "audio_tensor": cls._repeat_tensor(batch["audio_tensor"], repeat_count),
            "pixel_values_mask": cls._repeat_tensor(batch["pixel_values_mask"], repeat_count),
            "motion_scale": cls._repeat_tensor(batch["motion_scale"], repeat_count),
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

    @staticmethod
    def _motion_scale(condition: dict, enabled: bool):
        if not enabled:
            return None
        motion_scale = condition["motion_scale"]
        if motion_scale.ndim == 2:
            first = motion_scale[0]
            if not bool(torch.allclose(motion_scale, first.unsqueeze(0).expand_as(motion_scale))):
                raise ValueError("Generated latent training currently requires shared motion_scale per score chunk")
            motion_scale = first
        return [float(value) for value in motion_scale.detach().float().cpu().tolist()]

    def _score_flat_latents(
        self,
        model,
        latents_flat: torch.Tensor,
        timesteps_flat: torch.Tensor,
        batch: dict,
        candidate_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        repeated_condition = self._repeat_condition(batch, candidate_count)
        ref_features = model.ref_features(repeated_condition["ref_face_emb"])
        video_features = []
        chunk_size = max(1, int(self.cfg.score_chunk_size))
        for start in range(0, latents_flat.shape[0], chunk_size):
            end = min(latents_flat.shape[0], start + chunk_size)
            cond = self._slice_condition(repeated_condition, start, end)
            video_features.append(
                model.video_features(
                    latents_flat[start:end],
                    timesteps_flat[start:end],
                    cond["pixel_values_ref_img"],
                    cond["condition_face_emb"],
                    cond["audio_tensor"],
                    cond["pixel_values_mask"],
                    cond["pixel_values_full_mask"],
                    cond["pixel_values_face_mask"],
                    cond["pixel_values_lip_mask"],
                    motion_scale=self._motion_scale(cond, bool(self.cfg.use_motion_scale)),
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

    def _pair_loss_and_accuracy(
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
        pair_temperature = max(float(self.cfg.pair_temperature), 1.0e-6)
        weights = teacher_delta.clamp_min(0.0) * mask.float()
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
        latents = batch["generated_latents"]
        batch_size, candidate_count = latents.shape[:2]
        latents_flat = latents.reshape(batch_size * candidate_count, *latents.shape[2:])
        timesteps = batch["timestep"].to(device=latents.device, dtype=torch.long)
        timesteps_flat = timesteps.repeat_interleave(candidate_count)

        scores_flat, reward_cosine_flat, video_feature, ref_feature = self._score_flat_latents(
            model,
            latents_flat,
            timesteps_flat,
            batch,
            candidate_count,
        )
        scores = scores_flat.view(batch_size, candidate_count)
        reward_cosine = reward_cosine_flat.view(batch_size, candidate_count)
        teacher_scores = batch["teacher_scores"].to(device=scores.device, dtype=scores.dtype)

        listwise_loss = self._listwise_loss(scores, teacher_scores)
        pair_loss, pair_accuracy = self._pair_loss_and_accuracy(scores, teacher_scores)
        teacher_reg_loss = F.mse_loss(reward_cosine, teacher_scores)
        loss = (
            float(self.cfg.listwise_weight) * listwise_loss
            + float(self.cfg.pair_weight) * pair_loss
            + float(self.cfg.teacher_reg_weight) * teacher_reg_loss
        )

        top_reward = scores.argmax(dim=-1)
        top_teacher = teacher_scores.argmax(dim=-1)
        top1_teacher_match = (top_reward == top_teacher).float().mean()
        teacher_gap = teacher_scores.max(dim=-1).values - teacher_scores.min(dim=-1).values
        reward_gap = scores.max(dim=-1).values - scores.min(dim=-1).values

        metrics = {
            "loss": loss.detach(),
            "listwise_loss": listwise_loss.detach(),
            "pair_loss": pair_loss.detach(),
            "teacher_reg_loss": teacher_reg_loss.detach(),
            "pair_accuracy": pair_accuracy.detach(),
            "top1_teacher_match": top1_teacher_match.detach(),
            "reward_teacher_spearman": self._spearman(scores.detach(), teacher_scores.detach()).detach(),
            "score_mean": scores.detach().mean(),
            "score_std": scores.detach().std(unbiased=False),
            "teacher_score_mean": teacher_scores.detach().mean(),
            "teacher_gap_mean": teacher_gap.detach().mean(),
            "reward_gap_mean": reward_gap.detach().mean(),
            "timestep_mean": timesteps_flat.float().mean().detach(),
            "video_norm": video_feature.detach().norm(dim=-1).mean(),
            "ref_norm": ref_feature.detach().norm(dim=-1).mean(),
        }
        return loss, metrics

    def __call__(self, model, batch: dict) -> torch.Tensor:
        loss, _ = self.loss_and_metrics(model, batch)
        return loss
