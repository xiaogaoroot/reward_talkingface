from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SyncRewardV2CriterionConfig:
    noise_offset: float = 0.0
    soft_offset_weight: float = 1.0
    hard_negative_weight: float = 1.0
    local_contrastive_weight: float = 0.5
    noise_distribution_weight: float = 0.2
    noise_visual_weight: float = 0.1
    offset_temperature: float = 0.1
    offset_target_sigma: float = 2.0
    local_temperature: float = 0.07
    hard_negative_margin: float = 0.05


class SyncRewardV2Criterion:
    def __init__(self, cfg: SyncRewardV2CriterionConfig):
        self.cfg = cfg

    @staticmethod
    def _move_value(value, device):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, list):
            return [SyncRewardV2Criterion._move_value(item, device) for item in value]
        return value

    @classmethod
    def move_batch(cls, batch: dict, device) -> dict:
        return {key: cls._move_value(value, device) for key, value in batch.items()}

    def _noise(self, z0: torch.Tensor) -> torch.Tensor:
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

    @staticmethod
    def _masked_log_softmax(
        logits: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        return F.log_softmax(logits.masked_fill(~valid_mask, -1.0e4), dim=-1)

    def _soft_offset_loss(
        self,
        curves: torch.Tensor,
        valid_mask: torch.Tensor,
        offsets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        temperature = max(float(self.cfg.offset_temperature), 1.0e-6)
        sigma = max(float(self.cfg.offset_target_sigma), 1.0e-6)
        target = torch.exp(-offsets.float().square() / (2.0 * sigma * sigma))
        target = target * valid_mask.to(target.dtype)
        target = target / target.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        log_probs = self._masked_log_softmax(curves / temperature, valid_mask)
        return -(target * log_probs).sum(dim=-1).mean(), log_probs

    def _local_contrastive_loss(
        self,
        local_similarity: torch.Tensor,
        audio_valid_mask: torch.Tensor,
        video_valid_mask: torch.Tensor,
        max_abs_offset: int,
    ) -> torch.Tensor:
        temperature = max(float(self.cfg.local_temperature), 1.0e-6)
        batch_size, frames, _ = local_similarity.shape
        losses = []
        for batch_index in range(batch_size):
            valid_video = video_valid_mask[batch_index].bool()
            valid_audio = audio_valid_mask[batch_index].bool()
            target_audio = (
                max_abs_offset
                + torch.arange(frames, device=local_similarity.device)
            )
            valid_rows = valid_video & valid_audio[target_audio]
            if valid_rows.any():
                logits = (
                    local_similarity[batch_index, valid_rows] / temperature
                ).masked_fill(~valid_audio.unsqueeze(0), -1.0e4)
                losses.append(F.cross_entropy(logits, target_audio[valid_rows]))

            aligned_audio = local_similarity[
                batch_index, :, max_abs_offset : max_abs_offset + frames
            ].transpose(0, 1)
            valid_aligned_audio = valid_audio[
                max_abs_offset : max_abs_offset + frames
            ]
            valid_audio_rows = valid_aligned_audio & valid_video
            if valid_audio_rows.any():
                logits = (
                    aligned_audio[valid_audio_rows] / temperature
                ).masked_fill(~valid_video.unsqueeze(0), -1.0e4)
                targets = torch.arange(
                    frames, device=local_similarity.device
                )[valid_audio_rows]
                losses.append(F.cross_entropy(logits, targets))
        if not losses:
            return local_similarity.sum() * 0.0
        return torch.stack(losses).mean()

    def _js_divergence(
        self,
        curves_a: torch.Tensor,
        curves_b: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        temperature = max(float(self.cfg.offset_temperature), 1.0e-6)
        log_a = self._masked_log_softmax(curves_a / temperature, valid_mask)
        log_b = self._masked_log_softmax(curves_b / temperature, valid_mask)
        prob_a = log_a.exp()
        prob_b = log_b.exp()
        mixture = 0.5 * (prob_a + prob_b)
        log_mixture = mixture.clamp_min(1.0e-8).log()
        js = 0.5 * (
            (prob_a * (log_a - log_mixture)).sum(dim=-1)
            + (prob_b * (log_b - log_mixture)).sum(dim=-1)
        )
        return js.mean()

    @staticmethod
    def _pair_metrics(
        curves: torch.Tensor,
        valid_mask: torch.Tensor,
        target: torch.Tensor,
    ):
        positive = curves.gather(1, target[:, None])
        negative_mask = valid_mask.clone()
        negative_mask.scatter_(1, target[:, None], False)
        negatives = curves.masked_fill(~negative_mask, float("-inf"))
        best_negative = negatives.max(dim=-1).values
        margins = positive - negatives
        valid_margins = margins[negative_mask]
        return (
            (valid_margins > 0).float().mean(),
            positive.squeeze(1) - best_negative,
        )

    @staticmethod
    def _offset_error(
        curves: torch.Tensor,
        valid_mask: torch.Tensor,
        offsets: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        prediction = curves.masked_fill(~valid_mask, float("-inf")).argmax(dim=-1)
        predicted_offset = offsets.gather(1, prediction[:, None]).squeeze(1)
        target_offset = offsets.gather(1, target[:, None]).squeeze(1)
        return (predicted_offset - target_offset).abs().float().mean()

    @staticmethod
    def _bucket_metrics(
        metrics: Dict[str, torch.Tensor],
        timesteps: torch.Tensor,
        correct: torch.Tensor,
        offset_error: torch.Tensor,
    ) -> None:
        for name, low, high in (
            ("t1_20", 1, 20),
            ("t21_80", 21, 80),
            ("t81_200", 81, 200),
        ):
            selected = (timesteps >= low) & (timesteps <= high)
            count = selected.float().sum()
            metrics[f"{name}_count"] = count.detach()
            metrics[f"{name}_top1_sum"] = (
                correct[selected].float().sum().detach()
                if selected.any()
                else count.detach()
            )
            metrics[f"{name}_offset_error_sum"] = (
                offset_error[selected].float().sum().detach()
                if selected.any()
                else count.detach()
            )

    def loss_and_metrics(self, model, batch: dict):
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        batch = self.move_batch(batch, device)
        z0 = model.encode_video_to_latents(batch["pixel_values_vid"])
        timesteps = batch["timestep"].to(device=z0.device, dtype=torch.long)
        zt_a = model.noise_scheduler.add_noise(z0, self._noise(z0), timesteps)
        zt_b = model.noise_scheduler.add_noise(z0, self._noise(z0), timesteps)

        output_a = model.forward_batch(
            noisy_latents=zt_a, timesteps=timesteps, batch=batch
        )
        output_b = model.forward_batch(
            noisy_latents=zt_b, timesteps=timesteps, batch=batch
        )
        curves_a = output_a["correlation_curve"]
        curves_b = output_b["correlation_curve"]
        valid_mask = output_a["valid_offset_mask"] & output_b["valid_offset_mask"]
        offsets = batch["offsets"].to(curves_a.device)
        target = batch["target_offset_index"].to(curves_a.device, dtype=torch.long)

        soft_offset_loss, _ = self._soft_offset_loss(
            curves_a, valid_mask, offsets
        )
        hard_negative_loss = F.relu(
            float(self.cfg.hard_negative_margin) - output_a["reward"]
        ).mean()
        local_contrastive_loss = self._local_contrastive_loss(
            output_a["local_similarity"],
            batch["audio_valid_mask"],
            batch["video_valid_mask"],
            model.max_abs_offset,
        )
        noise_distribution_loss = self._js_divergence(
            curves_a, curves_b, valid_mask
        )
        visual_similarity = (
            output_a["visual_feature"] * output_b["visual_feature"]
        ).sum(dim=-1)
        video_mask = batch["video_valid_mask"].to(visual_similarity.dtype)
        noise_visual_loss = (
            (1.0 - visual_similarity) * video_mask
        ).sum() / video_mask.sum().clamp_min(1.0)

        loss = (
            float(self.cfg.soft_offset_weight) * soft_offset_loss
            + float(self.cfg.hard_negative_weight) * hard_negative_loss
            + float(self.cfg.local_contrastive_weight) * local_contrastive_loss
            + float(self.cfg.noise_distribution_weight) * noise_distribution_loss
            + float(self.cfg.noise_visual_weight) * noise_visual_loss
        )

        prediction = curves_a.masked_fill(
            ~valid_mask, float("-inf")
        ).argmax(dim=-1)
        correct = prediction == target
        predicted_offset = offsets.gather(1, prediction[:, None]).squeeze(1)
        target_offset = offsets.gather(1, target[:, None]).squeeze(1)
        per_sample_error = (predicted_offset - target_offset).abs().float()
        pair_accuracy, best_margin = self._pair_metrics(
            curves_a, valid_mask, target
        )
        noise_prediction = curves_b.masked_fill(
            ~valid_mask, float("-inf")
        ).argmax(dim=-1)

        metrics = {
            "loss": loss.detach(),
            "soft_offset_loss": soft_offset_loss.detach(),
            "hard_negative_loss": hard_negative_loss.detach(),
            "local_contrastive_loss": local_contrastive_loss.detach(),
            "noise_distribution_js": noise_distribution_loss.detach(),
            "noise_visual_loss": noise_visual_loss.detach(),
            "offset_top1_accuracy": correct.float().mean().detach(),
            "offset_abs_error_mean": per_sample_error.mean().detach(),
            "pair_rank_accuracy": pair_accuracy.detach(),
            "margin_pos_best_neg_mean": best_margin.mean().detach(),
            "relative_reward_mean": output_a["reward"].mean().detach(),
            "noise_top1_agreement": (
                prediction == noise_prediction
            ).float().mean().detach(),
            "aligned_correlation_mean": curves_a.gather(
                1, target[:, None]
            ).mean().detach(),
            "valid_offset_count": valid_mask.float().sum(dim=-1).mean().detach(),
            "timestep_mean": timesteps.float().mean().detach(),
        }
        self._bucket_metrics(
            metrics, timesteps, correct, per_sample_error
        )
        return loss, metrics

    @torch.no_grad()
    def control_metrics(self, model, batch: dict) -> Dict[str, torch.Tensor]:
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        batch = self.move_batch(batch, device)
        z0 = model.encode_video_to_latents(batch["pixel_values_vid"])
        timesteps = batch["timestep"].to(device=z0.device, dtype=torch.long)
        noise = self._noise(z0)

        normal = model.forward_batch(
            noisy_latents=model.noise_scheduler.add_noise(z0, noise, timesteps),
            timesteps=timesteps,
            batch=batch,
        )
        static_z0 = z0[:, :, :1].expand_as(z0)
        static = model.forward_batch(
            noisy_latents=model.noise_scheduler.add_noise(
                static_z0, noise, timesteps
            ),
            timesteps=timesteps,
            batch=batch,
        )
        shuffled_z0 = z0.flip(dims=(2,))
        shuffled = model.forward_batch(
            noisy_latents=model.noise_scheduler.add_noise(
                shuffled_z0, noise, timesteps
            ),
            timesteps=timesteps,
            batch=batch,
        )
        return {
            "control_normal_reward": normal["reward"].mean(),
            "control_static_reward": static["reward"].mean(),
            "control_shuffle_reward": shuffled["reward"].mean(),
            "control_normal_minus_static": (
                normal["reward"] - static["reward"]
            ).mean(),
            "control_normal_minus_shuffle": (
                normal["reward"] - shuffled["reward"]
            ).mean(),
        }

    def __call__(self, model, batch: dict) -> torch.Tensor:
        loss, _ = self.loss_and_metrics(model, batch)
        return loss
