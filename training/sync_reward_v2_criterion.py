from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SyncRewardV2CriterionConfig:
    noise_offset: float = 0.0
    pair_weight: float = 1.0
    noise_consistency_weight: float = 0.05
    pair_temperature: float = 0.1


class SyncRewardV2Criterion:
    """Bradley-Terry objective for aligned audio over one shifted negative."""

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

    def _pair_loss(self, margin: torch.Tensor) -> torch.Tensor:
        temperature = max(float(self.cfg.pair_temperature), 1.0e-6)
        return F.softplus(-margin / temperature).mean()

    @staticmethod
    def _offset_bucket_metrics(
        metrics: Dict[str, torch.Tensor],
        negative_offset: torch.Tensor,
        correct: torch.Tensor,
    ) -> None:
        abs_offset = negative_offset.abs()
        for name, selected in (
            ("near_offset", abs_offset <= 4),
            ("far_offset", abs_offset >= 6),
        ):
            count = selected.float().sum()
            metrics[f"{name}_count"] = count.detach()
            metrics[f"{name}_accuracy_sum"] = (
                correct[selected].float().sum().detach()
                if selected.any()
                else count.detach()
            )

    @staticmethod
    def _timestep_bucket_metrics(
        metrics: Dict[str, torch.Tensor],
        timesteps: torch.Tensor,
        correct: torch.Tensor,
        margin: torch.Tensor,
    ) -> None:
        for name, low, high in (
            ("t1_20", 1, 20),
            ("t21_80", 21, 80),
            ("t81_200", 81, 200),
        ):
            selected = (timesteps >= low) & (timesteps <= high)
            count = selected.float().sum()
            metrics[f"{name}_count"] = count.detach()
            metrics[f"{name}_accuracy_sum"] = (
                correct[selected].float().sum().detach()
                if selected.any()
                else count.detach()
            )
            metrics[f"{name}_margin_sum"] = (
                margin[selected].float().sum().detach()
                if selected.any()
                else count.detach()
            )

    def _build_outputs(self, model, batch: dict):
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
        return timesteps, output_a, output_b

    def loss_and_metrics(self, model, batch: dict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = model.device if hasattr(model, "device") else next(model.parameters()).device
        batch = self.move_batch(batch, device)
        timesteps, output_a, output_b = self._build_outputs(model, batch)

        margin = output_a["margin"]
        margin_b = output_b["margin"]
        pair_loss = self._pair_loss(margin)
        noise_consistency_loss = F.smooth_l1_loss(margin_b, margin.detach())
        loss = (
            float(self.cfg.pair_weight) * pair_loss
            + float(self.cfg.noise_consistency_weight) * noise_consistency_loss
        )

        correct = margin > 0
        negative_offset = batch["negative_offset"].to(device=margin.device)
        metrics = {
            "loss": loss.detach(),
            "pair_loss": pair_loss.detach(),
            "noise_consistency_loss": noise_consistency_loss.detach(),
            "pair_accuracy": correct.float().mean().detach(),
            "margin_mean": margin.detach().mean(),
            "margin_abs_mean": margin.detach().abs().mean(),
            "score_pos_mean": output_a["score_pos"].detach().mean(),
            "score_neg_mean": output_a["score_neg"].detach().mean(),
            "noise_margin_abs": (margin_b.detach() - margin.detach()).abs().mean(),
            "negative_offset_abs_mean": negative_offset.abs().float().mean().detach(),
            "valid_pair_count_pos": output_a["valid_pair_count_pos"].float().mean().detach(),
            "valid_pair_count_neg": output_a["valid_pair_count_neg"].float().mean().detach(),
            "timestep_mean": timesteps.float().mean().detach(),
        }
        self._offset_bucket_metrics(metrics, negative_offset, correct)
        self._timestep_bucket_metrics(metrics, timesteps, correct, margin.detach())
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
            noisy_latents=model.noise_scheduler.add_noise(static_z0, noise, timesteps),
            timesteps=timesteps,
            batch=batch,
        )
        shuffled_z0 = z0.flip(dims=(2,))
        shuffled = model.forward_batch(
            noisy_latents=model.noise_scheduler.add_noise(shuffled_z0, noise, timesteps),
            timesteps=timesteps,
            batch=batch,
        )
        return {
            "control_normal_score_pos": normal["score_pos"].mean(),
            "control_static_score_pos": static["score_pos"].mean(),
            "control_shuffle_score_pos": shuffled["score_pos"].mean(),
            "control_normal_margin": normal["margin"].mean(),
            "control_static_margin": static["margin"].mean(),
            "control_shuffle_margin": shuffled["margin"].mean(),
            "control_normal_minus_static": (
                normal["score_pos"] - static["score_pos"]
            ).mean(),
            "control_normal_minus_shuffle": (
                normal["score_pos"] - shuffled["score_pos"]
            ).mean(),
        }

    def __call__(self, model, batch: dict) -> torch.Tensor:
        loss, _ = self.loss_and_metrics(model, batch)
        return loss
