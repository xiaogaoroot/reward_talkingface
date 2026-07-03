from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange

from .pairwise_criterion import PairwiseRewardCriterion


@dataclass
class GradientAlignedPairwiseRewardCriterionConfig:
    noise_offset: float = 0.0
    bt_weight: float = 1.0
    grad_direction_weight: float = 0.2
    noise_consistency_weight: float = 0.0
    grad_direction_tau: float = 0.05
    grad_direction_eps_rms: float = 0.01
    teacher_model_path: str = "hallo2/pretrained_models/face_analysis/models/glintr100.onnx"
    teacher_input_size: int = 112
    teacher_crop_ratio: float = 0.75
    teacher_num_frames: int = 1


class GradientAlignedPairwiseRewardCriterion(PairwiseRewardCriterion):
    """Pairwise BT loss plus a teacher-direction preference loss.

    The teacher direction is computed with a frozen differentiable glintr100
    model converted from the same InsightFace ONNX weights used for dataset
    face embeddings. Reward is then trained to score z_plus higher than
    z_minus along that teacher-improving local latent direction.
    """

    def __init__(self, cfg: GradientAlignedPairwiseRewardCriterionConfig):
        super().__init__(cfg)
        self.cfg = cfg
        self._teacher = None

    def _teacher_model(self, device: torch.device):
        if self._teacher is not None:
            return self._teacher
        try:
            from onnx2torch import convert
        except ImportError as exc:
            raise ImportError(
                "Gradient-aligned reward training requires onnx2torch in the active environment"
            ) from exc

        path = Path(self.cfg.teacher_model_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            raise FileNotFoundError(f"teacher_model_path does not exist: {path}")
        teacher = convert(str(path)).eval().to(device=device, dtype=torch.float32)
        teacher.requires_grad_(False)
        self._teacher = teacher
        return teacher

    @staticmethod
    def _rms_normalize(value: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
        dims = tuple(range(1, value.ndim))
        rms = value.float().pow(2).mean(dim=dims, keepdim=True).sqrt()
        return value / rms.clamp_min(eps).to(dtype=value.dtype)

    def _selected_frame_indices(self, frames: int, device: torch.device) -> torch.Tensor:
        count = max(1, min(int(self.cfg.teacher_num_frames), frames))
        if count == 1:
            indices = [frames // 2]
        else:
            indices = torch.linspace(0, frames - 1, count).round().long().tolist()
        return torch.tensor(indices, device=device, dtype=torch.long)

    def _decode_proxy_images(
        self,
        model,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        batch, _, frames, _, _ = noisy_latents.shape
        indices = self._selected_frame_indices(frames, noisy_latents.device)
        selected_count = int(indices.numel())

        alphas = model.noise_scheduler.alphas_cumprod.to(
            device=noisy_latents.device,
            dtype=noisy_latents.dtype,
        )
        sqrt_alpha = alphas[timesteps.to(noisy_latents.device)].sqrt().view(batch, 1, 1, 1, 1)
        z0_proxy = noisy_latents / sqrt_alpha.clamp_min(1.0e-6)
        z0_proxy = z0_proxy.index_select(2, indices)
        flat = rearrange(z0_proxy, "b c f h w -> (b f) c h w")

        vae_dtype = next(model.vae.parameters()).dtype
        flat = flat.to(device=next(model.vae.parameters()).device, dtype=vae_dtype)
        decoded = model.vae.decode(flat / 0.18215).sample
        return decoded.float(), selected_count

    def _teacher_preprocess(self, images: torch.Tensor) -> torch.Tensor:
        # VAE decode returns RGB images in roughly [-1, 1]. InsightFace ONNX
        # recognition expects BGR with mean/std 127.5, so normalized BGR is enough.
        size = int(self.cfg.teacher_input_size)
        crop_ratio = float(self.cfg.teacher_crop_ratio)
        if not 0.0 < crop_ratio <= 1.0:
            raise ValueError("teacher_crop_ratio must be in (0, 1]")
        _, _, height, width = images.shape
        crop_h = max(1, int(round(height * crop_ratio)))
        crop_w = max(1, int(round(width * crop_ratio)))
        top = max(0, (height - crop_h) // 2)
        left = max(0, (width - crop_w) // 2)
        images = images[:, :, top : top + crop_h, left : left + crop_w]
        images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
        images = images.clamp(-1.0, 1.0)
        return images[:, [2, 1, 0], :, :].contiguous()

    def _teacher_similarity(
        self,
        model,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        face_emb: torch.Tensor,
    ) -> torch.Tensor:
        images, selected_count = self._decode_proxy_images(model, noisy_latents, timesteps)
        teacher = self._teacher_model(images.device)
        image_features = teacher(self._teacher_preprocess(images).float())
        image_features = F.normalize(image_features.float(), dim=-1)

        ref_features = F.normalize(face_emb.to(device=images.device, dtype=torch.float32), dim=-1)
        ref_features = ref_features.repeat_interleave(selected_count, dim=0)
        scores = (image_features * ref_features).sum(dim=-1)
        return scores.view(face_emb.shape[0], selected_count).mean(dim=1)

    def _teacher_direction(
        self,
        model,
        zt_pos: torch.Tensor,
        timesteps: torch.Tensor,
        face_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zt_teacher = zt_pos.detach().float().requires_grad_(True)
        teacher_score = self._teacher_similarity(model, zt_teacher, timesteps, face_emb)
        (teacher_grad,) = torch.autograd.grad(
            teacher_score.sum(),
            zt_teacher,
            create_graph=False,
            retain_graph=False,
        )
        teacher_grad = teacher_grad.detach()
        normalized = self._rms_normalize(teacher_grad)
        step = float(self.cfg.grad_direction_eps_rms)
        z_plus = (zt_pos.detach().float() + step * normalized.float()).detach()
        z_minus = (zt_pos.detach().float() - step * normalized.float()).detach()
        return z_plus, z_minus, teacher_grad

    def _score(self, model, batch: dict, latents: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        return model.score(
            noisy_latents=latents,
            timesteps=timesteps,
            pixel_values_ref_img=batch["pixel_values_ref_img"],
            face_emb=batch["face_emb"],
            audio_tensor=batch["audio_tensor"],
            pixel_values_mask=batch["pixel_values_mask"],
            pixel_values_full_mask=batch["pixel_values_full_mask"],
            pixel_values_face_mask=batch["pixel_values_face_mask"],
            pixel_values_lip_mask=batch["pixel_values_lip_mask"],
        )

    def _noise_consistency_loss(
        self,
        model,
        batch: dict,
        zt_base: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z0_pos = model.encode_video_to_latents(batch["pixel_values_vid_pos"])
        noise_a = torch.randn_like(z0_pos)
        noise_b = torch.randn_like(z0_pos)
        zt_a = model.noise_scheduler.add_noise(z0_pos, noise_a, timesteps)
        zt_b = model.noise_scheduler.add_noise(z0_pos, noise_b, timesteps)
        score_a = self._score(model, batch, zt_a, timesteps)
        score_b = self._score(model, batch, zt_b, timesteps)
        loss = F.mse_loss(score_a, score_b)
        return loss, (score_a - score_b).abs().mean().detach()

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
        bt_loss = F.softplus(-margin).mean()
        loss = float(self.cfg.bt_weight) * bt_loss

        grad_direction_loss = zt_pos.new_tensor(0.0)
        grad_margin = zt_pos.new_tensor(0.0)
        teacher_grad_rms = zt_pos.new_tensor(0.0)
        if float(self.cfg.grad_direction_weight) > 0:
            z_plus, z_minus, teacher_grad = self._teacher_direction(
                model,
                zt_pos,
                timesteps,
                batch["face_emb"],
            )
            score_plus = self._score(model, batch, z_plus, timesteps)
            score_minus = self._score(model, batch, z_minus, timesteps)
            grad_margin = score_plus - score_minus
            tau = max(float(self.cfg.grad_direction_tau), 1.0e-6)
            grad_direction_loss = F.softplus(-(grad_margin / tau)).mean()
            loss = loss + float(self.cfg.grad_direction_weight) * grad_direction_loss
            teacher_grad_rms = teacher_grad.float().pow(2).mean(dim=tuple(range(1, teacher_grad.ndim))).sqrt().mean()

        consistency_loss = zt_pos.new_tensor(0.0)
        consistency_abs_diff = zt_pos.new_tensor(0.0)
        if float(self.cfg.noise_consistency_weight) > 0:
            consistency_loss, consistency_abs_diff = self._noise_consistency_loss(
                model,
                batch,
                zt_pos,
                timesteps,
            )
            loss = loss + float(self.cfg.noise_consistency_weight) * consistency_loss

        metrics = {
            "loss": loss.detach(),
            "bt_loss": bt_loss.detach(),
            "grad_direction_loss": grad_direction_loss.detach(),
            "noise_consistency_loss": consistency_loss.detach(),
            "pair_accuracy": (margin > 0).float().mean().detach(),
            "grad_direction_accuracy": (grad_margin > 0).float().mean().detach(),
            "score_pos_mean": score_pos.detach().mean(),
            "score_neg_mean": score_neg.detach().mean(),
            "margin_mean": margin.detach().mean(),
            "grad_margin_mean": grad_margin.detach().mean(),
            "teacher_grad_rms": teacher_grad_rms.detach(),
            "noise_consistency_abs_diff": consistency_abs_diff.detach(),
            "timestep_mean": timesteps.float().mean().detach(),
            "video_pos_norm": video_pos.detach().norm(dim=-1).mean(),
            "video_neg_norm": video_neg.detach().norm(dim=-1).mean(),
            "ref_norm": ref_feature.detach().norm(dim=-1).mean(),
        }
        return loss, metrics
