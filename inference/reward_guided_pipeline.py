from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from diffusers.utils import BaseOutput
from einops import rearrange, repeat

HALLO2_ROOT = Path(__file__).resolve().parents[2] / "hallo2"
if str(HALLO2_ROOT) not in sys.path:
    sys.path.insert(0, str(HALLO2_ROOT))

from hallo.animate.face_animate import FaceAnimatePipeline
from hallo.models.mutual_self_attention import ReferenceAttentionControl


@dataclass
class RewardGuidanceConfig:
    scale: float = 0.01
    sync_scale: float = 0.0
    start_t: int = 200
    end_t: int = 1
    every_n: int = 1
    max_delta_rms: float = 0.03
    log_score_after: bool = True
    lookahead_scale: float = 0.0
    lookahead_sync_scale: float = 0.0
    lookahead_start_t: int = 999
    lookahead_end_t: int = 201
    lookahead_every_n: int = 4
    lookahead_probe_t: int = 74
    lookahead_max_delta_rms: float = 0.01
    lookahead_recompute_noise_pred: bool = True
    gradient_fusion: str = "sum"
    pcgrad_eps: float = 1.0e-8


@dataclass
class RewardGuidedFaceAnimatePipelineOutput(BaseOutput):
    videos: Union[torch.Tensor, np.ndarray]
    latents: Optional[torch.Tensor] = None
    reward_guidance: Optional[List[Dict[str, float]]] = None
    captured_latents: Optional[Dict[int, Dict[str, object]]] = None


class RewardGuidedFaceAnimatePipeline(FaceAnimatePipeline):
    def _reward_timestep(self, timesteps: torch.Tensor, index: int) -> torch.Tensor:
        if index + 1 < len(timesteps):
            return timesteps[index + 1]
        return torch.ones_like(timesteps[index])

    @staticmethod
    def _should_apply_reward_guidance(
        timestep: torch.Tensor,
        denoise_index: int,
        config: RewardGuidanceConfig,
    ) -> bool:
        timestep_value = int(timestep.detach().cpu().item())
        if (config.scale == 0 and config.sync_scale == 0) or config.every_n <= 0:
            return False
        if timestep_value < int(config.end_t) or timestep_value > int(config.start_t):
            return False
        return denoise_index % int(config.every_n) == 0

    @staticmethod
    def _should_apply_reward_lookahead_guidance(
        timestep: torch.Tensor,
        denoise_index: int,
        config: RewardGuidanceConfig,
    ) -> bool:
        timestep_value = int(timestep.detach().cpu().item())
        if (
            config.lookahead_scale == 0
            and config.lookahead_sync_scale == 0
        ) or config.lookahead_every_n <= 0:
            return False
        if (
            timestep_value < int(config.lookahead_end_t)
            or timestep_value > int(config.lookahead_start_t)
        ):
            return False
        return denoise_index % int(config.lookahead_every_n) == 0

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x.float().pow(2).mean(dim=tuple(range(1, x.ndim)), keepdim=True).sqrt()

    @staticmethod
    def _flat_dims(x: torch.Tensor):
        return tuple(range(1, x.ndim))

    def _sample_dot(self, left: torch.Tensor, right: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
        return (left.float() * right.float()).sum(dim=self._flat_dims(left), keepdim=keepdim)

    def _sample_cosine(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        dot = self._sample_dot(left, right)
        left_norm = left.float().pow(2).sum(dim=self._flat_dims(left)).sqrt()
        right_norm = right.float().pow(2).sum(dim=self._flat_dims(right)).sqrt()
        return dot / (left_norm * right_norm).clamp_min(1.0e-8)

    def _pcgrad_project_pair(
        self,
        grad_a: torch.Tensor,
        grad_b: torch.Tensor,
        *,
        eps: float,
    ):
        dot = self._sample_dot(grad_a, grad_b, keepdim=True)
        conflict = dot < 0
        denom_a = grad_a.float().pow(2).sum(
            dim=self._flat_dims(grad_a), keepdim=True
        ).clamp_min(float(eps))
        denom_b = grad_b.float().pow(2).sum(
            dim=self._flat_dims(grad_b), keepdim=True
        ).clamp_min(float(eps))
        grad_a_projected = torch.where(
            conflict,
            grad_a - (dot / denom_b).to(dtype=grad_a.dtype) * grad_b,
            grad_a,
        )
        grad_b_projected = torch.where(
            conflict,
            grad_b - (dot / denom_a).to(dtype=grad_b.dtype) * grad_a,
            grad_b,
        )
        return grad_a_projected, grad_b_projected, conflict

    def _fuse_reward_gradients(
        self,
        grad_items: List[Dict[str, object]],
        reward_config: RewardGuidanceConfig,
        *,
        max_delta_rms: float,
    ):
        active_items = [
            item for item in grad_items
            if float(item["scale"]) != 0 and item["grad"] is not None
        ]
        if not active_items:
            raise ValueError("No active reward gradients to fuse")

        fusion = str(reward_config.gradient_fusion).lower()
        if fusion not in {"sum", "pcgrad"}:
            raise ValueError("gradient_fusion must be either 'sum' or 'pcgrad'")

        projected_grads = [item["grad"] for item in active_items]
        log: Dict[str, float] = {
            "gradient_fusion": fusion,
            "reward_count": float(len(active_items)),
        }
        if len(active_items) == 2:
            grad_a, grad_b = projected_grads
            cosine_before = self._sample_cosine(grad_a, grad_b)
            dot_before = self._sample_dot(grad_a, grad_b)
            log.update(
                {
                    "pcgrad_dot_before": float(dot_before.detach().mean().cpu()),
                    "pcgrad_cosine_before": float(cosine_before.detach().mean().cpu()),
                    "pcgrad_conflict_fraction": float((dot_before < 0).float().mean().detach().cpu()),
                }
            )
            if fusion == "pcgrad":
                grad_a, grad_b, _ = self._pcgrad_project_pair(
                    grad_a,
                    grad_b,
                    eps=float(reward_config.pcgrad_eps),
                )
                projected_grads = [grad_a, grad_b]
            cosine_after = self._sample_cosine(projected_grads[0], projected_grads[1])
            dot_after = self._sample_dot(projected_grads[0], projected_grads[1])
            log.update(
                {
                    "pcgrad_dot_after": float(dot_after.detach().mean().cpu()),
                    "pcgrad_cosine_after": float(cosine_after.detach().mean().cpu()),
                }
            )

        weighted = []
        for item, grad in zip(active_items, projected_grads):
            grad_rms = self._rms(grad).clamp_min(1.0e-8)
            weighted.append(float(item["scale"]) * grad / grad_rms.to(dtype=grad.dtype))
            log[f"{item['name']}_grad_rms"] = float(grad_rms.detach().mean().cpu())
            log[f"{item['name']}_score_before"] = float(
                item["score"].detach().mean().cpu()
            )

        delta = torch.stack(weighted, dim=0).sum(dim=0)
        delta_rms = self._rms(delta).clamp_min(1.0e-8)
        if float(max_delta_rms) > 0:
            clip = torch.clamp(float(max_delta_rms) / delta_rms, max=1.0).to(
                dtype=delta.dtype
            )
            delta = delta * clip
            delta_rms = self._rms(delta)
        log["delta_rms"] = float(delta_rms.detach().mean().cpu())
        return delta, log, active_items

    def _predict_original_and_epsilon(
        self,
        *,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ):
        timestep_value = int(timestep.detach().cpu().item())
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep_value].to(
            device=sample.device, dtype=sample.dtype
        )
        beta_prod_t = 1 - alpha_prod_t
        prediction_type = str(self.scheduler.config.prediction_type)
        if prediction_type == "epsilon":
            pred_original_sample = (
                sample - beta_prod_t.sqrt() * model_output
            ) / alpha_prod_t.sqrt()
            pred_epsilon = model_output
        elif prediction_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (
                sample - alpha_prod_t.sqrt() * pred_original_sample
            ) / beta_prod_t.sqrt()
        elif prediction_type == "v_prediction":
            pred_original_sample = (
                alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output
            )
            pred_epsilon = (
                alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample
            )
        else:
            raise ValueError(
                "scheduler prediction_type must be epsilon, sample, or v_prediction; "
                f"got {prediction_type}"
            )

        if bool(self.scheduler.config.thresholding):
            pred_original_sample = self.scheduler._threshold_sample(pred_original_sample)
        elif bool(self.scheduler.config.clip_sample):
            pred_original_sample = pred_original_sample.clamp(
                -float(self.scheduler.config.clip_sample_range),
                float(self.scheduler.config.clip_sample_range),
            )
        return pred_original_sample, pred_epsilon

    def _probe_latents_from_prediction(
        self,
        *,
        pred_original_sample: torch.Tensor,
        pred_epsilon: torch.Tensor,
        probe_timestep: int,
    ) -> torch.Tensor:
        probe_timestep = int(probe_timestep)
        if probe_timestep < 0 or probe_timestep >= len(self.scheduler.alphas_cumprod):
            raise ValueError(
                "lookahead_probe_t must be in scheduler training timestep range; "
                f"got {probe_timestep}"
            )
        alpha_prod_probe = self.scheduler.alphas_cumprod[probe_timestep].to(
            device=pred_original_sample.device,
            dtype=pred_original_sample.dtype,
        )
        beta_prod_probe = 1 - alpha_prod_probe
        probe_epsilon = pred_epsilon.detach()
        if not pred_original_sample.requires_grad and pred_epsilon.requires_grad:
            probe_epsilon = pred_epsilon
        return (
            alpha_prod_probe.sqrt() * pred_original_sample
            + beta_prod_probe.sqrt() * probe_epsilon
        )

    def _score_reward_latents(
        self,
        *,
        reward_model,
        latents: torch.Tensor,
        reward_timesteps: torch.Tensor,
        do_classifier_free_guidance: bool,
        face_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        audio_embedding: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        motion_scale,
        reward_audio_context=None,
        reward_audio_valid_mask=None,
        reward_video_valid_mask=None,
        enable_grad: bool = False,
    ):
        if do_classifier_free_guidance:
            encoder_hidden_states = encoder_hidden_states.chunk(2, dim=0)[1]
            mask_cond_fea = mask_cond_fea.chunk(2, dim=0)[1]
            audio_embedding = audio_embedding.chunk(2, dim=0)[1]
            pixel_values_full_mask = [mask.chunk(2, dim=0)[1] for mask in pixel_values_full_mask]
            pixel_values_face_mask = [mask.chunk(2, dim=0)[1] for mask in pixel_values_face_mask]
            pixel_values_lip_mask = [mask.chunk(2, dim=0)[1] for mask in pixel_values_lip_mask]

        is_sync_v2 = getattr(reward_model, "reward_type", "") == "sync_reward_v2"
        if is_sync_v2:
            output = reward_model.forward_from_prepared_condition(
                noisy_latents=latents,
                timesteps=reward_timesteps,
                encoder_hidden_states=encoder_hidden_states,
                mask_cond_fea=mask_cond_fea,
                face_mask=pixel_values_face_mask,
                lip_mask=pixel_values_lip_mask,
                reward_audio_context=reward_audio_context,
                reward_audio_valid_mask=reward_audio_valid_mask,
                reward_video_valid_mask=reward_video_valid_mask,
                enable_grad=enable_grad,
            )
            return output["reward"], output

        score = reward_model.score_from_prepared_condition(
            noisy_latents=latents,
            timesteps=reward_timesteps,
            face_emb=face_emb,
            encoder_hidden_states=encoder_hidden_states,
            mask_cond_fea=mask_cond_fea,
            audio_embedding=audio_embedding,
            full_mask=pixel_values_full_mask,
            face_mask=pixel_values_face_mask,
            lip_mask=pixel_values_lip_mask,
            motion_scale=motion_scale,
            enable_grad=enable_grad,
        )
        return score, None

    def _reward_gradient_item(
        self,
        *,
        name: str,
        scale: float,
        score_latents: torch.Tensor,
        grad_source: torch.Tensor,
        reward_model,
        reward_timesteps: torch.Tensor,
        do_classifier_free_guidance: bool,
        face_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        audio_embedding: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        motion_scale,
        reward_audio_context=None,
        reward_audio_valid_mask=None,
        reward_video_valid_mask=None,
        retain_graph: bool = False,
    ) -> dict:
        score, output = self._score_reward_latents(
            reward_model=reward_model,
            latents=score_latents,
            reward_timesteps=reward_timesteps,
            do_classifier_free_guidance=do_classifier_free_guidance,
            face_emb=face_emb,
            encoder_hidden_states=encoder_hidden_states,
            mask_cond_fea=mask_cond_fea,
            audio_embedding=audio_embedding,
            pixel_values_full_mask=pixel_values_full_mask,
            pixel_values_face_mask=pixel_values_face_mask,
            pixel_values_lip_mask=pixel_values_lip_mask,
            motion_scale=motion_scale,
            reward_audio_context=reward_audio_context,
            reward_audio_valid_mask=reward_audio_valid_mask,
            reward_video_valid_mask=reward_video_valid_mask,
            enable_grad=True,
        )
        grad = torch.autograd.grad(
            score.sum(),
            grad_source,
            retain_graph=bool(retain_graph),
        )[0]
        return {
            "name": name,
            "scale": float(scale),
            "grad": grad,
            "score": score,
            "output": output,
            "model": reward_model,
        }

    def _apply_reward_guidance(
        self,
        *,
        latents: torch.Tensor,
        reward_model,
        sync_reward_model=None,
        reward_timestep: torch.Tensor,
        reward_config: RewardGuidanceConfig,
        do_classifier_free_guidance: bool,
        face_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        audio_embedding: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        motion_scale,
        reward_audio_context=None,
        reward_audio_valid_mask=None,
        reward_video_valid_mask=None,
    ):
        latents_for_grad = latents.detach().requires_grad_(True)

        reward_timesteps = reward_timestep.expand(latents_for_grad.shape[0]).to(
            device=latents_for_grad.device, dtype=torch.long
        )

        grad_items = []
        if reward_model is not None and float(reward_config.scale) != 0:
            grad_items.append(
                self._reward_gradient_item(
                    name="identity",
                    scale=float(reward_config.scale),
                    score_latents=latents_for_grad,
                    grad_source=latents_for_grad,
                    reward_model=reward_model,
                    reward_timesteps=reward_timesteps,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    face_emb=face_emb,
                    encoder_hidden_states=encoder_hidden_states,
                    mask_cond_fea=mask_cond_fea,
                    audio_embedding=audio_embedding,
                    pixel_values_full_mask=pixel_values_full_mask,
                    pixel_values_face_mask=pixel_values_face_mask,
                    pixel_values_lip_mask=pixel_values_lip_mask,
                    motion_scale=motion_scale,
                    reward_audio_context=reward_audio_context,
                    reward_audio_valid_mask=reward_audio_valid_mask,
                    reward_video_valid_mask=reward_video_valid_mask,
                )
            )
        if sync_reward_model is not None and float(reward_config.sync_scale) != 0:
            grad_items.append(
                self._reward_gradient_item(
                    name="sync",
                    scale=float(reward_config.sync_scale),
                    score_latents=latents_for_grad,
                    grad_source=latents_for_grad,
                    reward_model=sync_reward_model,
                    reward_timesteps=reward_timesteps,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    face_emb=face_emb,
                    encoder_hidden_states=encoder_hidden_states,
                    mask_cond_fea=mask_cond_fea,
                    audio_embedding=audio_embedding,
                    pixel_values_full_mask=pixel_values_full_mask,
                    pixel_values_face_mask=pixel_values_face_mask,
                    pixel_values_lip_mask=pixel_values_lip_mask,
                    motion_scale=motion_scale,
                    reward_audio_context=reward_audio_context,
                    reward_audio_valid_mask=reward_audio_valid_mask,
                    reward_video_valid_mask=reward_video_valid_mask,
                )
            )

        delta, fusion_log, active_items = self._fuse_reward_gradients(
            grad_items,
            reward_config,
            max_delta_rms=float(reward_config.max_delta_rms),
        )

        guided_latents = (latents_for_grad + delta).detach()
        log = {
            "mode": "low_noise",
            "timestep": float(reward_timestep.detach().cpu().item()),
        }
        log.update(fusion_log)
        primary_item = active_items[0]
        output = primary_item["output"]
        primary_model = primary_item["model"]
        is_sync_v2 = getattr(primary_model, "reward_type", "") == "sync_reward_v2"
        log["score_before"] = float(primary_item["score"].detach().mean().cpu())
        if output is not None:
            if "correlation_curve" in output:
                log["correlation_curve_before"] = (
                    output["correlation_curve"].detach().mean(dim=0).cpu().tolist()
                )
            if "valid_pair_count" in output:
                log["valid_pair_count_mean"] = float(
                    output["valid_pair_count"].detach().float().mean().cpu()
                )
            if "score_aligned" in output:
                log["score_aligned_before"] = float(
                    output["score_aligned"].detach().mean().cpu()
                )

        if bool(reward_config.log_score_after):
            with torch.no_grad():
                after_score = None
                after_output = None
                for item in active_items:
                    item_after_score, item_after_output = self._score_reward_latents(
                        reward_model=item["model"],
                        latents=guided_latents,
                        reward_timesteps=reward_timesteps,
                        do_classifier_free_guidance=do_classifier_free_guidance,
                        face_emb=face_emb,
                        encoder_hidden_states=encoder_hidden_states,
                        mask_cond_fea=mask_cond_fea,
                        audio_embedding=audio_embedding,
                        pixel_values_full_mask=pixel_values_full_mask,
                        pixel_values_face_mask=pixel_values_face_mask,
                        pixel_values_lip_mask=pixel_values_lip_mask,
                        motion_scale=motion_scale,
                        reward_audio_context=reward_audio_context,
                        reward_audio_valid_mask=reward_audio_valid_mask,
                        reward_video_valid_mask=reward_video_valid_mask,
                        enable_grad=False,
                    )
                    log[f"{item['name']}_score_after"] = float(
                        item_after_score.detach().mean().cpu()
                    )
                    if item is primary_item:
                        after_score = item_after_score
                        after_output = item_after_output
                if is_sync_v2 and "correlation_curve" in after_output:
                    log["correlation_curve_after"] = (
                        after_output["correlation_curve"]
                        .detach()
                        .mean(dim=0)
                        .cpu()
                        .tolist()
                    )
                if is_sync_v2 and "score_aligned" in after_output:
                    log["score_aligned_after"] = float(
                        after_output["score_aligned"].detach().mean().cpu()
                    )
                if after_score is not None:
                    log["score_after"] = float(after_score.detach().mean().cpu())

        return guided_latents, log

    def _apply_reward_lookahead_guidance(
        self,
        *,
        latents: torch.Tensor,
        noise_pred: torch.Tensor,
        timestep: torch.Tensor,
        reward_model,
        sync_reward_model=None,
        reward_config: RewardGuidanceConfig,
        do_classifier_free_guidance: bool,
        face_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        audio_embedding: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        motion_scale,
        reward_audio_context=None,
        reward_audio_valid_mask=None,
        reward_video_valid_mask=None,
    ):
        latents_for_grad = latents.detach().requires_grad_(True)
        pred_original_sample, pred_epsilon = self._predict_original_and_epsilon(
            model_output=noise_pred.detach(),
            timestep=timestep,
            sample=latents_for_grad,
        )
        probe_timestep_value = int(reward_config.lookahead_probe_t)
        probe_latents = self._probe_latents_from_prediction(
            pred_original_sample=pred_original_sample,
            pred_epsilon=pred_epsilon,
            probe_timestep=probe_timestep_value,
        )
        probe_timesteps = torch.full(
            (latents_for_grad.shape[0],),
            probe_timestep_value,
            device=latents_for_grad.device,
            dtype=torch.long,
        )

        grad_items = []
        lookahead_has_sync = (
            sync_reward_model is not None
            and float(reward_config.lookahead_sync_scale) != 0
        )
        if reward_model is not None and float(reward_config.lookahead_scale) != 0:
            grad_items.append(
                self._reward_gradient_item(
                    name="identity",
                    scale=float(reward_config.lookahead_scale),
                    score_latents=probe_latents,
                    grad_source=latents_for_grad,
                    reward_model=reward_model,
                    reward_timesteps=probe_timesteps,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    face_emb=face_emb,
                    encoder_hidden_states=encoder_hidden_states,
                    mask_cond_fea=mask_cond_fea,
                    audio_embedding=audio_embedding,
                    pixel_values_full_mask=pixel_values_full_mask,
                    pixel_values_face_mask=pixel_values_face_mask,
                    pixel_values_lip_mask=pixel_values_lip_mask,
                    motion_scale=motion_scale,
                    reward_audio_context=reward_audio_context,
                    reward_audio_valid_mask=reward_audio_valid_mask,
                    reward_video_valid_mask=reward_video_valid_mask,
                    retain_graph=lookahead_has_sync,
                )
            )
        if sync_reward_model is not None and float(reward_config.lookahead_sync_scale) != 0:
            grad_items.append(
                self._reward_gradient_item(
                    name="sync",
                    scale=float(reward_config.lookahead_sync_scale),
                    score_latents=probe_latents,
                    grad_source=latents_for_grad,
                    reward_model=sync_reward_model,
                    reward_timesteps=probe_timesteps,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    face_emb=face_emb,
                    encoder_hidden_states=encoder_hidden_states,
                    mask_cond_fea=mask_cond_fea,
                    audio_embedding=audio_embedding,
                    pixel_values_full_mask=pixel_values_full_mask,
                    pixel_values_face_mask=pixel_values_face_mask,
                    pixel_values_lip_mask=pixel_values_lip_mask,
                    motion_scale=motion_scale,
                    reward_audio_context=reward_audio_context,
                    reward_audio_valid_mask=reward_audio_valid_mask,
                    reward_video_valid_mask=reward_video_valid_mask,
                )
            )

        delta, fusion_log, active_items = self._fuse_reward_gradients(
            grad_items,
            reward_config,
            max_delta_rms=float(reward_config.lookahead_max_delta_rms),
        )

        guided_latents = (latents_for_grad + delta).detach()
        primary_item = active_items[0]
        output = primary_item["output"]
        primary_model = primary_item["model"]
        is_sync_v2 = getattr(primary_model, "reward_type", "") == "sync_reward_v2"
        log = {
            "mode": "lookahead",
            "timestep": float(timestep.detach().cpu().item()),
            "probe_timestep": float(probe_timestep_value),
            "pred_x0_rms": float(self._rms(pred_original_sample).detach().mean().cpu()),
            "probe_latents_rms": float(self._rms(probe_latents).detach().mean().cpu()),
        }
        log.update(fusion_log)
        log["score_before"] = float(primary_item["score"].detach().mean().cpu())
        if output is not None:
            if "correlation_curve" in output:
                log["correlation_curve_before"] = (
                    output["correlation_curve"].detach().mean(dim=0).cpu().tolist()
                )
            if "valid_pair_count" in output:
                log["valid_pair_count_mean"] = float(
                    output["valid_pair_count"].detach().float().mean().cpu()
                )
            if "score_aligned" in output:
                log["score_aligned_before"] = float(
                    output["score_aligned"].detach().mean().cpu()
                )

        if bool(reward_config.log_score_after):
            with torch.no_grad():
                guided_pred_original_sample, guided_pred_epsilon = (
                    self._predict_original_and_epsilon(
                        model_output=noise_pred.detach(),
                        timestep=timestep,
                        sample=guided_latents,
                    )
                )
                guided_probe_latents = self._probe_latents_from_prediction(
                    pred_original_sample=guided_pred_original_sample,
                    pred_epsilon=guided_pred_epsilon,
                    probe_timestep=probe_timestep_value,
                )
                after_score = None
                after_output = None
                for item in active_items:
                    item_after_score, item_after_output = self._score_reward_latents(
                        reward_model=item["model"],
                        latents=guided_probe_latents,
                        reward_timesteps=probe_timesteps,
                        do_classifier_free_guidance=do_classifier_free_guidance,
                        face_emb=face_emb,
                        encoder_hidden_states=encoder_hidden_states,
                        mask_cond_fea=mask_cond_fea,
                        audio_embedding=audio_embedding,
                        pixel_values_full_mask=pixel_values_full_mask,
                        pixel_values_face_mask=pixel_values_face_mask,
                        pixel_values_lip_mask=pixel_values_lip_mask,
                        motion_scale=motion_scale,
                        reward_audio_context=reward_audio_context,
                        reward_audio_valid_mask=reward_audio_valid_mask,
                        reward_video_valid_mask=reward_video_valid_mask,
                        enable_grad=False,
                    )
                    log[f"{item['name']}_score_after"] = float(
                        item_after_score.detach().mean().cpu()
                    )
                    if item is primary_item:
                        after_score = item_after_score
                        after_output = item_after_output
                if after_score is not None:
                    log["score_after"] = float(after_score.detach().mean().cpu())
                if is_sync_v2 and "correlation_curve" in after_output:
                    log["correlation_curve_after"] = (
                        after_output["correlation_curve"]
                        .detach()
                        .mean(dim=0)
                        .cpu()
                        .tolist()
                    )
                if is_sync_v2 and "score_aligned" in after_output:
                    log["score_aligned_after"] = float(
                        after_output["score_aligned"].detach().mean().cpu()
                    )

        return guided_latents, log

    def __call__(
        self,
        ref_image,
        face_emb,
        audio_tensor,
        face_mask,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        width,
        height,
        video_length,
        num_inference_steps,
        guidance_scale,
        num_images_per_prompt=1,
        eta: float = 0.0,
        motion_scale: Optional[List[torch.Tensor]] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        output_type: Optional[str] = "tensor",
        return_dict: bool = True,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: Optional[int] = 1,
        reward_model=None,
        sync_reward_model=None,
        reward_guidance_config: Optional[RewardGuidanceConfig] = None,
        reward_audio_context: Optional[torch.Tensor] = None,
        reward_audio_valid_mask: Optional[torch.Tensor] = None,
        reward_video_valid_mask: Optional[torch.Tensor] = None,
        reward_face_emb: Optional[torch.Tensor] = None,
        initial_latents: Optional[torch.Tensor] = None,
        start_step_index: int = 0,
        capture_latent_timesteps: Optional[Sequence[int]] = None,
        **kwargs,
    ):
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        device = self._execution_device
        do_classifier_free_guidance = guidance_scale > 1.0
        reward_guidance_config = reward_guidance_config or RewardGuidanceConfig()
        reward_face_emb = face_emb if reward_face_emb is None else reward_face_emb
        use_reward_guidance = (
            (reward_model is not None or sync_reward_model is not None)
            and (
                float(reward_guidance_config.scale) != 0
                or float(reward_guidance_config.sync_scale) != 0
                or float(reward_guidance_config.lookahead_scale) != 0
                or float(reward_guidance_config.lookahead_sync_scale) != 0
            )
        )
        uses_sync_reward = (
            (
                reward_model is not None
                and getattr(reward_model, "reward_type", "") == "sync_reward_v2"
                and (
                    float(reward_guidance_config.scale) != 0
                    or float(reward_guidance_config.lookahead_scale) != 0
                )
            )
            or (
                sync_reward_model is not None
                and getattr(sync_reward_model, "reward_type", "") == "sync_reward_v2"
                and (
                    float(reward_guidance_config.sync_scale) != 0
                    or float(reward_guidance_config.lookahead_sync_scale) != 0
                )
            )
        )
        if (
            use_reward_guidance
            and uses_sync_reward
            and (
                reward_audio_context is None
                or reward_audio_valid_mask is None
                or reward_video_valid_mask is None
            )
        ):
            raise ValueError(
                "sync_reward_v2 guidance requires reward audio context and valid masks"
            )
        reward_logs: List[Dict[str, float]] = []
        captured_latents: Dict[int, Dict[str, object]] = {}
        capture_set = (
            {int(value) for value in capture_latent_timesteps}
            if capture_latent_timesteps is not None
            else set()
        )

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        start_step_index = int(start_step_index)
        if start_step_index < 0 or start_step_index > len(timesteps):
            raise ValueError(
                f"start_step_index must be in [0, {len(timesteps)}], got {start_step_index}"
            )
        batch_size = 1

        with torch.no_grad():
            clip_image_embeds = face_emb.to(self.image_proj.device, self.image_proj.dtype)
            cond_encoder_hidden_states = self.image_proj(clip_image_embeds)
            uncond_encoder_hidden_states = self.image_proj(torch.zeros_like(clip_image_embeds))
            encoder_hidden_states = (
                torch.cat([uncond_encoder_hidden_states, cond_encoder_hidden_states], dim=0)
                if do_classifier_free_guidance
                else cond_encoder_hidden_states
            )

            reference_control_writer = ReferenceAttentionControl(
                self.reference_unet,
                do_classifier_free_guidance=do_classifier_free_guidance,
                mode="write",
                batch_size=batch_size,
                fusion_blocks="full",
            )
            reference_control_reader = ReferenceAttentionControl(
                self.denoising_unet,
                do_classifier_free_guidance=do_classifier_free_guidance,
                mode="read",
                batch_size=batch_size,
                fusion_blocks="full",
            )

            num_channels_latents = self.denoising_unet.in_channels
            if initial_latents is None:
                latents = self.prepare_latents(
                    batch_size * num_images_per_prompt,
                    num_channels_latents,
                    width,
                    height,
                    video_length,
                    clip_image_embeds.dtype,
                    device,
                    generator,
                )
            else:
                latents = initial_latents.to(device=device, dtype=clip_image_embeds.dtype)
            extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

            ref_image_tensor = rearrange(ref_image, "b f c h w -> (b f) c h w")
            ref_image_tensor = self.ref_image_processor.preprocess(
                ref_image_tensor, height=height, width=width
            )
            ref_image_tensor = ref_image_tensor.to(dtype=self.vae.dtype, device=self.vae.device)
            ref_image_latents = self.vae.encode(ref_image_tensor).latent_dist.mean
            ref_image_latents = ref_image_latents * 0.18215

            face_mask = face_mask.unsqueeze(1).to(
                dtype=self.face_locator.dtype, device=self.face_locator.device
            )
            face_mask = repeat(face_mask, "b f c h w -> b (repeat f) c h w", repeat=video_length)
            face_mask = face_mask.transpose(1, 2)
            cond_face_mask = self.face_locator(face_mask)
            mask_cond_fea = (
                torch.cat([torch.zeros_like(cond_face_mask), cond_face_mask], dim=0)
                if do_classifier_free_guidance
                else cond_face_mask
            )

            cond_full_mask = [
                mask.to(device=self.denoising_unet.device, dtype=self.denoising_unet.dtype)
                for mask in pixel_values_full_mask
            ]
            cond_face_attn_mask = [
                mask.to(device=self.denoising_unet.device, dtype=self.denoising_unet.dtype)
                for mask in pixel_values_face_mask
            ]
            cond_lip_mask = [
                mask.to(device=self.denoising_unet.device, dtype=self.denoising_unet.dtype)
                for mask in pixel_values_lip_mask
            ]
            pixel_values_full_mask = (
                [torch.cat([mask] * 2) for mask in cond_full_mask]
                if do_classifier_free_guidance
                else cond_full_mask
            )
            pixel_values_face_mask = (
                [torch.cat([mask] * 2) for mask in cond_face_attn_mask]
                if do_classifier_free_guidance
                else cond_face_attn_mask
            )
            pixel_values_lip_mask = (
                [torch.cat([mask] * 2) for mask in cond_lip_mask]
                if do_classifier_free_guidance
                else cond_lip_mask
            )

            uncond_audio_tensor = torch.zeros_like(audio_tensor)
            audio_embedding = (
                torch.cat([uncond_audio_tensor, audio_tensor], dim=0)
                if do_classifier_free_guidance
                else audio_tensor
            )
            audio_embedding = audio_embedding.to(
                dtype=self.denoising_unet.dtype, device=self.denoising_unet.device
            )

        def _predict_noise_pred(current_latents: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            latent_model_input = (
                torch.cat([current_latents] * 2)
                if do_classifier_free_guidance
                else current_latents
            )
            latent_model_input = self.scheduler.scale_model_input(
                latent_model_input, timestep
            )
            prediction = self.denoising_unet(
                latent_model_input,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                mask_cond_fea=mask_cond_fea,
                full_mask=pixel_values_full_mask,
                face_mask=pixel_values_face_mask,
                lip_mask=pixel_values_lip_mask,
                audio_embedding=audio_embedding,
                motion_scale=motion_scale,
                return_dict=False,
            )[0]
            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = prediction.chunk(2)
                prediction = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
            return prediction

        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        reference_ready = False
        try:
            with self.progress_bar(total=num_inference_steps - start_step_index) as progress_bar:
                for i, t in enumerate(timesteps):
                    if i < start_step_index:
                        continue
                    with torch.no_grad():
                        if not reference_ready:
                            self.reference_unet(
                                ref_image_latents.repeat(
                                    (2 if do_classifier_free_guidance else 1), 1, 1, 1
                                ),
                                torch.zeros_like(t),
                                encoder_hidden_states=encoder_hidden_states,
                                return_dict=False,
                            )
                            reference_control_reader.update(reference_control_writer)
                            reference_ready = True

                        noise_pred = _predict_noise_pred(latents, t)

                    if use_reward_guidance and self._should_apply_reward_lookahead_guidance(
                        t, i, reward_guidance_config
                    ):
                        latents, reward_log = self._apply_reward_lookahead_guidance(
                            latents=latents,
                            noise_pred=noise_pred,
                            timestep=t,
                            reward_model=reward_model,
                            sync_reward_model=sync_reward_model,
                            reward_config=reward_guidance_config,
                            do_classifier_free_guidance=do_classifier_free_guidance,
                            face_emb=reward_face_emb,
                            encoder_hidden_states=encoder_hidden_states,
                            mask_cond_fea=mask_cond_fea,
                            audio_embedding=audio_embedding,
                            pixel_values_full_mask=pixel_values_full_mask,
                            pixel_values_face_mask=pixel_values_face_mask,
                            pixel_values_lip_mask=pixel_values_lip_mask,
                            motion_scale=motion_scale,
                            reward_audio_context=reward_audio_context,
                            reward_audio_valid_mask=reward_audio_valid_mask,
                            reward_video_valid_mask=reward_video_valid_mask,
                        )
                        reward_log["step_index"] = float(i)
                        reward_logs.append(reward_log)
                        if bool(reward_guidance_config.lookahead_recompute_noise_pred):
                            with torch.no_grad():
                                noise_pred = _predict_noise_pred(latents, t)

                    with torch.no_grad():
                        latents = self.scheduler.step(
                            noise_pred,
                            t,
                            latents,
                            **extra_step_kwargs,
                            return_dict=False,
                        )[0]

                    reward_timestep = self._reward_timestep(timesteps, i)
                    reward_timestep_value = int(reward_timestep.detach().cpu().item())
                    if reward_timestep_value in capture_set:
                        captured_latents[reward_timestep_value] = {
                            "latents": latents.detach().clone(),
                            "next_step_index": int(i + 1),
                        }
                    if use_reward_guidance and self._should_apply_reward_guidance(
                        reward_timestep, i, reward_guidance_config
                    ):
                        latents, reward_log = self._apply_reward_guidance(
                            latents=latents,
                            reward_model=reward_model,
                            sync_reward_model=sync_reward_model,
                            reward_timestep=reward_timestep,
                            reward_config=reward_guidance_config,
                            do_classifier_free_guidance=do_classifier_free_guidance,
                            face_emb=reward_face_emb,
                            encoder_hidden_states=encoder_hidden_states,
                            mask_cond_fea=mask_cond_fea,
                            audio_embedding=audio_embedding,
                            pixel_values_full_mask=pixel_values_full_mask,
                            pixel_values_face_mask=pixel_values_face_mask,
                            pixel_values_lip_mask=pixel_values_lip_mask,
                            motion_scale=motion_scale,
                            reward_audio_context=reward_audio_context,
                            reward_audio_valid_mask=reward_audio_valid_mask,
                            reward_video_valid_mask=reward_video_valid_mask,
                        )
                        reward_log["step_index"] = float(i)
                        reward_logs.append(reward_log)

                    if (
                        i == len(timesteps) - 1
                        or (i + 1) > num_warmup_steps
                        and (i + 1) % self.scheduler.order == 0
                    ):
                        progress_bar.update()
                        if callback is not None and i % callback_steps == 0:
                            step_idx = i // getattr(self.scheduler, "order", 1)
                            callback(step_idx, t, latents)
        finally:
            reference_control_reader.clear()
            reference_control_writer.clear()

        with torch.no_grad():
            images = self.decode_latents(latents)
        if output_type == "tensor":
            images = torch.from_numpy(images)

        if not return_dict:
            return images

        return RewardGuidedFaceAnimatePipelineOutput(
            videos=images,
            latents=latents,
            reward_guidance=reward_logs,
            captured_latents=captured_latents,
        )
