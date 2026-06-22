import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hallo2_lrm_reward_model import Hallo2LRMRewardModel, Hallo2LRMRewardModelConfig


@dataclass
class Hallo2SyncRewardModelConfig(Hallo2LRMRewardModelConfig):
    sync_hidden_dim: int = 512


class Hallo2SyncRewardModel(Hallo2LRMRewardModel):
    """Temporal HALLO2-feature sync reward trained as an offset classifier."""

    reward_type = "sync_reward_v1"

    def __init__(self, cfg: Hallo2SyncRewardModelConfig, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        audio_dim = int(self.denoising_unet.config.cross_attention_dim)
        hidden_dim = int(cfg.sync_hidden_dim)

        self.ref_projection.requires_grad_(False)
        self.logit_scale.requires_grad_(False)

        self.audio_projection = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, self.projection_dim),
            nn.SiLU(),
            nn.LayerNorm(self.projection_dim),
        )
        self.frame_sync_projection = nn.Sequential(
            nn.LayerNorm(self.projection_dim * 3),
            nn.Linear(self.projection_dim * 3, hidden_dim),
            nn.SiLU(),
        )
        self.temporal_head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
        )

    def project_audio_tensor(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        audio_tensor = audio_tensor.to(
            device=next(self.audioproj.parameters()).device,
            dtype=next(self.audioproj.parameters()).dtype,
        )
        audio_embedding = self.audioproj(audio_tensor)
        return audio_embedding.to(device=next(self.denoising_unet.parameters()).device, dtype=self.hallo2_dtype)

    @staticmethod
    def _spatial_pool(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(3, 4)).transpose(1, 2)

    def _project_video_temporal(self, low: torch.Tensor, mid: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        dtype = next(self.low_projection.parameters()).dtype
        low_feature = self._spatial_pool(self.low_projection(low.to(dtype=dtype)))
        mid_feature = self._spatial_pool(self.mid_projection(mid.to(dtype=dtype)))
        high_feature = self._spatial_pool(self.high_projection(high.to(dtype=dtype)))
        video_feature = self.video_projection(torch.cat([low_feature, mid_feature, high_feature], dim=-1))
        return F.normalize(video_feature.float(), dim=-1)

    def video_temporal_features_from_prepared_condition(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        audio_embedding: torch.Tensor,
        full_mask,
        face_mask,
        lip_mask,
        motion_scale=None,
        enable_grad: bool = False,
    ) -> torch.Tensor:
        grad_context = torch.enable_grad() if enable_grad else torch.no_grad()
        with grad_context:
            low, mid, high = self._encode_unet_down_mid(
                noisy_latents,
                timesteps,
                encoder_hidden_states,
                mask_cond_fea,
                audio_embedding,
                full_mask,
                face_mask,
                lip_mask,
                motion_scale=motion_scale,
            )
        return self._project_video_temporal(low, mid, high)

    def audio_temporal_features_from_embedding(self, audio_embedding: torch.Tensor) -> torch.Tensor:
        pooled = audio_embedding.mean(dim=2)
        pooled = pooled.to(
            device=next(self.audio_projection.parameters()).device,
            dtype=next(self.audio_projection.parameters()).dtype,
        )
        return F.normalize(self.audio_projection(pooled).float(), dim=-1)

    def sync_score_from_temporal_features(
        self,
        video_feature: torch.Tensor,
        audio_feature: torch.Tensor,
    ) -> torch.Tensor:
        if video_feature.shape[:2] != audio_feature.shape[:2]:
            raise ValueError(
                "video/audio temporal feature mismatch: "
                f"{tuple(video_feature.shape)} vs {tuple(audio_feature.shape)}"
            )
        feature = torch.cat([video_feature, audio_feature, video_feature * audio_feature], dim=-1)
        frame_feature = self.frame_sync_projection(feature.to(dtype=next(self.frame_sync_projection.parameters()).dtype))
        temporal_logits = self.temporal_head(frame_feature.transpose(1, 2)).squeeze(1)
        return temporal_logits.float().mean(dim=-1)

    def score_from_prepared_condition(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        face_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        audio_embedding: torch.Tensor,
        full_mask,
        face_mask,
        lip_mask,
        motion_scale=None,
        enable_grad: bool = False,
    ) -> torch.Tensor:
        del face_emb
        video_feature = self.video_temporal_features_from_prepared_condition(
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            encoder_hidden_states=encoder_hidden_states,
            mask_cond_fea=mask_cond_fea,
            audio_embedding=audio_embedding,
            full_mask=full_mask,
            face_mask=face_mask,
            lip_mask=lip_mask,
            motion_scale=motion_scale,
            enable_grad=enable_grad,
        )
        audio_feature = self.audio_temporal_features_from_embedding(audio_embedding)
        return self.sync_score_from_temporal_features(video_feature, audio_feature)

    def score(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        pixel_values_ref_img: torch.Tensor,
        face_emb: torch.Tensor,
        audio_tensor: torch.Tensor,
        pixel_values_mask: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
    ) -> torch.Tensor:
        frames = noisy_latents.shape[2]
        try:
            with torch.no_grad():
                condition = self._prepare_condition(
                    pixel_values_ref_img,
                    face_emb,
                    audio_tensor,
                    pixel_values_mask,
                    pixel_values_full_mask,
                    pixel_values_face_mask,
                    pixel_values_lip_mask,
                    frames,
                )
                (
                    encoder_hidden_states,
                    mask_cond_fea,
                    audio_embedding,
                    full_mask,
                    face_mask,
                    lip_mask,
                    ref_image_latents,
                ) = condition
                if not self.manage_reference_attention:
                    raise RuntimeError("score requires managed reference attention")
                self._run_reference(ref_image_latents, timesteps, encoder_hidden_states)
            return self.score_from_prepared_condition(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                face_emb=face_emb,
                encoder_hidden_states=encoder_hidden_states,
                mask_cond_fea=mask_cond_fea,
                audio_embedding=audio_embedding,
                full_mask=full_mask,
                face_mask=face_mask,
                lip_mask=lip_mask,
                motion_scale=[1.0, 1.0, 1.0],
                enable_grad=False,
            )
        finally:
            self.reference_control_reader.clear()
            self.reference_control_writer.clear()

    def scores_for_audio_offsets(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        pixel_values_ref_img: torch.Tensor,
        face_emb: torch.Tensor,
        audio_tensor_offsets: torch.Tensor,
        target_offset_index: torch.Tensor,
        pixel_values_mask: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        enable_grad: bool = False,
    ) -> torch.Tensor:
        batch_size, offset_count = audio_tensor_offsets.shape[:2]
        frames = noisy_latents.shape[2]
        target_audio = audio_tensor_offsets[
            torch.arange(batch_size, device=audio_tensor_offsets.device),
            target_offset_index.to(device=audio_tensor_offsets.device),
        ]
        try:
            with torch.no_grad():
                condition = self._prepare_condition(
                    pixel_values_ref_img,
                    face_emb,
                    target_audio,
                    pixel_values_mask,
                    pixel_values_full_mask,
                    pixel_values_face_mask,
                    pixel_values_lip_mask,
                    frames,
                )
                (
                    encoder_hidden_states,
                    mask_cond_fea,
                    _target_audio_embedding,
                    full_mask,
                    face_mask,
                    lip_mask,
                    ref_image_latents,
                ) = condition
                if not self.manage_reference_attention:
                    raise RuntimeError("scores_for_audio_offsets requires managed reference attention")
                self._run_reference(ref_image_latents, timesteps, encoder_hidden_states)

            scores = []
            for offset_index in range(offset_count):
                audio_embedding = self.project_audio_tensor(audio_tensor_offsets[:, offset_index])
                scores.append(
                    self.score_from_prepared_condition(
                        noisy_latents=noisy_latents,
                        timesteps=timesteps,
                        face_emb=face_emb,
                        encoder_hidden_states=encoder_hidden_states,
                        mask_cond_fea=mask_cond_fea,
                        audio_embedding=audio_embedding,
                        full_mask=full_mask,
                        face_mask=face_mask,
                        lip_mask=lip_mask,
                        motion_scale=[1.0, 1.0, 1.0],
                        enable_grad=enable_grad,
                    )
                )
            return torch.stack(scores, dim=-1)
        finally:
            self.reference_control_reader.clear()
            self.reference_control_writer.clear()

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        payload = {
            "config": asdict(self.cfg),
            "reward_type": self.reward_type,
            "checkpoint_format": "trainable_only_v1"
            if self.cfg.save_trainable_only
            else "full_state_v1",
        }
        if self.cfg.save_trainable_only:
            payload["model_trainable"] = self.trainable_state_dict()
        else:
            payload["model"] = self.state_dict()
        torch.save(payload, os.path.join(path, "hallo2_lrm_reward.pt"))
