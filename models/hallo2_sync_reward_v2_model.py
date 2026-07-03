import math
import os
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .hallo2_lrm_reward_model import (
    Hallo2LRMRewardModel,
    Hallo2LRMRewardModelConfig,
    _group_norm,
)


class SpatialProjection(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            _group_norm(in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=int(dilation),
            dilation=int(dilation),
        )
        self.output = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(
        self, value: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = value
        value = self.norm(value).transpose(1, 2)
        value = self.output(F.silu(self.conv(value))).transpose(1, 2)
        value = residual + value
        if valid_mask is not None:
            value = value * valid_mask.unsqueeze(-1).to(value.dtype)
        return value


class TemporalEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TemporalResidualBlock(channels, dilation) for dilation in (1, 2, 4)]
        )
        self.norm = nn.LayerNorm(channels)

    def forward(
        self, value: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for block in self.blocks:
            value = block(value, valid_mask)
        value = self.norm(value)
        if valid_mask is not None:
            value = value * valid_mask.unsqueeze(-1).to(value.dtype)
        return value


@dataclass
class Hallo2SyncRewardV2ModelConfig(Hallo2LRMRewardModelConfig):
    visual_layer_dim: int = 256
    sync_dim: int = 512
    mouth_dilation: int = 4
    wide_dilation: int = 8
    min_valid_pairs: int = 8
    negative_temperature: float = 0.05
    offsets: Sequence[int] = (-8, -6, -4, -2, 0, 2, 4, 6, 8)


class Hallo2SyncRewardV2Model(Hallo2LRMRewardModel):
    """Visual-only HALLO2 reward with explicit audio-video offset correlation."""

    reward_type = "sync_reward_v2"
    requires_audio_context = True

    def __init__(self, cfg: Hallo2SyncRewardV2ModelConfig, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.cfg = cfg
        self.offsets = tuple(int(offset) for offset in cfg.offsets)
        if self.offsets.count(0) != 1:
            raise ValueError("sync v2 offsets must contain exactly one zero")
        self.aligned_offset_index = self.offsets.index(0)
        self.max_abs_offset = max(abs(offset) for offset in self.offsets)

        # The v1 identity projections are not part of the v2 checkpoint.
        del self.low_projection
        del self.mid_projection
        del self.high_projection
        del self.video_projection
        del self.ref_projection
        del self.logit_scale

        channels = tuple(int(x) for x in self.denoising_unet.config.block_out_channels)
        low_idx, mid_idx = self.capture_down_indices
        layer_dim = int(cfg.visual_layer_dim)
        sync_dim = int(cfg.sync_dim)
        self.visual_projections = nn.ModuleList(
            [
                SpatialProjection(channels[low_idx], layer_dim),
                SpatialProjection(channels[mid_idx], layer_dim),
                SpatialProjection(channels[-1], layer_dim),
            ]
        )
        self.visual_fusion = nn.Sequential(
            nn.LayerNorm(layer_dim * 4 * 3),
            nn.Linear(layer_dim * 4 * 3, sync_dim),
            nn.SiLU(),
        )
        self.visual_temporal = TemporalEncoder(sync_dim)

        audio_dim = int(self.denoising_unet.config.cross_attention_dim)
        self.audio_projection = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, sync_dim),
            nn.SiLU(),
        )
        self.audio_temporal = TemporalEncoder(sync_dim)

    @staticmethod
    def _run_visual_down_block(
        block,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        for resnet, attention, motion_module in zip(
            block.resnets, block.attentions, block.motion_modules
        ):
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attention(
                hidden_states, encoder_hidden_states=encoder_hidden_states
            ).sample
            if motion_module is not None:
                hidden_states = motion_module(
                    hidden_states.contiguous(
                        memory_format=torch.contiguous_format
                    ),
                    encoder_hidden_states=encoder_hidden_states,
                ).contiguous(memory_format=torch.contiguous_format)
        if block.downsamplers is not None:
            for downsampler in block.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states

    @staticmethod
    def _run_visual_mid_block(
        block,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = block.resnets[0](hidden_states, temb)
        for attention, resnet, motion_module in zip(
            block.attentions, block.resnets[1:], block.motion_modules
        ):
            hidden_states, motion_frame = attention(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )
            motion_frames = None
            if len(motion_frame[0]) > 0:
                motion_frames = motion_frame[0][0]
                motion_frames = rearrange(
                    motion_frames,
                    "b f (d1 d2) c -> b c f d1 d2",
                    d1=hidden_states.size(-1),
                )
            if motion_module is not None:
                if motion_frames is not None:
                    motion_frames = motion_frames.to(
                        device=hidden_states.device, dtype=hidden_states.dtype
                    )
                    motion_count = motion_frames.shape[2]
                    hidden_states = torch.cat(
                        [motion_frames, hidden_states], dim=2
                    ).contiguous(memory_format=torch.contiguous_format)
                else:
                    motion_count = 0
                hidden_states = motion_module(
                    hidden_states.contiguous(
                        memory_format=torch.contiguous_format
                    ),
                    encoder_hidden_states=encoder_hidden_states,
                ).contiguous(memory_format=torch.contiguous_format)
                hidden_states = hidden_states[:, :, motion_count:].contiguous(
                    memory_format=torch.contiguous_format
                )
            hidden_states = resnet(hidden_states, temb)
        return hidden_states

    def _encode_visual_only_down_mid(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
    ):
        sample = noisy_latents.to(
            device=next(self.denoising_unet.parameters()).device,
            dtype=self.hallo2_dtype,
        ).contiguous(memory_format=torch.contiguous_format)
        if bool(self.denoising_unet.config.center_input_sample):
            sample = 2 * sample - 1.0
        temb = self._time_embedding(sample, timesteps)
        sample = (
            self.denoising_unet.conv_in(sample) + mask_cond_fea
        ).contiguous(memory_format=torch.contiguous_format)

        captured = {}
        for block_index, block in enumerate(self.denoising_unet.down_blocks):
            if hasattr(block, "has_cross_attention") and block.has_cross_attention:
                sample = self._run_visual_down_block(
                    block, sample, temb, encoder_hidden_states
                )
            else:
                output = block(
                    hidden_states=sample,
                    temb=temb,
                    encoder_hidden_states=encoder_hidden_states,
                )
                sample = output[0] if isinstance(output, tuple) else output
            if block_index in self.capture_down_indices:
                captured[block_index] = sample

        low_idx, mid_idx = self.capture_down_indices
        high = self._run_visual_mid_block(
            self.denoising_unet.mid_block,
            sample,
            temb,
            encoder_hidden_states,
        )
        return captured[low_idx], captured[mid_idx], high

    def _prepare_visual_condition(
        self,
        pixel_values_ref_img: torch.Tensor,
        face_emb: torch.Tensor,
        pixel_values_mask: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        frames: int,
    ):
        dtype = self.hallo2_dtype
        device = next(self.denoising_unet.parameters()).device
        face_emb = face_emb.to(
            device=next(self.imageproj.parameters()).device,
            dtype=next(self.imageproj.parameters()).dtype,
        )
        encoder_hidden_states = self.imageproj(face_emb).to(
            device=device, dtype=dtype
        )
        pixel_values_mask = pixel_values_mask.unsqueeze(1).to(
            device=next(self.face_locator.parameters()).device,
            dtype=next(self.face_locator.parameters()).dtype,
        )
        pixel_values_mask = repeat(
            pixel_values_mask,
            "b f c h w -> b (repeat f) c h w",
            repeat=frames,
        ).transpose(1, 2)
        mask_cond_fea = self.face_locator(pixel_values_mask).to(
            device=device, dtype=dtype
        )
        full_mask = self._attention_mask(pixel_values_full_mask, dtype, device)
        face_mask = self._attention_mask(pixel_values_face_mask, dtype, device)
        lip_mask = self._attention_mask(pixel_values_lip_mask, dtype, device)
        ref_image_latents = self.encode_ref_to_latents(pixel_values_ref_img).to(
            device=device, dtype=dtype
        )
        return (
            encoder_hidden_states,
            mask_cond_fea,
            full_mask,
            face_mask,
            lip_mask,
            ref_image_latents,
        )

    @staticmethod
    def _flat_mask_to_map(
        flat_mask: torch.Tensor, batch_size: int, frames: int
    ) -> torch.Tensor:
        side = int(math.sqrt(flat_mask.shape[-1]))
        if side * side != flat_mask.shape[-1]:
            raise ValueError(f"Mask is not square: {tuple(flat_mask.shape)}")
        return flat_mask.reshape(batch_size, frames, 1, side, side).permute(
            0, 2, 1, 3, 4
        )

    @staticmethod
    def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
        if radius <= 0:
            return mask
        batch, channels, frames, height, width = mask.shape
        flat = mask.permute(0, 2, 1, 3, 4).reshape(
            batch * frames, channels, height, width
        )
        flat = F.max_pool2d(
            flat, kernel_size=2 * int(radius) + 1, stride=1, padding=int(radius)
        )
        return flat.reshape(batch, frames, channels, height, width).permute(
            0, 2, 1, 3, 4
        )

    @staticmethod
    def _resize_mask(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        batch, channels, frames, height, width = mask.shape
        flat = mask.permute(0, 2, 1, 3, 4).reshape(
            batch * frames, channels, height, width
        )
        flat = F.interpolate(flat.float(), size=size, mode="bilinear", align_corners=False)
        return flat.reshape(batch, frames, channels, *size).permute(0, 2, 1, 3, 4)

    @staticmethod
    def _weighted_pool(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(device=value.device, dtype=value.dtype)
        denominator = mask.sum(dim=(-1, -2)).clamp_min(1.0e-6)
        pooled = (value * mask).sum(dim=(-1, -2)) / denominator
        empty = mask.sum(dim=(-1, -2)) <= 1.0e-6
        fallback = value.mean(dim=(-1, -2))
        return torch.where(empty.expand_as(pooled), fallback, pooled).transpose(1, 2)

    def _roi_masks(
        self,
        lip_mask,
        face_mask,
        batch_size: int,
        frames: int,
    ):
        lip_base = self._flat_mask_to_map(lip_mask[0], batch_size, frames)
        face_base = self._flat_mask_to_map(face_mask[0], batch_size, frames)
        core = lip_base.clamp(0, 1)
        mouth = self._dilate(core, int(self.cfg.mouth_dilation)).clamp(0, 1)
        wide_face = (
            self._dilate(core, int(self.cfg.wide_dilation)).clamp(0, 1)
            * face_base.clamp(0, 1)
        )
        wide = torch.maximum(mouth, wide_face)
        return core, mouth, wide

    def _project_visual_features(
        self,
        features,
        lip_mask,
        face_mask,
        video_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, frames = features[0].shape[:3]
        core, mouth, wide = self._roi_masks(
            lip_mask, face_mask, batch_size, frames
        )
        pooled_layers = []
        for value, projection in zip(features, self.visual_projections):
            value = projection(
                value.to(dtype=next(projection.parameters()).dtype)
            )
            layer_core = self._resize_mask(core, value.shape[-2:])
            layer_mouth = self._resize_mask(mouth, value.shape[-2:])
            layer_wide = self._resize_mask(wide, value.shape[-2:])
            delta = torch.zeros_like(value)
            delta[:, :, 1:] = value[:, :, 1:] - value[:, :, :-1]
            pooled_layers.extend(
                [
                    self._weighted_pool(value, layer_core),
                    self._weighted_pool(value, layer_mouth),
                    self._weighted_pool(delta, layer_mouth),
                    self._weighted_pool(delta, layer_wide),
                ]
            )
        value = self.visual_fusion(torch.cat(pooled_layers, dim=-1))
        value = self.visual_temporal(value, video_valid_mask)
        return F.normalize(value.float(), dim=-1)

    def visual_features_from_prepared_condition(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        face_mask,
        lip_mask,
        video_valid_mask: torch.Tensor,
        enable_grad: bool = False,
    ) -> torch.Tensor:
        grad_context = torch.enable_grad() if enable_grad else torch.no_grad()
        with grad_context:
            features = self._encode_visual_only_down_mid(
                noisy_latents,
                timesteps,
                encoder_hidden_states,
                mask_cond_fea,
            )
        return self._project_visual_features(
            features, lip_mask, face_mask, video_valid_mask
        )

    def audio_features(
        self,
        audio_context: torch.Tensor,
        audio_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if audio_context.ndim == 5:
            audio_context = audio_context.to(
                device=next(self.audioproj.parameters()).device,
                dtype=next(self.audioproj.parameters()).dtype,
            )
            with torch.no_grad():
                audio_context = self.audioproj(audio_context)
        if audio_context.ndim != 4:
            raise ValueError(
                "audio context must be raw [B,L,5,12,768] or projected [B,L,N,768]"
            )
        pooled = audio_context.mean(dim=2).to(
            device=next(self.audio_projection.parameters()).device,
            dtype=next(self.audio_projection.parameters()).dtype,
        )
        value = self.audio_projection(pooled)
        value = value * audio_valid_mask.unsqueeze(-1).to(value.dtype)
        value = self.audio_temporal(value, audio_valid_mask)
        return F.normalize(value.float(), dim=-1)

    def correlate_features(
        self,
        visual_feature: torch.Tensor,
        audio_feature: torch.Tensor,
        audio_valid_mask: torch.Tensor,
        video_valid_mask: torch.Tensor,
    ) -> dict:
        batch_size, frames, _ = visual_feature.shape
        context_length = audio_feature.shape[1]
        expected = frames + 2 * self.max_abs_offset
        if context_length != expected:
            raise ValueError(
                f"sync v2 requires audio context length {expected}, got {context_length}"
            )

        curves = []
        pair_counts = []
        valid_offsets = []
        for offset in self.offsets:
            indices = (
                self.max_abs_offset
                + torch.arange(frames, device=visual_feature.device)
                + int(offset)
            )
            selected_audio = audio_feature[:, indices]
            pair_mask = (
                video_valid_mask.bool()
                & audio_valid_mask[:, indices].bool()
            )
            similarity = (visual_feature * selected_audio).sum(dim=-1)
            count = pair_mask.sum(dim=-1)
            score = (
                similarity * pair_mask.to(similarity.dtype)
            ).sum(dim=-1) / count.clamp_min(1).to(similarity.dtype)
            curves.append(score)
            pair_counts.append(count)
            valid_offsets.append(count >= int(self.cfg.min_valid_pairs))

        correlation_curve = torch.stack(curves, dim=-1)
        valid_pair_count = torch.stack(pair_counts, dim=-1)
        valid_offset_mask = torch.stack(valid_offsets, dim=-1)
        if not valid_offset_mask[:, self.aligned_offset_index].all():
            raise ValueError("Aligned offset does not contain enough valid pairs")
        local_similarity = torch.einsum(
            "btd,bld->btl", visual_feature, audio_feature
        )
        return {
            "correlation_curve": correlation_curve,
            "valid_offset_mask": valid_offset_mask,
            "valid_pair_count": valid_pair_count,
            "local_similarity": local_similarity,
        }

    def relative_reward(
        self,
        correlation_curve: torch.Tensor,
        valid_offset_mask: torch.Tensor,
    ) -> torch.Tensor:
        aligned = correlation_curve[:, self.aligned_offset_index]
        negative_mask = valid_offset_mask.clone()
        negative_mask[:, self.aligned_offset_index] = False
        if not negative_mask.any(dim=-1).all():
            raise ValueError("No valid negative offsets for sync v2 reward")
        temperature = max(float(self.cfg.negative_temperature), 1.0e-6)
        values = (correlation_curve / temperature).masked_fill(
            ~negative_mask, float("-inf")
        )
        count = negative_mask.sum(dim=-1).to(correlation_curve.dtype)
        negative = temperature * (
            torch.logsumexp(values, dim=-1) - count.log()
        )
        return aligned - negative

    def forward_from_prepared_condition(
        self,
        *,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        mask_cond_fea: torch.Tensor,
        face_mask,
        lip_mask,
        reward_audio_context: torch.Tensor,
        reward_audio_valid_mask: torch.Tensor,
        reward_video_valid_mask: torch.Tensor,
        enable_grad: bool = False,
    ) -> dict:
        visual_feature = self.visual_features_from_prepared_condition(
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            encoder_hidden_states=encoder_hidden_states,
            mask_cond_fea=mask_cond_fea,
            face_mask=face_mask,
            lip_mask=lip_mask,
            video_valid_mask=reward_video_valid_mask,
            enable_grad=enable_grad,
        )
        audio_feature = self.audio_features(
            reward_audio_context, reward_audio_valid_mask
        )
        output = self.correlate_features(
            visual_feature,
            audio_feature,
            reward_audio_valid_mask,
            reward_video_valid_mask,
        )
        output["visual_feature"] = visual_feature
        output["audio_feature"] = audio_feature
        output["reward"] = self.relative_reward(
            output["correlation_curve"], output["valid_offset_mask"]
        )
        return output

    def forward_batch(
        self,
        *,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        batch: dict,
        enable_grad: bool = False,
    ) -> dict:
        frames = noisy_latents.shape[2]
        try:
            with torch.no_grad():
                condition = self._prepare_visual_condition(
                    batch["pixel_values_ref_img"],
                    batch["face_emb"],
                    batch["pixel_values_mask"],
                    batch["pixel_values_full_mask"],
                    batch["pixel_values_face_mask"],
                    batch["pixel_values_lip_mask"],
                    frames,
                )
                (
                    encoder_hidden_states,
                    mask_cond_fea,
                    _full_mask,
                    face_mask,
                    lip_mask,
                    ref_image_latents,
                ) = condition
                if not self.manage_reference_attention:
                    raise RuntimeError("forward_batch requires managed reference attention")
                self._run_reference(
                    ref_image_latents, timesteps, encoder_hidden_states
                )
            return self.forward_from_prepared_condition(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                mask_cond_fea=mask_cond_fea,
                face_mask=face_mask,
                lip_mask=lip_mask,
                reward_audio_context=batch["audio_tensor_context"],
                reward_audio_valid_mask=batch["audio_valid_mask"],
                reward_video_valid_mask=batch["video_valid_mask"],
                enable_grad=enable_grad,
            )
        finally:
            self.reference_control_reader.clear()
            self.reference_control_writer.clear()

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
        reward_audio_context: torch.Tensor | None = None,
        reward_audio_valid_mask: torch.Tensor | None = None,
        reward_video_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del face_emb, audio_embedding, full_mask, motion_scale
        if (
            reward_audio_context is None
            or reward_audio_valid_mask is None
            or reward_video_valid_mask is None
        ):
            raise ValueError(
                "sync_reward_v2 requires full reward audio context and valid masks"
            )
        output = self.forward_from_prepared_condition(
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            encoder_hidden_states=encoder_hidden_states,
            mask_cond_fea=mask_cond_fea,
            face_mask=face_mask,
            lip_mask=lip_mask,
            reward_audio_context=reward_audio_context,
            reward_audio_valid_mask=reward_audio_valid_mask,
            reward_video_valid_mask=reward_video_valid_mask,
            enable_grad=enable_grad,
        )
        return output["reward"]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        payload = {
            "config": asdict(self.cfg),
            "reward_type": self.reward_type,
            "requires_audio_context": True,
            "checkpoint_format": (
                "trainable_only_v1"
                if self.cfg.save_trainable_only
                else "full_state_v1"
            ),
        }
        if self.cfg.save_trainable_only:
            payload["model_trainable"] = self.trainable_state_dict()
        else:
            payload["model"] = self.state_dict()
        torch.save(payload, os.path.join(path, "hallo2_lrm_reward.pt"))
