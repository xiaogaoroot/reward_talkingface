import gc
import os
import sys
import types
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def _group_norm(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    raise ValueError(f"Could not find a valid group count for {channels} channels")


class FeatureProjection3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            _group_norm(in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            _group_norm(out_channels),
            nn.SiLU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Hallo2ModuleBundle(nn.Module):
    def __init__(self, reference_unet, denoising_unet, face_locator, imageproj, audioproj):
        super().__init__()
        self.reference_unet = reference_unet
        self.denoising_unet = denoising_unet
        self.face_locator = face_locator
        self.imageproj = imageproj
        self.audioproj = audioproj


@dataclass
class Hallo2LRMRewardModelConfig:
    hallo2_root: str = "hallo2"
    hallo2_config: str = "configs/inference/long.yaml"
    audio_ckpt_dir: Optional[str] = None
    projection_dim: int = 768
    face_embed_dim: int = 512
    capture_down_indices: Tuple[int, int] = (0, 1)
    freeze_hallo2: bool = True
    save_trainable_only: bool = True
    video_condition_mode: str = "hallo2_conditioned"


class Hallo2LRMRewardModel(nn.Module):
    """LRM-style HALLO2 reward model.

    The frozen HALLO2 generator path extracts noisy-video features under the
    native ref/audio/mask conditions. Small projection heads learn the common
    reward embedding space.
    """

    def __init__(
        self,
        cfg: Hallo2LRMRewardModelConfig,
        hallo2_modules: Optional[Dict[str, object]] = None,
        manage_reference_attention: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.video_condition_mode = str(cfg.video_condition_mode).lower()
        if self.video_condition_mode in {"zt_t", "zt_t_only", "latent_t_only"}:
            self.video_condition_mode = "zt_t_only"
        elif self.video_condition_mode in {"hallo2", "hallo2_conditioned", "conditioned"}:
            self.video_condition_mode = "hallo2_conditioned"
        else:
            raise ValueError(
                "video_condition_mode must be one of: hallo2_conditioned, zt_t_only"
            )
        self.manage_reference_attention = (
            bool(manage_reference_attention)
            and self.video_condition_mode == "hallo2_conditioned"
        )
        self.projection_dim = int(cfg.projection_dim)
        self.face_embed_dim = int(cfg.face_embed_dim)
        self.capture_down_indices = tuple(int(x) for x in cfg.capture_down_indices)
        if len(self.capture_down_indices) != 2:
            raise ValueError("capture_down_indices must contain exactly two indices")

        if hallo2_modules is None:
            (
                self.vae,
                self.reference_unet,
                self.denoising_unet,
                self.face_locator,
                self.imageproj,
                self.audioproj,
                self.noise_scheduler,
                self.ReferenceAttentionControl,
            ) = self._build_hallo2_modules(cfg)
        else:
            self.vae = hallo2_modules["vae"]
            self.reference_unet = hallo2_modules["reference_unet"]
            self.denoising_unet = hallo2_modules["denoising_unet"]
            self.face_locator = hallo2_modules["face_locator"]
            self.imageproj = hallo2_modules["imageproj"]
            self.audioproj = hallo2_modules["audioproj"]
            self.noise_scheduler = hallo2_modules.get("noise_scheduler")
            self.ReferenceAttentionControl = hallo2_modules.get("ReferenceAttentionControl")
        self._patch_hallo_temporal_blocks()

        channels = tuple(int(x) for x in self.denoising_unet.config.block_out_channels)
        low_idx, mid_idx = self.capture_down_indices
        self.low_projection = FeatureProjection3D(channels[low_idx], self.projection_dim)
        self.mid_projection = FeatureProjection3D(channels[mid_idx], self.projection_dim)
        self.high_projection = FeatureProjection3D(channels[-1], self.projection_dim)
        self.video_projection = nn.Linear(self.projection_dim * 3, self.projection_dim, bias=False)
        nn.init.normal_(self.video_projection.weight, std=0.02)

        self.ref_projection = nn.Sequential(
            nn.LayerNorm(self.face_embed_dim),
            nn.Linear(self.face_embed_dim, self.projection_dim),
            nn.SiLU(),
            nn.LayerNorm(self.projection_dim),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)

        if self.manage_reference_attention:
            if self.ReferenceAttentionControl is None:
                raise ValueError("ReferenceAttentionControl is required when manage_reference_attention=True")
            self.reference_control_writer = self.ReferenceAttentionControl(
                self.reference_unet,
                do_classifier_free_guidance=False,
                mode="write",
                fusion_blocks="full",
            )
            self.reference_control_reader = self.ReferenceAttentionControl(
                self.denoising_unet,
                do_classifier_free_guidance=False,
                mode="read",
                fusion_blocks="full",
            )
        else:
            self.reference_control_writer = None
            self.reference_control_reader = None

        if cfg.freeze_hallo2:
            for module in (
                self.vae,
                self.reference_unet,
                self.denoising_unet,
                self.face_locator,
                self.imageproj,
                self.audioproj,
            ):
                module.requires_grad_(False)
                module.eval()

    @classmethod
    def from_shared_hallo2_modules(
        cls,
        cfg: Hallo2LRMRewardModelConfig,
        *,
        vae,
        reference_unet,
        denoising_unet,
        face_locator,
        imageproj,
        audioproj,
        noise_scheduler=None,
        ReferenceAttentionControl=None,
        manage_reference_attention: bool = False,
    ):
        modules = {
            "vae": vae,
            "reference_unet": reference_unet,
            "denoising_unet": denoising_unet,
            "face_locator": face_locator,
            "imageproj": imageproj,
            "audioproj": audioproj,
            "noise_scheduler": noise_scheduler,
            "ReferenceAttentionControl": ReferenceAttentionControl,
        }
        return cls(
            cfg,
            hallo2_modules=modules,
            manage_reference_attention=manage_reference_attention,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.freeze_hallo2:
            for module in (
                self.vae,
                self.reference_unet,
                self.denoising_unet,
                self.face_locator,
                self.imageproj,
                self.audioproj,
            ):
                module.eval()
        return self

    @classmethod
    def _build_hallo2_modules(cls, cfg: Hallo2LRMRewardModelConfig):
        repo_root = Path.cwd().resolve()
        hallo2_root = _resolve_path(repo_root, cfg.hallo2_root).resolve()
        if str(hallo2_root) not in sys.path:
            sys.path.insert(0, str(hallo2_root))

        from diffusers import AutoencoderKL, DDIMScheduler
        from omegaconf import OmegaConf

        from hallo.models.audio_proj import AudioProjModel
        from hallo.models.face_locator import FaceLocator
        from hallo.models.image_proj import ImageProjModel
        from hallo.models.mutual_self_attention import ReferenceAttentionControl
        from hallo.models.unet_2d_condition import UNet2DConditionModel
        from hallo.models.unet_3d import UNet3DConditionModel

        config_path = _resolve_path(hallo2_root, cfg.hallo2_config)
        config = OmegaConf.load(config_path)
        if cfg.audio_ckpt_dir is not None:
            config.audio_ckpt_dir = cfg.audio_ckpt_dir

        sched_kwargs = OmegaConf.to_container(config.noise_scheduler_kwargs)
        if bool(config.get("enable_zero_snr", False)):
            sched_kwargs.update(
                rescale_betas_zero_snr=True,
                timestep_spacing="trailing",
                prediction_type="v_prediction",
            )
        sched_kwargs.update({"beta_schedule": "scaled_linear"})
        noise_scheduler = DDIMScheduler(**sched_kwargs)

        base_model_path = _resolve_path(hallo2_root, config.base_model_path)
        motion_module_path = _resolve_path(hallo2_root, config.motion_module_path)
        vae_path = _resolve_path(hallo2_root, config.vae.model_path)
        audio_ckpt_dir = _resolve_path(hallo2_root, config.audio_ckpt_dir)

        vae = AutoencoderKL.from_pretrained(str(vae_path))
        reference_unet = UNet2DConditionModel.from_pretrained(str(base_model_path), subfolder="unet")
        denoising_unet = UNet3DConditionModel.from_pretrained_2d(
            str(base_model_path),
            str(motion_module_path),
            subfolder="unet",
            unet_additional_kwargs=OmegaConf.to_container(config.unet_additional_kwargs),
            use_landmark=False,
        )
        face_locator = FaceLocator(conditioning_embedding_channels=320)
        imageproj = ImageProjModel(
            cross_attention_dim=denoising_unet.config.cross_attention_dim,
            clip_embeddings_dim=int(cfg.face_embed_dim),
            clip_extra_context_tokens=4,
        )
        audioproj = AudioProjModel(
            seq_len=5,
            blocks=12,
            channels=768,
            intermediate_dim=512,
            output_dim=768,
            context_tokens=32,
        )

        bundle = _Hallo2ModuleBundle(reference_unet, denoising_unet, face_locator, imageproj, audioproj)
        checkpoint_path = audio_ckpt_dir / "net.pth"
        missing, unexpected = bundle.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        if missing or unexpected:
            raise RuntimeError(
                f"Failed to load HALLO2 net.pth: missing={missing}, unexpected={unexpected}"
            )
        reference_unet = bundle.reference_unet
        denoising_unet = bundle.denoising_unet
        face_locator = bundle.face_locator
        imageproj = bundle.imageproj
        audioproj = bundle.audioproj

        del bundle
        gc.collect()
        return (
            vae,
            reference_unet,
            denoising_unet,
            face_locator,
            imageproj,
            audioproj,
            noise_scheduler,
            ReferenceAttentionControl,
        )

    @property
    def hallo2_dtype(self) -> torch.dtype:
        try:
            return self.denoising_unet.dtype
        except AttributeError:
            return next(self.denoising_unet.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def cast_frozen_modules(self, dtype: torch.dtype) -> None:
        for module in (
            self.vae,
            self.reference_unet,
            self.denoising_unet,
            self.face_locator,
            self.imageproj,
            self.audioproj,
        ):
            module.to(dtype=dtype)

    def _patch_hallo_temporal_blocks(self) -> None:
        for module in self.denoising_unet.modules():
            if module.__class__.__name__ != "TemporalBasicTransformerBlock":
                continue
            if hasattr(module, "_hallo2_lrm_original_forward"):
                continue
            original_forward = module.forward

            def reward_forward(self, *args, _original_forward=original_forward, **kwargs):
                output = _original_forward(*args, **kwargs)
                if isinstance(output, tuple):
                    return output
                return output, []

            module._hallo2_lrm_original_forward = original_forward
            module.forward = types.MethodType(reward_forward, module)

    def encode_video_to_latents(self, pixel_values_vid: torch.Tensor) -> torch.Tensor:
        dtype = next(self.vae.parameters()).dtype
        device = next(self.vae.parameters()).device
        frames = pixel_values_vid.shape[1]
        pixel_values_vid = pixel_values_vid.to(device=device, dtype=dtype)
        flat = rearrange(pixel_values_vid, "b f c h w -> (b f) c h w")
        with torch.no_grad():
            latents = self.vae.encode(flat).latent_dist.sample()
        latents = rearrange(latents, "(b f) c h w -> b c f h w", f=frames)
        return latents * 0.18215

    def encode_ref_to_latents(self, pixel_values_ref_img: torch.Tensor) -> torch.Tensor:
        dtype = next(self.vae.parameters()).dtype
        device = next(self.vae.parameters()).device
        ref = pixel_values_ref_img.to(device=device, dtype=dtype)
        flat = rearrange(ref, "b f c h w -> (b f) c h w")
        with torch.no_grad():
            latents = self.vae.encode(flat).latent_dist.mean
        return latents * 0.18215

    @staticmethod
    def _attention_mask(mask, dtype: torch.dtype, device: torch.device):
        if isinstance(mask, list):
            return [rearrange(m.to(device=device), "b f 1 h w -> (b f) (h w)").to(dtype) for m in mask]
        return rearrange(mask.to(device=device), "b f 1 h w -> (b f) (h w)").to(dtype)

    def _prepare_condition(
        self,
        pixel_values_ref_img: torch.Tensor,
        face_emb: torch.Tensor,
        audio_tensor: torch.Tensor,
        pixel_values_mask: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        frames: int,
    ):
        dtype = self.hallo2_dtype
        device = next(self.denoising_unet.parameters()).device

        face_emb = face_emb.to(device=next(self.imageproj.parameters()).device, dtype=next(self.imageproj.parameters()).dtype)
        encoder_hidden_states = self.imageproj(face_emb)
        encoder_hidden_states = encoder_hidden_states.to(device=device, dtype=dtype)

        pixel_values_mask = pixel_values_mask.unsqueeze(1).to(device=next(self.face_locator.parameters()).device, dtype=next(self.face_locator.parameters()).dtype)
        pixel_values_mask = repeat(pixel_values_mask, "b f c h w -> b (repeat f) c h w", repeat=frames)
        pixel_values_mask = pixel_values_mask.transpose(1, 2)
        mask_cond_fea = self.face_locator(pixel_values_mask).to(device=device, dtype=dtype)

        audio_tensor = audio_tensor.to(device=next(self.audioproj.parameters()).device, dtype=next(self.audioproj.parameters()).dtype)
        audio_embedding = self.audioproj(audio_tensor).to(device=device, dtype=dtype)

        full_mask = self._attention_mask(pixel_values_full_mask, dtype, device)
        face_mask = self._attention_mask(pixel_values_face_mask, dtype, device)
        lip_mask = self._attention_mask(pixel_values_lip_mask, dtype, device)
        ref_image_latents = self.encode_ref_to_latents(pixel_values_ref_img).to(device=device, dtype=dtype)
        return encoder_hidden_states, mask_cond_fea, audio_embedding, full_mask, face_mask, lip_mask, ref_image_latents

    def _run_reference(self, ref_image_latents: torch.Tensor, timesteps: torch.Tensor, encoder_hidden_states: torch.Tensor):
        ref_timesteps = torch.zeros_like(timesteps, device=ref_image_latents.device)
        ref_timesteps = repeat(
            ref_timesteps,
            "b -> (repeat b)",
            repeat=ref_image_latents.size(0) // ref_timesteps.size(0),
        )
        self.reference_unet(
            ref_image_latents,
            ref_timesteps,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )
        self.reference_control_reader.update(self.reference_control_writer)

    def _time_embedding(self, sample: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.to(sample.device)
        if timesteps.ndim == 0:
            timesteps = timesteps[None]
        timesteps = timesteps.expand(sample.shape[0])
        t_emb = self.denoising_unet.time_proj(timesteps)
        t_emb = t_emb.to(dtype=self.hallo2_dtype, device=sample.device)
        return self.denoising_unet.time_embedding(t_emb)

    def _encode_unet_down_mid(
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
    ):
        sample = noisy_latents.to(device=next(self.denoising_unet.parameters()).device, dtype=self.hallo2_dtype)
        if bool(self.denoising_unet.config.center_input_sample):
            sample = 2 * sample - 1.0
        emb = self._time_embedding(sample, timesteps)
        sample = self.denoising_unet.conv_in(sample)
        if mask_cond_fea is not None:
            sample = sample + mask_cond_fea

        captured = {}
        for block_index, downsample_block in enumerate(self.denoising_unet.down_blocks):
            if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                output = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=None,
                    full_mask=full_mask,
                    face_mask=face_mask,
                    lip_mask=lip_mask,
                    audio_embedding=audio_embedding,
                    motion_scale=motion_scale,
                )
                sample = output[0] if isinstance(output, tuple) else output
            else:
                output = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    encoder_hidden_states=encoder_hidden_states,
                )
                sample = output[0] if isinstance(output, tuple) else output
            if block_index in self.capture_down_indices:
                captured[block_index] = sample

        low_idx, mid_idx = self.capture_down_indices
        if low_idx not in captured or mid_idx not in captured:
            raise RuntimeError("Failed to capture requested HALLO2 down-block features")

        high = self.denoising_unet.mid_block(
            sample,
            emb,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=None,
            full_mask=full_mask,
            face_mask=face_mask,
            lip_mask=lip_mask,
            audio_embedding=audio_embedding,
            motion_scale=motion_scale,
        )
        return captured[low_idx], captured[mid_idx], high

    @contextmanager
    def _without_reference_attention_hooks(self):
        restored_modules = []
        for module in self.denoising_unet.modules():
            original_forward = getattr(module, "_original_inner_forward", None)
            if original_forward is None:
                continue
            restored_modules.append((module, module.forward))
            module.forward = original_forward
        try:
            yield
        finally:
            for module, hooked_forward in restored_modules:
                module.forward = hooked_forward

    def _zero_attention_masks(
        self,
        batch_size: int,
        frames: int,
        height: int,
        width: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ):
        masks = []
        for level in range(4):
            level_height = max(1, height // (2 ** level))
            level_width = max(1, width // (2 ** level))
            masks.append(
                torch.zeros(
                    batch_size * frames,
                    level_height * level_width,
                    device=device,
                    dtype=dtype,
                )
            )
        return masks

    def _zero_condition_for_latents(self, noisy_latents: torch.Tensor):
        device = next(self.denoising_unet.parameters()).device
        dtype = self.hallo2_dtype
        batch_size, _, frames, height, width = noisy_latents.shape
        cross_attention_dim = int(self.denoising_unet.config.cross_attention_dim)
        encoder_hidden_states = torch.zeros(
            batch_size,
            4,
            cross_attention_dim,
            device=device,
            dtype=dtype,
        )
        audio_embedding = torch.zeros(
            batch_size,
            frames,
            int(getattr(self.audioproj, "context_tokens", 32)),
            int(getattr(self.audioproj, "output_dim", cross_attention_dim)),
            device=device,
            dtype=dtype,
        )
        return (
            encoder_hidden_states,
            None,
            audio_embedding,
            self._zero_attention_masks(
                batch_size,
                frames,
                height,
                width,
                dtype=dtype,
                device=device,
            ),
            self._zero_attention_masks(
                batch_size,
                frames,
                height,
                width,
                dtype=dtype,
                device=device,
            ),
            self._zero_attention_masks(
                batch_size,
                frames,
                height,
                width,
                dtype=dtype,
                device=device,
            ),
        )

    @staticmethod
    def _pool(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3, 4))

    def _project_video(self, low: torch.Tensor, mid: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        dtype = next(self.low_projection.parameters()).dtype
        low_feature = self._pool(self.low_projection(low.to(dtype=dtype)))
        mid_feature = self._pool(self.mid_projection(mid.to(dtype=dtype)))
        high_feature = self._pool(self.high_projection(high.to(dtype=dtype)))
        video_feature = self.video_projection(torch.cat([low_feature, mid_feature, high_feature], dim=-1))
        return F.normalize(video_feature.float(), dim=-1)

    def ref_features(self, face_emb: torch.Tensor) -> torch.Tensor:
        face_emb = face_emb.to(device=self.logit_scale.device, dtype=next(self.ref_projection.parameters()).dtype)
        return F.normalize(self.ref_projection(face_emb).float(), dim=-1)

    def video_features(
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
        motion_scale=None,
    ) -> torch.Tensor:
        if self.video_condition_mode == "zt_t_only":
            return self.video_features_from_prepared_condition(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                encoder_hidden_states=None,
                mask_cond_fea=None,
                audio_embedding=None,
                full_mask=None,
                face_mask=None,
                lip_mask=None,
                motion_scale=None,
                enable_grad=False,
            )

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
                    raise RuntimeError("video_features requires managed reference attention")
                self._run_reference(ref_image_latents, timesteps, encoder_hidden_states)
            return self.video_features_from_prepared_condition(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                mask_cond_fea=mask_cond_fea,
                audio_embedding=audio_embedding,
                full_mask=full_mask,
                face_mask=face_mask,
                lip_mask=lip_mask,
                motion_scale=motion_scale if motion_scale is not None else [1.0, 1.0, 1.0],
                enable_grad=False,
            )
        finally:
            self.reference_control_reader.clear()
            self.reference_control_writer.clear()

    def video_features_from_prepared_condition(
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
            if self.video_condition_mode == "zt_t_only":
                (
                    encoder_hidden_states,
                    mask_cond_fea,
                    audio_embedding,
                    full_mask,
                    face_mask,
                    lip_mask,
                ) = self._zero_condition_for_latents(noisy_latents)
                motion_scale = None
                with self._without_reference_attention_hooks():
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
            else:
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
        return self._project_video(low, mid, high)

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
        video_feature = self.video_features_from_prepared_condition(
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
        ref_feature = self.ref_features(face_emb)
        if video_feature.shape[0] != ref_feature.shape[0]:
            if video_feature.shape[0] % ref_feature.shape[0] != 0:
                raise ValueError(
                    "video/ref feature batch mismatch: "
                    f"{video_feature.shape[0]} vs {ref_feature.shape[0]}"
                )
            repeat = video_feature.shape[0] // ref_feature.shape[0]
            ref_feature = ref_feature.repeat_interleave(repeat, dim=0)
        return self.logit_scale.exp() * (video_feature * ref_feature).sum(dim=-1)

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
        video_feature = self.video_features(
            noisy_latents,
            timesteps,
            pixel_values_ref_img,
            face_emb,
            audio_tensor,
            pixel_values_mask,
            pixel_values_full_mask,
            pixel_values_face_mask,
            pixel_values_lip_mask,
        )
        ref_feature = self.ref_features(face_emb)
        return self.logit_scale.exp() * (video_feature * ref_feature).sum(dim=-1)

    def forward_pair(
        self,
        noisy_latents_pos: torch.Tensor,
        noisy_latents_neg: torch.Tensor,
        timesteps: torch.Tensor,
        pixel_values_ref_img: torch.Tensor,
        face_emb: torch.Tensor,
        audio_tensor: torch.Tensor,
        pixel_values_mask: torch.Tensor,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        return_features: bool = False,
    ):
        video_pos = self.video_features(
            noisy_latents_pos,
            timesteps,
            pixel_values_ref_img,
            face_emb,
            audio_tensor,
            pixel_values_mask,
            pixel_values_full_mask,
            pixel_values_face_mask,
            pixel_values_lip_mask,
        )
        video_neg = self.video_features(
            noisy_latents_neg,
            timesteps,
            pixel_values_ref_img,
            face_emb,
            audio_tensor,
            pixel_values_mask,
            pixel_values_full_mask,
            pixel_values_face_mask,
            pixel_values_lip_mask,
        )
        ref_feature = self.ref_features(face_emb)
        logit_scale = self.logit_scale.exp()
        score_pos = logit_scale * (video_pos * ref_feature).sum(dim=-1)
        score_neg = logit_scale * (video_neg * ref_feature).sum(dim=-1)
        if return_features:
            return score_pos, score_neg, video_pos, video_neg, ref_feature
        return score_pos, score_neg

    def trainable_state_dict(self) -> dict:
        trainable_names = {name for name, param in self.named_parameters() if param.requires_grad}
        return {
            name: tensor.detach().cpu()
            for name, tensor in self.state_dict().items()
            if name in trainable_names
        }

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        payload = {
            "config": asdict(self.cfg),
            "checkpoint_format": "trainable_only_v1"
            if self.cfg.save_trainable_only
            else "full_state_v1",
        }
        if self.cfg.save_trainable_only:
            payload["model_trainable"] = self.trainable_state_dict()
        else:
            payload["model"] = self.state_dict()
        torch.save(payload, os.path.join(path, "hallo2_lrm_reward.pt"))

    def load(self, path: str) -> None:
        checkpoint = torch.load(os.path.join(path, "hallo2_lrm_reward.pt"), map_location="cpu")
        if checkpoint.get("checkpoint_format") == "trainable_only_v1":
            self.load_state_dict(checkpoint["model_trainable"], strict=False)
        else:
            self.load_state_dict(checkpoint["model"], strict=True)
