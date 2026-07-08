#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf
from PIL import Image
from pydub import AudioSegment

REPO_ROOT = Path(__file__).resolve().parents[2]
HALLO2_ROOT = REPO_ROOT / "hallo2"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HALLO2_ROOT) not in sys.path:
    sys.path.insert(0, str(HALLO2_ROOT))

from hallo.datasets.audio_processor import AudioProcessor
from hallo.datasets.image_processor import ImageProcessor
from hallo.models.audio_proj import AudioProjModel
from hallo.models.face_locator import FaceLocator
from hallo.models.image_proj import ImageProjModel
from hallo.models.unet_2d_condition import UNet2DConditionModel
from hallo.models.unet_3d import UNet3DConditionModel
from hallo.utils.config import filter_non_none
from hallo.utils.util import merge_videos, tensor_to_video_batch

from hallo2_lrm_reward.inference import RewardGuidanceConfig, RewardGuidedFaceAnimatePipeline
from hallo2_lrm_reward.models import (
    Hallo2LRMRewardModel,
    Hallo2LRMRewardModelConfig,
    Hallo2SyncRewardModel,
    Hallo2SyncRewardModelConfig,
    Hallo2SyncRewardV2Model,
    Hallo2SyncRewardV2ModelConfig,
)


def _patch_cv2_png_writer() -> None:
    original_imwrite = cv2.imwrite

    def imwrite(path, image, params=None):
        if str(path).lower().endswith(".png"):
            array = np.asarray(image)
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            Image.fromarray(array).save(path)
            return True
        if params is None:
            return original_imwrite(path, image)
        return original_imwrite(path, image, params)

    cv2.imwrite = imwrite


class Net(nn.Module):
    def __init__(self, reference_unet, denoising_unet, face_locator, imageproj, audioproj):
        super().__init__()
        self.reference_unet = reference_unet
        self.denoising_unet = denoising_unet
        self.face_locator = face_locator
        self.imageproj = imageproj
        self.audioproj = audioproj

    def forward(self):
        return None


def _resolve_existing_or_hallo2(value: str) -> str:
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path.resolve())
    return str((HALLO2_ROOT / path).resolve())


def _resolve_existing_or_repo(value: str) -> str:
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path.resolve())
    return str((REPO_ROOT / path).resolve())


def process_audio_emb(audio_emb):
    concatenated_tensors = []
    for i in range(audio_emb.shape[0]):
        vectors = [audio_emb[max(min(i + j, audio_emb.shape[0] - 1), 0)] for j in range(-2, 3)]
        concatenated_tensors.append(torch.stack(vectors, dim=0))
    return torch.stack(concatenated_tensors, dim=0)


def build_reward_audio_context(
    audio_emb: torch.Tensor,
    *,
    chunk_start: int,
    clip_length: int,
    valid_audio_length: int,
    max_abs_offset: int = 8,
):
    context_length = int(clip_length) + 2 * int(max_abs_offset)
    indices = (
        torch.arange(context_length)
        + int(chunk_start)
        - int(max_abs_offset)
    )
    valid = (indices >= 0) & (indices < int(valid_audio_length))
    clamped = indices.clamp(0, max(int(audio_emb.shape[0]) - 1, 0)).long()
    context = audio_emb[clamped].clone()
    context[~valid] = 0
    video_indices = torch.arange(int(clip_length)) + int(chunk_start)
    video_valid = video_indices < int(valid_audio_length)
    return (
        context.unsqueeze(0),
        valid.unsqueeze(0),
        video_valid.unsqueeze(0),
    )


def cut_audio(audio_path, save_dir, length=60):
    audio = AudioSegment.from_wav(audio_path)
    segment_length = length * 1000
    num_segments = len(audio) // segment_length + (1 if len(audio) % segment_length != 0 else 0)
    os.makedirs(save_dir, exist_ok=True)

    audio_list = []
    for i in range(num_segments):
        start_time = i * segment_length
        end_time = min((i + 1) * segment_length, len(audio))
        segment = audio[start_time:end_time]
        path = f"{save_dir}/segment_{i + 1}.wav"
        audio_list.append(path)
        segment.export(path, format="wav")
    return audio_list


def _weight_dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def _resolve_hallo2_paths(config):
    config.source_image = _resolve_existing_or_hallo2(config.source_image)
    config.driving_audio = _resolve_existing_or_hallo2(config.driving_audio)
    config.save_path = _resolve_existing_or_hallo2(config.save_path)
    config.audio_ckpt_dir = _resolve_existing_or_hallo2(config.audio_ckpt_dir)
    config.base_model_path = _resolve_existing_or_hallo2(config.base_model_path)
    config.motion_module_path = _resolve_existing_or_hallo2(config.motion_module_path)
    config.face_analysis.model_path = _resolve_existing_or_hallo2(config.face_analysis.model_path)
    config.wav2vec.model_path = _resolve_existing_or_hallo2(config.wav2vec.model_path)
    config.audio_separator.model_path = _resolve_existing_or_hallo2(config.audio_separator.model_path)
    config.vae.model_path = _resolve_existing_or_hallo2(config.vae.model_path)


def _build_reward_model(reward_checkpoint: str, net: Net, pipeline, scheduler, device: torch.device):
    checkpoint_dir = Path(_resolve_existing_or_repo(reward_checkpoint))
    checkpoint_file = checkpoint_dir / "hallo2_lrm_reward.pt"
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Missing reward checkpoint: {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    reward_type = str(checkpoint.get("reward_type", "identity_reward")).lower()
    if reward_type == "sync_reward_v2":
        reward_cls = Hallo2SyncRewardV2Model
        reward_cfg = Hallo2SyncRewardV2ModelConfig(**checkpoint["config"])
    elif reward_type == "sync_reward_v1":
        reward_cls = Hallo2SyncRewardModel
        reward_cfg = Hallo2SyncRewardModelConfig(**checkpoint["config"])
    else:
        reward_cls = Hallo2LRMRewardModel
        reward_cfg = Hallo2LRMRewardModelConfig(**checkpoint["config"])
    reward_model = reward_cls.from_shared_hallo2_modules(
        reward_cfg,
        vae=pipeline.vae,
        reference_unet=net.reference_unet,
        denoising_unet=net.denoising_unet,
        face_locator=net.face_locator,
        imageproj=net.imageproj,
        audioproj=net.audioproj,
        noise_scheduler=scheduler,
        manage_reference_attention=False,
    )
    reward_model.load(str(checkpoint_dir))
    reward_model.to(device=device)
    reward_model.eval()
    for param in reward_model.parameters():
        param.requires_grad_(False)
    print(f"loaded {reward_type} checkpoint from {checkpoint_dir}")
    return reward_model


def inference_process(args: argparse.Namespace):
    _patch_cv2_png_writer()
    cli_args = filter_non_none(vars(args))
    config_path = Path(args.config)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = HALLO2_ROOT / config_path
    config = OmegaConf.load(config_path)
    config = OmegaConf.merge(config, cli_args)
    _resolve_hallo2_paths(config)

    source_image_path = config.source_image
    driving_audio_path = config.driving_audio
    save_path = os.path.join(config.save_path, Path(source_image_path).stem)
    save_seg_path = os.path.join(save_path, "seg_video")
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(save_seg_path, exist_ok=True)
    print("save path: ", save_path)

    motion_scale = [config.pose_weight, config.face_weight, config.lip_weight]
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    weight_dtype = _weight_dtype(str(config.weight_dtype))

    img_size = (config.data.source_image.width, config.data.source_image.height)
    clip_length = config.data.n_sample_frames
    with ImageProcessor(img_size, config.face_analysis.model_path) as image_processor:
        source_image_pixels, source_image_face_region, source_image_face_emb, \
            source_image_full_mask, source_image_face_mask, source_image_lip_mask = image_processor.preprocess(
                source_image_path, save_path, config.face_expand_ratio
            )

    sample_rate = config.data.driving_audio.sample_rate
    assert sample_rate == 16000, "audio sample rate must be 16000"
    fps = config.data.export_video.fps
    wav2vec_only_last_features = config.wav2vec.features == "last"
    audio_separator_model_file = config.audio_separator.model_path

    if config.use_cut:
        audio_list = cut_audio(
            driving_audio_path,
            os.path.join(save_path, f"seg-long-{Path(driving_audio_path).stem}"),
        )
        audio_emb_list = []
        processed_length = 0
        audio_processor = AudioProcessor(
            sample_rate,
            fps,
            config.wav2vec.model_path,
            wav2vec_only_last_features,
            os.path.dirname(audio_separator_model_file),
            os.path.basename(audio_separator_model_file),
            os.path.join(save_path, "audio_preprocess"),
        )
        for idx, audio_path in enumerate(audio_list):
            padding = (idx + 1) == len(audio_list)
            emb, length = audio_processor.preprocess(
                audio_path,
                clip_length,
                padding=padding,
                processed_length=processed_length,
            )
            audio_emb_list.append(emb)
            processed_length += length
        audio_emb = torch.cat(audio_emb_list)
        audio_length = processed_length
    else:
        with AudioProcessor(
            sample_rate,
            fps,
            config.wav2vec.model_path,
            wav2vec_only_last_features,
            os.path.dirname(audio_separator_model_file),
            os.path.basename(audio_separator_model_file),
            os.path.join(save_path, "audio_preprocess"),
        ) as audio_processor:
            audio_emb, audio_length = audio_processor.preprocess(driving_audio_path, clip_length)

    sched_kwargs = OmegaConf.to_container(config.noise_scheduler_kwargs)
    if config.enable_zero_snr:
        sched_kwargs.update(
            rescale_betas_zero_snr=True,
            timestep_spacing="trailing",
            prediction_type="v_prediction",
        )
    val_noise_scheduler = DDIMScheduler(**sched_kwargs)

    vae = AutoencoderKL.from_pretrained(config.vae.model_path)
    reference_unet = UNet2DConditionModel.from_pretrained(config.base_model_path, subfolder="unet")
    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        config.base_model_path,
        config.motion_module_path,
        subfolder="unet",
        unet_additional_kwargs=OmegaConf.to_container(config.unet_additional_kwargs),
        use_landmark=False,
    )
    face_locator = FaceLocator(conditioning_embedding_channels=320)
    image_proj = ImageProjModel(
        cross_attention_dim=denoising_unet.config.cross_attention_dim,
        clip_embeddings_dim=512,
        clip_extra_context_tokens=4,
    )
    audio_proj = AudioProjModel(
        seq_len=5,
        blocks=12,
        channels=768,
        intermediate_dim=512,
        output_dim=768,
        context_tokens=32,
    ).to(device=device, dtype=weight_dtype)

    vae.requires_grad_(False)
    image_proj.requires_grad_(False)
    reference_unet.requires_grad_(False)
    denoising_unet.requires_grad_(False)
    face_locator.requires_grad_(False)
    audio_proj.requires_grad_(False)
    reference_unet.enable_gradient_checkpointing()
    denoising_unet.enable_gradient_checkpointing()

    net = Net(reference_unet, denoising_unet, face_locator, image_proj, audio_proj)
    missing, unexpected = net.load_state_dict(
        torch.load(os.path.join(config.audio_ckpt_dir, "net.pth"), map_location="cpu")
    )
    assert len(missing) == 0 and len(unexpected) == 0, "Fail to load correct checkpoint."
    print("loaded weight from ", os.path.join(config.audio_ckpt_dir, "net.pth"))

    pipeline = RewardGuidedFaceAnimatePipeline(
        vae=vae,
        reference_unet=net.reference_unet,
        denoising_unet=net.denoising_unet,
        face_locator=net.face_locator,
        scheduler=val_noise_scheduler,
        image_proj=net.imageproj,
    )
    pipeline.to(device=device, dtype=weight_dtype)

    disable_reward_guidance = bool(config.get("disable_reward_guidance", False))
    reward_guidance_scale = float(config.get("reward_guidance_scale", 0.01))
    sync_reward_scale = float(config.get("sync_reward_scale", 0.0))
    reward_lookahead_scale = float(config.get("reward_lookahead_scale", 0.0))
    reward_lookahead_sync_scale = float(config.get("reward_lookahead_sync_scale", 0.0))
    reward_checkpoint = str(
        config.get(
            "reward_checkpoint",
            "hallo2_lrm_reward/outputs/hdtf_identity_reward_v1_heldout/final",
        )
    )
    sync_reward_checkpoint = str(config.get("sync_reward_checkpoint", ""))
    reward_model = None
    if (
        not disable_reward_guidance
        and (reward_guidance_scale != 0 or reward_lookahead_scale != 0)
    ):
        reward_model = _build_reward_model(
            reward_checkpoint,
            net,
            pipeline,
            val_noise_scheduler,
            device,
        )
    sync_reward_model = None
    if (
        not disable_reward_guidance
        and (sync_reward_scale != 0 or reward_lookahead_sync_scale != 0)
    ):
        if not sync_reward_checkpoint.strip():
            raise ValueError("sync_reward_checkpoint is required when sync reward guidance is enabled")
        sync_reward_model = _build_reward_model(
            sync_reward_checkpoint,
            net,
            pipeline,
            val_noise_scheduler,
            device,
        )
    default_reward_start_t = (
        80
        if any(
            getattr(model, "reward_type", "") == "sync_reward_v2"
            for model in (reward_model, sync_reward_model)
            if model is not None
        )
        else 200
    )
    reward_guidance_config = RewardGuidanceConfig(
        scale=reward_guidance_scale,
        sync_scale=sync_reward_scale,
        start_t=int(config.get("reward_guidance_start_t", default_reward_start_t)),
        end_t=int(config.get("reward_guidance_end_t", 1)),
        every_n=int(config.get("reward_guidance_every_n", 1)),
        max_delta_rms=float(config.get("reward_guidance_max_delta_rms", 0.03)),
        log_score_after=bool(config.get("reward_guidance_log_score_after", True)),
        lookahead_scale=reward_lookahead_scale,
        lookahead_sync_scale=reward_lookahead_sync_scale,
        lookahead_start_t=int(config.get("reward_lookahead_start_t", 999)),
        lookahead_end_t=int(config.get("reward_lookahead_end_t", 201)),
        lookahead_every_n=int(config.get("reward_lookahead_every_n", 4)),
        lookahead_probe_t=int(config.get("reward_lookahead_probe_t", 74)),
        lookahead_max_delta_rms=float(
            config.get("reward_lookahead_max_delta_rms", 0.01)
        ),
        lookahead_recompute_noise_pred=bool(
            config.get("reward_lookahead_recompute_noise_pred", True)
        ),
        gradient_fusion=str(config.get("reward_gradient_fusion", "sum")),
        pcgrad_eps=float(config.get("reward_pcgrad_eps", 1.0e-8)),
    )

    audio_emb = process_audio_emb(audio_emb)
    source_image_pixels = source_image_pixels.unsqueeze(0)
    source_image_face_region = source_image_face_region.unsqueeze(0)
    source_image_face_emb = torch.tensor(source_image_face_emb.reshape(1, -1))
    source_image_full_mask = [mask.repeat(clip_length, 1) for mask in source_image_full_mask]
    source_image_face_mask = [mask.repeat(clip_length, 1) for mask in source_image_face_mask]
    source_image_lip_mask = [mask.repeat(clip_length, 1) for mask in source_image_lip_mask]

    times = audio_emb.shape[0] // clip_length
    total_audio_length = audio_length
    tensor_result = []
    reward_logs = []
    seed = int(config.get("seed", 42))
    generator = torch.manual_seed(seed)
    batch_size = 60
    start = 0

    for chunk_index in range(times):
        print(f"[{chunk_index + 1}/{times}]")
        if len(tensor_result) == 0:
            motion_zeros = source_image_pixels.repeat(config.data.n_motion_frames, 1, 1, 1)
            motion_zeros = motion_zeros.to(
                dtype=source_image_pixels.dtype,
                device=source_image_pixels.device,
            )
            pixel_values_ref_img = torch.cat([source_image_pixels, motion_zeros], dim=0)
        else:
            motion_frames = tensor_result[-1][0]
            motion_frames = motion_frames.permute(1, 0, 2, 3)
            motion_frames = motion_frames[0 - config.data.n_motion_frames:]
            motion_frames = motion_frames * 2.0 - 1.0
            motion_frames = motion_frames.to(
                dtype=source_image_pixels.dtype,
                device=source_image_pixels.device,
            )
            pixel_values_ref_img = torch.cat([source_image_pixels, motion_frames], dim=0)

        pixel_values_ref_img = pixel_values_ref_img.unsqueeze(0)
        pixel_motion_values = pixel_values_ref_img[:, 1:]
        if config.use_mask:
            b, f, c, h, w = pixel_motion_values.shape
            rand_mask = torch.rand(h, w)
            mask = rand_mask > config.mask_rate
            mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(b, f, c, h, w)
            face_region = source_image_face_region.repeat(f, 1, 1, 1).unsqueeze(0)
            assert face_region.shape == mask.shape
            mask = mask | face_region.bool()
            pixel_motion_values = pixel_motion_values * mask
            pixel_values_ref_img[:, 1:] = pixel_motion_values

        chunk_start = chunk_index * clip_length
        audio_tensor = audio_emb[
            chunk_start: min((chunk_index + 1) * clip_length, audio_emb.shape[0])
        ]
        audio_tensor = audio_tensor.unsqueeze(0)
        audio_tensor = audio_tensor.to(device=net.audioproj.device, dtype=net.audioproj.dtype)
        audio_tensor = net.audioproj(audio_tensor)

        chunk_reward_model = reward_model
        chunk_sync_reward_model = sync_reward_model
        reward_audio_context = None
        reward_audio_valid_mask = None
        reward_video_valid_mask = None
        sync_context_model = None
        for candidate_model in (chunk_sync_reward_model, chunk_reward_model):
            if getattr(candidate_model, "reward_type", "") == "sync_reward_v2":
                sync_context_model = candidate_model
                break
        if sync_context_model is not None:
            (
                reward_audio_context,
                reward_audio_valid_mask,
                reward_video_valid_mask,
            ) = build_reward_audio_context(
                audio_emb,
                chunk_start=chunk_start,
                clip_length=clip_length,
                valid_audio_length=total_audio_length,
                max_abs_offset=sync_context_model.max_abs_offset,
            )
            if int(reward_video_valid_mask.sum()) < int(sync_context_model.cfg.min_valid_pairs):
                if chunk_reward_model is sync_context_model:
                    chunk_reward_model = None
                if chunk_sync_reward_model is sync_context_model:
                    chunk_sync_reward_model = None
            else:
                reward_audio_context = reward_audio_context.to(
                    device=net.audioproj.device, dtype=net.audioproj.dtype
                )
                reward_audio_context = net.audioproj(reward_audio_context)
                reward_audio_valid_mask = reward_audio_valid_mask.to(
                    device=device
                )
                reward_video_valid_mask = reward_video_valid_mask.to(
                    device=device
                )

        pipeline_output = pipeline(
            ref_image=pixel_values_ref_img,
            audio_tensor=audio_tensor,
            face_emb=source_image_face_emb,
            face_mask=source_image_face_region,
            pixel_values_full_mask=source_image_full_mask,
            pixel_values_face_mask=source_image_face_mask,
            pixel_values_lip_mask=source_image_lip_mask,
            width=img_size[0],
            height=img_size[1],
            video_length=clip_length,
            num_inference_steps=config.inference_steps,
            guidance_scale=config.cfg_scale,
            generator=generator,
            motion_scale=motion_scale,
            reward_model=chunk_reward_model,
            sync_reward_model=chunk_sync_reward_model,
            reward_guidance_config=reward_guidance_config,
            reward_audio_context=reward_audio_context,
            reward_audio_valid_mask=reward_audio_valid_mask,
            reward_video_valid_mask=reward_video_valid_mask,
        )
        for item in pipeline_output.reward_guidance or []:
            item = dict(item)
            item["chunk_index"] = float(chunk_index)
            reward_logs.append(item)

        if config.get("save_latents", False):
            latent_save_dir = config.get("latent_save_dir", os.path.join(save_path, "latents"))
            os.makedirs(latent_save_dir, exist_ok=True)
            cfg_name = str(config.cfg_scale).replace(".", "p")
            latent_prefix = config.get("latent_prefix", None)
            if latent_prefix is None:
                latent_prefix = (
                    f"{Path(source_image_path).stem}"
                    f"-seed{seed}"
                    f"-cfg{cfg_name}"
                    f"-steps{int(config.inference_steps)}"
                )
            latent_path = os.path.join(latent_save_dir, f"{latent_prefix}-chunk{chunk_index + 1:06}.pt")
            torch.save(pipeline_output.latents.detach().squeeze(0).cpu().to(torch.float16), latent_path)
            latent_meta = {
                "latent_path": latent_path,
                "shape": list(pipeline_output.latents.shape),
                "chunk_index": chunk_index,
                "chunk_id": chunk_index + 1,
                "valid_frames": max(0, min(clip_length, total_audio_length - chunk_index * clip_length)),
                "video_length": clip_length,
                "seed": seed,
                "cfg_scale": float(config.cfg_scale),
                "inference_steps": int(config.inference_steps),
                "source_image": source_image_path,
                "driving_audio": driving_audio_path,
            }
            with open(Path(latent_path).with_suffix(".json"), "w", encoding="utf-8") as meta_file:
                json.dump(latent_meta, meta_file, ensure_ascii=False)

        tensor_result.append(pipeline_output.videos)
        if (chunk_index + 1) % batch_size == 0 or (chunk_index + 1) == times:
            last_motion_frame = [tensor_result[-1]]
            if start != 0:
                tensor_result = torch.cat(tensor_result[1:], dim=2)
            else:
                tensor_result = torch.cat(tensor_result, dim=2)
            tensor_result = tensor_result.squeeze(0)
            frames = tensor_result.shape[1]
            length = min(frames, audio_length)
            tensor_result = tensor_result[:, :length]
            output_file = os.path.join(save_seg_path, f"{Path(save_path).name}-{chunk_index + 1:06}.mp4")
            tensor_to_video_batch(tensor_result, output_file, start, driving_audio_path)
            del tensor_result
            tensor_result = last_motion_frame
            audio_length -= length
            start += length

    if reward_logs:
        reward_log_path = os.path.join(save_path, "reward_guidance_log.jsonl")
        with open(reward_log_path, "w", encoding="utf-8") as log_file:
            for item in reward_logs:
                log_file.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"saved reward guidance log to {reward_log_path}")

    return save_seg_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="hallo2/configs/inference/long.yaml")
    parser.add_argument("--source_image", type=str, required=False)
    parser.add_argument("--driving_audio", type=str, required=False)
    parser.add_argument("--pose_weight", type=float, required=False)
    parser.add_argument("--face_weight", type=float, required=False)
    parser.add_argument("--lip_weight", type=float, required=False)
    parser.add_argument("--face_expand_ratio", type=float, required=False)
    parser.add_argument("--audio_ckpt_dir", "--checkpoint", type=str, required=False)
    parser.add_argument("--save_path", type=str, required=False)
    parser.add_argument("--seed", type=int, required=False)
    parser.add_argument("--inference_steps", type=int, required=False)
    parser.add_argument("--cfg_scale", type=float, required=False)
    parser.add_argument("--save_latents", action="store_true", default=None)
    parser.add_argument("--latent_save_dir", type=str, required=False)
    parser.add_argument("--latent_prefix", type=str, required=False)
    parser.add_argument("--reward_checkpoint", type=str, required=False)
    parser.add_argument("--sync_reward_checkpoint", type=str, required=False)
    parser.add_argument("--reward_guidance_scale", type=float, required=False)
    parser.add_argument("--sync_reward_scale", type=float, required=False)
    parser.add_argument("--reward_gradient_fusion", choices=["sum", "pcgrad"], required=False)
    parser.add_argument("--reward_pcgrad_eps", type=float, required=False)
    parser.add_argument("--reward_guidance_start_t", type=int, required=False)
    parser.add_argument("--reward_guidance_end_t", type=int, required=False)
    parser.add_argument("--reward_guidance_every_n", type=int, required=False)
    parser.add_argument("--reward_guidance_max_delta_rms", type=float, required=False)
    parser.add_argument("--reward_guidance_log_score_after", action="store_true", default=None)
    parser.add_argument("--reward_lookahead_scale", type=float, required=False)
    parser.add_argument("--reward_lookahead_sync_scale", type=float, required=False)
    parser.add_argument("--reward_lookahead_start_t", type=int, required=False)
    parser.add_argument("--reward_lookahead_end_t", type=int, required=False)
    parser.add_argument("--reward_lookahead_every_n", type=int, required=False)
    parser.add_argument("--reward_lookahead_probe_t", type=int, required=False)
    parser.add_argument("--reward_lookahead_max_delta_rms", type=float, required=False)
    parser.add_argument("--reward_lookahead_recompute_noise_pred", action="store_true", default=None)
    parser.add_argument("--disable_reward_guidance", action="store_true", default=None)
    args = parser.parse_args()

    save_path = inference_process(args)
    merge_videos(save_path, os.path.join(Path(save_path).parent, "merge_video.mp4"))


if __name__ == "__main__":
    main()
