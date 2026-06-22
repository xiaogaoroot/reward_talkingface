#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
HALLO2_ROOT = REPO_ROOT / "hallo2"
ENV_BIN = REPO_ROOT / "envs" / "hallo2" / "bin"
if ENV_BIN.exists():
    os.environ["PATH"] = f"{ENV_BIN}:{os.environ.get('PATH', '')}"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HALLO2_ROOT) not in sys.path:
    sys.path.insert(0, str(HALLO2_ROOT))

from hallo.datasets.audio_processor import AudioProcessor
from hallo.models.audio_proj import AudioProjModel
from hallo.models.face_locator import FaceLocator
from hallo.models.image_proj import ImageProjModel
from hallo.models.unet_2d_condition import UNet2DConditionModel
from hallo.models.unet_3d import UNet3DConditionModel
from hallo.utils.util import tensor_to_video_batch

from hallo2_lrm_reward.data import HDTFIdentityPairDataset, HDTFIdentityPairDatasetConfig
from hallo2_lrm_reward.inference import RewardGuidanceConfig, RewardGuidedFaceAnimatePipeline
from hallo2_lrm_reward.inference.reward_guided_inference_long import (
    Net,
    _build_reward_model,
    _patch_cv2_png_writer,
    _resolve_existing_or_hallo2,
    _resolve_existing_or_repo,
    _weight_dtype,
)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_jsonl(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, default=_json_default) + "\n")


def _scale_label(scale: float) -> str:
    if abs(scale) < 1.0e-12:
        return "scale0"
    text = f"{scale:g}".replace("-", "m").replace(".", "p")
    return f"scale{text}"


def _parse_scales(value: str) -> List[float]:
    scales = [float(part) for part in value.replace(",", " ").split() if part.strip()]
    if not scales:
        raise ValueError("At least one scale is required")
    return scales


def _resolve_config_path(value: str, *, fallback_root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    candidate = fallback_root / path
    if candidate.exists():
        return candidate.resolve()
    return (REPO_ROOT / path).resolve()


def _resolve_dataset_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def _resolve_hallo2_paths(config) -> None:
    config.audio_ckpt_dir = _resolve_existing_or_hallo2(config.audio_ckpt_dir)
    config.base_model_path = _resolve_existing_or_hallo2(config.base_model_path)
    config.motion_module_path = _resolve_existing_or_hallo2(config.motion_module_path)
    config.face_analysis.model_path = _resolve_existing_or_hallo2(config.face_analysis.model_path)
    config.wav2vec.model_path = _resolve_existing_or_hallo2(config.wav2vec.model_path)
    config.audio_separator.model_path = _resolve_existing_or_hallo2(config.audio_separator.model_path)
    config.vae.model_path = _resolve_existing_or_hallo2(config.vae.model_path)


def _load_rows(
    reward_config_path: Path,
    *,
    identity_split: str,
    start_index: int,
    num_clips: int,
) -> tuple[List[dict], int]:
    old_cwd = Path.cwd()
    try:
        os.chdir(REPO_ROOT)
        reward_config = OmegaConf.load(reward_config_path)
        dataset_kwargs = OmegaConf.to_container(reward_config.dataset, resolve=True)
        dataset_cfg = HDTFIdentityPairDatasetConfig(**dataset_kwargs)
        dataset_cfg = replace(dataset_cfg, identity_split=identity_split)
        dataset = HDTFIdentityPairDataset(dataset_cfg)
        rows = dataset.rows
    finally:
        os.chdir(old_cwd)

    end_index = None if num_clips <= 0 else start_index + num_clips
    return rows[start_index:end_index], len(rows)


def _build_hallo2_runtime(config, device: torch.device, weight_dtype: torch.dtype):
    sched_kwargs = OmegaConf.to_container(config.noise_scheduler_kwargs)
    if bool(config.get("enable_zero_snr", False)):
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

    for module in (vae, image_proj, reference_unet, denoising_unet, face_locator, audio_proj):
        module.requires_grad_(False)
        module.eval()
    reference_unet.enable_gradient_checkpointing()
    denoising_unet.enable_gradient_checkpointing()

    net = Net(reference_unet, denoising_unet, face_locator, image_proj, audio_proj)
    checkpoint_path = Path(config.audio_ckpt_dir) / "net.pth"
    missing, unexpected = net.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    if missing or unexpected:
        raise RuntimeError(
            f"Failed to load HALLO2 checkpoint: missing={missing}, unexpected={unexpected}"
        )
    print(f"[{_now()}] loaded HALLO2 checkpoint from {checkpoint_path}", flush=True)

    pipeline = RewardGuidedFaceAnimatePipeline(
        vae=vae,
        reference_unet=net.reference_unet,
        denoising_unet=net.denoising_unet,
        face_locator=net.face_locator,
        scheduler=val_noise_scheduler,
        image_proj=net.imageproj,
    )
    pipeline.to(device=device, dtype=weight_dtype)
    return val_noise_scheduler, net, pipeline


class PreprocessedConditionLoader:
    def __init__(
        self,
        *,
        image_size: Sequence[int],
        clip_length: int,
        audio_key: str,
        recompute_audio: bool,
        audio_processor: Optional[AudioProcessor] = None,
    ) -> None:
        height, width = int(image_size[1]), int(image_size[0])
        self.clip_length = int(clip_length)
        self.audio_key = str(audio_key)
        self.recompute_audio = bool(recompute_audio)
        self.audio_processor = audio_processor
        self.pixel_transform = transforms.Compose(
            [
                transforms.Resize((height, width)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        self.cond_transform = transforms.Compose(
            [
                transforms.Resize((height, width)),
                transforms.ToTensor(),
            ]
        )
        self.attn_transforms = [
            transforms.Compose(
                [
                    transforms.Resize((height // div, width // div)),
                    transforms.ToTensor(),
                ]
            )
            for div in (8, 16, 32, 64)
        ]

    @staticmethod
    def _open_image(path: str, mode: str) -> Image.Image:
        return Image.open(_resolve_dataset_path(path)).convert(mode)

    @staticmethod
    def _window_audio_emb(audio_emb: torch.Tensor) -> torch.Tensor:
        if audio_emb.ndim == 4 and audio_emb.shape[1] == 1:
            audio_emb = audio_emb[:, 0]
        if audio_emb.ndim != 3:
            raise ValueError(f"Expected audio embedding [T, blocks, channels], got {tuple(audio_emb.shape)}")
        frames = audio_emb.shape[0]
        offsets = torch.arange(-2, 3)
        centers = torch.arange(frames).unsqueeze(1)
        indices = (centers + offsets.unsqueeze(0)).clamp(0, frames - 1).long()
        return audio_emb[indices].contiguous()

    def _load_audio(self, row: dict) -> tuple[torch.Tensor, int]:
        if self.recompute_audio:
            if self.audio_processor is None:
                raise ValueError("audio_processor is required when recompute_audio=True")
            audio_emb, audio_length = self.audio_processor.preprocess(
                str(_resolve_dataset_path(row["audio_path"])),
                self.clip_length,
                padding=True,
                processed_length=0,
            )
            return self._window_audio_emb(audio_emb.float()), int(audio_length)

        audio_path = _resolve_dataset_path(row[self.audio_key])
        audio_emb = torch.load(audio_path, map_location="cpu").float()
        audio_length = int(audio_emb.shape[0])
        remainder = audio_length % self.clip_length
        if remainder:
            pad_shape = (self.clip_length - remainder, *audio_emb.shape[1:])
            audio_emb = torch.cat([audio_emb, torch.zeros(pad_shape, dtype=audio_emb.dtype)], dim=0)
        return self._window_audio_emb(audio_emb), audio_length

    def _load_flat_masks(self, path: str) -> List[torch.Tensor]:
        image = self._open_image(path, "L")
        return [
            transform(image).view(1, -1).repeat(self.clip_length, 1)
            for transform in self.attn_transforms
        ]

    def load(self, row: dict) -> dict:
        ref_image = self._open_image(row["ref_image_path"], "RGB")
        pixel_values_ref = self.pixel_transform(ref_image).unsqueeze(0)

        hard_mask = self.cond_transform(self._open_image(row["mask_path"], "L")).repeat(3, 1, 1)
        hard_mask = hard_mask.unsqueeze(0)

        face_emb_value = torch.load(_resolve_dataset_path(row["face_emb_path"]), map_location="cpu")
        face_emb = torch.as_tensor(face_emb_value).float().view(1, -1)
        audio_emb, audio_length = self._load_audio(row)
        return {
            "pixel_values_ref": pixel_values_ref,
            "face_region": hard_mask,
            "face_emb": face_emb,
            "full_mask": self._load_flat_masks(row["sep_mask_border"]),
            "face_mask": self._load_flat_masks(row["sep_mask_face"]),
            "lip_mask": self._load_flat_masks(row["sep_mask_lip"]),
            "audio_emb": audio_emb,
            "audio_length": int(audio_length),
        }


def _seed_everything(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32))
    return torch.manual_seed(seed)


def _generate_one(
    *,
    config,
    net: nn.Module,
    pipeline: RewardGuidedFaceAnimatePipeline,
    reward_model,
    condition: dict,
    row: dict,
    output_path: Path,
    reward_log_path: Path,
    scale: float,
    seed: int,
    guidance_config: RewardGuidanceConfig,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return {
            "status": "skipped",
            "reason": "exists",
            "output_path": str(output_path),
        }

    img_size = (int(config.data.source_image.width), int(config.data.source_image.height))
    clip_length = int(config.data.n_sample_frames)
    motion_scale = [float(config.pose_weight), float(config.face_weight), float(config.lip_weight)]
    audio_emb = condition["audio_emb"]
    times = int(audio_emb.shape[0] // clip_length)
    audio_length = int(condition["audio_length"])
    if times <= 0 or audio_length <= 0:
        raise ValueError(f"Invalid audio length for {row['clip_id']}: frames={audio_emb.shape[0]}")

    tensor_result = []
    reward_logs = []
    generator = _seed_everything(seed)

    source_image_pixels = condition["pixel_values_ref"]
    source_image_face_region = condition["face_region"]
    source_image_face_emb = condition["face_emb"]

    for chunk_index in range(times):
        print(
            f"[{_now()}] {row['clip_id']} scale={scale:g} chunk {chunk_index + 1}/{times}",
            flush=True,
        )
        if not tensor_result:
            motion_zeros = source_image_pixels.repeat(int(config.data.n_motion_frames), 1, 1, 1)
            motion_zeros = motion_zeros.to(
                dtype=source_image_pixels.dtype,
                device=source_image_pixels.device,
            )
            pixel_values_ref_img = torch.cat([source_image_pixels, motion_zeros], dim=0)
        else:
            motion_frames = tensor_result[-1][0]
            motion_frames = motion_frames.permute(1, 0, 2, 3)
            motion_frames = motion_frames[-int(config.data.n_motion_frames):]
            motion_frames = motion_frames * 2.0 - 1.0
            motion_frames = motion_frames.to(
                dtype=source_image_pixels.dtype,
                device=source_image_pixels.device,
            )
            pixel_values_ref_img = torch.cat([source_image_pixels, motion_frames], dim=0)

        pixel_values_ref_img = pixel_values_ref_img.unsqueeze(0)
        pixel_motion_values = pixel_values_ref_img[:, 1:]
        if bool(config.use_mask):
            bsz, frames, channels, height, width = pixel_motion_values.shape
            rand_mask = torch.rand(height, width)
            mask = rand_mask > float(config.mask_rate)
            mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(
                bsz, frames, channels, height, width
            )
            face_region = source_image_face_region.repeat(frames, 1, 1, 1).unsqueeze(0)
            mask = mask | face_region.bool()
            pixel_motion_values = pixel_motion_values * mask
            pixel_values_ref_img[:, 1:] = pixel_motion_values

        audio_tensor = audio_emb[chunk_index * clip_length: (chunk_index + 1) * clip_length]
        audio_tensor = audio_tensor.unsqueeze(0)
        audio_tensor = audio_tensor.to(device=net.audioproj.device, dtype=net.audioproj.dtype)
        audio_tensor = net.audioproj(audio_tensor)

        pipeline_output = pipeline(
            ref_image=pixel_values_ref_img,
            audio_tensor=audio_tensor,
            face_emb=source_image_face_emb,
            face_mask=source_image_face_region,
            pixel_values_full_mask=condition["full_mask"],
            pixel_values_face_mask=condition["face_mask"],
            pixel_values_lip_mask=condition["lip_mask"],
            width=img_size[0],
            height=img_size[1],
            video_length=clip_length,
            num_inference_steps=int(config.inference_steps),
            guidance_scale=float(config.cfg_scale),
            generator=generator,
            motion_scale=motion_scale,
            reward_model=reward_model if abs(scale) > 1.0e-12 else None,
            reward_guidance_config=guidance_config,
        )
        for item in pipeline_output.reward_guidance or []:
            item = dict(item)
            item["clip_id"] = row["clip_id"]
            item["identity_key"] = row["identity_key"]
            item["scale"] = float(scale)
            item["chunk_index"] = int(chunk_index)
            reward_logs.append(item)
        tensor_result.append(pipeline_output.videos)

    video_tensor = torch.cat(tensor_result, dim=2).squeeze(0)
    valid_frames = min(int(video_tensor.shape[1]), audio_length)
    video_tensor = video_tensor[:, :valid_frames]
    tensor_to_video_batch(
        video_tensor,
        str(output_path),
        0,
        str(_resolve_dataset_path(row["audio_path"])),
        fps=int(config.data.export_video.fps),
    )

    if reward_logs:
        with reward_log_path.open("w", encoding="utf-8") as handle:
            for item in reward_logs:
                handle.write(json.dumps(item, ensure_ascii=False, default=_json_default) + "\n")

    del tensor_result, video_tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "status": "completed",
        "output_path": str(output_path),
        "valid_frames": int(valid_frames),
        "chunks": int(times),
        "reward_steps": int(len(reward_logs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference/long.yaml")
    parser.add_argument("--reward-config", default="hallo2_lrm_reward/configs/hdtf_identity_reward_v1_heldout.yaml")
    parser.add_argument("--reward-checkpoint", default="hallo2_lrm_reward/outputs/hdtf_identity_reward_v1_heldout/final")
    parser.add_argument("--output-root", default="hallo2_lrm_reward/outputs/hdtf_100clips_reward_guidance")
    parser.add_argument("--identity-split", default="val")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-clips", type=int, default=100)
    parser.add_argument("--scales", default="0,0.01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-per-clip", action="store_true", default=True)
    parser.add_argument("--reward-guidance-start-t", type=int, default=200)
    parser.add_argument("--reward-guidance-end-t", type=int, default=1)
    parser.add_argument("--reward-guidance-every-n", type=int, default=1)
    parser.add_argument("--reward-guidance-max-delta-rms", type=float, default=0.03)
    parser.add_argument("--no-reward-guidance-log-score-after", action="store_true")
    parser.add_argument("--recompute-audio", action="store_true")
    parser.add_argument("--audio-key", default=None)
    args = parser.parse_args()

    _patch_cv2_png_writer()
    output_root = _resolve_existing_or_repo(args.output_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    progress_path = output_root / "batch_progress.jsonl"
    failed_path = output_root / "failed.jsonl"
    selected_path = output_root / "selected_clips.jsonl"

    config_path = _resolve_config_path(args.config, fallback_root=HALLO2_ROOT)
    reward_config_path = _resolve_config_path(args.reward_config, fallback_root=REPO_ROOT)
    config = OmegaConf.load(config_path)
    _resolve_hallo2_paths(config)
    scales = _parse_scales(args.scales)

    rows, total_split_rows = _load_rows(
        reward_config_path,
        identity_split=args.identity_split,
        start_index=int(args.start_index),
        num_clips=int(args.num_clips),
    )
    if not rows:
        raise ValueError("No rows selected for generation")
    selected_path.write_text("", encoding="utf-8")
    for offset, row in enumerate(rows):
        _write_jsonl(
            selected_path,
            {
                "sample_index": int(args.start_index + offset),
                "clip_id": row["clip_id"],
                "identity_key": row["identity_key"],
                "ref_image_path": row["ref_image_path"],
                "audio_path": row["audio_path"],
            },
        )

    os.chdir(HALLO2_ROOT)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    weight_dtype = _weight_dtype(str(config.weight_dtype))
    print(
        f"[{_now()}] selected {len(rows)} clips from {args.identity_split} split "
        f"(total={total_split_rows}), scales={scales}, device={device}",
        flush=True,
    )

    scheduler, net, pipeline = _build_hallo2_runtime(config, device, weight_dtype)
    reward_model = None
    if any(abs(scale) > 1.0e-12 for scale in scales):
        reward_model = _build_reward_model(args.reward_checkpoint, net, pipeline, scheduler, device)

    audio_processor = None
    if args.recompute_audio:
        sample_rate = int(config.data.driving_audio.sample_rate)
        if sample_rate != 16000:
            raise ValueError("HALLO2 audio sample rate must be 16000")
        audio_separator_model_file = config.audio_separator.model_path
        audio_processor = AudioProcessor(
            sample_rate,
            int(config.data.export_video.fps),
            config.wav2vec.model_path,
            bool(config.wav2vec.features == "last"),
            os.path.dirname(audio_separator_model_file),
            os.path.basename(audio_separator_model_file),
            str(output_root / "cache" / "audio_preprocess"),
        )

    reward_cfg = OmegaConf.load(reward_config_path)
    audio_key = args.audio_key or str(reward_cfg.dataset.audio_key)
    condition_loader = PreprocessedConditionLoader(
        image_size=(int(config.data.source_image.width), int(config.data.source_image.height)),
        clip_length=int(config.data.n_sample_frames),
        audio_key=audio_key,
        recompute_audio=bool(args.recompute_audio),
        audio_processor=audio_processor,
    )

    batch_meta = {
        "started_at": _now(),
        "config": str(config_path),
        "reward_config": str(reward_config_path),
        "reward_checkpoint": str(_resolve_existing_or_repo(args.reward_checkpoint)),
        "output_root": str(output_root),
        "identity_split": args.identity_split,
        "start_index": int(args.start_index),
        "num_clips": int(len(rows)),
        "scales": scales,
        "seed": int(args.seed),
        "seed_per_clip": bool(args.seed_per_clip),
        "recompute_audio": bool(args.recompute_audio),
        "audio_key": audio_key,
    }
    (output_root / "batch_meta.json").write_text(
        json.dumps(batch_meta, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    for local_index, row in enumerate(rows):
        sample_index = int(args.start_index + local_index)
        sample_name = f"{sample_index:04d}_{row['clip_id']}"
        print(
            f"[{_now()}] preparing {sample_name} identity={row['identity_key']}",
            flush=True,
        )
        try:
            condition = condition_loader.load(row)
        except Exception as exc:
            _write_jsonl(
                failed_path,
                {
                    "time": _now(),
                    "stage": "prepare",
                    "sample_index": sample_index,
                    "clip_id": row.get("clip_id"),
                    "identity_key": row.get("identity_key"),
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            print(f"[{_now()}] prepare failed for {sample_name}: {exc}", flush=True)
            continue

        for scale in scales:
            scale_label = _scale_label(scale)
            run_dir = output_root / scale_label / sample_name
            output_video = run_dir / "merge_video.mp4"
            reward_log = run_dir / "reward_guidance_log.jsonl"
            metadata_path = run_dir / "metadata.json"
            seed = int(args.seed + sample_index if args.seed_per_clip else args.seed)
            guidance_config = RewardGuidanceConfig(
                scale=float(scale),
                start_t=int(args.reward_guidance_start_t),
                end_t=int(args.reward_guidance_end_t),
                every_n=int(args.reward_guidance_every_n),
                max_delta_rms=float(args.reward_guidance_max_delta_rms),
                log_score_after=not bool(args.no_reward_guidance_log_score_after),
            )
            run_meta = {
                "time": _now(),
                "sample_index": sample_index,
                "clip_id": row["clip_id"],
                "identity_key": row["identity_key"],
                "ref_image_path": row["ref_image_path"],
                "audio_path": row["audio_path"],
                "scale": float(scale),
                "seed": int(seed),
                "output_path": str(output_video),
            }
            try:
                result = _generate_one(
                    config=config,
                    net=net,
                    pipeline=pipeline,
                    reward_model=reward_model,
                    condition=condition,
                    row=row,
                    output_path=output_video,
                    reward_log_path=reward_log,
                    scale=float(scale),
                    seed=seed,
                    guidance_config=guidance_config,
                )
                run_meta.update(result)
                run_dir.mkdir(parents=True, exist_ok=True)
                metadata_path.write_text(
                    json.dumps(run_meta, ensure_ascii=False, indent=2, default=_json_default),
                    encoding="utf-8",
                )
                _write_jsonl(progress_path, run_meta)
                print(
                    f"[{_now()}] {sample_name} {scale_label}: {result['status']} -> {output_video}",
                    flush=True,
                )
            except Exception as exc:
                fail_item = dict(run_meta)
                fail_item.update(
                    {
                        "stage": "generate",
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                _write_jsonl(failed_path, fail_item)
                print(f"[{_now()}] generation failed for {sample_name} {scale_label}: {exc}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del condition
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if audio_processor is not None:
        audio_processor.close()
    print(f"[{_now()}] batch generation finished", flush=True)


if __name__ == "__main__":
    main()
