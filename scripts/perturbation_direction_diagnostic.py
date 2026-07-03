#!/usr/bin/env python3
import argparse
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
HALLO2_ROOT = REPO_ROOT / "hallo2"
ENV_BIN = REPO_ROOT / "envs" / "hallo2" / "bin"
if ENV_BIN.exists():
    os.environ["PATH"] = f"{ENV_BIN}:{os.environ.get('PATH', '')}"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HALLO2_ROOT) not in sys.path:
    sys.path.insert(0, str(HALLO2_ROOT))

from hallo.utils.util import tensor_to_video_batch

from hallo2_lrm_reward.evaluation.identity import build_face_app, id_similarity
from hallo2_lrm_reward.inference import RewardGuidanceConfig
from hallo2_lrm_reward.inference.batch_reward_guided_hdtf import (
    PreprocessedConditionLoader,
    _build_hallo2_runtime,
    _build_reward_model,
    _json_default,
    _load_rows,
    _now,
    _patch_cv2_png_writer,
    _resolve_config_path,
    _resolve_dataset_path,
    _resolve_existing_or_repo,
    _resolve_hallo2_paths,
    _seed_everything,
    _weight_dtype,
)
from hallo2_lrm_reward.training.gradient_aligned_pairwise_criterion import (
    GradientAlignedPairwiseRewardCriterion,
    GradientAlignedPairwiseRewardCriterionConfig,
)


def _parse_ints(value: str) -> List[int]:
    items = [int(part) for part in value.replace(",", " ").split() if part.strip()]
    if not items:
        raise ValueError("Expected at least one integer")
    return items


def _parse_floats(value: str) -> List[float]:
    items = [float(part) for part in value.replace(",", " ").split() if part.strip()]
    if not items:
        raise ValueError("Expected at least one float")
    return items


def _resolve_repo_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate
    return path.resolve()


def _write_jsonl(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, default=_json_default) + "\n")


def _rms(value: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, value.ndim))
    return value.float().pow(2).mean(dim=dims, keepdim=True).sqrt()


def _normalized_delta(direction: torch.Tensor, eps_rms: float, dtype: torch.dtype) -> torch.Tensor:
    direction = direction.float()
    delta = float(eps_rms) * direction / _rms(direction).clamp_min(1.0e-8)
    return delta.to(dtype=dtype)


def _save_chunk_video(
    *,
    video_tensor: torch.Tensor,
    output_path: Path,
    audio_path: str,
    chunk_start: int,
    fps: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_video_batch(
        video_tensor.squeeze(0),
        str(output_path),
        int(chunk_start),
        str(_resolve_dataset_path(audio_path)),
        fps=int(fps),
    )


def _chunk_inputs(config, net, condition: dict, *, chunk_index: int) -> dict:
    if int(chunk_index) != 0:
        raise ValueError("This first diagnostic version only supports chunk_index=0")
    clip_length = int(config.data.n_sample_frames)
    chunk_start = int(chunk_index) * clip_length
    source_image_pixels = condition["pixel_values_ref"]
    motion_zeros = source_image_pixels.repeat(int(config.data.n_motion_frames), 1, 1, 1)
    motion_zeros = motion_zeros.to(
        dtype=source_image_pixels.dtype,
        device=source_image_pixels.device,
    )
    pixel_values_ref_img = torch.cat([source_image_pixels, motion_zeros], dim=0).unsqueeze(0)

    audio_tensor = condition["audio_emb"][chunk_start : chunk_start + clip_length].unsqueeze(0)
    audio_tensor = audio_tensor.to(device=net.audioproj.device, dtype=net.audioproj.dtype)
    audio_tensor = net.audioproj(audio_tensor)
    return {
        "pixel_values_ref_img": pixel_values_ref_img,
        "audio_tensor": audio_tensor,
        "face_emb": condition["face_emb"],
        "face_region": condition["face_region"],
        "full_mask": condition["full_mask"],
        "face_mask": condition["face_mask"],
        "lip_mask": condition["lip_mask"],
        "chunk_start": chunk_start,
    }


def _run_chunk(
    *,
    config,
    pipeline,
    chunk: dict,
    seed: int,
    capture_timesteps: Sequence[int] = (),
    initial_latents: torch.Tensor | None = None,
    start_step_index: int = 0,
) -> object:
    img_size = (int(config.data.source_image.width), int(config.data.source_image.height))
    motion_scale = [float(config.pose_weight), float(config.face_weight), float(config.lip_weight)]
    generator = _seed_everything(seed)
    return pipeline(
        ref_image=chunk["pixel_values_ref_img"],
        audio_tensor=chunk["audio_tensor"],
        face_emb=chunk["face_emb"],
        face_mask=chunk["face_region"],
        pixel_values_full_mask=chunk["full_mask"],
        pixel_values_face_mask=chunk["face_mask"],
        pixel_values_lip_mask=chunk["lip_mask"],
        width=img_size[0],
        height=img_size[1],
        video_length=int(config.data.n_sample_frames),
        num_inference_steps=int(config.inference_steps),
        guidance_scale=float(config.cfg_scale),
        generator=generator,
        motion_scale=motion_scale,
        reward_model=None,
        reward_guidance_config=RewardGuidanceConfig(scale=0.0),
        initial_latents=initial_latents,
        start_step_index=int(start_step_index),
        capture_latent_timesteps=list(capture_timesteps),
    )


def _random_direction(latents: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=latents.device)
    generator.manual_seed(int(seed))
    return torch.randn(
        latents.shape,
        generator=generator,
        device=latents.device,
        dtype=latents.dtype,
    )


def _reward_direction(reward_model, latents: torch.Tensor, timestep: int, face_emb: torch.Tensor) -> Dict[str, object]:
    zt = latents.detach().float().requires_grad_(True)
    timesteps = torch.full((zt.shape[0],), int(timestep), device=zt.device, dtype=torch.long)
    score = reward_model.score_from_prepared_condition(
        noisy_latents=zt,
        timesteps=timesteps,
        face_emb=face_emb,
        encoder_hidden_states=None,
        mask_cond_fea=None,
        audio_embedding=None,
        full_mask=None,
        face_mask=None,
        lip_mask=None,
        motion_scale=None,
        enable_grad=True,
    )
    (grad,) = torch.autograd.grad(score.sum(), zt, retain_graph=False)
    return {
        "direction": grad.detach(),
        "score_before": float(score.detach().mean().cpu()),
        "direction_rms": float(_rms(grad.detach()).mean().cpu()),
    }


def _teacher_direction(
    criterion: GradientAlignedPairwiseRewardCriterion,
    reward_model,
    latents: torch.Tensor,
    timestep: int,
    face_emb: torch.Tensor,
) -> Dict[str, object]:
    timesteps = torch.full(
        (latents.shape[0],),
        int(timestep),
        device=latents.device,
        dtype=torch.long,
    )
    _, _, grad = criterion._teacher_direction(
        reward_model,
        latents.detach(),
        timesteps,
        face_emb.to(device=latents.device),
    )
    score = criterion._teacher_similarity(
        reward_model,
        latents.detach().float(),
        timesteps,
        face_emb.to(device=latents.device),
    )
    return {
        "direction": grad.detach(),
        "score_before": float(score.detach().mean().cpu()),
        "direction_rms": float(_rms(grad.detach()).mean().cpu()),
    }


def _direction_payload(
    *,
    name: str,
    reward_model,
    teacher_criterion,
    latents: torch.Tensor,
    timestep: int,
    face_emb: torch.Tensor,
    seed: int,
) -> Dict[str, object]:
    if name == "random":
        direction = _random_direction(latents, seed)
        return {
            "direction": direction,
            "score_before": float("nan"),
            "direction_rms": float(_rms(direction).mean().cpu()),
        }
    if name == "reward_grad":
        return _reward_direction(reward_model, latents, timestep, face_emb)
    if name == "teacher_proxy":
        return _teacher_direction(teacher_criterion, reward_model, latents, timestep, face_emb)
    raise ValueError(f"Unknown perturbation direction: {name}")


def _summarize(records: Iterable[dict]) -> dict:
    groups: Dict[str, List[dict]] = {}
    for record in records:
        if record.get("variant") != "perturbed":
            continue
        key = (
            f"{record['direction']}|sign={record['sign']}|"
            f"t={record['timestep']}|eps={record['eps_rms']}"
        )
        groups.setdefault(key, []).append(record)

    group_summaries = {}
    for key, rows in groups.items():
        deltas = [float(row["delta_id_sim_mean"]) for row in rows]
        group_summaries[key] = {
            "count": len(rows),
            "mean_delta_id_sim": float(np.mean(deltas)) if deltas else float("nan"),
            "median_delta_id_sim": float(np.median(deltas)) if deltas else float("nan"),
            "positive": int(sum(value > 0 for value in deltas)),
            "negative": int(sum(value < 0 for value in deltas)),
            "min_delta_id_sim": float(np.min(deltas)) if deltas else float("nan"),
            "max_delta_id_sim": float(np.max(deltas)) if deltas else float("nan"),
        }

    pair_groups: Dict[str, Dict[str, dict]] = {}
    for record in records:
        if record.get("variant") != "perturbed":
            continue
        key = (
            f"{record['sample_index']}|{record['timestep']}|"
            f"{record['eps_rms']}|{record['direction']}"
        )
        pair_groups.setdefault(key, {})[str(record["sign"])] = record

    pair_summaries = {}
    for key, signs in pair_groups.items():
        if "1" not in signs or "-1" not in signs:
            continue
        plus = float(signs["1"]["id_sim_mean"])
        minus = float(signs["-1"]["id_sim_mean"])
        direction = str(signs["1"]["direction"])
        timestep = int(signs["1"]["timestep"])
        eps = float(signs["1"]["eps_rms"])
        summary_key = f"{direction}|t={timestep}|eps={eps}"
        item = pair_summaries.setdefault(
            summary_key,
            {"count": 0, "plus_better": 0, "minus_better": 0, "gaps": []},
        )
        item["count"] += 1
        item["plus_better"] += int(plus > minus)
        item["minus_better"] += int(minus > plus)
        item["gaps"].append(plus - minus)

    for item in pair_summaries.values():
        gaps = item.pop("gaps")
        item["mean_plus_minus_gap"] = float(np.mean(gaps)) if gaps else float("nan")
        item["median_plus_minus_gap"] = float(np.median(gaps)) if gaps else float("nan")

    return {
        "group_summaries": group_summaries,
        "plus_minus_summaries": pair_summaries,
    }


def _write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Perturbation Direction Diagnostic",
        "",
        f"- Clips attempted: {summary['clips_attempted']}",
        f"- Records: {summary['record_count']}",
        "",
        "## Direction And Sign",
        "",
    ]
    for key, item in sorted(summary["metrics"]["group_summaries"].items()):
        lines.append(
            f"- `{key}`: n={item['count']}, mean_delta={item['mean_delta_id_sim']:.8f}, "
            f"median_delta={item['median_delta_id_sim']:.8f}, "
            f"pos={item['positive']}, neg={item['negative']}"
        )
    lines.extend(["", "## Plus Minus Directionality", ""])
    for key, item in sorted(summary["metrics"]["plus_minus_summaries"].items()):
        lines.append(
            f"- `{key}`: n={item['count']}, +better={item['plus_better']}, "
            f"-better={item['minus_better']}, "
            f"mean_gap={item['mean_plus_minus_gap']:.8f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference/long.yaml")
    parser.add_argument("--reward-config", default="hallo2_lrm_reward/configs/hdtf_identity_reward_grad_align_v1.yaml")
    parser.add_argument("--reward-checkpoint", default="hallo2_lrm_reward/outputs/hdtf_identity_reward_grad_align_v1/final")
    parser.add_argument("--output-root", default="hallo2_lrm_reward/outputs/perturbation_direction_diagnostic_grad_align_v1")
    parser.add_argument("--identity-split", default="all")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-clips", type=int, default=3)
    parser.add_argument("--timesteps", default="49,24")
    parser.add_argument("--eps-rms", default="0.01")
    parser.add_argument("--directions", default="random,reward_grad,teacher_proxy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-per-clip", action="store_true", default=True)
    parser.add_argument("--audio-key", default=None)
    parser.add_argument("--face-model-root", default="hallo2/pretrained_models/face_analysis")
    parser.add_argument("--num-id-frames", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    _patch_cv2_png_writer()
    output_root = Path(_resolve_existing_or_repo(args.output_root))
    output_root.mkdir(parents=True, exist_ok=True)
    records_path = output_root / "perturbation_records.jsonl"
    failed_path = output_root / "failed.jsonl"
    selected_path = output_root / "selected_clips.jsonl"
    if args.overwrite:
        for path in (records_path, failed_path, selected_path):
            if path.exists():
                path.unlink()

    config_path = _resolve_config_path(args.config, fallback_root=HALLO2_ROOT)
    reward_config_path = _resolve_config_path(args.reward_config, fallback_root=REPO_ROOT)
    config = OmegaConf.load(config_path)
    _resolve_hallo2_paths(config)
    reward_cfg = OmegaConf.load(reward_config_path)

    timesteps = _parse_ints(args.timesteps)
    eps_values = _parse_floats(args.eps_rms)
    directions = [
        item.strip()
        for item in args.directions.replace(",", " ").split()
        if item.strip()
    ]
    rows, total_split_rows = _load_rows(
        reward_config_path,
        identity_split=args.identity_split,
        start_index=int(args.start_index),
        num_clips=int(args.num_clips),
    )
    if not rows:
        raise ValueError("No rows selected")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    weight_dtype = _weight_dtype(str(config.weight_dtype))
    print(
        f"[{_now()}] perturbation diagnostic rows={len(rows)}/{total_split_rows}, "
        f"timesteps={timesteps}, eps={eps_values}, directions={directions}, device={device}",
        flush=True,
    )

    os.chdir(HALLO2_ROOT)
    scheduler, net, pipeline = _build_hallo2_runtime(config, device, weight_dtype)
    reward_model = _build_reward_model(args.reward_checkpoint, net, pipeline, scheduler, device)
    if getattr(reward_model, "video_condition_mode", "") != "zt_t_only":
        raise ValueError(
            "This diagnostic currently expects a zt_t_only identity reward checkpoint"
        )

    teacher_loss_cfg = reward_cfg.get("loss", {})
    teacher_model_path = _resolve_repo_path(
        str(
            teacher_loss_cfg.get(
                "teacher_model_path",
                "hallo2/pretrained_models/face_analysis/models/glintr100.onnx",
            )
        )
    )
    teacher_cfg = GradientAlignedPairwiseRewardCriterionConfig(
        teacher_model_path=str(teacher_model_path),
        teacher_input_size=int(teacher_loss_cfg.get("teacher_input_size", 112)),
        teacher_crop_ratio=float(teacher_loss_cfg.get("teacher_crop_ratio", 0.75)),
        teacher_num_frames=int(teacher_loss_cfg.get("teacher_num_frames", 1)),
    )
    teacher_criterion = GradientAlignedPairwiseRewardCriterion(teacher_cfg)

    audio_key = args.audio_key or str(reward_cfg.dataset.audio_key)
    condition_loader = PreprocessedConditionLoader(
        image_size=(int(config.data.source_image.width), int(config.data.source_image.height)),
        clip_length=int(config.data.n_sample_frames),
        audio_key=audio_key,
        recompute_audio=False,
    )
    face_root = Path(args.face_model_root)
    if not face_root.is_absolute():
        face_root = REPO_ROOT / face_root
    face_app = build_face_app(face_root, device="cuda" if device.type == "cuda" else "cpu")

    run_meta = {
        "started_at": _now(),
        "config": str(config_path),
        "reward_config": str(reward_config_path),
        "reward_checkpoint": str(_resolve_existing_or_repo(args.reward_checkpoint)),
        "output_root": str(output_root),
        "identity_split": args.identity_split,
        "start_index": int(args.start_index),
        "num_clips": len(rows),
        "timesteps": timesteps,
        "eps_rms": eps_values,
        "directions": directions,
        "seed": int(args.seed),
        "seed_per_clip": bool(args.seed_per_clip),
        "audio_key": audio_key,
        "teacher_cfg": asdict(teacher_cfg),
    }
    (output_root / "run_meta.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )

    records: List[dict] = []
    for local_index, row in enumerate(rows):
        sample_index = int(args.start_index + local_index)
        sample_name = f"{sample_index:04d}_{row['clip_id']}"
        seed = int(args.seed + sample_index if args.seed_per_clip else args.seed)
        print(f"[{_now()}] sample {sample_name}", flush=True)
        _write_jsonl(
            selected_path,
            {
                "sample_index": sample_index,
                "clip_id": row["clip_id"],
                "identity_key": row["identity_key"],
                "ref_image_path": row["ref_image_path"],
                "audio_path": row["audio_path"],
            },
        )
        try:
            condition = condition_loader.load(row)
            chunk = _chunk_inputs(config, net, condition, chunk_index=0)
            baseline_output = _run_chunk(
                config=config,
                pipeline=pipeline,
                chunk=chunk,
                seed=seed,
                capture_timesteps=timesteps,
            )
            baseline_video = output_root / "videos" / sample_name / "baseline.mp4"
            _save_chunk_video(
                video_tensor=baseline_output.videos,
                output_path=baseline_video,
                audio_path=row["audio_path"],
                chunk_start=int(chunk["chunk_start"]),
                fps=int(config.data.export_video.fps),
            )
            baseline_id = id_similarity(
                ref_image_path=row["ref_image_path"],
                gen_video_path=baseline_video,
                face_app=face_app,
                num_frames=int(args.num_id_frames),
            )
            base_record = {
                "variant": "baseline",
                "sample_index": sample_index,
                "clip_id": row["clip_id"],
                "identity_key": row["identity_key"],
                "video_path": str(baseline_video),
                **baseline_id,
            }
            records.append(base_record)
            _write_jsonl(records_path, base_record)

            for timestep in timesteps:
                capture = (baseline_output.captured_latents or {}).get(int(timestep))
                if capture is None:
                    raise RuntimeError(f"Did not capture timestep {timestep}")
                latents = capture["latents"]
                next_step_index = int(capture["next_step_index"])
                for direction_name in directions:
                    direction_info = _direction_payload(
                        name=direction_name,
                        reward_model=reward_model,
                        teacher_criterion=teacher_criterion,
                        latents=latents,
                        timestep=int(timestep),
                        face_emb=chunk["face_emb"],
                        seed=seed + 1009 * int(timestep) + len(direction_name),
                    )
                    direction = direction_info["direction"]
                    for eps in eps_values:
                        delta = _normalized_delta(direction, eps, latents.dtype)
                        for sign in (1, -1):
                            variant_latents = (latents + float(sign) * delta).detach()
                            variant_name = f"t{timestep}_{direction_name}_eps{eps:g}_{'plus' if sign > 0 else 'minus'}"
                            output_video = output_root / "videos" / sample_name / f"{variant_name}.mp4"
                            if args.overwrite or not output_video.exists():
                                variant_output = _run_chunk(
                                    config=config,
                                    pipeline=pipeline,
                                    chunk=chunk,
                                    seed=seed,
                                    initial_latents=variant_latents,
                                    start_step_index=next_step_index,
                                )
                                _save_chunk_video(
                                    video_tensor=variant_output.videos,
                                    output_path=output_video,
                                    audio_path=row["audio_path"],
                                    chunk_start=int(chunk["chunk_start"]),
                                    fps=int(config.data.export_video.fps),
                                )
                                del variant_output
                            metrics = id_similarity(
                                ref_image_path=row["ref_image_path"],
                                gen_video_path=output_video,
                                face_app=face_app,
                                num_frames=int(args.num_id_frames),
                            )
                            record = {
                                "variant": "perturbed",
                                "sample_index": sample_index,
                                "clip_id": row["clip_id"],
                                "identity_key": row["identity_key"],
                                "timestep": int(timestep),
                                "next_step_index": next_step_index,
                                "direction": direction_name,
                                "sign": int(sign),
                                "eps_rms": float(eps),
                                "direction_score_before": direction_info["score_before"],
                                "direction_rms": direction_info["direction_rms"],
                                "baseline_id_sim_mean": baseline_id["id_sim_mean"],
                                "delta_id_sim_mean": metrics["id_sim_mean"] - baseline_id["id_sim_mean"],
                                "video_path": str(output_video),
                                **metrics,
                            }
                            records.append(record)
                            _write_jsonl(records_path, record)
                            print(
                                f"[{_now()}] {sample_name} {variant_name}: "
                                f"delta_id={record['delta_id_sim_mean']:.6f}",
                                flush=True,
                            )
                            del variant_latents
                    del direction
                del latents
            del baseline_output, condition, chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            fail = {
                "time": _now(),
                "sample_index": sample_index,
                "clip_id": row.get("clip_id"),
                "identity_key": row.get("identity_key"),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
            _write_jsonl(failed_path, fail)
            print(f"[{_now()}] failed {sample_name}: {exc}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "run_meta": run_meta,
        "clips_attempted": len(rows),
        "record_count": len(records),
        "metrics": _summarize(records),
        "finished_at": _now(),
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_root / "summary.md", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), flush=True)


if __name__ == "__main__":
    main()
