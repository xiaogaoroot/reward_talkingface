#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
HALLO2_ROOT = REPO_ROOT / "hallo2"
ENV_BIN = REPO_ROOT / "envs" / "hallo2" / "bin"
if ENV_BIN.exists():
    os.environ["PATH"] = f"{ENV_BIN}:{os.environ.get('PATH', '')}"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hallo2_lrm_reward.evaluation.identity import build_face_app, id_similarity


def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _parse_labels(value: str) -> List[str]:
    labels = [part.strip() for part in value.replace(",", " ").split() if part.strip()]
    if len(labels) < 2:
        raise ValueError("At least two candidate labels are required")
    return labels


def _load_manifest(path: Path) -> Dict[str, dict]:
    rows = _read_jsonl(path)
    return {str(row["clip_id"]): row for row in rows}


def _load_selected(path: Path) -> Dict[Tuple[int, str], dict]:
    rows = _read_jsonl(path)
    result = {}
    for row in rows:
        key = (int(row["sample_index"]), str(row["clip_id"]))
        result[key] = dict(row)
    return result


def _candidate_dirs(generation_root: Path, label: str) -> Iterable[Path]:
    label_dir = generation_root / label
    if not label_dir.exists():
        raise FileNotFoundError(f"Missing candidate directory: {label_dir}")
    for path in sorted(label_dir.iterdir()):
        if path.is_dir():
            yield path


def _load_capture_records(
    *,
    generation_root: Path,
    candidate_labels: List[str],
    selected_keys: Optional[set[Tuple[int, str]]],
) -> List[dict]:
    records = []
    for label in candidate_labels:
        for run_dir in _candidate_dirs(generation_root, label):
            capture_path = run_dir / "captured_latents.jsonl"
            if not capture_path.exists():
                continue
            for row in _read_jsonl(capture_path):
                sample_index = int(row["sample_index"])
                clip_id = str(row["clip_id"])
                if selected_keys is not None and (sample_index, clip_id) not in selected_keys:
                    continue
                item = dict(row)
                item["candidate_label"] = label
                item["latent_path"] = str(_resolve_path(item["latent_path"]))
                item["output_video_path"] = str(_resolve_path(item["output_video_path"]))
                records.append(item)
    return records


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def _compute_teacher_scores(
    records: List[dict],
    selected_by_key: Dict[Tuple[int, str], dict],
    manifest_by_clip: Dict[str, dict],
    *,
    face_model_root: Path,
    device: str,
    num_id_frames: int,
) -> Dict[str, dict]:
    app = build_face_app(face_model_root, device=device)
    cache: Dict[str, dict] = {}
    for record in records:
        video_path = str(record["output_video_path"])
        if video_path in cache:
            continue
        sample_key = (int(record["sample_index"]), str(record["clip_id"]))
        selected = selected_by_key.get(sample_key, {})
        manifest_row = manifest_by_clip[str(record["clip_id"])]
        ref_image_path = selected.get("ref_image_path") or manifest_row.get("ref_image")
        if ref_image_path is None:
            ref_image_path = (
                REPO_ROOT
                / "dataset"
                / "HDTF"
                / "processed_hallo2"
                / "ref_images"
                / f"{record['clip_id']}.png"
            )
        metrics = id_similarity(
            ref_image_path=_resolve_path(ref_image_path),
            gen_video_path=video_path,
            face_app=app,
            num_frames=int(num_id_frames),
        )
        cache[video_path] = metrics
    return cache


def _build_groups(
    records: List[dict],
    selected_by_key: Dict[Tuple[int, str], dict],
    manifest_by_clip: Dict[str, dict],
    teacher_by_video: Dict[str, dict],
    *,
    candidate_labels: List[str],
    audio_key: str,
    min_detection_rate: float,
    min_teacher_gap: float,
) -> Tuple[List[dict], dict]:
    grouped = defaultdict(list)
    for record in records:
        key = (
            int(record["sample_index"]),
            str(record["clip_id"]),
            int(record["chunk_index"]),
            int(record["timestep"]),
        )
        grouped[key].append(record)

    output_rows = []
    skipped = defaultdict(int)
    expected_labels = set(candidate_labels)
    for key, items in sorted(grouped.items()):
        sample_index, clip_id, chunk_index, timestep = key
        labels = {str(item["candidate_label"]) for item in items}
        if labels != expected_labels:
            skipped["missing_candidate"] += 1
            continue
        by_label = {str(item["candidate_label"]): item for item in items}
        ordered = [by_label[label] for label in candidate_labels]
        manifest_row = manifest_by_clip[clip_id]
        selected = selected_by_key.get((sample_index, clip_id), {})
        ref_image_path = selected.get("ref_image_path") or manifest_row.get("ref_image")
        if ref_image_path is None:
            ref_image_path = (
                REPO_ROOT
                / "dataset"
                / "HDTF"
                / "processed_hallo2"
                / "ref_images"
                / f"{clip_id}.png"
            )
        generation_alphas = {
            float(item.get("generation_face_emb_alpha", 1.0)) for item in ordered
        }
        reward_alphas = {
            item.get("reward_face_emb_alpha", 1.0) for item in ordered
        }
        if len(generation_alphas) != 1 or len(reward_alphas) != 1:
            skipped["mixed_condition_alpha"] += 1
            continue

        candidates = []
        teacher_values = []
        for item in ordered:
            teacher = teacher_by_video[str(item["output_video_path"])]
            score = float(teacher["id_sim_mean"])
            detection_rate = float(teacher["id_face_detection_rate"])
            if not _finite(score) or detection_rate < float(min_detection_rate):
                skipped["bad_teacher_score"] += 1
                candidates = []
                break
            teacher_values.append(score)
            candidates.append(
                {
                    "candidate_label": str(item["candidate_label"]),
                    "latent_path": str(item["latent_path"]),
                    "video_path": str(item["output_video_path"]),
                    "teacher_id_sim": score,
                    "id_sim_median": float(teacher["id_sim_median"]),
                    "id_sim_min": float(teacher["id_sim_min"]),
                    "id_face_detection_rate": detection_rate,
                    "scale": float(item.get("scale", 0.0)),
                }
            )
        if not candidates:
            continue
        if max(teacher_values) - min(teacher_values) < float(min_teacher_gap):
            skipped["teacher_gap_too_small"] += 1
            continue

        output_rows.append(
            {
                "group_key": f"{sample_index:04d}_{clip_id}_chunk{chunk_index:03d}_t{timestep:04d}",
                "sample_index": int(sample_index),
                "clip_id": clip_id,
                "identity_key": str(selected.get("identity_key") or manifest_row.get("identity_key", "")),
                "ref_image_path": str(_resolve_path(ref_image_path)),
                "face_emb_path": str(_resolve_path(manifest_row["face_emb_path"])),
                "audio_path": str(_resolve_path(selected.get("audio_path") or manifest_row["audio_path"])),
                "audio_emb_path": str(_resolve_path(manifest_row[audio_key])),
                "mask_path": str(_resolve_path(manifest_row["mask_path"])),
                "sep_mask_border": str(_resolve_path(manifest_row["sep_mask_border"])),
                "sep_mask_face": str(_resolve_path(manifest_row["sep_mask_face"])),
                "sep_mask_lip": str(_resolve_path(manifest_row["sep_mask_lip"])),
                "chunk_index": int(chunk_index),
                "timestep": int(timestep),
                "generation_face_emb_alpha": float(next(iter(generation_alphas))),
                "reward_face_emb_alpha": next(iter(reward_alphas)),
                "motion_scale": ordered[0].get("motion_scale", [1.0, 1.0, 1.0]),
                "candidate_labels": list(candidate_labels),
                "candidates": candidates,
            }
        )
    return output_rows, dict(skipped)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-root", required=True)
    parser.add_argument("--candidate-labels", default="scale0,scale0p01")
    parser.add_argument("--selected-clips", default=None)
    parser.add_argument("--hdtf-manifest", default="hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl")
    parser.add_argument("--audio-key", default="vocals_emb_base_all")
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--face-model-root", default="hallo2/pretrained_models/face_analysis")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-id-frames", type=int, default=16)
    parser.add_argument("--min-detection-rate", type=float, default=0.5)
    parser.add_argument("--min-teacher-gap", type=float, default=0.0)
    args = parser.parse_args()

    generation_root = _resolve_path(args.generation_root)
    labels = _parse_labels(args.candidate_labels)
    selected_path = (
        _resolve_path(args.selected_clips)
        if args.selected_clips is not None
        else generation_root / "selected_clips.jsonl"
    )
    selected_by_key = _load_selected(selected_path)
    manifest_by_clip = _load_manifest(_resolve_path(args.hdtf_manifest))
    selected_keys = set(selected_by_key)
    records = _load_capture_records(
        generation_root=generation_root,
        candidate_labels=labels,
        selected_keys=selected_keys,
    )
    if not records:
        raise ValueError(
            f"No captured latent records found under {generation_root}; "
            "rerun generation with --capture-latent-timesteps first"
        )

    teacher_by_video = _compute_teacher_scores(
        records,
        selected_by_key,
        manifest_by_clip,
        face_model_root=_resolve_path(args.face_model_root),
        device=str(args.device),
        num_id_frames=int(args.num_id_frames),
    )
    rows, skipped = _build_groups(
        records,
        selected_by_key,
        manifest_by_clip,
        teacher_by_video,
        candidate_labels=labels,
        audio_key=str(args.audio_key),
        min_detection_rate=float(args.min_detection_rate),
        min_teacher_gap=float(args.min_teacher_gap),
    )
    output_manifest = _resolve_path(args.output_manifest)
    written = _write_jsonl(output_manifest, rows)
    summary = {
        "generation_root": str(generation_root),
        "candidate_labels": labels,
        "selected_clips": str(selected_path),
        "hdtf_manifest": str(_resolve_path(args.hdtf_manifest)),
        "capture_records": len(records),
        "unique_videos_scored": len(teacher_by_video),
        "groups_written": written,
        "skipped": skipped,
        "output_manifest": str(output_manifest),
    }
    summary_path = (
        _resolve_path(args.summary_path)
        if args.summary_path is not None
        else output_manifest.with_suffix(".summary.json")
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
