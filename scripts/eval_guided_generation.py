#!/usr/bin/env python3
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hallo2_lrm_reward.evaluation.io import load_eval_pairs, pair_scan_summary
from hallo2_lrm_reward.evaluation.reward_diag import summarize_reward_log
from hallo2_lrm_reward.evaluation.temporal import frame_difference_consistency
from hallo2_lrm_reward.evaluation.video import load_video_array, read_video_frames


def _parse_metrics(value: str) -> set[str]:
    metrics = {item.strip().lower() for item in value.replace(",", " ").split() if item.strip()}
    if "all" in metrics:
        return {"id", "lse", "fid", "fvd", "frame_diff", "reward"}
    return metrics


def _prefix(prefix: str, values: Dict[str, float]) -> Dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _delta(records: dict, key: str) -> None:
    baseline_key = f"baseline_{key}"
    guided_key = f"guided_{key}"
    if baseline_key in records and guided_key in records:
        records[f"delta_{key}"] = records[guided_key] - records[baseline_key]


def _finite_values(records: Iterable[dict], key: str) -> List[float]:
    values = []
    for record in records:
        value = record.get(key)
        if value is not None and isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _mean(records: Iterable[dict], key: str) -> float:
    values = _finite_values(records, key)
    return float(np.mean(values)) if values else float("nan")


def _summarize_records(records: List[dict]) -> Dict[str, float]:
    keys = sorted({key for record in records for key, value in record.items() if isinstance(value, (int, float))})
    return {f"{key}_mean": _mean(records, key) for key in keys}


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# HALLO2 Reward Guidance Evaluation",
        "",
        f"- Total selected clips: {summary['scan']['total']}",
        f"- Complete pairs: {summary['scan']['complete_pairs']}",
        f"- Evaluated pairs: {summary['evaluated_pairs']}",
        f"- Metrics: {', '.join(summary['metrics_requested'])}",
        "",
        "## Distribution Metrics",
        "",
    ]
    for key, value in sorted(summary.get("distribution_metrics", {}).items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Pair Metric Means", ""])
    for key, value in sorted(summary.get("pair_metric_means", {}).items()):
        lines.append(f"- `{key}`: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-root", default="hallo2_lrm_reward/outputs/hdtf_100clips_reward_guidance")
    parser.add_argument("--manifest", default="hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl")
    parser.add_argument("--selected-clips", default=None)
    parser.add_argument("--baseline-label", default="scale0")
    parser.add_argument("--guided-label", default="scale0p01")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--metrics", default="all")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-id-frames", type=int, default=16)
    parser.add_argument("--num-fid-frames", type=int, default=16)
    parser.add_argument("--num-fvd-frames", type=int, default=64)
    parser.add_argument("--face-model-root", default="hallo2/pretrained_models/face_analysis")
    parser.add_argument("--eval-model-root", default="hallo2_lrm_reward/eval_models")
    args = parser.parse_args()

    generation_root = (REPO_ROOT / args.generation_root).resolve() if not Path(args.generation_root).is_absolute() else Path(args.generation_root)
    manifest = (REPO_ROOT / args.manifest).resolve() if not Path(args.manifest).is_absolute() else Path(args.manifest)
    selected = None
    if args.selected_clips:
        selected = (REPO_ROOT / args.selected_clips).resolve() if not Path(args.selected_clips).is_absolute() else Path(args.selected_clips)
    output_dir = Path(args.output_dir) if args.output_dir else generation_root / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = _parse_metrics(args.metrics)
    pairs = load_eval_pairs(
        generation_root=generation_root,
        manifest_path=manifest,
        selected_clips_path=selected,
        baseline_label=args.baseline_label,
        guided_label=args.guided_label,
    )
    scan = pair_scan_summary(pairs)
    complete_pairs = [pair for pair in pairs if pair.complete]
    if args.limit == 0:
        summary = {
            "scan": scan,
            "evaluated_pairs": 0,
            "metrics_requested": sorted(metrics),
            "pair_metric_means": {},
            "distribution_metrics": {},
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _write_markdown(output_dir / "summary.md", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    if args.limit > 0:
        complete_pairs = complete_pairs[: args.limit]

    face_app = None
    if "id" in metrics:
        from hallo2_lrm_reward.evaluation.identity import build_face_app

        face_root = (REPO_ROOT / args.face_model_root).resolve() if not Path(args.face_model_root).is_absolute() else Path(args.face_model_root)
        face_app = build_face_app(face_root, device=args.device)

    lse = None
    if "lse" in metrics:
        from hallo2_lrm_reward.evaluation.sync_lse import SyncNetLSE

        model_root = (REPO_ROOT / args.eval_model_root).resolve() if not Path(args.eval_model_root).is_absolute() else Path(args.eval_model_root)
        lse = SyncNetLSE(model_dir=model_root / "syncnet", device=args.device)

    fid_extractor = None
    frechet_distance_fn = None
    if "fid" in metrics:
        from hallo2_lrm_reward.evaluation.frechet import InceptionFIDExtractor, frechet_distance

        fid_extractor = InceptionFIDExtractor(device=args.device)
        frechet_distance_fn = frechet_distance

    fvd_extractor = None
    if "fvd" in metrics:
        from hallo2_lrm_reward.evaluation.frechet import I3DFVDExtractor, frechet_distance

        frechet_distance_fn = frechet_distance
        model_root = (REPO_ROOT / args.eval_model_root).resolve() if not Path(args.eval_model_root).is_absolute() else Path(args.eval_model_root)
        fvd_extractor = I3DFVDExtractor(model_root / "fvd" / "i3d_torchscript.pt", device=args.device)

    records = []
    fid_gt, fid_baseline, fid_guided = [], [], []
    fvd_gt, fvd_baseline, fvd_guided = [], [], []

    for pair in tqdm(complete_pairs, desc="eval guided generation"):
        record = {
            "sample_index": pair.sample_index,
            "clip_id": pair.clip_id,
            "identity_key": pair.identity_key,
        }
        if face_app is not None:
            from hallo2_lrm_reward.evaluation.identity import id_similarity

            base_id = id_similarity(ref_image_path=pair.ref_image_path, gen_video_path=pair.baseline_video_path, face_app=face_app, num_frames=args.num_id_frames)
            guided_id = id_similarity(ref_image_path=pair.ref_image_path, gen_video_path=pair.guided_video_path, face_app=face_app, num_frames=args.num_id_frames)
            record.update(_prefix("baseline", base_id))
            record.update(_prefix("guided", guided_id))
            for key in base_id:
                _delta(record, key)

        if lse is not None:
            base_lse = lse.evaluate(pair.baseline_video_path)
            guided_lse = lse.evaluate(pair.guided_video_path)
            record.update(_prefix("baseline", base_lse))
            record.update(_prefix("guided", guided_lse))
            for key in base_lse:
                _delta(record, key)

        if "frame_diff" in metrics:
            base_fd = frame_difference_consistency(gt_video_path=pair.gt_video_path, gen_video_path=pair.baseline_video_path)
            guided_fd = frame_difference_consistency(gt_video_path=pair.gt_video_path, gen_video_path=pair.guided_video_path)
            record.update(_prefix("baseline", base_fd))
            record.update(_prefix("guided", guided_fd))
            for key in base_fd:
                _delta(record, key)

        if "reward" in metrics:
            record.update(summarize_reward_log(pair.reward_log_path))

        if fid_extractor is not None:
            fid_gt.append(fid_extractor.features_from_frames(read_video_frames(pair.gt_video_path, max_frames=args.num_fid_frames)))
            fid_baseline.append(fid_extractor.features_from_frames(read_video_frames(pair.baseline_video_path, max_frames=args.num_fid_frames)))
            fid_guided.append(fid_extractor.features_from_frames(read_video_frames(pair.guided_video_path, max_frames=args.num_fid_frames)))

        if fvd_extractor is not None:
            fvd_gt.append(fvd_extractor.features_from_videos([load_video_array(pair.gt_video_path, num_frames=args.num_fvd_frames)]))
            fvd_baseline.append(fvd_extractor.features_from_videos([load_video_array(pair.baseline_video_path, num_frames=args.num_fvd_frames)]))
            fvd_guided.append(fvd_extractor.features_from_videos([load_video_array(pair.guided_video_path, num_frames=args.num_fvd_frames)]))

        records.append(record)

    distribution_metrics = {}
    if fid_extractor is not None and fid_gt:
        gt = np.concatenate(fid_gt, axis=0)
        baseline = np.concatenate(fid_baseline, axis=0)
        guided = np.concatenate(fid_guided, axis=0)
        distribution_metrics["fid_gt_vs_baseline"] = frechet_distance_fn(gt, baseline)
        distribution_metrics["fid_gt_vs_guided"] = frechet_distance_fn(gt, guided)
        distribution_metrics["delta_fid_gt_vs_guided_minus_baseline"] = (
            distribution_metrics["fid_gt_vs_guided"] - distribution_metrics["fid_gt_vs_baseline"]
        )
    if fvd_extractor is not None and fvd_gt:
        gt = np.concatenate(fvd_gt, axis=0)
        baseline = np.concatenate(fvd_baseline, axis=0)
        guided = np.concatenate(fvd_guided, axis=0)
        distribution_metrics["fvd_gt_vs_baseline"] = frechet_distance_fn(gt, baseline)
        distribution_metrics["fvd_gt_vs_guided"] = frechet_distance_fn(gt, guided)
        distribution_metrics["delta_fvd_gt_vs_guided_minus_baseline"] = (
            distribution_metrics["fvd_gt_vs_guided"] - distribution_metrics["fvd_gt_vs_baseline"]
        )

    summary = {
        "scan": scan,
        "evaluated_pairs": len(records),
        "metrics_requested": sorted(metrics),
        "pair_metric_means": _summarize_records(records),
        "distribution_metrics": distribution_metrics,
    }
    _write_jsonl(output_dir / "pair_metrics.jsonl", records)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(output_dir / "summary.md", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
