#!/usr/bin/env python3
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, List, Sequence


def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _values(rows: Iterable[dict], key: str) -> List[float]:
    return [float(row[key]) for row in rows if _finite(row.get(key))]


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def _median(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return float(sorted_values[mid])
    return float(0.5 * (sorted_values[mid - 1] + sorted_values[mid]))


def _summary(values: Sequence[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "positive": 0,
            "negative": 0,
            "zero": 0,
        }
    return {
        "count": len(values),
        "mean": _mean(values),
        "median": _median(values),
        "min": float(min(values)),
        "max": float(max(values)),
        "positive": int(sum(value > 0 for value in values)),
        "negative": int(sum(value < 0 for value in values)),
        "zero": int(sum(value == 0 for value in values)),
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    x_mean = _mean(xs)
    y_mean = _mean(ys)
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x in xs))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for y in ys))
    den = x_den * y_den
    return float(num / den) if den > 0 else float("nan")


def _ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = rank
        i = j
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    return _pearson(_ranks(xs), _ranks(ys))


def _correlation(rows: Sequence[dict], x_key: str, y_key: str) -> dict:
    pairs = [
        (float(row[x_key]), float(row[y_key]))
        for row in rows
        if _finite(row.get(x_key)) and _finite(row.get(y_key))
    ]
    if not pairs:
        return {"count": 0, "pearson": float("nan"), "spearman": float("nan")}
    xs, ys = zip(*pairs)
    return {
        "count": len(pairs),
        "pearson": _pearson(xs, ys),
        "spearman": _spearman(xs, ys),
    }


def _sample_name(row: dict) -> str:
    return f"{int(row['sample_index']):04d}_{row['clip_id']}"


def _reward_log_path(generation_root: Path, guided_label: str, row: dict) -> Path:
    return generation_root / guided_label / _sample_name(row) / "reward_guidance_log.jsonl"


def _load_timestep_rows(
    *,
    pair_rows: Sequence[dict],
    generation_root: Path,
    guided_label: str,
) -> List[dict]:
    rows = []
    for pair in pair_rows:
        log_path = _reward_log_path(generation_root, guided_label, pair)
        if not log_path.exists():
            continue
        id_delta = pair.get("delta_id_sim_mean")
        frame_diff_delta = pair.get("delta_frame_diff_l1")
        for log_row in _read_jsonl(log_path):
            if not (_finite(log_row.get("score_before")) and _finite(log_row.get("score_after"))):
                continue
            row = dict(log_row)
            row["sample_index"] = pair["sample_index"]
            row["clip_id"] = pair["clip_id"]
            row["identity_key"] = pair.get("identity_key", "")
            row["delta_id_sim_mean"] = id_delta
            row["delta_frame_diff_l1"] = frame_diff_delta
            row["score_gain"] = float(row["score_after"]) - float(row["score_before"])
            rows.append(row)
    return rows


def _group_summary(rows: Sequence[dict], group_key: str) -> List[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key, ""))].append(row)
    summaries = []
    for key, group_rows in groups.items():
        id_deltas = _values(group_rows, "delta_id_sim_mean")
        reward_gains = _values(group_rows, "reward_score_gain_mean")
        summaries.append(
            {
                group_key: key,
                "count": len(group_rows),
                "id_delta_mean": _mean(id_deltas),
                "id_delta_median": _median(id_deltas),
                "id_delta_positive": int(sum(value > 0 for value in id_deltas)),
                "id_delta_negative": int(sum(value < 0 for value in id_deltas)),
                "reward_gain_mean": _mean(reward_gains),
            }
        )
    return sorted(summaries, key=lambda item: (item["id_delta_mean"], -item["count"]))


def _timestep_summary(timestep_rows: Sequence[dict]) -> List[dict]:
    groups = defaultdict(list)
    for row in timestep_rows:
        if _finite(row.get("timestep")):
            groups[int(row["timestep"])].append(row)
    summaries = []
    for timestep, rows in sorted(groups.items(), reverse=True):
        summaries.append(
            {
                "timestep": timestep,
                "count": len(rows),
                "score_gain_mean": _mean(_values(rows, "score_gain")),
                "score_before_mean": _mean(_values(rows, "score_before")),
                "grad_rms_mean": _mean(_values(rows, "grad_rms")),
                "delta_rms_mean": _mean(_values(rows, "delta_rms")),
                "corr_score_gain_vs_id_delta": _correlation(rows, "score_gain", "delta_id_sim_mean"),
                "corr_grad_rms_vs_id_delta": _correlation(rows, "grad_rms", "delta_id_sim_mean"),
            }
        )
    return summaries


def _write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Reward Guidance Mismatch Analysis",
        "",
        f"- Pair metrics: `{summary['inputs']['pair_metrics']}`",
        f"- Generation root: `{summary['inputs']['generation_root']}`",
        f"- Guided label: `{summary['inputs']['guided_label']}`",
        f"- Clips: {summary['clip_count']}",
        "",
        "## Main Finding",
        "",
        f"- ID-Sim delta mean: {summary['metrics']['delta_id_sim_mean']['mean']:.8f}",
        f"- ID-Sim improved clips: {summary['metrics']['delta_id_sim_mean']['positive']} / {summary['clip_count']}",
        f"- Reward gain mean: {summary['metrics']['reward_score_gain_mean']['mean']:.8f}",
        f"- Reward gain positive clips: {summary['metrics']['reward_score_gain_mean']['positive']} / {summary['clip_count']}",
        f"- Correlation reward gain vs ID delta, Pearson: {summary['correlations']['reward_score_gain_mean_vs_delta_id_sim_mean']['pearson']:.6f}",
        f"- Correlation reward gain vs ID delta, Spearman: {summary['correlations']['reward_score_gain_mean_vs_delta_id_sim_mean']['spearman']:.6f}",
        "",
        "## Metric Summaries",
        "",
    ]
    for key, value in summary["metrics"].items():
        lines.append(
            f"- `{key}`: mean={value['mean']:.8f}, median={value['median']:.8f}, "
            f"min={value['min']:.8f}, max={value['max']:.8f}, "
            f"pos={value['positive']}, neg={value['negative']}"
        )
    lines.extend(["", "## Correlations With ID Delta", ""])
    for key, value in summary["correlations"].items():
        lines.append(
            f"- `{key}`: n={value['count']}, pearson={value['pearson']:.6f}, "
            f"spearman={value['spearman']:.6f}"
        )
    lines.extend(["", "## Worst Identity Groups", ""])
    for row in summary["identity_groups"][:10]:
        lines.append(
            f"- `{row['identity_key']}`: n={row['count']}, id_delta_mean={row['id_delta_mean']:.8f}, "
            f"pos={row['id_delta_positive']}, neg={row['id_delta_negative']}, "
            f"reward_gain_mean={row['reward_gain_mean']:.8f}"
        )
    lines.extend(["", "## Best Identity Groups", ""])
    for row in summary["identity_groups"][-10:][::-1]:
        lines.append(
            f"- `{row['identity_key']}`: n={row['count']}, id_delta_mean={row['id_delta_mean']:.8f}, "
            f"pos={row['id_delta_positive']}, neg={row['id_delta_negative']}, "
            f"reward_gain_mean={row['reward_gain_mean']:.8f}"
        )
    lines.extend(["", "## Worst Clips", ""])
    for row in summary["worst_clips"]:
        lines.append(
            f"- `{row['clip_id']}`: id_delta={row['delta_id_sim_mean']:.8f}, "
            f"baseline={row['baseline_id_sim_mean']:.8f}, guided={row['guided_id_sim_mean']:.8f}, "
            f"reward_gain={row['reward_score_gain_mean']:.8f}"
        )
    lines.extend(["", "## Best Clips", ""])
    for row in summary["best_clips"]:
        lines.append(
            f"- `{row['clip_id']}`: id_delta={row['delta_id_sim_mean']:.8f}, "
            f"baseline={row['baseline_id_sim_mean']:.8f}, guided={row['guided_id_sim_mean']:.8f}, "
            f"reward_gain={row['reward_score_gain_mean']:.8f}"
        )
    lines.extend(["", "## Timestep Summary", ""])
    for row in summary["timestep_summary"]:
        corr = row["corr_score_gain_vs_id_delta"]
        lines.append(
            f"- t={row['timestep']}: gain_mean={row['score_gain_mean']:.8f}, "
            f"grad_rms_mean={row['grad_rms_mean']:.8f}, "
            f"corr_gain_id={corr['pearson']:.6f}/{corr['spearman']:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-metrics", required=True)
    parser.add_argument("--generation-root", required=True)
    parser.add_argument("--guided-label", default="scale0p01")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pair_metrics = Path(args.pair_metrics).resolve()
    generation_root = Path(args.generation_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pair_rows = _read_jsonl(pair_metrics)
    timestep_rows = _load_timestep_rows(
        pair_rows=pair_rows,
        generation_root=generation_root,
        guided_label=args.guided_label,
    )

    metric_keys = [
        "delta_id_sim_mean",
        "delta_id_sim_median",
        "delta_id_sim_min",
        "delta_frame_diff_l1",
        "delta_frame_diff_mse",
        "delta_lse_confidence",
        "delta_lse_distance",
        "reward_score_gain_mean",
        "reward_score_before_mean",
        "reward_score_after_mean",
        "reward_grad_rms_mean",
        "reward_delta_rms_mean",
    ]
    correlation_x_keys = [
        "reward_score_gain_mean",
        "reward_score_before_mean",
        "reward_score_after_mean",
        "reward_grad_rms_mean",
        "reward_delta_rms_mean",
        "baseline_id_sim_mean",
        "baseline_frame_diff_gen_mean",
        "baseline_lse_confidence",
    ]

    sortable = [row for row in pair_rows if _finite(row.get("delta_id_sim_mean"))]
    worst = sorted(sortable, key=lambda row: float(row["delta_id_sim_mean"]))[:10]
    best = sorted(sortable, key=lambda row: float(row["delta_id_sim_mean"]), reverse=True)[:10]

    summary = {
        "inputs": {
            "pair_metrics": str(pair_metrics),
            "generation_root": str(generation_root),
            "guided_label": args.guided_label,
        },
        "clip_count": len(pair_rows),
        "reward_log_step_count": len(timestep_rows),
        "metrics": {key: _summary(_values(pair_rows, key)) for key in metric_keys},
        "correlations": {
            f"{key}_vs_delta_id_sim_mean": _correlation(pair_rows, key, "delta_id_sim_mean")
            for key in correlation_x_keys
        },
        "identity_groups": _group_summary(pair_rows, "identity_key"),
        "timestep_summary": _timestep_summary(timestep_rows),
        "worst_clips": worst,
        "best_clips": best,
    }

    (output_dir / "mismatch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "mismatch_summary.md", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
