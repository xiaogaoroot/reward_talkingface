import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def _mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def summarize_reward_log(path: str | Path) -> Dict[str, float]:
    path = Path(path)
    if not path.exists():
        return {"reward_steps": 0.0}
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return {"reward_steps": 0.0}
    score_gain = [
        float(row["score_after"]) - float(row["score_before"])
        for row in rows
        if "score_after" in row and "score_before" in row
    ]
    return {
        "reward_steps": float(len(rows)),
        "reward_score_gain_mean": _mean(score_gain),
        "reward_score_before_mean": _mean([float(row["score_before"]) for row in rows if "score_before" in row]),
        "reward_score_after_mean": _mean([float(row["score_after"]) for row in rows if "score_after" in row]),
        "reward_grad_rms_mean": _mean([float(row["grad_rms"]) for row in rows if "grad_rms" in row]),
        "reward_delta_rms_mean": _mean([float(row["delta_rms"]) for row in rows if "delta_rms" in row]),
    }
