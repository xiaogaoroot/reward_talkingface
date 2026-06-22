from pathlib import Path
from typing import Dict

import numpy as np

from .video import align_frame_count, load_video_array


def frame_difference_consistency(
    *,
    gt_video_path: str | Path,
    gen_video_path: str | Path,
    num_frames: int = 64,
    size: tuple[int, int] = (256, 256),
) -> Dict[str, float]:
    gt = load_video_array(gt_video_path, num_frames=num_frames, size=size).astype(np.float32) / 255.0
    gen = load_video_array(gen_video_path, num_frames=num_frames, size=size).astype(np.float32) / 255.0
    gt, gen = align_frame_count(gt, gen)
    if len(gt) < 2:
        return {
            "frame_diff_l1": float("nan"),
            "frame_diff_mse": float("nan"),
            "frame_diff_gen_mean": float("nan"),
            "frame_diff_gt_mean": float("nan"),
        }
    gt_diff = np.abs(gt[1:] - gt[:-1])
    gen_diff = np.abs(gen[1:] - gen[:-1])
    delta = gen_diff - gt_diff
    return {
        "frame_diff_l1": float(np.mean(np.abs(delta))),
        "frame_diff_mse": float(np.mean(delta * delta)),
        "frame_diff_gen_mean": float(np.mean(gen_diff)),
        "frame_diff_gt_mean": float(np.mean(gt_diff)),
    }
