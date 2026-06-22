from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


def read_video_frames(path: str | Path, *, max_frames: Optional[int] = None, bgr: bool = False) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames is not None and max_frames > 0 and frame_count > 0:
        indices = np.linspace(0, max(0, frame_count - 1), max_frames).round().astype(int).tolist()
        wanted = set(indices)
    else:
        indices = []
        wanted = None

    frames = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if wanted is None or index in wanted:
            if not bgr:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            if wanted is not None and len(frames) >= len(indices):
                break
        index += 1
    cap.release()
    return frames


def load_video_array(path: str | Path, *, num_frames: int, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    frames = read_video_frames(path, max_frames=num_frames, bgr=False)
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    if size is not None:
        width, height = size
        frames = [cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in frames]
    return np.stack(frames[:num_frames], axis=0)


def align_frame_count(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = min(len(a), len(b))
    if count <= 0:
        raise ValueError("Cannot align empty frame arrays")
    return a[:count], b[:count]
