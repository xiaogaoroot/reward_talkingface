from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from .video import read_video_frames


def build_face_app(model_root: str | Path, *, device: str = "cuda") -> FaceAnalysis:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    app = FaceAnalysis(name="", root=str(model_root), providers=providers)
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
    return app


def _largest_face_embedding(app: FaceAnalysis, rgb_image: np.ndarray) -> Optional[np.ndarray]:
    faces = app.get(cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
    if not faces:
        return None
    face = max(faces, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]))
    emb = np.asarray(face.embedding, dtype=np.float32)
    norm = np.linalg.norm(emb)
    if norm <= 0:
        return None
    return emb / norm


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1.0e-8))


def id_similarity(
    *,
    ref_image_path: str | Path,
    gen_video_path: str | Path,
    face_app: FaceAnalysis,
    num_frames: int = 16,
) -> Dict[str, float]:
    ref = cv2.imread(str(ref_image_path))
    if ref is None:
        raise FileNotFoundError(f"Could not read ref image: {ref_image_path}")
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    ref_emb = _largest_face_embedding(face_app, ref)
    if ref_emb is None:
        return {
            "id_sim_mean": float("nan"),
            "id_sim_median": float("nan"),
            "id_sim_min": float("nan"),
            "id_face_detection_rate": 0.0,
        }

    scores: List[float] = []
    frames = read_video_frames(gen_video_path, max_frames=num_frames, bgr=False)
    for frame in frames:
        emb = _largest_face_embedding(face_app, frame)
        if emb is not None:
            scores.append(_cosine(ref_emb, emb))
    if not frames:
        detection_rate = 0.0
    else:
        detection_rate = len(scores) / len(frames)
    if not scores:
        return {
            "id_sim_mean": float("nan"),
            "id_sim_median": float("nan"),
            "id_sim_min": float("nan"),
            "id_face_detection_rate": float(detection_rate),
        }
    return {
        "id_sim_mean": float(np.mean(scores)),
        "id_sim_median": float(np.median(scores)),
        "id_sim_min": float(np.min(scores)),
        "id_face_detection_rate": float(detection_rate),
    }
