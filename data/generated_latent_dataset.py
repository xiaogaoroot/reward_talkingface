import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def _read_jsonl(path: Path, limit_rows: int = -1) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit_rows > 0 and len(rows) >= limit_rows:
                    break
    return rows


def _to_float_tensor(value) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.float()
    return torch.as_tensor(value).float()


@dataclass
class GeneratedLatentRankDatasetConfig:
    manifest_path: str
    img_size: Sequence[int] = (512, 512)
    n_sample_frames: int = 16
    n_motion_frames: int = 0
    audio_margin: int = 2
    limit_rows: int = -1
    seed: int = 42
    min_teacher_gap: float = 0.0
    max_candidates: int = 0


class GeneratedLatentRankDataset(Dataset):
    """Candidate-ranking dataset built from captured HALLO2 inference latents."""

    def __init__(self, cfg: GeneratedLatentRankDatasetConfig):
        self.cfg = cfg
        self.root = Path.cwd().resolve()
        self.rng = random.Random(int(cfg.seed))
        rows = _read_jsonl(_resolve_path(self.root, cfg.manifest_path), int(cfg.limit_rows))
        self.rows = [row for row in rows if self._keep_row(row)]
        if not self.rows:
            raise ValueError(f"No rows loaded from {cfg.manifest_path}")

        image_size = tuple(int(x) for x in cfg.img_size)
        self.pixel_transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        self.cond_transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
            ]
        )
        self.attn_transforms = [
            transforms.Compose(
                [
                    transforms.Resize((image_size[0] // div, image_size[1] // div)),
                    transforms.ToTensor(),
                ]
            )
            for div in (8, 16, 32, 64)
        ]

    def _keep_row(self, row: dict) -> bool:
        scores = [float(item["teacher_id_sim"]) for item in row["candidates"]]
        if len(scores) < 2:
            return False
        return max(scores) - min(scores) >= float(self.cfg.min_teacher_gap)

    @staticmethod
    def _open_image(path: Path, mode: str) -> Image.Image:
        return Image.open(path).convert(mode)

    def _load_ref_image_tensor(self, row: dict) -> torch.Tensor:
        ref_image = self._open_image(_resolve_path(self.root, row["ref_image_path"]), "RGB")
        frames = [self.pixel_transform(ref_image)]
        for _ in range(int(self.cfg.n_motion_frames)):
            frames.append(self.pixel_transform(ref_image))
        return torch.stack(frames, dim=0)

    def _load_masks(self, row: dict) -> dict:
        hard_mask = self.cond_transform(
            self._open_image(_resolve_path(self.root, row["mask_path"]), "L")
        )
        hard_mask = hard_mask.repeat(3, 1, 1)

        face = self._open_image(_resolve_path(self.root, row["sep_mask_face"]), "L")
        lip = self._open_image(_resolve_path(self.root, row["sep_mask_lip"]), "L")
        full = self._open_image(_resolve_path(self.root, row["sep_mask_border"]), "L")
        frames = int(self.cfg.n_sample_frames)
        masks = {
            "pixel_values_face_mask": [],
            "pixel_values_lip_mask": [],
            "pixel_values_full_mask": [],
        }
        for transform in self.attn_transforms:
            masks["pixel_values_face_mask"].append(
                torch.stack([transform(face) for _ in range(frames)], dim=0)
            )
            masks["pixel_values_lip_mask"].append(
                torch.stack([transform(lip) for _ in range(frames)], dim=0)
            )
            masks["pixel_values_full_mask"].append(
                torch.stack([transform(full) for _ in range(frames)], dim=0)
            )
        masks["pixel_values_mask"] = hard_mask
        return masks

    def _load_audio_tensor(self, row: dict) -> torch.Tensor:
        audio_emb = _to_float_tensor(
            torch.load(_resolve_path(self.root, row["audio_emb_path"]), map_location="cpu")
        )
        if audio_emb.ndim == 4 and audio_emb.shape[1] == 1:
            audio_emb = audio_emb[:, 0]
        if audio_emb.ndim != 3:
            raise ValueError(
                f"Expected audio embedding [T, blocks, channels], got {tuple(audio_emb.shape)}"
            )
        frames = int(self.cfg.n_sample_frames)
        start = int(row["chunk_index"]) * frames
        max_index = audio_emb.shape[0] - 1
        offsets = torch.arange(2 * int(self.cfg.audio_margin) + 1) - int(self.cfg.audio_margin)
        centers = torch.arange(start, start + frames).unsqueeze(1)
        indices = (centers + offsets.unsqueeze(0)).clamp(0, max_index).long()
        return audio_emb[indices]

    def _load_latent(self, candidate: dict) -> torch.Tensor:
        payload = torch.load(_resolve_path(self.root, candidate["latent_path"]), map_location="cpu")
        latents = payload["latents"] if isinstance(payload, dict) else payload
        latents = latents.float()
        if latents.ndim == 5 and latents.shape[0] == 1:
            latents = latents[0]
        if latents.ndim != 4:
            raise ValueError(f"Expected latent [C, F, H, W], got {tuple(latents.shape)}")
        return latents

    def _select_candidates(self, row: dict) -> List[dict]:
        candidates = list(row["candidates"])
        max_candidates = int(self.cfg.max_candidates)
        if max_candidates <= 0 or len(candidates) <= max_candidates:
            return candidates
        best = max(candidates, key=lambda item: float(item["teacher_id_sim"]))
        rest = [item for item in candidates if item is not best]
        self.rng.shuffle(rest)
        return [best] + rest[: max_candidates - 1]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        candidates = self._select_candidates(row)
        latents = torch.stack([self._load_latent(item) for item in candidates], dim=0)
        teacher_scores = torch.tensor(
            [float(item["teacher_id_sim"]) for item in candidates],
            dtype=torch.float32,
        )
        face_emb = _to_float_tensor(
            torch.load(_resolve_path(self.root, row["face_emb_path"]), map_location="cpu")
        ).view(-1)
        generation_alpha = float(row.get("generation_face_emb_alpha", 1.0))
        reward_alpha_value = row.get("reward_face_emb_alpha", 1.0)
        reward_alpha = 1.0 if reward_alpha_value is None else float(reward_alpha_value)
        masks = self._load_masks(row)
        item = {
            "generated_latents": latents,
            "teacher_scores": teacher_scores,
            "timestep": torch.tensor(int(row["timestep"]), dtype=torch.long),
            "pixel_values_ref_img": self._load_ref_image_tensor(row),
            "condition_face_emb": face_emb * generation_alpha,
            "ref_face_emb": face_emb * reward_alpha,
            "audio_tensor": self._load_audio_tensor(row),
            "motion_scale": torch.tensor(row.get("motion_scale", [1.0, 1.0, 1.0]), dtype=torch.float32),
            "group_key": str(row["group_key"]),
            "clip_id": str(row["clip_id"]),
            "identity_key": str(row.get("identity_key", "")),
            "candidate_labels": [str(item["candidate_label"]) for item in candidates],
        }
        item.update(masks)
        return item

    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        tensor_keys = [
            "generated_latents",
            "teacher_scores",
            "timestep",
            "pixel_values_ref_img",
            "condition_face_emb",
            "ref_face_emb",
            "audio_tensor",
            "pixel_values_mask",
            "motion_scale",
        ]
        collated = {
            key: torch.stack([item[key] for item in batch], dim=0)
            for key in tensor_keys
        }
        for key in ("pixel_values_face_mask", "pixel_values_lip_mask", "pixel_values_full_mask"):
            collated[key] = [
                torch.stack([item[key][level] for item in batch], dim=0)
                for level in range(len(batch[0][key]))
            ]
        for key in ("group_key", "clip_id", "identity_key", "candidate_labels"):
            collated[key] = [item[key] for item in batch]
        return collated
