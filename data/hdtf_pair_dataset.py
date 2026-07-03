import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from decord import VideoReader, cpu
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def _read_manifest(path: Path, limit_rows: int = -1) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        first = handle.read(1)
        handle.seek(0)
        if first == "[":
            data = json.load(handle)
            rows = list(data)
        else:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
                if limit_rows > 0 and len(rows) >= limit_rows:
                    break
    if limit_rows > 0:
        rows = rows[:limit_rows]
    return rows


def _to_float_tensor(value) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.float()
    return torch.as_tensor(value).float()


@dataclass
class HDTFIdentityPairDatasetConfig:
    manifest_path: str = "hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl"
    dataset_root: str = "hallo2/dataset/HDTF"
    img_size: Sequence[int] = (512, 512)
    n_sample_frames: int = 14
    n_motion_frames: int = 0
    audio_margin: int = 2
    audio_key: str = "vocals_emb_base_all"
    timestep_min: int = 1
    timestep_max: int = 200
    limit_rows: int = -1
    seed: int = 42
    identity_split: str = "all"
    val_identity_fraction: float = 0.1
    val_identity_count: int = 0
    split_seed: int = 42
    similar_negative_map_path: Optional[str] = None
    use_similar_negative_ref_identity: bool = False


class HDTFIdentityPairDataset(Dataset):
    """Builds same-condition positive/negative video pairs for reward training."""

    def __init__(self, cfg: HDTFIdentityPairDatasetConfig):
        self.cfg = cfg
        self.manifest_path = Path(cfg.manifest_path).resolve()
        self.dataset_root = Path(cfg.dataset_root).resolve()
        self.rng = random.Random(int(cfg.seed))

        rows = _read_manifest(self.manifest_path, int(cfg.limit_rows))
        if not rows:
            raise ValueError(f"No rows loaded from {self.manifest_path}")
        self.rows = self._filter_identity_split([self._normalize_row(row) for row in rows])
        if not self.rows:
            raise ValueError(f"No rows remain after identity_split={cfg.identity_split!r}")
        self.clip_id_to_index = {row["clip_id"]: index for index, row in enumerate(self.rows)}
        if bool(cfg.use_similar_negative_ref_identity):
            self._apply_similar_negative_ref_identities(cfg.similar_negative_map_path)
        self.similar_negative_by_clip = self._load_similar_negative_map(cfg.similar_negative_map_path)

        self.identity_to_indices: Dict[str, List[int]] = {}
        for index, row in enumerate(self.rows):
            self.identity_to_indices.setdefault(row["identity_key"], []).append(index)
        self.identity_keys = sorted(self.identity_to_indices)
        if len(self.identity_keys) < 2:
            raise ValueError("Need at least two identities for negative sampling")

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
                [transforms.Resize((image_size[0] // div, image_size[1] // div)), transforms.ToTensor()]
            )
            for div in (8, 16, 32, 64)
        ]

    def _normalize_row(self, row: dict) -> dict:
        clip_id = str(row.get("clip_id") or Path(row["video_path"]).stem)
        identity_key = str(row.get("identity_key") or clip_id.rsplit("_", 1)[0])
        normalized = dict(row)
        normalized["clip_id"] = clip_id
        normalized["identity_key"] = identity_key
        normalized["video_path"] = str(_resolve_path(Path.cwd(), row["video_path"]).resolve())
        normalized["mask_path"] = str(_resolve_path(Path.cwd(), row["mask_path"]).resolve())
        normalized["sep_mask_border"] = str(_resolve_path(Path.cwd(), row["sep_mask_border"]).resolve())
        normalized["sep_mask_face"] = str(_resolve_path(Path.cwd(), row["sep_mask_face"]).resolve())
        normalized["sep_mask_lip"] = str(_resolve_path(Path.cwd(), row["sep_mask_lip"]).resolve())
        normalized["face_emb_path"] = str(_resolve_path(Path.cwd(), row["face_emb_path"]).resolve())
        normalized[self.cfg.audio_key] = str(_resolve_path(Path.cwd(), row[self.cfg.audio_key]).resolve())
        ref_value = row.get("ref_image") or row.get("ref_image_path")
        if ref_value:
            ref_path = _resolve_path(Path.cwd(), ref_value)
        else:
            ref_path = self.dataset_root / "ref_images" / f"{clip_id}.png"
        normalized["ref_image_path"] = str(ref_path.resolve())
        return normalized

    def _split_identity_keys(self, rows: List[dict]) -> Dict[str, set]:
        identity_keys = sorted({row["identity_key"] for row in rows})
        shuffled = list(identity_keys)
        random.Random(int(self.cfg.split_seed)).shuffle(shuffled)
        if int(self.cfg.val_identity_count) > 0:
            val_count = int(self.cfg.val_identity_count)
        else:
            val_count = round(len(shuffled) * float(self.cfg.val_identity_fraction))
        val_count = max(1, min(len(shuffled) - 1, int(val_count)))
        val_keys = set(shuffled[:val_count])
        train_keys = set(shuffled[val_count:])
        return {"train": train_keys, "val": val_keys}

    def _filter_identity_split(self, rows: List[dict]) -> List[dict]:
        split = str(self.cfg.identity_split).lower()
        if split == "all":
            return rows
        if split == "validation":
            split = "val"
        if split not in {"train", "val"}:
            raise ValueError("identity_split must be one of: all, train, val, validation")
        split_keys = self._split_identity_keys(rows)[split]
        return [row for row in rows if row["identity_key"] in split_keys]

    def _load_similar_negative_map(self, map_path: Optional[str]) -> Dict[str, tuple]:
        if map_path is None or str(map_path).lower() in {"", "none", "null"}:
            return {}
        path = _resolve_path(Path.cwd(), str(map_path)).resolve()
        if not path.exists():
            raise FileNotFoundError(f"similar_negative_map_path does not exist: {path}")

        mapping = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                ref_clip_id = str(record["ref_clip_id"])
                neg_clip_id = str(record["negative_clip_id"])
                ref_index = self.clip_id_to_index.get(ref_clip_id)
                neg_index = self.clip_id_to_index.get(neg_clip_id)
                if ref_index is None or neg_index is None:
                    continue
                mapping[ref_clip_id] = (neg_index, float(record.get("cosine", float("nan"))))
        if not mapping:
            raise ValueError(
                f"No usable similar-negative pairs from {path} after identity_split={self.cfg.identity_split!r}"
            )
        return mapping

    def _apply_similar_negative_ref_identities(self, map_path: Optional[str]) -> None:
        if map_path is None or str(map_path).lower() in {"", "none", "null"}:
            raise ValueError("use_similar_negative_ref_identity requires similar_negative_map_path")
        path = _resolve_path(Path.cwd(), str(map_path)).resolve()
        if not path.exists():
            raise FileNotFoundError(f"similar_negative_map_path does not exist: {path}")

        identity_by_clip = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                clip_id = str(record["ref_clip_id"])
                if "ref_identity" in record:
                    identity_by_clip[clip_id] = str(record["ref_identity"])

        missing = []
        for row in self.rows:
            identity = identity_by_clip.get(row["clip_id"])
            if identity is None:
                missing.append(row["clip_id"])
                continue
            row["identity_key"] = identity
        if missing:
            raise ValueError(
                f"Missing ref_identity for {len(missing)} clips in {path}; first missing clip: {missing[0]}"
            )

    @staticmethod
    def _load_image(path: Path, mode: str = "RGB") -> Image.Image:
        return Image.open(path).convert(mode)

    def _sample_same_identity_index(self, identity: str, avoid_index: int) -> int:
        candidates = self.identity_to_indices[identity]
        if len(candidates) == 1:
            return candidates[0]
        choice = avoid_index
        while choice == avoid_index:
            choice = self.rng.choice(candidates)
        return choice

    def _sample_negative_index(self, identity: str, clip_id: Optional[str] = None):
        if clip_id is not None and clip_id in self.similar_negative_by_clip:
            neg_index, similarity = self.similar_negative_by_clip[clip_id]
            return neg_index, "similar_map", similarity
        neg_identity = identity
        while neg_identity == identity:
            neg_identity = self.rng.choice(self.identity_keys)
        return self.rng.choice(self.identity_to_indices[neg_identity]), "random", float("nan")

    def _choose_start(self, video_length: int) -> int:
        min_start = max(0, int(self.cfg.audio_margin))
        max_start = video_length - int(self.cfg.n_sample_frames) - int(self.cfg.audio_margin) - 1
        if max_start < min_start:
            return max(0, min(video_length - 1, min_start))
        return self.rng.randint(min_start, max_start)

    def _read_video_segment(self, row: dict, start_idx: Optional[int] = None):
        reader = VideoReader(row["video_path"], ctx=cpu(0))
        video_length = len(reader)
        if video_length <= 0:
            raise ValueError(f"Empty video: {row['video_path']}")
        if start_idx is None:
            start_idx = self._choose_start(video_length)
        indices = [min(start_idx + i, video_length - 1) for i in range(int(self.cfg.n_sample_frames))]
        frames = reader.get_batch(indices).asnumpy()
        images = [Image.fromarray(frame).convert("RGB") for frame in frames]
        pixel_values = torch.stack([self.pixel_transform(image) for image in images], dim=0)
        return pixel_values, int(start_idx), int(video_length)

    def _load_audio_tensor(self, row: dict, start_idx: int) -> torch.Tensor:
        audio_emb = _to_float_tensor(torch.load(row[self.cfg.audio_key], map_location="cpu"))
        if audio_emb.ndim < 2:
            raise ValueError(f"Invalid audio embedding shape {tuple(audio_emb.shape)}: {row[self.cfg.audio_key]}")
        max_index = audio_emb.shape[0] - 1
        offsets = torch.arange(2 * int(self.cfg.audio_margin) + 1) - int(self.cfg.audio_margin)
        centers = torch.arange(start_idx, start_idx + int(self.cfg.n_sample_frames)).unsqueeze(1)
        indices = (centers + offsets.unsqueeze(0)).clamp(0, max_index).long()
        return audio_emb[indices]

    def _load_ref_image_tensor(self, row: dict) -> torch.Tensor:
        ref_path = Path(row["ref_image_path"])
        if ref_path.exists():
            ref_image = self._load_image(ref_path, "RGB")
        else:
            reader = VideoReader(row["video_path"], ctx=cpu(0))
            ref_image = Image.fromarray(reader[self.rng.randrange(len(reader))].asnumpy()).convert("RGB")
        frames = [self.pixel_transform(ref_image)]
        if int(self.cfg.n_motion_frames) > 0:
            reader = VideoReader(row["video_path"], ctx=cpu(0))
            for frame_idx in range(int(self.cfg.n_motion_frames)):
                frame = Image.fromarray(reader[min(frame_idx, len(reader) - 1)].asnumpy()).convert("RGB")
                frames.append(self.pixel_transform(frame))
        return torch.stack(frames, dim=0)

    def _load_masks(self, row: dict) -> dict:
        hard_mask = self.cond_transform(self._load_image(Path(row["mask_path"]), "L"))
        hard_mask = hard_mask.repeat(3, 1, 1)

        face = self._load_image(Path(row["sep_mask_face"]), "L")
        lip = self._load_image(Path(row["sep_mask_lip"]), "L")
        full = self._load_image(Path(row["sep_mask_border"]), "L")
        mask_lists = {"pixel_values_face_mask": [], "pixel_values_lip_mask": [], "pixel_values_full_mask": []}
        for transform in self.attn_transforms:
            face_tensor = torch.stack([transform(face) for _ in range(int(self.cfg.n_sample_frames))], dim=0)
            lip_tensor = torch.stack([transform(lip) for _ in range(int(self.cfg.n_sample_frames))], dim=0)
            full_tensor = torch.stack([transform(full) for _ in range(int(self.cfg.n_sample_frames))], dim=0)
            mask_lists["pixel_values_face_mask"].append(face_tensor)
            mask_lists["pixel_values_lip_mask"].append(lip_tensor)
            mask_lists["pixel_values_full_mask"].append(full_tensor)
        mask_lists["pixel_values_mask"] = hard_mask
        return mask_lists

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        pos_row = self.rows[index]
        identity = pos_row["identity_key"]
        ref_row = self.rows[self._sample_same_identity_index(identity, index)]
        neg_index, neg_source, neg_similarity = self._sample_negative_index(identity, pos_row["clip_id"])
        neg_row = self.rows[neg_index]

        pos_video, start_idx, _ = self._read_video_segment(pos_row)
        neg_video, _, _ = self._read_video_segment(neg_row)
        audio_tensor = self._load_audio_tensor(pos_row, start_idx)
        masks = self._load_masks(ref_row)
        timestep = self.rng.randint(int(self.cfg.timestep_min), int(self.cfg.timestep_max))

        item = {
            "pixel_values_vid_pos": pos_video,
            "pixel_values_vid_neg": neg_video,
            "pixel_values_ref_img": self._load_ref_image_tensor(ref_row),
            "face_emb": _to_float_tensor(torch.load(ref_row["face_emb_path"], map_location="cpu")).view(-1),
            "audio_tensor": audio_tensor,
            "timestep": torch.tensor(timestep, dtype=torch.long),
            "ref_identity": ref_row["identity_key"],
            "pos_identity": pos_row["identity_key"],
            "neg_identity": neg_row["identity_key"],
            "ref_clip_id": ref_row["clip_id"],
            "pos_clip_id": pos_row["clip_id"],
            "neg_clip_id": neg_row["clip_id"],
            "neg_source": neg_source,
            "neg_similarity": torch.tensor(neg_similarity, dtype=torch.float32),
        }
        item.update(masks)
        return item

    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        tensor_keys = [
            "pixel_values_vid_pos",
            "pixel_values_vid_neg",
            "pixel_values_ref_img",
            "face_emb",
            "audio_tensor",
            "pixel_values_mask",
            "timestep",
            "neg_similarity",
        ]
        collated = {key: torch.stack([item[key] for item in batch], dim=0) for key in tensor_keys}
        for key in ("pixel_values_face_mask", "pixel_values_lip_mask", "pixel_values_full_mask"):
            collated[key] = [
                torch.stack([item[key][level] for item in batch], dim=0)
                for level in range(len(batch[0][key]))
            ]
        for key in (
            "ref_identity",
            "pos_identity",
            "neg_identity",
            "ref_clip_id",
            "pos_clip_id",
            "neg_clip_id",
            "neg_source",
        ):
            collated[key] = [item[key] for item in batch]
        return collated
