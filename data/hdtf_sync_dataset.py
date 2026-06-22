import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from decord import VideoReader, cpu
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .hdtf_pair_dataset import _read_manifest, _resolve_path, _to_float_tensor


@dataclass
class HDTFSyncPairDatasetConfig:
    manifest_path: str = "hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl"
    dataset_root: str = "hallo2/dataset/HDTF"
    img_size: Sequence[int] = (512, 512)
    n_sample_frames: int = 16
    n_motion_frames: int = 0
    audio_margin: int = 2
    audio_key: str = "vocals_emb_base_all"
    offsets: Sequence[int] = (-8, -6, -4, -2, 0, 2, 4, 6, 8)
    timestep_min: int = 1
    timestep_max: int = 200
    timestep_low_min: int = 1
    timestep_low_max: int = 80
    timestep_low_prob: float = 0.7
    limit_rows: int = -1
    seed: int = 42
    identity_split: str = "all"
    val_identity_fraction: float = 0.1
    val_identity_count: int = 0
    split_seed: int = 42


class HDTFSyncPairDataset(Dataset):
    """Multi-offset same-clip audio candidates for sync reward training."""

    def __init__(self, cfg: HDTFSyncPairDatasetConfig):
        self.cfg = cfg
        offsets = [int(offset) for offset in cfg.offsets]
        if offsets.count(0) != 1:
            raise ValueError("offsets must contain exactly one 0 offset")
        if len(offsets) < 2:
            raise ValueError("offsets must contain at least one non-zero offset")
        self.offsets = tuple(offsets)
        self.max_abs_offset = max(abs(offset) for offset in self.offsets)
        self.manifest_path = Path(cfg.manifest_path).resolve()
        self.dataset_root = Path(cfg.dataset_root).resolve()
        self.rng = random.Random(int(cfg.seed))

        rows = _read_manifest(self.manifest_path, int(cfg.limit_rows))
        if not rows:
            raise ValueError(f"No rows loaded from {self.manifest_path}")
        self.rows = self._filter_identity_split([self._normalize_row(row) for row in rows])
        if not self.rows:
            raise ValueError(f"No rows remain after identity_split={cfg.identity_split!r}")

        self.identity_to_indices: Dict[str, List[int]] = {}
        for index, row in enumerate(self.rows):
            self.identity_to_indices.setdefault(row["identity_key"], []).append(index)
        self.identity_keys = sorted(self.identity_to_indices)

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

    @staticmethod
    def _load_image(path: Path, mode: str = "RGB") -> Image.Image:
        return Image.open(path).convert(mode)

    def _sample_timestep(self) -> int:
        if self.rng.random() < float(self.cfg.timestep_low_prob):
            low = max(int(self.cfg.timestep_min), int(self.cfg.timestep_low_min))
            high = min(int(self.cfg.timestep_max), int(self.cfg.timestep_low_max))
            if high >= low:
                return self.rng.randint(low, high)
        return self.rng.randint(int(self.cfg.timestep_min), int(self.cfg.timestep_max))

    def _choose_start(self, length: int) -> int:
        margin = int(self.cfg.audio_margin) + int(self.max_abs_offset)
        min_start = max(0, margin)
        max_start = length - int(self.cfg.n_sample_frames) - margin - 1
        if max_start < min_start:
            return max(0, min(length - 1, min_start))
        return self.rng.randint(min_start, max_start)

    def _read_video_segment(self, row: dict, start_idx: int, reader: Optional[VideoReader] = None):
        if reader is None:
            reader = VideoReader(row["video_path"], ctx=cpu(0))
        video_length = len(reader)
        if video_length <= 0:
            raise ValueError(f"Empty video: {row['video_path']}")
        indices = [min(start_idx + i, video_length - 1) for i in range(int(self.cfg.n_sample_frames))]
        frames = reader.get_batch(indices).asnumpy()
        images = [Image.fromarray(frame).convert("RGB") for frame in frames]
        return torch.stack([self.pixel_transform(image) for image in images], dim=0), int(video_length)

    def _load_audio_emb(self, row: dict) -> torch.Tensor:
        audio_emb = _to_float_tensor(torch.load(row[self.cfg.audio_key], map_location="cpu"))
        if audio_emb.ndim < 2:
            raise ValueError(f"Invalid audio embedding shape {tuple(audio_emb.shape)}: {row[self.cfg.audio_key]}")
        return audio_emb

    def _slice_audio_tensor(self, audio_emb: torch.Tensor, start_idx: int) -> torch.Tensor:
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
        row = self.rows[index]
        audio_emb = self._load_audio_emb(row)
        reader = VideoReader(row["video_path"], ctx=cpu(0))
        length = max(1, min(len(reader), int(audio_emb.shape[0])))
        start_idx = self._choose_start(length)

        offset_order = list(self.offsets)
        self.rng.shuffle(offset_order)
        target_offset_index = offset_order.index(0)
        audio_tensor_offsets = torch.stack(
            [self._slice_audio_tensor(audio_emb, start_idx + offset) for offset in offset_order],
            dim=0,
        )
        pixel_values_vid, video_length = self._read_video_segment(row, start_idx, reader=reader)

        item = {
            "pixel_values_vid": pixel_values_vid,
            "audio_tensor_offsets": audio_tensor_offsets,
            "offsets": torch.tensor(offset_order, dtype=torch.long),
            "target_offset_index": torch.tensor(target_offset_index, dtype=torch.long),
            "pixel_values_ref_img": self._load_ref_image_tensor(row),
            "face_emb": _to_float_tensor(torch.load(row["face_emb_path"], map_location="cpu")).view(-1),
            "timestep": torch.tensor(self._sample_timestep(), dtype=torch.long),
            "identity": row["identity_key"],
            "clip_id": row["clip_id"],
            "start_idx": int(start_idx),
            "video_length": int(video_length),
        }
        item.update(self._load_masks(row))
        return item

    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        tensor_keys = [
            "pixel_values_vid",
            "audio_tensor_offsets",
            "offsets",
            "target_offset_index",
            "pixel_values_ref_img",
            "face_emb",
            "pixel_values_mask",
            "timestep",
        ]
        collated = {key: torch.stack([item[key] for item in batch], dim=0) for key in tensor_keys}
        for key in ("pixel_values_face_mask", "pixel_values_lip_mask", "pixel_values_full_mask"):
            collated[key] = [
                torch.stack([item[key][level] for item in batch], dim=0)
                for level in range(len(batch[0][key]))
            ]
        for key in ("identity", "clip_id", "start_idx", "video_length"):
            collated[key] = [item[key] for item in batch]
        return collated
