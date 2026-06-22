import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .hdtf_pair_dataset import _read_manifest, _resolve_path, _to_float_tensor


def canonical_identity_alias(identity_key: str, manual_aliases: Optional[Dict[str, str]] = None) -> str:
    """Best-effort grouping for obvious same-person HDTF identity variants."""

    raw = str(identity_key)
    source = ""
    stem = raw
    if "_" in stem:
        source, stem = stem.split("_", 1)
    if not (source == "RD" and re.fullmatch(r"Radio\d+", stem)):
        stem = re.sub(r"\d+$", "", stem)
    aliases = manual_aliases or {}
    stem = aliases.get(stem, stem)
    return stem.casefold()


@dataclass
class HDTFIdentityCandidateDatasetConfig:
    manifest_path: str = "hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl"
    dataset_root: str = "hallo2/dataset/HDTF"
    img_size: Sequence[int] = (512, 512)
    n_sample_frames: int = 14
    n_motion_frames: int = 0
    audio_margin: int = 2
    audio_key: str = "vocals_emb_base_all"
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
    positive_sampling: str = "identity"
    effective_identity_map_path: Optional[str] = None
    positives_per_ref: int = 2
    semihard_negatives_per_ref: int = 6
    random_negatives_per_ref: int = 2
    semihard_top_k: int = 20
    use_alias_stem_filter: bool = True
    quarantine_high_similarity_pairs: bool = True
    false_negative_centroid_threshold: float = 0.75
    manual_aliases: Dict[str, str] = field(default_factory=lambda: {"WhipJimClyburn": "JamesClyburn"})


class HDTFIdentityCandidateDataset(Dataset):
    """Candidate-list dataset for v2.1 identity reward training."""

    def __init__(self, cfg: HDTFIdentityCandidateDatasetConfig):
        self.cfg = cfg
        self.manifest_path = Path(cfg.manifest_path).resolve()
        self.dataset_root = Path(cfg.dataset_root).resolve()
        self.rng = random.Random(int(cfg.seed))
        self.clip_to_effective_identity, self.extra_quarantined_pairs = self._load_effective_identity_map(
            cfg.effective_identity_map_path
        )

        rows = _read_manifest(self.manifest_path, int(cfg.limit_rows))
        if not rows:
            raise ValueError(f"No rows loaded from {self.manifest_path}")
        normalized_rows = [self._normalize_row(row) for row in rows]
        self.rows = self._filter_identity_split(normalized_rows)
        if not self.rows:
            raise ValueError(f"No rows remain after identity_split={cfg.identity_split!r}")

        self.face_embs = torch.stack(
            [_to_float_tensor(torch.load(row["face_emb_path"], map_location="cpu")).view(-1) for row in self.rows],
            dim=0,
        )
        self.face_embs_normalized = F.normalize(self.face_embs.float(), dim=-1)

        self.identity_to_indices: Dict[str, List[int]] = {}
        self.alias_to_indices: Dict[str, List[int]] = {}
        for index, row in enumerate(self.rows):
            self.identity_to_indices.setdefault(row["identity_key"], []).append(index)
            self.alias_to_indices.setdefault(row["alias_key"], []).append(index)
        self.identity_keys = sorted(self.identity_to_indices)
        self.alias_keys = sorted(self.alias_to_indices)
        if len(self.alias_keys) < 2:
            raise ValueError("Need at least two alias groups for negative sampling")

        self.identity_to_alias = {
            identity: self.rows[indices[0]]["alias_key"] for identity, indices in self.identity_to_indices.items()
        }
        self.identity_centroids = self._build_identity_centroids()
        self.semihard_identity_candidates, self.filtered_identity_candidates, self.quarantined_pairs = (
            self._build_negative_mining_index()
        )
        self.mining_stats = self._build_mining_stats()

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
        effective_identity = self.clip_to_effective_identity.get(clip_id, identity_key)
        normalized["clip_id"] = clip_id
        normalized["raw_identity_key"] = identity_key
        normalized["identity_key"] = effective_identity
        normalized["alias_key"] = (
            effective_identity
            if clip_id in self.clip_to_effective_identity
            else canonical_identity_alias(identity_key, self.cfg.manual_aliases)
            if bool(self.cfg.use_alias_stem_filter)
            else effective_identity
        )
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

    def _split_alias_keys(self, rows: List[dict]) -> Dict[str, set]:
        alias_keys = sorted({row["alias_key"] for row in rows})
        shuffled = list(alias_keys)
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
        split_aliases = self._split_alias_keys(rows)[split]
        return [row for row in rows if row["alias_key"] in split_aliases]

    def _build_identity_centroids(self) -> Dict[str, torch.Tensor]:
        centroids: Dict[str, torch.Tensor] = {}
        for identity, indices in self.identity_to_indices.items():
            centroid = self.face_embs_normalized[indices].mean(dim=0)
            centroids[identity] = F.normalize(centroid, dim=0)
        return centroids

    def _identity_pair_key(self, left: str, right: str) -> Tuple[str, str]:
        return tuple(sorted((left, right)))

    def _resolve_optional_path(self, value: Optional[str]) -> Optional[Path]:
        if value is None or str(value).lower() in {"", "none", "null"}:
            return None
        path = Path(str(value))
        if path.is_absolute():
            return path
        return (Path.cwd() / path).resolve()

    def _load_effective_identity_map(self, value: Optional[str]):
        path = self._resolve_optional_path(value)
        if path is None:
            return {}, set()
        data = json.loads(path.read_text(encoding="utf-8"))
        clip_map = {str(key): str(mapped) for key, mapped in data.get("clip_to_effective_identity", {}).items()}
        quarantined = {
            self._identity_pair_key(str(left), str(right))
            for left, right in data.get("quarantined_effective_identity_pairs", [])
        }
        return clip_map, quarantined

    def _is_filtered_negative(self, identity: str, other_identity: str, similarity: float) -> bool:
        if other_identity == identity:
            return False
        if bool(self.cfg.use_alias_stem_filter) and self.identity_to_alias[other_identity] == self.identity_to_alias[identity]:
            return False
        if (
            bool(self.cfg.quarantine_high_similarity_pairs)
            and similarity > float(self.cfg.false_negative_centroid_threshold)
        ):
            return False
        return True

    def _build_negative_mining_index(self):
        semihard: Dict[str, List[str]] = {}
        filtered: Dict[str, List[str]] = {}
        quarantined = set()
        top_k = int(self.cfg.semihard_top_k)
        for identity in self.identity_keys:
            candidates = []
            for other_identity in self.identity_keys:
                if other_identity == identity:
                    continue
                sim = float((self.identity_centroids[identity] * self.identity_centroids[other_identity]).sum())
                pair_key = self._identity_pair_key(identity, other_identity)
                same_alias = self.identity_to_alias[other_identity] == self.identity_to_alias[identity]
                if same_alias:
                    continue
                if pair_key in self.extra_quarantined_pairs:
                    quarantined.add(pair_key)
                    continue
                if (
                    bool(self.cfg.quarantine_high_similarity_pairs)
                    and sim > float(self.cfg.false_negative_centroid_threshold)
                ):
                    quarantined.add(pair_key)
                    continue
                if self._is_filtered_negative(identity, other_identity, sim):
                    candidates.append((other_identity, sim))
            candidates.sort(key=lambda item: item[1], reverse=True)
            filtered[identity] = [candidate for candidate, _ in candidates]
            semihard[identity] = filtered[identity][:top_k]
        return semihard, filtered, quarantined

    def _build_mining_stats(self) -> dict:
        counts = [len(self.filtered_identity_candidates[identity]) for identity in self.identity_keys]
        semihard_counts = [len(self.semihard_identity_candidates[identity]) for identity in self.identity_keys]
        return {
            "num_rows": len(self.rows),
            "num_identities": len(self.identity_keys),
            "num_alias_groups": len(self.alias_keys),
            "num_quarantined_pairs": len(self.quarantined_pairs),
            "num_extra_quarantined_pairs": len(self.extra_quarantined_pairs),
            "min_filtered_negatives": min(counts) if counts else 0,
            "min_semihard_negatives": min(semihard_counts) if semihard_counts else 0,
        }

    @staticmethod
    def _load_image(path: Path, mode: str = "RGB") -> Image.Image:
        return Image.open(path).convert(mode)

    def _sample_indices(self, candidates: List[int], count: int, avoid_index: Optional[int] = None) -> List[int]:
        if count <= 0:
            return []
        pool = [idx for idx in candidates if idx != avoid_index]
        if not pool:
            pool = list(candidates)
        if not pool:
            raise ValueError("Cannot sample from an empty candidate pool")
        shuffled = list(pool)
        self.rng.shuffle(shuffled)
        result = shuffled[: min(count, len(shuffled))]
        while len(result) < count:
            result.append(self.rng.choice(pool))
        return result

    def _sample_negative_index(self, identity: str, semihard: bool) -> int:
        identity_pool = self.semihard_identity_candidates[identity] if semihard else self.filtered_identity_candidates[identity]
        if not identity_pool:
            identity_pool = self.filtered_identity_candidates[identity]
        if not identity_pool:
            raise ValueError(f"No filtered negative identities available for {identity}")
        neg_identity = self.rng.choice(identity_pool)
        return self.rng.choice(self.identity_to_indices[neg_identity])

    def _sample_timestep(self) -> int:
        if self.rng.random() < float(self.cfg.timestep_low_prob):
            low = max(int(self.cfg.timestep_min), int(self.cfg.timestep_low_min))
            high = min(int(self.cfg.timestep_max), int(self.cfg.timestep_low_max))
            if high >= low:
                return self.rng.randint(low, high)
        return self.rng.randint(int(self.cfg.timestep_min), int(self.cfg.timestep_max))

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
        ref_row = self.rows[index]
        identity = ref_row["identity_key"]
        alias = ref_row["alias_key"]

        ref_reader = VideoReader(ref_row["video_path"], ctx=cpu(0))
        ref_start_idx = self._choose_start(len(ref_reader))

        positive_sampling = str(self.cfg.positive_sampling).lower()
        if positive_sampling == "identity":
            positive_pool = self.identity_to_indices[identity]
        elif positive_sampling == "alias":
            positive_pool = self.alias_to_indices[alias]
        else:
            raise ValueError("positive_sampling must be one of: identity, alias")
        positive_indices = self._sample_indices(
            positive_pool,
            int(self.cfg.positives_per_ref),
            avoid_index=index,
        )
        candidate_indices = list(positive_indices)
        candidate_kinds = ["positive"] * len(positive_indices)
        candidate_is_positive = [1.0] * len(positive_indices)

        for _ in range(int(self.cfg.semihard_negatives_per_ref)):
            candidate_indices.append(self._sample_negative_index(identity, semihard=True))
            candidate_kinds.append("semihard_negative")
            candidate_is_positive.append(0.0)
        for _ in range(int(self.cfg.random_negatives_per_ref)):
            candidate_indices.append(self._sample_negative_index(identity, semihard=False))
            candidate_kinds.append("random_negative")
            candidate_is_positive.append(0.0)

        videos = []
        for candidate_index in candidate_indices:
            start_idx = ref_start_idx if candidate_index == index else None
            video, _, _ = self._read_video_segment(self.rows[candidate_index], start_idx=start_idx)
            videos.append(video)

        ref_emb = self.face_embs[index].float()
        ref_emb_norm = self.face_embs_normalized[index]
        candidate_embs = self.face_embs[candidate_indices].float()
        candidate_embs_norm = self.face_embs_normalized[candidate_indices]
        teacher_scores = (candidate_embs_norm * ref_emb_norm.unsqueeze(0)).sum(dim=-1).float()

        item = {
            "pixel_values_vid_candidates": torch.stack(videos, dim=0),
            "pixel_values_ref_img": self._load_ref_image_tensor(ref_row),
            "face_emb": ref_emb,
            "candidate_face_embs": candidate_embs,
            "teacher_scores": teacher_scores,
            "candidate_is_positive": torch.tensor(candidate_is_positive, dtype=torch.float32),
            "audio_tensor": self._load_audio_tensor(ref_row, ref_start_idx),
            "timestep": torch.tensor(self._sample_timestep(), dtype=torch.long),
            "ref_identity": ref_row["identity_key"],
            "ref_alias": ref_row["alias_key"],
            "ref_clip_id": ref_row["clip_id"],
            "candidate_identities": [self.rows[idx]["identity_key"] for idx in candidate_indices],
            "candidate_aliases": [self.rows[idx]["alias_key"] for idx in candidate_indices],
            "candidate_clip_ids": [self.rows[idx]["clip_id"] for idx in candidate_indices],
            "candidate_kinds": candidate_kinds,
        }
        item.update(self._load_masks(ref_row))
        return item

    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        tensor_keys = [
            "pixel_values_vid_candidates",
            "pixel_values_ref_img",
            "face_emb",
            "candidate_face_embs",
            "teacher_scores",
            "candidate_is_positive",
            "audio_tensor",
            "pixel_values_mask",
            "timestep",
        ]
        collated = {key: torch.stack([item[key] for item in batch], dim=0) for key in tensor_keys}
        for key in ("pixel_values_face_mask", "pixel_values_lip_mask", "pixel_values_full_mask"):
            collated[key] = [
                torch.stack([item[key][level] for item in batch], dim=0)
                for level in range(len(batch[0][key]))
            ]
        for key in (
            "ref_identity",
            "ref_alias",
            "ref_clip_id",
            "candidate_identities",
            "candidate_aliases",
            "candidate_clip_ids",
            "candidate_kinds",
        ):
            collated[key] = [item[key] for item in batch]
        return collated
