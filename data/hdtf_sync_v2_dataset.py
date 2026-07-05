from dataclasses import dataclass
from typing import List

import torch
from decord import VideoReader, cpu

from .hdtf_pair_dataset import _to_float_tensor
from .hdtf_sync_dataset import HDTFSyncPairDataset, HDTFSyncPairDatasetConfig


@dataclass
class HDTFSyncV2DatasetConfig(HDTFSyncPairDatasetConfig):
    min_valid_pairs: int = 8


class HDTFSyncV2Dataset(HDTFSyncPairDataset):
    """Aligned video with one randomly shifted same-clip audio negative."""

    def _choose_start(self, length: int) -> int:
        margin = int(self.cfg.audio_margin) + int(self.max_abs_offset)
        min_start = margin
        max_start = length - int(self.cfg.n_sample_frames) - margin
        if max_start < min_start:
            required = int(self.cfg.n_sample_frames) + 2 * margin
            raise ValueError(
                f"Clip is too short for sync v2 context: length={length}, required>={required}"
            )
        return self.rng.randint(min_start, max_start)

    def _sample_negative_offset(self) -> int:
        choices = [offset for offset in self.offsets if int(offset) != 0]
        if not choices:
            raise ValueError("sync v2 requires at least one non-zero offset")
        return int(self.rng.choice(choices))

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        audio_emb = self._load_audio_emb(row)
        reader = VideoReader(row["video_path"], ctx=cpu(0))
        length = max(1, min(len(reader), int(audio_emb.shape[0])))
        start_idx = self._choose_start(length)

        negative_offset = self._sample_negative_offset()
        audio_tensor_pos = self._slice_audio_tensor(audio_emb, start_idx)
        audio_tensor_neg = self._slice_audio_tensor(
            audio_emb, start_idx + negative_offset
        )
        pixel_values_vid, video_length = self._read_video_segment(
            row, start_idx, reader=reader
        )

        item = {
            "pixel_values_vid": pixel_values_vid,
            "audio_tensor_pos": audio_tensor_pos,
            "audio_tensor_neg": audio_tensor_neg,
            "audio_valid_mask_pos": torch.ones(
                int(self.cfg.n_sample_frames), dtype=torch.bool
            ),
            "audio_valid_mask_neg": torch.ones(
                int(self.cfg.n_sample_frames), dtype=torch.bool
            ),
            "video_valid_mask": torch.ones(
                int(self.cfg.n_sample_frames), dtype=torch.bool
            ),
            "offsets": torch.tensor(self.offsets, dtype=torch.long),
            "negative_offset": torch.tensor(negative_offset, dtype=torch.long),
            "pixel_values_ref_img": self._load_ref_image_tensor(row),
            "face_emb": _to_float_tensor(
                torch.load(row["face_emb_path"], map_location="cpu")
            ).view(-1),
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
            "audio_tensor_pos",
            "audio_tensor_neg",
            "audio_valid_mask_pos",
            "audio_valid_mask_neg",
            "video_valid_mask",
            "offsets",
            "negative_offset",
            "pixel_values_ref_img",
            "face_emb",
            "pixel_values_mask",
            "timestep",
        ]
        collated = {
            key: torch.stack([item[key] for item in batch], dim=0)
            for key in tensor_keys
        }
        for key in (
            "pixel_values_face_mask",
            "pixel_values_lip_mask",
            "pixel_values_full_mask",
        ):
            collated[key] = [
                torch.stack([item[key][level] for item in batch], dim=0)
                for level in range(len(batch[0][key]))
            ]
        for key in ("identity", "clip_id", "start_idx", "video_length"):
            collated[key] = [item[key] for item in batch]
        return collated
