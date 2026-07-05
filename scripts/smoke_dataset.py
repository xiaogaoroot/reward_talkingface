#!/usr/bin/env python3
import argparse
import sys
from dataclasses import fields
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hallo2_lrm_reward.data import (
    HDTFIdentityCandidateDataset,
    HDTFIdentityCandidateDatasetConfig,
    HDTFIdentityPairDataset,
    HDTFIdentityPairDatasetConfig,
    HDTFSyncPairDataset,
    HDTFSyncPairDatasetConfig,
    HDTFSyncV2Dataset,
    HDTFSyncV2DatasetConfig,
)


def _as_container(cfg_node) -> dict:
    return OmegaConf.to_container(cfg_node, resolve=True) if cfg_node is not None else {}


def _is_candidate_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    return objective in {"identity_reward_v2_1", "identity_reward_v21"} or dataset_type in {"candidate", "candidate_list"}


def _is_sync_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    return objective == "sync_reward_v1" or dataset_type in {"sync", "sync_pair", "sync_offset"}


def _is_sync_v2_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    return objective == "sync_reward_v2" or dataset_type in {"sync_context", "sync_bt_pair"}


def _candidate_dataset_cfg(cfg) -> HDTFIdentityCandidateDatasetConfig:
    data = _as_container(cfg.dataset)
    data.pop("type", None)
    if "candidate_set" in cfg:
        data.update(_as_container(cfg.candidate_set))
    if "negative_mining" in cfg:
        negative_mining = _as_container(cfg.negative_mining)
        for key in (
            "semihard_top_k",
            "use_alias_stem_filter",
            "quarantine_high_similarity_pairs",
            "false_negative_centroid_threshold",
            "manual_aliases",
        ):
            if key in negative_mining:
                data[key] = negative_mining[key]
    if "timestep" in cfg:
        timestep = _as_container(cfg.timestep)
        if "range" in timestep:
            data["timestep_min"], data["timestep_max"] = timestep["range"]
        if "low_noise_range" in timestep:
            data["timestep_low_min"], data["timestep_low_max"] = timestep["low_noise_range"]
        if "low_noise_prob" in timestep:
            data["timestep_low_prob"] = timestep["low_noise_prob"]
    allowed = {field.name for field in fields(HDTFIdentityCandidateDatasetConfig)}
    return HDTFIdentityCandidateDatasetConfig(**{key: value for key, value in data.items() if key in allowed})


def _sync_dataset_cfg(cfg) -> HDTFSyncPairDatasetConfig:
    data = _as_container(cfg.dataset)
    data.pop("type", None)
    if "timestep" in cfg:
        timestep = _as_container(cfg.timestep)
        if "range" in timestep:
            data["timestep_min"], data["timestep_max"] = timestep["range"]
        if "low_noise_range" in timestep:
            data["timestep_low_min"], data["timestep_low_max"] = timestep["low_noise_range"]
        if "low_noise_prob" in timestep:
            data["timestep_low_prob"] = timestep["low_noise_prob"]
    allowed = {field.name for field in fields(HDTFSyncPairDatasetConfig)}
    return HDTFSyncPairDatasetConfig(**{key: value for key, value in data.items() if key in allowed})


def _sync_v2_dataset_cfg(cfg) -> HDTFSyncV2DatasetConfig:
    data = _as_container(cfg.dataset)
    data.pop("type", None)
    if "timestep" in cfg:
        timestep = _as_container(cfg.timestep)
        if "range" in timestep:
            data["timestep_min"], data["timestep_max"] = timestep["range"]
        if "low_noise_range" in timestep:
            data["timestep_low_min"], data["timestep_low_max"] = timestep["low_noise_range"]
        if "low_noise_prob" in timestep:
            data["timestep_low_prob"] = timestep["low_noise_prob"]
    allowed = {field.name for field in fields(HDTFSyncV2DatasetConfig)}
    return HDTFSyncV2DatasetConfig(**{key: value for key, value in data.items() if key in allowed})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="hallo2_lrm_reward/configs/hdtf_identity_reward_v1.yaml")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if _is_sync_v2_config(cfg):
        dataset = HDTFSyncV2Dataset(_sync_v2_dataset_cfg(cfg))
    elif _is_sync_config(cfg):
        dataset = HDTFSyncPairDataset(_sync_dataset_cfg(cfg))
    elif _is_candidate_config(cfg):
        dataset = HDTFIdentityCandidateDataset(_candidate_dataset_cfg(cfg))
    else:
        dataset_cfg = HDTFIdentityPairDatasetConfig(**OmegaConf.to_container(cfg.dataset, resolve=True))
        dataset = HDTFIdentityPairDataset(dataset_cfg)
    item = dataset[args.index]
    batch = dataset.collate_fn([item])

    assert "pose" not in item and "video_pose" not in item
    if _is_sync_v2_config(cfg):
        assert item["audio_tensor_pos"].shape[0] == int(cfg.dataset.n_sample_frames)
        assert item["audio_tensor_neg"].shape == item["audio_tensor_pos"].shape
        assert item["audio_valid_mask_pos"].all()
        assert item["audio_valid_mask_neg"].all()
        assert item["video_valid_mask"].all()
        assert int(item["negative_offset"]) != 0
        for key in (
            "pixel_values_vid",
            "pixel_values_ref_img",
            "face_emb",
            "audio_tensor_pos",
            "audio_tensor_neg",
            "audio_valid_mask_pos",
            "audio_valid_mask_neg",
            "video_valid_mask",
            "offsets",
            "negative_offset",
        ):
            assert key in item, key
    elif _is_sync_config(cfg):
        assert "audio_tensor_random" not in item
        assert item["audio_tensor_offsets"].shape[0] == item["offsets"].numel()
        assert int((item["offsets"] == 0).sum()) == 1
        assert int(item["offsets"][int(item["target_offset_index"])]) == 0
        for key in (
            "pixel_values_vid",
            "pixel_values_ref_img",
            "face_emb",
            "audio_tensor_offsets",
            "offsets",
            "target_offset_index",
            "pixel_values_mask",
            "pixel_values_full_mask",
            "pixel_values_face_mask",
            "pixel_values_lip_mask",
        ):
            assert key in item, key
    elif _is_candidate_config(cfg):
        assert item["candidate_is_positive"].sum() >= 1
        assert item["candidate_is_positive"].numel() == (
            int(cfg.candidate_set.positives_per_ref)
            + int(cfg.candidate_set.semihard_negatives_per_ref)
            + int(cfg.candidate_set.random_negatives_per_ref)
        )
        for identity, is_positive in zip(item["candidate_identities"], item["candidate_is_positive"].tolist()):
            if is_positive:
                assert identity == item["ref_identity"], (identity, item["ref_identity"])
            else:
                assert identity != item["ref_identity"], (identity, item["ref_identity"])
        for key in (
            "pixel_values_vid_candidates",
            "pixel_values_ref_img",
            "face_emb",
            "candidate_face_embs",
            "teacher_scores",
            "candidate_is_positive",
            "audio_tensor",
            "pixel_values_mask",
            "pixel_values_full_mask",
            "pixel_values_face_mask",
            "pixel_values_lip_mask",
        ):
            assert key in item, key
    else:
        assert item["pos_identity"] == item["ref_identity"], (item["pos_identity"], item["ref_identity"])
        assert item["neg_identity"] != item["ref_identity"], (item["neg_identity"], item["ref_identity"])
        for key in (
            "pixel_values_vid_pos",
            "pixel_values_vid_neg",
            "pixel_values_ref_img",
            "face_emb",
            "audio_tensor",
            "pixel_values_mask",
            "pixel_values_full_mask",
            "pixel_values_face_mask",
            "pixel_values_lip_mask",
        ):
            assert key in item, key

    summary = {
        "dataset_size": len(dataset),
        "ref_identity": item.get("ref_identity", item.get("identity")),
        "timestep": int(item["timestep"]),
        "ref_shape": tuple(batch["pixel_values_ref_img"].shape),
        "face_emb_shape": tuple(batch["face_emb"].shape),
        "mask_levels": [tuple(x.shape) for x in batch["pixel_values_full_mask"]],
    }
    if _is_sync_v2_config(cfg):
        summary.update(
            {
                "mode": "sync_bt_pair",
                "clip_id": item["clip_id"],
                "vid_shape": tuple(batch["pixel_values_vid"].shape),
                "audio_pos_shape": tuple(batch["audio_tensor_pos"].shape),
                "audio_neg_shape": tuple(batch["audio_tensor_neg"].shape),
                "audio_pos_valid_count": int(item["audio_valid_mask_pos"].sum()),
                "audio_neg_valid_count": int(item["audio_valid_mask_neg"].sum()),
                "video_valid_count": int(item["video_valid_mask"].sum()),
                "offsets": item["offsets"].tolist(),
                "negative_offset": int(item["negative_offset"]),
            }
        )
    elif _is_sync_config(cfg):
        summary.update(
            {
                "mode": "sync_offset",
                "clip_id": item["clip_id"],
                "vid_shape": tuple(batch["pixel_values_vid"].shape),
                "audio_offsets_shape": tuple(batch["audio_tensor_offsets"].shape),
                "offsets": item["offsets"].tolist(),
                "target_offset_index": int(item["target_offset_index"]),
            }
        )
    elif _is_candidate_config(cfg):
        summary["audio_shape"] = tuple(batch["audio_tensor"].shape)
        summary.update(
            {
                "mode": "candidate",
                "mining_stats": dataset.mining_stats,
                "candidate_shape": tuple(batch["pixel_values_vid_candidates"].shape),
                "candidate_kinds": item["candidate_kinds"],
                "candidate_identities": item["candidate_identities"],
                "teacher_scores": [round(float(x), 6) for x in item["teacher_scores"]],
            }
        )
    else:
        summary["audio_shape"] = tuple(batch["audio_tensor"].shape)
        summary.update(
            {
                "mode": "pair",
                "pos_clip_id": item["pos_clip_id"],
                "neg_clip_id": item["neg_clip_id"],
                "vid_pos_shape": tuple(batch["pixel_values_vid_pos"].shape),
                "vid_neg_shape": tuple(batch["pixel_values_vid_neg"].shape),
            }
        )
    print("ok", summary)


if __name__ == "__main__":
    main()
