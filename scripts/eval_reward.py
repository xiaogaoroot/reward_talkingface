#!/usr/bin/env python3
import argparse
import json
import random
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict, Iterable

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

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
from hallo2_lrm_reward.models import (
    Hallo2LRMRewardModel,
    Hallo2LRMRewardModelConfig,
    Hallo2SyncRewardModel,
    Hallo2SyncRewardModelConfig,
    Hallo2SyncRewardV2Model,
    Hallo2SyncRewardV2ModelConfig,
)
from hallo2_lrm_reward.training import (
    IdentityRewardV21Criterion,
    IdentityRewardV21CriterionConfig,
    PairwiseRewardCriterion,
    PairwiseRewardCriterionConfig,
    SyncRewardV1Criterion,
    SyncRewardV1CriterionConfig,
    SyncRewardV2Criterion,
    SyncRewardV2CriterionConfig,
)


def _dtype_from_name(name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def _dataclass_from_cfg(cls, cfg_node):
    data = OmegaConf.to_container(cfg_node, resolve=True) if cfg_node is not None else {}
    allowed = {field.name for field in fields(cls)}
    data = {key: value for key, value in data.items() if key in allowed}
    return cls(**data)


def _as_container(cfg_node) -> dict:
    return OmegaConf.to_container(cfg_node, resolve=True) if cfg_node is not None else {}


def _is_v21_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    return objective in {"identity_reward_v2_1", "identity_reward_v21"} or dataset_type in {
        "candidate",
        "candidate_list",
        "v2_1",
    }


def _is_sync_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    loss_type = str(cfg.loss.get("type", "")).lower() if "loss" in cfg else ""
    return objective == "sync_reward_v1" or dataset_type in {"sync", "sync_pair", "sync_offset"} or loss_type == "sync_reward_v1"


def _is_sync_v2_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    loss_type = str(cfg.loss.get("type", "")).lower() if "loss" in cfg else ""
    return (
        objective == "sync_reward_v2"
        or dataset_type in {"sync_context", "sync_bt_pair"}
        or loss_type == "sync_reward_v2"
    )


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


def _identity_v21_loss_cfg(cfg) -> IdentityRewardV21CriterionConfig:
    data = _as_container(cfg.loss) if "loss" in cfg else {}
    data.pop("type", None)
    allowed = {field.name for field in fields(IdentityRewardV21CriterionConfig)}
    return IdentityRewardV21CriterionConfig(**{key: value for key, value in data.items() if key in allowed})


def _sync_loss_cfg(cfg) -> SyncRewardV1CriterionConfig:
    data = _as_container(cfg.loss) if "loss" in cfg else {}
    data.pop("type", None)
    allowed = {field.name for field in fields(SyncRewardV1CriterionConfig)}
    return SyncRewardV1CriterionConfig(**{key: value for key, value in data.items() if key in allowed})


def _sync_v2_loss_cfg(cfg) -> SyncRewardV2CriterionConfig:
    data = _as_container(cfg.loss) if "loss" in cfg else {}
    data.pop("type", None)
    allowed = {field.name for field in fields(SyncRewardV2CriterionConfig)}
    return SyncRewardV2CriterionConfig(**{key: value for key, value in data.items() if key in allowed})


def _mean_dict(records: Iterable[Dict[str, float]]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    count = 0
    for record in records:
        count += 1
        for key, value in record.items():
            totals[key] = totals.get(key, 0.0) + float(value)
    if count == 0:
        return {}
    return {key: value / count for key, value in totals.items()}


@torch.no_grad()
def _zt_equal_metrics(model, criterion: PairwiseRewardCriterion, batch: dict) -> Dict[str, float]:
    device = model.device if hasattr(model, "device") else next(model.parameters()).device
    batch = criterion.move_batch(batch, device)
    z0 = model.encode_video_to_latents(batch["pixel_values_vid_pos"])
    timesteps = batch["timestep"].to(device=z0.device, dtype=torch.long)
    noise = torch.randn_like(z0)
    zt = model.noise_scheduler.add_noise(z0, noise, timesteps)
    score_a, score_b, video_a, video_b, ref_feature = model.forward_pair(
        noisy_latents_pos=zt,
        noisy_latents_neg=zt,
        timesteps=timesteps,
        pixel_values_ref_img=batch["pixel_values_ref_img"],
        face_emb=batch["face_emb"],
        audio_tensor=batch["audio_tensor"],
        pixel_values_mask=batch["pixel_values_mask"],
        pixel_values_full_mask=batch["pixel_values_full_mask"],
        pixel_values_face_mask=batch["pixel_values_face_mask"],
        pixel_values_lip_mask=batch["pixel_values_lip_mask"],
        return_features=True,
    )
    margin = score_a - score_b
    loss = F.softplus(-margin).mean()
    return {
        "zt_equal_loss": float(loss.detach().cpu()),
        "zt_equal_margin_mean": float(margin.detach().mean().cpu()),
        "zt_equal_abs_margin_mean": float(margin.detach().abs().mean().cpu()),
        "zt_equal_abs_margin_max": float(margin.detach().abs().max().cpu()),
        "zt_equal_score_a_mean": float(score_a.detach().mean().cpu()),
        "zt_equal_score_b_mean": float(score_b.detach().mean().cpu()),
        "zt_equal_video_feature_delta": float((video_a - video_b).detach().abs().max().cpu()),
        "zt_equal_video_a_norm": float(video_a.detach().norm(dim=-1).mean().cpu()),
        "zt_equal_video_b_norm": float(video_b.detach().norm(dim=-1).mean().cpu()),
        "zt_equal_ref_norm": float(ref_feature.detach().norm(dim=-1).mean().cpu()),
    }


def _resolve_eval_value(cfg, key: str, fallback):
    if "eval" in cfg and key in cfg.eval:
        return cfg.eval[key]
    return fallback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="hallo2_lrm_reward/configs/hdtf_identity_reward_v1_heldout.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--no-zt-equal", action="store_true")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    split = args.split or str(_resolve_eval_value(cfg, "identity_split", "val"))
    num_samples = args.num_samples
    if num_samples is None:
        num_samples = int(_resolve_eval_value(cfg, "num_samples", 200))
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = int(_resolve_eval_value(cfg, "batch_size", 1))
    num_workers = args.num_workers
    if num_workers is None:
        num_workers = int(_resolve_eval_value(cfg, "num_workers", 0))
    checkpoint = args.checkpoint or str(
        _resolve_eval_value(cfg, "checkpoint_path", Path(str(cfg.output_dir)) / "final")
    )
    output_json = args.output_json
    if output_json is None:
        output_json = str(_resolve_eval_value(cfg, "output_json", ""))
    run_zt_equal = (
        not _is_sync_config(cfg)
        and not _is_sync_v2_config(cfg)
        and not _is_v21_config(cfg)
        and not args.no_zt_equal
        and bool(_resolve_eval_value(cfg, "run_zt_equal", True))
    )

    requested_device = args.device or str(cfg.get("device", "cuda"))
    device = torch.device(requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu")
    weight_dtype = _dtype_from_name(str(cfg.get("weight_dtype", "fp16")), device)

    if _is_sync_v2_config(cfg):
        dataset_cfg = replace(
            _sync_v2_dataset_cfg(cfg), identity_split=split, seed=seed
        )
        dataset = HDTFSyncV2Dataset(dataset_cfg)
        criterion = SyncRewardV2Criterion(_sync_v2_loss_cfg(cfg))
    elif _is_sync_config(cfg):
        dataset_cfg = replace(_sync_dataset_cfg(cfg), identity_split=split, seed=seed)
        dataset = HDTFSyncPairDataset(dataset_cfg)
        criterion = SyncRewardV1Criterion(_sync_loss_cfg(cfg))
    elif _is_v21_config(cfg):
        dataset_cfg = replace(_candidate_dataset_cfg(cfg), identity_split=split, seed=seed)
        dataset = HDTFIdentityCandidateDataset(dataset_cfg)
        criterion = IdentityRewardV21Criterion(_identity_v21_loss_cfg(cfg))
    else:
        dataset_cfg = _dataclass_from_cfg(HDTFIdentityPairDatasetConfig, cfg.dataset)
        dataset_cfg = replace(dataset_cfg, identity_split=split, seed=seed)
        dataset = HDTFIdentityPairDataset(dataset_cfg)
        criterion = PairwiseRewardCriterion(PairwiseRewardCriterionConfig())
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    checkpoint_dir = Path(checkpoint)
    if not (checkpoint_dir / "hallo2_lrm_reward.pt").exists():
        raise FileNotFoundError(f"Missing reward checkpoint: {checkpoint_dir / 'hallo2_lrm_reward.pt'}")

    if _is_sync_v2_config(cfg):
        model = Hallo2SyncRewardV2Model(
            _dataclass_from_cfg(Hallo2SyncRewardV2ModelConfig, cfg.model)
        )
    elif _is_sync_config(cfg):
        model = Hallo2SyncRewardModel(_dataclass_from_cfg(Hallo2SyncRewardModelConfig, cfg.model))
    else:
        model = Hallo2LRMRewardModel(_dataclass_from_cfg(Hallo2LRMRewardModelConfig, cfg.model))
    model.to(device)
    model.cast_frozen_modules(weight_dtype)
    model.load(str(checkpoint_dir))
    model.eval()

    pair_records = []
    control_records = []
    equal_records = []
    seen = 0
    max_samples = min(num_samples, len(dataset)) if num_samples > 0 else len(dataset)
    for batch in tqdm(dataloader, total=(max_samples + batch_size - 1) // batch_size, desc=f"eval {split}"):
        with torch.no_grad():
            loss, metrics = criterion.loss_and_metrics(model, batch)
        pair_records.append({key: float(value.detach().cpu()) for key, value in metrics.items()})
        if (
            _is_sync_v2_config(cfg)
            and bool(_resolve_eval_value(cfg, "run_controls", False))
        ):
            controls = criterion.control_metrics(model, batch)
            control_records.append(
                {
                    key: float(value.detach().cpu())
                    for key, value in controls.items()
                }
            )
        if run_zt_equal:
            equal_records.append(_zt_equal_metrics(model, criterion, batch))
        seen += len(
            batch["clip_id"]
            if (_is_sync_config(cfg) or _is_sync_v2_config(cfg))
            else batch["ref_clip_id"]
        )
        if seen >= max_samples:
            break

    pair_metrics = _mean_dict(pair_records)
    if _is_sync_v2_config(cfg):
        for bucket in ("near_offset", "far_offset"):
            count = sum(record.get(f"{bucket}_count", 0.0) for record in pair_records)
            if count > 0:
                pair_metrics[f"{bucket}_accuracy"] = sum(
                    record.get(f"{bucket}_accuracy_sum", 0.0)
                    for record in pair_records
                ) / count
            pair_metrics[f"{bucket}_count"] = count
            pair_metrics.pop(f"{bucket}_accuracy_sum", None)
        for bucket in ("t1_20", "t21_80", "t81_200"):
            count = sum(record.get(f"{bucket}_count", 0.0) for record in pair_records)
            if count > 0:
                if any(f"{bucket}_top1_sum" in record for record in pair_records):
                    pair_metrics[f"{bucket}_top1_accuracy"] = sum(
                        record.get(f"{bucket}_top1_sum", 0.0)
                        for record in pair_records
                    ) / count
                if any(f"{bucket}_offset_error_sum" in record for record in pair_records):
                    pair_metrics[f"{bucket}_offset_abs_error_mean"] = sum(
                        record.get(f"{bucket}_offset_error_sum", 0.0)
                        for record in pair_records
                    ) / count
                if any(f"{bucket}_accuracy_sum" in record for record in pair_records):
                    pair_metrics[f"{bucket}_pair_accuracy"] = sum(
                        record.get(f"{bucket}_accuracy_sum", 0.0)
                        for record in pair_records
                    ) / count
                if any(f"{bucket}_margin_sum" in record for record in pair_records):
                    pair_metrics[f"{bucket}_margin_mean"] = sum(
                        record.get(f"{bucket}_margin_sum", 0.0)
                        for record in pair_records
                    ) / count
            pair_metrics[f"{bucket}_count"] = count
            pair_metrics.pop(f"{bucket}_top1_sum", None)
            pair_metrics.pop(f"{bucket}_offset_error_sum", None)
            pair_metrics.pop(f"{bucket}_accuracy_sum", None)
            pair_metrics.pop(f"{bucket}_margin_sum", None)
    result = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(checkpoint_dir.resolve()),
        "split": split,
        "dataset_size": len(dataset),
        "num_samples": seen,
        "pair_metrics": pair_metrics,
        "control_metrics": _mean_dict(control_records),
        "zt_equal_metrics": _mean_dict(equal_records) if run_zt_equal else {},
    }
    if _is_sync_v2_config(cfg):
        checks = {
            "pair_accuracy": pair_metrics.get(
                "pair_accuracy", 0.0
            )
            > 0.7563,
            "near_offset_accuracy": pair_metrics.get(
                "near_offset_accuracy", 0.0
            )
            > 0.65,
            "margin_mean": pair_metrics.get("margin_mean", float("-inf")) > 0.0,
            "noise_margin_abs": pair_metrics.get("noise_margin_abs", float("inf"))
            <= 0.05,
        }
        result["guidance_acceptance"] = {
            "passed": all(checks.values()),
            "checks": checks,
        }
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
        print(f"saved eval report to {output_path}")


if __name__ == "__main__":
    main()
