#!/usr/bin/env python3
import argparse
import os
import random
import sys
from dataclasses import asdict, fields
from pathlib import Path

import torch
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
)
from hallo2_lrm_reward.models import (
    Hallo2LRMRewardModel,
    Hallo2LRMRewardModelConfig,
    Hallo2SyncRewardModel,
    Hallo2SyncRewardModelConfig,
)
from hallo2_lrm_reward.training import (
    IdentityRewardV21Criterion,
    IdentityRewardV21CriterionConfig,
    PairwiseRewardCriterion,
    PairwiseRewardCriterionConfig,
    SyncRewardV1Criterion,
    SyncRewardV1CriterionConfig,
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
    if cfg_node is None:
        return {}
    return OmegaConf.to_container(cfg_node, resolve=True)


def _is_v21_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = ""
    if "dataset" in cfg:
        dataset_type = str(cfg.dataset.get("type", "")).lower()
    return objective in {"identity_reward_v2_1", "identity_reward_v21"} or dataset_type in {
        "candidate",
        "candidate_list",
        "v2_1",
    }


def _is_sync_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = ""
    if "dataset" in cfg:
        dataset_type = str(cfg.dataset.get("type", "")).lower()
    loss_type = ""
    if "loss" in cfg:
        loss_type = str(cfg.loss.get("type", "")).lower()
    return objective == "sync_reward_v1" or dataset_type in {"sync", "sync_pair", "sync_offset"} or loss_type == "sync_reward_v1"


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


def _train_cfg(cfg):
    return cfg.train if "train" in cfg else cfg.optimization


def _cfg_value(cfg_node, key: str, default):
    return cfg_node[key] if key in cfg_node else default


def _resolve_optional_path(value):
    if value is None or str(value).lower() in {"", "none", "null"}:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _init_checkpoint_path(cfg, train_cfg):
    if "init_checkpoint_path" in train_cfg:
        return _resolve_optional_path(train_cfg.init_checkpoint_path)
    if "init_checkpoint_path" in cfg:
        return _resolve_optional_path(cfg.init_checkpoint_path)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="hallo2_lrm_reward/configs/hdtf_identity_reward_v1.yaml",
    )
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    requested_device = str(cfg.get("device", "cuda"))
    device = torch.device(requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu")
    weight_dtype = _dtype_from_name(str(cfg.get("weight_dtype", "fp16")), device)

    if _is_sync_config(cfg):
        dataset = HDTFSyncPairDataset(_sync_dataset_cfg(cfg))
        criterion = SyncRewardV1Criterion(_sync_loss_cfg(cfg))
    elif _is_v21_config(cfg):
        dataset = HDTFIdentityCandidateDataset(_candidate_dataset_cfg(cfg))
        criterion = IdentityRewardV21Criterion(_identity_v21_loss_cfg(cfg))
    else:
        dataset = HDTFIdentityPairDataset(_dataclass_from_cfg(HDTFIdentityPairDatasetConfig, cfg.dataset))
        criterion = PairwiseRewardCriterion(PairwiseRewardCriterionConfig())
    train_cfg = _train_cfg(cfg)
    dataloader = DataLoader(
        dataset,
        batch_size=int(_cfg_value(train_cfg, "batch_size", 1)),
        shuffle=True,
        num_workers=int(_cfg_value(train_cfg, "num_workers", 2)),
        collate_fn=dataset.collate_fn,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    if _is_sync_config(cfg):
        model = Hallo2SyncRewardModel(_dataclass_from_cfg(Hallo2SyncRewardModelConfig, cfg.model))
    else:
        model = Hallo2LRMRewardModel(_dataclass_from_cfg(Hallo2LRMRewardModelConfig, cfg.model))
    model.to(device)
    model.cast_frozen_modules(weight_dtype)
    init_checkpoint = _init_checkpoint_path(cfg, train_cfg)
    if init_checkpoint is not None:
        if not (init_checkpoint / "hallo2_lrm_reward.pt").exists():
            raise FileNotFoundError(f"Missing init checkpoint: {init_checkpoint / 'hallo2_lrm_reward.pt'}")
        model.load(str(init_checkpoint))
        print(f"loaded init reward checkpoint from {init_checkpoint}", flush=True)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(_cfg_value(train_cfg, "lr", _cfg_value(train_cfg, "learning_rate", 1.0e-4))),
        weight_decay=float(_cfg_value(train_cfg, "weight_decay", 1.0e-2)),
    )

    output_dir = Path(str(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml")

    max_steps = int(_cfg_value(train_cfg, "max_steps", 0))
    grad_accumulation_steps = max(1, int(_cfg_value(train_cfg, "gradient_accumulation_steps", 1)))
    if max_steps <= 0:
        max_epochs = int(_cfg_value(train_cfg, "max_epochs", 1))
        max_steps = max(1, (max_epochs * len(dataloader)) // grad_accumulation_steps)
    log_steps = int(_cfg_value(train_cfg, "log_steps", 20))
    save_steps = int(_cfg_value(train_cfg, "save_steps", 1000))
    grad_clip_norm = float(_cfg_value(train_cfg, "grad_clip_norm", 1.0))
    step = 0
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=max_steps, desc="reward steps")
    while step < max_steps:
        for batch in dataloader:
            model.train()
            loss, metrics = criterion.loss_and_metrics(model, batch)
            (loss / grad_accumulation_steps).backward()
            micro_step += 1
            if micro_step % grad_accumulation_steps == 0:
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                progress.update(1)
                if step % log_steps == 0:
                    values = {key: round(float(value), 6) for key, value in metrics.items()}
                    progress.write(f"step={step} {values}")
                if step % save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint_{step}"
                    model.save(str(ckpt_dir))
                    torch.save(
                        {
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "model_config": asdict(model.cfg),
                            "init_checkpoint_path": str(init_checkpoint) if init_checkpoint is not None else None,
                        },
                        ckpt_dir / "trainer_state.pt",
                    )
            if step >= max_steps:
                break
    progress.close()
    final_dir = output_dir / "final"
    model.save(str(final_dir))
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "step": step,
            "init_checkpoint_path": str(init_checkpoint) if init_checkpoint is not None else None,
        },
        final_dir / "trainer_state.pt",
    )
    print(f"saved final reward checkpoint to {final_dir}")


if __name__ == "__main__":
    main()
