#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hallo2_lrm_reward.data import (
    GeneratedLatentRankDataset,
    GeneratedLatentRankDatasetConfig,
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
    GradientAlignedPairwiseRewardCriterion,
    GradientAlignedPairwiseRewardCriterionConfig,
    GeneratedLatentRankCriterion,
    GeneratedLatentRankCriterionConfig,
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


def _is_generated_latent_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = ""
    if "dataset" in cfg:
        dataset_type = str(cfg.dataset.get("type", "")).lower()
    loss_type = ""
    if "loss" in cfg:
        loss_type = str(cfg.loss.get("type", "")).lower()
    return objective in {
        "identity_reward_generated_latent",
        "generated_latent_rank",
    } or dataset_type in {
        "generated_latent",
        "generated_latent_rank",
    } or loss_type in {
        "generated_latent_rank",
    }


def _is_grad_align_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    loss_type = ""
    if "loss" in cfg:
        loss_type = str(cfg.loss.get("type", "")).lower()
    return objective in {
        "identity_reward_grad_align",
        "identity_reward_gradient_align",
    } or loss_type in {
        "pairwise_grad_align",
        "gradient_aligned_pairwise",
        "grad_align",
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


def _generated_latent_dataset_cfg(cfg) -> GeneratedLatentRankDatasetConfig:
    data = _as_container(cfg.dataset)
    data.pop("type", None)
    allowed = {field.name for field in fields(GeneratedLatentRankDatasetConfig)}
    return GeneratedLatentRankDatasetConfig(**{key: value for key, value in data.items() if key in allowed})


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


def _generated_latent_loss_cfg(cfg) -> GeneratedLatentRankCriterionConfig:
    data = _as_container(cfg.loss) if "loss" in cfg else {}
    data.pop("type", None)
    allowed = {field.name for field in fields(GeneratedLatentRankCriterionConfig)}
    return GeneratedLatentRankCriterionConfig(**{key: value for key, value in data.items() if key in allowed})


def _grad_align_loss_cfg(cfg) -> GradientAlignedPairwiseRewardCriterionConfig:
    data = _as_container(cfg.loss) if "loss" in cfg else {}
    data.pop("type", None)
    allowed = {field.name for field in fields(GradientAlignedPairwiseRewardCriterionConfig)}
    return GradientAlignedPairwiseRewardCriterionConfig(
        **{key: value for key, value in data.items() if key in allowed}
    )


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


def _save_training_checkpoint(
    model,
    optimizer,
    path: Path,
    *,
    step: int,
    init_checkpoint,
    metrics: dict | None = None,
):
    model.save(str(path))
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "step": int(step),
            "model_config": asdict(model.cfg),
            "init_checkpoint_path": (
                str(init_checkpoint) if init_checkpoint is not None else None
            ),
            "metrics": metrics or {},
        },
        path / "trainer_state.pt",
    )


@torch.no_grad()
def _evaluate(model, criterion, dataloader, num_samples: int) -> dict:
    model.eval()
    totals = {}
    batches = 0
    seen = 0
    for batch in dataloader:
        _, metrics = criterion.loss_and_metrics(model, batch)
        batches += 1
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
        seen += len(batch["clip_id"])
        if num_samples > 0 and seen >= num_samples:
            break
    result = {
        key: value / max(batches, 1)
        for key, value in totals.items()
        if not key.endswith("_sum") and not key.endswith("_count")
    }
    for bucket in ("t1_20", "t21_80", "t81_200"):
        count = totals.get(f"{bucket}_count", 0.0)
        result[f"{bucket}_count"] = count
        if count > 0:
            if f"{bucket}_top1_sum" in totals:
                result[f"{bucket}_top1_accuracy"] = (
                    totals.get(f"{bucket}_top1_sum", 0.0) / count
                )
            if f"{bucket}_offset_error_sum" in totals:
                result[f"{bucket}_offset_abs_error_mean"] = (
                    totals.get(f"{bucket}_offset_error_sum", 0.0) / count
                )
            if f"{bucket}_accuracy_sum" in totals:
                result[f"{bucket}_pair_accuracy"] = (
                    totals.get(f"{bucket}_accuracy_sum", 0.0) / count
                )
            if f"{bucket}_margin_sum" in totals:
                result[f"{bucket}_margin_mean"] = (
                    totals.get(f"{bucket}_margin_sum", 0.0) / count
                )
    for bucket in ("near_offset", "far_offset"):
        count = totals.get(f"{bucket}_count", 0.0)
        result[f"{bucket}_count"] = count
        if count > 0 and f"{bucket}_accuracy_sum" in totals:
            result[f"{bucket}_accuracy"] = (
                totals.get(f"{bucket}_accuracy_sum", 0.0) / count
            )
    result["num_samples"] = seen
    return result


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

    if _is_sync_v2_config(cfg):
        dataset = HDTFSyncV2Dataset(_sync_v2_dataset_cfg(cfg))
        criterion = SyncRewardV2Criterion(_sync_v2_loss_cfg(cfg))
    elif _is_sync_config(cfg):
        dataset = HDTFSyncPairDataset(_sync_dataset_cfg(cfg))
        criterion = SyncRewardV1Criterion(_sync_loss_cfg(cfg))
    elif _is_generated_latent_config(cfg):
        dataset = GeneratedLatentRankDataset(_generated_latent_dataset_cfg(cfg))
        criterion = GeneratedLatentRankCriterion(_generated_latent_loss_cfg(cfg))
    elif _is_v21_config(cfg):
        dataset = HDTFIdentityCandidateDataset(_candidate_dataset_cfg(cfg))
        criterion = IdentityRewardV21Criterion(_identity_v21_loss_cfg(cfg))
    elif _is_grad_align_config(cfg):
        dataset = HDTFIdentityPairDataset(_dataclass_from_cfg(HDTFIdentityPairDatasetConfig, cfg.dataset))
        criterion = GradientAlignedPairwiseRewardCriterion(_grad_align_loss_cfg(cfg))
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
    eval_steps = int(_cfg_value(train_cfg, "eval_steps", 0))
    early_stopping_patience = int(
        _cfg_value(train_cfg, "early_stopping_patience", 0)
    )
    grad_clip_norm = float(_cfg_value(train_cfg, "grad_clip_norm", 1.0))
    val_dataloader = None
    eval_num_samples = 0
    if _is_sync_v2_config(cfg) and eval_steps > 0:
        eval_split = str(cfg.eval.get("identity_split", "val"))
        val_cfg = replace(
            _sync_v2_dataset_cfg(cfg),
            identity_split=eval_split,
            seed=seed,
        )
        val_dataset = HDTFSyncV2Dataset(val_cfg)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=int(cfg.eval.get("batch_size", 1)),
            shuffle=False,
            num_workers=int(cfg.eval.get("num_workers", 0)),
            collate_fn=val_dataset.collate_fn,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        eval_num_samples = int(cfg.eval.get("num_samples", 200))
    elif _is_generated_latent_config(cfg) and eval_steps > 0 and "eval" in cfg:
        eval_data = _as_container(cfg.eval)
        eval_data.pop("type", None)
        dataset_data = _as_container(cfg.dataset)
        dataset_data.update(eval_data)
        dataset_data["type"] = "generated_latent_rank"
        eval_cfg_node = OmegaConf.create({"dataset": dataset_data})
        val_dataset = GeneratedLatentRankDataset(_generated_latent_dataset_cfg(eval_cfg_node))
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=int(cfg.eval.get("batch_size", 1)),
            shuffle=False,
            num_workers=int(cfg.eval.get("num_workers", 0)),
            collate_fn=val_dataset.collate_fn,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        eval_num_samples = int(cfg.eval.get("num_samples", 200))

    step = 0
    micro_step = 0
    best_val_loss = float("inf")
    best_top1 = float("-inf")
    best_margin = float("-inf")
    no_improvement_evals = 0
    stopped_early = False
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
                    _save_training_checkpoint(
                        model,
                        optimizer,
                        ckpt_dir,
                        step=step,
                        init_checkpoint=init_checkpoint,
                    )
                if (
                    val_dataloader is not None
                    and eval_steps > 0
                    and step % eval_steps == 0
                ):
                    eval_metrics = _evaluate(
                        model, criterion, val_dataloader, eval_num_samples
                    )
                    progress.write(
                        f"eval_step={step} "
                        + json.dumps(
                            {
                                key: round(float(value), 6)
                                for key, value in eval_metrics.items()
                            },
                            sort_keys=True,
                        )
                    )
                    (output_dir / f"eval_step_{step}.json").write_text(
                        json.dumps(eval_metrics, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    _save_training_checkpoint(
                        model,
                        optimizer,
                        output_dir / "latest",
                        step=step,
                        init_checkpoint=init_checkpoint,
                        metrics=eval_metrics,
                    )
                    val_loss = float(eval_metrics["loss"])
                    top1 = float(
                        eval_metrics.get(
                            "offset_top1_accuracy",
                            eval_metrics.get(
                                "pair_accuracy",
                                eval_metrics.get("top1_teacher_match", float("-inf")),
                            ),
                        )
                    )
                    margin = float(
                        eval_metrics.get(
                            "margin_pos_best_neg_mean",
                            eval_metrics.get(
                                "margin_mean",
                                eval_metrics.get("reward_gap_mean", float("-inf")),
                            ),
                        )
                    )
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        no_improvement_evals = 0
                        _save_training_checkpoint(
                            model,
                            optimizer,
                            output_dir / "best_val_loss",
                            step=step,
                            init_checkpoint=init_checkpoint,
                            metrics=eval_metrics,
                        )
                    else:
                        no_improvement_evals += 1
                    if top1 > best_top1:
                        best_top1 = top1
                        _save_training_checkpoint(
                            model,
                            optimizer,
                            output_dir / "best_top1",
                            step=step,
                            init_checkpoint=init_checkpoint,
                            metrics=eval_metrics,
                        )
                    if margin > best_margin:
                        best_margin = margin
                        _save_training_checkpoint(
                            model,
                            optimizer,
                            output_dir / "best_margin",
                            step=step,
                            init_checkpoint=init_checkpoint,
                            metrics=eval_metrics,
                        )
                    if (
                        early_stopping_patience > 0
                        and no_improvement_evals >= early_stopping_patience
                    ):
                        progress.write(
                            f"early stopping at step={step}: "
                            f"no val-loss improvement for {no_improvement_evals} evals"
                        )
                        stopped_early = True
            if step >= max_steps:
                break
            if stopped_early:
                break
        if stopped_early:
            break
    progress.close()
    final_dir = output_dir / "final"
    _save_training_checkpoint(
        model,
        optimizer,
        final_dir,
        step=step,
        init_checkpoint=init_checkpoint,
        metrics={"stopped_early": stopped_early},
    )
    print(f"saved final reward checkpoint to {final_dir}")


if __name__ == "__main__":
    main()
