#!/usr/bin/env python3
import argparse
import sys
import types
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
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


def _as_container(cfg_node) -> dict:
    return OmegaConf.to_container(cfg_node, resolve=True) if cfg_node is not None else {}


def _is_candidate_config(cfg) -> bool:
    objective = str(cfg.get("objective", "")).lower()
    dataset_type = str(cfg.dataset.get("type", "")).lower() if "dataset" in cfg else ""
    return objective in {"identity_reward_v2_1", "identity_reward_v21"} or dataset_type in {"candidate", "candidate_list"}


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
        or dataset_type == "sync_context"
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


def _loss_cfg(cfg) -> IdentityRewardV21CriterionConfig:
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


class TinyScheduler:
    def __init__(self):
        self.config = types.SimpleNamespace(num_train_timesteps=1000)
        betas = torch.linspace(0.00085, 0.012, 1000)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def add_noise(self, z0, noise, timesteps):
        alphas = self.alphas_cumprod.to(device=z0.device, dtype=z0.dtype)
        sqrt_alpha = alphas[timesteps].sqrt()
        sqrt_one_minus = (1.0 - alphas[timesteps]).sqrt()
        while sqrt_alpha.ndim < z0.ndim:
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
        return sqrt_alpha * z0 + sqrt_one_minus * noise


class TinyRewardModel(nn.Module):
    def __init__(self, projection_dim=768):
        super().__init__()
        self.noise_scheduler = TinyScheduler()
        self.video_proj = nn.Linear(4, projection_dim)
        self.ref_proj = nn.Linear(512, projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)

    @property
    def device(self):
        return next(self.parameters()).device

    def encode_video_to_latents(self, pixel_values_vid):
        x = pixel_values_vid.permute(0, 2, 1, 3, 4)
        x = F.interpolate(x, size=(x.shape[2], 16, 16), mode="trilinear", align_corners=False)
        pad = torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4], device=x.device, dtype=x.dtype)
        return torch.cat([x, pad], dim=1)

    def video_features(
        self,
        noisy_latents,
        timesteps,
        pixel_values_ref_img,
        face_emb,
        audio_tensor,
        pixel_values_mask,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
    ):
        del timesteps, pixel_values_ref_img, face_emb, audio_tensor, pixel_values_mask
        del pixel_values_full_mask, pixel_values_face_mask, pixel_values_lip_mask
        return F.normalize(self.video_proj(noisy_latents.mean(dim=(2, 3, 4))), dim=-1)

    def ref_features(self, face_emb):
        return F.normalize(self.ref_proj(face_emb.float()), dim=-1)

    def forward_pair(
        self,
        noisy_latents_pos,
        noisy_latents_neg,
        timesteps,
        pixel_values_ref_img,
        face_emb,
        audio_tensor,
        pixel_values_mask,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
        return_features=False,
    ):
        del timesteps, pixel_values_ref_img, audio_tensor, pixel_values_mask
        del pixel_values_full_mask, pixel_values_face_mask, pixel_values_lip_mask
        video_pos = self.video_features(noisy_latents_pos, None, None, None, None, None, None, None, None)
        video_neg = self.video_features(noisy_latents_neg, None, None, None, None, None, None, None, None)
        ref = self.ref_features(face_emb)
        score_pos = self.logit_scale.exp() * (video_pos * ref).sum(dim=-1)
        score_neg = self.logit_scale.exp() * (video_neg * ref).sum(dim=-1)
        if return_features:
            return score_pos, score_neg, video_pos, video_neg, ref
        return score_pos, score_neg


class TinySyncRewardModel(TinyRewardModel):
    def __init__(self, projection_dim=768):
        super().__init__(projection_dim=projection_dim)
        self.audio_proj = nn.Linear(768, projection_dim)
        self.sync_head = nn.Sequential(
            nn.LayerNorm(projection_dim * 3),
            nn.Linear(projection_dim * 3, projection_dim // 2),
            nn.SiLU(),
            nn.Linear(projection_dim // 2, 1),
        )

    def score(
        self,
        noisy_latents,
        timesteps,
        pixel_values_ref_img,
        face_emb,
        audio_tensor,
        pixel_values_mask,
        pixel_values_full_mask,
        pixel_values_face_mask,
        pixel_values_lip_mask,
    ):
        del timesteps, pixel_values_ref_img, face_emb, pixel_values_mask
        del pixel_values_full_mask, pixel_values_face_mask, pixel_values_lip_mask
        video_feature = noisy_latents.mean(dim=(3, 4)).transpose(1, 2)
        video_feature = F.normalize(self.video_proj(video_feature), dim=-1)
        audio_feature = F.normalize(self.audio_proj(audio_tensor.float().mean(dim=(2, 3))), dim=-1)
        feature = torch.cat([video_feature, audio_feature, video_feature * audio_feature], dim=-1)
        return self.sync_head(feature).squeeze(-1).mean(dim=-1)


class TinySyncRewardV2Model(TinyRewardModel):
    def __init__(self, sync_dim=64, offsets=(-8, -6, -4, -2, 0, 2, 4, 6, 8)):
        super().__init__(projection_dim=sync_dim)
        self.visual = nn.Linear(4, sync_dim)
        self.audio = nn.Linear(768, sync_dim)
        self.offsets = tuple(int(offset) for offset in offsets)
        self.aligned_offset_index = self.offsets.index(0)
        self.max_abs_offset = max(abs(offset) for offset in self.offsets)
        self.cfg = types.SimpleNamespace(
            min_valid_pairs=8, negative_temperature=0.05
        )

    def _relative_reward(self, curves, valid):
        positive = curves[:, self.aligned_offset_index]
        negative_mask = valid.clone()
        negative_mask[:, self.aligned_offset_index] = False
        values = (curves / 0.05).masked_fill(~negative_mask, float("-inf"))
        count = negative_mask.sum(dim=-1).float()
        return positive - 0.05 * (
            torch.logsumexp(values, dim=-1) - count.log()
        )

    def forward_batch(self, *, noisy_latents, timesteps, batch, enable_grad=False):
        del timesteps, enable_grad
        visual = noisy_latents.mean(dim=(3, 4)).transpose(1, 2)
        visual = F.normalize(self.visual(visual), dim=-1)
        audio = batch["audio_tensor_context"].float().mean(dim=(2, 3))
        audio = F.normalize(self.audio(audio), dim=-1)
        audio_mask = batch["audio_valid_mask"].bool()
        video_mask = batch["video_valid_mask"].bool()
        curves = []
        counts = []
        valid_offsets = []
        for offset in self.offsets:
            indices = (
                self.max_abs_offset
                + torch.arange(visual.shape[1], device=visual.device)
                + offset
            )
            pair_mask = video_mask & audio_mask[:, indices]
            similarity = (visual * audio[:, indices]).sum(dim=-1)
            count = pair_mask.sum(dim=-1)
            curves.append(
                (similarity * pair_mask.float()).sum(dim=-1)
                / count.clamp_min(1).float()
            )
            counts.append(count)
            valid_offsets.append(count >= int(self.cfg.min_valid_pairs))
        curves = torch.stack(curves, dim=-1)
        valid = torch.stack(valid_offsets, dim=-1)
        return {
            "correlation_curve": curves,
            "valid_offset_mask": valid,
            "valid_pair_count": torch.stack(counts, dim=-1),
            "local_similarity": torch.einsum("btd,bld->btl", visual, audio),
            "visual_feature": visual,
            "audio_feature": audio,
            "reward": self._relative_reward(curves, valid),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="hallo2_lrm_reward/configs/hdtf_identity_reward_v1.yaml")
    parser.add_argument("--real", action="store_true", help="Load real HALLO2 modules instead of the tiny smoke model.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if _is_sync_v2_config(cfg):
        dataset = HDTFSyncV2Dataset(_sync_v2_dataset_cfg(cfg))
        criterion = SyncRewardV2Criterion(_sync_v2_loss_cfg(cfg))
    elif _is_sync_config(cfg):
        dataset = HDTFSyncPairDataset(_sync_dataset_cfg(cfg))
        criterion = SyncRewardV1Criterion(_sync_loss_cfg(cfg))
    elif _is_candidate_config(cfg):
        dataset = HDTFIdentityCandidateDataset(_candidate_dataset_cfg(cfg))
        criterion = IdentityRewardV21Criterion(_loss_cfg(cfg))
    else:
        dataset_cfg = HDTFIdentityPairDatasetConfig(**OmegaConf.to_container(cfg.dataset, resolve=True))
        dataset = HDTFIdentityPairDataset(dataset_cfg)
        criterion = PairwiseRewardCriterion(PairwiseRewardCriterionConfig())
    batch = dataset.collate_fn([dataset[0]])

    if args.real:
        if _is_sync_v2_config(cfg):
            model_cfg = Hallo2SyncRewardV2ModelConfig(
                **OmegaConf.to_container(cfg.model, resolve=True)
            )
            model = Hallo2SyncRewardV2Model(model_cfg)
        elif _is_sync_config(cfg):
            model_cfg = Hallo2SyncRewardModelConfig(**OmegaConf.to_container(cfg.model, resolve=True))
            model = Hallo2SyncRewardModel(model_cfg)
        else:
            model_cfg = Hallo2LRMRewardModelConfig(**OmegaConf.to_container(cfg.model, resolve=True))
            model = Hallo2LRMRewardModel(model_cfg)
        requested_device = str(cfg.get("device", "cuda"))
        device = torch.device(requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu")
        model.to(device)
        model.cast_frozen_modules(_dtype_from_name(str(cfg.get("weight_dtype", "fp16")), device))
    else:
        if _is_sync_v2_config(cfg):
            model = TinySyncRewardV2Model(
                sync_dim=int(cfg.model.sync_dim),
                offsets=tuple(int(offset) for offset in cfg.model.offsets),
            )
        elif _is_sync_config(cfg):
            model = TinySyncRewardModel(projection_dim=int(cfg.model.projection_dim))
        else:
            model = TinyRewardModel(projection_dim=int(cfg.model.projection_dim))
    model.eval()
    loss, metrics = criterion.loss_and_metrics(model, batch)
    loss.backward()
    grad_norm = 0.0
    for param in model.parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all()
            grad_norm += float(param.grad.detach().float().norm())
    assert grad_norm > 0.0

    assert torch.isfinite(loss), loss
    if _is_sync_v2_config(cfg):
        assert "noise_top1_agreement" in metrics
        assert "noise_distribution_js" in metrics
    elif _is_sync_config(cfg):
        assert "offset_top1_accuracy" in metrics
    elif _is_candidate_config(cfg):
        assert abs(float(metrics["video_norm"]) - 1.0) < 1.0e-4
    else:
        assert abs(float(metrics["video_pos_norm"]) - 1.0) < 1.0e-4
        assert abs(float(metrics["video_neg_norm"]) - 1.0) < 1.0e-4
    if not _is_sync_config(cfg) and not _is_sync_v2_config(cfg):
        assert abs(float(metrics["ref_norm"]) - 1.0) < 1.0e-4
    summary = {
        "mode": "real" if args.real else "dummy",
        "objective": (
            "sync_context"
            if _is_sync_v2_config(cfg)
            else (
                "sync_offset"
                if _is_sync_config(cfg)
                else ("candidate" if _is_candidate_config(cfg) else "pair")
            )
        ),
        "loss": round(float(loss.detach()), 6),
        "grad_norm": round(grad_norm, 6),
    }
    if not _is_sync_config(cfg) and not _is_sync_v2_config(cfg):
        summary["ref_norm"] = round(float(metrics["ref_norm"]), 6)
    if _is_sync_v2_config(cfg):
        summary.update(
            {
                "offset_top1_accuracy": round(float(metrics["offset_top1_accuracy"]), 6),
                "offset_abs_error_mean": round(float(metrics["offset_abs_error_mean"]), 6),
                "pair_rank_accuracy": round(float(metrics["pair_rank_accuracy"]), 6),
                "margin_pos_best_neg_mean": round(float(metrics["margin_pos_best_neg_mean"]), 6),
                "noise_distribution_js": round(float(metrics["noise_distribution_js"]), 6),
                "noise_top1_agreement": round(float(metrics["noise_top1_agreement"]), 6),
            }
        )
    elif _is_sync_config(cfg):
        summary.update(
            {
                "offset_top1_accuracy": round(float(metrics["offset_top1_accuracy"]), 6),
                "offset_abs_error_mean": round(float(metrics["offset_abs_error_mean"]), 6),
                "pair_rank_accuracy": round(float(metrics["pair_rank_accuracy"]), 6),
                "margin_pos_best_neg_mean": round(float(metrics["margin_pos_best_neg_mean"]), 6),
                "noise_consistency_abs": round(float(metrics["noise_consistency_abs"]), 6),
            }
        )
    elif _is_candidate_config(cfg):
        summary.update(
            {
                "candidate_top1_positive": round(float(metrics["candidate_top1_positive"]), 6),
                "filtered_pair_accuracy": round(float(metrics["filtered_pair_accuracy"]), 6),
                "reward_teacher_spearman": round(float(metrics["reward_teacher_spearman"]), 6),
                "noise_consistency_abs": round(float(metrics["noise_consistency_abs"]), 6),
                "video_norm": round(float(metrics["video_norm"]), 6),
            }
        )
    else:
        summary.update(
            {
                "pair_accuracy": round(float(metrics["pair_accuracy"]), 6),
                "score_pos_mean": round(float(metrics["score_pos_mean"]), 6),
                "score_neg_mean": round(float(metrics["score_neg_mean"]), 6),
                "video_pos_norm": round(float(metrics["video_pos_norm"]), 6),
                "video_neg_norm": round(float(metrics["video_neg_norm"]), 6),
            }
        )
    print("ok", summary)


if __name__ == "__main__":
    main()
