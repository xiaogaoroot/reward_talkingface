#!/usr/bin/env python3
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hallo2_lrm_reward.inference.reward_guided_inference_long import (
    build_reward_audio_context,
)
from hallo2_lrm_reward.inference.reward_guided_pipeline import (
    RewardGuidanceConfig,
    RewardGuidedFaceAnimatePipeline,
)
from hallo2_lrm_reward.models.hallo2_sync_reward_v2_model import (
    Hallo2SyncRewardV2Model,
)


def _correlation_only_model():
    model = Hallo2SyncRewardV2Model.__new__(Hallo2SyncRewardV2Model)
    nn.Module.__init__(model)
    model.offsets = (-8, -6, -4, -2, 0, 2, 4, 6, 8)
    model.aligned_offset_index = 4
    model.max_abs_offset = 8
    model.cfg = types.SimpleNamespace(
        min_valid_pairs=8,
        negative_temperature=0.05,
        mouth_dilation=4,
        wide_dilation=8,
    )
    return model


def test_synthetic_offset_peak():
    torch.manual_seed(0)
    model = _correlation_only_model()
    frames = 16
    dim = 32
    desired_offset = 4
    visual = torch.nn.functional.normalize(
        torch.randn(1, frames, dim), dim=-1
    )
    audio = torch.nn.functional.normalize(
        torch.randn(1, 32, dim), dim=-1
    )
    for frame in range(frames):
        audio[:, model.max_abs_offset + frame + desired_offset] = visual[:, frame]
    audio = torch.nn.functional.normalize(audio, dim=-1)
    valid_audio = torch.ones(1, 32, dtype=torch.bool)
    valid_video = torch.ones(1, frames, dtype=torch.bool)
    output = model.correlate_features(
        visual, audio, valid_audio, valid_video
    )
    predicted = model.offsets[
        int(output["correlation_curve"].argmax(dim=-1))
    ]
    assert predicted == desired_offset, (
        predicted,
        output["correlation_curve"],
    )


def test_boundary_context_masks():
    audio = torch.randn(20, 5, 12, 768)
    context, audio_valid, video_valid = build_reward_audio_context(
        audio,
        chunk_start=0,
        clip_length=16,
        valid_audio_length=20,
        max_abs_offset=8,
    )
    assert context.shape == (1, 32, 5, 12, 768)
    assert int(audio_valid.sum()) == 20
    assert int(video_valid.sum()) == 16
    assert torch.count_nonzero(context[:, :8]) == 0
    end_context, end_audio_valid, end_video_valid = build_reward_audio_context(
        audio,
        chunk_start=16,
        clip_length=16,
        valid_audio_length=20,
        max_abs_offset=8,
    )
    assert end_context.shape == (1, 32, 5, 12, 768)
    assert int(end_audio_valid.sum()) == 12
    assert int(end_video_valid.sum()) == 4
    assert torch.count_nonzero(end_context[:, 12:]) == 0


def test_roi_containment():
    model = _correlation_only_model()
    core = torch.zeros(1, 1, 16, 64, 64)
    core[:, :, :, 30:34, 30:34] = 1
    mouth = model._dilate(core, 4)
    wide = model._dilate(core, 8)
    assert torch.all(mouth >= core)
    assert torch.all(wide >= mouth)
    assert float(core.sum()) < float(mouth.sum()) < float(wide.sum())
    pooled = model._weighted_pool(
        torch.randn(1, 4, 16, 8, 8),
        torch.zeros(1, 1, 16, 8, 8),
    )
    assert torch.isfinite(pooled).all()


class _IdentityResnet(nn.Module):
    def forward(self, value, temb):
        del temb
        return value


class _IdentityAttention(nn.Module):
    def forward(self, value, encoder_hidden_states=None, return_dict=True):
        del encoder_hidden_states
        if return_dict:
            return types.SimpleNamespace(sample=value)
        return value, [[]]


class _IdentityMotion(nn.Module):
    def forward(self, value, encoder_hidden_states=None):
        del encoder_hidden_states
        return value


class _BombAudio(nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("visual-only encoder called an audio module")


class _FakeCrossBlock(nn.Module):
    has_cross_attention = True

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))
        self.resnets = nn.ModuleList([_IdentityResnet()])
        self.attentions = nn.ModuleList([_IdentityAttention()])
        self.audio_modules = nn.ModuleList([_BombAudio()])
        self.motion_modules = nn.ModuleList([_IdentityMotion()])
        self.downsamplers = None


class _FakeMidBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnets = nn.ModuleList([_IdentityResnet(), _IdentityResnet()])
        self.attentions = nn.ModuleList([_IdentityAttention()])
        self.audio_modules = nn.ModuleList([_BombAudio()])
        self.motion_modules = nn.ModuleList([_IdentityMotion()])


class _FakeDenoisingUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(
            center_input_sample=False,
            block_out_channels=(4, 4, 4),
        )
        self.conv_in = nn.Identity()
        self.time_proj = nn.Identity()
        self.time_embedding = nn.Identity()
        self.down_blocks = nn.ModuleList(
            [_FakeCrossBlock(), _FakeCrossBlock()]
        )
        self.mid_block = _FakeMidBlock()


def test_visual_encoder_bypasses_audio_modules():
    model = Hallo2SyncRewardV2Model.__new__(Hallo2SyncRewardV2Model)
    nn.Module.__init__(model)
    model.denoising_unet = _FakeDenoisingUNet()
    model.capture_down_indices = (0, 1)
    latents = torch.randn(1, 4, 16, 8, 8, requires_grad=True)
    features = model._encode_visual_only_down_mid(
        latents,
        torch.tensor([10]),
        torch.zeros(1, 4, 4),
        torch.zeros_like(latents),
    )
    sum(feature.sum() for feature in features).backward()
    assert latents.grad is not None
    assert torch.isfinite(latents.grad).all()


class _FakeGuidanceReward:
    reward_type = "sync_reward_v2"

    def forward_from_prepared_condition(self, *, noisy_latents, **kwargs):
        del kwargs
        reward = noisy_latents.float().mean(
            dim=tuple(range(1, noisy_latents.ndim))
        )
        curve = reward[:, None] + torch.linspace(
            -0.4, 0.4, 9, device=noisy_latents.device
        )[None]
        return {
            "reward": reward,
            "correlation_curve": curve,
            "valid_pair_count": torch.full_like(curve, 16),
        }


def test_guidance_requires_full_curve():
    pipeline = RewardGuidedFaceAnimatePipeline.__new__(
        RewardGuidedFaceAnimatePipeline
    )
    latents = torch.randn(1, 4, 2, 2, 2)
    guided, log = pipeline._apply_reward_guidance(
        latents=latents,
        reward_model=_FakeGuidanceReward(),
        reward_timestep=torch.tensor(20),
        reward_config=RewardGuidanceConfig(scale=0.001),
        do_classifier_free_guidance=False,
        face_emb=torch.zeros(1, 512),
        encoder_hidden_states=torch.zeros(1, 4, 768),
        mask_cond_fea=torch.zeros_like(latents),
        audio_embedding=torch.zeros(1, 2, 32, 768),
        pixel_values_full_mask=[],
        pixel_values_face_mask=[],
        pixel_values_lip_mask=[],
        motion_scale=[1.0, 1.0, 1.0],
        reward_audio_context=torch.zeros(1, 18, 32, 768),
        reward_audio_valid_mask=torch.ones(1, 18, dtype=torch.bool),
        reward_video_valid_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    assert guided.shape == latents.shape
    assert len(log["correlation_curve_before"]) == 9
    assert len(log["correlation_curve_after"]) == 9


def main():
    test_synthetic_offset_peak()
    test_boundary_context_masks()
    test_roi_containment()
    test_visual_encoder_bypasses_audio_modules()
    test_guidance_requires_full_curve()
    print("ok sync v2 structure tests")


if __name__ == "__main__":
    main()
