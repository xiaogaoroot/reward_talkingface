"""Training utilities for HALLO2 latent reward training."""

from .gradient_aligned_pairwise_criterion import (
    GradientAlignedPairwiseRewardCriterion,
    GradientAlignedPairwiseRewardCriterionConfig,
)
from .generated_latent_rank_criterion import (
    GeneratedLatentRankCriterion,
    GeneratedLatentRankCriterionConfig,
)
from .identity_reward_v21_criterion import IdentityRewardV21Criterion, IdentityRewardV21CriterionConfig
from .pairwise_criterion import PairwiseRewardCriterion, PairwiseRewardCriterionConfig
from .sync_reward_v1_criterion import SyncRewardV1Criterion, SyncRewardV1CriterionConfig
from .sync_reward_v2_criterion import SyncRewardV2Criterion, SyncRewardV2CriterionConfig

__all__ = [
    "GradientAlignedPairwiseRewardCriterion",
    "GradientAlignedPairwiseRewardCriterionConfig",
    "GeneratedLatentRankCriterion",
    "GeneratedLatentRankCriterionConfig",
    "IdentityRewardV21Criterion",
    "IdentityRewardV21CriterionConfig",
    "PairwiseRewardCriterion",
    "PairwiseRewardCriterionConfig",
    "SyncRewardV1Criterion",
    "SyncRewardV1CriterionConfig",
    "SyncRewardV2Criterion",
    "SyncRewardV2CriterionConfig",
]
