"""Training utilities for HALLO2 latent reward training."""

from .identity_reward_v21_criterion import IdentityRewardV21Criterion, IdentityRewardV21CriterionConfig
from .pairwise_criterion import PairwiseRewardCriterion, PairwiseRewardCriterionConfig
from .sync_reward_v1_criterion import SyncRewardV1Criterion, SyncRewardV1CriterionConfig

__all__ = [
    "IdentityRewardV21Criterion",
    "IdentityRewardV21CriterionConfig",
    "PairwiseRewardCriterion",
    "PairwiseRewardCriterionConfig",
    "SyncRewardV1Criterion",
    "SyncRewardV1CriterionConfig",
]
