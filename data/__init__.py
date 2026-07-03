"""Datasets for HALLO2 latent reward training."""

from .hdtf_candidate_dataset import (
    HDTFIdentityCandidateDataset,
    HDTFIdentityCandidateDatasetConfig,
    canonical_identity_alias,
)
from .hdtf_pair_dataset import HDTFIdentityPairDataset, HDTFIdentityPairDatasetConfig
from .hdtf_sync_dataset import HDTFSyncPairDataset, HDTFSyncPairDatasetConfig
from .hdtf_sync_v2_dataset import HDTFSyncV2Dataset, HDTFSyncV2DatasetConfig
from .generated_latent_dataset import GeneratedLatentRankDataset, GeneratedLatentRankDatasetConfig

__all__ = [
    "GeneratedLatentRankDataset",
    "GeneratedLatentRankDatasetConfig",
    "HDTFIdentityCandidateDataset",
    "HDTFIdentityCandidateDatasetConfig",
    "HDTFIdentityPairDataset",
    "HDTFIdentityPairDatasetConfig",
    "HDTFSyncPairDataset",
    "HDTFSyncPairDatasetConfig",
    "HDTFSyncV2Dataset",
    "HDTFSyncV2DatasetConfig",
    "canonical_identity_alias",
]
