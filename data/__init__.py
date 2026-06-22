"""Datasets for HALLO2 latent reward training."""

from .hdtf_candidate_dataset import (
    HDTFIdentityCandidateDataset,
    HDTFIdentityCandidateDatasetConfig,
    canonical_identity_alias,
)
from .hdtf_pair_dataset import HDTFIdentityPairDataset, HDTFIdentityPairDatasetConfig
from .hdtf_sync_dataset import HDTFSyncPairDataset, HDTFSyncPairDatasetConfig

__all__ = [
    "HDTFIdentityCandidateDataset",
    "HDTFIdentityCandidateDatasetConfig",
    "HDTFIdentityPairDataset",
    "HDTFIdentityPairDatasetConfig",
    "HDTFSyncPairDataset",
    "HDTFSyncPairDatasetConfig",
    "canonical_identity_alias",
]
