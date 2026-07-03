# HALLO2 LRM Reward

Reward-model experiments for HALLO2 inference guidance.

This repository is intentionally kept separate from the upstream `hallo2/`
tree. It contains reward datasets, reward models, training objectives,
reward-guided inference wrappers, and evaluation scripts.

## Expected Layout

Run commands from the parent workspace that contains both this repository and
the upstream HALLO2 checkout:

```text
gbs/
  hallo2/
  hallo2_lrm_reward/
  envs/hallo2/
```

The default configs expect the HALLO2 project at `hallo2/` and the main HDTF
manifest at:

```text
hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl
```

## Environment

Use the HALLO2 environment:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python
```

## Smoke Checks

Identity/candidate reward:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/smoke_dataset.py --config hallo2_lrm_reward/configs/hdtf_identity_reward_v2_1.yaml
```

Sync reward v1:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/smoke_dataset.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v1.yaml
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/smoke_model_forward.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v1.yaml
```

Sync reward v2:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/test_sync_v2.py
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/smoke_dataset.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v2.yaml
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/smoke_model_forward.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v2.yaml
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/smoke_model_forward.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v2.yaml --real
```

Sync v2 extracts visual features without HALLO2 audio modules and correlates
one 16-frame visual sequence against a 32-frame audio context.

## Training

Identity reward v2.1:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/training/train_reward.py --config hallo2_lrm_reward/configs/hdtf_identity_reward_v2_1.yaml
```

Sync reward v1:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/training/train_reward.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v1.yaml
```

Sync reward v2:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/training/train_reward.py --config hallo2_lrm_reward/configs/hdtf_sync_reward_v2.yaml
```

## Evaluation Models

Downloaded evaluation weights are not tracked in git. Recreate them with:

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python hallo2_lrm_reward/scripts/download_eval_models.py
```

## Git Policy

Tracked files should be source code, configs, and lightweight documentation.
Training outputs, generated media, checkpoints, caches, and downloaded
evaluation weights are ignored.
