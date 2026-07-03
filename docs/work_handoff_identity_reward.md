# HALLO2 Identity Reward 工作对接文档

本文档用于把当前 HALLO2 identity reward 方向的项目状态、设计脉络、实验结果和后续 v3 思路交接给新的会话或工程师。重点不是复述代码目录，而是说明我们为什么这样做、每个版本解决了什么问题、又暴露了什么问题。

## 1. 项目边界和总体方向

当前项目有两个核心目录：

- `hallo2/`：原生 HALLO2 代码和数据目录。我们把它当作 frozen upstream 使用，原则上不修改 `hallo2/hallo/`、`hallo2/scripts/`、`hallo2/configs/`。
- `hallo2_lrm_reward/`：所有 reward 相关代码都放在这里，包括数据集、reward model、训练脚本、reward-guided inference、生成评测、身份聚类和实验输出。

当前 identity reward 的目标是：在 HALLO2 生成过程中，用一个额外的身份 reward 对 latent 做低噪声阶段的 gradient guidance，从而提升生成视频和 reference image 的身份一致性。

整体推理形式是：

```text
HALLO2 normal denoising step:
  latents_t -> noise_pred -> scheduler.step() -> latents_{t-1}

Reward guidance:
  score = R(latents_{t-1}, reward_timestep, condition)
  latents_{t-1} += scale * normalized_grad(score, latents_{t-1})
```

第一版接入采用低噪声 reward-gradient guidance，不做 candidate rerank。默认只在 `reward_timestep <= 200` 的阶段启用，和 reward 训练 timestep 范围一致。

## 2. 数据和身份定义

主数据来自：

```text
hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl
```

这个 manifest 对应约 `14870` 个 processed video clips。训练和评测使用的是 clip 级数据，而不是 raw video 级数据。每个样本主要包含：

- processed video clip frames，用于在线 VAE encode 得到 `z0`；
- reference image / reference face 信息；
- precomputed InsightFace / ArcFace face embedding，通常是 `[512]`；
- audio embedding，如 `vocals_emb_base_all`；
- HALLO2 所需的 mask，包括 full/face/lip mask；
- clip id、raw identity、路径等 metadata。

当前 identity reward 训练没有显式输入 pose 或 `video_pose` 字段。HALLO2 原生推理会使用自己的 reference/audio/mask 条件流，但我们没有额外设计一个 pose 条件。

### 2.1 WDA/WRA 身份

WDA/WRA 的文件名中带有名字，因此可以通过文件名 stem 做 alias 归一：

- 去掉 `WDA_` / `WRA_` 等数据源前缀；
- 去掉末尾编号，例如 `JohnBoehner0/1`；
- 小写化做 canonical key；
- 少量手工 alias，例如 `WhipJimClyburn -> JamesClyburn`。

这类数据的主要问题是同一人可能有多个后缀或别名，但整体可以靠文件名获得较可靠的身份分组。

### 2.2 RD 身份

RD 数据最大的问题是文件名主要是数字编号，例如 `RD_Radio1`、`RD_Radio34`，这些编号并不等价于真实人物身份。同一个真实身份可能出现在多个 `RD_RadioXX` 中，同一个 `RD_RadioXX` 也可能包含多个真实身份。

因此我们做了 RD clip embedding 聚类，输出在：

```text
hallo2_lrm_reward/outputs/identity_mining/rd_identity_clusters_v1.json
hallo2_lrm_reward/outputs/identity_mining/rd_identity_clusters_v1_summary.tsv
hallo2_lrm_reward/outputs/identity_mining/rd_identity_clusters_v1_clips.tsv
hallo2_lrm_reward/outputs/identity_mining/rd_identity_clusters_v1_quarantine.tsv
```

当前 RD 聚类结果：

- RD clips：`1073`
- raw RD identities：`55`
- effective RD identities：`39`
- quarantine effective-ID pairs：`6`

例子：

```text
RDID_0001: 115 clips, from RD_Radio10 / RD_Radio3 / RD_Radio41 / RD_Radio51
RDID_0008: 97 clips, from RD_Radio17 / RD_Radio23 / RD_Radio27 / RD_Radio48 / RD_Radio7
RDID_0010: 75 clips, from RD_Radio19 / RD_Radio36 / RD_Radio37
```

quarantine pair 表示 embedding centroid 很接近，但不确定是否同人。这些 pair 不自动合并为正样本，也不作为负样本，避免 false negative 污染训练。

## 3. 代码结构

`hallo2_lrm_reward/` 当前主要模块如下：

```text
hallo2_lrm_reward/
  configs/       reward 训练、推理和评测配置
  data/          pair dataset、candidate dataset、sync dataset
  models/        identity reward model、sync reward model
  training/      loss 和 train_reward.py
  inference/     reward-guided HALLO2 推理入口和 batch runner
  evaluation/    ID-Sim、LSE、FID、FVD、frame-diff、reward diag
  scripts/       smoke/eval/download/build identity mining 等脚本
  outputs/       实验输出、checkpoint、生成结果、评测结果
```

运行 Python 时使用：

```bash
/root/shared-nvme/gbs/envs/hallo2/bin/python
```

重要代码路径：

- identity pair dataset：`hallo2_lrm_reward/data/hdtf_pair_dataset.py`
- v2.1 candidate dataset：`hallo2_lrm_reward/data/hdtf_candidate_dataset.py`
- identity reward model：`hallo2_lrm_reward/models/hallo2_lrm_reward_model.py`
- v1 pairwise loss：`hallo2_lrm_reward/training/pairwise_criterion.py`
- v2.1 loss：`hallo2_lrm_reward/training/identity_reward_v21_criterion.py`
- 统一训练入口：`hallo2_lrm_reward/training/train_reward.py`
- reward-guided inference：`hallo2_lrm_reward/inference/reward_guided_pipeline.py`
- batch 生成：`hallo2_lrm_reward/inference/batch_reward_guided_hdtf.py`
- 生成评测入口：`hallo2_lrm_reward/scripts/eval_guided_generation.py`
- RD 聚类脚本：`hallo2_lrm_reward/scripts/build_rd_identity_clusters.py`

## 4. Identity Reward v1

### 4.1 设计目标

v1 的目标是先验证一件事：HALLO2 denoising latent 上是否能训练出一个 identity reward，并在推理时通过梯度引导小幅提升身份相似度。

reward 形式：

```text
R(zt, t, ref_condition, audio_condition)
  = exp(logit_scale) * cosine(video_feature, ref_feature)
```

其中：

- `zt`：由真实 video clip 在线 VAE encode 得到 `z0` 后加噪；
- `t`：训练 timestep，默认 `[1, 200]`；
- `video_feature`：HALLO2 denoising UNet down/mid features，经 projection head 映射后 normalize；
- `ref_feature`：InsightFace/HALLO2 face embedding `[512]`，经 ref projection head 映射后 normalize；
- `logit_scale`：可训练缩放。

v1 的 video branch 使用 HALLO2 原生条件，包括：

- reference image / face embedding；
- audio tensor；
- full/face/lip masks；
- reference attention 相关条件。

### 4.2 训练样本和 loss

v1 使用 pairwise 训练：

```text
score_pos = R(zt_pos, t, same_ref, same_audio, same_masks)
score_neg = R(zt_neg, t, same_ref, same_audio, same_masks)

loss = -log sigmoid(score_pos - score_neg)
```

正样本是和 ref 同 identity 的 clip，负样本是 random different identity。正负样本共享同一套 ref/audio/mask condition。

默认配置：

```text
hallo2_lrm_reward/configs/hdtf_identity_reward_v1_heldout.yaml
```

训练输出：

```text
hallo2_lrm_reward/outputs/hdtf_identity_reward_v1_heldout/final
```

### 4.3 离线验证结果

held-out val 上：

```text
dataset_size: 1578
num_samples: 200
pair_accuracy: 0.995
loss: 0.00715
margin_mean: 17.599
score_pos_mean: 8.796
score_neg_mean: -8.803
```

`zt_pos == zt_neg` sanity check：

```text
zt_equal_margin_mean: 0.0
zt_equal_abs_margin_max: 0.0
zt_equal_loss: 0.6931
```

这个检查说明同一个 `zt` 不会因为 pos/neg label 位置不同产生虚假 margin。

### 4.4 生成实验结果

100 clips baseline vs reward scale `0.01`：

```text
output: hallo2_lrm_reward/outputs/hdtf_100clips_reward_guidance/
eval:   hallo2_lrm_reward/outputs/hdtf_100clips_reward_guidance/evaluation_all_metrics/summary.json
```

关键结果：

```text
ID-Sim(ref, gen): 0.91782 -> 0.91933, delta +0.00151
FID GT-vs-gen:   65.9786 -> 65.0967, delta -0.8819
FVD GT-vs-gen:   842.3677 -> 830.7574, delta -11.6103
reward gain:     +0.4437
grad RMS:        0.000202
delta RMS:       0.0100
reward steps:    54
```

scale sweep：

```text
scale 0.02:
  ID-Sim delta: -0.00253
  FID delta:    -1.5492
  FVD delta:    -18.8820
  frame-diff worsened

scale 0.03:
  ID-Sim delta: -0.01084
  FID delta:    -1.6197
  FVD delta:    -13.4651
  frame-diff worsened
```

### 4.5 v1 结论

v1 的优点：

- 训练简单，离线 pairwise 指标非常强；
- 小 scale `0.01` 能稳定带来很小但可测的 ID-Sim 提升；
- reward guidance 机制本身可用，score 确实会上升。

v1 的问题：

- loss 本质是粗粒度 same/different identity 二分类；
- reward 不一定有精细身份打分能力；
- video branch 看到了 ref/face/audio 条件，存在 condition shortcut 风险；
- scale 稍大后身份和动态都会退化，说明 reward gradient 不够可靠，不能当成强优化目标。

## 5. Identity Reward v2.1

### 5.1 原始设计意图

v2.1 的目标是把 v1 的粗粒度二分类改成更细粒度的 candidate ranking，让 reward 学习“哪个 candidate 更像 ref”，而不只是判断 same/different identity。

计划中的训练样本是 candidate set：

```text
ref_clip
positive clips: same real identity / same alias group
semihard negatives: filtered nearest different identities
random negatives: filtered random different identities
```

计划中的 loss：

```text
L = L_listwise + L_pair_soft + L_teacher_reg + L_noise_consistency
```

设计点包括：

- teacher score 使用 InsightFace/ArcFace cosine；
- semihard negative mining；
- alias / false-negative filtering；
- quarantine high-similarity identity pairs；
- 同一个 `z0` 不同 noise 下的 reward consistency。

### 5.2 实际运行版本

实际用于主要对比的版本是：

```text
hallo2_lrm_reward/configs/hdtf_identity_reward_v2_1_raw_v1data.yaml
```

它和完整 v2.1 计划有几个重要差异：

- 使用原始 v1 数据划分；
- `use_alias_stem_filter: false`；
- `quarantine_high_similarity_pairs: false`；
- candidate set 是轻量版：`1 positive + 3 semihard negatives + 1 random negative`；
- `noise_consistency_weight: 0.0`，也就是实际没有训练 noise consistency；
- 从 v1 heldout checkpoint 初始化：

```text
init_checkpoint_path: hallo2_lrm_reward/outputs/hdtf_identity_reward_v1_heldout/final
```

实际 loss：

```text
L = L_listwise + 0.5 * L_pair_soft + 0.2 * L_teacher_reg
```

其中：

- `L_listwise`：让 reward 在 candidate set 上排序接近 teacher；
- `L_pair_soft`：根据 teacher gap 构造 pairwise preference；
- `L_teacher_reg`：约束 reward score 与 teacher identity cosine 相关；
- `L_noise_consistency`：设计存在，但这个实验实际权重为 0。

### 5.3 离线验证结果

full val `1578` samples：

```text
output: hallo2_lrm_reward/outputs/hdtf_identity_reward_v2_1_raw_v1data/eval_val_full.json

candidate_top1_positive: 0.98669
filtered_pair_accuracy:  0.81469
reward_teacher_spearman: 0.52174
loss:                    0.23466
score_positive_mean:     4.36356
score_negative_mean:     3.68990
teacher_top1_positive:   0.97022
timestep_mean:           57.60
noise_consistency_abs:   0.0
```

从离线 ranking 看，v2.1 是“学到了东西”的：top1 positive 很高，reward 和 teacher cosine 有中等正相关。

### 5.4 生成实验结果

100 clips baseline vs v2.1 raw scale `0.01`：

```text
output: hallo2_lrm_reward/outputs/hdtf_100clips_reward_guidance_v2_1_raw_v1data_scale001/
eval:   hallo2_lrm_reward/outputs/hdtf_100clips_reward_guidance_v2_1_raw_v1data_scale001/evaluation/summary.json
```

关键结果：

```text
ID-Sim(ref, gen): 0.91778 -> 0.91668, delta -0.00110
FID GT-vs-gen:   65.9786 -> 66.3323, delta +0.3537
FVD GT-vs-gen:   842.3677 -> 850.7027, delta +8.3350
frame_diff_l1:   +0.0000889
reward gain:     +0.1201
grad RMS:        0.0000547
delta RMS:       0.0100
reward steps:    54
```

### 5.5 v2.1 失败原因

v2.1 的离线指标不差，但生成指标下降，核心原因是：reward value / ranking accuracy 不等于 reward gradient quality。

具体问题：

1. **目标和推理优化需求不一致**
   - 训练在真实视频加噪 latent 上做 ranking；
   - 推理时是在生成 latent 上做局部梯度上升；
   - ranking score 对了，不代表局部梯度方向能把生成视频身份往 ref 拉近。

2. **video branch 仍然看到了 ref/face/audio 条件**
   - 这可能让模型部分依赖 condition，而不是只从 `zt` 中识别身份；
   - reward score 在训练里可以表现好，但梯度对 `zt` 的有效身份修正能力不足。

3. **v2.1 梯度明显更弱**
   - v1 scale 0.01 的 grad RMS 约 `0.000202`；
   - v2.1 scale 0.01 的 grad RMS 约 `0.0000547`；
   - 推理里使用 RMS normalize 后，弱而 noisy 的梯度会被放大到同样 delta RMS，容易扰动生成质量。

4. **实际训练没有使用 noise consistency**
   - v2.1 计划里有不同 noise 下的一致性；
   - 主要实验里权重为 0，因此没有约束 reward 对 noise realization 的稳定性。

5. **timestep 分布可能不完全匹配推理**
   - v2.1 训练偏向低噪声 `[1, 80]`；
   - 推理 guidance 实际覆盖类似 `[199,174,149,124,99,74,49,24,1]` 的低噪声后段步；
   - 训练和实际梯度使用点存在分布差。

## 6. 推理接入

reward-guided inference 的关键代码在：

```text
hallo2_lrm_reward/inference/reward_guided_pipeline.py
hallo2_lrm_reward/inference/reward_guided_inference_long.py
hallo2_lrm_reward/inference/batch_reward_guided_hdtf.py
```

设计原则：

- 不修改原生 `hallo2/`；
- 推理时复用 HALLO2 已加载的 VAE / UNet / face / audio 模块；
- reward 只额外加载 projection heads 和 `logit_scale`，避免重复加载 UNet 导致 24GB GPU OOM；
- denoising loop 保持原始 `noise_pred -> scheduler.step()`；
- 每步 scheduler 更新后，对当前 latent 做一次 reward-gradient update；
- 使用 RMS normalize，并用 `reward_guidance_max_delta_rms` 限制单步改变量。

典型 CLI 参数：

```text
--reward_checkpoint
--reward_guidance_scale
--reward_guidance_start_t
--reward_guidance_end_t
--reward_guidance_every_n
--reward_guidance_max_delta_rms
--disable_reward_guidance
```

默认 scale 最开始用 `0.01`。从实验看，identity reward v1 下 `0.01` 是比较安全的，`0.02/0.03` 会导致身份和动态退化。

## 7. 评测体系

生成评测入口：

```text
hallo2_lrm_reward/scripts/eval_guided_generation.py
```

评测模块：

```text
hallo2_lrm_reward/evaluation/identity.py
hallo2_lrm_reward/evaluation/sync_lse.py
hallo2_lrm_reward/evaluation/frechet.py
hallo2_lrm_reward/evaluation/temporal.py
hallo2_lrm_reward/evaluation/reward_diag.py
```

外部评测模型下载脚本：

```text
hallo2_lrm_reward/scripts/download_eval_models.py
```

已准备的指标：

- `ID-Sim(ref, gen)`：用 InsightFace 提取 ref 和生成视频采样帧 embedding，计算 cosine；
- `LSE-C / LSE-D`：SyncNet lip-sync 指标，后续同步 reward 会重点处理，目前 identity reward 讨论中先不作为主指标；
- `FID`：GT 视频采样帧 vs generated 视频采样帧的 Inception feature Frechet distance；
- `FVD`：GT clips vs generated clips 的 I3D feature Frechet distance；
- `frame-difference consistency`：生成视频帧差分和 GT 帧差分的 L1/MSE；
- `Reward 机制诊断`：score before/after、reward gain、grad RMS、delta RMS、reward steps。

需要注意：FID/FVD 是分布级指标，不是单样本身份指标。FID/FVD 变好只说明整体生成分布更接近 GT，不保证每个样本更像自己的 ref identity。ID-Sim 才是当前 identity reward 的主指标。

## 8. 当前关键实验结论

### 8.1 v1 小 scale 有稳定但很小的身份提升

v1 scale `0.01`：

```text
ID-Sim delta: +0.00151
FID delta:    -0.8819
FVD delta:    -11.6103
reward gain:  +0.4437
```

这是目前 identity reward 方向最正向的生成结果，但提升幅度非常小。

### 8.2 增大 scale 不是解决方案

v1 scale `0.02/0.03` 虽然 FID/FVD 仍可能变好，但 ID-Sim 下降，frame-diff 变差。说明 reward 梯度不是干净的身份方向，scale 变大后会牺牲局部身份和动态稳定性。

### 8.3 v2.1 证明了“离线 reward 好”不够

v2.1 full val：

```text
candidate_top1_positive: 0.9867
reward_teacher_spearman: 0.5217
```

但生成：

```text
ID-Sim delta: -0.00110
FID delta:    +0.3537
FVD delta:    +8.3350
```

因此下一版不能只看 held-out ranking 或 pair accuracy，必须加入 gradient-level 诊断。

### 8.4 数据身份清洗有必要，但不是当前唯一瓶颈

RD 聚类能减少 false negative，尤其解决 RD 文件名不代表真实身份的问题。但 v2.1 在生成阶段失败的主要瓶颈更像是训练目标和推理梯度不对齐，而不只是 alias 策略。

## 9. 下一版 Identity Reward v3 方向

用户提出的新方向是参考 ReAlign 类似的 contrastive loss + reconstruction loss 思路，并修改结构：video branch 只输入 `zt`，去掉 `face_emb` 和 audio。

### 9.1 核心动机

v1/v2.1 最大的结构隐患是 video branch 在打分时看到了 ref/face/audio/mask 条件。这样训练时 score 可能利用 condition shortcut，而不是迫使 `zt` 分支提取自身身份信息。

v3 应该把 reward 拆成更清晰的形式：

```text
video_identity_feature = VideoIdentityEncoder(zt, t)
ref_identity_feature   = RefIdentityEncoder(ref_image or face_emb)

R(zt, t, ref) = cosine(video_identity_feature, ref_identity_feature)
```

其中 video branch 不再输入：

- `ref_image`
- `face_emb`
- `audio_tensor`
- HALLO2 masks
- reference attention bank

HALLO2 正常生成仍然使用 ref/audio/mask。只是 reward 的 video branch 不看这些条件，避免 reward 学到捷径。

### 9.2 Identity embedding bank + InfoNCE

先为数据集中所有 effective identity 建一个 embedding bank：

```text
identity_centroid[y] = normalize(mean(face_emb clips in identity y))
```

identity 分组应使用：

- WDA/WRA filename alias normalization；
- RD clustering result；
- quarantine mask，避免 false negatives 进入负样本分母。

训练时：

```text
video -> VAE encode -> z0
zt = q_sample(z0, t, noise)
q = normalize(VideoIdentityEncoder(zt, t))

logits = q @ identity_centroid.T / temperature
L_InfoNCE = CrossEntropy(masked_logits, identity_index)
```

这里的正类是该 clip 的 effective identity，负类是全局 identity bank 中其他有效身份。quarantine pair 从 denominator 中 mask 掉。

### 9.3 Reconstruction loss

除了让 `zt` 表征能检索正确身份，还要求它能重建 clean clip 的 identity embedding：

```text
h = VideoIdentityEncoder hidden feature
e_hat = normalize(IdentityDecoder(h))
e_target = normalize(face_emb of clean clip)

L_rec = 1 - cosine(e_hat, e_target)
```

可选加一个小权重 SmoothL1：

```text
L_rec = (1 - cosine(e_hat, e_target)) + 0.1 * SmoothL1(e_hat, e_target)
```

总 loss 建议第一版：

```text
L = 1.0 * L_InfoNCE + 0.5 * L_rec
```

### 9.4 timestep 采样

v3 训练 timestep 应更贴近实际 guidance timestep。建议不要再只用连续 `[1, 200]` 加低噪声 bias，而是优先覆盖推理中真实使用的点：

```text
[199, 174, 149, 124, 99, 74, 49, 24, 1]
```

如果需要增强泛化，可以在这些点附近做小范围 jitter，但第一版先保持简单。

### 9.5 v3 必须加入的验证

v3 不能只看 InfoNCE accuracy。必须同时验证：

1. **Identity retrieval**
   - train / val top1、top5；
   - per-timestep retrieval；
   - held-out identity split。

2. **Reconstruction quality**
   - `cos(e_hat, e_target)`；
   - 不同 timestep 下的 reconstruction cosine。

3. **Gradient alignment**
   - 对同一个 generated/noised latent，比较：

```text
zt_plus  = zt + eps * normalize(grad R)
zt_minus = zt - eps * normalize(grad R)
```

   - 经过可用的预测/解码路径后，用外部 ArcFace 检查：

```text
ID-Sim(ref, zt_plus decoded) > ID-Sim(ref, zt decoded) > ID-Sim(ref, zt_minus decoded)
```

   - 这个检查比离线 ranking 更接近推理真实需求。

4. **生成小规模 smoke**
   - scale `0 / 0.005 / 0.01`；
   - 主看 ID-Sim；
   - 辅助看 FID/FVD/frame-diff；
   - reward gain 只作为机制诊断，不作为质量指标。

## 10. 同步 reward 相关状态

项目中已经有同步 reward 的初步代码和配置：

```text
hallo2_lrm_reward/configs/hdtf_sync_reward_v1.yaml
hallo2_lrm_reward/configs/hdtf_sync_reward_v2.yaml
hallo2_lrm_reward/data/hdtf_sync_dataset.py
hallo2_lrm_reward/data/hdtf_sync_v2_dataset.py
hallo2_lrm_reward/models/hallo2_sync_reward_model.py
hallo2_lrm_reward/models/hallo2_sync_reward_v2_model.py
hallo2_lrm_reward/training/sync_reward_v1_criterion.py
hallo2_lrm_reward/training/sync_reward_v2_criterion.py
```

同步方向和 identity reward 的目标不同。identity reward 主要优化 ref identity similarity；LSE-C/LSE-D 暂时先作为观察指标，后续同步 reward 会单独处理。

对新会话的建议：如果要实现 lip-sync reward，不要直接复用 identity reward 的结论。可以复用工程骨架、评测脚本、低噪声 guidance 接口，但训练目标、输入区域和验证指标要围绕 mouth/audio alignment 重新设计。

## 11. 新会话继续工作的建议顺序

如果继续 identity reward，建议按下面顺序：

1. 实现 v3 dataset：输出 `zt` 所需 video、clip face embedding、effective identity index、valid identity mask，不再输出 ref/audio/mask 给 video branch。
2. 实现 v3 model：`VideoIdentityEncoder(zt,t)` + contrastive projection + identity reconstruction decoder。
3. 实现 identity bank：基于 WDA/WRA alias + RD clustering + quarantine mask。
4. 先做 offline retrieval/reconstruction eval。
5. 再做 gradient alignment eval。
6. 最后才接入 100 clip generation scale sweep。

如果继续同步 reward，建议新会话先阅读：

```text
hallo2_lrm_reward/configs/hdtf_sync_reward_v2.yaml
hallo2_lrm_reward/data/hdtf_sync_v2_dataset.py
hallo2_lrm_reward/models/hallo2_sync_reward_v2_model.py
hallo2_lrm_reward/training/sync_reward_v2_criterion.py
```

然后明确 lip-sync reward 是做 offset classification、audio-visual contrastive，还是直接对 SyncNet-like score 做蒸馏。

## 12. 当前最重要的经验教训

1. `pair_accuracy`、`candidate_top1_positive`、`Spearman` 只能说明 reward value 有用，不能说明 reward gradient 能用于推理。
2. reward 用于 generation guidance 时，必须验证局部梯度方向，而不是只验证排序。
3. FID/FVD 改善不能替代 ID-Sim 改善，因为它们是 distribution-level 指标。
4. video branch 如果能看到 ref/audio/condition，模型可能学到 shortcut；下一版应让 video branch 只从 `zt,t` 提取身份。
5. RD 数据不能靠文件名当身份，必须使用 embedding clustering 或等价的身份重划分。
6. scale 变大不一定更好。当前 v1 的 `0.01` 是小幅正向，`0.02/0.03` 已经出现身份和动态退化。
7. 后续任何新 reward 都应同时报告：离线指标、gradient 诊断、100 clip 生成指标，三者缺一不可。

