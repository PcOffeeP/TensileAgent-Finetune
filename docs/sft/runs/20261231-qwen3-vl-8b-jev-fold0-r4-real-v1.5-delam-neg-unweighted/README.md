# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v1.5 界面分离去屏蔽对照归档（等权负例组，2026-12-31）

**失效条件：** 当 Fold 0 流式数据集升级至 v2 补采版（`phase2-dataset-fold0-r4-intact-s8c20-reviewed-delam-neg`）并完成正式定案，或 `tensile-jev-4head/2` 四头契约与 Route B 配方变更时，本目录仅作历史消融对照记录保留。

---

## 1. 实验目标与数据边界

- **实验定位**：针对 [PR #46](https://github.com/PcOffeeP/TensileAgent-Finetune/pull/46)「舍弃非复材 `界面分离` 按材料屏蔽（`mask=0`）、改为可见非复材确定负样本（`label=0, mask=1`）」的**纯数据改动等权对照组**（GPU 0），与同批数据的 [分层加权组](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v1.5-delam-neg-weighted/README.md)（GPU 1）及原屏蔽基线 [v2](../20261230-qwen3-vl-8b-jev-fold0-r4-real-v2/README.md) 做单变量对比。
- **数据集**：基于 `phase1-dataset-fold0-r4-reviewed` 经 `script.streaming_data.migrate_delam_neg` 无损增量迁移生成 `phase1-dataset-fold0-r4-reviewed-v1.5-delam-neg`（保留全部人工审标与原始帧路径，仅将非复材可见样本 `aux_mask[1]` 从 `0` 翻转为 `1`）：
  - 训练集：`train_reviewed.jsonl`（**544 条**，翻转 365 条非复材可见样本，10 条全遮挡保持 `0`，169 条复材不变；SHA-256 `c3a9529e93d96cc64681af2333a2badff814423f676c759439a3fbc634c732fe`）
  - 验证集：`val_reviewed.jsonl`（**243 条**，翻转 128 条非复材可见样本，1 条全遮挡保持 `0`，114 条复材不变；SHA-256 `b26e573f3859ac2cda3229730681e8b722fe796cc101d06dbdca8bd229af03bb`）
- **运行环境与代码**：`cub20`（`CUDA_VISIBLE_DEVICES=0`，NVIDIA A40 46 GB），`TensileAgent-Finetune @ ff59857`（PR #46）。

---

## 2. 配方与运行摘要（[`train_meta.json`](train_meta.json)）

- **超参配置**：严格复刻 [v2 基线](../20261230-qwen3-vl-8b-jev-fold0-r4-real-v2/README.md)（`dtype=bfloat16`、`lora_lr=1e-4`、`head_lr=5e-4`、`lr_schedule=cosine`、`head_warmup_ratio=0.0`、`epochs=6`、`grad_accum_steps=2`、`max_grad_norm=1.0`、`weight_decay=0.01`、`seed=42`）。
- **界面分离权重**：`non_composite_delam_weight = 1.0`、`delam_pos_weight = 1.0`、`delam_scale_to_baseline = false`（等权中性）。
- **耗时与显存**：总耗时 **`4,727.87 s`**（78 min 48 s），`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,354.0 MiB`。

---

## 3. 三方同口径对照（无材料先验解码，0.5 阈值）

| 指标 | 原 v2 基线（屏蔽非复材，`best_ep=5`） | **本组：v1.5 等权负例**（`best_ep=4`） | v1.5 分层加权组（`best_ep=6`） |
| :--- | :---: | :---: | :---: |
| **非复材误报（越低越好）** | `3 / 128`（2.34%，3/16 源，全金属） | **`0 / 128`（0.0%，0/16 源）** | **`0 / 128`（0.0%，0/16 源）** |
| **复材内部 AUROC** | `0.7767` | **`0.9287`（+0.1520）** | `0.9052`（+0.1285） |
| **全域 AUROC** | `0.7514` | **`0.9471`** | `0.9146` |
| **复材内部 P / R / F1** | `0.571 / 0.348 / 0.432`（TP 8, FP 6, FN 15） | **`0.929 / 0.565 / 0.703`**（TP 13, FP 1, FN 10） | `1.000 / 0.435 / 0.606`（TP 10, FP 0, FN 13） |
| **全域 P / R / F1** | `0.471 / 0.348 / 0.400`（TP 8, FP 9, FN 15） | **`0.929 / 0.565 / 0.703`**（TP 13, FP 1, FN 10） | `1.000 / 0.435 / 0.606`（TP 10, FP 0, FN 13） |
| **4 个复材正源命中** | `0004`:0/7 `0009`:2/7 `0017`:6/6 `0020`:0/3（2/4 源） | `0004`:2/7 `0009`:5/7 `0017`:6/6 `0020`:0/3（**3/4 源**） | `0004`:4/7 `0009`:6/7 `0017`:0/6 `0020`:0/3（2/4 源） |
| **主头 `state` 宏 F1** | `0.5946` | `0.5675` | **`0.6168`** |
| **断后 `end_to_end` mode / site / joint** | `41.1% / 21.7% / 17.1%` | **`41.4% / 32.1% / 27.1%`** | `36.8% / 31.6% / 19.9%` |
| **Site 防塌缩门控** | `PASS` | `PASS` | `PASS` |

### 本组其余核心指标（`best_epoch = 4`，[`validation.json`](validation.json)）

- **`state`（3 类）**：准确率 `68.72%`，宏 F1 `0.5675`（`未断裂 0.7294` / `发生断裂 0.6730` / `无法判断 0.3000`），混淆矩阵 `[[93, 21, 2], [41, 71, 2], [5, 5, 3]]`。
- **`post_fracture.human_conditioned`**：`mode` `55.26%`、`site` `49.12%`、`joint` `36.84%`。
- **`pre_fracture`**：预警准确率 `81.25%`（91/112），脆性误预警 `0/14`（`0.0%`），成功提前预警 `7/10` 韧性源，平均提前量 `7.34 s`。
- **`视频异常`**：`P = 43.5% / R = 38.5% / F1 = 0.4082`，AUROC `0.7769`。

### 核心结论

1. 将非复材可见样本作为确定负样本后，**未出现“全域 AUROC 虚高、复材内部塌缩”**；相反，非复材金属误报由 `3/128` 降至 `0/128`，复材内部 AUROC 反升 `+0.1520`（`0.7767 → 0.9287`）、F1 升至 `0.7027`。
2. 在 544 条基础集（有效正负比 `1:16`）下，等权组在 `界面分离` 判别力、命中正源数（3/4）与断后端到端 `joint`（`27.1%`）上均优于分层加权组；仅在 `state` 宏 F1 上低于加权组（`0.5675 vs 0.6168`）。

---

## 4. 归档清单与 SHA-256

远端大权重留集群：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v1.5-delam-neg-unweighted/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `61b53382082ad3ef2a2006fdf6c85c00492fed9a8220b0a7727684dfa57fe46a` | 是 |
| [`train_meta.json`](train_meta.json) | `79545a6bb85f0909fef41486551ab3fa9e6016469f5ae512a4b983c53a649345` | 是 |
| [`validation.json`](validation.json) | `da56c33e7eeb5770cb6bcd91667929fef484397e499a59a02736f54d008cfdda` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `d039df4e0d0229ee5ccb5695fa33ba3e918a7ce5570947f1eaf9c1f784180dc1` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `b2c102bd563db22f254b07b95f6ba884d64979caba58471e1c6c0f3fa8923fbb` | 是 |
