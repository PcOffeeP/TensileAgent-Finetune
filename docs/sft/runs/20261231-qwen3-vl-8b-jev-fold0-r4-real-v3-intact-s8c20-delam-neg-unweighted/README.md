# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v3（补采未断裂 + 界面分离去屏蔽）归档：等权负例组（2026-12-31）

**失效条件：** 当 v3.1（加入 `视频异常` 正例加权）或后续三折正式模型完成定案并取代本轮对照组时，本目录仅作历史实验记录保留。

---

## 1. 实验目标与数据边界

- **实验定位**：在补采 `+399` 条长视频未断裂样本（`intact-s8c20`）且舍弃非复材 `界面分离` 屏蔽后的 **v3 双卡对照等权组**（GPU 0），验证在有效正负比拉大至 `1:28.9` 时裸用等权 BCE 的行为，与同数据 [v3 分层加权组](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3-intact-s8c20-delam-neg-weighted/README.md)（GPU 1）、[v1.5 等权组](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v1.5-delam-neg-unweighted/README.md) 及原 [v2 基线](../20261230-qwen3-vl-8b-jev-fold0-r4-real-v2/README.md) 对照。
- **数据集**：`phase2-dataset-fold0-r4-intact-s8c20-reviewed-delam-neg`（基于 1,186/1,186 全审 `review_decisions.json` 导出后经 `migrate_delam_neg.py` 无损迁移）：
  - 训练集：`train_reviewed.jsonl`（**943 条**，`delam_valid = 926`，31 正 [6 源] : 402 复材负 + 493 非复材负 = `1:28.9`；SHA-256 `a400f52192d45b5e91995c6b5437de12750387ba376d2c133ebda65111330738`）
  - 验证集：`val_reviewed.jsonl`（**243 条**，`delam_valid = 240`，23 正 [4 源] : 89 复材负 + 128 非复材负 = `1:9.4`；SHA-256 `67195dac95159fdbe49ebb1727e92918b4e7176a605df69e077fb8e12a3fb2d2`）
- **运行环境与代码**：`cub20`（`CUDA_VISIBLE_DEVICES=0`，NVIDIA A40 46 GB），`TensileAgent-Finetune @ 3ba2ad2`（合入 PR #46）。

---

## 2. 配方与运行摘要（[`train_meta.json`](train_meta.json)）

- **超参配置**：沿用基线配方（`dtype=bfloat16`、`lora_lr=1e-4`、`head_lr=5e-4`、`lr_schedule=cosine`、`head_warmup_ratio=0.0`、`epochs=6`、`grad_accum_steps=2`、`max_grad_norm=1.0`、`weight_decay=0.01`、`seed=42`）。
- **辅助头权重**：`non_composite_delam_weight = 1.0`、`delam_pos_weight = 1.0`、`delam_scale_to_baseline = false`。
- **耗时与显存**：总耗时 **`6,941.36 s`**（115 min 41 s），`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,824.0 MiB`。

---

## 3. 核心指标（`best_epoch = 6`，[`validation.json`](validation.json)）

> 完整四方离线对照表与 4,730 拍在线回放剖析见同批 [v3 分层加权组 README](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3-intact-s8c20-delam-neg-weighted/README.md) 与 [`online-replay-analysis.md`](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3-intact-s8c20-delam-neg-weighted/online-replay-analysis.md)。

- **`state`（3 类）**：准确率 `69.14%`，宏 F1 `0.5743`（`未断裂 0.7452` / `发生断裂 0.6701` / `无法判断 0.3077`），混淆矩阵 `[[98, 14, 4], [43, 66, 5], [6, 3, 4]]`（未断裂误报 `14/116 = 12.1%`，断裂召回 `66/114 = 57.9%`），`site_gate_passed = True`。
- **`post_fracture`**：`human_conditioned` `mode 50.0% / site 49.1% / joint 33.3%`；`end_to_end` `mode 37.4% / site 35.1% / joint 25.2%`。
- **`pre_fracture`**：预警准确率 `80.36%`（90/112），脆性误预警 `0/14`（`0.0%`），命中 `6/10` 韧性源，平均提前量 `4.29 s`。
- **`视频异常`**：`P = 71.4% / R = 19.2% / F1 = 0.3030`，AUROC `0.7219`。
- **`界面分离`（无材料先验，0.5 阈值）**：
  - 复材内部：`n = 112`（4 正源），`tp = 4, fp = 0, fn = 19`，`P = 100.0% / R = 17.4% / F1 = 0.2963`（正负比 `1:28.9` 下发生明显召回塌缩），AUROC `0.9209`（正源命中：`0004` 1/7、`0009` 1/7、`0017` 2/6、`0020` 0/3）；
  - 非复材安全线：`0 / 128`（`0.0%`，`0 / 16` 源）；
  - 全域端到端：`n = 240`，`P = 100.0% / R = 17.4% / F1 = 0.2963`，AUROC `0.9082`。

---

## 4. 归档清单与 SHA-256

远端大权重留集群：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v2-intact-s8c20-delam-neg-unweighted/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `00c215119f2336a61bc05eef478d0bfb435ab609abd30c723a1404506a37a67a` | 是 |
| [`train_meta.json`](train_meta.json) | `343f7eb0796d8537af3d585ee933f40cb2adb5e6edc65c95cc327af314e1311b` | 是 |
| [`validation.json`](validation.json) | `68498f81bcd2b24129ae5429501b230ffcd411c225a9d31bd54cee737eb4b612` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `b0ce82c64abdd890a3573b9d9073b6dd81f5c8ff89e3ae5385d69b7d59fe8892` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `90ee65ef414d95933b37f52105f1737282a451ae108cc1d589a78daeb51fc1ef` | 是 |
