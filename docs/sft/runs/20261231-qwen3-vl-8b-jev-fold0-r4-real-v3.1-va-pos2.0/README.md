# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v3.1（双加权正式配方）归档：`va_pos = 2.0`（2026-12-31）

**失效条件：** 当 Fold 0 配方升级、扩展至三折全量正式权重并取代本轮 Fold 0 定案基线，或 `tensile-jev-4head/2` 四头契约变更时，本目录仅作历史实验记录保留。

---

## 1. 实验目标与数据边界

- **实验定位**：在 [v3 分层加权组](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3-intact-s8c20-delam-neg-weighted/README.md) 的基础上，利用 [PR #48](https://github.com/PcOffeeP/TensileAgent-Finetune/pull/48) 新增的 `--video-anomaly-pos-weight` 对 `视频异常` 施加 `2.0` 正例权重（抵消 943 条补采带来的 `1:6.3 → 1:11.1` 负例稀释），与同批反面边界对照组 [`v3.1-va-pos3.0`](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3.1-va-pos3.0/README.md) 构成双卡对照，已完成 243 条离线验证与 4,730 拍连续在线回放（详见同目录 [`online-replay-analysis.md`](online-replay-analysis.md)）。
- **数据集**：`phase2-dataset-fold0-r4-intact-s8c20-reviewed-delam-neg`（943 训 SHA-256 `a400f52192d45b5e91995c6b5437de12750387ba376d2c133ebda65111330738` / 243 验 SHA-256 `67195dac95159fdbe49ebb1727e92918b4e7176a605df69e077fb8e12a3fb2d2`）。
- **运行环境与代码**：`cub20`（`CUDA_VISIBLE_DEVICES=0`，NVIDIA A40 46 GB），`TensileAgent-Finetune @ 30dcbfc`（合入 PR #48）。

---

## 2. 配方与运行摘要（[`train_meta.json`](train_meta.json)）

- **超参配置**：沿用基线配方（`dtype=bfloat16`、`lora_lr=1e-4`、`head_lr=5e-4`、`lr_schedule=cosine`、`head_warmup_ratio=0.0`、`epochs=6`、`grad_accum_steps=2`、`max_grad_norm=1.0`、`weight_decay=0.01`、`seed=42`）。
- **辅助头双加权**：`video_anomaly_pos_weight = 2.0`、`non_composite_delam_weight = 0.35`、`delam_pos_weight = 2.0`、`delam_scale_to_baseline = true`。
- **耗时与显存**：总耗时 **`6,958.16 s`**（115 min 58 s），`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,824.0 MiB`。

---

## 3. 离线同口径演进对照（243 条验证集，统一无材料先验解码，0.5 阈值）

| 核心指标 | 原 v2 基线<br>（544 条，屏蔽） | v3 分层加权<br>（943 条，`va=1.0`） | **本组：v3.1 (`va=2.0`)**<br>（943 条，双加权） | v3.1 (`va=3.0`)<br>（反面边界） |
| :--- | :---: | :---: | :---: | :---: |
| **最优轮次** | Ep5 | Ep4 | **Ep6** | Ep5 |
| **`state` 准确率 / 宏 F1** | `70.8%` / `0.5946` | `70.8%` / `0.5427` | **`72.0%` / `0.6108`** | `57.2%` / `0.4300` |
| **三类 F1（未断 / 断裂 / 无法判断）** | `0.766 / 0.670 / 0.348` | `0.764 / 0.697 / 0.167` | **`0.767 / 0.708 / 0.357`** | `0.574 / 0.605 / 0.111` |
| **未断裂误报（越低越好）** | `12/116` (`10.3%`) | `9/116` (`7.8%`) | **`8/116` (`6.9%`)** | `47/116` (`40.5%`) |
| **发生断裂召回** | `65/114` (`57.0%`) | `68/114` (`59.6%`) | **`68/114` (`59.6%`)** | `72/114` (`63.2%`) |
| **断后 `end_to_end` mode / site / joint** | `41.1% / 21.7% / 17.1%` | `39.4% / 33.1% / 21.3%` | **`41.1% / 33.1% / 22.6%`** | `31.3% / 22.9% / 15.1%` |
| **断前预警准确率 / 脆性误预警** | `74.1%` / `1/14` | `84.8%` / `0/14` | `81.3%` / `1/14` | `73.2%` / `0/14` |
| **韧性预警源数 / 平均提前量** | `7/10` / `7.76 s` | `7/10` / `6.61 s` | **`8/10` / `7.04 s`** | `1/10` / `6.23 s` |
| **`视频异常` AUROC** | `0.8219` | `0.6143` | **`0.8231`** | `0.6262` |
| **`视频异常` P / R / F1** | `73.3% / 42.3% / 0.537` | `50.0% / 15.4% / 0.235` | **`55.6% / 38.5% / 0.455`** | `21.1% / 15.4% / 0.178` |
| **界面分离：复材 / 全域 AUROC** | `0.7767 / 0.7514` | `0.9702 / 0.9585` | **`0.9551 / 0.9744`** | `0.7313 / 0.8407` |
| **界面分离：复材 P / R / F1** | `57.1% / 34.8% / 0.432` | `92.9% / 56.5% / 0.703` | **`100% / 47.8% / 0.647`** | `62.5% / 21.7% / 0.323` |
| **界面分离：非复材误报** | `3/128`（3 源） | `1/128`（1 源） | **`0/128`（`0.0%`，`0/16` 源）** | `0/128` |

---

## 4. 归档清单与 SHA-256

远端大权重留集群：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v3.1-va-pos2.0/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `2fad72b30451c17afc8d8f5275e8722bb48c47e01447bf349b27bd9df022a681` | 是 |
| [`train_meta.json`](train_meta.json) | `adc80f9275cb754b781c1f2cdab78cbb0ffaa06bf9a4ba42cb6981428213e902` | 是 |
| [`validation.json`](validation.json) | `e11023754ec130d3fed5b6776cbec1be30f41b6ef33c1442a89e900d363d3480` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `1a39e8618f8d6fe451c051d3f564047d84663b2d068b3ccb01a7ac783305d3b5` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `0ea1b0084376cc3e430e929c8dcde89beb4dbbd0483cb4fa333b67a22e5e64a9` | 是 |
| [`replay_metrics.json`](replay_metrics.json) | `2d6bbb4e023f83b5b38a6a95a185525b7a563f604eb39065060692eb9829e905` | 是 |
| [`online-replay-analysis.md`](online-replay-analysis.md) | 4,730 拍连续在线回放三方对比与单拍阈值/轻防抖扫描报告 | 是 |
