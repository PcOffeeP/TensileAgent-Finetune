# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v3（补采未断裂 + 界面分离去屏蔽）归档：分层加权胜出组（2026-12-31）

**失效条件：** 当 v3.1（加入 `视频异常` 正例加权）或后续三折正式模型完成定案并取代本轮基线时，本目录仅作历史实验记录保留。

---

## 1. 实验目标与数据边界

- **实验定位**：合流「长视频未断裂补采（`+399` 条）」与「非复材界面分离去屏蔽 + 分层加权」的 **v3 胜出模型**（GPU 1），已完成 243 条离线验证与 4,730 拍连续在线回放全套评测（详见同目录 [`online-replay-analysis.md`](online-replay-analysis.md)）。
- **数据集**：`phase2-dataset-fold0-r4-intact-s8c20-reviewed-delam-neg`（943 训 SHA-256 `a400f521...` / 243 验 SHA-256 `67195dac...`，与等权组逐字节一致）。
- **运行环境与代码**：`cub20`（`CUDA_VISIBLE_DEVICES=1`，NVIDIA A40 46 GB），`TensileAgent-Finetune @ 3ba2ad2`（合入 PR #46）。

---

## 2. 配方与运行摘要（[`train_meta.json`](train_meta.json)）

- **超参配置**：沿用基线配方（`dtype=bfloat16`、`lora_lr=1e-4`、`head_lr=5e-4`、`lr_schedule=cosine`、`head_warmup_ratio=0.0`、`epochs=6`、`grad_accum_steps=2`、`max_grad_norm=1.0`、`weight_decay=0.01`、`seed=42`）。
- **辅助头权重**：`non_composite_delam_weight = 0.35`、`delam_pos_weight = 2.0`、`delam_scale_to_baseline = true`。
- **耗时与显存**：总耗时 **`6,940.24 s`**（115 min 40 s），`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,824.0 MiB`。

---

## 3. 四方离线同口径对照（243 条验证集，统一无材料先验解码，0.5 阈值）

| 指标 | 原 v2 基线<br>（544 条，屏蔽） | v1.5 等权<br>（544 条，去屏蔽） | v3 等权组<br>（943 条，1:28.9） | **本组：v3 分层加权**<br>（943 条，0.35/2.0） |
| :--- | :---: | :---: | :---: | :---: |
| **最优轮次** | Ep5 | Ep4 | Ep6 | Ep4 |
| **未断裂误报（越低越好）** | `12/116` (`10.3%`) | `21/116` (`18.1%`) | `14/116` (`12.1%`) | **`9/116` (`7.8%`)** |
| **发生断裂召回** | `65/114` (`57.0%`) | `71/114` (`62.3%`) | `66/114` (`57.9%`) | **`68/114` (`59.6%`)** |
| **`state` 准确率 / 宏 F1** | `70.8%` / `0.5946` | `68.7%` / `0.5675` | `69.1%` / `0.5743` | **`70.8%`** / `0.5427` |
| **断后 `end_to_end` mode / site / joint** | `41.1% / 21.7% / 17.1%` | `41.4% / 32.1% / 27.1%` | `37.4% / 35.1% / 25.2%` | `39.4% / 33.1% / 21.3%` |
| **断前预警准确率 / 脆性误预警** | `74.1%` / `1/14` | `81.3%` / `0/14` | `80.4%` / `0/14` | **`84.8%` / `0/14` (`0.0%`)** |
| **韧性预警源数 / 平均提前量** | `7/10` / `7.76 s` | `7/10` / `7.34 s` | `6/10` / `4.29 s` | **`7/10` / `6.61 s`** |
| **界面分离：复材 AUROC** | `0.7767` | `0.9287` | `0.9209` | **`0.9702`** |
| **界面分离：全域 AUROC** | `0.7514` | `0.9471` | `0.9082` | **`0.9585`** |
| **界面分离：复材 P / R / F1** | `57.1% / 34.8% / 0.432` | `92.9% / 56.5% / 0.703` | `100% / 17.4% / 0.296` | **`92.9% / 56.5% / 0.703`** |
| **界面分离：非复材误报** | `3/128`（3 源） | `0/128` | `0/128` | `1/128`（`video_0011` 金属 1 条） |
| **`视频异常` P / R / F1（短板）** | `73.3% / 42.3% / 0.537` | `43.5% / 38.5% / 0.408` | `71.4% / 19.2% / 0.303` | `50.0% / 15.4% / 0.235` |

> 注：本组 `发生断裂` F1 为 `0.6974`（四组最高）；`未断裂` F1 为 `0.7640`，略低于原 v2 的 `0.7658`。相较原 v2，宏 F1 下降主要来自 13 条 `无法判断` 小类的 F1 从 `0.3478`（4/13）降至 `0.1667`（2/13）。

---

## 4. 归档清单与 SHA-256

远端大权重留集群：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v2-intact-s8c20-delam-neg-weighted/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `bda11507d6db279d5542a45f731b13fba9410bc9bced04b3bc38eb6f8e992e56` | 是 |
| [`train_meta.json`](train_meta.json) | `572c925d39ac2d32b7054375f5ad665946bc3d34c89ce6b9e0e473c7c3f1a556` | 是 |
| [`validation.json`](validation.json) | `a4a61b8a76294e07ef7a2e164f956f15ebef09efcac986f359830152c4237b79` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `44392b4b955aaab89a91c0d1b74d5a2b9bc511407b2c4fcae66eddd668f34024` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `d6368158465d0fbb3b67673da85de3fb745ace598dcfd7e2465d3582f968db0a` | 是 |
| [`replay_metrics.json`](replay_metrics.json) | `c7141466866fef563daa3b5d8ecfb64eec526bfaa7bb4d5ac7280712d08f0010` | 是 |
| [`online-replay-analysis.md`](online-replay-analysis.md) | 4,730 拍连续在线回放全套指标对比与离线阈值/防抖扫描报告 | 是 |
