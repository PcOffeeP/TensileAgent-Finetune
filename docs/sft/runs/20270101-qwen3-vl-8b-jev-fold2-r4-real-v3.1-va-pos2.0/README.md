# Fold 2 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v3.1（双加权正式配方）归档：`va_pos = 2.0`（2027-01-01）

**失效条件：** 当三折正式配方升级、引入虚拟混训或 `16` 帧切分策略变更取代当前 `v3.1-va-pos2.0` 三折基线，或 `tensile-jev-4head/2` 四头契约变更时，本目录仅作 Fold 2 历史实验记录保留。

---

## 1. 实验目标与数据边界

- **实验定位**：将 [Fold 0 胜出配方 `v3.1-va-pos2.0`](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3.1-va-pos2.0/README.md) 原封不动推广至 **Fold 2**（`cub20` GPU 1，与 [Fold 1](../20270101-qwen3-vl-8b-jev-fold1-r4-real-v3.1-va-pos2.0/README.md) GPU 0 双卡错峰 15 s 并行训练），检验跨折泛化稳定性，并完成 270 条离线验证与 4,805 拍连续在线回放（详见同目录 [`online-replay-analysis.md`](online-replay-analysis.md)）。
- **数据集**：`phase2-dataset-fold2-r4-intact-s8c20-reviewed-delam-neg`（全量 `1,168/1,168` 审毕 `unreviewed=0`，合并 Fold 0 与 Fold 1 全量人工复核决策，保留 `173` 条改标）：
  - 训练集：`898` 条（SHA-256 `4d565efc185091d3d15aeb3059abacb611caf6eb8234e7f8b50583a2c4b4b952`）
  - 验证集：`270` 条（SHA-256 `0107f8fe31d34c6872d39508b1dec4f613d63ed6aee9de03c0803cf8057c396e`）
- **运行环境与代码**：`cub20`（`CUDA_VISIBLE_DEVICES=1`，NVIDIA A40 46 GB），`TensileAgent-Finetune @ 30dcbfc`（合入 PR #48）。

---

## 2. 配方与运行摘要（[`train_meta.json`](train_meta.json)）

- **超参配置**：与 Fold 0 `v3.1-va-pos2.0` 完全一致（`dtype=bfloat16`、`lora_lr=1e-4`、`head_lr=5e-4`、`lr_schedule=cosine`、`head_warmup_ratio=0.0`、`epochs=6`、`grad_accum_steps=2`、`max_grad_norm=1.0`、`weight_decay=0.01`、`seed=42`）。
- **辅助头双加权**：`video_anomaly_pos_weight = 2.0`、`non_composite_delam_weight = 0.35`、`delam_pos_weight = 2.0`、`delam_scale_to_baseline = true`。
- **耗时与显存**：总耗时 **`6,047.34 s`**（100 min 47 s），`peak_alloc_mib = 20,278.7 MiB`，`peak_reserved_mib = 23,100.0 MiB`。

---

## 3. 三折同口径离线对照（统一无材料先验解码，0.5 阈值）

| 核心指标 | [Fold 0](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3.1-va-pos2.0/README.md)（243 验） | [Fold 1](../20270101-qwen3-vl-8b-jev-fold1-r4-real-v3.1-va-pos2.0/README.md)（274 验） | **本组：Fold 2（270 验）** | 三折均值 |
| :--- | :---: | :---: | :---: | :---: |
| **最优轮次 / 位置门控** | Ep6 / 通过 | Ep5 / 通过 | **Ep4 / 通过** | — |
| **`state` 准确率 / 宏 F1** | `72.0%` / `0.6108` | `65.7%` / `0.5260` | **`67.0%` / `0.5990`** | **`68.2%` / `0.5786`** |
| **三类 F1（未断 / 断裂 / 无法判断）** | `0.767 / 0.708 / 0.357` | `0.720 / 0.648 / 0.211` | **`0.690 / 0.727 / 0.381`** | — |
| **未断裂误报（误判发生断裂）** | `8/116` (`6.9%`) | `16/130` (`12.3%`) | **`25/114` (`21.9%`)** | `13.6%`（`49/360`） |
| **发生断裂召回** | `68/114` (`59.6%`) | `68/124` (`54.8%`) | **`89/119` (`74.8%`)** | `63.0%`（`225/357`） |
| **断后 `end_to_end` mode / site / joint** | `41.1% / 33.1% / 22.6%` | `36.6% / 27.5% / 19.0%` | **`35.3% / 28.2% / 19.2%`** | **`37.7% / 29.6% / 20.3%`** |
| **断前预警准确率 / 脆性误预警** | `81.3%` / `1/14` | `75.4%` / `4/14` | **`76.1%` / `1/18`** | — |
| **韧性预警源数 / 平均提前量** | `8/10` / `7.04 s` | `4/12` / `26.25 s` | **`0/8` / —** | — |
| **`视频异常` AUROC** | `0.8231` | `0.7100` | **`0.7536`** | **`0.7622`** |
| **`视频异常` P / R / F1** | `55.6% / 38.5% / 0.455` | `47.6% / 31.2% / 0.377` | **`45.9% / 39.5% / 0.425`** | `0.419` (F1) |
| **界面分离：复材 / 全域 AUROC** | `0.9551 / 0.9744` | `0.9064 / 0.9450` | **`0.6732 / 0.8236`** | **`0.8449 / 0.9143`** |
| **界面分离：复材 P / R / F1** | `100% / 47.8% / 0.647` | `50.0% / 17.6% / 0.261` | **`37.5% / 21.4% / 0.273`** | — |
| **界面分离：非复材误报** | `0/128`（`0/16` 源） | `0/203`（`0/21` 源） | **`0/162`（`0.0%`，`0/17` 源）** | **`0/493`（`0/54` 源）** |

---

## 4. 归档清单与 SHA-256

远端大权重留集群：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold2-r4-real-v3.1-va-pos2.0/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `b2ffe9d2446386f7b7e46457443785ba1b5520414f85ac77b0f13c84a7312114` | 是 |
| [`train_meta.json`](train_meta.json) | `cc276208d4a3abae865e0b808bf6cfdcabdd406ea8e4cb2f57eabadcd3e5f88d` | 是 |
| [`validation.json`](validation.json) | `667da72b577bc99c432dacf3b6690d0e2de141bce96a48384ffcafd96140f5c8` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `7d989d0c056271e39477d220cf0f208c1ef22fa25fd36aba36359fe09d9fa677` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `f0986e2ec2e1b37c435880725ae5c9aaa2767d07533590317c8fa8e5556b08ad` | 是 |
| [`replay_metrics.json`](replay_metrics.json) | `d0a61476e24594e60037896bf9a9414e6f44cd40f4d9819e437a62a7f1f164a4` | 是 |
| [`online-replay-analysis.md`](online-replay-analysis.md) | 4,805 拍连续在线回放三折对照与单拍阈值/轻防抖扫描报告 | 是 |
