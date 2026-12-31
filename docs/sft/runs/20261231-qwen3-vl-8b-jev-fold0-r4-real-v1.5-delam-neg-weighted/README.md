# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v1.5 界面分离去屏蔽对照归档（分层加权组，2026-12-31）

**失效条件：** 当 Fold 0 流式数据集升级至 v2 补采版（`phase2-dataset-fold0-r4-intact-s8c20-reviewed-delam-neg`）并完成正式定案，或 `tensile-jev-4head/2` 四头契约与 Route B 配方变更时，本目录仅作历史消融对照记录保留。

---

## 1. 实验目标与数据边界

- **实验定位**：针对 [PR #46](https://github.com/PcOffeeP/TensileAgent-Finetune/pull/46)「非复材可见样本改为 `界面分离` 确定负样本」的**分层损失加权实验组**（GPU 1），与同数据 [等权负例组](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v1.5-delam-neg-unweighted/README.md)（GPU 0）及原屏蔽基线 [v2](../20261230-qwen3-vl-8b-jev-fold0-r4-real-v2/README.md) 做对照。
- **数据集**：与等权组完全一致（`phase1-dataset-fold0-r4-reviewed-v1.5-delam-neg`，训练 544 条 SHA-256 `c3a9529e...`、验证 243 条 SHA-256 `b26e573f...`）。
- **运行环境与代码**：`cub20`（`CUDA_VISIBLE_DEVICES=1`，NVIDIA A40 46 GB），`TensileAgent-Finetune @ ff59857`（PR #46）。

---

## 2. 配方与运行摘要（[`train_meta.json`](train_meta.json)）

- **超参配置**：除界面分离加权外与 [v2 基线](../20261230-qwen3-vl-8b-jev-fold0-r4-real-v2/README.md) 与等权组完全一致（`epochs=6`、`lora_lr=1e-4`、`head_lr=5e-4`、`cosine`、`grad_accum_steps=2`、`seed=42`）。
- **界面分离权重**：`non_composite_delam_weight = 0.35`、`delam_pos_weight = 2.0`、`delam_scale_to_baseline = true`。
- **耗时与显存**：总耗时 **`4,736.90 s`**（78 min 57 s），`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,354.0 MiB`。

---

## 3. 核心指标（`best_epoch = 6`，[`validation.json`](validation.json)）

> 完整三方对照表见同批 [等权负例组 README](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v1.5-delam-neg-unweighted/README.md#3-三方同口径对照无材料先验解码05-阈值)。

- **`state`（3 类）**：准确率 **`70.37%`**，宏 F1 **`0.6168`**（三组最高；`未断裂 0.7352` / `发生断裂 0.6986` / `无法判断 0.4167`），混淆矩阵 `[[93, 20, 3], [38, 73, 3], [6, 2, 5]]`，`site_gate_passed = True`。
- **`post_fracture.human_conditioned`**：`mode` `50.00%`、`site` `40.35%`、`joint` `26.32%`。
- **`post_fracture.end_to_end`**：`mode` `36.76%`、`site` `31.62%`、`joint` `19.85%`。
- **`pre_fracture`**：预警准确率 `77.68%`（87/112），脆性误预警 `1/14`（`7.14%`），成功提前预警 `5/10` 韧性源，平均提前量 `4.65 s`。
- **`视频异常`**：`P = 50.0% / R = 7.7% / F1 = 0.1333`，AUROC `0.7255`。
- **`界面分离`（无先验三视角，0.5 阈值）**：
  - 复材内部：`n = 112`（4 正源），`tp = 10, fp = 0, fn = 13`，`P = 100.0% / R = 43.5% / F1 = 0.6061`，AUROC **`0.9052`**（正源命中：`0004` 4/7、`0009` 6/7、`0017` 0/6、`0020` 0/3）；
  - 非复材安全线：**`0 / 128`（`0.0%`，`0 / 16` 源误报）**；
  - 全域端到端：`n = 240`，`P = 100.0% / R = 43.5% / F1 = 0.6061`，AUROC **`0.9146`**。

---

## 4. 归档清单与 SHA-256

远端大权重留集群：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v1.5-delam-neg-weighted/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `33b45901aa1f4f0bef86c420dfd424dbf240675fdc34819436d7eb33f46b51ba` | 是 |
| [`train_meta.json`](train_meta.json) | `a285d434f7b7d40738ec996b18f49a1cbc900d7a779c4130c68c90a11de6d05c` | 是 |
| [`validation.json`](validation.json) | `991f068edfbdfea72b2ce061f28d478c2b5daa9f19981b48d67a0fbff1bc5c3c` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `c8f004dc792502217d2aab7ac6b301c87da3cd335a296f5e4618f89366652001` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `3b638dc7aecc64ed120b33aa471f24832a8ee27babcfc8af2de951cb72e78f46` | 是 |
