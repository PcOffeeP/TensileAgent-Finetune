# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev `12+4` 纯真实 v2 正式基线归档（2026-12-31）

**失效条件：** 当 Fold 0 审核修正流式数据集（`phase1-dataset-fold0-r4-reviewed`）、`tensile-jev-4head/2` 四头契约、`Qwen3-VL-8B-Instruct` 基座权重或 Route B 训练配方升级并取代本轮基线时，本目录仅作历史实验记录保留。

---

## 1. 训练目标、数据边界与执行环境

- **实验定位**：基于两阶段完全解耦超参调优（详见同目录 [`hpo-tuning-report.md`](hpo-tuning-report.md)）定案后的 [DEC-009](../../../decisions/0009-streaming-4head-jev-route-b.md) Phase 2 纯真实 Fold 0（`12+4` 因果流式前缀）v2 正式基线（无虚拟数据混训）。
- **数据集**（与 [v1](../20261230-qwen3-vl-8b-jev-fold0-r4-real-v1/README.md) 逐字节一致，通过 `script.jev_cls.train.load_rows` 严格防泄漏与 `DEC-007` 排除校验，0 缺失帧，与 `eval-test-v1` 零交集）：
  - 训练集：`train_reviewed.jsonl`（**544 条 / 58 干净开发源 / 8,704 PNG**，SHA-256 `8d78a8d7ddb8c12c1dfcfc3efe9ea78230676f99b3ff1ec1fa57d4d622e57125`）
  - 验证集：`val_reviewed.jsonl`（**243 条 / 29 干净开发源 / 3,888 PNG**，SHA-256 `bba7331e3ee4244098ea8a5d1bcd9403fb9c656100694050f1c7735d217ecbf0`；含 2 条保留原标签争议行 `video_0015:472 / 494`）
- **训练主机**：`cub20`（`liuyang@10.64.199.70`，`CUDA_VISIBLE_DEVICES=0`，单卡 NVIDIA A40 46 GB）
- **代码与环境**：`TensileAgent-Finetune` `main @ 2497b78`（合入 PR #43），`vlm-sft` 环境（`torch 2.5.1+cu124`、`transformers 4.57.6`、`peft 0.18.1`）
- **基座模型**：`Qwen/Qwen3-VL-8B-Instruct`（去 `lm_head`，4 头语义先验初始化）

---

## 2. 定案配方与运行摘要

- **超参配置**（Stage 1 + Stage 2 调优胜出组合，详见 [`train_meta.json`](train_meta.json) 与 [`adapter_config.json`](adapter_config.json)）：
  - `dtype = bfloat16`，冻结 `visual` 与 `merger`，LoRA `r = 16 / alpha = 32 / dropout = 0.05`
  - `grad_accum_steps = 2`（272 更新步/轮，共 1,632 更新步）、`epochs = 6`
  - `lora_lr = 1e-4`、`head_lr = 5e-4`、`head_warmup_ratio = 0.0`、`lr_schedule = cosine`（衰减至 `0.1 * base_lr`）
  - `max_grad_norm = 1.0`、`weight_decay = 0.01`、`seed = 42`、`log_every = 10`
  - 选优口径：先过断后 `site` 防单一常数类塌缩门控，再按**未校准三类 `state` 宏 F1** 严格选优（同分取早轮）
- **运行资源与耗时**：
  - 总耗时：**`4,704.66 s`**（`78 min 25 s`，2026-12-31 02:00 启动，03:18 正常结束，0 OOM / 0 NaN）
  - 峰值显存：`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,354.0 MiB`

---

## 3. 验证集指标汇总（[`validation.json`](validation.json)）

### 3.1 六轮训练与验证走势（`best_epoch = 5`，`qualified_best_epoch = 5`）

| Epoch | 日志采样均值 loss / gnorm | `state` 准确率 | `state` 宏 F1 | 断后 `mode` | 断后 `site` | 断后 `joint` | `site` 门控 / 预测分布 | `视频异常` AUROC | `界面分离` AUROC |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 1 | `3.80 / 64.2` | `47.7%` | `0.2154` | `38.6%` | `49.1%` | `17.5%` | `True` `[92,0,0,22]` | `0.6297` | `0.8339` |
| 2 | `3.40 / 60.5` | `51.0%` | `0.3462` | `44.7%` | `53.5%` | `27.2%` | `True` `[98,0,0,16]` | `0.6703` | `0.7684` |
| 3 | `2.77 / 52.9` | `69.5%` | `0.5195` | `40.4%` | `52.6%` | `28.1%` | `True` `[93,0,0,21]` | `0.7767` | `0.8246` |
| 4 | `2.29 / 49.4` | `70.0%` | `0.4814` | `48.2%` | `51.8%` | `33.3%` | `True` `[81,7,0,26]` | `0.8107` | `0.7426` |
| **5（最优）** | **`1.29 / 38.3`** | **`70.8%`** | **`0.5946`** | **`59.6%`** | **`41.2%`** | **`28.1%`** | **`True` `[71,0,17,26]`** | **`0.8219`** | **`0.7767`** |
| 6 | `0.44 / 11.6` | `71.6%` | `0.5844` | `55.3%` | `44.7%` | `27.2%` | `True` `[75,0,11,28]` | `0.7687` | `0.7509` |

### 3.2 最优轮（Epoch 5）四头指标与拟合内温度校准（`in_sample_calibration = true`）

- **`state`（3 类）**：准确率 **`70.78%`**（172/243），宏 F1 **`0.5946`**（`未断裂 0.7658` / `发生断裂 0.6701` / `无法判断 0.3478`），混淆矩阵 `[[103, 12, 1], [44, 65, 5], [6, 3, 4]]`（`未断裂` 误报由 v1 的 `54/116 [46.6%]` 降至 **`12/116 [10.3%]`**，同时 `发生断裂` 前缀召回由 v1 的 `100/114 [87.72%]` 降至 **`65/114 [57.02%]`**，漏检前缀由 14 条增至 49 条）；温度 `T = 4.4721`，ECE `0.2339 → 0.0570`。
- **`post_fracture.human_conditioned`**：`mode` Micro **`59.65%`**（68/114）/ Source Macro **`62.24%`**；`site` Micro **`41.23%`**（47/114）/ Source Macro **`48.04%`**；`joint` Micro **`28.07%`**（32/114）。
- **`post_fracture.end_to_end`**：`mode` **`41.09%`**、`site` **`21.71%`**、`joint` **`17.05%`**。
- **`pre_fracture`**：预警准确率 `74.11%`（83/112），脆性误预警 `1/14`，成功提前预警 **`7/10`** 韧性源（v1 仅 `2/10`），平均提前量 **`7.76 s`**。
- **`aux` 四维辅助头（0.5 默认阈值双双破零！）**：
  - `视频异常`：`n = 243`（10 正源），`tp = 11, fp = 4, fn = 15`，**`P = 73.3% / R = 42.3% / F1 = 0.5366`**，AUROC **`0.8219`**，`T = 2.2230`
  - `界面分离`（仅复材）：`n = 112`（4 正源），`tp = 8, fp = 6, fn = 15`，**`P = 57.1% / R = 34.8% / F1 = 0.4324`**，AUROC **`0.7767`**，`T = 3.1530`
  - `未夹紧`：`n = 240`（0 正源），`tp = 0, fp = 0, fn = 0`，`T = 1.0`（`skipped_reason = "single_class"`）
  - `爆炸性断裂`：`n = 230`（0 正源），`tp = 0, fp = 3, fn = 0`（3 条误报均来自 `video_0020` 的 25.7/26.0/26.7 s 前缀；零正源下 `recall`/`f1` 为 `null`），`T = 1.0`（`skipped_reason = "single_class"`）

---

## 4. 远端权重定位与 SHA-256 封签（大权重留在集群不入 Git）

远端目录：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v2/`

| 文件 | 大小 | SHA-256 | 是否入 Git |
| :--- | ---: | :--- | :---: |
| `adapter/adapter_model.safetensors` | 167 MB | `7d15c7321343b0ebf889ba719e04571d67b9d4b3a7ba78c4dffc12e9ab1ad9dd` | 否（留集群） |
| `jev_heads.pt` | 341 KB | `d37ac9b59962e7f876c9d3a47ba3e85f015b16255f890d7aaac4e97ffb9f6bfa` | 否（留集群） |
| [`adapter_config.json`](adapter_config.json) | 1.1 KB | `d77970f9330d5b2477ded8754084b017452d1dcc943fd2e876d21a29783c6b6b` | 是 |
| [`train_meta.json`](train_meta.json) | 1.2 KB | `fb5bdb7a03b46eb3b9ada74a7950086c4d4010c2c34363ff00a22b1383b224d8` | 是 |
| [`validation.json`](validation.json) | 66 KB | `e53c3c2a42fa4a337ae1c866e12d7c8ed5aaba138d1537bb4d97303d59efa1b9` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | 438 KB | `7ab64de3e8058b28e503af19c86c2da78d01c29ba6037382afe6ff236b6ac8a4` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | 43 KB | `22acad73743898bc92abdc8ecd8f39de8f628106a8c85f08fd4f9c35dbf3b39d` | 是 |
| [`hpo-tuning-report.md`](hpo-tuning-report.md) | — | 完整两阶段 HPO 调参过程与 v1→v2 演进报告 | 是 |
| [`replay_metrics.json`](replay_metrics.json) | 961 B | `5d9abf7dfbe6bfbb8f0583d05290b93c837e66dc6dcfcbeeff2c50d02912dfff` | 是 |
| [`online-replay-analysis.md`](online-replay-analysis.md) | — | 4,730 拍连续在线回放评测、离线防抖/阈值模拟与三折分布诊断报告 | 是 |
| `jev-fold0-r4-real-v2-replay/scored.jsonl` | 9.5 MB | `3a0aee0f69ee8609d43fa868a0ae1a9387a58e28f1fd83623e71867d4ed5381e` | 否（留集群） |
