# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev `12+4` 纯真实首轮训练归档（2026-12-30）

**失效条件：** 当 Fold 0 审核修正流式数据集（`phase1-dataset-fold0-r4-reviewed`）、`tensile-jev-4head/2` 四头契约、`Qwen3-VL-8B-Instruct` 基座权重或 Route B 训练配方升级并取代本轮基线时，本目录仅作历史首轮实验记录保留。

---

## 1. 训练目标、数据边界与执行环境

- **实验定位**：[DEC-009](../../../decisions/0009-streaming-4head-jev-route-b.md) Phase 2 纯真实 Fold 0（`12+4` 因果流式前缀）首轮 Route B 四头 Jev 全 `bf16` LoRA 基线（无虚拟数据混训）。
- **数据集**（均通过 `script.jev_cls.train.load_rows` 严格三折防泄漏与 `DEC-007` 排除校验，0 缺失帧，与 `eval-test-v1` 零交集）：
  - 训练集：`train_reviewed.jsonl`（**544 条 / 58 干净开发源 / 8,704 PNG**，SHA-256 `8d78a8d7ddb8c12c1dfcfc3efe9ea78230676f99b3ff1ec1fa57d4d622e57125`）
  - 验证集：`val_reviewed.jsonl`（**243 条 / 29 干净开发源 / 3,888 PNG**，SHA-256 `bba7331e3ee4244098ea8a5d1bcd9403fb9c656100694050f1c7735d217ecbf0`；含 2 条保留原标签的争议行 `video_0015:472 / 494`）
- **训练主机**：`cub20`（`liuyang@10.64.199.70`，`CUDA_VISIBLE_DEVICES=0`，单卡 NVIDIA A40 46 GB）
- **代码与环境**：`TensileAgent-Finetune` `main @ dd3ad02`（合入 PR #41），`vlm-sft` 环境（`torch 2.5.1+cu124`、`transformers 4.57.6`、`peft 0.18.1`）
- **基座模型**：`Qwen/Qwen3-VL-8B-Instruct`（去 `lm_head`，4 头语义先验初始化）

---

## 2. 核心配方与运行摘要

- **超参配置**（详见 [`train_meta.json`](train_meta.json) 与 [`adapter_config.json`](adapter_config.json)）：
  - `dtype = bfloat16`，冻结 `visual` 与 `merger`，LoRA `r = 16 / alpha = 32 / dropout = 0.05`
  - `lora_lr = 1e-4`、`head_lr = 5e-4`、`weight_decay = 0.01`、`epochs = 3`（1,632 更新步）、`head_warmup_ratio = 0.3`（前 489 步冻结 LoRA 仅训 4 头）
  - `grad_accum_steps = 1`、`max_grad_norm = 1.0`、`seed = 42`、`log_every = 20`
  - 选优口径：每轮验证后以**未校准三类 `state` 宏 F1** 严格选优（同分取早轮）
- **运行资源与耗时**：
  - 总耗时：**`2,365.18 s`**（`39 min 25 s`，2026-12-30 19:46 启动，20:25 正常结束，0 OOM / 0 NaN）
  - 峰值显存：`peak_alloc_mib = 21,038.3 MiB`，`peak_reserved_mib = 23,086.0 MiB`

---

## 3. 验证集指标汇总（[`validation.json`](validation.json)）

### 3.1 逐轮 `state` 选优走势（`best_epoch = 3`）

| Epoch | `state` 准确率 | `state` 宏 F1（选优） | `未断裂` F1 | `发生断裂` F1 | `无法判断` F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `16.87%` (41/243) | `0.1648` | `0.4026` | `0.0000` | `0.0917` |
| 2 | `59.26%` (144/243) | `0.3985` | `0.6595` | `0.5361` | `0.0000` |
| **3（最优）** | **`66.67%` (162/243)** | **`0.5270`** | **`0.6186`** | **`0.7273`** | **`0.2353`** |

### 3.2 最优轮（Epoch 3）四头指标与拟合内温度校准（`in_sample_calibration = true`）

- **`state`（3 类）**：准确率 `66.67%`（162/243），混淆矩阵 `[[60, 54, 2], [14, 100, 0], [4, 7, 2]]`（`发生断裂` 召回 `100/114 = 87.7%`）；温度 `T = 1.2836`，ECE `0.0570 → 0.0500`。
- **`post_fracture.human_conditioned`**：`mode` Micro `42.98%`（49/114）/ Source Macro `43.51%`（23 源）；`site` Micro `0.0%`（0/114）；`joint` Micro `0.0%`（0/114）。
- **`post_fracture.end_to_end`**：`mode` Micro `25.14%`（44/175）/ Source Macro `24.81%`（28 源）；`site` 与 `joint` 均为 `0.0%`（0/175）。
- **`pre_fracture`**：预警准确率 `80.36%`（90/112），脆性误预警 `0.0%`（0/14），命中 `2/10` 韧性源，平均提前量 `4.13 s`。
- **`aux` 四维辅助头**：
  - `视频异常`：`n = 243`（10 正源），`tp = 0, fp = 0, fn = 26`，`T = 1.5673`（ECE `0.0737 → 0.0261`）
  - `界面分离`（仅复材）：`n = 112`（4 正源），`tp = 0, fp = 0, fn = 23`，`T = 0.1500`（ECE `0.2383 → 0.1737`）
  - `未夹紧`：`n = 240`（0 正源），`tp = 0, fp = 0, fn = 0`，`T = 1.0`（`skipped_reason = "single_class"`）
  - `爆炸性断裂`：`n = 230`（0 正源），`tp = 0, fp = 0, fn = 0`，`T = 1.0`（`skipped_reason = "single_class"`）

---

## 4. 远端权重定位与 SHA-256 封签（大权重留在集群不入 Git）

远端目录：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v1/`

| 文件 | 大小 | SHA-256 | 是否入 Git |
| :--- | ---: | :--- | :---: |
| `adapter/adapter_model.safetensors` | 167 MB | `0beb559ded1f3927186e02795de421aa1170f36f3ae5042c47dbd3ada8c10243` | 否（留集群） |
| `jev_heads.pt` | 341 KB | `5cdf1702fa3b5b65f1548ad3cebcf619223b7fed7909f99b3df3b2842add3728` | 否（留集群） |
| [`adapter_config.json`](adapter_config.json) | 1.1 KB | `b57e6efed11a45771126cb737827dcfa1db970e9f17f4f9fc0e507eb3e9a2109` | 是 |
| [`train_meta.json`](train_meta.json) | 1.1 KB | `d6bdb0b49bc2159eea0c710d8bc8d233833c3fcc30e68ad233477d0087a201dd` | 是 |
| [`validation.json`](validation.json) | 35 KB | `51af1232c2a6aa3a7b5f98e5b4a54b0e6a7d826693a587b12418aaff1ca58b55` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | 438 KB | `ec046b01bcc8fee0b056aca5dda66788b46739f15e3a997f2a09eacc91f191a5` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | 16 KB | `285e4b4767dc15c3d7ecf166f58ef89cbeda8579133c2708fdc9daea637d9a4f` | 是 |
