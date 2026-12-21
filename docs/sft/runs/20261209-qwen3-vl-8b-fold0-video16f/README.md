# Fold 0 `Qwen3-VL-8B-Instruct` `video/16f` 首轮正式 QLoRA 训练归档（2026-12-09）

**失效条件：** 当 Fold 0 训练集（`data/splits/three-fold/fold_0_train.json` 扣除 `DEC-007` 后的 58 个干净开发源 / 886 条已确认子视频）、`Qwen3-VL-8B-Instruct` 基座权重指纹、`LlamaFactory` 锁定提交（`4447137e`）或 QLoRA 配方重新训练并取代本轮 Adapter 时，本目录仅作历史实验记录保留。

---

## 1. 训练边界与执行环境

- **训练主机**：课题组计算节点 `ibgua05`（单卡 `NVIDIA A40 48 GB`，`CUDA_VISIBLE_DEVICES=0`，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）
- **训练基线代码**：`TensileAgent-Finetune` `main @ da57ded`，子模块 `LlamaFactory @ 4447137e08c172d7701594b4d1695a6d4a869cbd`
- **基座模型**：`Qwen/Qwen3-VL-8B-Instruct`（`model.safetensors.index.json` SHA-256：`520b2e05079402e9468a8701d03d1154d14b2599593afb6effa7fb60c1bff070`，与 [DEC-008](../../../decisions/0008-finetune-base-model-and-sft-recipe.md) 锁定指纹一致）
- **软件栈（独立 `vlm-sft` 环境）**：`Python 3.11.18`、`torch 2.5.1+cu124`、`torchaudio 2.5.1+cu124`、`transformers 4.57.6`、`peft 0.18.1`、`bitsandbytes 0.49.2`、`accelerate 1.11.0`、`trl 0.24.0`、`av 16.0.0`、`llamafactory 0.9.6.dev0`
- **三折隔离范围（DEC-008 §5）**：
  - **训练集**：严格限定干净 `fold_0_train`（**886 条片段 / 58 个源 / 14,176 张无损 L3 16 帧 PNG**，与 `fold_0_val`、`eval-test-v1` 及 `DEC-007` 排除源均零重叠）
  - **允许验证范围**：仅限 `eval-dev-v1 ∩ fold_0_val`（**69 条片段 / 29 个干净验证源**），严禁触碰封存终测集 `eval-test-v1`

---

## 2. 训练前 L4 帧血缘与运行时验真摘要

- **纯 CPU 运行时输入验真（`script.five_label.five_label_sft.verify_runtime_input`）**：
  - 样本通过：**886 / 886**（`failed_sample_count = 0`）
  - 对齐守卫：`grid_mismatch_count = 0`、`truncation_count = 0`、`pad_mismatch_count = 0`、`timestamp_mismatch_count = 0`
  - 真实 `input_ids` 长度范围：**805 ~ 7,574**（上限 `cutoff_len = 8192`）
- **全 16 行 × 5 列 L0–L4 Contact Sheet + NCC 审计（[`correspondence_audit.json`](correspondence_audit.json)）**：
  - 6 条极端代表样本（`video_0066_post_03`、`video_0101_pre_01`、`video_0054_coverage_01`、`video_0021_coverage_01`、`video_0013_fracture_01`、`video_0103_fracture_01`）全部通过，`l4_verified_by_runtime_report = true`，**`alerts = 0`**（阈值 `0.80`），`min_ncc` 区间 **`0.9982 ~ 0.9999`**。

---

## 3. 核心配方与训练结果

- **通道与配方**（完整配置见 [`qlora_fold0_video16f.yaml`](qlora_fold0_video16f.yaml)）：
  - `modality = video`，`num_frames = 16`，`template = qwen3_vl_nothink`
  - `4-bit bnb` QLoRA + `paged_adamw_8bit` + `bf16` + `gradient_checkpointing = true`
  - `lora_rank = 16`，`lora_alpha = 32`，`lora_dropout = 0.05`，`lora_target = all`
  - `per_device_train_batch_size = 1`，`gradient_accumulation_steps = 8`，`learning_rate = 1e-4`（`cosine`，`warmup_ratio = 0.1`），`num_train_epochs = 3.0`，`seed = 42`
  - `video_max_pixels = 1200000`，`video_min_pixels = 256`，`video_fps = 2.0`，`cutoff_len = 8192`
- **总体训练指标**（[`train_results.json`](train_results.json)）：
  - 完成进度：**3.0 epochs / 333 steps**（2026-12-09 18:54 启动，20:37 正常结束）
  - 纯训练耗时：**`1:41:57.69`**（`6,117.70 s`，`0.434 samples/s`，`0.054 steps/s`）
  - 全程平均 **`train_loss = 0.0406`**（无 NaN、无梯度爆炸、无 OOM）

| Step | Epoch | Loss | Learning Rate | 累计耗时 |
| ---: | ---: | ---: | ---: | ---: |
| 5 / 333 | 0.045 | 0.2101 | 1.18e-05 | 0:01:24 |
| 10 / 333 | 0.090 | 0.1813 | 2.65e-05 | 0:02:52 |
| 15 / 333 | 0.135 | 0.1137 | 4.12e-05 | 0:04:18 |
| 115 / 333 | 1.036 | 0.0328 | 8.34e-05 | 0:35:38 |
| 225 / 333 | 2.027 | 0.0309 | 2.94e-05 | 1:08:54 |
| 330 / 333 | 2.975 | 0.0169 | 4.42e-08 | 1:40:57 |

![Training Loss](training_loss.png)

---

## 4. 产物血缘与权重定位（大权重留在集群不入 Git）

- **远端权重目录**：`ibgua05:/home/liuyang/workspace/code/TensileAgent-Finetune/trains/sft-fold0-video16f/adapter`（总计 983 MB，含 `checkpoint-111`、`checkpoint-222`、`checkpoint-333` 及最终 `adapter_model.safetensors` 167 MB）
- **自动封签文件**：[`sft_adapter_provenance.json`](sft_adapter_provenance.json)（已通过 `render_config.py --verify-serve-commands-json --expected-fold 0` 核验）
  - `lora_module_name`: `qwen3vl-fold0-video-16f`
  - `adapter_weights_sha256`: `21991deb2e963a989715e5cfb18267cb2c085bff85fc3c19b0fac61098926015`
  - `adapter_config_sha256`: `20c87d5003d8d169c191ad352917b7c21fd38e0f994e66338f6b0e40d968b590`
  - `dataset_sha256`: `4232f296cecfdd853d1a156a0f76751cd634cd6699dadc1291ac3c871f4c6797`
  - `frame_lineage_sha256`: `0ec46eef229c25d5becf70ee6b09da352e80d45bf1dc5353c0cbed5f6f3c595f`

---

## 5. 本目录归档清单

- [`README.md`](README.md)：本训练归档说明
- [`training_loss.png`](training_loss.png)：LlamaFactory 输出的训练 loss 曲线图
- [`train_results.json`](train_results.json)：总体训练指标
- [`trainer_log.jsonl`](trainer_log.jsonl)：全 66 个日志步训练记录
- [`trainer_state.json`](trainer_state.json)：Trainer 状态与完整日志历史
- [`adapter_config.json`](adapter_config.json)：PEFT LoRA 配置
- [`sft_adapter_provenance.json`](sft_adapter_provenance.json)：Fold 0 适配器血缘与 SHA-256 封签
- [`qlora_fold0_video16f.yaml`](qlora_fold0_video16f.yaml) / [`qlora_fold0_video16f.yaml.commands.json`](qlora_fold0_video16f.yaml.commands.json)：实际执行的 QLoRA 配置与受控启动清单
- [`correspondence_audit.json`](correspondence_audit.json)：6 条代表样本全 16 行 × 5 列 L0–L4 对应性审计报告
