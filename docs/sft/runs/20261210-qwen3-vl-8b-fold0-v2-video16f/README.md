# Fold 0 `Qwen3-VL-8B-Instruct` `video/16f` v2 纯拒答配方 QLoRA 训练归档（2026-12-10）

**失效条件：** 当 Fold 0 训练集（`data/splits/three-fold/fold_0_train.json` 扣除 `DEC-007` 后的 58 个干净开发源 / 886 条已确认子视频）、纯拒答合成构造（`script/five_label/five_label_sft/refusal_samples.py`，`--no-image-refusal-count 40 --visual-refusal-count 24 --refusal-seed 42`）、`Qwen3-VL-8B-Instruct` 基座权重指纹、`LlamaFactory` 锁定提交（`4447137e`）或 QLoRA 配方重新训练并取代本轮 Adapter 时，本目录仅作历史实验记录保留。

---

## 1. 训练目标、边界与执行环境

- **v2 改进目标**：针对首轮 Fold 0 v1（[`20261209-qwen3-vl-8b-fold0-video16f`](../20261209-qwen3-vl-8b-fold0-video16f/README.md)）在 Run B（`--no-image`）无图盲测中出现先验振荡与拒答能力退化的问题，在**保持全部超参、886 条真实训练样本与 L3 帧完全不变**的前提下，仅通过 PR #19 落地的 `build_dataset.py` 纯拒答参数补齐两类拒答负样本（共 950 条）：
  - **886 条真实样本**（58/58 干净 `fold_0_train` 开发源，14,176 张无损 L3 16 帧 PNG，与 `fold_0_val`、`eval-test-v1` 及 `DEC-007` 排除源均零重叠）
  - **24 条合成视觉拒答样本**（`--visual-refusal-count 24`，`--refusal-seed 42`；6 类异常画面 `pure_black` / `pure_white` / `solid_color` / `dynamic_noise` / `color_bars_corrupt` / `black_flash_flicker` 各 4 条，覆盖 `192×352` / `288×384` / `512×672` 三宽度档，共 384 张合成 PNG；目标为 `异常情况.视频异常 = "是"` + 其余 10 项全 `"无法判断"`）
  - **40 条纯文本无图拒答样本**（`--no-image-refusal-count 40`，`"videos": []`，11 个叶字段全为 `"无法判断"`）
- **训练主机**：课题组计算节点 `ibgua05`（单卡 `NVIDIA A40 48 GB`，`CUDA_VISIBLE_DEVICES=0`，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）
- **训练基线代码**：`TensileAgent-Finetune` `main @ e34a76c`（合入 PR #19），子模块 `LlamaFactory @ 4447137e08c172d7701594b4d1695a6d4a869cbd`
- **基座模型**：`Qwen/Qwen3-VL-8B-Instruct`（与 [DEC-008](../../../decisions/0008-finetune-base-model-and-sft-recipe.md) 锁定指纹一致）
- **软件栈（独立 `vlm-sft` 环境）**：`Python 3.11.18`、`torch 2.5.1+cu124`、`transformers 4.57.6`、`peft 0.18.1`、`bitsandbytes 0.49.2`、`accelerate 1.11.0`、`trl 0.24.0`、`llamafactory 0.9.6.dev0`
- **允许验证范围（DEC-008 §5）**：仅限 `eval-dev-v1 ∩ fold_0_val`（**69 条片段 / 29 个干净验证源**）及未见过分辨率的合成坏视频拒答校验，严禁触碰封存终测集 `eval-test-v1`。

---

## 2. 训练前 L4 帧血缘、纯文本 Collator 掩码与冒烟验真摘要

- **数据集构建与静态强校验（`build_dataset.py`）**：
  - 导出 `tensile_five_label_fold0_v2_video_16f.json`（**950 条**，`verified_frame_count = 14,560` 张 PNG 全量 SHA-256 校验通过，零预缩放、零 vLLM 网格失配，`max_est_tokens = 7612 / 8192`）。
- **纯 CPU 运行时输入验真（`script.five_label.five_label_sft.verify_runtime_input`）**：
  - 样本通过：**950 / 950**（`failed_sample_count = 0`）
  - 对齐守卫：`grid_mismatch_count = 0`、`truncation_count = 0`、`pad_mismatch_count = 0`、`timestamp_mismatch_count = 0`，实测最大 `input_ids` 长度 **`7,574 / 8192`**
  - 40 条纯文本无图样本全部通过真实 `SFTDataCollatorWith4DAttentionMask` 校验：`effective_text = 716`、`collated = 784`（`+68` dummy/pad token）、`unmasked_dummy_token_count = 0`、`unignored_dummy_label_count = 0`、`dummy_tokens_fully_masked = True`。
- **全 16 行 × 5 列 L0–L4 Contact Sheet + NCC 审计（[`correspondence_audit.json`](correspondence_audit.json)）**：
  - 6 条代表样本（`video_0066_post_03`、`video_0101_pre_01`、`video_0054_coverage_01`、`video_0021_coverage_01`、`video_0013_fracture_01`、`video_0103_fracture_01`）全部通过，`l4_verified_by_runtime_report = true`，**`alerts = 0`**（阈值 `0.80`），`min_ncc` 区间 **`0.9982 ~ 0.9999`**。
- **隔离 4-step GPU 冒烟测试**：独立目录 `sft-fold0-v2-video16f-smoke4` 耗时 `112 s`、`train_loss = 0.1592`、峰值显存 `18,013 MiB / 46,068 MiB`、自动封签通过。

---

## 3. 核心配方与训练结果

- **通道与配方**（与 v1 完全同超参，完整配置见 [`qlora_fold0_v2_video16f.yaml`](qlora_fold0_v2_video16f.yaml)）：
  - `modality = video`，`num_frames = 16`，`template = qwen3_vl_nothink`
  - `4-bit bnb` QLoRA + `paged_adamw_8bit` + `bf16` + `gradient_checkpointing = true`
  - `lora_rank = 16`，`lora_alpha = 32`，`lora_dropout = 0.05`，`lora_target = all`
  - `per_device_train_batch_size = 1`，`gradient_accumulation_steps = 8`，`learning_rate = 1e-4`（`cosine`，`warmup_ratio = 0.1`），`num_train_epochs = 3.0`，`seed = 42`
  - `video_max_pixels = 1200000`，`video_min_pixels = 256`，`video_fps = 2.0`，`cutoff_len = 8192`
- **总体训练指标**（[`train_results.json`](train_results.json)）：
  - 完成进度：**3.0 epochs / 357 steps**（2026-12-10 02:47 正常结束；保存 `checkpoint-119`、`checkpoint-238`、`checkpoint-357` 与最终 `adapter/`）
  - 纯训练耗时：**`1:47:55.08`**（`6,475.08 s`，`0.440 samples/s`，`0.055 steps/s`）
  - 全程平均 **`train_loss = 0.0361`**（无 NaN、无梯度爆炸、无 OOM）

| Step | Epoch | Loss | Learning Rate | 累计耗时 |
| ---: | ---: | ---: | ---: | ---: |
| 5 / 357 | 0.042 | 0.1941 | 1.11e-05 | 0:01:12 |
| 30 / 357 | 0.253 | 0.0689 | 8.06e-05 | 0:09:10 |
| 60 / 357 | 0.505 | 0.0419 | 9.87e-05 | 0:18:54 |
| 115 / 357 | 0.968 | 0.0367 | 8.61e-05 | 0:35:03 |
| 120 / 357 | 1.008 | 0.0352 | 8.44e-05 | 0:36:11 |
| 235 / 357 | 1.977 | 0.0260 | 3.21e-05 | 1:11:11 |
| 240 / 357 | 2.017 | 0.0228 | 2.98e-05 | 1:12:51 |
| 355 / 357 | 2.985 | 0.0138 | 2.15e-08 | 1:47:26 |

![Training Loss](training_loss.png)

---

## 4. 产物血缘与权重定位（大权重留在集群不入 Git）

- **远端权重目录**：`ibgua05:/home/liuyang/workspace/code/TensileAgent-Finetune/trains/sft-fold0-v2-video16f/adapter`（总计 **983 MB**，含 `checkpoint-119`、`checkpoint-238`、`checkpoint-357` 及最终 `adapter_model.safetensors` 167 MB）
- **自动封签文件**：[`sft_adapter_provenance.json`](sft_adapter_provenance.json)（已通过 `render_config.py --verify-serve-commands-json --expected-fold 0` 核验）
  - `lora_module_name`: `qwen3vl-fold0-video-16f`
  - `dataset_name`: `tensile_five_label_fold0_v2_video_16f`
  - `adapter_weights_sha256`: `a6ffdde6e421431e8f9a1e8fe99bb5b08834ef3799abc31db1d496046f5cc208`
  - `adapter_config_sha256`: `cc9db29a3e7e08e603d90e2307489531f9fa1dff0bef9fa531b7b9f6b3c3d1ba`
  - `dataset_sha256`: `94414e5beb872cf40a319183e572523861d6f682c6a12f6ee518f211c87bd9ed`
  - `frame_lineage_sha256`: `18c2a80430737659fcfb1b44cc8761b8f40912c2bcbb50881f804dd8bec46121`
  - `yaml_sha256`: `94e0202e0b2e1277ea8898c88a1706073ce2a49996ea9f4ed01b11f7ca46e8c8`
  - `commands_json_sha256`: `fc7e54adf50786029533afd93c8cecf5921cd5d87a5a77c17c0ecb41ddd88de9`
- **对应原分辨率验证归档**：[`docs/eval/runs/20261210-qwen3-vl-8b-sft-fold0-v2-video16f-val69/report.md`](../../../eval/runs/20261210-qwen3-vl-8b-sft-fold0-v2-video16f-val69/report.md)

---

## 5. 本目录归档清单

- [`README.md`](README.md)：本训练归档说明
- [`training_loss.png`](training_loss.png)：LlamaFactory 输出的训练 loss 曲线图
- [`train_results.json`](train_results.json)：总体训练指标
- [`trainer_log.jsonl`](trainer_log.jsonl)：全 72 条训练日志记录（含最终汇总行）
- [`trainer_state.json`](trainer_state.json)：Trainer 状态与完整日志历史
- [`adapter_config.json`](adapter_config.json)：PEFT LoRA 配置
- [`sft_adapter_provenance.json`](sft_adapter_provenance.json)：Fold 0 v2 适配器血缘、合成样本统计与 SHA-256 封签
- [`qlora_fold0_v2_video16f.yaml`](qlora_fold0_v2_video16f.yaml) / [`qlora_fold0_v2_video16f.yaml.commands.json`](qlora_fold0_v2_video16f.yaml.commands.json)：实际执行的 QLoRA 配置与受控启动清单
- [`correspondence_audit.json`](correspondence_audit.json)：6 条代表样本全 16 行 × 5 列 L0–L4 对应性审计报告
