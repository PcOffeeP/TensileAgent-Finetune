# Fold 0 `Qwen3-VL-8B-Instruct` `video/16f` v3 已断裂 2× 上采样 + 纯拒答配方 QLoRA 训练归档（2026-12-10）

**失效条件：** 当 Fold 0 训练集（`data/splits/three-fold/fold_0_train.json` 扣除 `DEC-007` 后的 58 个干净开发源 / 886 条已确认子视频）、纯拒答与上采样构造（`script/five_label/five_label_sft/build_dataset.py` `--no-image-refusal-count 40 --visual-refusal-count 24 --post-fracture-upsample-factor 2 --refusal-seed 42`）、`Qwen3-VL-8B-Instruct` 基座权重指纹、`LlamaFactory` 锁定提交（`4447137e`）或 QLoRA 配方重新训练并取代本轮 Adapter 时，本目录仅作历史实验记录保留。

---

## 1. 训练目标、边界与执行环境

- **v3 对照实验目标**：针对 Fold 0 v2（[`20261210-qwen3-vl-8b-fold0-v2-video16f`](../20261210-qwen3-vl-8b-fold0-v2-video16f/README.md)）在 `val69` 三个画幅档上的 `已断裂` 召回仍分别为 `w_le_200: 0/2`、`w_200_400: 0/1`、`w_gt_400: 0/1`（训练集仅 61/950 条，占比 `6.4%`）的问题，在**保持全部超参、886 条真实原件与 64 条拒答样本完全不变**的前提下，仅通过 PR #20 新增的 `--post-fracture-upsample-factor 2` 将训练集内已确认的 `已断裂` 样本轻量翻倍（共 1,011 条），验证单纯提升类别梯度权重能否低成本打破各画幅档 `已断裂` 零召回：
  - **886 条真实原件**（58/58 干净 `fold_0_train` 开发源，14,176 张无损 L3 16 帧 PNG，与 `fold_0_val`、`eval-test-v1` 及 `DEC-007` 排除源均零重叠）
  - **61 条 `已断裂` 2× 上采样副本**（`--post-fracture-upsample-factor 2`，`sample_kind = "real_upsample"`，直接复用原件 L3 PNG 不新写图片；`已断裂` 有效训练行由 `61 → 122`，占总训练行 `6.4% → 12.1%`；三档分布：`w_le_200` 49 条 / 21 源、`w_200_400` 8 条 / 4 源、`w_gt_400` 4 条 / 2 源）
  - **24 条合成视觉拒答样本**（`--visual-refusal-count 24`，`--refusal-seed 42`，6 类异常画面 × 4，覆盖 `192×352` / `288×384` / `512×672`，共 384 张合成 PNG）
  - **40 条纯文本无图拒答样本**（`--no-image-refusal-count 40`，`"videos": []`，11 个叶字段全为 `"无法判断"`）
- **训练主机**：课题组计算节点 `cub20`（`10.64.199.70`，单卡 `NVIDIA A40 48 GB`，`CUDA_VISIBLE_DEVICES=0`，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）
- **训练基线代码**：`TensileAgent-Finetune` `main @ b0e67a7`（合入 PR #20），子模块 `LlamaFactory @ 4447137e08c172d7701594b4d1695a6d4a869cbd`
- **基座模型**：`Qwen/Qwen3-VL-8B-Instruct`（与 [DEC-008](../../../decisions/0008-finetune-base-model-and-sft-recipe.md) 锁定指纹一致）
- **软件栈（独立 `vlm-sft` 环境）**：`torch 2.5.1+cu124`、`transformers 4.57.6`、`llamafactory`（锁定 `4447137e`）
- **允许验证范围（DEC-008 §5）**：仅限 `eval-dev-v1 ∩ fold_0_val`（**69 条片段 / 29 个干净验证源**）及未见过分辨率的合成坏视频拒答校验，严禁触碰封存终测集 `eval-test-v1`。

---

## 2. 训练前 L4 帧血缘、纯文本 Collator 掩码与冒烟验真摘要

- **数据集构建与静态强校验（`build_dataset.py`）**：
  - 导出 `tensile_five_label_fold0_v3_video_16f.json`（**1,011 条**，`verified_frame_count = 14,560` 张 PNG 全量 SHA-256 校验通过，上采样副本零额外写图，零预缩放、零 vLLM 网格失配，`max_est_tokens = 7612 / 8192`）。
- **纯 CPU 运行时输入验真（`script.five_label.five_label_sft.verify_runtime_input`）**：
  - 样本通过：**1,011 / 1,011**（`failed_sample_count = 0`；含 `real: 886`、`real_upsample: 61`、`synthetic_visual_refusal: 24`、`synthetic_no_image_refusal: 40`）
  - 对齐守卫：`grid_mismatch = 0`、`truncation = 0`、`timestamps_mismatch = 0`，实测最大 `input_ids` 长度 **`7,574 / 8192`**
  - 40 条纯文本无图样本全部通过真实 `SFTDataCollatorWith4DAttentionMask` 掩码校验（`dummy_tokens_fully_masked = True`），所有 61 条上采样副本独立 L4 输出零路径碰撞。
- **全 16 行 × 5 列 L0–L4 Contact Sheet + NCC 审计（[`correspondence_audit.json`](correspondence_audit.json)）**：
  - 自动选样仅取 6 条真实原件（`video_0066_post_03`、`video_0101_pre_01`、`video_0054_coverage_01`、`video_0021_coverage_01`、`video_0013_fracture_01`、`video_0103_fracture_01`），`l4_verified_by_runtime_report = true`，**`alerts = 0`**（阈值 `0.80`），`min_ncc` 区间 **`0.9983 ~ 0.9999`**。
- **隔离 4-step GPU 冒烟测试**：独立目录 `sft-fold0-v3-video16f-smoke4` 耗时 `210.23 s`（`0:03:30`）、`train_loss = 0.1572`、含 `upsampling` 元信息的自动封签与 `--verify-serve-commands-json` 均通过。

---

## 3. 核心配方与训练结果

- **通道与配方**（与 v1/v2 完全同超参，完整配置见 [`qlora_fold0_v3_video16f.yaml`](qlora_fold0_v3_video16f.yaml)）：
  - `modality = video`，`num_frames = 16`，`template = qwen3_vl_nothink`
  - `4-bit bnb` QLoRA + `paged_adamw_8bit` + `bf16` + `gradient_checkpointing = true`
  - `lora_rank = 16`，`lora_alpha = 32`，`lora_dropout = 0.05`，`lora_target = all`
  - `per_device_train_batch_size = 1`，`gradient_accumulation_steps = 8`，`learning_rate = 1e-4`（`cosine`，`warmup_ratio = 0.1`），`num_train_epochs = 3.0`，`seed = 42`
  - `video_max_pixels = 1200000`，`video_min_pixels = 256`，`video_fps = 2.0`，`cutoff_len = 8192`
- **总体训练指标**（[`train_results.json`](train_results.json)）：
  - 完成进度：**3.0 epochs / 381 steps**（2026-12-10 15:06 正常结束；保存 `checkpoint-127`、`checkpoint-254`、`checkpoint-381` 与最终 `adapter/`）
  - 纯训练耗时：**`1:51:59.89`**（`6,719.89 s`，`0.451 samples/s`，`0.057 steps/s`）
  - 全程平均 **`train_loss = 0.0361`**（零 NaN、最后一次记录于 Step 380 的 `grad_norm = 0.1878`、无 OOM）

| Step | Epoch | Loss | Learning Rate | 累计耗时 |
| ---: | ---: | ---: | ---: | ---: |
| 5 / 381 | 0.040 | 0.2393 | 1.03e-05 | 0:01:31 |
| 30 / 381 | 0.237 | 0.0577 | 7.44e-05 | 0:08:30 |
| 60 / 381 | 0.475 | 0.0457 | 9.92e-05 | 0:17:39 |
| 125 / 381 | 0.989 | 0.0377 | 8.55e-05 | 0:37:00 |
| 130 / 381 | 1.024 | 0.0358 | 8.39e-05 | 0:38:11 |
| 250 / 381 | 1.973 | 0.0210 | 3.25e-05 | 1:13:29 |
| 255 / 381 | 2.008 | 0.0164 | 3.03e-05 | 1:14:54 |
| 380 / 381 | 2.997 | 0.0119 | 8.44e-09 | 1:51:53 |

![Training Loss](training_loss.png)

---

## 4. 产物血缘与权重定位（大权重留在集群不入 Git）

- **远端权重目录**：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/sft-fold0-v3-video16f/adapter`（总计 **985 MB**，含 `checkpoint-127`、`checkpoint-254`、`checkpoint-381` 及最终 `adapter_model.safetensors` 167 MB）
- **自动封签文件**：[`sft_adapter_provenance.json`](sft_adapter_provenance.json)（已通过 `render_config.py --verify-serve-commands-json --expected-fold 0` 核验）
  - `lora_module_name`: `qwen3vl-fold0-video-16f`
  - `dataset_name`: `tensile_five_label_fold0_v3_video_16f`
  - `adapter_weights_sha256`: `98882a659cdc973b823cca1de27dc0645af397341b39447e540a9a3b0335fac0`
  - `adapter_config_sha256`: `68be1ca612d640be4ab34bd0e1d356a79fdb122f368cb6bebd84a6b6d44ebff5`
  - `dataset_sha256`: `ef52e91ba47d839253d4b06dc38f14415448d9d2a0b1ab1355cedb87f6d7342f`
  - `frame_lineage_sha256`: `efa81064ff41daac1e0d62decccca3170332c580d2ed422d913292ef8f0984e2`
  - `yaml_sha256`: `3003e818fd24e893768f01aca57257d9f77c83aacdafcfebd206993800b75f3b`
  - `commands_json_sha256`: `69285ae4bc45f3858d2d49ae418655e463b7b60e3fb5edeb5bdf130d8a57e7c8`
- **对应原分辨率验证归档**：[`docs/eval/runs/20261210-qwen3-vl-8b-sft-fold0-v3-video16f-val69/report.md`](../../../eval/runs/20261210-qwen3-vl-8b-sft-fold0-v3-video16f-val69/report.md)

---

## 5. 本目录归档清单

- [`README.md`](README.md)：本训练归档说明
- [`training_loss.png`](training_loss.png)：LlamaFactory 输出的训练 loss 曲线图
- [`train_results.json`](train_results.json)：总体训练指标
- [`trainer_log.jsonl`](trainer_log.jsonl)：全 77 条训练日志记录（含最终汇总行）
- [`trainer_state.json`](trainer_state.json)：Trainer 状态与完整日志历史
- [`adapter_config.json`](adapter_config.json)：PEFT LoRA 配置
- [`sft_adapter_provenance.json`](sft_adapter_provenance.json)：Fold 0 v3 适配器血缘、上采样与合成样本统计及 SHA-256 封签
- [`qlora_fold0_v3_video16f.yaml`](qlora_fold0_v3_video16f.yaml) / [`qlora_fold0_v3_video16f.yaml.commands.json`](qlora_fold0_v3_video16f.yaml.commands.json)：实际执行的 QLoRA 配置与受控启动清单
- [`correspondence_audit.json`](correspondence_audit.json)：6 条代表样本全 16 行 × 5 列 L0–L4 对应性审计报告
