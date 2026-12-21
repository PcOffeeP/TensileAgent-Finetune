# `script/five_label/five_label_sft`：双通道三折隔离 SFT 数据准备、帧血缘核验与 QLoRA 配置管线（已封存对照组）

> **路线边界声明（2026-12-11，[DEC-009](../../../docs/decisions/0009-streaming-4head-jev-route-b.md)）：** 本模块服务于**旧离线五类 11 字段生成式 QLoRA 路线**（Fold 0 v1/v2/v3 已归档于 [`docs/eval/runs/`](../../../docs/eval/runs/README.md)），现已封存为论文 Ch3 对比对照组，**不再用于旧 Fold 1/2 或新主线训练**。当前在线因果流式与 Route B 四头 Jev 分类训练主线请见 [`script/streaming_data/README.md`](../../streaming_data/README.md) 与 [`script/jev_cls/README.md`](../../jev_cls/README.md)。

**失效条件：** 当 `docs/decisions/0008-finetune-base-model-and-sft-recipe.md` 变更首轮主基座或 QLoRA 配方、`docs/eval/output-contract.md` / `script/five_label/five_label_eval/score.py` 变更输出契约（`five-label-score/3`）、`script/five_label/five_label_eval/frames.py` 变更 `frame-extract/3` 记录结构、`LlamaFactory` 或 `transformers` 升级改变 `Qwen3VLPlugin` 缩放/占位符/patch 轴序（`gt, gh//m, gw//m, m, m, C, tp, p, p`）、或 `data/splits/three-fold/*.json` / `data/splits/dev-exclusions.json` / `data/roi/manifest.json` 发生结构变更时，本模块的参数、重构轴序与守卫须同步复核。

---

## 1. 功能总览

本模块为 `Qwen3-VL-8B-Instruct` 五类标签 SFT 提供离线数据准备、长度/对齐预检、全链路帧血缘导出（`L0 → L1 → L2 → L3 → L4`）、纯 CPU 运行时输入验真、全 K 帧对照 Contact Sheet 审计与训练/评测配置生成，同时支持两条无损预抽 L3 PNG 通道：

| 通道 | 占位符与数据列 | 训练参数（RTX 4090 QLoRA） | 推理参数（`vLLM 0.34.0`） | 适用场景 |
| --- | --- | --- | --- | --- |
| `images` (`8f`) | `<image>*8 + "\n" + prompt`，`"images": [f0..f7]` | `image_max_pixels=1200000`, `image_min_pixels=65536`, `cutoff_len=8192` | `--max-model-len 8192` | `DEC-008 §3` 锁定 8 帧全分辨率黄金基线（实测峰值 `22,525 MiB`） |
| `video` (`8f`) | `<video>\n + prompt`，`"videos": [[f0..f7]]` | `video_max_pixels=1200000`, `video_min_pixels=256`, `video_fps=2.0`, `cutoff_len=8192` | `--max-model-len 8192` | 原生 `<video>` 8 帧无损预抽帧列表，比特级对齐 |
| `video` (`16f`) | `<video>\n + prompt`，`"videos": [[f0..f15]]` | `video_max_pixels=1200000`, `video_min_pixels=256`, `video_fps=2.0`, `cutoff_len=8192`，单帧面积守卫 `<= 865,000 px` | `--max-model-len 12288` | 原生 `<video>` 16 帧无损预抽帧列表（全量 1,299 `dev_clean` 最大 `804×1072 = 861,888 px` 零预缩放，4090 峰值 `22,643 MiB`；推理 `12288` 实测 `20,613 MiB` 原生覆盖封存测试最大画幅 `924×1232`） |

> **关键对齐与显存护栏**：
> 1. **不把 `system` 塞进 `messages[0]`**：`LlamaFactory` `Qwen3VLPlugin.process_messages`（`mm_plugin.py:2427`）使用 `video_metadata[idx]`；本模块固定生成 2 轮 `[{"role": "user", ...}, {"role": "assistant", ...}]`，与零样本评测 `five_label_v2.txt` 保持一致并避开 `IndexError`。
> 2. **防两段式缩放失配与 4090 OOM 守卫**：`video_max_pixels=1200000` 确保所有 `dev_clean`（`<= 804×1072`）零预缩放、与 `vLLM` 100% 比特级对齐（避免 `865,000` / `900,000` 等中间值 `int()` vs `floor()` 失配）；同时在 `preflight` / `build_dataset` 固化单帧面积守卫 `<= 865,000 px`（16f `<video>`），阻止未来若引入 `>= 924×1232` 开发源静默触发 RTX 4090 反向 OOM。推理侧 `vllm serve` 同步锁定 `--media-io-kwargs '{"video":{"num_frames":-1,"fps":2.0}}'` 与 `--mm-processor-kwargs '{"videos_kwargs":{"do_sample_frames":false,"cap_pixels_per_frame":false}}'`。
> 3. **短片策略**：全量 1,633 条实测 `min(total_frames) = 45`（0 条 `< 16` 帧），坚持 `DEC-006` `evenly_spaced_inclusive` + `fail_closed`（`total_frames < num_frames` 直接报错，且 `video` 通道强制偶数帧避免末帧静默复制）。
> 4. **双环境 `PATH` 隔离（`DEC-008 §2`）**：运行 `vlm-eval` 的 `vllm serve` 时必须使用纯系统 `PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin` 加绝对路径 `/home/liuyang/miniconda3/envs/vlm-eval/bin/vllm`，严禁混入 `vlm-sft/bin/ninja`。

---

## 2. 三折隔离、帧血缘与写保护红线（全部 fail-closed）

对任意目标折 $k \in \{0, 1, 2\}$，导出器与校验器强制执行以下检查，任一违约即中止且不写出任何文件：

1. **当前批次确认身份校验**：复用 `script/five_label/subvideo_review/server.py` 的 `ReviewApp` 与 `ReviewApp.matches`（校核 `revision_sha256`、`review_subject_sha256`、`manifest_sha256`、`clip_sha256`、`label_rules_sha256`、`split_identity_sha256`），仅纳入当前批次最新修订为 `confirmed` 的记录，自动跳过历史隔离记录与 `draft` / `question` / `returned` / 未审记录。
2. **DEC-007 排除守卫**：强制加载 `data/splits/dev-exclusions.json`，排除 `video_0006`、`video_0079` 及其 20 条子视频和 15 条隔离虚拟视频。
3. **零交集断言**：仅从 `fold_{k}_train.json` 扣除 `DEC-007` 后的 **58 个干净开发源**取样，并显式断言导出集与 `fold_{k}_val.json`、`test.json`、`eval-dev-v1 ∩ fold_{k}_val`、`eval-test-v1.json`、`dev-exclusions.json` 交集全为 `∅`。
4. **目标输出严格单 JSON 核验**：每条 `assistant` 目标串经 `script.five_label.five_label_eval.score.extract()` 实时校验，要求 100% `strict_format_valid == True`、`issues == []`、`conflicts == []`。
5. **L3 帧血缘、三节点映射与 `frame_lineage.jsonl`**：非 dry-run 正式导出**强制要求提供 `frames.py` 生成的 `--frames-manifest`（`records*.jsonl`）**，通过 `read_records` 与 `compute_record_input_id` 校验 `input_id` 与三节点 `frame_index_mapping`（`clip_to_model_input` / `clip_to_roi` / `roi_to_original`），显式拒绝旧 v2 schema 与旧字段；同目录输出与 `<dataset>.json` 1:1 对应的 `frame_lineage.jsonl`（明确区分 `verified_*` 与 `derived_*` `derived_planned` 字段，不冒充已验证），并将 `frame_lineage_sha256` 纳入 `build_summary.json` 与 `render_config.py` 启动前哈希校验。
6. **输入输出防撞写与跨折 Adapter 溯源守卫**：所有写盘操作均拒绝符号链接目标、拒绝保留产物撞名、拒绝写入受保护目录、并拒绝覆盖任何输入文件（即使传入 `--overwrite`）；`render_config.py` 通过受控入口 `--run-verified-train` 将启动前洁净目录/数据包核验、训练执行与成功退出（`rc=0`）后的 `sft_adapter_provenance.json` 封签绑定为同一受控流程（不提供可单独对任意目录盖章的后门），并在 `vllm serve` 前串联 `--verify-serve-commands-json`，杜绝跨折错挂或权重被替换的 LoRA Adapter。

---

## 3. 三层帧对应验证体系（`DEC-005` 边界）

| 层级 | 模块 | 作用与保证 |
| --- | --- | --- |
| **第 1 层：血缘导出与静态强校验** | `build_dataset.py` + `render_config.py` | 校验 `frames.py` `input_id` / 三节点 `frame_index_mapping` / PNG SHA-256，产出 `frame_lineage.jsonl` 并锁入 `build_summary.json` 与启动前验证 |
| **第 2 层：纯 CPU 真实模型输入验真** | `verify_runtime_input.py` | 强制 `CUDA_VISIBLE_DEVICES=""`，真实加载 `LlamaFactory` `Qwen3VLPlugin` + `qwen3_vl_nothink` 核验 `grid_thw`、`input_ids <= cutoff_len`、`<\|video_pad\|>`/`<\|image_pad\|>` 与 `<t.t seconds>` 时间戳，并从 `pixel_values` / `pixel_values_videos` 还原全部 K 帧 L4 RGB PNG |
| **第 3 层：全 K 帧 5 列 Contact Sheet + NCC 审计** | `contact_sheet.py` | 渲染**全部 K 行**（8f=8行、16f=16行，绝不截断为 3 帧）× 5 列 `L0 原视频 \| L1 ROI \| L2 子视频 \| L3 预抽 PNG \| L4 模型张量还原图`（无 `--l4-dir` 时降级 4 列），结合 `data/roi/manifest.json` 裁剪/去黑边后计算 64×64 灰度零均值 NCC，低于阈值（默认 `0.80`）标红并写入 `correspondence_audit.json` |

> **DEC-005 边界声明**：第 3 层 Contact Sheet 与 NCC 审计**仅供人工视觉核验与错位预警，不构成 `full` 逐帧机器重放证明**；机器级像素/网格/时间戳证明由第 1 层 SHA-256 血缘与第 2 层真实处理器张量验真共同承担。

---

## 4. 常用命令

### 4.1 离线长度与短片预检（含未来 B3 全量开发集）

```bash
.venv/bin/python -m script.five_label.five_label_sft.preflight \
  --fold 0 --scope all_clean_dev --modality video --num-frames 16 --fail-on-lf-downscale
```

### 4.2 导出 Fold 0 SFT 数据集与 `frame_lineage.jsonl`

```bash
# 本机无 L3 PNG 时的只读 dry-run 核验
.venv/bin/python -m script.five_label.five_label_sft.build_dataset \
  --fold 0 --modality video --num-frames 16 \
  --output-dir /tmp/sft-fold0-video16f-dryrun \
  --allow-missing-frames-dry-run --fail-on-lf-downscale

# 训练机基于 frames.py 产出的 records_16f.jsonl 强校验导出
.venv/bin/python -m script.five_label.five_label_sft.build_dataset \
  --fold 0 --modality video --num-frames 16 \
  --frames-manifest /path/to/l3_16f/records_16f.jsonl \
  --frames-dir /path/to/l3_16f \
  --output-dir trains/sft-fold0-video16f/input \
  --fail-on-lf-downscale
```

Fold 0 v2 可在导出命令末尾追加 `--no-image-refusal-count 40 --visual-refusal-count 24`。前者生成纯文本样本，11 项均答“无法判断”。后者生成六类异常画面，覆盖三个宽度区间，仅“异常情况.视频异常”答“是”。两项数量默认均为 0。`--refusal-seed` 默认 42，用于复现合成帧。同一份 ShareGPT 数据依次收录真实样本、视觉拒答和纯文本拒答。各类数量见 `build_summary.json`。

Fold 0 v3 追加 `--no-image-refusal-count 40 --visual-refusal-count 24 --post-fracture-upsample-factor 2`。倍数默认 1。设为 2 时，每条已确认且“断裂状态”为“已断裂”的训练样本多收录一次，副本排在真实原件之后、拒答样本之前，共用原件的 L3 PNG。可在 `frame_lineage.jsonl` 查到对应原件，在 `build_summary.json` 的 `upsampling` 中核对各宽度区间的增量。

### 4.3 生成 LlamaFactory QLoRA YAML 与配套 vLLM 评测命令（仅生成配置，不启动训练）

`<video>` 全分辨率 vLLM 评测应省略 `--max-pixels`。vLLM 0.35.0 将 `videos_kwargs.max_pixels` 解释为所有视频帧的像素总预算，传入单帧上限会触发额外缩放。

```bash
.venv/bin/python -m script.five_label.five_label_sft.render_config \
  --fold 0 --modality video --num-frames 16 \
  --dataset-dir trains/sft-fold0-video16f/input \
  --train-output-dir trains/sft-fold0-video16f/adapter \
  --output-yaml trains/sft-fold0-video16f/qlora_fold0_video16f.yaml
```

### 4.4 训练机纯 CPU 运行时输入验真与 L4 帧还原（`vlm-sft`）

```bash
CUDA_VISIBLE_DEVICES="" /home/liuyang/miniconda3/envs/vlm-sft/bin/python -m script.five_label.five_label_sft.verify_runtime_input \
  --yaml trains/sft-fold0-video16f/qlora_fold0_video16f.yaml \
  --output-dir trains/sft-fold0-video16f/runtime_verify
```

### 4.5 生成全 K 帧 5 列 Contact Sheet 与 `correspondence_audit.json`

```bash
.venv/bin/python -m script.five_label.five_label_sft.contact_sheet \
  --lineage trains/sft-fold0-video16f/input/frame_lineage.jsonl \
  --l4-dir trains/sft-fold0-video16f/runtime_verify/l4_reconstructed \
  --output-dir trains/sft-fold0-video16f/contact_sheets \
  --sample-count 6 --ncc-mode all --ncc-threshold 0.80
```

---

## 5. Google Colab A100 Pro+ 便携训练与隔离评测工作流（`script/five_label/five_label_sft/colab/`）

在保留 RTX 4090 训练机默认路径 100% 不变的前提下，本模块支持通过环境变量（`TAF_BASE_MODEL_PATH`、`TAF_SFT_PYTHON_BIN`、`TAF_SFT_LLAMAFACTORY_CLI`、`TAF_EVAL_VLLM_BIN`）或 `render_config.py` CLI 参数（`--model-name-or-path`、`--sft-python-bin`、`--llamafactory-cli`、`--vllm-bin`、`--max-steps`、`--disable-shuffling`）在 Google Colab A100 复用同一套防泄漏构造、纯 CPU 运行时验真与 `--run-verified-train` 封签流程：

### 5.1 本机安全打包 L3 帧（强制 DEC-007 + DEC-008 §5 零泄漏守卫）

```bash
# 打包 Fold 0 干净训练集 L3 PNG（任何 eval-test-v1 / fold_0_val / DEC-007 混入即 fail-closed 报错）
.venv/bin/python -m script.five_label.five_label_sft.colab.pack_colab_frames \
  --fold 0 --pack-kind train --num-frames 16 \
  --frames-manifest /path/to/fold0_train_16f/records_16f.jsonl \
  --frames-dir /path/to/fold0_train_16f \
  --output /tmp/colab_fold0_train_16f.tar.gz

# 可选：打包 Fold 0 验证集 L3 PNG（严格限定 eval-dev-v1 ∩ fold_0_val，绝不触碰 eval-test-v1；
# 若源 records_*.jsonl 包含全部 210 条 eval-dev-v1，请附带 --candidate-ids 指定 fold_0_val 子集 JSON 数组）
# 默认 16 帧（直接匹配 colab_sft_eval.ipynb 默认配置 MODALITY="video", NUM_FRAMES=16）：
.venv/bin/python -m script.five_label.five_label_sft.colab.pack_colab_frames \
  --fold 0 --pack-kind eval-dev-val --num-frames 16 \
  --frames-manifest /path/to/eval_dev_16f/records_16f.jsonl \
  --frames-dir /path/to/eval_dev_16f \
  --output /tmp/colab_fold0_eval_dev_val_16f.tar.gz

# 若评测 8 帧通道，请打包 8 帧并在 colab_sft_eval.ipynb Cell 1 将 NUM_FRAMES 改为 8（MODALITY="images" 或 "video"）：
.venv/bin/python -m script.five_label.five_label_sft.colab.pack_colab_frames \
  --fold 0 --pack-kind eval-dev-val --num-frames 8 \
  --frames-manifest /path/to/eval_dev_8f/records_8f.jsonl \
  --frames-dir /path/to/eval_dev_8f \
  --output /tmp/colab_fold0_eval_dev_val_8f.tar.gz
```

上传 `.tar.gz` 到 Google Drive 后：

1. **训练 Notebook**：[`script/five_label/five_label_sft/colab/colab_sft_train.ipynb`](colab/colab_sft_train.ipynb) — 在独立 Colab A100 运行时安装 `DEC-008 §2` 锁定 `vlm-sft` 软件栈与 `LlamaFactory` 锁定提交（`4447137e`），解包并校验 SHA-256，运行 `build_dataset.py`、`render_config.py`（支持 `SMOKE_MAX_STEPS=2` 与 `DISABLE_SHUFFLING=True` 做 2-step 对齐冒烟，或 `SMOKE_MAX_STEPS=None` 做完整轮次）、纯 CPU `verify_runtime_input.py` 与 `--run-verified-train`，最后将 `adapter_model.safetensors`、`adapter_config.json`、`sft_adapter_provenance.json` 与日志同步回 Google Drive。
2. **评测 Notebook**：[`script/five_label/five_label_sft/colab/colab_sft_eval.ipynb`](colab/colab_sft_eval.ipynb) — **独立 Colab 运行时**运行 `vLLM --enable-lora`（不与 `vlm-sft` 环境混装），默认评测 `video/16f`（亦支持在 Cell 1 将 `MODALITY`/`NUM_FRAMES` 切至 `images/8f` 或 `video/8f`，自动按 `get_channel_preset(MODALITY, NUM_FRAMES)` 装配 `--max-model-len`、`--limit-mm-per-prompt`、`--media-io-kwargs` 与 `--mm-processor-kwargs`），从 Google Drive 加载并核验 Adapter `sft_adapter_provenance.json`，严格只在 `eval-dev-v1 ∩ fold_{k}_val`（每折 29 个干净验证源）运行 `script.five_label.five_label_eval.infer --modality <MODALITY> --num-frames <NUM_FRAMES>` + 按三画幅档独立执行 `script.five_label.five_label_eval.score`，同时在运行根目录归档不含跨档 `groups` 的逐样本 `results.json`、`run_meta.json`、`predictions.jsonl.meta.json` 与 `width_band_report.{json,md}`（可直接运行 `.venv/bin/python -m script.five_label.five_label_eval.width_band_report --run base=<RUN_A_DIR> --run cand=<RUN_B_DIR> --compare base:cand --require-paired` 生成严格配对的三档对比增量），绝不触碰 `eval-test-v1.json`。
