# Fold 0 `Qwen3-VL-8B-Instruct` `video/16f` 同引擎原分辨率配对验证报告（`eval-dev-v1 ∩ fold_0_val` 69 条：Base 零样本 vs Fold 0 Ep3 SFT）

> **隔离与统计口径红线**：本报告严格遵守 [DEC-008](../../../decisions/0008-finetune-base-model-and-sft-recipe.md) §5 与 [`docs/eval/eval-subset.md`](../../eval-subset.md) §3——仅在 **`eval-dev-v1 ∩ fold_0_val`（69 条片段 / 29 个未参与训练的干净源，全部 `real`）** 上评测，严禁跨三画幅档（`w_le_200` / `w_200_400` / `w_gt_400`）合并任何标签指标，全程零触碰封存终测集 `eval-test-v1`。

**失效条件：** 当 Fold 0 训练权重（[`docs/sft/runs/20261209-qwen3-vl-8b-fold0-video16f/`](../../../sft/runs/20261209-qwen3-vl-8b-fold0-video16f/README.md)）、评测子集 `eval-dev-v1 ∩ fold_0_val`、评分器 `five-label-score/3` 或 `vLLM` `<video>` 推理输入契约变更时，本报告结论与归档数据须重新生成。

---

## 1. 背景与核心结论

在首轮归档（[`20261209-qwen3-vl-8b-sft-fold0-video16f-val69/report.md`](../20261209-qwen3-vl-8b-sft-fold0-video16f-val69/report.md)）中，三轮 SFT Run A 沿用旧清单传入 `--max-pixels 1200000`，被 `vLLM 0.35.0` 解释为 16 帧**整段视频总像素上限**，导致中宽画幅（尤其 `w_gt_400` 全部 `14/14` 条）被显著下采样，无法直接与历史零样本归档剥离预处理差异。

本次在同一台 `vLLM 0.35.0` 实例上**取消 `--max-pixels` 请求级覆盖**（还原模型原生 `video_total_pixels=[4096, 25165824]` 与 `cap_pixels_per_frame=false`，对齐 `LlamaFactory` 训练侧分辨率），对 **Base 零样本（`Qwen3-VL-8B-Instruct`）** 与 **Fold 0 Epoch 3 LoRA（`qwen3vl-fold0-video-16f`）** 执行严格同引擎、同预算、同分辨率配对重测，核心发现如下：

1. **视觉输入预算 100% 逐条对齐，消除了预处理混杂**：
   - `base_zeroshot_fullres` 与 `sft_ep3_fullres` 在全部三画幅档均 `100%` 请求成功与严格单 JSON 合法（`w_le_200: 33/33`、`w_200_400: 22/22`、`w_gt_400: 14/14`），`max_pixels=null`，且逐条 `prompt_tokens` 100% 完全一致（三档零差异）；
   - 与旧压缩版（`max_pixels=1200000`）相比，`w_le_200` 像素本未超限（`0/33` 变化，保持 `[838, 1062]`）；`w_200_400` 有 `17/22` 条恢复至 `[1182, 2214]`；`w_gt_400` 全部 `14/14` 条恢复至 `[2446, 6198]`（如 `video_0015_coverage_01` 由 `1,182` 恢复至 `6,198`）。
2. **宽画幅（`w_gt_400`）恢复原分辨率后，Fold 0 Ep3 权重净收益明显扩大**：
   - 相对同引擎原分辨率 Base：`断裂状态` **`71.43% (10/14)` vs `57.14% (8/14)`（`+14.29 pp`）**（`发生断裂` 召回 `3/5` vs Base `1/5`，`未断裂` 保持 `7/7` 零误报）、`断裂模式` `50.00% (3/6)`（`+33.33 pp`）、`断裂位置` **`50.00% (3/6)`（`+50.00 pp`）**、`五类全对` **`35.71% (5/14)`（`+14.29 pp`）**；
   - 相对旧压缩版 Ep3（`1200k`）：`w_gt_400` `断裂状态` `+7.14 pp`（多召回 `video_0014_fracture_01`）、`断裂位置` `+16.67 pp`、`五类全对` `+7.14 pp`；证明后续评测（含 Fold 0 v2）**必须省略 `--max-pixels 1200000`**。
3. **窄画幅（`w_le_200`）保持稳健净增益**：
   - `断裂状态` **`51.52% (17/33)` vs Base `33.33% (11/33)`（`+18.18 pp`）**，`发生断裂` 召回 `5/17` vs Base `0/17`，`未断裂` 保持 `12/12` 零误报；`断裂现象.伸长` `42.42% (14/33)`（`+27.27 pp`），`断裂现象.颈缩` `87.88% (29/33)`（`+39.39 pp`），`五类全对` `12.12% (4/33)`（`+9.09 pp`）。
4. **排除了「分辨率背锅」的假设——三项结构性短板在原分辨率下依然存在（直接确认 Fold 0 v2 改造方向）**：
   - **`w_200_400` 误报全部集中于单一源视频 `video_0068`**：本档 `断裂状态` 为 `63.64% (14/22)`（与 Base `14/22` 持平，但 Base 系 22 条全猜 `未断裂`、`发生断裂` 召回 `0/6`，而 Ep3 `发生断裂` 召回 `4/6`）；`未断裂` 误报由旧压缩版 `5/14` 略降至 `4/14`（`video_0068_pre_01/02/03/04`），其余 `w_le_200`（`0/12`）、`w_200_400` 其他 7 源及 `w_gt_400`（`0/7`）对 `未断裂` 均为零误报；同时本档恢复原分辨率后 `断裂模式`（`5/7 → 4/7`）、`断裂位置`（`4/7 → 3/7`）与 `伸长`（`9/22 → 6/22`）较压缩版小幅回落；
   - **`已断裂` 三档召回依然均为 0**：`w_le_200: 0/2`（`video_0059_post_01 → 未断裂`、`video_0075_post_01 → 发生断裂`）、`w_200_400: 0/1`（`video_0022_post_03 → 未断裂`）、`w_gt_400: 0/1`（`video_0099_post_02 → 发生断裂`），预测与压缩版逐条一致；
   - **拒答能力退化（`断裂状态` 模型 `unc` 三档均为 0）**：`w_le_200: 0/33`（人工 `unc` `2/33`）、`w_200_400: 0/22`（人工 `unc` `1/22`）、`w_gt_400: 0/14`（人工 `unc` `1/14`，含 `6,198` tokens 高清 `video_0015_coverage_01`），印证须在 Fold 0 v2 中优先补齐无画面/不可判拒答负样本。

---

## 2. 评测环境、输入对齐与运行身份

- **评测主机与引擎**：`ibgua05`（单卡 `NVIDIA A40 48 GB`，`GPU 0`，评测结束后立即停服并核实显存归零），独立 `vlm-eval` 环境（`Python 3.12`、`vLLM 0.35.0`、`torch 2.14.0+cu130`、`transformers 5.25.1`，纯系统 `PATH` 隔离、零 `llamafactory`）。
- **单实例服务参数（严格对齐 `qlora_fold0_video16f.yaml.commands.json`）**：
  - 基座：`/home/liuyang/workspace/models/Qwen3-VL-8B-Instruct`（`--served-model-name Qwen3-VL-8B-Instruct`）
  - LoRA 适配器：`qwen3vl-fold0-video-16f=/home/liuyang/workspace/code/TensileAgent-Finetune/trains/sft-fold0-video16f/adapter`（启动前已通过 `render_config.py --verify-serve-commands-json --expected-fold 0` 核验）
  - 多模态配置：`--limit-mm-per-prompt '{"video": 1, "image": 0}'`、`--media-io-kwargs '{"video": {"num_frames": -1, "fps": 2.0}}'`、`--mm-processor-kwargs '{"videos_kwargs": {"do_sample_frames": false, "cap_pixels_per_frame": false}}'`；推理脚本省略 `--max-pixels`（无请求级覆盖）。
- **Prompt 与输入身份**：
  - `prompt_id`: `prompt@sha256:cf299d672281e12ea5f3964bb08ffbe2d237e1dfad3503861e7e21a5872cc4cf`（`script/five_label/five_label_eval/prompts/five_label_v2.txt`）
  - 解码参数：`temperature=0.0, max_tokens=512, top_p=null, seed=null`
  - 逐档视觉 `prompt_tokens` 核验（`base_zeroshot_fullres` 与 `sft_ep3_fullres` 逐条完全一致）：

| 画幅档 | 片段数 / 来源数 | 旧压缩版 (`max_pixels=1200000`) `prompt_tokens` 区间 | 本次原分辨率 (`max_pixels=null`) `prompt_tokens` 区间 | Token 发生恢复的片段数 |
| --- | ---: | --- | --- | ---: |
| `w_le_200`（宽 ≤ 200） | 33 / 14 | `[838, 1062]` | `[838, 1062]` | `0/33` |
| `w_200_400`（200 < 宽 < 400） | 22 / 8 | `[1182, 1182]` | `[1182, 2214]` | `17/22` |
| `w_gt_400`（宽 ≥ 400） | 14 / 7 | `[1182, 1182]` | `[2446, 6198]` | `14/14` |

- **请求状态与严格单 JSON 合法率**：两轮运行在三画幅档均为 `success: 33 / 22 / 14`（`failed=0, timeout=0, unprocessed=0`），严格单 JSON 合法率三档均为 `100.00%`（`33/33`、`22/22`、`14/14`）。

---

## 3. 三画幅档严格配对对照表（独立分档，不跨档合并）

完整 11 个叶字段逐档数值与增量见 [`paired_fullres_sft_vs_base.md`](paired_fullres_sft_vs_base.md) 与四方对照 [`paired_4way_fullres_vs_prev.md`](paired_4way_fullres_vs_prev.md)。

### 3.1 `w_le_200`（宽 ≤ 200：`n = 33`，14 源，断裂分母 `19`）

| 运行版本 | `断裂状态` | `断裂模式` (`frac`) | `断裂位置` (`frac`) | `断裂现象.伸长` | `断裂现象.颈缩` | `五类全对`（补充） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prev_zeroshot_nov27`（历史零样本） | 33.33% (11/33) | 15.79% (3/19) | 15.79% (3/19) | 15.15% (5/33) | 48.48% (16/33) | 3.03% (1/33) |
| **`base_zeroshot_fullres`（同引擎 Base）** | 33.33% (11/33) | 15.79% (3/19) | 15.79% (3/19) | 15.15% (5/33) | 48.48% (16/33) | 3.03% (1/33) |
| `sft_ep3_compressed1200k`（旧压缩 Ep3） | 51.52% (17/33) | 26.32% (5/19) | 36.84% (7/19) | 39.39% (13/33) | 87.88% (29/33) | 12.12% (4/33) |
| **`sft_ep3_fullres`（同引擎原分辨率 Ep3）** | **51.52% (17/33)** | **26.32% (5/19)** | **36.84% (7/19)** | **42.42% (14/33)** | **87.88% (29/33)** | **12.12% (4/33)** |
| **净增益 Δ（`sft_ep3_fullres - base_zeroshot_fullres`）** | **`+18.18 pp`** | **`+10.53 pp`** | **`+21.05 pp`** | **`+27.27 pp`** | **`+39.39 pp`** | **`+9.09 pp`** |

### 3.2 `w_200_400`（200 < 宽 < 400：`n = 22`，8 源，断裂分母 `7`）

| 运行版本 | `断裂状态` | `断裂模式` (`frac`) | `断裂位置` (`frac`) | `断裂现象.伸长` | `断裂现象.颈缩` | `五类全对`（补充） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prev_zeroshot_nov27`（历史零样本） | 63.64% (14/22) | 0.00% (0/7) | 0.00% (0/7) | 13.64% (3/22) | 27.27% (6/22) | 0.00% (0/22) |
| **`base_zeroshot_fullres`（同引擎 Base）** | 63.64% (14/22) | 0.00% (0/7) | 0.00% (0/7) | 13.64% (3/22) | 27.27% (6/22) | 0.00% (0/22) |
| `sft_ep3_compressed1200k`（旧压缩 Ep3） | 59.09% (13/22) | 71.43% (5/7) | 57.14% (4/7) | 40.91% (9/22) | 45.45% (10/22) | 9.09% (2/22) |
| **`sft_ep3_fullres`（同引擎原分辨率 Ep3）** | **63.64% (14/22)** | **57.14% (4/7)** | **42.86% (3/7)** | **27.27% (6/22)** | **45.45% (10/22)** | **4.55% (1/22)** |
| **净增益 Δ（`sft_ep3_fullres - base_zeroshot_fullres`）** | **`+0.00 pp`** | **`+57.14 pp`** | **`+42.86 pp`** | **`+13.64 pp`** | **`+18.18 pp`** | **`+4.55 pp`** |

### 3.3 `w_gt_400`（宽 ≥ 400：`n = 14`，7 源，断裂分母 `6`）

| 运行版本 | `断裂状态` | `断裂模式` (`frac`) | `断裂位置` (`frac`) | `断裂现象.伸长` | `断裂现象.颈缩` | `五类全对`（补充） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prev_zeroshot_nov27`（历史零样本） | 57.14% (8/14) | 16.67% (1/6) | 0.00% (0/6) | 64.29% (9/14) | 71.43% (10/14) | 21.43% (3/14) |
| **`base_zeroshot_fullres`（同引擎 Base）** | 57.14% (8/14) | 16.67% (1/6) | 0.00% (0/6) | 57.14% (8/14) | 64.29% (9/14) | 21.43% (3/14) |
| `sft_ep3_compressed1200k`（旧压缩 Ep3） | 64.29% (9/14) | 50.00% (3/6) | 33.33% (2/6) | 64.29% (9/14) | 57.14% (8/14) | 28.57% (4/14) |
| **`sft_ep3_fullres`（同引擎原分辨率 Ep3）** | **71.43% (10/14)** | **50.00% (3/6)** | **50.00% (3/6)** | **64.29% (9/14)** | **57.14% (8/14)** | **35.71% (5/14)** |
| **净增益 Δ（`sft_ep3_fullres - base_zeroshot_fullres`）** | **`+14.29 pp`** | **`+33.33 pp`** | **`+50.00 pp`** | **`+7.14 pp`** | **`-7.14 pp`** | **`+14.29 pp`** |

---

## 4. `断裂状态` 逐档混淆矩阵关键项与分辨率变化明细

### 4.1 逐档召回与 `未断裂` 误报对比

| 运行版本 | `w_le_200`（`发生断裂` / `未断裂` / 误报 / `已断裂` / `无法判断`） | `w_200_400`（`发生断裂` / `未断裂` / 误报 / `已断裂` / `无法判断`） | `w_gt_400`（`发生断裂` / `未断裂` / 误报 / `已断裂` / `无法判断`） |
| --- | --- | --- | --- |
| `base_zeroshot_fullres` | `0/17` · `11/12` · 误报 `0`（1 条判 `无法判断`） · `0/2` · `0/2` | `0/6` · `14/14` · 误报 `0` · `0/1` · `0/1` | `1/5` · `7/7` · 误报 `0` · `0/1` · `0/1` |
| `sft_ep3_compressed1200k` | `5/17` · `12/12` · 误报 `0` · `0/2` · `0/2` | `4/6` · `9/14` · 误报 `5` · `0/1` · `0/1` | `2/5` · `7/7` · 误报 `0` · `0/1` · `0/1` |
| **`sft_ep3_fullres`** | **`5/17` · `12/12` · 误报 `0` · `0/2` · `0/2`** | **`4/6` · `10/14` · 误报 `4` · `0/1` · `0/1`** | **`3/5` · `7/7` · 误报 `0` · `0/1` · `0/1`** |

*(注：本表「误报」指真值 `未断裂` 被误判为 `发生断裂` 或 `已断裂`；`sft_ep3_fullres` 在 `w_200_400` 的 4 条误报分别为 `video_0068_pre_01/03/04 → 发生断裂` 与 `video_0068_pre_02 → 已断裂`。)*

### 4.2 `sft_ep3_compressed1200k → sft_ep3_fullres` 在 `断裂状态` 上的全部逐条翻转

- **`w_le_200`**：0 条翻转（token 预算未变）。
- **`w_200_400`**（全部发生在 `video_0068`，token `1182 → 2214`）：
  - **转对（3 条）**：`video_0068_pre_05`、`video_0068_pre_08`、`video_0068_pre_09`（真值 `未断裂`：`发生断裂 → 未断裂`）；
  - **转错（2 条）**：`video_0068_pre_01`、`video_0068_pre_03`（真值 `未断裂`：`未断裂 → 发生断裂`）；
  - **错转错（1 条）**：`video_0068_pre_02`（真值 `未断裂`：`发生断裂 → 已断裂`）。
- **`w_gt_400`**：
  - **转对（1 条）**：`video_0014_fracture_01`（真值 `发生断裂`，token `1182 → 2694`：`未断裂 → 发生断裂`）；
  - **错转错（1 条）**：`video_0015_coverage_01`（真值 `无法判断`，token `1182 → 6198`：`未断裂 → 发生断裂`）。

---

## 5. 本目录归档文件清单

- [`report.md`](report.md)：本同引擎原分辨率配对验证报告
- [`paired_fullres_sft_vs_base.md`](paired_fullres_sft_vs_base.md) / [`paired_fullres_sft_vs_base.json`](paired_fullres_sft_vs_base.json)：同引擎原分辨率 `base_zeroshot_fullres` vs `sft_ep3_fullres` 严格配对分档报告
- [`paired_4way_fullres_vs_prev.md`](paired_4way_fullres_vs_prev.md) / [`paired_4way_fullres_vs_prev.json`](paired_4way_fullres_vs_prev.json)：历史零样本、同引擎原分辨率 Base、旧压缩 Ep3 与原分辨率 Ep3 四方严格配对分档报告
- `meta/`：两份推理元信息 [`base_fullres_predictions.jsonl.meta.json`](meta/base_fullres_predictions.jsonl.meta.json) 与 [`sft_ep3_fullres_predictions.jsonl.meta.json`](meta/sft_ep3_fullres_predictions.jsonl.meta.json)（原始逐样本 `results.json`、`predictions.jsonl` 与 `vllm_fullres.log` 留存于集群 `ibgua05:/home/liuyang/workspace/code/TensileAgent-Finetune/evaluations/runs/20261209-qwen3-vl-8b-fold0-video16f-fullres-val69/`）
