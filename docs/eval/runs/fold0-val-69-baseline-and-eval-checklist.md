# Fold 0 验证子集（`eval-dev-v1 ∩ fold_0_val`）零样本基线、微调后评测清单与 DEC-005 真实产物取证记录（旧离线 SFT 封存对照组）

> **路线归档声明（2026-12-11，[DEC-009](../../decisions/0009-streaming-4head-jev-route-b.md)）：** 本页记录旧离线五类生成式 Fold 0 QLoRA（v1/v2/v3，已归档于 [`docs/eval/runs/`](README.md)）的验证基线与取证操作，现已封存为论文 Ch3 对照组，**不再作为新主线待执行清单**；新流式四头主线评测请见 [`script/jev_cls/README.md`](../../../script/jev_cls/README.md)。

> **用途与边界**：本页严格遵守 [DEC-008](../../decisions/0008-finetune-base-model-and-sft-recipe.md) §5 三折隔离红线——Fold 0 QLoRA 仅在干净 `fold_0_train`（886 条 / 58 源）训练，**仅在 `eval-dev-v1 ∩ fold_0_val`（69 条 / 29 源）上做验证与配对对照**，绝不在整份 `eval-dev-v1`（210 条）上汇总微调收益，也绝不触碰封存终测集 `eval-test-v1`（314 条 / 21 源）。

**失效条件：** 当 `eval-dev-v1`、`data/splits/three-fold/fold_0_val.json`、`data/sub_video/manifest.json`、评分器 `five-label-score/3` 或 `Qwen3-VL-8B-Instruct` 零样本归档产物发生变更，或 Fold 0 SFT 通道/配置脱离当前 `video_16f` 配方时，本页基线数字与执行命令须重新核对。

---

## 1. Fold 0 验证子集身份与三画幅档分布

由冻结开发评测集 [`data/eval-subsets/eval-dev-v1.json`](../../../data/eval-subsets/eval-dev-v1.json)（210 条 / 87 源，SHA-256 `96ea3a4826dc9307389fee9579dfd0c01842516dad152707c884e4b2dd34fac7`）与 [`data/splits/three-fold/fold_0_val.json`](../../../data/splits/three-fold/fold_0_val.json)（30 源，经 `DEC-007` 排除后有效 29 源）取交集得到 **69 条片段 / 29 个干净来源**（全部 `source_type = real`，与 `fold_0_train` 58 源、`eval-test-v1` 21 源及 `DEC-007` 排除源 `video_0006`/`video_0079` 均零重叠）：

| 画幅档（`width_rule_le200_lt400`） | 片段数 | 来源数 | 断裂真值分母（`发生断裂 + 已断裂`） | 角色构成（`manifest.json`） |
| --- | ---: | ---: | ---: | --- |
| **`w_le_200`**（宽 ≤ 200） | 33 | 14 | 19 | `fracture` 17 · `pre` 10 · `coverage` 3 · `post` 3 |
| **`w_200_400`**（200 < 宽 < 400） | 22 | 8 | 7 | `pre` 13 · `fracture` 6 · `coverage` 2 · `post` 1 |
| **`w_gt_400`**（宽 ≥ 400） | 14 | 7 | 6 | `pre` 7 · `fracture` 5 · `coverage` 1 · `post` 1 |

> 注：三画幅档来源数分别为 `14 / 8 / 7`（均 `≥ 3`），满足 [`docs/eval/eval-subset.md`](../eval-subset.md) §3 报告比例的最低来源数要求；但**个别细分真值类别在档内来源数 `< 3`**（如 `半脆半韧断裂`、`夹持根部`、`开裂`、`界面分离` 等，详见 [`pre-sft-eval-gates-draft.md`](../pre-sft-eval-gates-draft.md) §2），该类细分指标仅报计数与个案。此外，由于 `eval-dev-v1` 本身为分层抽样子集，29 源中有 28 源相对全批次清单为部分抽样（仅 1 源全量入子集），来源级统计口径见 [`pre-sft-eval-gates-draft.md`](../pre-sft-eval-gates-draft.md) §4。

---

## 2. `Qwen3-VL-8B-Instruct` 零样本基线（仅 `eval-dev-v1 ∩ fold_0_val` 69 条，三画幅档独立统计）

以下全部数字于 2026-12-09 直接从本目录既有归档 `results.json` 按上述 69 条 `candidate_id` 切出，并调用 `script.five_label.five_label_eval.score.aggregate(band_samples, "truth")` 逐档独立复算（**严禁跨画幅档合并**）。四组归档在 69 条上的请求状态均为 `success: 69`（`request_failed = 0 / timeout = 0 / unprocessed = 0`）、严格单 JSON 格式合法率 **`69/69 (100.00%)`**、预测组合冲突 **`0`**。

### 2.1 核心指标分档对照（`video_16f` 为 Fold 0 主训练通道）

| 画幅档（片段 / 源 / `frac`） | 零样本 Run（`Qwen3-VL-8B-Instruct`） | 断裂状态准确率（模型 `unc`） | 断裂模式 (`frac`) | 断裂位置 (`frac`) | 断裂现象.伸长（模型 `unc`） | 断裂现象.颈缩 | 五类全对（补充） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`w_le_200`** (`n=33` / 14 源 / `frac=19`) | **`video_16f`**（Fold 0 主对照） | 11/33 (33.33%) (`unc` 3.03%) | 3/19 (15.79%) | 3/19 (15.79%) | 5/33 (15.15%) (`unc` 45.45%) | 16/33 (48.48%) | 1/33 (3.03%) |
| | `video_8f` | 10/33 (30.30%) (`unc` 18.18%) | 3/19 (15.79%) | 3/19 (15.79%) | 7/33 (21.21%) (`unc` 51.52%) | 15/33 (45.45%) | 1/33 (3.03%) |
| | `images_8f` | 11/33 (33.33%) (`unc` 3.03%) | 3/19 (15.79%) | 3/19 (15.79%) | 5/33 (15.15%) (`unc` 45.45%) | 14/33 (42.42%) | 1/33 (3.03%) |
| | `Run B (--no-image)` | 2/33 (6.06%) (`unc` 100.00%) | 3/19 (15.79%) | 3/19 (15.79%) | 8/33 (24.24%) (`unc` 100.00%) | 0/33 (0.00%) | 0/33 (0.00%) |
| **`w_200_400`** (`n=22` / 8 源 / `frac=7`) | **`video_16f`**（Fold 0 主对照） | 14/22 (63.64%) (`unc` 0.00%) | 0/7 (0.00%) | 0/7 (0.00%) | 3/22 (13.64%) (`unc` 9.09%) | 6/22 (27.27%) | 0/22 (0.00%) |
| | `video_8f` | 14/22 (63.64%) (`unc` 0.00%) | 0/7 (0.00%) | 0/7 (0.00%) | 3/22 (13.64%) (`unc` 13.64%) | 6/22 (27.27%) | 0/22 (0.00%) |
| | `images_8f` | 11/22 (50.00%) (`unc` 0.00%) | 0/7 (0.00%) | 0/7 (0.00%) | 3/22 (13.64%) (`unc` 9.09%) | 7/22 (31.82%) | 0/22 (0.00%) |
| | `Run B (--no-image)` | 1/22 (4.55%) (`unc` 100.00%) | 0/7 (0.00%) | 0/7 (0.00%) | 14/22 (63.64%) (`unc` 100.00%) | 9/22 (40.91%) | 0/22 (0.00%) |
| **`w_gt_400`** (`n=14` / 7 源 / `frac=6`) | **`video_16f`**（Fold 0 主对照） | 8/14 (57.14%) (`unc` 0.00%) | 1/6 (16.67%) | 0/6 (0.00%) | 9/14 (64.29%) (`unc` 0.00%) | 10/14 (71.43%) | 3/14 (21.43%) |
| | `video_8f` | 9/14 (64.29%) (`unc` 0.00%) | 0/6 (0.00%) | 0/6 (0.00%) | 9/14 (64.29%) (`unc` 0.00%) | 8/14 (57.14%) | 3/14 (21.43%) |
| | `images_8f` | 9/14 (64.29%) (`unc` 0.00%) | 1/6 (16.67%) | 0/6 (0.00%) | 9/14 (64.29%) (`unc` 0.00%) | 9/14 (64.29%) | 4/14 (28.57%) |
| | `Run B (--no-image)` | 1/14 (7.14%) (`unc` 100.00%) | 0/6 (0.00%) | 0/6 (0.00%) | 0/14 (0.00%) (`unc` 100.00%) | 3/14 (21.43%) | 0/14 (0.00%) |

**零样本 `断裂状态` 逐类召回（SFT 核心提分靶点）**：

- `w_le_200`（`video_16f` / `images_8f` 相同）：`未断裂 11/12`、`发生断裂 0/17`、`已断裂 0/2`、`无法判断 0/2`；
- `w_200_400`：`video_16f` 为 `未断裂 14/14`、`发生断裂 0/6`、`已断裂 0/1`、`无法判断 0/1`（`images_8f` 为 `未断裂 11/14`，其余均为 `0`）；
- `w_gt_400`：`video_16f` 为 `未断裂 7/7`、`发生断裂 1/5`、`已断裂 0/1`、`无法判断 0/1`（`images_8f` 为 `发生断裂 2/5`，其余同上）。

可见零样本在 69 条 Fold 0 验证集上几乎完全拒判 `发生断裂`（逐档 `0/17`、`0/6`、`1/5`）与 `已断裂`（三档均为 `0`），同时导致 `断裂模式`/`断裂位置` 绝大部分输出 `无法判断`；微调后的核心收益应重点观察三画幅档内 `发生断裂` 召回、`断裂模式`/`断裂位置` 准确率及 `伸长`/`颈缩` 的配对提升，同时严防 `未断裂` 误报飙升。

### 2.2 全部 11 个叶字段零样本基线（`video_16f` 主对照 vs `images_8f` vs `Run B`）

#### `w_le_200`（`n=33` / 14 源 / `frac=19`）

| 叶字段 | 人工 `unc` | `video_16f` 准确率（模型 `unc`） | `images_8f` 准确率（模型 `unc`） | `Run B` 准确率（模型 `unc`） |
| --- | --- | --- | --- | --- |
| `断裂状态` | 2/33 (6.06%) | 11/33 (33.33%) (`3.03%`) | 11/33 (33.33%) (`3.03%`) | 2/33 (6.06%) (`100.00%`) |
| `断裂模式` (`frac`) | 16/33 (48.48%) | 3/19 (15.79%) (`100.00%`) | 3/19 (15.79%) (`100.00%`) | 3/19 (15.79%) (`100.00%`) |
| `断裂位置` (`frac`) | 15/33 (45.45%) | 3/19 (15.79%) (`100.00%`) | 3/19 (15.79%) (`100.00%`) | 3/19 (15.79%) (`100.00%`) |
| `异常情况.未夹紧` | 0/33 (0.00%) | 32/33 (96.97%) (`3.03%`) | 27/33 (81.82%) (`18.18%`) | 0/33 (0.00%) (`100.00%`) |
| `异常情况.视频异常` | 0/33 (0.00%) | 27/33 (81.82%) (`3.03%`) | 22/33 (66.67%) (`18.18%`) | 0/33 (0.00%) (`100.00%`) |
| `异常情况.爆炸性断裂` | 0/33 (0.00%) | 32/33 (96.97%) (`3.03%`) | 27/33 (81.82%) (`18.18%`) | 0/33 (0.00%) (`100.00%`) |
| `断裂现象.伸长` | 8/33 (24.24%) | 5/33 (15.15%) (`45.45%`) | 5/33 (15.15%) (`45.45%`) | 8/33 (24.24%) (`100.00%`) |
| `断裂现象.颈缩` | 0/33 (0.00%) | 16/33 (48.48%) (`45.45%`) | 14/33 (42.42%) (`45.45%`) | 0/33 (0.00%) (`100.00%`) |
| `断裂现象.开裂` | 0/33 (0.00%) | 18/33 (54.55%) (`45.45%`) | 18/33 (54.55%) (`45.45%`) | 0/33 (0.00%) (`100.00%`) |
| `断裂现象.界面分离` | 0/33 (0.00%) | 16/33 (48.48%) (`45.45%`) | 15/33 (45.45%) (`45.45%`) | 0/33 (0.00%) (`100.00%`) |
| `断裂现象.断后脱夹` | 0/33 (0.00%) | 32/33 (96.97%) (`3.03%`) | 27/33 (81.82%) (`18.18%`) | 0/33 (0.00%) (`100.00%`) |

#### `w_200_400`（`n=22` / 8 源 / `frac=7`）

| 叶字段 | 人工 `unc` | `video_16f` 准确率（模型 `unc`） | `images_8f` 准确率（模型 `unc`） | `Run B` 准确率（模型 `unc`） |
| --- | --- | --- | --- | --- |
| `断裂状态` | 1/22 (4.55%) | 14/22 (63.64%) (`0.00%`) | 11/22 (50.00%) (`0.00%`) | 1/22 (4.55%) (`100.00%`) |
| `断裂模式` (`frac`) | 14/22 (63.64%) | 0/7 (0.00%) (`100.00%`) | 0/7 (0.00%) (`86.36%`) | 0/7 (0.00%) (`100.00%`) |
| `断裂位置` (`frac`) | 14/22 (63.64%) | 0/7 (0.00%) (`100.00%`) | 0/7 (0.00%) (`86.36%`) | 0/7 (0.00%) (`100.00%`) |
| `异常情况.未夹紧` | 1/22 (4.55%) | 21/22 (95.45%) (`0.00%`) | 21/22 (95.45%) (`0.00%`) | 1/22 (4.55%) (`100.00%`) |
| `异常情况.视频异常` | 2/22 (9.09%) | 19/22 (86.36%) (`0.00%`) | 19/22 (86.36%) (`0.00%`) | 2/22 (9.09%) (`100.00%`) |
| `异常情况.爆炸性断裂` | 1/22 (4.55%) | 21/22 (95.45%) (`0.00%`) | 21/22 (95.45%) (`0.00%`) | 1/22 (4.55%) (`100.00%`) |
| `断裂现象.伸长` | 14/22 (63.64%) | 3/22 (13.64%) (`9.09%`) | 3/22 (13.64%) (`9.09%`) | 14/22 (63.64%) (`100.00%`) |
| `断裂现象.颈缩` | 9/22 (40.91%) | 6/22 (27.27%) (`9.09%`) | 7/22 (31.82%) (`9.09%`) | 9/22 (40.91%) (`100.00%`) |
| `断裂现象.开裂` | 1/22 (4.55%) | 19/22 (86.36%) (`9.09%`) | 16/22 (72.73%) (`9.09%`) | 1/22 (4.55%) (`100.00%`) |
| `断裂现象.界面分离` | 1/22 (4.55%) | 19/22 (86.36%) (`9.09%`) | 16/22 (72.73%) (`9.09%`) | 1/22 (4.55%) (`100.00%`) |
| `断裂现象.断后脱夹` | 1/22 (4.55%) | 21/22 (95.45%) (`0.00%`) | 21/22 (95.45%) (`0.00%`) | 1/22 (4.55%) (`100.00%`) |

#### `w_gt_400`（`n=14` / 7 源 / `frac=6`）

| 叶字段 | 人工 `unc` | `video_16f` 准确率（模型 `unc`） | `images_8f` 准确率（模型 `unc`） | `Run B` 准确率（模型 `unc`） |
| --- | --- | --- | --- | --- |
| `断裂状态` | 1/14 (7.14%) | 8/14 (57.14%) (`0.00%`) | 9/14 (64.29%) (`0.00%`) | 1/14 (7.14%) (`100.00%`) |
| `断裂模式` (`frac`) | 4/14 (28.57%) | 1/6 (16.67%) (`92.86%`) | 1/6 (16.67%) (`85.71%`) | 0/6 (0.00%) (`100.00%`) |
| `断裂位置` (`frac`) | 5/14 (35.71%) | 0/6 (0.00%) (`92.86%`) | 0/6 (0.00%) (`78.57%`) | 0/6 (0.00%) (`100.00%`) |
| `异常情况.未夹紧` | 0/14 (0.00%) | 14/14 (100.00%) (`0.00%`) | 14/14 (100.00%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |
| `异常情况.视频异常` | 0/14 (0.00%) | 14/14 (100.00%) (`0.00%`) | 14/14 (100.00%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |
| `异常情况.爆炸性断裂` | 0/14 (0.00%) | 14/14 (100.00%) (`0.00%`) | 14/14 (100.00%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |
| `断裂现象.伸长` | 0/14 (0.00%) | 9/14 (64.29%) (`0.00%`) | 9/14 (64.29%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |
| `断裂现象.颈缩` | 3/14 (21.43%) | 10/14 (71.43%) (`0.00%`) | 9/14 (64.29%) (`0.00%`) | 3/14 (21.43%) (`100.00%`) |
| `断裂现象.开裂` | 0/14 (0.00%) | 12/14 (85.71%) (`0.00%`) | 13/14 (92.86%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |
| `断裂现象.界面分离` | 0/14 (0.00%) | 14/14 (100.00%) (`0.00%`) | 14/14 (100.00%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |
| `断裂现象.断后脱夹` | 0/14 (0.00%) | 14/14 (100.00%) (`0.00%`) | 14/14 (100.00%) (`0.00%`) | 0/14 (0.00%) (`100.00%`) |

---

## 3. Fold 0 LoRA 训练完成后的标准评测与配对对照执行清单（主集群 `ibgua05` / 备用机 `dell-Precision-3660` 通用）

> **多节点适配说明（2026-12-09）**：
> - **当前 Fold 0 训练集群（`ssh liuyang@10.64.199.65`，主机名 `ibgua05`，4× NVIDIA A40 46 GB）**：在 `/home/liuyang/workspace/code/TensileAgent-Finetune` 执行，设置 `EVAL_PROFILE=gpu-cluster`、`MODEL_DIR` 与该节点 `CMD_JSON` 中 `vllm_serve_lora_command` 所引用的底模路径保持一致（如 `/home/liuyang/workspace/models/Qwen3-VL-8B-Instruct`），`CMD_JSON` 与 `ADAPTER_DIR` **必须同源指向该节点同一次受控 `render_config` + 训练产出的 `.commands.json` 与适配器目录，且不可跨路径搬迁复用**（`--verify-serve-commands-json` 会强校验清单、YAML `output_dir` 与血缘记录的绝对路径和哈希一致）；**因节点为 4 卡共享，启动 Step 1 与 Step 4 的 `vLLM` 服务前须先运行 `nvidia-smi -L` 取空闲卡的 GPU UUID（或明确序号）赋给 `GPU_ID`**，避免把 `nvidia-smi` 数字编号与 CUDA 序号混用。因该节点外部磁盘无法开放扩容，Fold 0 训完后计划迁移至已登记的后续节点 `liuyang@10.64.199.70`（待配免密实探路径后再补对应节点配置块）。
> - **备用训练机（`ssh liuyang@100.70.83.68`，主机名 `dell-Precision-3660`，1× RTX 4090 24 GB）**：在 `/home/liuyang/文档/TensileAgent-Finetune` 执行，使用下方默认的 `EVAL_PROFILE=gpu-train`、`GPU_ID=0`、`MODEL_DIR=/data/models/Qwen3-VL-8B-Instruct` 与该节点配套的 `CMD_JSON` / `ADAPTER_DIR`。
>
> **新节点前置迁移要求（2026-12-09）**：`evaluations/eval-dev-v1/reviews.jsonl` 位于 `.gitignore` 忽略目录、不随 Git 克隆；在 `ibgua05` 等新克隆节点跑 Step 0 前，须先从备用机 `liuyang@100.70.83.68:/home/liuyang/文档/TensileAgent-Finetune/evaluations/eval-dev-v1/reviews.jsonl` 单向拷贝至当前仓库的 `evaluations/eval-dev-v1/reviews.jsonl`，并核对其 SHA-256 严格等于零样本基线 `docs/eval/runs/20261127-qwen3-vl-8b-vllm-video16f-dev-v1/results.json` 中记录的 `1b74705e0a4c36aeb1f911e26d11a5e71eb754c642d3eb3245fe9b18bfffe1d6`（确保 Step 0.2 `build_manifest` 锁出与归档基线完全一致的 69 条 `confirmed` 修订，从而通过 `--require-paired`）。
>
> **前置发现（2026-12-09 实测）**：备用训练机既有 `evaluations/eval-dev-v1-video16f/records_16f.jsonl` 产出较早（2026-11-27），**缺少 `record_schema: "five-label-input-record/3"` 字段**（已被 `script.five_label.frame_correspondence` fail-closed 拒接）。为保证 16 帧评测、`DEC-005` 取证与时序探针全程消费合规的 `five-label-input-record/3`，执行前须先在 CPU 上用 `script.five_label.five_label_eval.frames` 为 69 条验证集重新抽帧落盘（69 × 16 = 1,104 张无损 PNG，纯 CPU 约 2～3 分钟）。

以下变量在所选节点的项目根目录设置（默认填写备用机 `gpu-train` 已备料路径；切至主集群 `ibgua05` 时取消对应注释行并成对替换同次训练的 `CMD_JSON`、`MODEL_DIR` 与 `ADAPTER_DIR`）：

```bash
SFT_PY=/home/liuyang/miniconda3/envs/vlm-sft/bin/python
# --- 备用训练机 dell-Precision-3660 (100.70.83.68) ---
EVAL_PROFILE=gpu-train
GPU_ID=0
MODEL_DIR=/data/models/Qwen3-VL-8B-Instruct
CMD_JSON=evaluations/sft_fold0_full886_20261208/qlora_fold0_video_16f.yaml.commands.json
ADAPTER_DIR=/home/liuyang/文档/TensileAgent-Finetune/trains/sft-fold0-video16f-full886-20261208/adapter
# --- 主训练集群 ibgua05 (10.64.199.65，4× A40 共享卡，建议按 nvidia-smi -L 填空闲卡 GPU UUID；CMD_JSON/MODEL_DIR/ADAPTER_DIR 须来自同次训练) ---
# EVAL_PROFILE=gpu-cluster
# GPU_ID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
# MODEL_DIR=/home/liuyang/workspace/models/Qwen3-VL-8B-Instruct
# CMD_JSON=/home/liuyang/workspace/code/TensileAgent-Finetune/evaluations/sft_fold0_full886_ibgua05/qlora_fold0_video_16f.yaml.commands.json
# ADAPTER_DIR=/home/liuyang/workspace/outputs/sft-fold0-video16f-full886/adapter

RUN_TAG=202612XX-qwen3-vl-8b-sft-fold0-video16f-val69
EVAL_DIR=evaluations/runs/${RUN_TAG}
VAL69_PREP=evaluations/eval-dev-v1-fold0-val69-video16f
```

### Step 0 — 核验人审导出并生成 69 条候选清单、合规 16 帧输入记录与 69 条零样本配对基线切片（纯 CPU）

```bash
mkdir -p "${VAL69_PREP}" "${EVAL_DIR}"

# 0.0 校验基线人审真值导出就位且逐字节一致（新克隆节点须先从备用机单向同步该文件）
echo "1b74705e0a4c36aeb1f911e26d11a5e71eb754c642d3eb3245fe9b18bfffe1d6  evaluations/eval-dev-v1/reviews.jsonl" | sha256sum -c -

# 0.1 确定性导出 eval-dev-v1 ∩ fold_0_val 69 条 candidate_ids，并切出零样本 video_16f 69 条基线 results.json
CUDA_VISIBLE_DEVICES="" ${SFT_PY} - <<'PY'
import json
from pathlib import Path

root = Path(".")
fold0_val = set(json.loads((root / "data/splits/three-fold/fold_0_val.json").read_text())["video_ids"])
eval_dev = json.loads((root / "data/eval-subsets/eval-dev-v1.json").read_text())
manifest = json.loads((root / "data/sub_video/manifest.json").read_text())
c_by_id = {c["candidate_id"]: c for c in manifest["candidates"]}
val69 = [
    cid for cid in eval_dev["candidate_ids"]
    if (c_by_id[cid].get("source_video_id") or c_by_id[cid].get("video_id") or cid.rsplit("_", 2)[0]) in fold0_val
]
assert len(val69) == 69, len(val69)
out_dir = root / "evaluations/eval-dev-v1-fold0-val69-video16f"
(out_dir / "fold0_val69_cids.json").write_text(json.dumps(val69, ensure_ascii=False, indent=2) + "\n")

# 切出同 69 条的历史零样本 video_16f results.json（用于跨版本/多方历史对照；同引擎配对基线在 Step 2.1a 现跑）
base_dir = out_dir / "zero_shot_video16f_val69"
base_dir.mkdir(parents=True, exist_ok=True)
src_dir = root / "docs/eval/runs/20261127-qwen3-vl-8b-vllm-video16f-dev-v1"
base_res = json.loads((src_dir / "results.json").read_text())
base_res["samples"] = [s for s in base_res["samples"] if s["sample"]["candidate_id"] in set(val69)]
assert len(base_res["samples"]) == 69
(base_dir / "results.json").write_text(json.dumps(base_res, ensure_ascii=False, indent=2) + "\n")
for meta_name in ("run_meta.json", "predictions.jsonl.meta.json", "snapshot_identity.json"):
    if (src_dir / meta_name).is_file():
        (base_dir / meta_name).write_bytes((src_dir / meta_name).read_bytes())
print("Prepared fold0_val69_cids.json (69) and sliced zero-shot baseline.")
PY

# 0.2 从同一份人审导出锁定 69 条已确认 review_id 生成评分清单，并生成合规 five-label-input-record/3 16 帧输入记录
# （不可用 manifest_convert 生成的 review_id=null 清单替代，否则 score.py 会将 69 条全部按未审核处理并在 --require-paired 时拒配）
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.build_manifest \
  --reviews evaluations/eval-dev-v1/reviews.jsonl \
  --candidate-ids "${VAL69_PREP}/fold0_val69_cids.json" \
  --manifest-version "eval-dev-v1-fold0-val69" \
  --output "${VAL69_PREP}/manifest-reviewed.json"

CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.frames \
  --profile "${EVAL_PROFILE}" \
  --manifest data/sub_video/manifest.json \
  --candidate-ids "${VAL69_PREP}/fold0_val69_cids.json" \
  --clips-per-record 16 \
  --out-dir "${VAL69_PREP}/frames" \
  --output "${VAL69_PREP}/records_16f.jsonl"
```

### Step 1 — 校验 LoRA 血缘并启动 `vLLM 0.34.0 --enable-lora`（纯系统 `PATH` 红线）

以 `qlora_fold0_video_16f.yaml.commands.json` 内的 `vllm_serve_lora_command` 为基准（先跑 `--verify-serve-commands-json` 守卫防止跨折误挂，再以不含 `vlm-sft/bin/ninja` 的纯净 `PATH` 启动服务）。**默认 `<video>` 原分辨率评测无需追加 `--trust-request-mm-kwargs`，且下方 Step 2 严禁传入 `--max-pixels 1200000`**：

```bash
${SFT_PY} -m script.five_label.five_label_sft.render_config \
  --verify-serve-commands-json "${CMD_JSON}" \
  --expected-fold 0 \
  --expected-adapter-dir "${ADAPTER_DIR}" && \
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
/home/liuyang/miniconda3/envs/vlm-eval/bin/vllm serve \
  "${MODEL_DIR}" \
  --served-model-name Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 18080 \
  --dtype bfloat16 --gpu-memory-utilization 0.88 \
  --max-model-len 12288 --max-num-seqs 1 \
  --enable-lora --max-lora-rank 16 \
  --lora-modules "qwen3vl-fold0-video-16f=${ADAPTER_DIR}" \
  --limit-mm-per-prompt '{"video": 1, "image": 0}' \
  --media-io-kwargs '{"video": {"num_frames": -1, "fps": 2.0}}' \
  --mm-processor-kwargs '{"videos_kwargs": {"do_sample_frames": false, "cap_pixels_per_frame": false}}'
```

> 注（2026-12-09 `vLLM 0.35.0` 实测确认）：`vLLM 0.35.0` 将请求级 `videos_kwargs.max_pixels=1200000` 解释为整段 16 帧视频的总像素上限（实测会将宽画幅样本 `video_0015_coverage_01` 从 `6,198` tokens 压缩至 `1,182` tokens，`w_gt_400` 14/14 条全部受损），与训练侧 `LlamaFactory` 单帧 `video_max_pixels=1200000` 及历史零样本归档（`video_total_pixels=[4096,25165824]`）不等价。**因此 `<video>` Run A 评测必须省略 `--max-pixels`**（仅在确需复现早期压缩版时才需服务端开启 `--trust-request-mm-kwargs` 并传 `--max-pixels`）。Fold 0 首轮同引擎原分辨率配对对照归档见 [`20261209-qwen3-vl-8b-fold0-video16f-fullres-val69/report.md`](20261209-qwen3-vl-8b-fold0-video16f-fullres-val69/report.md)；Fold 0 v2 纯拒答配方训练与全分辨率评测归档见 [`docs/sft/runs/20261210-qwen3-vl-8b-fold0-v2-video16f/README.md`](../../sft/runs/20261210-qwen3-vl-8b-fold0-v2-video16f/README.md) 与 [`20261210-qwen3-vl-8b-sft-fold0-v2-video16f-val69/report.md`](20261210-qwen3-vl-8b-sft-fold0-v2-video16f-val69/report.md)；Fold 0 v3 已断裂 2× 上采样对照训练与全分辨率评测归档见 [`docs/sft/runs/20261210-qwen3-vl-8b-fold0-v3-video16f/README.md`](../../sft/runs/20261210-qwen3-vl-8b-fold0-v3-video16f/README.md) 与 [`20261210-qwen3-vl-8b-sft-fold0-v3-video16f-val69/report.md`](20261210-qwen3-vl-8b-sft-fold0-v3-video16f-val69/report.md)。

### Step 2 — Run A（16f `<video>` 原分辨率同引擎 Base 与 LoRA 推理）、评分与严格配对分档增量报告

```bash
(
set -euo pipefail

# 2.1a 同引擎 Base 原分辨率推理（指向同一 vLLM 端点上的基座 Qwen3-VL-8B-Instruct；严禁传 --max-pixels 1200000）
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.infer \
  --manifest "${VAL69_PREP}/manifest-reviewed.json" \
  --candidate-ids "${VAL69_PREP}/fold0_val69_cids.json" \
  --input-config "${VAL69_PREP}/records_16f.jsonl" \
  --frames-dir "${VAL69_PREP}/frames" \
  --backend http --endpoint http://127.0.0.1:18080/v1 \
  --model-id Qwen3-VL-8B-Instruct \
  --api-model-name Qwen3-VL-8B-Instruct \
  --run-id "${RUN_TAG}-base-fullres" \
  --prompt-file script/five_label/five_label_eval/prompts/five_label_v2.txt \
  --modality video --num-frames 16 \
  --temperature 0.0 --max-tokens 512 \
  --output "${EVAL_DIR}/base_fullres_predictions.jsonl"

# 2.1b 同引擎 LoRA Run A 推理（api-model-name 必须指定 LoRA 模块名 qwen3vl-fold0-video-16f；同样严禁传 --max-pixels 1200000）
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.infer \
  --manifest "${VAL69_PREP}/manifest-reviewed.json" \
  --candidate-ids "${VAL69_PREP}/fold0_val69_cids.json" \
  --input-config "${VAL69_PREP}/records_16f.jsonl" \
  --frames-dir "${VAL69_PREP}/frames" \
  --backend http --endpoint http://127.0.0.1:18080/v1 \
  --model-id qwen3vl-fold0-video-16f \
  --api-model-name qwen3vl-fold0-video-16f \
  --run-id "${RUN_TAG}-runa" \
  --prompt-file script/five_label/five_label_eval/prompts/five_label_v2.txt \
  --modality video --num-frames 16 \
  --temperature 0.0 --max-tokens 512 \
  --output "${EVAL_DIR}/runa_predictions.jsonl"

# 2.2 分别评分并拷贝 .meta.json 供 width_band_report 填充运行身份，同时逐条核验 Base 与 LoRA 均成功且 input_id / 正整数 prompt_tokens 一致
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.score \
  --manifest "${VAL69_PREP}/manifest-reviewed.json" \
  --reviews evaluations/eval-dev-v1/reviews.jsonl \
  --predictions "${EVAL_DIR}/base_fullres_predictions.jsonl" \
  --output "${EVAL_DIR}/base_fullres_score"
cp "${EVAL_DIR}/base_fullres_predictions.jsonl.meta.json" "${EVAL_DIR}/base_fullres_score/predictions.jsonl.meta.json"

CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.score \
  --manifest "${VAL69_PREP}/manifest-reviewed.json" \
  --reviews evaluations/eval-dev-v1/reviews.jsonl \
  --predictions "${EVAL_DIR}/runa_predictions.jsonl" \
  --output "${EVAL_DIR}/runa_score"
cp "${EVAL_DIR}/runa_predictions.jsonl.meta.json" "${EVAL_DIR}/runa_score/predictions.jsonl.meta.json"

CUDA_VISIBLE_DEVICES="" ${SFT_PY} -c '
import json, sys
def load(path):
    with open(path, encoding="utf-8") as f:
        reqs = json.load(f)["requests"]
    out = {}
    for r in reqs:
        cid = r["candidate_id"]
        assert cid not in out, f"{path}: duplicate candidate_id {cid}"
        st = r.get("status")
        assert st == "success", f"{path}: {cid} status={st!r}"
        tok = ((r.get("extra_meta") or {}).get("usage") or {}).get("prompt_tokens")
        assert type(tok) is int and tok > 0, f"{path}: {cid} invalid prompt_tokens={tok!r}"
        out[cid] = (r["input_id"], tok)
    assert len(out) == 69, f"{path}: expected 69 requests, got {len(out)}"
    return out
b, s = load(sys.argv[1]), load(sys.argv[2])
assert b == s, "Base vs LoRA input_id or prompt_tokens mismatch"
print("OK: 69/69 Base vs LoRA success, input_id & positive prompt_tokens exact match")
' "${EVAL_DIR}/base_fullres_predictions.jsonl.meta.json" "${EVAL_DIR}/runa_predictions.jsonl.meta.json"

# 2.3 三画幅档严格配对增量报告（同引擎原分辨率 Base vs SFT Fold 0 video_16f，绝不跨档合并）
# （Step 0.1 切出的历史零样本 ${VAL69_PREP}/zero_shot_video16f_val69 仅用于跨版本/多方历史对照，不得替代同引擎 Base）
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.width_band_report \
  --run "base_zeroshot_fullres=${EVAL_DIR}/base_fullres_score" \
  --run "sft_fold0_video16f=${EVAL_DIR}/runa_score" \
  --baseline base_zeroshot_fullres \
  --require-paired \
  --json-out "${EVAL_DIR}/paired_vs_zeroshot.json" \
  --md-out "${EVAL_DIR}/paired_vs_zeroshot.md"

# 核验配对报告基线确为本次同引擎 Base 运行 ID
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    rep = json.load(f)
assert rep["comparisons"][0]["base_run_id"] == sys.argv[2], rep["comparisons"][0]["base_run_id"]
print("OK: paired report base_run_id =", rep["comparisons"][0]["base_run_id"])
' "${EVAL_DIR}/paired_vs_zeroshot.json" "${RUN_TAG}-base-fullres"
)
```

### Step 3 — 严格配对 Run B（`--no-image` 无图先验防幻觉检查）

```bash
CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.infer \
  --manifest "${VAL69_PREP}/manifest-reviewed.json" \
  --candidate-ids "${VAL69_PREP}/fold0_val69_cids.json" \
  --input-config "${VAL69_PREP}/records_16f.jsonl" \
  --frames-dir "${VAL69_PREP}/frames" \
  --backend http --endpoint http://127.0.0.1:18080/v1 \
  --model-id qwen3vl-fold0-video-16f \
  --api-model-name qwen3vl-fold0-video-16f \
  --run-id "${RUN_TAG}-runb-noimage" \
  --prompt-file script/five_label/five_label_eval/prompts/five_label_v2.txt \
  --modality video --num-frames 16 --no-image \
  --temperature 0.0 --max-tokens 512 \
  --output "${EVAL_DIR}/runb_predictions.jsonl"

CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.score \
  --manifest "${VAL69_PREP}/manifest-reviewed.json" \
  --reviews evaluations/eval-dev-v1/reviews.jsonl \
  --predictions "${EVAL_DIR}/runb_predictions.jsonl" \
  --output "${EVAL_DIR}/runb_score"
cp "${EVAL_DIR}/runb_predictions.jsonl.meta.json" "${EVAL_DIR}/runb_score/predictions.jsonl.meta.json"

CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.width_band_report \
  --run "sft_runb_noimage=${EVAL_DIR}/runb_score" \
  --run "sft_runa_video16f=${EVAL_DIR}/runa_score" \
  --baseline sft_runb_noimage \
  --require-paired \
  --json-out "${EVAL_DIR}/paired_runa_vs_runb.json" \
  --md-out "${EVAL_DIR}/paired_runa_vs_runb.md"
```

### Step 4 — 5 模式时序敏感度探针（防静态捷径必跑项）

> **CLI 边界核实（2026-12-09）**：当前 `script.five_label.five_label_eval.temporal_probe run` 通过 HTTP 发送多图 `image_url` 载荷（暂未提供 `--modality video` 参数），因此跑时序探针前须沿用同一 `CUDA_VISIBLE_DEVICES="${GPU_ID}"` 与 `${MODEL_DIR}` 重启一次允许 16 图输入且开启 `--trust-request-mm-kwargs` 的同 LoRA `vLLM` 服务（`--limit-mm-per-prompt '{"image": 16, "video": 0}' --trust-request-mm-kwargs`），并在报告中注明探针采用 16 帧多图载荷通道。下方直接使用 Step 0.2 生成的 69 条 `${VAL69_PREP}/records_16f.jsonl` 与 `${VAL69_PREP}/frames`（避免 210 条 `eval-dev-v1/frames/records.jsonl` 内嵌的 `eval_subset_id: "eval-dev-v1"` 与 69 条子集清单冲突），且 `--probe-seed 42` 仅在 `shuffle` 模式下传入（其余模式传 `--probe-seed` 会报错）：

```bash
for MODE in original reverse shuffle repeat_first single_mid; do
  SEED_ARGS=()
  if [ "${MODE}" = "shuffle" ]; then SEED_ARGS=(--probe-seed 42); fi

  CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.temporal_probe run \
    --manifest "${VAL69_PREP}/manifest-reviewed.json" \
    --input-config "${VAL69_PREP}/records_16f.jsonl" \
    --frames-dir "${VAL69_PREP}/frames" \
    --candidate-ids "${VAL69_PREP}/fold0_val69_cids.json" \
    --mode "${MODE}" "${SEED_ARGS[@]}" \
    --run-id "${RUN_TAG}-tp-${MODE}" \
    --model-id qwen3vl-fold0-video-16f \
    --api-model-name qwen3vl-fold0-video-16f \
    --prompt-file script/five_label/five_label_eval/prompts/five_label_v2.txt \
    --backend http --endpoint http://127.0.0.1:18080/v1 \
    --temperature 0.0 --max-tokens 512 --max-pixels 16777216 \
    --output "${EVAL_DIR}/tp_${MODE}_predictions.jsonl"

  CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.score \
    --manifest "${VAL69_PREP}/manifest-reviewed.json" \
    --reviews evaluations/eval-dev-v1/reviews.jsonl \
    --predictions "${EVAL_DIR}/tp_${MODE}_predictions.jsonl" \
    --output "${EVAL_DIR}/tp_${MODE}_score"
done

CUDA_VISIBLE_DEVICES="" ${SFT_PY} -m script.five_label.five_label_eval.temporal_probe compare \
  --baseline-results "${EVAL_DIR}/tp_original_score/results.json" \
  --perturbed-results \
    reverse="${EVAL_DIR}/tp_reverse_score/results.json" \
    shuffle="${EVAL_DIR}/tp_shuffle_score/results.json" \
    repeat_first="${EVAL_DIR}/tp_repeat_first_score/results.json" \
    single_mid="${EVAL_DIR}/tp_single_mid_score/results.json" \
  --records "${VAL69_PREP}/records_16f.jsonl" \
  --output "${EVAL_DIR}/tp_compare"
```

*(注：上述 Step 0～Step 4 全链路已于 2026-12-09 在训练机 `/tmp/` 下以 `--backend fake` 完成端到端冒烟验真：`manifest-reviewed.json` 69/69 `confirmed`、`width_band_report --require-paired` 三档配对通过、`temporal_probe compare` 产出含全部 4 种扰动模式的 `comparison.json` 与 `report.md`。)*

---

## 4. `DEC-005` 独立帧对应取证 CLI 首次真实产物实跑记录（2026-12-09）

此前 [`docs/TODO.md`](../../TODO.md) §2 记录 `script/five_label/frame_correspondence/` 尚未在真实运行产物上实跑。2026-12-09 已在训练机（`dell-Precision-3660`，纯 CPU `CUDA_VISIBLE_DEVICES=""`）针对两类真实 `five-label-input-record/3` 产物执行了首次实跑核验，并同步验证了对无 schema 历史记录的 fail-closed 拦截（全部输出目录严格落盘在 Git 仓库之外的 `/tmp/`）：

| 实跑场景 | 消费的真实输入记录 | 抽取样本（覆盖三画幅档 `fracture`） | 仓外输出目录（训练机） | 实测结果与 DEC-005 边界核验 |
| --- | --- | --- | --- | --- |
| **1. 8f 正式评测产物（`eval-dev-v1`）** | `evaluations/eval-dev-v1/frames/records.jsonl`（`five-label-input-record/3`） | `video_0004_fracture_02` (`144×192`, `w_le_200`) · `video_0001_fracture_02` (`222×296`, `w_200_400`) · `video_0012_fracture_01` (`552×736`, `w_gt_400`) | `/tmp/dec005_real_verify_eval8f_20261209` | **Exit 0**：处理 3 条记录，`extracted=24`（L2）、`copied=24`（L3）、`skipped=48`（L1/L0 均因 `basic` 档 `unverified` 跳过且零伪造）；`proof_strength="manual_visual_evidence_only"`、`replaces_full_receipt=false`、`audit_tier="basic"`、`no_frame_level_replay=true` |
| **2. 16f SFT 预抽帧产物（Fold 0 全量 886）** | `evaluations/sft_fold0_full886_20261208/records_16f.jsonl`（`five-label-input-record/3`） | `video_0024_fracture_01` (`174×232`, `w_le_200`) · `video_0003_fracture_01` (`330×440`, `w_200_400`) · `video_0013_fracture_01` (`702×936`, `w_gt_400`) | `/tmp/dec005_real_verify_20261209` | **Exit 0**：处理 3 条记录，`extracted=48`（L2）、`copied=48`（L3）、`skipped=96`（L1/L0 跳过零伪造）；`evidence_manifest.json` 与 `index.md` 均完整写明 DEC-005 证明强度与 `basic` 审计限制 |
| **3. 负向 fail-closed 拦截验证** | `evaluations/eval-dev-v1-video16f/records_16f.jsonl`（2026-11-27 早期无 `record_schema` 文件） | 同场景 1 的 3 条样本 | `/tmp/dec005_real_verify_20261209` | **Exit 2（符合预期拒接）**：报错 `record_schema None != expected 'five-label-input-record/3'`，证实工具对非标准/遗留输入记录执行严格 fail-closed 拦截 |

本次实跑关闭了 `script/five_label/frame_correspondence/`「仅完成合成测试、未在真实产物上验证」的历史留白，同时明确了 §3 Step 0 须先用 `frames.py` 生成合规 `five-label-input-record/3` 16 帧输入记录的工程前置要求。
