# 时序敏感度诊断工具（Temporal Sensitivity Probe）

**失效条件：** `five-label-input-record/3` 帧记录结构或采样帧数集合（8 / 16 帧）改变；`docs/eval/eval-subset.md` 画幅三档边界（`w_le_200` / `w_200_400` / `w_gt_400`）或最小来源数阈值（3）改变；`eval-test-v1` 封存终测集清单或 `DEC-007` 排除集口径改变；五类标签词表或 `script/five_label_eval/score.py` 评分结构改变。以上任一发生时，本工具与本文档须同步复核。

## 1. 定位与防污染边界

[`script/five_label_eval/temporal_probe.py`](../../script/five_label_eval/temporal_probe.py) 用于诊断基座或微调 VLM 是否真正利用了跨帧时序演化（如 `未断裂 → 发生断裂 → 已断裂`、伸长、颈缩），还是只依赖单帧静态外观捷径。

- **源 L3 帧严格只读**：只读取已落盘的 `manifest.json`、`records.jsonl`（支持 **8 帧与 16 帧**）和 `frames_dir` PNG，在内存中重排或重复帧序列，永不改写磁盘上的原始 PNG。
- **输入安全守卫**：沿用 `infer.py` 的符号链接/路径逃逸拦截、PNG 魔数校验、逐帧 SHA-256 核验、`verify_lineage()` 与 `compute_record_input_id()` 一致性校验，以及 `DEC-007` 排除守卫（`load_dev_exclusions()`）。
- **封存终测集硬拒绝（Fail-Closed）**：在 `plan`、`run`、`compare` 三个子命令中无条件拒绝 `eval-test-v1`（无论通过子集 ID、`split="test_B1"`、314 条候选 ID、21 个来源 ID 还是来源前缀传入），不提供绕过开关。
- **预测身份防混用**：所有探针预测强制使用独立前缀 `input_id = temporal_probe:<mode>:<seed_or_none>:<base_input_id>`，并在同名 `.meta.json` 中记录 `probe_mode`、`probe_seed`、`source_num_frames`、`num_frames` 及每条样本的 `frame_permutation`，确保绝不会与正式 Run A / Run B 产物混淆。

## 2. 支持的 7 种确定性扰动模式

| 模式 | 帧索引序列（基于 0..K-1） | 送入帧数 | 诊断目标 |
| --- | --- | --- | --- |
| `original` | `[0, 1, ..., K-1]` | `K` | 探针基线（与原序一致，但带 `temporal_probe:original:none:` 前缀） |
| `reverse` | `[K-1, ..., 1, 0]` | `K` | 检验时序方向敏感性（时间倒放是否翻转 `发生断裂`） |
| `shuffle` | 确定性有种子错排（derangement，无不动点，且对 `K >= 3` 保证 `!= original` 且 `!= reverse`） | `K` | 检验顺序破坏下的稳健性与时序依赖 |
| `repeat_first` | `[0] * K` | `K` | 仅保留首帧的静态重复坍缩探针 |
| `repeat_mid` | `[K // 2] * K` | `K` | 仅保留中帧的静态重复坍缩探针 |
| `repeat_last` | `[K - 1] * K` | `K` | 仅保留末帧的静态重复坍缩探针 |
| `single_mid` | `[K // 2]` | `1` | 显式标注 `num_frames=1` 的单帧静态探针 |

## 3. 子命令用法

### 3.1 `plan`（零后端干跑，检查扰动计划与帧排列）

```bash
.venv/bin/python -m script.five_label_eval.temporal_probe plan \
  --manifest <scoring_manifest.json> \
  --input-config <records.jsonl> \
  --mode all \
  --probe-seed 42 \
  --verify-frames \
  --output <probe_plan.json>
```

### 3.2 `run`（复用 `FakeBackend` 或 `HttpBackend` 执行探针推理）

```bash
.venv/bin/python -m script.five_label_eval.temporal_probe run \
  --manifest <scoring_manifest.json> \
  --input-config <records.jsonl> \
  --frames-dir <frames_dir> \
  --mode reverse \
  --run-id probe-qwen3-reverse-01 \
  --model-id qwen3-vl-8b \
  --prompt-file <prompt.txt> \
  --backend http \
  --endpoint http://127.0.0.1:8000 \
  --max-pixels 65536 \
  --output <preds_reverse.jsonl>
```

输出文件均为独占写入（`open("x")`），绝不覆盖已有产物，并原子更新 `<output>.meta.json`（HTTP 运行须传入与基线一致的显式 `--max-pixels` 与解码参数）。

### 3.3 `compare`（严格按画幅三档分档对比）

支持直接读取已评分的 `results.json`（`--baseline-results` + `--perturbed-results`），或直接从 `predictions.jsonl` + `--manifest` + `--reviews` 调用官方 `script.five_label_eval.score` 计分后对比：

```bash
.venv/bin/python -m script.five_label_eval.temporal_probe compare \
  --baseline-results <score_original/results.json> \
  --perturbed-results <score_reverse/results.json> <score_repeat_first/results.json> <score_single_mid/results.json> \
  --records <records.jsonl> \
  --output <compare_out_dir>
```

输出 `<compare_out_dir>/comparison.json` 与 `<compare_out_dir>/report.md`，严格按 `(source_type, w_le_200 | w_200_400 | w_gt_400)` 独立报告（不跨档合并准确率、无法判断率或翻转率；某档来源数 `< 3` 或片段数为 `0` 时，Markdown 与 `comparison.json` 均压制全部比例值与差值为 `null` / 仅报计数，仅保留整数计数与个案明细）：

- 计算前逐候选强制校验解包后的基础 `input_id`（基线与各扰动批次一致，且传入 `--records` 时与对应记录的 `input_id` 一致），防止混比不同抽帧数（如 8 帧 vs 16 帧）或不同输入模态；
- 绑定并核验实际生效的 `max_pixels`、处理阶段作用域 `max_pixels_scope` 与解码配置 `decode_config`（`temperature`/`max_tokens`/`top_p`/`seed`）：自动读取同目录 sidecar `.meta.json`，或通过 `--baseline-meta` / `--perturbed-meta` 显式传入，亦兼容 `temporal_probe run` 写入预测行的字段；遵循 `docs/eval/eval-subset.md` §4，非 `fake` 后端必须具备显式正整数 `max_pixels`、显式 `max_pixels_scope`（不再对缺失 `max_pixels_scope` 的旧 HTTP sidecar 自动推断）及一致的规范化 `decode_config`（推荐以 `temporal_probe run --mode original --max-pixels ...` 生成基线，确保 `max_pixels_scope` 与 `decode_config` 均被显式证明；仅 `FakeBackend` 豁免 `max_pixels=null`），两侧不一致或无法验证时均 fail-closed 报错；
- 强校验基线与扰动批次的已尝试样本集合一致（`prediction_status != "unprocessed"`）；若单边中断导致 `unprocessed` 覆盖不一致，直接 fail-closed 报错，防止分母漂移伪造准确率差值（`request_failed` / `timeout` 仍计入同分母并在方向诊断中单列非合法输出）；
- 11 个叶字段逐项的准确率变化（`perturbed - original`）、`无法判断` 率变化与预测翻转率（`flip_rate`）；
- 真值 `断裂状态 = 发生断裂` 片段的定向翻转明细（`发生断裂 → 未断裂 / 已断裂 / 无法判断 / 非法输出`）；
- 静态重复/单帧下的全档坍缩率与动态现象（`伸长`、`颈缩`、`开裂`）由 `是` 坍缩为 `否` / `无法判断` 的统计。
