# B3 分层覆盖率看板、`pre` 队列推荐与防漂移抽检工具

**失效条件：** `data/sub_video/manifest.json` 候选结构、`data/subvideo-review/reviews.json` 修订协议（`tensile-subvideo-human-review/2`）、`docs/label.md` 五类 11 项标签体系、`data/splits/dev-exclusions.json`（DEC-007）、`data/splits/three-fold/*.json` 三折划分、`data/eval-subsets/eval-test-v1.json` 冻结终测集、`script/five_label/five_label_eval/frames.py:size_bucket` 画幅三档判据，或 `docs/eval/eval-subset.md` §3 小样本禁报比例规则任一发生变化时，本文档与 [`script/five_label/subvideo_review/b3_coverage.py`](../script/five_label/subvideo_review/b3_coverage.py) 的口径须同步复核。

---

## 1. 定位与硬性隔离边界

[`script/five_label/subvideo_review/b3_coverage.py`](../script/five_label/subvideo_review/b3_coverage.py) 是面向 B3 人工审核推进阶段的**严格只读**分析与队列辅助 CLI，承接 [`docs/TODO.md`](TODO.md) §6 的分层覆盖监控、`pre` 片段分层审核排期与「建立防漂移抽检记录」需求。

- **严格只读 `data/`**：单次字节读取计算摘要与解析（防并发替换导致摘要与统计错位），不写任何锁文件、不改写 `reviews.json` / `manifest.json` / 划分文件 / `docs/label.md`。输出守卫默认拒绝：
  - 写入项目 `data/` 目录（含相对/绝对路径解析）；
  - 含 `..` 路径回溯分量、符号链接目标或符号链接祖先目录；
  - 覆盖任一已读取输入文件或与其共享 inode 的硬链接（即使传入 `--overwrite` 也拒绝）；
  - 未传 `--overwrite` 时覆盖已存在文件（启用 `--overwrite` 时在已验证目录内经原子临时文件 `os.replace` 替换，不原地 `O_TRUNC` 截断）。
- **权威身份复用**：直接复用 [`script/five_label/subvideo_review/server.py`](../script/five_label/subvideo_review/server.py) 的 `ReviewApp` 与 `ReviewApp.matches()`（联合核验 `revision_sha256`、`review_subject_sha256`、`manifest_sha256`、`clip_sha256`、`source_id`、`source_type`、`split_identity_sha256`、`label_rules_sha256`），明确分列 `confirmed` / `unreviewed` / `draft` / `question` / `returned`，将历史批次或身份不符的修订单列隔离、绝不计入有效进度。
- **DEC-007 零双计**：通过 [`script/five_label/five_label_eval/exclusions.py`](../script/five_label/five_label_eval/exclusions.py) 的 `load_dev_exclusions()` 加载 `data/splits/dev-exclusions.json`，严格将排除源（`video_0006`、`video_0079` 及其 20 条衍生子视频）与干净开发集分离统计，确保 `clean_dev + dec007_excluded_dev + sealed_test == all_manifest_active`。
- **封存测试集隔离**：加载 `data/splits/three-fold/*.json` 与 `data/eval-subsets/eval-test-v1.json`，确保固定封存测试集（`test` / `eval-test-v1`）绝不混入开发覆盖率统计或 `recommend-pre` 训练队列推荐。
- **画幅三档与小样本规则同源**：画幅分档直接复用 `script.five_label.five_label_eval.frames.size_bucket`（`w_le_200`: 宽 ≤ 200；`w_200_400`: 200 < 宽 < 400；`w_gt_400`: 宽 ≥ 400）；11 个叶字段复用 `script.five_label.five_label_eval.score`（`FIELDS`、`flatten`、`allowed`）；严格执行 [`docs/eval/eval-subset.md`](eval/eval-subset.md) §3（来源数 `< 3` 或片段数为 `0` 时，JSON 比率字段置 `null`，Markdown 只报计数与个案、不出现百分比/比率）。

---

## 2. 子命令与常用示例

所有子命令均支持 `--reviews <path>` 只读指定外部 `reviews.json` 快照（无需复制），并支持 `--output-dir <dir>` 或 `--output-json <path>` / `--output-md <path>`（不传输出路径时仅向标准输出打印 Markdown，零落盘）。

### 2.1 `coverage` — B3 分层覆盖率看板

统计目标范围内的干净进度 vs DEC-007 排除进度、`role × width_band` 覆盖矩阵、全部 11 个叶字段 × 取值 × 画幅三档分布（标记 0 片段或 `< 3` 来源稀疏单元格），以及逐来源就绪度（非 `pre` 剩余 vs `pre` 剩余）。

```bash
# 默认查看 fold_0_train（干净 58 源 vs DEC-007 排除 1 源）
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage coverage \
  --fold 0 --split train \
  --output-dir /tmp/b3_dashboard

# 查看全部干净开发集（87 干净源 vs 2 排除源）
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage coverage \
  --scope all_clean_dev \
  --output-dir /tmp/b3_dashboard

# 只读检查外部 reviews.json 快照（绝不修改原文件）
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage coverage \
  --fold 0 --split train \
  --reviews /path/to/reviews.json \
  --output-dir /tmp/b3_dashboard
```

### 2.2 `recommend-pre` — `fold_{k}_train` 分层 `pre` 审核队列推荐

仅面向干净 `fold_{k}_train` 中状态为 `unreviewed` 的 `pre` 片段（硬拒绝 `--split val` / `test` / `all`、DEC-007 排除源与非 `unreviewed` 片段），按四级优先级确定性生成待审清单：

1. **最大化干净来源覆盖**：优先从「已确认 + 已分配 `pre` 最少」的来源轮转抽取；
2. **均衡画幅三档**：在同梯队来源中优先补齐当前 `pre` 计数最低的画幅档（`w_le_200` / `w_200_400` / `w_gt_400`）；
3. **同源时间跨度分散**：同源按 `(start_frame, end_frame, start_time, end_time, sequence)` 排序，基于窗口时间区间重叠与中点距离 `(1 - IoU) + |mid_a - mid_b| / span`（无时间戳时回退到归一化序位差）做最大最小分散挑选，优先覆盖非重叠且远离已确认片段的时间窗口；
4. **按来源聚簇输出**：最终队列按 `source_id` 分组、同源按时间序排列，贴合审核 UI 连续看片流程。

```bash
# 将 fold_0_train 干净 pre 补到目标总量 200 条（默认 --seed 20261201）
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage recommend-pre \
  --fold 0 --target-pre-total 200 \
  --output-dir /tmp/b3_dashboard

# 或按增量条数抽取，并限制每源（已确认 + 推荐）最多 4 条 pre
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage recommend-pre \
  --fold 0 --add-count 60 --max-per-source 4 --seed 20261201 \
  --output-dir /tmp/b3_dashboard
```

### 2.3 `drift-sample` 与 `drift-diff` — 防漂移盲审抽检与差异对比

承接 [`docs/TODO.md`](TODO.md) §6「建立防漂移抽检记录」：

- **`drift-sample`**：从当前 `confirmed` 片段按 `role × width_band` 分层并最大化来源多样性确定性抽取复核样本（默认 `--scope dev_clean`、`--count 24`、`--seed 20261201`、`--blind`）。所有 scope 严禁包含 DEC-007 排除源；`test` 默认排除，仅在显式指定 `--scope all_confirmed` 时纳入。默认 `--blind` 模式在 `drift_sample.json` 与 `drift_sample.md` 中**完全隐藏原始基线标签**，仅记录 `baseline_review_id` 与 `baseline_revision_sha256` 以防锚定。
- **`drift-diff`**：先强制核验抽检样本的 `review_subject_sha256`、`clip_sha256`、`source_id`、`source_type` 与当前清单/规则一致，再将抽检基线（来自 `--baseline-reviews`、单次读取的 `reviews.json` 精确 `baseline_review_id` 回查，或 `--no-blind` 内嵌快照）与复核结果 `--rereview-json` 逐字段比对。严守 `docs/eval/eval-subset.md` §3：**总览仅报计数、不跨画幅档合并计算一致率**；一致率仅在来源数 `≥ 3` 的单个画幅档内给出，来源数 `< 3` 或片段数为 `0` 时 JSON 置 `null`、Markdown 不出现百分比。`--rereview-json` 同时兼容：
  1. 完整 `reviews.json`（`schema == tensile-subvideo-human-review/2`）：严格通过 `ReviewApp.matches` 在**晚于 `baseline_review_id` 的同身份修订**中取最新一条 `confirmed` 修订（后续保存的 `draft` 不会掩盖已完成的复核确认；若基线之后从未再次 `confirmed`，则记入 `missing_rereview_ids`，绝不拿基线和自己比出假 100%）；
  2. 轻量复核 JSON（`[{"candidate_id": ..., "labels": {...}}]` 或 `{candidate_id: labels}`，同样执行 11 项完整合法性校验）。

```bash
# 1. 生成 24 条 fold_0_train 盲审防漂移抽检清单（隐藏原标签）
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage drift-sample \
  --scope fold_0_train --count 24 --seed 20261201 --blind \
  --output-dir /tmp/b3_drift

# 2. 复核完成后对比差异（支持完整 reviews.json 或轻量 JSON）
.venv/bin/python -m script.five_label.subvideo_review.b3_coverage drift-diff \
  --sample /tmp/b3_drift/drift_sample.json \
  --baseline-reviews /path/to/baseline_reviews.json \
  --rereview-json /path/to/rereview.json \
  --output-dir /tmp/b3_drift
```

---

## 3. 输出 Schema 速览

| 子命令 | Schema 标识 | 默认输出文件名（配合 `--output-dir`） |
| --- | --- | --- |
| `coverage` | `subvideo-b3-coverage-report/1` | `coverage_<scope>.json` + `.md` |
| `recommend-pre` | `subvideo-b3-recommend-pre/1` | `recommend_pre_fold_<k>_train.json` + `.md` |
| `drift-sample` | `subvideo-drift-sample/1` | `drift_sample.json` + `.md` |
| `drift-diff` | `subvideo-drift-diff/1` | `drift_diff.json` + `.md` |
