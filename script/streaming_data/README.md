# `script/streaming_data`：在线因果 12+4 流式采样、110 源时间轴导出与 ZPD 三尺度质检

**失效条件：** 当 [DEC-009](../../docs/decisions/0009-streaming-4head-jev-route-b.md) 变更采样窗口预算（默认 `12` 历史 + `4` 近 `2.0 s` = `16` 帧）、四头词表（`script/jev_cls/schema.py`）、`data/annotation-table-full.csv` 列结构、`data/splits/three-fold/*.json` / `dev-exclusions.json` 或 `ReviewApp` 身份核验规则时，本模块与本说明须同步更新。

---

## 1. 模块定位与文件分工

本模块是 [DEC-009](../../docs/decisions/0009-streaming-4head-jev-route-b.md) 确立的新主线数据层，替代旧离线逐片人工审核续审，负责从源级标注与历史确认切片构建严格防泄漏的在线流式样本与质检队列：

| 文件 | 核心职责 |
| :--- | :--- |
| `sampler.py` | 离线 `sample_streaming_frame_indices()` 与在线 `StreamingFrameBuffer`（默认 12 帧历史均匀 + 4 帧最近 2 秒，短前缀若分段会导致历史区比近期更密则自动退回全局均匀采样，同时支持 `recent_k=0` 全局均匀 `16+0` 消融分支；严格因果不看未来，基于 `ulp` 窗口容差保证相对秒与 Unix 秒选中一致帧号） |
| `extract_prefix.py` | 最小抽帧出数 CLI：经 `ffprobe` 读真实逐帧时间戳、`StreamingFrameBuffer` 严格因果采样、`ffmpeg` 抽无损 RGB PNG（兼容 10-bit/VFR 与可选训练端 3:4 ROI 抖动），训练只接受已确认的 ROI 时间轴和匹配视频，输出兼容 `script/jev_cls/train.py` 的 JSONL 行或 `/v1/jev/predict` 请求体 JSON（强制拦截 `data/` 写入、`test` 源与 `DEC-007` 排除源） |
| `timeline_annotator.py` / `timeline_annotator.html` | Phase 1 本地网页版原视频事件时间轴标注工具（仅监听 `127.0.0.1`）：只暴露 87 个有效开发源（硬屏蔽 21 个固定 `test` 源与 2 个 `DEC-007` 排除源），支持 ROI/原片视角同步切换播放、倍速与逐帧步进、分段直点标注检查表、源表备注展示与原地源表标签修订留痕（不动受控 CSV）、7 类视频异常区间打点（严重遮挡/上或下夹具不可见/模糊低清/画面跳转/画面偏移抖动/其他）、旧 v2 文件无损补齐默认值续标及实时 `12+4` 四维 `aux` 流式标签预览 |
| `review.py` | 保存和出数共用的逐项复核、真实帧及权威源表校验（含 `has_unclamped`/`unclamped_start_sec` 与 `has_explosive_fracture` 互斥校验、7 类 `anomaly_records` 规范化同步、人工复核无异常放行及带 `original` 快照的 `source_label_override` 溯源校验） |
| `anchors.py` / `generate.py` | 冻结事件采样（含 `unclamped` 起点及 `-1.0 / +0.5 / +1.5 s` 前后点）和独立验证回放清单（`reference_event` 含 `unclamped`、`explosive_fracture`），按需批量导出训练、验证 JSONL 和盲审拼图。操作见[时间轴规范](../../docs/streaming-timeline-label.md) |
| `timeline.py` | `SourceTimeline` 数据结构（含 `has_unclamped`、`unclamped_start_sec`、`has_explosive_fracture` 默认字段）与半开区间 `[start, stop)` 合并工具 `merge_spans()` |
| `init_timeline.py` | 读取勘误后 `data/annotation-table-full.csv`（含 `异常_未夹紧`、`异常_爆炸性断裂` 初值）、`data/sub_video/manifest.json`、三折划分与 `DEC-007` 排除清单，经 `ReviewApp.matches` 身份核验导出 110 源时间轴草案（含 `video_0024` 等断裂范围上下界、223 条 `fold_0_val` 跳审区间、异常未知/未定位标记与审计标记；拒绝写入 `data/` 受保护目录） |
| `derive_labels.py` | 确定性四头标签派生 `derive_streaming_target()`（含颈缩前兆预警 `is_pre_fracture_warning`、4 维 `head_aux`/`aux_mask`：`视频异常 / 界面分离 / 未夹紧 / 爆炸性断裂`，以及未知/未定位/遮挡屏蔽）及与 `script/jev_cls/schema.py` 对齐的阶段门控 `apply_inference_gate()`（`DISABLED_SLOTS = ()`） |
| `qa_gate.py` | ZPD 三尺度分筐 `classify_sample_bin()`（强制校验非空 `fold_assignment` 与当前折一致，拒绝固定 test 源进入训练/验证；黄筐路由所有审计/待判/未定位异常/未定位未夹紧/边界样本）、绿筐 `59-0 / 118-1` 验收判定 `evaluate_green_bin_audit()` 与 4×4 拼图渲染 `render_4x4_contact_sheet()` |
| `grid_review_4x4.py` | 离线 HTML 与本机实时审查服务。按验证筐、高风险黄筐、绿筐、历史标记分组，以源 ID 和末帧号配对拼图。支持四头纠错、备注、绿筐判定和单独生成复核版训练与验证文件 |

## 2. 常用命令

```bash
# 导出 110 源时间轴草案到仓外路径（禁止输出到 data/ 目录内）
.venv/bin/python -m script.streaming_data.init_timeline --output /tmp/source-timeline-draft-110.json

# 启动 Phase 1 本地网页版原视频事件时间轴标注工具（仅监听本机回环，自动续标）
.venv/bin/python -m script.streaming_data.timeline_annotator --port 8767

# 生成零后端单文件离线 4×4 多框审查页面（默认输出到 <review-dir>/grid_review_4x4.html，禁止写入 data/）
.venv/bin/python -m script.streaming_data.grid_review_4x4 \
  --review-dir audits/phase1-review-fold0-r4 \
  --timeline audits/phase1-timeline/dev-timeline-v2.json

# 启动本机审查服务，浏览器打开 http://127.0.0.1:8768/
review=audits/phase1-review-fold0-r4
timeline=audits/phase1-timeline/dev-timeline-v2.json
.venv/bin/python -m script.streaming_data.grid_review_4x4 \
  --review-dir "$review" --timeline "$timeline" --serve

# 确认页面显示已落盘后，另行合入到独立目录
.venv/bin/python -m script.streaming_data.grid_review_4x4 \
  --review-dir "$review" --timeline "$timeline" \
  --apply-decisions "$review/review_decisions.json" \
  --apply-output-dir audits/phase1-reviewed-fold0-r4

# 运行本模块全部单元测试
.venv/bin/python -m pytest -q script/streaming_data/tests
```

## 3. 审查和保存

- 默认循环播放拼图内的实帧，末四帧放慢。按 `P` 切换拼图并记住偏好。用 `Alt + ↑ / ↓` 随时翻页，备注框内左右键只移动光标。退出输入后可用 `W / S` 翻页。
- 直点右侧状态、模式、位置及四项异常。非复材的界面分离项锁定为派生的「否」或「屏蔽」，未断裂锁定爆炸性断裂为否。未断裂且模式为韧性时显示预警，未断裂且模式忽略时预警为空，其余为否。
- 未改标签时按 `1` 通过并前进，按 `2` 标错并填写备注。改后按 `2` 确认纠错并前进，或还原原标签后重新判断。仅编辑标签尚未提交。已纠错样本在绿筐抽检中仍计为发现错误。
- 静态页靠浏览器本地存储续审，可导出 `audit-report.json`。服务只允许 `--host 127.0.0.1` 或 `localhost`，默认 `--port 8768`。首次打开会补齐同源、同指纹的本地历史记录，服务已有记录优先。浏览器隔离不同协议、主机和端口，服务页无法读取 `file://` 或其他端口的存储。
- 服务自动保存到审查目录的 `review_decisions.json`，可用 `--decisions-path` 指定其他路径。未审备注单独保存在 `draft_notes`，不计入已审。遇到“未落盘”先重试。清除仅影响当前条，确认重置会清空本批台账。每份台账只启动一个服务。
- 合入需要原时间轴、拼图、两份 JSONL 和原有的 `schedule.json`（如有）。仅 `corrected` 替换目标并标记 `review_override`，其余保留原标签。输出 `train_reviewed.jsonl`、`val_reviewed.jsonl` 和 `review_report.json`。帧路径改为相对输出目录，仍依赖原帧。指纹、标签或任一划分的 `train.load_rows` 校验失败时停止，禁止输出到受控 `data/` 或覆盖原目录。

## 4. 审核后样本从 v1 迁移到 v1.5

对训练集和验证集分别运行以下命令。请使用生成该批样本的时间轴，把新文件放在原 JSONL 同一目录，以便沿用相对帧路径。

```bash
reviewed=audits/phase1-reviewed-fold0-r4
for split in train val; do
  .venv/bin/python -m script.streaming_data.migrate_delam_neg \
    --in-jsonl "$reviewed/${split}_reviewed.jsonl" \
    --out-jsonl "$reviewed/${split}_reviewed_v1.5.jsonl" \
    --timeline audits/phase1-timeline/dev-timeline-v2.json
done
```

仅当非复材的 `head_aux[1]` 和 `aux_mask[1]` 均为 0，且末四帧至少一张落在所有 `state_unjudgeable_spans` 半开区间之外时，才把该掩码改为 1。人工改标、其他标签和帧路径保持原值。非复材正例报错。汇总给出总行数、翻转数、仍全遮挡数、复材行数和输入输出 SHA-256。已启用的负例只计入总数。

使用 `extract_prefix --predict-payload-json` 做无先验回放时加 `--no-material-prior`，即使提供时间轴也省略请求中的 `material_type`。它与 `--material-type` 互斥，不影响训练行材料字段。
