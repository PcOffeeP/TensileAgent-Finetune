# 子视频人工审核工具

本工具读取当前统一生成的候选视频，供用户逐片观看、填写五类标签和保存审核决定。源视频标注仅作参考，候选标签预填为草稿，须经人工核对并确认。审核记录独立保存，不修改源标注、数据划分、生成清单或视频；确认标签不等于数据发布。

## 输入与输出

| 项目 | 位置与用途 |
| --- | --- |
| 候选和视频 | `data/sub_video/manifest.json` 和 `data/sub_video/videos/`；包含开发集与固定测试集候选。 |
| 来源与划分 | `data/videos/` 的源视频，以及 `data/splits/three-fold/` 的七份成员文件。片段继承原来源的集合和三折归属。 |
| 核验提示 | `data/sub_video/audit.json`；仅在它记录的清单摘要与当前清单一致时展示，供人工重点检查。摘要不一致时该筛选不可用，需先核对或重算，不得在审查期间临时替换。 |
| 核验记录的生成 | 由生成入口写入 `data/sub_video/audit.json`：`python3 -m script.five_label.subvideo_generation.generate --audit-only --write-audit`。已有记录时须显式加 `--replace-audit` 才覆盖；批次身份或清单校验不通过时拒绝写入，不会改动既有记录。不传 `--write-audit` 时 `--audit-only` 仍只打印、不写盘。 |
| 批次配置 | `data/subvideo-review/batches.json`；启动时读取，缺失时不提供批次。仅用于筛选，不参与审核身份。 |
| DEC-007 排除清单 | `data/splits/dev-exclusions.json`；启动时只读加载，缺失时默认为空。仅用于在审核界面标注排除源、提供「隐藏 DEC-007 排除源」筛选（及 `/api/bootstrap?hide_excluded=1`、`/api/batches?hide_excluded=1`）和展示非阻塞提示横幅，不参与审核身份，不改变导出格式。 |
| 标签规则 | [标签说明](../../../docs/label.md)；输入值及组合按当前规则校验。 |
| 人工审核 | `data/subvideo-review/reviews.json`；首次运行前不存在，之后逐次累积审核修订，并由 Git 跟踪。当前实时审核进度与累计确认数以 [docs/TODO.md](../../../docs/TODO.md) §6 及本文件实测为准（截至 2026-12-07 已有效确认 1,027 / 1,633）。审核后需提交记录，视频和本地锁文件不进入 Git。 |

## 启动

需要 Python 3.11（`pyproject.toml` 要求 `>=3.11,<3.12`）；服务使用 Python 标准库和 `fcntl`，适用于 macOS、Linux。

```bash
cd /Users/pcoffeep/AgentPlayground/active-projects/TensileAgent-Finetune
python3 -m script.five_label.subvideo_review.server --project-root . serve --port 8765
```

打开服务输出的本机地址；默认是 [http://127.0.0.1:8765](http://127.0.0.1:8765)。服务只在本机监听。如果端口已被占用，换一个端口，并使用启动时显示的地址。保持服务运行；关闭终端或停止服务后页面将无法继续保存。

跨机运行（在训练机起服务、本机经 SSH 隧道审查）见[训练机生成 + 本机 SSH 审查运行手册](../../../docs/training-machine-review-runbook.md)。

## 审核

1. 按开发集／测试集、三折训练／验证归属、来源、审核状态或重点提示筛选，选择片段。可按批次筛选（不按批次时行为与原来一致）。页面展示来源、原视频区间、生成时建议关注的内容，以及源标注和候选标签参考；有记录时，帧映射原始信息以折叠形式展示。
2. 播放片段，根据片段画面逐项填写断裂状态、断裂模式、断裂位置、三项异常和五项现象。覆盖窗口的候选标签初值已由生成规则写入（含经 coverage 路由的来源），人工审核可以覆盖；没有标注不等于“否”或“无”。打开候选时，页面用候选标签初值预填 11 项，仅作为草稿；用户须逐项核对或修改并人工确认。源标签仍只作参考，已保存修订优先于预填，缺项留空，不补“否”。
3. 尚未填完时可保存草稿；需要讨论或处理时填写原因并记录疑问或退回。确认需要填写全部 11 项且符合标签组合规则。保存成功后会显示修订编号；逐片确认五类，确认后自动进入下一个候选。源标签就近显示在每个标签选项下方（只读、仅供参考），左侧候选列表可折叠，视频下方有进度条与逐帧步进；这不是数据发布。
4. 修改已确认的结果时，非草稿决定需要说明原因。先保存当前填写内容，再切换片段；未保存的内容不会自动进入记录。可使用“查看原视频”核对来源画面。

重新打开同一清单与记录库时，工具按片段、媒体、来源、划分和标签规则等身份找回相应修订；身份不同的同名旧修订会隔离，不自动套用。播放及保存前校验媒体摘要；文件缺失、摘要不符、划分不一致或清单在运行中变化时，应先核对，不要把报错当作审核通过。

## 导出与继续

服务运行时，页面底部有两个导出按钮：「导出审核记录」下载最新审核结果，文件名为 `subvideo-reviews.jsonl`；「导出全部修订」下载完整修订历史，文件名为 `subvideo-reviews-history.jsonl`。两个按钮都在服务运行时直接下载。

服务运行时可打开[最新审核结果](http://127.0.0.1:8765/api/export)或[完整修订历史](http://127.0.0.1:8765/api/export?all_revisions=1)下载；若端口不是 8765，请使用实际启动地址。也可在项目目录执行以下命令，输出到自选文件；已有同名文件会被 shell 覆盖：

```bash
python3 -m script.five_label.subvideo_review.server --project-root . export > /tmp/subvideo-reviews-latest.jsonl
python3 -m script.five_label.subvideo_review.server --project-root . export --all-revisions > /tmp/subvideo-reviews-history.jsonl
```

最新结果包含未审核占位行；完整历史包含各次修订。两种导出都不是正式发布，不要用导出文件覆盖 `reviews.json`。下次使用时保留独立审核记录及其对应的清单和媒体；Git 跟踪记录不代表视频已备份。

## B3 覆盖率看板、`pre` 队列推荐与防漂移抽检（只读 CLI）

`python3 -m script.five_label.subvideo_review.b3_coverage` 提供严格只读的 B3 分层覆盖率看板（`coverage`）、`fold_{k}_train` 分层 `pre` 审核队列推荐（`recommend-pre`）以及防漂移盲审抽检与差异比对（`drift-sample` / `drift-diff`）。详细口径与命令示例见 [B3 分层覆盖率看板、`pre` 队列推荐与防漂移抽检工具](../../../docs/subvideo-b3-coverage-and-drift.md)。

**失效条件：** 启动方式、输入输出路径、批次定义或筛选口径、标签规则、身份校验、保存或导出行为变化时，须同步更新本文并重新核对对应流程。
