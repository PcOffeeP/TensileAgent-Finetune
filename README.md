# TensileAgent-Finetune

本仓库是独立的 GitHub 仓库（`PcOffeeP/TensileAgent-Finetune`，长期主线分支 `main`），负责材料拉伸试验视频的源级数据标注、ROI、防泄漏三折划分、**在线因果流式采样与源时间轴质检（`script/streaming_data/`）**、**Route B 四头 Jev 线性分类训练与实时推理服务（`script/jev_cls/`，`tensile-jev-4head/2`）**，并完整保留既有离线五类 11 叶字段评测与生成式 SFT（`script/five_label_eval/`、`script/five_label_sft/`）作为论文对比对照组。

原 `mVllm_2`（`tensile-vlm/v4.1` 历史冻结线）已与本仓库彻底解耦并归档至 `archive/mVllm_2`，不与本仓库混用。

[设计与规则导航](docs/guide.md) · [DEC-009 当前主线决策](docs/decisions/0009-streaming-4head-jev-route-b.md) · [标签说明](docs/label.md) · [项目 TODO](docs/TODO.md) · [项目事实](docs/facts.yaml)

## 项目概览

本项目以 110 条真实拉伸源视频（87 有效开发源 + 21 固定 test + 2 近重复排除源，见 [DEC-007](docs/decisions/0007-dev-test-dedup-exclusion.md)）为基础。2026-12-11 起按 **[DEC-009](docs/decisions/0009-streaming-4head-jev-route-b.md)** 正式切换至**在线因果流式（12 历史 + 4 近 2 秒）+ Route B 四头 Jev 线性分类**主线；既有离线五类 11 叶字段生成式 SFT（[DEC-008](docs/decisions/0008-finetune-base-model-and-sft-recipe.md)）及 Fold 0 v1–v3 评测记录封存为论文 Ch3 对照组。

### 当前状态（2026-12-11）

- **当前主线已落地框架（[DEC-009](docs/decisions/0009-streaming-4head-jev-route-b.md) / [TODO §9](docs/TODO.md#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线)）**：
  - 源标注表已完成 10 源 13 处勘误结项（PR #25，SHA-256 `b4c687ba…9a57d93e`）；
  - 在线因果 12+4 采样、110 源时间轴导出、四头确定性标签派生与 ZPD 三尺度质检分筐已入主线（PR #23，`script/streaming_data/`）；
  - 去 `lm_head` 的 Route B 四头 Jev 线性分类模型、全 `bf16` LoRA 训练与温度校准、评测指标及 FastAPI 服务已入主线（PR #24 初始落地 `tensile-jev-4head/1`，现已将第 4 头 `aux` 扩展为 4 个独立 Sigmoid 开关并升级至 `tensile-jev-4head/2`，见 `script/jev_cls/`），主力训练机 `cub20`（`config/eval_paths.json`）GPU 0 实机探针已通过；
  - 下一步推进 Phase 1（导出 110 源时间轴草案并核验 Fold 0 验证集 29 源与黄筐）与 Phase 2（`cub20` Route B Fold 0 首轮训练）。
- **已封存的历史离线对照组**：第 2 批 1,633 条子视频历史有效确认 **1,393 / 1,633**（B0/B1/B2 与 `fold_0_train` 全量 886/886 已完成），按 `DEC-009` 正式取消余下 223 条 `fold_0_val` 逐片续审（转为源时间轴跳审提示）与旧 Fold 1/2 离线训练；`eval-dev-v1` 14 组零样本基线 Run、5 模式时序探针以及 Fold 0 离线生成式 SFT v1/v2/v3 均归档于[正式评测结果总入口](docs/eval/runs/README.md)留作 Ch3 对照；封存终测集 `eval-test-v1`（314 条 / 21 源）严禁用于开发调参。
- 原 `mVllm_2` 工作区维护的冻结 `v4.1` 四字段契约及历史模型清单均属于历史冻结线，不能与本仓库混用。

当前任务、依赖和下一步以[项目 TODO](docs/TODO.md)（特别是 §9）为准，设计与代码事实以[项目事实](docs/facts.yaml)为准。

## 跨仓边界与上下游关系

| 角色 | 仓库 / 工作区 | 职责与协作边界 |
| --- | --- | --- |
| 上游（虚拟数据） | `BlenderTensileVideo` | 提供只读整片虚拟数据集包，按版本导入至 `data/virtual/<version>/`，与真实数据物理隔离；旧 50 条纯 dev 视频不混入纯真实 v1 训练，Phase 3 将按 6 轴隔离生成含同步曲线的稀缺异常虚拟集；校验契约见[虚拟数据集交接契约](docs/virtual-dataset-handoff-contract.md)与 `script/checks/virtual_dataset.py`。 |
| 本仓库（数据与微调演进） | `TensileAgent-Finetune`（`main`） | 负责真实/虚拟数据治理、源时间轴与 ZPD 质检（`script/streaming_data/`）、Route B 四头 Jev 流式模型微调与 FastAPI 服务（`script/jev_cls/`），并保留旧离线五类评测/SFT 对照组。 |
| 历史冻结线 | `archive/mVllm_2`（`main`，已归档） | 保留旧 `tensile-vlm/v4.1` 冻结链路、旧契约与历史结果证据，已独立只读归档，不作为本仓库的开发主线。 |
| 下游（运行时与前端） | `TensileAgent` | Agent 决策运行时与 Web 工作台；当前仍运行冻结的 `v4.1` 契约，待本仓 Route B Fold 0 达标后在 Phase 3 统一按 `tensile-jev-4head/2`（`script/jev_cls/schema.py`）接入实时流式与曲线耦合。 |

## 文档导航

从[设计与规则导航](docs/guide.md)定位专题，再阅读对应详细文档：

| 文档 | 内容 |
| --- | --- |
| [设计与规则导航](docs/guide.md) | 源级材料入口、专题文档索引与使用边界 |
| [标签说明](docs/label.md) | 本轮五类 11 叶字段的人工标注依据与填写规则 |
| [整体模型测评设计](docs/design-test.md) | 五类离线评价体系、分母口径、失败处理与测试安排 |
| [项目 TODO](docs/TODO.md) | 项目唯一任务台账、当前状态与下一步 |
| [项目事实](docs/facts.yaml) | 设计与代码事实及其证据台账 |
| [训练机生成 + 本机 SSH 审查运行手册](docs/training-machine-review-runbook.md) | 跨机子视频生成、SSH 隧道审查、同步边界与收尾流程 |
| [虚拟数据集交接契约](docs/virtual-dataset-handoff-contract.md) | 真实数据与 `data/virtual/<version>/` 虚拟数据的物理隔离与 SHA-256 导入校验 |

> 注：原 `mVllm_2` 的系统架构文档（`ARCHITECTURE.md`）、历史模型清单（`docs/results/model-inventory.md`）、旧 v4.1 契约（`pipeline/contracts/tensile_vlm_v4_1.json`）及旧版本管理脚本索引（`versioning/SCRIPTS.md`）均属于 `v4.1` 历史冻结线，已随 `mVllm_2` 归档至 `archive/mVllm_2`，不再包含于本独立仓库；查阅历史信息请查看 `archive/mVllm_2`。

## 运行环境与双机分工

本项目采用 **Python 3.11.x**，按平台分工协作：

- **本机（Mac）**：通过 `pyproject.toml` + `uv.lock`（本地 `.venv`）进行开发、轻量检查、ROI 与人工审查 UI，以及同步结果复核。
- **Linux GPU 训练机**：负责模型训练、GPU 推理、完整评测及长时间媒体处理（含子视频生成）；使用训练机前须核对其环境、分支与文件状态，跨机审查流程见[训练机生成 + 本机 SSH 审查运行手册](docs/training-machine-review-runbook.md)。

两机均需在 `PATH` 中具备 `git`、`ffmpeg`、`ffprobe` 与 `uv`。历史 `mVllm_2` 冻结线的环境准备与校验脚本（原 `scripts/` 目录及 `versioning/` 入口）已随原仓归档，如需追溯历史部署方式请查阅 `archive/mVllm_2` 或[设计与规则导航](docs/guide.md)。

## 仓库结构

下表列出本独立仓库的主要目录：

| 路径 | 用途 |
| --- | --- |
| [script/](script/) | **当前主线脚本**：在线流式 12+4 采样与源时间轴质检（[`streaming_data/`](script/streaming_data/README.md)）、Route B 四头 Jev 分类训练/校准与 FastAPI 服务（[`jev_cls/`](script/jev_cls/README.md)）、一致性与交接契约检查（`checks/`）、工作树同步清理（`sync_and_clean.sh`）。**上游基础与封存对照脚本**：标注（`annotation/`）、ROI（`roi/`）、数据划分（`data_split/`）、子视频生成（`subvideo_generation/`）、人工审核（`subvideo_review/`）、帧对应取证（`frame_correspondence/`）、旧离线五类评测与时序探针（`five_label_eval/`）、旧离线 SFT 管线（`five_label_sft/`，已封存作 Ch3 对照）、集成测试（`integration_tests/`） |
| [data/](data/) | 真实视频链路记录（标注表、ROI、划分、子视频清单、审核记录）与 `virtual/<version>/` 虚拟数据集（视频媒体由 `.gitignore` 忽略，虚拟数据校验见 `script/checks/virtual_dataset.py`） |
| [config/](config/) | 离线评测路径等配置文件（如 `eval_paths.json`） |
| [docs/](docs/) | 专题设计、规则导航、决策记录（`decisions/`）、评测契约（`eval/`）、任务台账与事实库 |
| [tests/](tests/) | 工作区布局守卫与项目级测试 |
| [LlamaFactory/](LlamaFactory/) | 训练框架 Git 子模块（配置见[.gitmodules](.gitmodules)） |

**已随 `mVllm_2` 归档的历史目录**：`pipeline/`、`finetune/`、`versioning/`、`docs/reports/`、`docs/results/` 等属于原 `v4.1` 历史冻结线，已从本独立仓库彻底剥离；历史 `scripts/` 目录亦已移除，不应与本仓库的 `script/` 混淆。
