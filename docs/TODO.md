# Project TODO

本项目唯一任务台账（最新核对日期：**2026-12-17**，对应主线 `main`）。设计与代码事实见 [facts.yaml](facts.yaml)，重要已确认决定见 [决策总览](decisions/README.md)，专题文档入口见 [项目导航](guide.md)。

## 项目现状总览（2026-12-11 实测）

- **源级输入**：110 个真实源视频（89 开发三折 + 21 固定 test；2026-11-25 [去重审计](research/source-video-dedup-audit.md)与 [DEC-007](decisions/0007-dev-test-dedup-exclusion.md) 按选项 A 在 `data/splits/dev-exclusions.json` 中强制排除与 test 近重复的 `video_0006`/`video_0079`，原 `data/splits/three-fold/*.json` 逐字节不动，有效开发源 **87**、每折 `58/29`，虚拟视频隔离由 12 升至 **15**），当前源标注表 [data/annotation-table-full.csv](../data/annotation-table-full.csv)（SHA-256 `b4c687ba…9a57d93e`，2026-12-11 十源十三处勘误结项）与 ROI 清单 [data/roi/manifest.json](../data/roi/manifest.json)（110/110 `success`，2026-11-20 重扫）已就位。
- **候选子视频批次**：第 2 批（`basic` 档）已于 2026-11-20 在训练机生成并回传，共 **1,633 条**候选（开发集 1,319、固定 test 314；扣除选项 A 排除的 `video_0006` 19 条与 `video_0079` 1 条后有效开发候选 1,299 条），三份清单（`manifest.json`、`summary.json`、`audit.json`）已入库，本机媒体逐条 SHA-256 核对 `1,633/1,633` 一致。
- **人工审核进度**（以 [reviews.json](../data/subvideo-review/reviews.json) 实测为准，SHA-256 `8c93a827…20ad5869`，最新时间戳 `2026-12-08T06:50:14.938016+00:00`）：本批次身份有效确认 **1,393 / 1,633**（B0 校准批 `32/32`、B1 固定 test 批 `314/314`、B2 三折 val 抽样批 `180/180`、清单外试审 `1` 条 = `video_0050_coverage_02`、B3 累计 **866** 条：第 1+2 波 `fold_0_train` `_coverage_` 26 + `_post_` 59 = 85，第 3 波全开发集 `_fracture_` 400 [`fold_0_train` 280 + 其余开发折 120] + 提前审 `_pre_` 15 [`fold_0_train` 14 + 其余开发折 1]，第 4 波 `fold_0_train` 剩余 `_pre_` **366** 条全部清零），未审核 **240** 条（B3 有效干净待审 **223** 条 [全部位于 `fold_0_val`：`pre` 164 + `post` 31 + `coverage` 28]、DEC-007 排除源待审 **17** 条），草稿／疑问／退回均为 0。**B0、B1、B2、全开发集 72 干净源 471/471 `_fracture_` 与 `fold_0_train` 干净池 886/886 已全部归档；按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 正式封存旧切片逐条续审（不再审余下 223 条），未审 `fold_0_val` 全部转为 [§9](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) 源时间轴跳审提示**。
- **评测与微调前准备进展（2026-11-26 ~ 2026-12-07）**：
  - **共归档 14 组标准 Run + 1 组 5 模式时序敏感度探针就位**：在 [正式评测结果总入口](eval/runs/README.md) 与 [三画幅档完整必报项分档报告](eval/runs/width-band-breakdown.md) 共归档 `eval-dev-v1`（210 条 / 87 源）**14 组标准 Run** 与 **1 组时序敏感度探针**（含 2026-12-07 新归档的 `Qwen3-VL-8B-Instruct` 原生 `<video>` 8f/16f 基线及自动配对报告、`Qwen3-VL-8B-Instruct` 5 模式 1,050 请求时序探针，以及补齐静态快照/processor 逐帧像素上限核验并完成严格配对 Run B 的 `MiniCPM-V-4.5` 正式主榜）；`config/eval_paths.json` 已并列维护当前 Fold 0 训练集群 `gpu-cluster`（`ibgua05` / `10.64.199.65`，4× NVIDIA A40 46 GB）与备用训练机 `gpu-train`（`dell-Precision-3660` / `100.70.83.68`，1× RTX 4090 24 GB）真实路径，并已登记后续迁移目标集群 `liuyang@10.64.199.70`（待配免密并实探路径后补 profile）。
  - **旧离线生成式 SFT 主基座与 Fold 0 v1–v3 已封存归档（[DEC-008](decisions/0008-finetune-base-model-and-sft-recipe.md) → [DEC-009](decisions/0009-streaming-4head-jev-route-b.md)）**：主基座 **`Qwen3-VL-8B-Instruct`**、`vlm-sft` 环境（`transformers==4.57.6`）与三折隔离红线继续沿用；Fold 0 满编 886 条 16 帧离线生成式 SFT（v1/v2/v3）已于 2026-12-09 ~ 2026-12-10 在训练机完成并在 `eval-dev-v1 ∩ fold_0_val`（69 条）上归档于 [正式评测结果总入口](eval/runs/README.md)，现按 `DEC-009` **封存为论文 Ch3 对照组，不再启动旧 Fold 1/2 离线训练**。
  - **SFT 数据管线、评测扩展与质量护栏工具链已合入主线（PR #33–#34、PR #1–#6）**：双通道三折隔离 SFT 数据准备、三层帧血缘审计与 Colab 套件（[`script/five_label_sft/`](../script/five_label_sft/README.md)，PR #33 / #34 / #1）、时序敏感度与防捷径探针（[`temporal_probe.py`](../script/five_label_eval/temporal_probe.py)，PR #3，已完成零样本 1,050 请求实跑归档）、`8f/16f <video>` 评测链路与自动三画幅档分档报告（[`width_band_report.py`](../script/five_label_eval/width_band_report.py)，PR #4，已完成零样本 8f/16f 实跑归档）、B3 分层覆盖率看板/`pre` 推荐/防漂移盲审工具（[`b3_coverage.py`](../script/subvideo_review/b3_coverage.py) 与 [说明](subvideo-b3-coverage-and-drift.md)，PR #5）以及虚拟数据集交接契约强校验与离线集成测试（[`virtual_dataset.py`](../script/checks/virtual_dataset.py)，PR #6）均已合入 `main`。
  - **独立虚拟补充测评设计已落盘**：[独立虚拟补充测评集设计方案](research/virtual-eval-supplement-design.md) 已归档，正式虚拟测评视频制作交回 Codex（配合 Blender MCP），Antigravity Phase 0 的 6 条 EEVEE PBR 对照试片归档于 `BlenderTensileVideo/review/phase0-eval-comparison-20261126/` 作视觉对照参考。
- **尚未启动项与最新路线切换（[DEC-009](decisions/0009-streaming-4head-jev-route-b.md)）**：旧离线生成式 Fold 0 v1/v2/v3 已封存为论文 Ch3 对照基线，**正式取消旧 Fold 1/2 离线训练与 `fold_0_val` 223 条旧切片续审**；新主线 **在线因果流式（12+4）+ Route B 四头 Jev 线性分类** 代码框架已通过 PR #23、#24、#25 合入 `main`，下一步进入 `§9` 的 Phase 1（110 源时间轴冻结与 ZPD 抽检）与 Phase 2（`cub20` Route B Fold 0 首轮训练）；固定封存测试集 `eval-test-v1` 终测与旧 `versioning` 晋级接入均**未执行**；`§8 SOURCE-RELABEL` 登记的 10 源 13 处源标注勘误已于 2026-12-11 按「四不动」原地修订结项（新 SHA-256 `b4c687ba…9a57d93e`）。

| 编号与代号 | 任务名称 | 当前状态 | 当前关键进展／下一步 |
| --- | --- | --- | --- |
| [9. STREAMING-JEV-ROUTE-B](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) | 在线流式与四头 Jev 分类主线 | **进行中（当前主线）** | [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 已确认；PR #23–#25、`cub20` GPU 0 探针（138–2538 ms、22.5 GB）及 `eval-dev-v1` 五档（`2f–32f`）基座帧数饱和度实测（锁定 `K=16`，Notion `TA-25`）已落地；下一步完成 Phase 1 源时间轴冻结，并在 Phase 2 同步执行 Fold 0 首轮训练与 `16+0 / 14+2 / 12+4 / 10+6 / 8+8` 五组偶数配比同折消融（Notion `TA-26`） |
| [2. EVAL-DESIGN](#2-eval-design--设计并确认评价体系) | 设计并确认评价体系 | 已封存对照（2026-12-11） | 旧离线五类 11 字段基线（14 组 `eval-dev-v1` Run + 5 模式时序探针 + Fold 0 离线 SFT v1/v2/v3，见 [正式评测结果总入口](eval/runs/README.md)）均已归档留作 Ch3 对照组；新流式四头评价体系（`script/jev_cls/eval_metrics.py`）转由 [§9](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) 承接 |
| [3. EVAL-VERSIONING](#3-eval-versioning--按新评价设计更新-versioning-评价与晋级门槛) | 更新 `versioning` 评价与晋级门槛 | 暂缓（转由 §9 承接） | 旧 `versioning/` 已随 `mVllm_2` 归档；新主线四头校准阈值与跨仓交付门禁随 [§9](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) Phase 2/3 确定 |
| [4. DATA-HANDOFF](#4-data-handoff--梳理新标注到数据生成的衔接方案) | 梳理新标注到数据生成的衔接方案 | 进行中 | 1,633 条新批次已回传核验；审核进度移交 `§6`，选项 A 排除清单 `data/splits/dev-exclusions.json` 及 PR #6 虚拟数据集交接契约强校验与离线集成测试已落地，待定虚拟视频切分策略与发布衔接 |
| [5. EVAL-SUBSET](#5-eval-subset--从新批次候选子视频构建测评候选子集) | 构建测评候选子集 | 已冻结（2026-11-25） | 已按方案 A 冻结 [`data/eval-subsets/eval-dev-v1.json`](../data/eval-subsets/eval-dev-v1.json)（210 条 / 87 源，严格排除 `DEC-007` 近重复源）与 [`data/eval-subsets/eval-test-v1.json`](../data/eval-subsets/eval-test-v1.json)（314 条 / 21 源，封存终测），并在 `script/five_label_eval/` 落地 `DEC-007` 代码防漏网守卫；登记见 [eval-subset.md](eval/eval-subset.md) §6.1 |
| [6. SUBVIDEO-HUMAN-REVIEW](#6-subvideo-human-review--人工审核新批次候选片段) | 人工审核新批次候选片段 | 已封存（2026-12-11） | B0/B1/B2、`fold_0_train` 干净全量 886/886 均已完成（有效确认 **1,393/1,633**）；按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 取消旧 `fold_0_val` 223 条逐片续审，全部转为 `§9` 源时间轴跳审提示 |
| [7. MAPPING-NODE-RENAME](#7-mapping-node-rename--重命名映射节点消除-source_to_media-的方向误读) | 重命名映射节点 | 已解决（2026-11-24） | 已改用 `clip_to_model_input`／`clip_to_roi`／`roi_to_original`（`five-label-input-record/3`，显式拒绝旧 v2），见 `DF-052` |
| [8. SOURCE-RELABEL](#8-source-relabel--源标注待改清单与集中修正) | 源标注待改清单与集中修正 | 已解决（2026-12-11） | 10 源 13 处（7 test + 3 开发集）已获逐项拍板并按「四不动」原地修订完成，新 SHA-256 `b4c687ba…9a57d93e`，见 [变更单](changes/2026-12-11-source-relabel-annotation-table-full.md) |
| [1. LABEL-ANNOTATION](#1-label-annotation--确认标签基准并进行人工标注) | 确认标签基准并进行人工标注 | 已解决（2026-11-07） | 110 条源标注与材料类型补全已完成；后续修正由 `§8` 跟踪 |

---

## 2. EVAL-DESIGN — 设计并确认评价体系

**状态：** 已封存对照（2026-12-11，按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 保留本节旧离线五类 11 字段评价体系、14 组 `eval-dev-v1` 零样本基线、5 模式时序探针及 Fold 0 离线生成式 SFT v1/v2/v3 归档作论文 Ch3 对照组；新主线四头流式评价与校准转由 [§9 STREAMING-JEV-ROUTE-B](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) 承接，不再推进旧 11 字段三画幅门槛定案或旧 Fold 1/2）。

### 目标

基于本轮已确认的五类标签，明确各类别的评价方法、多选现象、异常与「无法判断」的处理、统计分母、结果报告和质量要求。现有 v4.1 评分与旧阈值不直接套用。

### 当前进展

- **评价设计与决策已成型**：[整体模型测评设计](design-test.md)已记录质量及性能、五类标签分母与失败处理、多模型及三组数据对照、测试安排与记录方式；[DEC-003](decisions/0003-five-label-eval-scope.md)（DF-043）已确认 11 项核心口径，含源级「无法判读」样本进入训练与评价（作为「无法判断」能力类别）、多选 8 叶项与 `over_uncertain_rate`、本轮只报数不设正式阈值与性能门槛、诊断题不纳入本轮主评价、虚拟视频仅做试制与链路检查。
- **评测输入契约与方案文件已拆分归位**：2026-11-14 将原单文件索引 `docs/eval-input-contract.md` 拆分为 `docs/eval/` 专题文件（`output-contract.md`、`prompt.md`、`inference-entry.md`、`input-record.md`、`eval-subset.md`；冗余中转目录页已于 2026-12-08 盲测消融 0/18 打开后移除）；另已形成 [基座模型测评方案](eval/base-model-eval-plan.md)、[帧对应抽帧取证](frame-correspondence-evidence.md)（[DEC-005](decisions/0005-frame-correspondence-evidence.md)）及未冻结的 [Agent 视觉与交付契约草案](eval/agent-handoff-contract-draft.md)。
- **评分工具完成合成验证**：用户已确认五类逐项输出、准确率与召回分母、失败与未知分列、冲突逐项评分，以及精确率、误报率和五类全对的补充口径（DF-030）。[本地评分工具](../script/five_label_eval/README.md)与身份清单草稿工具已通过人工构造的合成数据核验；完整片段与实际输入的人审分开，真实与虚拟分开。标签名称同步的浏览器核验亦基于合成 CSV，不代表真实标注或真实模型评价已验证。
- **位置校准规则已降级收敛**：按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 7 条，以 [位置校准样例集](label-calibration/README.md) 现存 9 例样例与 [标签说明](label.md) 第 5 节「断裂位置」规则为准，不再整批重标。
- **多模型调研与独立抽帧取证 CLI 已落地（2026-11-24）**：PR #20 已合入三篇专项调研（[8B/9B 模型选型对比](research/vlm-8b-9b-model-comparison.md)、[8 帧抽帧口径方案](research/model-input-frame-sampling-options.md)、[训练机前置体检与推理适配器规划](research/eval-preflight-and-adapter-plan.md)）；PR #21 已合入 `DEC-005` 独立帧对应抽帧取证 CLI（[script/frame_correspondence/README.md](../script/frame_correspondence/README.md)，已于 2026-12-09 在训练机真实 8f 评测与 16f SFT 产物上完成首次实跑核验，见 [Fold 0 验证基线与执行清单](eval/runs/fold0-val-69-baseline-and-eval-checklist.md) §4）。
- **评测 8 帧抽帧口径与首轮基座名单已拍板（2026-11-25，[DEC-006](decisions/0006-eval-frame-sampling-and-model-lineup.md) / `DF-053`）**：
  1. 8 帧抽帧公式（关闭 `DEC-005` 前置条件 1）：采用方案 A（`evenly_spaced_inclusive`，全片均匀含首尾，固定 8 帧），`frames.py` 默认帧数由 `3` 对齐为 `8`；
  2. 短片（`total_frames < 8`）策略：采用 `fail_closed` 报错拒接，不静默减帧或重复补帧；
  3. L3 PNG 缩放归属：保持 L2 原始分辨率（`resize: null`），各模型 processor 应用约定 `max_pixels` 并记入运行身份；
  4. `MiniCPM-V-4.5` 时序与切片参数：首轮采用官方风格（`0.1 s` 量化 `temporal_ids` + `max_slice_nums=1`），**并登记为后续对照/优化项**（首轮基线后可另起独立 `run_id` 与旧链路配置对照）；
  5. 首轮 8B–9B 基座名单：锁定第一梯队 3+1 款（`MiniCPM-V-4.5`、`Qwen3-VL-8B-Instruct`、`InternVL3-8B`、`InternVL3.5-8B` 标准版不含 ViR），第二/三梯队延后至首轮基线之后；
  6. `GLM-4.1V` `<answer>...</answer>` 处置：主榜采用方案 1（原生格式罚分），不预埋解包分支（未来若测试须另起独立 `run_id` 对照）。
- **第一梯队基座 `eval-dev-v1` 配对 Run A / Run B 评测归档与 4090 QLoRA 冒烟完成（2026-11-25 ~ 2026-11-26）**：
  - 2026-11-25 已归档 `MiniCPM-V-4.5` 在冻结开发集 `eval-dev-v1`（210 条 / 87 源）的三次运行（Run A `transformers` DEC-006 方向、`vLLM` 对照、Run B 描述性纯文本先验对照）；因两个视觉 Run 尚未核实模型 processor 实际生效的像素上限，当前标为历史初步观测（补齐运行身份前不入正式跨模型主榜）。
  - 2026-11-26 已合入 PR #29（`infer.py --no-image`），在训练机将非 HF InternVL 权重替换为 LlamaFactory 兼容 HF 版（`InternVL3-8B-hf` / `InternVL3_5-8B-HF`），完成并原样归档共 **11 组** Run（含既有 6 组及新增 `Qwen3-VL-8B-Instruct` 严格配对 Run B 与两款 InternVL-HF 配对 Run A/B，新增 Run 均 210/210 请求成功、0 组合冲突、完整 `run_meta.json` 与 `snapshot_identity.json` 落盘；其中 `MiniCPM-V-4.5` 两组视觉 Run 仍标为历史初步观测、暂未纳入跨模型正式主榜），汇总于 [正式评测结果总入口](eval/runs/README.md) 与 [三画幅档完整必报项分档报告](eval/runs/width-band-breakdown.md)；并同步 `config/eval_paths.json` 训练机 `gpu-train` 真实路径。
  - **首轮 SFT 主基座与配方锁定（[DEC-008](decisions/0008-finetune-base-model-and-sft-recipe.md)）**：基于配对 Run A/B（`Qwen3-VL-8B-Instruct` 盲测 100% 诚实 `无法判断` 且高画幅 `w_gt_400` `伸长` `+50.00 pp` vs `InternVL3-8B-hf` 盲测 210/210 恒定幻觉 `发生断裂`）与 4 款模型 4090 `vlm-sft` QLoRA 冒烟（含 `InternVLPlugin` `max_patches: 12` 硬编码限制实证），锁定 **`Qwen3-VL-8B-Instruct`** 黄金 8 帧全分辨率对齐 4-bit QLoRA 配方（峰值 `22,525 MiB`、已验通 `vLLM --enable-lora`）及严格三折隔离红线。
  - **独立虚拟补充测评设计已落盘**：[独立虚拟补充测评集设计方案](research/virtual-eval-supplement-design.md) 已归档，正式虚拟测评视频生成交回 Codex（配合 Blender MCP），Antigravity Phase 0 6 条 EEVEE PBR 对照试片留档于 `BlenderTensileVideo/review/phase0-eval-comparison-20261126/`。
- **评测扩展、零样本补跑与 Fold 0 SFT 预演自检完成（2026-11-28 ~ 2026-12-07）**：
  - 双通道 SFT 数据管线、三层帧血缘审计与 Colab 训练/评测套件（[`script/five_label_sft/README.md`](../script/five_label_sft/README.md)，PR #33 / #34 / #1）已就位；2026-12-07 已在训练机针对当时 520 条已确认 `fold_0_train` 干净片段跑通 16 帧 `<video>` 预抽帧（8,320 张无损 PNG）、`build_dataset.py`（520 样本 / 58 源，0 泄漏）、`render_config.py`、CPU 侧 `verify_runtime_input.py`（520/520 通过，最大 token `7,574 / 8,192`）与 `contact_sheet.py`（6 样本 96 帧 `alerts=0`），**未启动正式训练**；
  - `Qwen3-VL-8B-Instruct` `8f/16f <video>` 零样本基线（PR #4）与自动三画幅档配对报告（[`qwen3-vl-video-channel-comparison.md`](eval/runs/qwen3-vl-video-channel-comparison.md)）已归档，其中 `video_16f` 在 `w_gt_400` 档取得 `伸长 66.07%`、`颈缩 89.29%`、`五类全对 25.00%`（较 `images_8f` `+7.14 pp`）；
  - `Qwen3-VL-8B-Instruct` 5 模式时序敏感度探针（PR #3，[`20261207-qwen3-vl-8b-vllm-temporal-probe-dev-v1/compare/report.md`](eval/runs/20261207-qwen3-vl-8b-vllm-temporal-probe-dev-v1/compare/report.md)）已完成 `1,050/1,050` 请求实跑并归档（实测确认 `vLLM 0.34.0` 透传 `mm_processor_kwargs` 须加 `--trust-request-mm-kwargs`）；
  - `MiniCPM-V-4.5` 已补齐静态权重快照与 `tf`（单块 `203,056 px`）/ `vLLM`（三档 `1 / ≤3 / ≤7` 块，`203k / 601k / 1,403k px`）processor 实测身份，并完成 2026-12-07 严格配对 Run B（[`minicpm-v45-paired-ab-comparison.md`](eval/runs/minicpm-v45-paired-ab-comparison.md)），正式纳入第一梯队跨模型主榜。
- **旧路线封存收口（2026-12-11）**：Fold 0 离线生成式 SFT v1/v2/v3 已于 2026-12-09 ~ 2026-12-10 归档至 `docs/eval/runs/`，按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 封存为 Ch3 对照组；新主线四头流式评价与阈值定案统一转入 [§9](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线)，本节旧五类离线门槛草案（[pre-sft-eval-gates-draft.md](eval/pre-sft-eval-gates-draft.md)）仅留档参考，不再继续推进。

### 下一步（已转由 §9 承接）

- [x] 位置视觉规则校准：已按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 7 条降级为以 [样例集](label-calibration/README.md) 现存 9 例样例与 [标签说明](label.md) 第 5 节为准，不再整批重标。
- [x] 整理并确认本轮评价标准及其适用范围：已于 2026-11-14 确认，结论见 [DEC-003](decisions/0003-five-label-eval-scope.md)（DF-043）。
- [x] 旧离线五类 11 字段基线与 Fold 0 v1/v2/v3 对照组均已完成归档并按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 封存；新流式四头评价指标、温度校准与门槛统一转入 [§9 STREAMING-JEV-ROUTE-B](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线)（旧 [pre-sft-eval-gates-draft.md](eval/pre-sft-eval-gates-draft.md) 归档为历史草案）。

### 完成标准

- [ ] 各类别评价方法、统计分母和异常处理规则清楚且无遗留争议。
- [ ] 多选现象和「无法判断」的处理方式清楚并完成口径对齐。
- [ ] 结果报告的内容、适用范围和质量要求明确。
- [ ] 需要用户决定的评价标准已全部列出并获得明确确认。

> 注：设计完成不等于实施或真实评测完成。

### 后续前置工作

正式测评启动前须具备的前置核对（与本任务设计定稿分开跟踪）：

- [x] 位置视觉规则典型样例校准：已按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 7 条收敛至 [样例集](label-calibration/README.md) 9 例与 `docs/label.md` 第 5 节。
- [x] 评分工具合成验证：已用人工构造小例核验多选未知、缺字段、失败、组合冲突与已确认分母（仅合成数据，不代表真实测评）。
- [x] 补齐源视频近似素材去重核查及新增虚拟视频来源核查：2026-11-25 已完成 110 源全量 5,995 对去重审计与 65 条虚拟视频泄漏审查（PR #23，见 [源视频去重与虚拟泄漏审计](research/source-video-dedup-audit.md)）并按 [DEC-007](decisions/0007-dev-test-dedup-exclusion.md) 落地选项 A 排除清单 [`data/splits/dev-exclusions.json`](../data/splits/dev-exclusions.json)（排除 `video_0006`/`video_0079` 及其 20 条子视频，隔离 15 条虚拟视频）；2026-11-27 已补完余下两项核查并关闭本条：① 32 条 `1280×720` 复材固定机位簇全部 496 对（135 `dev↔test` + 10 `test↔test` + 351 `dev↔dev`）全量定量筛查，并对 23 对多指标并集 Top 可疑对拼图及补充低 MAE / 涉 `test` 配对做多帧目视与 6× 像素差分复核，确认 **0 新增重复或近重复源**，全量 110 源维持既定 2 对，`DEC-007` 排除清单无需增补；② 训练机仓外历史暴露只读核查确认：**在已核查的训练机目录与日志中未发现 `video-V1` 及 15 条隔离项的暴露记录（0 hits）**，本仓 `evaluations/` 全部 11 组 Run 与 8 个冒烟目录零混入 `test`/排除源/虚拟视频，旧 `mVllm_2` 历史微调为旧版 `MiniCPM-V-4.5` v4.1 LoRA、与本仓干净基座 `Qwen3-VL-8B-Instruct` 无权重污染链。
- [x] 完成多模型输入及训练机资源适配调研：已完成 [MiniCPM 视频加载核查](research/minicpm-video-loading.md) 与 PR #20 三篇专项调研（[8B/9B 模型选型](research/vlm-8b-9b-model-comparison.md)、[8 帧抽帧口径](research/model-input-frame-sampling-options.md)、[训练机前置体检与适配器规划](research/eval-preflight-and-adapter-plan.md)），6 项核心边界已按 [DEC-006](decisions/0006-eval-frame-sampling-and-model-lineup.md) 拍板；训练机只读体检、推理适配器（含 PR #29 `--no-image` 配对 Run B）与 `vlm-sft` 4090 QLoRA 冒烟均已于 2026-11-25 ~ 2026-11-26 落地完成（见 [DEC-008](decisions/0008-finetune-base-model-and-sft-recipe.md)）。
- [ ] 核对实际待测模型权重、微调结果、数据、输入及评分规则的完整身份。
- [ ] （后续优化/对照项，首轮基线后）`MiniCPM-V-4.5` 时序与切片参数对照：首轮按 [DEC-006](decisions/0006-eval-frame-sampling-and-model-lineup.md) 采用官方风格（`0.1 s` 量化 `temporal_ids` + `max_slice_nums=1`），后续可另起独立 `run_id` 与旧链路配置（`temporal_ids=None`、`max_slice_nums=2`、`max_pixels=65,536` 规整）做同口径对照优化。

### 等待确认

- 首轮基座名单（第一梯队 3+1 款）与 8 帧抽帧口径已按 [DEC-006](decisions/0006-eval-frame-sampling-and-model-lineup.md) 确认；样本是否足够、正式通过阈值、第二/三梯队是否追加及多模型组合方式，待审核数据、训练机体检与首轮基线证据具备后确认；本轮按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 3、4 条只报数、不设门槛。
- 组合冲突保留原回答、逐项评分并单列；本轮不自动接入晋级或发布，其他自动使用方式另行决定。

### 限制与关联

- 本条不构成真实模型评测、使用固定 test 跑模型或其他实施授权；评价协议与晋级衔接由 [§3 EVAL-VERSIONING](#3-eval-versioning--按新评价设计更新-versioning-评价与晋级门槛) 承接。
- **生成规则改动验收约束**：凡涉及子视频生成规则改动，验收时必须单独运行 `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider --basetemp=/private/tmp/subvideo-tests script/subvideo_generation/tests`（默认 `testpaths` 不含该目录，耗时约 5–6 分钟，不能被默认全量 `pytest` 替代）。

---

## 3. EVAL-VERSIONING — 按新评价设计更新 versioning 评价与晋级门槛

**状态：** 暂缓（转由 [§9 STREAMING-JEV-ROUTE-B](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) Phase 2/3 承接；旧 `versioning/` 已随 `mVllm_2` 归档，旧五类离线评价不再单独立项晋级）。

### 目标

在整体评价设计确认后，审查并更新原工作区 `versioning` 的评价协议、指标与晋级门槛，使其与新五类标签及已确认的质量、性能评价口径一致。

### 当前进展

- 现有 `versioning` 评价及晋级路径仍依赖旧 v4.1 协议与历史七门阈值（DF-004、DF-005），新五类标签尚未接入（旧 `versioning/` 目录已随 `mVllm_2` 归档至 `archive/mVllm_2`，不再包含于本独立仓库）。
- 旧指标、旧阈值与断裂时间戳测评指标不得自动迁入；真实测评入口与固定 test 的使用边界须依据最终确认的设计另行核对。

### 下一步

- [ ] `EVAL-DESIGN` 定稿后，对照最终设计梳理协议、记录、指标、晋级条件与现有入口的差异。
- [ ] 明确更新范围、兼容边界与验证方案；正式阈值、样本充分性及待决项按已确认设计另定。

### 完成标准

- [ ] 新评价与晋级口径和已确认设计一致，质量、性能及证据不足的处理均可追溯。
- [ ] 旧 v4.1 口径仅保留其原有适用边界，不与新协议混用。
- [ ] 必要验证通过，且真实运行证据与静态或合成验证分开记录。

### 限制与关联

- 关联 [§2 EVAL-DESIGN](#2-eval-design--设计并确认评价体系)、DF-003、DF-004、DF-005、DF-018。
- 登记本项不构成实施、真实模型测评、使用 test 或数据链路操作授权。

---

## 4. DATA-HANDOFF — 梳理新标注到数据生成的衔接方案

**状态：** 进行中。第 2 批子视频（1,633 条，`basic` 档）已于 2026-11-20 在训练机生成、回传本机并完成全量逐条 SHA-256 核对（`1,633/1,633` 一致），三份清单已纳入 `data/sub_video/`；逐片人工审核进度统一由 [§6 SUBVIDEO-HUMAN-REVIEW](#6-subvideo-human-review--人工审核新批次候选片段) 跟踪；本项余下待决为虚拟视频切分策略、审核反馈收敛及后续发布接口衔接。

### 目标

承接本轮标注、固定划分与 ROI，按已确认规则统一生成子视频候选并核对画面对应；开发集与固定测试集每个源只生成一次，保留原三折归属，衔接人工逐片审核与后续数据发布。

### 当前进展

- **上游标注、划分与 ROI 就位**：110 条源标注（含材料类型补全）见 [§1 LABEL-ANNOTATION](#1-label-annotation--确认标签基准并进行人工标注) 与 [整体标签分布](label-distribution.md)。用户确认 110 个源视频各来自独立试验（2026-11-25 及 2026-11-27 已完成全量 110 源含 32 条复材簇 496 对去重核查，确认仅 `video_0006↔0010`、`video_0032↔0079` 2 对跨划附近重复并已按 [DEC-007](decisions/0007-dev-test-dedup-exclusion.md) 排除）；固定 21 条 `test.json`，89 条开发三折已于 2026-11-08 精简至 `data/splits/three-fold/`（仅保留 7 份成员 JSON 与 `manifest.json`），并于 2026-11-19 重标注定稿后重跑开发三折为 train／val `59/30`、`59/30`、`60/29`。2026-11-20 已重扫 ROI 清单（`data/roi/manifest.json`，SHA-256 `24b2dfa3019462dbef27fc00314901d30ad308802a458b31d95a90e4dc6948b3`），7/7 划分摘要、110/110 折归属与 110/110 标签均与当前输入一致，详见 [本轮划分结果](split/data-split-result.md) 与 [ROI 工具说明](../script/roi/README.md)。
- **时间标注与选窗规则已落地**：用户于 2026-11-07 澄清：断裂时间类标注可用于子视频生成；当前不为时间预测任务构建训练集，也不评价模型对时间类标签的预测表现（DF-019）。现行 [子视频生成与审核规则](subvideo-current-logic.md) 已实现精确帧不扩范围、时间范围两端各留 0.5 秒保护间隔、断后保护间隔外至少 2 秒源素材（DF-015）、`coverage` 数据判据（无断裂锚点且状态不可判或视频异常=是，DF-045）及片段标签按画面独立审核；数据与测评总链路见 [模型评价设计第 8 节](design-test.md#8-训练测评与交付衔接fj-阶段)。
- **双机分工与跨机同步已落地（2026-11-14 确认，DF-046／DEC-003 第 10、11 条；2026-12-09 增补新 GPU 集群并列留用旧机）**：
  - **当前 Fold 0 训练集群（2026-12-09 新增，先在此完成 Fold 0 训练）**：入口 `ssh liuyang@10.64.199.65`（主机名 `ibgua05`，4× NVIDIA A40 46 GB，共享卡须显式设 `CUDA_VISIBLE_DEVICES=<空闲卡号>`；`config/eval_paths.json` profile `gpu-cluster`），代码落点 `/home/liuyang/workspace/code/TensileAgent-Finetune`，工作区 `~/workspace/{data,models,outputs,cache}` 与 `vlm-sft`（Python 3.11.18）已建框架，训练依赖、独立 `vlm-eval`、底模权重与媒体待迁入；因该节点外部磁盘空间无法开放扩容（当前 `/` 剩余 238 GB），Fold 0 训完后计划迁移至下方新节点 `10.64.199.70`。
  - **后续迁移目标集群（2026-12-09 登记，Fold 0 完成后迁入）**：入口 `ssh liuyang@10.64.199.70`（用户名 `liuyang`，因 `10.64.199.65` 磁盘空间无法开放扩容而新申请的替代集群；SSH 22 端口已连通、支持公钥认证，待完成公钥写入并实探主机名/GPU/磁盘与落点路径后，再补充对应 `config/eval_paths.json` profile）。
  - 子视频生成在训练机执行（入口 `ssh liuyang@100.70.83.68`，主机名 `dell-Precision-3660`，训练机落点 `~/文档/TensileAgent-Finetune`，现作为与 `10.64.199.65`/`10.64.199.70` 并列的**备用训练机** / 现存媒体与 886 条 Fold 0 备料驻留节点，profile `gpu-train`）；媒体产物默认留在训练机，需在本机审查时按 [跨机审查运行手册](training-machine-review-runbook.md) §5.1 单向同步（训练机→本机、逐文件 `rsync` 禁 `--delete`、按 `output.sha256` 全量核对，DF-048）。
  - 清单与人工审查记录回传 Mac 并提交 Git；人工审查服务以 HTTP 提供、经 SSH 隧道访问，服务本身仍只监听回环。
  - 2026-11-14 决策曾记「Mac 侧旧批次作废：`data/sub_video/videos` 待删除」，原旧批次三个 JSON 已于 2026-11-19 删除，2026-11-20 新批次媒体回传并完成 `1,633/1,633` 核对后已全面替代旧批次。
- **当前生效批次（第 2 批，2026-11-20 生成，PR #2 合并）**：通过 [统一入口](../script/subvideo_generation/generate.py) 先跑 `--verification basic --output-dir data/sub_video`，再跑 `--audit-only --write-audit --output-dir data/sub_video` 产出 `audit.json`（该批重生成与训练机同步历史变更单已于 2026-11-25 经用户授权清理）。共 **1,633 个候选**（开发集 1,319、固定 test 314；媒体 191,625,749 B 不入库，本机逐条核对 `output.sha256` `1,633/1,633` 一致）：
  - 角色计数：`pre` 825、`fracture` 576、`post` 127、`coverage`（93）、`no_fracture` 9、`unclamped` 3；`excluded_windows=54`（pre 越下界保护 28、post 余量不足 2 秒 18、过渡未覆盖完整事件 6、未夹紧素材不足 2）。
  - 较历史 1,621 个候选新增的 12 个全部来自 `video_0040`（断裂模式由脆性改为半脆半韧，`pre` 由 3 增至 15）；其余 109 个来源逐源逐角色一致。
  - 审计记录 `candidates_needing_attention=63`（63 条均含「未断裂片段的断后脱夹需复核」，其中 15 条兼有「未断裂与爆炸性断裂互斥」）；`manifest_sha256` 与 `run_summary_sha256` 核对一致。按 [生成逻辑 §8](subvideo-current-logic.md)，`basic`／`none` 不提供任何帧对应证明。
- **审核工具与专题文档已接入导航**：[独立审核工具](../script/subvideo_review/README.md)与 [审核与评分衔接](subvideo-review-workflow.md) 已接入第 2 批清单并完成 B0（32/32）与 B1（314/314）真实人工审核（详见 [§6](#6-subvideo-human-review--人工审核新批次候选片段)）；`docs/subvideo-current-logic.md`、`docs/subvideo-review-workflow.md` 与 `docs/training-machine-review-runbook.md` 均已于 PR #12 纳入 [项目导航](guide.md)「子视频生成、审核与跨机运行」节。
- **历史已删除／已退役批次摘要（仅作追溯，不再作为可用产物）**：
  - 2026-11-09 开发集初裁批（67 源 / 1,123 片段，两段严格重放通过）：已于 2026-11-11 按用户要求删除，删除前未审核、未发布。
  - 2026-11-11 统一第 1 批：本轮重新编码 1,621 个候选（开发集 1,307、固定测试集 314），通过源到 ROI、ROI 到片段严格重放与完整解码检查；该批次已退役，其清单、摘要和核验记录已删除，训练机仓外暂存副本亦已于 2026-11-20 核对后删除（历史变更单已于 2026-11-25 经用户授权清理）。

### 下一步

- [x] 按视频 ID 核对新标注与既有划分对应、字段覆盖及使用边界（近似素材全量去重、模拟来源与训练机仓外暴露核查均已于 2026-11-25 ~ 2026-11-27 在 `EVAL-DESIGN` 后续前置工作中关闭，见 [源视频去重与虚拟泄漏审计](research/source-video-dedup-audit.md)）。
- [x] 完成旧规则加严初裁、两段严格重放核验及事件后保护间隔外 2 秒素材检查（DF-015）。
- [x] 在训练机重生成第 2 批子视频（`basic` 档，1,633 候选 / 191,625,749 B）并回传本机逐条哈希核对（`1,633/1,633` 一致）。
- [x] 重生成后按新批次身份完成 B0 校准批（32/32，2026-11-23）与 B1 固定 test 批（314/314，2026-11-24）；旧批次 37 条修订按历史保留、不改写不删除。
- [x] 清理 4 条既有 `facts.yaml` 原文消失条目（DF-022、DF-027、DF-047×2）：已于 PR #9（2026-11-21）归零（`gone = 0`）。
- [ ] 结合人工审核反馈归纳重复问题；如确需调整规则或重生成真实／虚拟媒体，先提交方案并取得用户明确授权。
- [ ] 确认虚拟视频（110 条真实源之外）的窗口切分策略与 schema 去留：当前 [`script/subvideo_generation/virtual.py`](../script/subvideo_generation/virtual.py) 仅采用暂定滑窗（20 秒窗、15 秒步长，`role=window`，单一策略点 `plan_virtual_windows`，换策略不可 `--resume`）；目录约定为 `data/virtual/<版本>/`（见 [虚拟数据集交接契约](virtual-dataset-handoff-contract.md)，首批 `video-V1` 已迁入，PR #6 已在 [`script/checks/virtual_dataset.py`](../script/checks/virtual_dataset.py) 与 [`script/integration_tests/test_virtual_handoff_contract_integration.py`](../script/integration_tests/test_virtual_handoff_contract_integration.py) 补齐交接契约强校验与离线集成测试），独立 schema `tensile-virtual-sub-video/1` 是否长期保留一并待定。按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 6 条，虚拟视频不纳入本轮主评价，当前暂缓推进。
- [ ] 明确仅有断裂时间点（无帧号）时的源帧定位办法，以及人工审核完成后的数据发布接口。

### 完成标准

- [ ] 已有划分、标注输入及其使用边界清楚，覆盖情况有可追溯依据。
- [ ] ROI、子视频生成、标签和审查各环节的输入输出、依赖及未决事项清楚。
- [ ] 初裁与统一新批次有完整可追溯记录；片段标签与五类评价口径一致，所有拟发布片段均具备人工审核决定。
- [ ] 子视频相关文档经用户最终审阅确认，且静态代码梳理与实际运行验证保持明确区分。

### 等待确认

- 虚拟视频窗口切分策略与 `tensile-virtual-sub-video/1` schema 是否长期保留。
- 仅有断裂时间点时的源帧定位规则及数据发布接口设计。

### 限制与关联

- **逐片人工审核进度**：统一由 [§6 SUBVIDEO-HUMAN-REVIEW](#6-subvideo-human-review--人工审核新批次候选片段) 跟踪，本节不再重复列出待审复选框。
- **双机操作红线**：在训练机改运行代码前须先同步 `script/`，禁止在训练机直接改写 `data/`；B2（每折 val 抽样 60 条）、B3（开发集三折 train 全量）边界不变，固定 test 不参与训练；源级「无法判读」16 条按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 1 条纳入训练与评价。
- **特例与未授权边界**：`video_0093` 因断裂靠近结尾，只生成 15 个断裂前片段，事件与断后窗口条件不满足；固定测试媒体仅获准用于候选生成、核对与人工审核，模型训练、测评、时间预测任务与数据发布均未执行；技术验证不替代人工看片和标签审核。
- **历史提交备忘**：原记录中提交 `7015aaf` 正文「保留期由 30 天改为 7 天」属措辞失误，该提交已合入远端主线，保留原历史不再 amend。

---

## 5. EVAL-SUBSET — 从新批次候选子视频构建测评候选子集

**状态：** 已冻结（2026-11-25）。用户已于 2026-11-25 拍板采用方案 A 正式冻结两份测评子集：开发评测集 [`data/eval-subsets/eval-dev-v1.json`](../data/eval-subsets/eval-dev-v1.json)（`dev_all_clean`，210 条 / 87 源，SHA-256 `96ea3a4826dc9307389fee9579dfd0c01842516dad152707c884e4b2dd34fac7`）与固定封存终测集 [`data/eval-subsets/eval-test-v1.json`](../data/eval-subsets/eval-test-v1.json)（`test_B1`，314 条 / 21 源，SHA-256 `df45cdf3fa771f8532f96d248622eeb91cebcf9472a1403e7237fae63a58bbd7`），完整登记见 [评测子集专题](eval/eval-subset.md) §6.1；原 [子视频候选分层与 B2 抽样草稿](subvideo-eval-subset-draft.md) 保留作抽样过程留档。同步已在 `script/five_label_eval/` 全入口落地 [DEC-007](decisions/0007-dev-test-dedup-exclusion.md) 代码防漏网守卫（`exclusions.py`）与离线回归测试。

### 目标

从新批次清单（当前 1,633 条候选）中按片段角色、五类标签与画幅三档分层构建并冻结正式测评子集，确保三个画幅档均有样本且严格执行 [DEC-007](decisions/0007-dev-test-dedup-exclusion.md) 去重排除；旧批次曾有 1,621 个候选（开发集 1,307、固定测试集 314），现已退役。

### 当前进展

- **正式冻结子集已落盘并可复现核验（2026-11-25，方案 A）**：由 [`script/five_label_eval/freeze_subsets.py`](../script/five_label_eval/freeze_subsets.py) 确定性生成并支持 `--verify` 逐字节复核，登记见 [eval-subset.md](eval/eval-subset.md) §6.1 与 `docs/facts.yaml`（`DF-055`）：
  - `eval-dev-v1`（[`data/eval-subsets/eval-dev-v1.json`](../data/eval-subsets/eval-dev-v1.json)，SHA-256 `96ea3a4826dc9307389fee9579dfd0c01842516dad152707c884e4b2dd34fac7`）：`dev_all_clean` 全部 **210 条 / 87 源**（B0 32 + 试审 1 + 干净 B2 177；严格排除 `data/splits/dev-exclusions.json` 里的 `video_0006`/`video_0079` 及其 B2 已审的 `video_0006_pre_06`、`video_0006_pre_13`、`video_0079_fracture_01`）；三画幅档 `w_le_200` 112/48 源、`w_200_400` 42/20 源、`w_gt_400` 56/19 源；三折 val 分别为 69/29、73/29、68/29 源。
  - `eval-test-v1`（[`data/eval-subsets/eval-test-v1.json`](../data/eval-subsets/eval-test-v1.json)，SHA-256 `df45cdf3fa771f8532f96d248622eeb91cebcf9472a1403e7237fae63a58bbd7`）：`test_B1` 全部 **314 条 / 21 源**（固定封存终测集，严禁用于调参或选 Prompt）；三画幅档 `w_le_200` 90/7 源、`w_200_400` 140/8 源、`w_gt_400` 84/6 源。
- **DEC-007 代码防漏网守卫已落地（2026-11-25）**：新增 [`script/five_label_eval/exclusions.py`](../script/five_label_eval/exclusions.py)，并在 `manifest_convert`、`build_manifest`、`frames`、`infer`、`score` 全入口强制加载 `data/splits/dev-exclusions.json`（显式选中排除源/片段或隔离虚拟视频时 fail-closed 报错，全量转换/抽帧时自动过滤），同时支持 `--candidate-ids` 直接传入 `tensile-eval-subset/1` 冻结子集 JSON；离线回归测试见 `script/five_label_eval/tests/test_eval_subsets_and_exclusions.py`。
- **全量 1,633 条分层统计草稿（2026-11-24，现作抽样过程留档）**：见 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md)。开发集 1,319 条、固定 test 314 条；三个画幅档在全部（`881/448/304`，`55/29/26` 源）、开发集（`791/308/220`，`48/21/20` 源）与固定 test（`90/140/84`，`7/8/6` 源）下均有样本且来源数均 ≥ 6；仅 `no_fracture`（2 源）与 `unclamped`（1 源）< 3 源，已标明仅报个案与计数。核验记录 `data/sub_video/audit.json` 的 **63 条**待关注候选均已完成人工确认（B1 23 + B0 3 + B2 37）。
- **已退役批次历史对照（仅追溯）**：已退役批次的清单与摘要已删除，历史角色计数为 `pre` 813、`fracture` 576、`post` 127、`coverage` 93、`no_fracture` 9、`unclamped` 3；已退役批次已删除的核验记录曾标记 `candidates_needing_attention: 54` 的候选优先纳入并优先核验。

### 下一步

- [x] 基于当前第 2 批清单（1,633 条）与已审核记录，按「片段角色 × 五类标签 × 画幅三档」列出分层表，标明每层候选数与可用来源数（见 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md) §2）。
- [x] 按画幅三档统计候选分布，确认每档都有样本；来源数 < 3 的层（`no_fracture` 2 源、`unclamped` 1 源）已明示只报个案与计数。
- [x] 按当前批次 `data/sub_video/audit.json`（63 条待关注候选）列出优先核验清单（见 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md) §3）。
- [x] 产出候选清单草稿（含生成方式、来源、清单 SHA-256 与 B2 180 条抽样名单），明确标注「非冻结集」。
- [x] 按用户确认方案 A 冻结正式测评子集 `eval-dev-v1`（210/87 源）与 `eval-test-v1`（314/21 源）并在 `script/five_label_eval/` 落地 DEC-007 代码防漏网守卫（2026-11-25）。

### 完成标准

- [x] 分层表覆盖全部片段角色、五类标签与三个画幅档，并写明每层选取理由（见 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md)）。
- [x] 三个画幅档均有样本，档位归属按 [评测子集专题](eval/eval-subset.md) 的区间判据核对。
- [x] 当前批次核验记录中的重点候选（63 条）已在清单中标出并全部人工确认。
- [x] 正式冻结子集 `eval-dev-v1` / `eval-test-v1` 可确定性复现，登记文件 SHA-256 与用途边界，且与 `data/splits/dev-exclusions.json` 零交集。
- [x] 用户已确认方案 A 并完成正式冻结。

### 等待确认

- 虚拟来源未来如纳入诊断评测时的分层口径（本轮主评价按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 6 条不纳入）。

### 限制与关联

- 本任务不运行模型、不评分、不发布数据；冻结子集不改变固定测试集（`eval-test-v1`）严禁用于调参或选 Prompt 的用途界限。
- 关联 [评测子集专题](eval/eval-subset.md) §6.1、[子视频候选分层与 B2 抽样草稿](subvideo-eval-subset-draft.md)、[DEC-007](decisions/0007-dev-test-dedup-exclusion.md)、[§2 EVAL-DESIGN](#2-eval-design--设计并确认评价体系)、[§6 SUBVIDEO-HUMAN-REVIEW](#6-subvideo-human-review--人工审核新批次候选片段)。

---

## 6. SUBVIDEO-HUMAN-REVIEW — 人工审核新批次候选片段

**状态：** 已封存（2026-12-11，按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 终止旧切片逐条续审；后续质检与训练主线统一见 [§9 STREAMING-JEV-ROUTE-B](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线)）。历史累计进度冻结归档：B0 校准批 `32/32`（2026-11-23）、B1 固定 test 批 `314/314`（2026-11-24，PR #16）、B2 三折 val 抽样批 `180/180`（2026-11-25）、B3 累计 `866` 条（另含试审 1 条），本批次身份有效确认合计 **1,393 / 1,633**；跨批次累计已 100% 覆盖全开发集 72 干净源 `471/471` `_fracture_` 与 `fold_0_train` 干净池全部 58 源 `886/886`（其中 `fold_0_train` 与 B3 的交集为 `745` 条），草稿/疑问/退回均为 0；未审核 **240 / 1,633**（`fold_0_val` 干净 223 条 + DEC-007 排除源 17 条）**不再逐片人工审完**，其中 223 条已转为 `§9` 源时间轴跳审提示。

### 目标

由用户逐片观看第 2 批清单（1,633 条候选）并填写五类 11 项片段标签，按来源聚簇、按 `B0 → B1 → B2 → B3` 批次顺序推进；人工决定写入独立的 [reviews.json](../data/subvideo-review/reviews.json)，供后续候选选取、训练与测评使用。

### 当前进展

- **实测数字口径（2026-12-08）**：以 [reviews.json](../data/subvideo-review/reviews.json)（SHA-256 `8c93a8278a51fe7b432f2eeaf3eb2b452caa9a0f1231854680e783b320ad5869`，最新时间戳 `2026-12-08T06:50:14.938016+00:00`）及当前批次清单（`manifest_sha256` = `c70686630c8fa0277305cc25a09821bc04ab853f6ce8a6ac3ca795998c08ac0f`）为准：不可变修订总数 **1,446** 条 = 本批次身份 **1,409** 条（对应 **1,393** 条有效确认候选：B0 32 + B1 314 + B2 180 + 试审 1 + B3 866）+ 旧批次身份 **37** 条（属历史隔离记录，不计入有效进度，不改写、不删除）。干净开发集 `1,076 / 1,299`（未审 `223`，全部位于 `fold_0_val`：`pre` 164 + `post` 31 + `coverage` 28；`fold_0_train` 干净池 `886 / 886` 已 100% 清零），DEC-007 排除开发源 `3 / 20`（未审 `17`），固定封存测试集 `314 / 314`（未审 `0`）。
- **B3 覆盖率、分层 `pre` 推荐与防漂移抽检工具已落地（PR #5，2026-12-07）**：[`script/subvideo_review/b3_coverage.py`](../script/subvideo_review/b3_coverage.py)（说明见 [B3 分层覆盖率看板、`pre` 队列推荐与防漂移抽检工具](subvideo-b3-coverage-and-drift.md)）已支持严格只读生成 `fold_0_train` / `all_clean_dev` 覆盖率看板、按画幅三档均衡输出 `recommend-pre` 队列（基于 2026-12-07 历史 `1,027` 快照，`--fold 0 --target-pre-total 200 --seed 20261201` 当时推荐补审 `+120` 条覆盖 37 源、使 `fold_0_train` `pre` 达 200 条与总干净样本达 640 条；现 `fold_0_train` 全部 446 条 `pre` 已清零），以及盲审抽检与差异比对（`drift-sample` / `drift-diff`）。
- **B2 审完与同源同角色比对（2026-11-25）**：B2 全部 180 条已确认（覆盖 87 个开发源及全部 37 条未审待关注候选）；同源同角色（≥2 条）共 31 组，其中 9 组存在字段取值差异（`video_0013`、`0024`、`0028`、`0040`、`0045`、`0057`、`0068`、`0084`、`0110`），均属不同切片窗口可见范围差异（不自动视为源表错误，亦未擅自改表）；B2 审核期间用户直接确认的开发集源表待改项（`video_0043` 2 字段、`video_0046` 1 字段）已登记至 [§8 SOURCE-RELABEL](#8-source-relabel--源标注待改清单与集中修正)。
- **审核工具与批次选择已就绪**：[审核工具](../script/subvideo_review/README.md)打开候选时按候选标签预填 11 项作为草稿初值，确认仍须人工点击（DF-047），源标签只作另列参考、不参与预填，不回写生成清单或源标注；`audit.json` 经身份核对后提供 63 条重点提示。`B0`（32 条）、`B1`（314 条）、`B2`（180 条 `explicit_ids`：三折 val 池 `432 / 440 / 447` 各抽 60 条未审候选，全收 37 条未审待关注、100% 覆盖 87 个未审开发源，详见 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md) §4）、`B3`（1,319 条开发集）在 [batches.json](../data/subvideo-review/batches.json) 中均已为 `ready`。
- **审核方法约定**：按来源聚簇连续审核；采用「两遍填法」（第一遍按画面给值，第二遍复核不确定与组合冲突项）；隔批做防漂移抽检。
- **历史规则与旧批次说明**：2026-11-16 起片段层模式／位置删除「无」，改按第 4 节证据门槛判断并按断裂状态分层评分（[DEC-004](decisions/0004-fragment-label-no-value-removal.md)、DF-049）；旧 1,621 批次的 18 条已确认候选（含 10 条旧值修订及早期 `video_0001` 试审）均随批次切换自然隔离为历史记录。生成层旧规则写入的「无」在审核展示与预填时映射为「无法判断」并提示，不改写清单字节。

### 下一步

- [x] B0 校准批已审完并留档（32/32 已确认，审完日期 2026-11-23，全部取自开发集，按来源分组聚簇）：
  - `video_0002`：`video_0002_unclamped_01`、`video_0002_unclamped_02`
  - `video_0013`：`video_0013_fracture_01`、`video_0013_pre_01`
  - `video_0014`：`video_0014_fracture_01`
  - `video_0015`：`video_0015_coverage_01`
  - `video_0017`：`video_0017_fracture_01`
  - `video_0021`：`video_0021_coverage_01`
  - `video_0026`：`video_0026_fracture_01`、`video_0026_fracture_02`、`video_0026_fracture_03`（同源连号聚簇块）、`video_0026_pre_01`
  - `video_0040`：`video_0040_pre_01`
  - `video_0045`：`video_0045_fracture_01`、`video_0045_pre_01`
  - `video_0050`：`video_0050_coverage_01`
  - `video_0052`：`video_0052_no_fracture_01`、`video_0052_no_fracture_02`
  - `video_0068`：`video_0068_pre_01`
  - `video_0071`：`video_0071_fracture_01`
  - `video_0074`：`video_0074_fracture_01`、`video_0074_fracture_02`、`video_0074_pre_01`、`video_0074_post_01`
  - `video_0080`：`video_0080_post_01`、`video_0080_post_02`
  - `video_0083`：`video_0083_fracture_01`
  - `video_0099`：`video_0099_fracture_01`、`video_0099_fracture_02`
  - `video_0106`：`video_0106_fracture_01`、`video_0106_post_01`、`video_0106_post_02`
- [x] B1 固定 test 批已审完并入库（314/314 已确认，2026-11-24，PR #16）：test 划分内未审核 0 条，草稿／疑问／退回均为 0；审核中发现的疑似源表错标已登记至 [§8 SOURCE-RELABEL](#8-source-relabel--源标注待改清单与集中修正)。
- [x] B2 三折 val 抽样批已审完并入库（180/180 已确认，2026-11-25）：规则以 `explicit_ids` 写入 `data/subvideo-review/batches.json`（`seed=20261124`，不含已审 33 条，全收 37 条未审待关注，详见 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md) §4）；已确认项全部归档于 `reviews.json`，审核中补充确认的开发集源表待改项已登记至 [§8 SOURCE-RELABEL](#8-source-relabel--源标注待改清单与集中修正)。
- [x] B3 旧切片审核已于 2026-12-11 按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 封存收口（历史累计已审 **866** 条，全开发集 `_fracture_` 471/471 与 `fold_0_train` 干净池全量 886/886 已清零；剩余 `fold_0_val` 223 条正式取消旧逐片续审，统一转作 [§9 STREAMING-JEV-ROUTE-B](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线) 源时间轴跳审提示，不再在本节派发新审核）。
- [x] 旧切片防漂移盲审抽检由 `§9` Phase 1 的 ZPD 三尺度质检（Fold 0 验证集 100% 4×4 拼图 + 黄筐 100% + 绿筐 `59-0 / 118-1` 验收抽检）接替，本节不再单独执行。

### 封存验收口径（2026-12-11）

- [x] B0（32/32）、B1（314/314）、B2（180/180）与 `fold_0_train` 全量 886/886 历史审核记录完整留档于 `reviews.json`（有效确认 1,393 条），支撑旧 Fold 0 对照基线复现与新源时间轴异常定位。
- [x] 审核中发现的源表错标已于 [§8 SOURCE-RELABEL](#8-source-relabel--源标注待改清单与集中修正) 原地修订结项；本节不再新增切片审核，后续数据冻结与抽检验收统一转入 [§9](#9-streaming-jev-route-b--在线流式-124-与-route-b-四头-jev-分类主线)。

### 限制与关联

- 本节与 `data/subvideo-review/reviews.json` 是人工审核进度的唯一权威入口。
- 审核由用户本人看画面执行，不以机器核验代替；本任务不运行模型、不训练、不测评，测试集候选仅参与看片与标签审核，不因此授权模型测试或用于训练。
- **守卫提示**：`script/subvideo_review/tests/test_batches.py` 直接解析本节 `### 下一步` 中的 32 条 B0 候选名及 [subvideo-eval-subset-draft.md](subvideo-eval-subset-draft.md) §4.3 中的 180 条 B2 候选名并与 `batches.json` 对账，调整清单时须同步保持格式一致。

---

## 7. MAPPING-NODE-RENAME — 重命名映射节点，消除 source_to_media 的方向误读

**状态：** 已解决（2026-11-24）。用户确认采用纯语义命名并升至 `five-label-input-record/3`、显式拒绝旧 v2 记录；代码、测试、契约文档与 `docs/facts.yaml`（`DF-052` 取代 `DF-041`）已同步完成。

### 目标

把 `frames[].frame_index_mapping` 的三个节点改成能直接体现层级方向的名称，消除 `source_to_media` 被误读为「源视频 → 媒体」的风险，并同步代码、记录 schema 与文档口径。

### 当前进展

- **已完成映射重命名与 schema 升级（2026-11-24）**：`media_to_clip` → `clip_to_model_input`（L2 → L3）、`source_to_media` → `clip_to_roi`（L2 → L1）、`roi_to_source` → `roi_to_original`（L1 → L0）；`RECORD_SCHEMA` 升级为 `five-label-input-record/3`。
- **旧记录显式拒绝已落地**：`read_records` 与 `verify_lineage` 对旧 `record_schema`（含 `/2`）以及含任一旧键名的记录均显式报错拒绝并点名新 schema 与新键名；`test_frames.py` 已补对应单元测试。
- **文档与事实库已对齐**：[输入记录专题](eval/input-record.md) §10、[帧对应抽帧取证](frame-correspondence-evidence.md) 与 `docs/facts.yaml`（新增 `DF-052` supersede `DF-041`，保留 `DF-041` 原结论作历史记录）已全部同步。

### 下一步

- [x] 拟定三个节点的新名称及旧名到新名的映射，并获用户确认（`clip_to_model_input`／`clip_to_roi`／`roi_to_original`）。
- [x] 在 `script/five_label_eval/frames.py` 更新输出字段名，同步记录 schema 版本（`five-label-input-record/3`）与合法性校验。
- [x] 同步 [输入记录专题](eval/input-record.md) §10 方向表与失效条件，并在 `docs/facts.yaml` 新增 `DF-052` supersede `DF-041`（不就地改写旧结论）。
- [x] 明确旧批次记录（含 `source_to_media` 键与 v2 schema）采用显式拒绝策略，写入文档并补单元测试。

### 完成标准

- [x] `frames.py` 输出、记录 schema、`docs/eval/input-record.md` §10 与 `docs/facts.yaml` 四处使用同一套新键名，无残留旧键名。
- [x] 旧批次记录的处理方式有明确说明（显式拒绝）与对应单元测试。
- [x] 全量测试与 `facts` 校验通过，命名契约变更证据落入 `docs/facts.yaml` 新条目（`DF-052`）。

### 限制与关联

- 清单上游字段 `output.frame_mapping.source_start_frame` 本身未改名，仍指 L1 ROI 空间起点。
- 关联 [输入记录专题](eval/input-record.md) §10、[帧对应抽帧取证](frame-correspondence-evidence.md)、DF-041（`superseded`）、DF-052。

---

## 8. SOURCE-RELABEL — 源标注待改清单与集中修正

**状态：** 已解决（2026-12-11 用户逐项拍板并原地修订结项）。10 源 13 处字段级勘误已按 2026-12-08 定案「四不动」原则原地合入 `data/annotation-table-full.csv`（新 SHA-256 `b4c687ba…9a57d93e`），同步更新 `docs/facts.yaml` DF-033 SHA 链、`data/split-inputs/source-groups-20261107.json` 与三份源级统计文档；完整指纹、连带核对与历史快照口径见[变更单](changes/2026-12-11-source-relabel-annotation-table-full.md)。

### 目标

集中记录人工审核片段时发现的源视频标注（[data/annotation-table-full.csv](../data/annotation-table-full.csv)）待修正项，待人工审核阶段收敛后一次性复核并改表，避免零散改表导致输入指纹反复变动。片段最终标签始终以片段画面为准，源标签只作参考。

### 结项进展（2026-12-11）

2026-11-24 对 [reviews.json](../data/subvideo-review/reviews.json)（当时 SHA-256 `c2a0ab5df72023de2527a3bf0a35ade758ffd3da994eac5563d4a21bb38cb3c8`）做同源同角色比对并结合 2026-11-25／2026-11-29 审核补充，合计登记 **10 个来源、13 个字段级条目**（7 个固定测试集 `test.json` + 3 个开发集，含 `video_0025` 关联备注及 2 条审查比对新发现待定项）。2026-12-11 用户已逐项拍板全部 4 条待定尾巴并授权原地改表；精简版结项清单见 [待修改原视频源标注字段（已结项归档）](pending-source-relabels.md)，10 源 13 处逐行定案值与依据已完整记录于[变更单](changes/2026-12-11-source-relabel-annotation-table-full.md)（其中 `video_0025` `异常_视频异常` 改为「否」并更新 `标注备注`、`video_0038` `异常_视频异常` 改为「是」、`video_0041` `现象_断后脱夹` 改为「否」且 `断裂模式` 保持「半脆半韧断裂」、`video_0043` 确认 `半脆半韧断裂` 且 `现象_伸长` 改为「是」）。

### 完成核对

- [x] 复核整片：对上述 10 个来源逐条回看源视频，区分源表错误与片段窗口可见范围差异。
- [x] 定最终值：逐项给出定案值与依据（含 4 条待定尾巴及 `video_0025` 关联备注）。
- [x] 备份 CSV：改动前已将 `data/annotation-table-full.csv` 备份至仓外位置，并记录改前／改后 SHA-256。
- [x] 占坑改表：已按 `AGENTS.md` 共享只读路径流程留存 `docs/changes/` 变更单并仅修改已定案字段与备注（保持 UTF-8 BOM、全 CRLF 与行序不变）。
- [x] 核对连带影响：已落实「已定案执行方案」全部记账与连带收尾（DF-033 SHA 链、`source-groups-20261107.json`、三份统计文档、老批次 `--audit-only` 复验提交、ROI 不重扫及 `DF-049` 适用边界），结论写入 `docs/changes/` 变更单。

### 完成标准

- [x] 全部 10 个来源、13 个字段级条目（含 `video_0025` 关联备注）复核完毕，每项有明确结论与可追溯依据。
- [x] 已执行改表：具备仓外备份、改前后 SHA-256 记录，且改动范围严格限于定案字段与备注。
- [x] 「已定案执行方案」各项连带影响核对完毕，结论写入 `docs/changes/` 变更单。

### 已定案执行方案与落实结果（2026-12-08 定案，2026-12-11 落地）

1. **落地策略（原地改源表 + 历史冻结、不回溯重建）**：已直接原地修订 `data/annotation-table-full.csv`（仓外备份 + 变更单 + 保持 UTF-8 BOM／CRLF／行序），未建 `override` 补丁文件。
2. **「四不动」红线（全部严格遵守）**：
   - 未动 `data/splits/three-fold/*.json`（保留现有三折划分，未因开发集来源 `video_0043`、`video_0046`、`video_0056` 重跑三折划分）；
   - 未动 `data/sub_video/`（保留第 2 批子视频清单与媒体）；
   - 未动 `docs/label.md`（保留 `label_rules_sha256` 不变）；
   - 未动 `data/subvideo-review/reviews.json`（历史有效确认 1,393 条片段记录 100% 保留）。
3. **记账与连带收尾（已全部落实）**：
   - **历史指纹与变更单**：保留 `data/splits/three-fold/manifest.json` 历史指纹不动，已在 `docs/changes/2026-12-11-source-relabel-annotation-table-full.md` 写明老批次 `--audit-only` 复验须检出提交 `0e788f3b4c5af65c988f6c0f81cab8155bbecfc2` 的 10 份原始输入快照。
   - **事实链与统计同步**：已在 `docs/facts.yaml` DF-033 追加新 SHA `b4c687ba…9a57d93e`，同步更新 [整体标签分布](label-distribution.md)、[划分设计](split/data-split-design.md)、[测评数据覆盖建议](research/evaluation-data-requirements.md) 与 `data/split-inputs/source-groups-20261107.json`（新 SHA `1b227538…6ad1e76db`），并在变更单中明确 `data/roi/manifest.json` 不重扫（保留历史快照、新任务读修订后 CSV）以及 `DF-049`「源标注层不动」仅限标签规则边界。

### 限制与关联

- 本条已于 2026-12-11 结项；如后续发现新源表错标，另启新清单或新一轮变更单。
- 关联 [变更单](changes/2026-12-11-source-relabel-annotation-table-full.md)、[待修改原视频源标注字段（已结项归档）](pending-source-relabels.md)、[§6 SUBVIDEO-HUMAN-REVIEW](#6-subvideo-human-review--人工审核新批次候选片段)、[§1 LABEL-ANNOTATION](#1-label-annotation--确认标签基准并进行人工标注)、[§4 DATA-HANDOFF](#4-data-handoff--梳理新标注到数据生成的衔接方案)、DF-033、DF-049。

---

## 1. LABEL-ANNOTATION — 确认标签基准并进行人工标注

**状态：** 已解决（2026-11-07）；本轮 110 条源视频标注、结果整理与材料类型补全已完成（后续术语统一于 2026-11-14 完成，6 处重标注于 2026-11-19 完成，当前 CSV SHA-256 为 `b4c687ba…9a57d93e`（2026-12-11 十源十三处勘误结项，见 [§8 SOURCE-RELABEL](#8-source-relabel--源标注待改清单与集中修正)））。

### 完成结果

- 按用户确认的 [标签说明](label.md) 完成 110 条源视频五类标签标注；无法定位精确断裂帧的视频按 DF-013 记录时间上下界，不视为漏标。
- 第二轮成果位于 `data/`：[标注表](../data/annotation-table-full.csv) 及本地原视频目录 `data/videos/`（媒体不入 Git，由 `.gitignore` 忽略），CSV 视频路径以项目根目录为基准；材料类型已按唯一视频 ID 和文件名从 `data/source/annotations/all_videos_tag.csv` 补全。
- 用户确认本轮无需维护旧原视频与旧子视频的对应关系。

### 历史验证记录（2026-11-07 本机基线）

以下为 2026-11-07 当时执行的完成范围记录（非当前 CSV 指纹，不作固定验收判据）：

- 基线 `5113c142bf7daa87d0f019e6f291a033034d2b37`：`csv.DictReader` 输出 `rows: 110`（有断裂 90、无断裂 4、无法判读 16），`all_new_paths_exist: True`、`all_paths_project_relative: True`；视频复制校验 `videos_hash_verified: 110`、`non_path_cells_equal: 2970`、`source_csv_unchanged: true`。
- 基线 `a54285cca53907b1e7d9f6fd9d7359c054a1b0ed`：回填材料类型空值 110 条后当时 CSV SHA-256 为 `d8ef6206da327971ad731ffcfdfeb31cfacc2c8c3775268cd1f38478cdbb6584`（后续版本演变见 `docs/facts.yaml` DF-033）。

---

## 9. STREAMING-JEV-ROUTE-B — 在线流式 12+4 与 Route B 四头 Jev 分类主线

**状态：** 进行中（**当前主线**，2026-12-11 按 [DEC-009](decisions/0009-streaming-4head-jev-route-b.md) 启动）。旧离线生成式 Fold 0 v1/v2/v3（`script/five_label_sft/`）已封存为 Ch3 对比对照组，不再推进旧 Fold 1/2。

### 目标

以 `Qwen3-VL-8B-Instruct` 为主干，落地去 `lm_head` 的 4 头线性分类架构（`tensile-jev-4head/1`）与 16 帧在线因果采样管线（初值 `12` 历史 + `4` 近 `2.0 s`），完成纯真实数据 Fold 0 首轮训练、温度校准及固定 16 帧预算下历史—近期偶数配比同折消融，并与旧生成式基线形成精度/延迟双维对照；随后按阶段扩展三折、多场景 6 轴隔离虚拟数据（离线物理曲线验真、纯视频交付以激活 `未夹紧`/`爆炸性断裂`）与单主线 `TensileAgent` 因果探测接入。

### 当前进展（2026-12-11 ~ 2026-12-17）

- **代码框架与源表真值已入主线**：PR #25（10 源 13 处源标注勘误）、PR #24（`script/jev_cls/` 四头模型、训练/校准 CLI、指标、FastAPI 服务与探针）、PR #23（`script/streaming_data/` 采样器、110 源时间轴导出、4 头标签派生与 ZPD 分筐拼图）均已合入 `main @ 37a07e6`，离线核心单测 72 passed。
- **`cub20` GPU 0 实机探针通过**：实测去 `lm_head`（省 1,244.7 MB）与 13 标签语义先验初始化 0 NaN；16 帧 `bf16` 推理中位耗时 `138.1 / 360.6 / 2,538.3 ms`；最重 `924×1232 × 16f` 全 `bf16` LoRA 峰值显存 `22,457.3 MiB`。
- **Phase 0 清理与口径统一**：本机 Orca 旧工作树、`TensileAgent-MiniCPM-Starter`、`cub20` `smoke4` 已清理，`DEC-009` 与 `config/eval_paths.json`（`cub20` profile）已对齐。
- **基座五档帧数饱和度实测封口（2026-12-17，Notion `TA-25`）**：在 `cub20` 双卡 A40（`vLLM 0.18.0`）完成零样本 `Qwen3-VL-8B-Instruct` 在 `eval-dev-v1`（210 片 / 87 源）上的 `2f / 8f / 16f / 24f / 32f` 共 1,050 次严格配对推理（0 失败，归档于 `cub20:/home/liuyang/workspace/outputs/probe-qwen3vl-base-frame-sweep-20261217-155214/`），实测确认总预算 **`K = 16`** 为能力与算力拐点（五类全对由 `2f` `4.76%`、`8f` `5.71%` 升至 `16f` `9.05%` 封顶，`24f` `9.05%` 零增益、`32f` `8.57%`；`eval-dev-v1` 中 `99.5%` 样本在 `32f` 未触发 `25.17M` 像素缩图条件下，`w_gt_400` `颈缩` 仍较 `16f` 反降 `7.14 pp`［机制上 `[推测]` 与高密度近似重复帧稀释时序注意力有关］，而强行调高 `longest_edge = 60M` 会使 `924×1232 × 32f` 全 `bf16` LoRA 峰值显存冲至 `29,138.2 MiB`、单步训练慢 `2.19` 倍）；同时严格限定在 **87 个洁净开发源**（与 21 个固定 `test` 源及 `DEC-007` 排除源零交集）内的 **62 条精确断裂源（`t_f >= 3.0 s`）** 上执行因果前缀覆盖模拟（`t_end = min(dur, t_f + 0.5 s)` 处满足「断前 `1.5 s` 内 `>=2` 帧 + 断后 `>=1` 帧」比例由 `14+2` 的 `0/62 [0.0%]` 跃升至 `12+4` 的 `62/62 [100.0%]`），结合 `temporal_patch_size = 2` 偶数时间步对齐约束，将 16 帧内历史—近期配比同折消融正式立项纳入 Phase 2（Notion `TA-26`）。

### 阶段路线与下一步

- [x] **Phase 0（收口与对齐）**：清理过期残留，落盘 `DEC-009`、刷新仓库台账与 Notion 论文大纲/过程台账。
- [ ] **Phase 1（110 源时间轴冻结与 ZPD 抽检）**：基于新版 CSV 导出 110 源时间轴草案；100% 拼图核验 Fold 0 验证集（29 有效源）与黄筐（定位 `video_0034`/`0036`/`0054` 异常区间、补标复材界面分离起点与颈缩起始时刻 `t_necking_start`）；绿筐通过 `59-0`（最多扩至 `118-1`）抽检后冻结 Fold 0 流式 JSONL。
- [ ] **Phase 2（`cub20` Route B Fold 0 首轮训练、同折 16f 配比消融与对照）**：
  - [ ] **纯真实 Fold 0 主线基线**：在 `cub20`（`CUDA_VISIBLE_DEVICES=0`）拉齐 `main` 跑通真 PyTorch 单测，执行纯真实 Fold 0（58 训练源 / 29 验证源，严守 `DEC-007` 排除与固定 `test` 隔离）全 `bf16` LoRA + 4 头训练与温度校准，输出与旧离线 Fold 0 v1–v3 的同源对照表；
  - [ ] **严格同折 16 帧历史—近期偶数配比消融（必做实验，Notion `TA-26`）**：因零样本基座真断裂正例召回 `< 5%` 不宜充当比例裁判，且 `temporal_patch_size = 2` 下奇数切分会导致历史末帧与近 `2.0 s` 首帧跨尺度混叠，在 Fold 0 固定相同训练/验证源、随机种子（`seed = 42`）、`3 epochs` 超参与同一份前缀时间锚点清单（覆盖未断稳定期、断前颈缩前兆期、刚断 `+0.5 s / +1.0 s` 瞬态期与中段异常），仅切换 `script/streaming_data/sampler.py` 的 `recent_k`（为 `16+0` 补全局均匀分支），同口径跑通 **`16+0`（全局均匀基线）/ `14+2` / `12+4`（当前先验初值）/ `10+6`（核心竞争组）/ `8+8`** 五组偶数配比对照，统一考核刚断 `+0.5 s` 检出 F1、`pre_fracture_warning` 提前预警命中率、四头综合宏 F1 与温度校准后 ECE，以实测数据拍板最终默认配比（若 `10+6` 显著占优则同步更新默认参数与 `DEC-009`）并产出论文 Ch4 §4.2 消融表。
- [ ] **Phase 3（三折扩展 + 新虚拟集与单主线 Agent 接入）**：视 Fold 0 结果与选定配比扩至 Fold 1/2；在 `BlenderTensileVideo` 落地 6 轴隔离 Train/Val 虚拟视频（离线物理曲线验真、纯视频交付）激活 2 个禁用槽位；在 `TensileAgent` 以去快慢脑的单主线因果探测（`probe_video_at(t_end)`，配合首帧静态自动 ROI 与收敛后 `TensileKnowledgeBase` 标准复核 SQLite 附件）接入 `tensile-jev-4head/1` 无状态服务。

### 完成标准

- Phase 1：Fold 0 验证集与黄筐 100% 核验、绿筐抽检通过且 21 个固定 test 源严格 0 泄漏。
- Phase 2：`cub20` 完整 PyTorch 测试通过、Fold 0 校准模型指标与推理延迟归档、与旧生成式基线形成可复现对照，**并完成固定 16 帧预算下 `16+0 / 14+2 / 12+4 / 10+6 / 8+8` 五组偶数配比同折消融归档与默认配比定案**。

### 限制与关联

- 「无法判读」是已填写的判断结果，其评价与训练用途已于 2026-11-14 按 [DEC-003](decisions/0003-five-label-eval-scope.md) 第 1 条确认；旧断裂帧数与旧派生字段存在冲突、未回填。
- 标注工具默认路径最初指向原表 `data/annotation/annotation-table-full.csv` 与 `data/source/videos`，已于提交 `9bfe34a` 切换为当前第二轮副本 `data/annotation-table-full.csv` 与 `data/videos`（见 `script/annotation/review_run_annotation.py`）。
- 标注 CSV、来源分组、划分清单与 ROI 非视频结果纳入 Git 管理（不等于已发布或已有独立备份）；视频媒体与运行锁继续忽略。
- 历史衔接追溯：此前约定为「数据重建、契约升级及代码适配待标签基准、输入和实施授权具备后另行安排」；当前已按 [§4 DATA-HANDOFF](#4-data-handoff--梳理新标注到数据生成的衔接方案) 阶段授权完成初裁与第 2 批候选生成，真实模型训练、测评与数据发布仍未获授权。旧 v4.1 材料留在原工作区供追溯。

---

## 附录：测评迁移计划删除前结论留档

2026-11-19 `docs/eval-migration-plan.md` 已删除；该文档自述「只写规格，不含代码」，规格仍未实现、迁移点判据① 未勾选，本仓 `script/` 无对应实现。以下保留删除前的结论原文留档（供 `docs/facts.yaml` DF-037 锚定追溯，不新建任务、不构成实施授权）：

本地 Mac | 链路梳理、输入与清单元数据、fake backend 切片验证、报告模板、判据与文档
本地产出永不作为测评结果
`fake` backend 的 `model_id` 固定为字符串 `fake`
命中 `fake` 即报错退出

---

**失效条件：** 当项目任务进度、生效数据批次、人工审核计数、关键决策或阻塞项发生变化时，须以当前仓库实测状态（含 `data/subvideo-review/reviews.json`、`docs/facts.yaml` 与 `docs/decisions/`）同步更新本台账；本文件不替代原始清单或审核记录作为数据源。
