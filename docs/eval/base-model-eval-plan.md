# 基座模型（base model）测评方案

**状态：2026-12-08 状态对齐（2026-11-25 方案稿 v6 已按本方案完成首轮第一梯队基座评测并归档）。** 第一梯队 3+1 款基座在冻结开发集 [`eval-dev-v1`](../../data/eval-subsets/eval-dev-v1.json)（210 条 / 87 源）上的 **14 组标准 Run**（含严格配对 Run A / Run B 与 `Qwen3-VL-8B-Instruct` 原生 `<video>` 8f/16f）及 **1 组 5 模式时序敏感度探针**均已于 2026-11-25 ~ 2026-12-07 在训练机实跑并归档于 [正式评测结果总入口](runs/README.md) 与 [三画幅档完整必报项分档报告](runs/width-band-breakdown.md)；首轮 SFT 主基座（`Qwen3-VL-8B-Instruct`）与 4090 QLoRA 配方已按 [DEC-008](../decisions/0008-finetune-base-model-and-sft-recipe.md) 锁定。以下正文保留 v6 方案结构、实验矩阵与验收口径作为方法基准（封存终测集 [`eval-test-v1`](../../data/eval-subsets/eval-test-v1.json) 仍保持 0 触碰；历史 v2–v6 修订摘要：v2 新增 §8.1 跑通判据并补充五类事实源指引，v3 字段计数 13→11，v4 补入画幅分档必报维度，v5 修正 §6 引言计数与不确定值口径，v6 按 [DEC-006](../decisions/0006-eval-frame-sampling-and-model-lineup.md) 同步第一梯队名单、8 帧口径、MiniCPM 参数与 GLM-4.1V 原生格式罚分口径）。

## 1. 目的

1. 下限锚点：没有 base 分数，「微调有效」不成立；base 必须与微调模型在同一批片段上配对比较。
2. 链路验证：当前没有任何训练产物，base 是唯一能端到端验证「抽帧→prompt→解析→评分」链路的被测对象。
3. 先验探测：base 在无画面时仍答对某些标签，说明该类别靠文字先验就能刷分，微调后的「提升」不可信。

## 2. 被测对象与身份

每条请求记录六项身份：基础权重标识、加载方式、prompt 版本、抽帧配置、解码配置、运行机器。六项写入 `model_id`、`prompt_id`、`input_id` 与运行记录，缺任一项不进入跨模型比较。

下表配置已按 `docs/decisions/README.md`、`docs/facts.yaml`（`DF-044`、`DF-053`）、[DEC-006](../decisions/0006-eval-frame-sampling-and-model-lineup.md) 与 [DEC-008](../decisions/0008-finetune-base-model-and-sft-recipe.md) 同步，第一梯队首轮实测身份与完整结果见 [正式评测结果总入口](runs/README.md)：

| 配置项 | 当前状态 | 说明 |
| --- | --- | --- |
| 基础模型选型 | **已完成首轮第一梯队 3+1 款评测并归档**（[DEC-006](../decisions/0006-eval-frame-sampling-and-model-lineup.md) / [DEC-008](../decisions/0008-finetune-base-model-and-sft-recipe.md)）：`openbmb/MiniCPM-V-4_5`、`Qwen/Qwen3-VL-8B-Instruct`、`OpenGVLab/InternVL3-8B-hf`、`OpenGVLab/InternVL3_5-8B-HF`（标准版，不含 ViR；历史非 HF 版 Run 亦原样留档） | 首轮 SFT 主基座已按 [DEC-008](../decisions/0008-finetune-base-model-and-sft-recipe.md) 锁定为 `Qwen3-VL-8B-Instruct`；第二梯队（`Keye-VL-1.5-8B`、`Ovis2.5-9B`）与第三梯队延后评估。 |
| 加载方式 | **已落地真实 `transformers` 与 `http`（vLLM 0.34.0）backend 并完成实跑**：`MiniCPM-V-4.5` 走本地 `transformers` 及 `vLLM` 双对照（DF-044 / DEC-006）；其余 3 款经 OpenAI-compatible `http`（vLLM）接入 | 除历史留档的 `20261125-minicpm-v45-runb-noimage-dev-v1`（仅作早期描述性对照，无权重快照且未在 `run_meta.json` 记解码参数，已由 `20261207` 严格配对 Run B 替代）外，其余已归档 Run 均已将加载路径、权重快照哈希与运行配置写入 `snapshot_identity.json`、`run_meta.json` 或 `predictions.jsonl.meta.json`。 |
| 单请求帧数上限与抽帧口径 | 固定 **8 帧**，采用方案 A（`evenly_spaced_inclusive`，全片均匀含首尾）；短片（`total_frames < 8`）采用 `fail_closed`（DF-044 / DEC-006）；另已增补 `Qwen3-VL-8B-Instruct` 原生 `<video>` 8f/16f 对照 | `frames.py` 默认帧数已对齐为 `8`；主评测消费预抽 L3 PNG，禁止服务端二次抽帧。 |
| 运行机器（本机 M4 无 GPU / 远程 GPU 节点） | **并列三台 GPU 节点**：当前 Fold 0 训练集群 `ibgua05`（`liuyang@10.64.199.65`，4× NVIDIA A40 46 GB，先完成 Fold 0 训练）+ 后续迁移目标集群 `liuyang@10.64.199.70`（因 `10.64.199.65` 磁盘空间无法开放扩容而新申请，待 Fold 0 完成后迁入并实探路径）+ 备用训练机 `dell-Precision-3660`（`liuyang@100.70.83.68`，1× RTX 4090，首轮基线实测归档节点，见 [DEC-008](../decisions/0008-finetune-base-model-and-sft-recipe.md)） | 本机产出永不作为正式测评结果（DF-037）；`config/eval_paths.json` 已并列同步 `gpu-cluster`（`10.64.199.65`）与 `gpu-train`（`100.70.83.68`）路径，`10.64.199.70` 待免密实探后再补 profile。 |
| 分辨率上限与 L3 PNG 缩放 | L3 PNG 保持 L2 原始分辨率（**`resize: null`**）；第一梯队 4 款模型 processor 实测 `max_pixels` / 切片规则均已核验并写入各 Run `snapshot_identity.json` 与 [分档报告](runs/width-band-breakdown.md) | 同一份 L3 PNG 兼顾 `DEC-005` 清晰人工核查与多模型复用；各模型 processor 实际 `max_pixels` 不可省略。 |
| 是否携带 temporal ids（MiniCPM-V-4.5 参数） | **首轮已按官方风格（`0.1 s` 量化 `temporal_ids` + `max_slice_nums=1`）完成 `tf` 实测并补齐 `vLLM` 严格配对 Run B 正式入榜**（[DEC-006](../decisions/0006-eval-frame-sampling-and-model-lineup.md)） | 后续可另起独立 `run_id` 与旧链路（`temporal_ids=None`、`max_slice_nums=2`、`max_pixels=65,536`）对照优化，两者不可混算；3b 顺序对照仍须关闭或重写时间编号防泄露。 |

## 3. 三层结构

| 层 | 内容 | 与微调模型的关系 | 前置依赖 |
| --- | --- | --- | --- |
| 层 1 主任务评分 | 五类 11 个叶字段（5 个顶层键）端到端 | 必须与微调模型完全同一套：同契约、同 prompt、同抽帧、同解码、同评分器，一个字都不改 | 人工审核 B1（314 条固定 test 候选中已审完的部分） |
| 层 2 链路健康度 | 格式合法率、抽取失败率、请求失败／超时／未处理率、组合冲突率 | 同一套输入；只作工程指标用，不计入能力指标 | 不依赖人工真值，链路打通即可跑 |
| 层 3 视觉／时序诊断 | 3a 无画面对照 → 3b 顺序对照（A→B / B→A）→ 3c 遮挡与正负配对 | 可换 prompt，但必须同候选、同抽帧规则、同身份记录方式 | 见第 7 节：3a 依赖抽帧链路，3b 依赖人工确认的样本，3c 依赖遮挡与正负素材 |

「五类 11 个叶字段」的具体清单不在本文复制（3 个单值 + 3 项异常 + 5 项现象 = 11 个叶字段，共 5 个顶层键；不是「13 项」，13 项指评分模块测试数）。口径依 `docs/design-test.md` 第 3 节与 DF-030（`docs/facts.yaml`）；本文不充当第二份口径表。

字段名与允许取值的**机器可读唯一事实源**是 `script/five_label/five_label_eval/score.py` 的 `SINGLES`（13–17 行）、`MULTIS`（18–19 行）、`FIELDS`（20 行）常量。特别注意：单值三类的不确定值写作「无法判断」，多项两类的取值写作「是」「否」「无法判断」（由同文件 `allowed()` 第 113 行给出），两者不可互换；评分器不做归一化，写错即 `invalid`。写 prompt 或契约时必须以该常量为准，不得按本文或设计文档手抄。

## 4. 实验矩阵与 run 组织

| run | 内容 | 主要产出 |
| --- | --- | --- |
| A | base + 主 prompt + 正常画面 | 层 1 + 层 2 |
| B | base + 主 prompt + 无画面 | 层 3a：承认信息不足／仍报具体标签／猜中原标签 |
| C | base + 诊断 prompt + 顺序版 | 层 3b：单题正确率 + 配对全对率 |

跑的顺序是 A → B → C。A 未跑通不谈 B。

### 4.1 run 隔离的技术约束（来自现有评分器代码事实）

- 一个 `predictions.jsonl` 只允许一个 `(run_id, model_id, prompt_id)` 三元组。主评分与诊断必须分文件，这正好强制两者不混算。
- 每条记录必填 `candidate_id`、`clip_sha256`、`run_id`、`model_id`、`prompt_id`、`input_id`、`request_id`，后五项为非空字符串；`raw_output` 键必须存在（可为 `null`）；`status` 限于 `success`、`request_failed`、`timeout`、`unprocessed`。
- 每个 `candidate_id` 每批只允许一条记录。重试或对照另起批次，同批不得多条。
- 未出现的预测记录按「未处理」计。

## 5. 一致性规则

- 主任务 11 个叶字段（5 个顶层键）：base 与所有微调模型完全一致，共用一份冻结的契约、prompt 与抽帧配置。
- 诊断题：不必与主任务同一套 prompt，但必须同候选、同抽帧规则、同身份记录方式。
- 报告：诊断结果不与主评分混算，单独 run、单独一节。

## 6. 指标与报告口径

以下前四条已由用户确认，本文直接沿用，不重开讨论；第 5 条为引用型补充，口径以输入契约为准。

1. 片段级与来源级双主并列，禁止合成总分；稀有来源 `n_sources < 3` 只报个案，且永远报 `n_sources`；只审了部分片段的源标 `partial`，不进来源级宏平均。
2. 工程准入线（失败率、超时率、格式合法率、未处理率）与能力指标只做描述；本轮不设能力阈值，第一批真实结果出来后再定。
3. 诊断题走独立请求 + 限定选项 + 子集非空匹配，报告附命中率与过度报出率。
4. 视觉／时序结果本轮只报告不筛选，红灯条件写成明文，例如「遮住关键区域后正确数不降」或「顺序题正确率≈50%」，命中即标记该模型结果不可解释。
5. **画幅分档必报**：候选片段实际尺寸跨 60×80 至 924×1232。按 `docs/eval/eval-subset.md` §1 定义的三档（宽 ≤ 200 / 200 < 宽 < 400 / 宽 ≥ 400）分别报告来源数、片段数、各标签的不确定比例（单值三类与多选叶项均按「无法判断」分别统计）与失败数；**同一标签不得跨档合并成一个数字**。三档定义与字段以该文档为准，本文不另立口径。

### 6.1 **base 阶段的主指标是失败率，不是准确率**

base 很可能大面积格式不合规或拒答。此时准确率低是格式失败造成的，不是「答错」。报告必须把 `request_failed`、`timeout`、`unprocessed`、`extraction_failed` 与「答错」并列呈现，否则会得出「基座能力接近 0」的假结论。

按 [DEC-006](../decisions/0006-eval-frame-sampling-and-model-lineup.md) 第 6 条，主评测榜单统一维护严格单 JSON 输出契约：未来若纳入 `GLM-4.1V` 等输出自带 `<answer>...</answer>` 包裹标签的模型，主榜采用**原生格式罚分**（不预埋解包分支）；若确需验证解包对照，须另起独立 `run_id` 并在报告中显式披露。

## 7. 依赖与排期

- 层 2 不依赖人工审核，链路打通即可跑。
- 层 1 硬依赖人工审核 B1：314 条固定 test 候选审完。
- 层 3a 依赖层 2 的抽帧链路；3b 依赖人工确认的 A（连通）／B（分离）样本；3c 依赖遮挡与正负素材的制作。
- 契约与 prompt 由后续「输入契约」工作产出并冻结后再跑。本方案只定测试结构，不含契约内容。

## 8. 验收标准

- [ ] 每个 run 有独立的 predictions 文件，且身份三元组唯一。
- [ ] 每条记录字段齐全，`raw_output` 键存在。
- [ ] 报告同时给出片段级与来源级，且不含合成总分。
- [ ] 失败与答错分列，`request_failed`／`timeout`／`unprocessed`／`extraction_failed` 计数明确。
- [ ] 未处理数量与分母明确。
- [ ] 诊断 run 单独成节。
- [ ] run A 是否通过按 §8.1 的 (a) 类判据判定，未使用格式合法率作为门槛

### 8.1 什么算跑通

「跑通」指数据链路与记录完整性，不指模型答得好不好。两类判据必须分开：

| 用途 | 内容 | base 阶段可否设硬门槛 |
| --- | --- | --- |
| (a) run 完整性 | 每个候选一条记录、必填字段齐全、`raw_output` 键存在、无中断崩溃、未处理数量明确、身份三元组唯一 | **可以且必须**：这是「这次跑有没有跑完」，与模型能力无关 |
| (b) 契约清晰度 | 格式合法率（`strict_format_valid` 通过比例）、抽取失败率 | **不可以**：base 阶段这两个数字本身是待测产出，不是门槛。设高门槛会导致 base 永远无法进入 run B |

判定规则：

1. **run A 的通过判据只取 (a)**：记录完整、身份唯一、失败原因分类齐全，即算「跑通」，可以进 run B。格式合法率高低不影响是否进 B。
2. **格式合法率在 base 阶段是产出指标**，按 §6.1 与失败率一并报告，不作为筛选条件。
3. **格式合法率转为准入门槛的时点**：仅当微调模型出现时（那时不合规说明训练或 prompt 有问题，而不是模型太弱）。此条只写时点，不写具体数字——数字属待决项。
4. 本文不设具体的失败率／格式合法率数值门槛；需要数值时由用户在拿到 run A 首份结果后确定。

## 9. 已知限制

- 单模型单次运行不代表稳定性；重复次数未定。
- 无对照素材时层 3 无法执行。
- base 的结果不能外推为「该任务不可学」。
- 真实与虚拟数据分开报告。

**失效条件：** 当评测子集、评分器版本（`five-label-score/3`）、`DEC-006`/`DEC-008` 基座与输入口径或本轮正式运行归档状态发生变化时，须同步核对本文状态说明与方法边界。
