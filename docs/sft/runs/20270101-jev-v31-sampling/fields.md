# 数据表和逐拍字段说明

本说明对应 TA-V31-9-M0-M8-20270101。时间轴、输入矩阵、模型、处理器、解码或计分定义改变后失效。下表文件均位于本报告的 `results/` 子目录。时间单位为秒，帧号从 0 开始，折号从 0 开始。CSV 使用带 BOM 的 UTF-8，来源编号保留 `video_` 前缀。

## 在哪里查

| 文件 | 一行代表什么 | 可回答的问题 |
| --- | --- | --- |
| [summary.csv](results/summary.csv) | 一个主配置 | 9 组完整回放各自的结果 |
| [strata.csv](results/strata.csv) | 一个配置下的一个分层 | 取 `group=fold` 即 27 个折与配置组合。其他分层为材料、事件类型和视频时长。同一来源跨分层维度重复出现 |
| [sources.csv](results/sources.csv) | 一个配置下的一个验证来源 | 定位新增检出、丢失、无机会及长尾误报 |
| [negative_bands.csv](results/negative_bands.csv) | 可判未断拍的一个分组 | 预警阶段、距事件上界的时间、已观察时长、当前异常的误报分布 |
| [contrasts.csv](results/contrasts.csv) | 一个配置对的一个来源级指标 | 同源配对差、95% 区间、分折方向和来源名单 |
| [interaction.csv](results/interaction.csv) | 一个短窗口相对 2 秒窗口的差中差 | 近期帧配额从 4 增到 8 的转移率差是否随窗口变化 |
| [P1.csv](results/P1.csv) | 一种时间编码与一个真值组 | 固定画面时模型输出是否随时间编码变化 |
| [P1_detail.csv](results/P1_detail.csv) | 一个诊断拍与一种时间编码 | 某拍输入 token 是否变化，H1 是否翻转 |
| [P2.csv](results/P2.csv) | 一个配置和一个局部终点 | 时钟偏移后的绝对机会、共同来源及配对变化 |
| [P2_detail.csv](results/P2_detail.csv) | 一个精确来源、一个配置和一个相位 | 检出与转移的可评价性、帧覆盖和成功与否 |
| [event_windows.csv](results/event_windows.csv) | 精确事件附近一个原相位决策拍和一个配置 | 报告案例和逐拍对照页所用真值、预测、帧序号和 H1 原始分值 |

## 主表如何读

- `exact_all` 包含全部精确断裂事件。`exact` 只计至少有一个可判断后拍的精确事件。`no_post_opportunity` 没有断后观察机会，不能当漏检。`opportunity_05` 和 `eligible_pair` 分别要求 0.5 秒内有可判断后拍、该拍的紧邻前拍可判未断。某源适用性为 0 时，对应的成功计数 0 不表示失败。
- `transitions` 要求上述相邻两拍的 H1 依次为未断、断裂。`det_05` 和 `det_1` 按决策时刻减精确事件时刻，分别在 0.5 秒和 1 秒内检出。`det_05_no_prior_tick_fp` 剔除前一可判未断拍已经报断、随后延续的情况，保留前拍预测无法判断的情况。`exact_detected` 为全片最终检出的精确来源数。`median_delay` 只对已检出的精确来源取中位数。
- `range_*` 以区间上界为界，单列可观察来源、0.5 秒和 1 秒内检出与检出延迟。`range` 为有可判断后拍的区间来源数。来源表的 `event_time` 和 `delay` 对精确事件及区间事件分别取相应的时刻或上界。
- `negative_ticks` 为可判未断拍数。`fp_ticks` 统计其中报断的拍。`fp_episodes` 将相邻误报合并成段，任一非误报拍均中断，包括不可判拍。每拍贡献 0.5 秒。`fp_min_micro` 为总段数除以总负暴露分钟，`fp_min_source_macro` 为有负暴露来源的每源段率等权平均。来源表 `fp_min` 在无负暴露时留空。分组表的 `starts` 按误报段的第一拍归组，不切分跨组段。
- `masked` 为真值无法判断的拍数，`masked_called` 为其中报断拍数，`abstain` 为所有拍中预测无法判断的拍数。`reversals_adjacent` 为两个连续可判断后拍从已报断到非报断的次数，后者含无法判断。`reversals_skip_mask` 另允许跨遮挡。
- `warning_n` 为可判预警正拍。`warning_tp` 的预测条件是 H1 未断且 H2、H3 至少一个给出明确类别。`warn_fp` 和 `warn_fp_episodes` 在可判未断且明确无预警的拍上统计。`post_mode`、`post_site` 和 `warning_mode`、`warning_site` 分阶段统计 H2 模式和 H3 位置，分母排除无法判断及忽略标签，不要求 H1 同时正确。`_n`、`_ok`、`_un` 依次为有效拍、正确拍、模型无法判断拍。
- H4 仅评真值掩码有效的拍。`anomaly`、`delam`、`noncomp_delam`、`unclamped`、`explosive` 分别指视频异常、复材界面分离、非复材界面分离、未夹紧和爆炸性断裂。`_tp`、`_fp`、`_fn` 以拍为单位。`delam_eligible`、`delam_detected` 以有界面分离正拍的复材来源为单位。材料仅用于事后分层。
- `global_equivalent_ticks` 表示索引与全局均匀抽样完全相同的拍，含均匀回退和索引恰好一致的情况。M1 用全部帧计算历史间隔，其他组取实际近期窗外帧。至少 2 个历史帧才计，先逐拍求相邻时间差均值，再在来源内平均，最后对有效来源等权平均得 `gap_macro`。`first_ge2`、`first_ge3` 统计首个可判断后拍中至少 2 张、3 张断后帧的精确来源数。

## 配对及诊断

- `contrasts` 中方向为 a 减 b，比例差乘 100 得百分点。`fp_min` 的正值表示误报增多，`gain` 在该行仅表示数值上升。双侧精确 McNemar 及三项 Holm 校正只用于预注册的三项转移比较，其他行无该检验。配对区间在折内重采配对来源 10,000 次，固定随机种子 20270101，取 2.5 和 97.5 百分位。区间是逐比较的，未做同时覆盖校正。
- P1 的 `max_diff` 为同拍 H1 三个 logits 相对真实时钟的最大绝对差，`mean_max_diff` 对诊断拍取平均。`token_change` 用处理器输出的输入 token ID 列表摘要比较，`flip` 为 argmax 类别变化。
- P2 的字段后缀 0 对应原相位，1 对应 +0.25 秒。`eligible` 按当前终点统计有机会的来源数，`no_opportunity` 为 65 减去该数量。`hits`、`ge2` 在各自可评价集合统计，`common_hits`、`common_ge2` 限两相位交集。`delta`、`gain` 和 `loss` 的方向为偏移减原相位。该窗口不能估计全片误报率。

## 逐拍文件的连接方式

GPFS 的 `predictions/<source_id>/predictions.jsonl` 每行以 `fold, source_id, config, phase, t_end, clock` 唯一定位。取 `phase=0, clock=real` 得主实验，取 `p1=true` 得 P1 四种编码。P2 原相位从主实验按精确事件前 1 秒至后 1.5 秒取闭区间。偏移部分为 `phase=0.25` 的全部行。P1 和 P2 原相位均可与主实验行重合。

`frame_timestamps` 与 `frame_indices` 为实际观察，`encoded` 为时间编码输入，`t_end` 为决策时刻。`reference` 取末帧共同真值，`targets` 保留输入相关原监督。`logits` 四个键的类别顺序见 [schema.py](../../../../script/jev_cls/schema.py)。`origin` 是同拍同图同时间计算的最先配置。双卡切换前四个来源的设备由分配表 `owner=-1` 和保留的原始摘要指认，实际为 0 号卡。后续各行另有物理卡 UUID 和调度版本，见 [设备记录](dual/devices.json)。

## 如何核验本次交付

### 数据与代码身份

| 对象 | 记录 |
| --- | --- |
| 实验分支的基点 | `4abcabf330eb42e81131e40d9ac52ea6ed3c69db`，含 Fold 1、2 归档 |
| 训练提交 | 三折均为 `30dcbfc31541d1dd339cc33d1b5a34b5c9937c31`。对照 [依赖锁](../../../../script/jev_sampling/runtime.json) 中的 20 个原版文件，含划分、时间轴、采样、标签、模型和运行依赖 |
| 抽帧回放 | `7d5b97c7290118493e4cf6db8cd394f64966458a`，[方案](../../../../script/jev_sampling/protocol.md) · [生成计划](../../../../script/jev_sampling/plan.py) · [输入核验](../../../../script/jev_sampling/audit.py) · [推理](../../../../script/jev_sampling/replay.py) · [计分](../../../../script/jev_sampling/metrics.py) · [汇总](../../../../script/jev_sampling/score.py) |
| 来源交接与设备隔离 | `55a86f83cda6c14317fc8ba4ffb946fedeb4d219`，[追加方案](../../../../script/jev_dual/protocol.md) · [调度程序](../../../../script/jev_dual/worker.py) · [交接标记](dual/handover.json) · [设备分配](dual/assignment.json) |
| 原始输入 | [交接配置](../../../../script/jev_sampling/TA-V31-9_M0-M8_实验配置与预检_20270101.json) 的 SHA-256 为 `132ac2bee79022e84a583b63cc7cc8c11927dcc6f08fb6cd7c04a2997911c68c`。交接核验脚本的原值为 `778aead7a35b751f04b6e9ad95d79200c682aa34c1f1f69d3de0bc8d6890e7c7`。[本轮副本](../../../../script/jev_sampling/verify_jev_v31_sampling.py) 额外断言 P2 的四项计数，副本摘要在运行清单内 |
| 资产与环境 | [模型及处理器摘要](../../../../script/jev_sampling/model.sha256) · [87 份 ROI 摘要](../../../../script/jev_sampling/roi.json) · [运行清单](manifest.json)，含 43 项资产、31 项代码与数据文件、87 份逐源计划摘要、三折校准及推理前确定的 317 个诊断拍 |
| 运行与调度身份 | `run_id=4f34b71696f8ee10209e91af41400439f3fee4503e1f3e195488ebe6569a5af0`，`worker_id=ff010813971da849a2e277aa45ccc8a4906219c7f313826415b37f86662d7616` |
| 检查依据 | [小批回执](pilot.json) · [全部分片与表格摘要](results/receipt.json) · [逐源设备与检查记录](dual/devices.json) · [复算回执](crosscheck.json) · [审查及自测](review.md) |

输入 JSON 保留预检时的状态和本机版本，用于确定实验条件。正式输出以本轮运行清单、表格和回执为准。评测结束后打开完整分片无需模型或原始视频。校验运行清单所列依赖需要保留本实验工作树及对应 Git 版本。

### 只读复核

在本实验本地工作树根目录，Python 3.11 或更高版本可核对代码、原始配置、运行身份、结果表和 87 个来源的摘要对应关系。校验不发起推理。

```bash
R=docs/sft/runs/20270101-jev-v31-sampling
.venv/bin/python -B "$R/verify_delivery.py"
```

需要复查源时间戳时，使用有开发集 ROI 和 ffprobe 的只读仓库。它按验证来源白名单逐个取 PTS，并检查 9 个抽样计划摘要、各折拍数、覆盖数与 P2。

```bash
.venv/bin/python -IB script/jev_sampling/verify_jev_v31_sampling.py /Users/pcoffeep/AgentPlayground/active-projects/TensileAgent-Finetune
```

在授权的 cub20 连接中，可将本地 [分片核验](verify_delivery.py) 或 [独立复算](crosscheck.py) 从标准输入送入冻结环境。以下命令均从本地工作树运行，无须写入远端代码目录。前一个核对真实分片、封存表及代码摘要，后一个从 87 份 JSONL 重建 H1 主要计数、配对检验和相位机会，检查 P1 同图、四头旧归档差异及来源身份。不要用 Python 的优化模式执行。

```bash
R=docs/sft/runs/20270101-jev-v31-sampling
host=liuyang@10.64.199.70
remote='G=/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace
D=$G/outputs/TA-V31-9-M0-M8-20270101
cd "$D/code" || exit 1
export PYTHONPATH="$D/code" CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
"$G/miniconda3/envs/vlm-sft/bin/python" -B -'
ssh -o BatchMode=yes "$host" "$remote --gpfs" < "$R/verify_delivery.py"
ssh -o BatchMode=yes "$host" "$remote" < "$R/crosscheck.py"
```

### 复现实验的边界

原始运行使用 [预检与小批入口](../../../../script/jev_sampling/replay.py) 的 `pilot`，三折比对全部通过后以 `run` 启动单卡。追加授权后仅在第四个来源封存完毕、第五个来源开始前使用 [双卡入口](../../../../script/jev_dual/worker.py) 接续。两进程分别只见一张物理 A40，进程内均为逻辑卡 0。主进程等待两卡退出后重建计划、逐源核验、统一评分并原子发布。原输出目录保留只读使用，重建数据须用新实验编号、独立目录和新身份，不能覆盖本次封存记录。双卡授权仅限本次运行。

图表使用 [绘图代码](figures.py) 读取结果表，经摘要校验后导出。Python 绘图依赖包括 Matplotlib、NumPy、Arial、Arial Unicode MS，以及 nature-figure 的 `audit_panel_alignment.py`。离线页面分别由 [逐拍对照生成器](cases.py) 和 [Markdown 页面生成器](render_report.py) 生成，后者使用 markdown-it-py。直接打开已生成的页面或图表无需这些依赖。
