# DEC-009：转向在线因果流式（12+4）与 Route B 四头 Jev 线性分类主线

- **决策状态：已确认。** 用户已于 2026-12-11 基于组会导师 5 点反馈、双模型独立咨询与 `cub20` GPU 0 实机探针结果，正式拍板切换至本主线，并已完成基础模块入库（PR #23、#24、#25）。
- **记录日期：2026-12-11。**
- **适用范围：** 在线流式帧采样（`script/streaming_data/`）、Route B 四头 Jev 分类模型与训练/推理协议（`script/jev_cls/`，`tensile-jev-4head/1`）、源级时间轴真值与 ZPD 三尺度质检闭环、三画幅主叙事退出边界，以及既有离线生成式 SFT（`script/five_label/five_label_sft/`）的封存处置。
- **验证状态：** `script/streaming_data/tests` 与 `script/jev_cls/tests` 核心离线单测（72 passed）与全仓 `facts --baseline` 已在 `main @ 37a07e6` 通过；`cub20`（`liuyang@10.64.199.70`，GPU 0 NVIDIA A40 46 GB）实机探针已实测验证去 `lm_head`、语义先验初始化、16 帧推理耗时与全 `bf16` LoRA 显存峰值；正式 Fold 0 流式训练待 Phase 1 时间轴冻结后启动。

---

## 背景

2026-12-10 组会汇报后，导师针对原有「离线五类 11 字段生成式 SFT + 三画幅分档主报告」路线提出 5 项结构性建议：审视三画幅分类必要性、移除「伸长/颈缩」等中间现象的硬监督目标、以多分类线性头替代生成式 `lm_head` 提速、转向逐帧实时流式判别以对接 Agent 平台，以及结合应力-应变曲线辅助识别未夹紧打滑等异常。结合 `cub20` 实机测得的性能边界，项目主线收敛如下。

---

## 决定

### 1. 架构切换：Route B 四头 Jev 线性分类 + 全 `bf16` LoRA

- **模型改造（[`script/jev_cls/model.py`](../../script/jev_cls/model.py)）**：继续沿用 [DEC-008](0008-finetune-base-model-and-sft-recipe.md) 锁定的 **`Qwen3-VL-8B-Instruct`** 视觉-语言主干，**移除 1,244.7 MB 的生成式 `lm_head`**，改为 4 个并行分类线性头（13 个语义先验初始化中文标签，0 NaN），输出版本化契约 `tensile-jev-4head/1`（[`script/jev_cls/schema.py`](../../script/jev_cls/schema.py)）：
  - **Head 1 `断裂状态`**（3 类 Softmax）：`未断裂 / 发生断裂 / 无法判断`（流式模式下起点必然连通，移除独立 `已断裂` 类）；
  - **Head 2 `断裂模式`**（4 类 Softmax）：`韧性断裂 / 半脆半韧断裂 / 脆性断裂 / 无法判断`；
  - **Head 3 `断裂位置`**（4 类 Softmax）：`标距内 / 标距外非根部 / 夹持根部 / 无法判断`；
  - **Head 4 `质量与分层`**（2 维独立 Sigmoid）：`视频异常`（全时监督，未知/未定位证据屏蔽不误作负例）、`界面分离`（仅复材参与监督，非复材门控输出 `不适用`）；
  - **禁用槽位（v1 显式留空）**：`未夹紧`（真实仅 1 源 `video_0002`）与 `爆炸性断裂`（真实仅 1 源 `video_0040`）统一输出 `disabled_insufficient_sources`，待后续新多场景虚拟集补齐后激活。
- **移除中间现象监督，保留颈缩前兆预警**：不再把 `伸长 / 颈缩 / 开裂 / 断后脱夹` 作为模型分类头输出；但不对 `未断裂` 一刀切屏蔽 Head 2/3——早期无颈缩阶段监督为 `无法判断`，一旦进入可见颈缩阶段（`t >= t_necking_start`），允许输出 `pre_fracture_warning`（`未断裂` + `韧性断裂` + 预测部位）。
- **`cub20` 实机基线与精度红线**：2026-12-11 在主力训练机 `cub20`（GPU 0 NVIDIA A40 46 GB，所有作业必须设 `CUDA_VISIBLE_DEVICES=0` 避开被占用的 GPU 2/3）实机探针（每档预热后 3 轮推理中位耗时 + 单步 `loss.backward()` 已分配显存峰值；仓内轻量脚本 [`script/jev_cls/probe_cub20.py`](../../script/jev_cls/probe_cub20.py) 对应单次计时与前向/反向峰值自检，不含优化器状态）测得：16 帧 `bf16` 推理中位耗时为 `138.1 ms`（`160×320`）/ `360.6 ms`（`320×480`）/ `2,538.3 ms`（`924×1232`）；最重 `924×1232 × 16f` 全 **`bf16` LoRA**（`r=16`，43.7M 参数）前向+反向显存峰值 `22,457.3 MiB`，在 46 GB A40 上留有 >23 GB 空间容纳 AdamW 状态无需退回 QLoRA（若后续在 24 GB 4090 上开启完整 AdamW 优化器状态，须先另行实测显存或配合 `paged_adamw_8bit`）。**硬红线**：禁止 `--dtype float16` 解冻 `visual/merger`（无 GradScaler 下 AdamW 更新会变 NaN，代码已强制拒绝）。

### 2. 数据与质检范式：在线因果 12+4 采样 + 源时间轴真值 + ZPD 三尺度质检

- **统一在线采样（[`script/streaming_data/sampler.py`](../../script/streaming_data/sampler.py)）**：采用「12 帧历史均匀 + 4 帧最近 2 秒 = 16 帧」严格因果窗口，严禁未来帧泄漏（`frame_timestamps[-1] <= t_end`），向 `Qwen3VLProcessor` 显式传入真实帧时间戳供 M-RoPE 编码。Phase 3 对接 `TensileAgent` 时，须在服务端明确短前缀预热期（`< 2` 帧）行为并校验调用端显式传入不等间隔真实 `frame_timestamps`（避免缺省回退固定 24 fps）。
- **单一源表真值与 ZPD 分筐（[`script/streaming_data/init_timeline.py`](../../script/streaming_data/init_timeline.py)、[`derive_labels.py`](../../script/streaming_data/derive_labels.py)、[`qa_gate.py`](../../script/streaming_data/qa_gate.py)）**：以 PR #25 勘误后的 `data/annotation-table-full.csv`（SHA-256 `b4c687ba…9a57d93e`）为上游源表，复用既有 `reviews.json` 有效确认的 1,393 条记录定位局部异常区间，将剩余 223 条未审 `fold_0_val` 切片转为时间轴跳审提示；对源级标为“视频异常=无法判断”或“视频异常=是但尚无局部异常区间”（如 `video_0034`/`0036`/`0054`）的样本，在人工定位补齐区间前代码层强制屏蔽异常位监督（`aux_mask[0]=0`）并路由入黄筐；验证集 100% 经 4×4 拼图把关，训练集按风险入黄筐全审、绿筐按 `59-0 / 118-1` 验收抽检。严格延续 [DEC-007](0007-dev-test-dedup-exclusion.md) 排除 `video_0006`/`video_0079` 并封存 21 个固定 test 源。

### 3. 三画幅退出主叙事，旧离线 SFT 封存为对照组

- **三画幅定位调整**：三画幅分档不再作为论文主结论与核心报告框架，退居内部误差排障与推理延迟（`138 ms` vs `2.54 s`）诊断维度。
- **旧离线生成式 SFT 封存**：`script/five_label/five_label_sft/` 及 Fold 0 v1/v2/v3 归档评测结果**不删除**，完整保留作论文 Ch3「离线生成式 JSON + QLoRA vs 在线 4 头 Route B」对照组；**正式取消**旧路线 Fold 1/2 离线训练与 `fold_0_val` 223 条旧切片逐条续审。
- **虚拟数据与曲线耦合边界**：旧 50 条纯 dev Blender 视频（仅参考 8 个开发源）**不混入**纯真实 v1 训练；待纯真实 Fold 0 跑通后，再于 `BlenderTensileVideo` 按「共享物理内核 + 6 轴 Train/Val 场景族隔离」新生成「未夹紧 / 爆炸性断裂」及同步载荷-位移曲线，并由 `TensileAgent` 接入 `tensile-jev-4head/1` 实时流式服务。

---

## 取代关系与失效条件

- **取代关系**：本决定取代 [DEC-008](0008-finetune-base-model-and-sft-recipe.md) 中「离线五类生成式 QLoRA 作为正式训练主线」以及已清退的旧 `tensile-vlm/v5` 离线生成式跨仓草案；保留 [DEC-006](0006-eval-frame-sampling-and-model-lineup.md)、[DEC-007](0007-dev-test-dedup-exclusion.md) 与 [DEC-008](0008-finetune-base-model-and-sft-recipe.md) 关于主基座选型、源级三折隔离与近重复排除的有效结论。
- **失效条件**：当 Route B 4 头架构变更、新增/激活禁用分类槽位（如 `未夹紧`/`爆炸性断裂` 正式纳入监督）、采样窗口预算改变或进入 `eval-test-v1` 终测阶段时，须修订本决定或新增后续 DEC 记录。

## 2026-12-31 修订 · 界面分离监督与评测

本节更新上文「仅复材参与监督」的决定。当前契约为 `tensile-jev-4head/2`，辅助头依次预测视频异常、界面分离、未夹紧、爆炸性断裂。本次 v1.5 仅指审核后样本的监督口径，词表、Schema 版本和摘要均不变。

- 非复材在末四张实帧中至少有一张可见时提供界面分离负例，全遮挡时屏蔽。复材仍按起点、可见证据和人工判断派生。训练可以单独调整非复材负例与复材正例的权重。
- 验证时不向解码器提供材料，分别报告复材、全域和非复材误报。服务仅在请求明确给出非复材时返回「不适用」。旧数据屏蔽了非复材，比较全域指标前须统一样本版本和解码方式。
- 若材料适用范围、近期可见帧规则或接口门控发生变化，须重新核查迁移与指标分母。
