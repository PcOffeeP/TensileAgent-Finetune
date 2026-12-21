# 跨仓虚拟拉伸数据集传输契约（`tensile-virtual-dataset/2`）

**唯一真理源**：[`config/contracts/tensile_virtual_dataset_v2.json`](../config/contracts/tensile_virtual_dataset_v2.json)（与上游 `BlenderTensileVideo/contracts/tensile_virtual_dataset_v2.json` 逐字节镜像，自带 `contract_hash` 并由双仓单测守卫）。

**失效条件**：当跨仓数据包结构、分区用途/签收门禁、时间轴事件词表、同步曲线 6 核心列或防泄漏隔离边界发生变化时，须同步升版或修订 JSON 契约工件、更新双仓校验器与固定哈希测试，并更新本文。

---

## 1. 职责边界

- **上游（`BlenderTensileVideo`）**：只交付源级只读静态资产——3:4 ROI 视频、对最终 MP4 实跑 `ffprobe` 得到的逐帧时间戳（`timestamps.jsonl.gz`）、唯一权威源时间轴（`timeline_v2.json`）、配对表（`pairs.json`）、同步物理曲线（`curves/*.csv`）及完整性清单（`dataset_manifest.json` + `<split>/manifest.json`）。
- **下游（`TensileAgent-Finetune`）**：通过 [`script/checks/virtual_dataset.py`](../script/checks/virtual_dataset.py) 强制经 `dataset_manifest.json` 校验与加载，全权负责因果采样、无损 PNG 抽帧、训练期 ROI 抖动、四头目标派生与固定节拍回放清单生成。
- **数据层与模型层解耦**：本契约**不绑定**任何下游模型分类头协议（不出现 `tensile-jev-4head` 名称或哈希），亦不修改真实 87 源三折划分、真实 `reviews.json` 或 `script/streaming_data/review.py` 的真实源审核门禁。

## 2. 四分区用途与分级签收门禁

| 分区 | `use` | 正式消费所需 `acceptance.status` | 下游行为约束 |
| :--- | :--- | :--- | :--- |
| `train` | `train_augment` | `sampled_accepted` 或 `human_accepted` | 共享域外训练增广池（不拆真实三折），须显式 `allow_training=True` 才可加载；`preview` 仅允许 `allow_preview=True` 调试并打 `preview_only` 标记 |
| `validation` | `virtual_val` | `human_accepted`（逐条 `qa_status="reviewed"`） | 永久禁训；仅产出独立虚拟诊断评测指标，不混算进真实 Fold val 主指标 |
| `test` | `held_out` | `human_accepted`（逐条 `qa_status="reviewed"`） | 永久禁训、禁开发调参；仅独立终测可读 |
| `curves` | `paired_curves` | `sampled_accepted` 或 `human_accepted` | 默认禁训；供视频-曲线同步耦合分析与验证 |

## 3. 防泄漏与可选审计字段

- **跨仓必检硬底线**：任意两个不同分区之间 `source_ids` 与 `video_sha256s` 严格零重叠；所有虚拟 ID 不得碰撞真实 `video_*` 命名空间、真实三折/`test.json` 或 `DEC-007` 排除清单；`script/data_split/exclusions.py` 永久拦截 `veval_`、`t1b_`、`vval_`、`vtest_` 进入训练；顶层 `dataset_manifest.json` 内嵌 `non_train_guard.by_split`，确保只向训练机同步 `dataset_manifest.json` + `train/` 时仍可本地拦截非训练视频。
- **上游可选审计字段**：`scene_family`（兼容旧 `rig` 整数与未来 `pipeline/` 资产池 ID）与 `physics` 为可选审计字段；当两分区均提供非空值时校验跨分区零重叠（允许同分区控制对共享），缺省时不阻塞历史迁移批次。
- **同步曲线核心列**：按唯一列名读取 `frame, time_s, crosshead_mm, load_N, engineering_strain, engineering_stress_MPa`（允许扩展列穿插/追加，载荷统一牛顿 `N`，`abs(time_s - pts[frame]) <= 1e-6` s），并在 `curves/manifest.json` 声明 `strain_method` 与 `curve_origin`。

## 4. 校验命令

```bash
# 全包或单分区（部分同步）校验
.venv/bin/python -m script.checks.virtual_dataset /path/to/roi34-20261221-r2-v2

# 以预览模式校验并加载 train 分区（需显式双开关）
.venv/bin/python -m script.checks.virtual_dataset /path/to/roi34-20261221-r2-v2 \
  --split train --allow-training --allow-preview
```
