# 共享只读路径变更单：`data/annotation-table-full.csv` 与 `data/split-inputs/source-groups-20261107.json`（10 源 13 字段集中勘误）

- **变更日期**：2026-12-11
- **所属线名**：`work/source-relabel-cleanup`
- **受保护对象**：`data/annotation-table-full.csv`、`data/split-inputs/source-groups-20261107.json`
- **保留与失效条件**：本变更单随 PR 合入后保留 **7 天**，到期清理；若 `data/annotation-table-full.csv` 发生新一轮经授权的勘误并生成新 SHA-256，本单作为历史留档由新变更单接续。

## 1. 变更前后文件指纹与备份

- **仓外备份位置**：`/Users/pcoffeep/.gemini/antigravity/brain/a1e89502-5986-44a2-92a1-6bf0f917717f/scratch/annotation-table-full.csv.bak-20261211`
- **`data/annotation-table-full.csv`**：
  - 变更前 SHA-256：`c928bea3d769eb16ad55ed7d872a877a3b4fd327d0af5422bc2bb682c1ec354c`（`22,458` 字节，UTF-8 BOM + 全 CRLF）
  - 变更后 SHA-256：`b4c687baa80eb71db2c8524e2fa8d15e4865e35ff60210020eb38a9d9a57d93e`（`22,476` 字节，UTF-8 BOM + 全 CRLF，行序与列序不变）
- **`data/split-inputs/source-groups-20261107.json`**（仅同步 `provenance.label_csv_sha256`，110 条来源分组内容逐项不变）：
  - 变更前 SHA-256：`a640cd71746f508f9e904208a699b68391b54c2c5c0acb9a9ced19b0c46adaa7`（`10,983` 字节）
  - 变更后 SHA-256：`1b227538e84b9199a33f8de5d6e0fc15f72179c7008abd927bfd34c6ad1e76db`（`10,983` 字节）

## 2. 经用户逐项拍板的 10 源 13 处勘误明细

| 源视频 ID | 划分 | CSV 行号 | 字段 | 原值 → 修正值 | 拍板依据 |
| :--- | :---: | ---: | :--- | :--- | :--- |
| `video_0005` | `test` | 6 | `断裂模式` | 脆性断裂 → 韧性断裂 | `coverage_01/02` 均见明显颈缩 |
| `video_0010` | `test` | 11 | `现象_伸长` | 无法判断 → 是 | `fracture` 5/8 与 `pre` 6/10 均判是 |
| `video_0019` | `test` | 20 | `现象_断后脱夹` | 否 → 是 | `fracture` 9/9 全判是 |
| `video_0025` | `test` | 26 | `断裂位置` | 无法判断 → 夹持根部 | `post` 3/3 与 `fracture_08~10` 可依试样标记确认夹持根部 |
| `video_0025` | `test` | 26 | `异常_视频异常` | 是 → 否 | 用户确认虽下夹具不可见，但试样位置标记清晰可判夹持根部 |
| `video_0025` | `test` | 26 | `标注备注` | `下夹具不可见，导致断裂位置不确定。` → `虽然下夹具不可见，但可依试样位置标记确认夹持根部断裂。` | 同步消除与新位置/异常结论矛盾的旧备注 |
| `video_0038` | `test` | 39 | `异常_视频异常` | 否 → 是 | 用户确认 ROI 裁剪后及中途画面存在抖动偏离，部分帧看不到完整试样 |
| `video_0041` | `test` | 42 | `现象_断后脱夹` | 是 → 否 | 用户确认仅断裂瞬间试样在夹具中跳动一下，非真正断后脱夹（`断裂模式` 保持 `半脆半韧断裂`） |
| `video_0043` | `dev` | 44 | `断裂模式` | 脆性断裂 → 半脆半韧断裂 | 用户确认整片为半脆半韧且可见明显伸长 |
| `video_0043` | `dev` | 44 | `现象_伸长` | 否 → 是 | 同上 |
| `video_0046` | `dev` | 47 | `现象_伸长` | 否 → 是 | 用户确认 |
| `video_0056` | `dev` | 57 | `现象_伸长` | 否 → 是 | 用户确认 |
| `video_0063` | `test` | 64 | `断裂位置` | 标距外非根部 → 标距内 | `fracture` 8/8 全判标距内 |

## 3. 「四不动」与历史快照声明

本次仅原地修正整片级源表真值（作为后续新流式时间轴真值表与整片评测的上游单一真源），严格遵守 2026-12-08 定案「四不动」红线：
1. 不动 `data/splits/three-fold/*.json`（保留既有三折划分，不因开发源 `video_0043/0046/0056` 重跑划分）；
2. 不动 `data/sub_video/`（保留第 2 批子视频与生成快照，不做回溯重建）；
3. 不动 `docs/label.md`（不改变 `label_rules_sha256`）；
4. 不动 `data/subvideo-review/reviews.json`（按 `ReviewApp` 身份核验，历史有效确认的 **1,393** 条切片审核与旧 Fold 0 v1/v2/v3 评测快照 100% 保持可复现；另 `video_0001_pre_02`/`_03` 两条旧主题哈希已自然隔离）。

## 4. 历史批次复验、ROI 清单与 `DF-049` 适用边界

1. **老批次 `--audit-only` 复验方式**：历史三折 `data/splits/three-fold/manifest.json`（绑定 2026-11-19 CSV SHA `c928bea3…` 与来源组 SHA `a640cd71…`）与第 2 批 `data/sub_video/` 均保持冻结、不做回溯重建。后续如需对第 2 批子视频重跑 `--audit-only` 复验，应从历史提交 `0e788f3b4c5af65c988f6c0f81cab8155bbecfc2` 检出生成时的 10 份精确输入文件（含旧版 CSV、来源组、划分与规则快照），该提交与 `data/sub_video/manifest.json` 所登记的输入身份摘要逐一对应。
2. **`data/roi/manifest.json` 处理决策（不重扫）**：本次明确**不重扫** `data/roi/manifest.json`，既不重编码视频，也不改写 2026-11-20 冻结的 ROI 历史标签快照（维持既有机器路径与历史批次绑定不变）。所有新任务（含流式时间轴真值导出、整片评测与论文源级分布统计）均以修订后的 `data/annotation-table-full.csv` 为唯一源标注真源，不从 `data/roi/manifest.json` 反读标签。
3. **`DF-049`「源标注层不动」的适用边界**：`DF-049`（`DEC-004`）所称「源标注层不动」仅限定**标签语义规则边界**——即片段层删除断裂模式/位置固定值「无」的规则不回溯改写源表，源表中 4 条 `未断裂` 记录的模式/位置仍合法保留「无」；该条款不限制对源表中经人工逐项核验确认的**事实错标**执行勘误。本次 10 源 13 处勘误未修改任何 `未断裂` 记录或「无」值规则（4 条 `未断裂` 行逐字节不变），与 `DF-049` 完全一致。
4. **连带同步清单**：本次同步追加 `docs/facts.yaml` DF-033 SHA 链，更新 `data/split-inputs/source-groups-20261107.json`、[`docs/label-distribution.md`](../label-distribution.md)、[`docs/split/data-split-design.md`](../split/data-split-design.md)、[`docs/research/evaluation-data-requirements.md`](../research/evaluation-data-requirements.md)、[`docs/pending-source-relabels.md`](../pending-source-relabels.md)、[`docs/TODO.md`](../TODO.md) 与 [`docs/guide.md`](../guide.md)。
