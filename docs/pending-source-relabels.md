# 待修改原视频源标注字段（已结项归档）

> **状态：已于 2026-12-11 原地合入 `data/annotation-table-full.csv` 结项。**  
> 本轮 10 个来源、13 处字段级勘误（含 `video_0025` 备注及 `TODO.md` §8 补充的 `video_0038`/`video_0041` 待定项）均已获用户逐项拍板并原地修订，严格遵守「四不动」（不动 `data/splits/three-fold/*.json`、不动 `data/sub_video/`、不动 `docs/label.md`、不动 `reviews.json`）。完整变更单与前后指纹见 [`docs/changes/2026-12-11-source-relabel-annotation-table-full.md`](changes/2026-12-11-source-relabel-annotation-table-full.md)。

- **修订前 SHA-256**：`c928bea3d769eb16ad55ed7d872a877a3b4fd327d0af5422bc2bb682c1ec354c`
- **修订后 SHA-256**：`b4c687baa80eb71db2c8524e2fa8d15e4865e35ff60210020eb38a9d9a57d93e`

## 已完成修订明细（10 源 13 处）

1. `video_0005`（L6，`test`）：`断裂模式` `脆性断裂 → 韧性断裂`
2. `video_0010`（L11，`test`）：`现象_伸长` `无法判断 → 是`
3. `video_0019`（L20，`test`）：`现象_断后脱夹` `否 → 是`
4. `video_0025`（L26，`test`）：`断裂位置` `无法判断 → 夹持根部`、`异常_视频异常` `是 → 否`、`标注备注` 更新为「`虽然下夹具不可见，但可依试样位置标记确认夹持根部断裂。`」
5. `video_0038`（L39，`test`）：`异常_视频异常` `否 → 是`
6. `video_0041`（L42，`test`）：`现象_断后脱夹` `是 → 否`（`断裂模式` 保持 `半脆半韧断裂`）
7. `video_0043`（L44，`dev`）：`断裂模式` `脆性断裂 → 半脆半韧断裂`、`现象_伸长` `否 → 是`
8. `video_0046`（L47，`dev`）：`现象_伸长` `否 → 是`
9. `video_0056`（L57，`dev`）：`现象_伸长` `否 → 是`
10. `video_0063`（L64，`test`）：`断裂位置` `标距外非根部 → 标距内`

**失效条件：** 若后续发现新的原视频源表错标并开启新一轮勘误清单，由新清单或 `docs/TODO.md` §8 接续更新。
