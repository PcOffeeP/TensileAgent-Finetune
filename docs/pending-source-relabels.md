# 待修改原视频源标注字段（已确认）

对应源表：`data/annotation-table-full.csv`（共 9 个来源、11 个字段；除 `video_0043`、`video_0046`、`video_0056` 属开发集外，其余 6 个来源均属固定测试集 `data/splits/three-fold/test.json`）。

1. `video_0005`（第 6 行）：
   - `断裂模式`：`脆性断裂` → `韧性断裂`
2. `video_0010`（第 11 行）：
   - `现象_伸长`：`无法判断` → `是`
3. `video_0019`（第 20 行）：
   - `现象_断后脱夹`：`否` → `是`
4. `video_0025`（第 26 行）：
   - `断裂位置`：`无法判断` → `夹持根部`
   - `异常_视频异常`：`是` → `否`
   - 附带备注待确认：原 `标注备注` 为「`下夹具不可见，导致断裂位置不确定。`」，改表时需一并确认清空或改写。
5. `video_0041`（第 42 行）：
   - `现象_断后脱夹`：`是` → `否`
6. `video_0043`（第 44 行，开发集）：
   - `现象_伸长`：`否` → `是`
   - `断裂模式`：`脆性断裂` → `半脆半韧断裂`
7. `video_0046`（第 47 行，开发集）：
   - `现象_伸长`：`否` → `是`
8. `video_0056`（第 57 行，开发集）：
   - `现象_伸长`：`否` → `是`
9. `video_0063`（第 64 行）：
   - `断裂位置`：`标距外非根部` → `标距内`

**已定案执行口径（2026-12-08 用户确认）：** 先继续攒批、不阻塞 Fold 0 微调与评测（`script/five_label_sft/`、`script/five_label_eval/`、`script/subvideo_review/` 均不直接读源表 CSV）；待后续人工审核收尾、或需要整片级 Agent 评测／源级统计前，再原地改回 `data/annotation-table-full.csv`（不另建 override 双轨文件），且坚持「四不动」——不动 `data/splits/three-fold/*.json`、不动 `data/sub_video/`、不动 `docs/label.md`、不动 `reviews.json`。完整清单与收尾步骤见 `docs/TODO.md` §8（`SOURCE-RELABEL`）。

**失效条件：** 上述字段合入 `data/annotation-table-full.csv` 或被 `docs/TODO.md` §8（`SOURCE-RELABEL`）正式修订取代后失效；若后续再审出新的已确认源表错标，须同步更新本文件。
