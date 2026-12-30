# Phase 1 流式时间轴与 Fold 0 人工审查归档

> 失效条件：当 Phase 1 87 条 dev 视频时间轴或 Fold 0 `12+4` 787 条审查决策升级至新版本（如 `dev-timeline-v3.json`、`fold0-r5`）或全量 1,000+ 真实视频新基线替换当前归档时，本目录中的旧版说明需同步更新或标记归档失效。

本目录用于持久化保存 Phase 1 流式 4-Head 数据生产与人工审查的权威结果（本机 `audits/` 目录已被 `.gitignore` 忽略，故通过独立 PR 归档入库并同步至训练机 `cub20`）。

## 文件清单与校验和

| 文件 | 说明 | SHA-256 |
| :--- | :--- | :--- |
| `dev-timeline-v2.json` | 87/87 条 clean dev 视频的逐帧时间轴与异常区间权威标注（`check_review` / `check_authority` 零报错） | `c54a24eb9390ef3e0af4ad9da624c2f53a8a47e22acd0107b4be94688eb16ea1` |
| `fold0-r4-review-decisions.json` | Fold 0 `12+4` 生产集全部 787 条样本的人工审查与改标记录（对应训练机 `cub20` 产物 `/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/phase1-dataset-fold0-r4`，配对 `schedule.json` SHA-256 `baea789e1b7cf341d53489d828b378cdc72d175e0500a4d66da5db9d5298edc8`） | `f022c03b4b64276871bfa8e613846feba56534f828d70dedcf8059cd5ef8eacc` |

## Fold 0 787 条人工审查汇总

- **完成度**：`787 / 787` 全部审完（`unreviewed = 0`）
- **通过（`pass`）**：`620` 条（其中绿箱 `train_green_bin` `42 / 42` 全部通过，`PASS_FULL_AUDIT`）
- **已改标（`corrected`）**：`85` 条（`train_yellow_high_risk` 78 条、`train_yellow_audit_only` 7 条），已携带修改后的 4-Head `targets`，可直接被 `script.streaming_data.grid_review_4x4 --apply-decisions` 写回训练 JSONL
- **旧版仅标错（`error`）**：`82` 条（`val_all_review` 30 条、`train_yellow_high_risk` 52 条）

> [!NOTE]
> 上述 `82` 条 `error` 记录产生于上线「直接改标」功能之前的早期审查阶段：每条均保留了人工备注（如 `视频异常：否`、`颈缩不明显`、`断裂状态：无法判断` 等），但 `targets` 仍为原始生成标签。在正式执行 `--apply-decisions` 生成 Phase 2 修正版 JSONL 前，需先决定是否将这 82 条按备注补齐为 `corrected`（否则 `--apply-decisions` 仅会覆盖 `85` 条 `corrected` 样本）。
