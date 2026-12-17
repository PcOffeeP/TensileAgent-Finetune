# Project Agent Instructions

> 仅保留自动化检查无法替代的项目不变量；直交 `main` 拦截、PR 模板与 Draft/Ready 状态机、共享路径变更单、备份目录禁止、文档路径与 `facts.yaml` 基线均由 `.git/hooks/pre-commit`、`tests/` 及 `.github/workflows/pr-checks.yml` 强制。

## 项目不变量

- **分支与合并红线**：在独立 `work/*` 分支提 PR 至 `github/main`；严禁直推 `main`、严禁自行合并 PR、不本地 `--ff-only` 合并主线。
- **共享只读路径协同**：修改 `data/annotation-table-full.csv`、`data/splits/`、`data/split-inputs/`、`data/roi/*.json`、`data/eval-subsets/` 或训练机共享媒体前，先运行 `gh pr list --state open` 确认无在途 PR 占坑，再以 `wip(lock):` Draft PR + `docs/changes/<日期>-<线名>-<对象>.md` 占坑（完成后保留 7 天删除）。
- **准入检查（合并前必跑；纯非契约 `docs/*.md` 改动可免跑 `pytest`，但仍须分别跑通下方两项 `facts` 检查）**：
  ```bash
  .venv/bin/python -m pytest
  .venv/bin/python -m script.checks.facts --baseline
  .venv/bin/python -m script.checks.facts --check-doc-paths
  ```
- **双机边界**：Mac 用于开发与轻量检查；GPU 训练、推理、正式评测与长媒体处理在训练机执行，用前先核对其状态。
- **文档纪律**：新建文档写明失效条件；权威操作文档的新增或重写须由不同 Agent 独立核查。

## 主 Agent 工作流

- **独立 worktree**：新任务前先运行 `bash script/sync_and_clean.sh`，再用 `git worktree add --no-track ../TensileAgent-Finetune-<线名> -b work/<线名> github/main` 建工作树；按需查阅相关代码与文档（无需冷启动通读全仓台账）。
- **清理预授权**：已合入 `github/main` 且干净的本地 `work/*` 分支/worktree 已永久预授权通过 `bash script/sync_and_clean.sh` 清理；主线、未合并或脏工作树严禁删除。
- **并行约束**：路径不重叠可并行，重叠时先声明者优先、冲突由后到者解决且禁强推；不因他人未提交改动停工，不在共享 worktree 内 `git switch`。
