"""PR 模板状态机与受保护共享路径守卫。

由 `.github/workflows/pr-checks.yml` 调用，也可离线运行单测：
1. 三态 PR 模板校验：
   - Ready PR（is_draft=False）：禁止 `wip(lock):` 前缀，且必须填齐三大模板章节；
   - Lock Draft PR（is_draft=True 且标题以 `wip(lock):` 开头）：跳过正式三章节，
     要求正文非空且改动列表包含至少一份 `docs/changes/<name>.md` 变更单；
   - Normal Draft PR（is_draft=True 且非 `wip(lock):`）：跳过正式三章节（转正时强制校验），
     但同样受下方受保护共享路径守卫约束。
2. 受保护共享只读路径守卫（覆盖 Draft 与 Ready）：
   命中全局共享只读路径时，PR 改动中必须包含 `docs/changes/<name>.md` 变更单。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys

REQUIRED_READY_SECTIONS = (
    "## 一句话总结",
    "## 提交步骤清单",
    "## 准入检查实测结果",
)

LOCK_TITLE_PREFIX = "wip(lock):"

PROTECTED_EXACT_PATHS = (
    "data/annotation-table-full.csv",
)

PROTECTED_DIR_PREFIXES = (
    "data/splits/",
    "data/split-inputs/",
    "data/eval-subsets/",
)


@dataclass(frozen=True)
class PolicyResult:
    ok: bool
    messages: tuple[str, ...]
    protected_hits: tuple[str, ...] = ()
    change_records: tuple[str, ...] = ()


def is_protected_shared_path(rel_path: str) -> bool:
    norm = rel_path.strip().lstrip("./")
    if norm in PROTECTED_EXACT_PATHS:
        return True
    if any(norm.startswith(prefix) for prefix in PROTECTED_DIR_PREFIXES):
        return True
    if norm.startswith("data/roi/") and norm.endswith(".json"):
        return True
    return False


def is_change_record_path(rel_path: str) -> bool:
    norm = rel_path.strip().lstrip("./")
    if not norm.startswith("docs/changes/") or not norm.endswith(".md"):
        return False
    name = Path(norm).name.lower()
    return name != "readme.md"


def _check_ready_sections(body: str) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    empty: list[str] = []
    for heading in REQUIRED_READY_SECTIONS:
        pattern = rf"(?m)^{re.escape(heading)}\s*$"
        match = re.search(pattern, body)
        if not match:
            missing.append(heading)
            continue
        start = match.end()
        next_heading = re.search(r"(?m)^##\s+", body[start:])
        section = body[start : start + next_heading.start()] if next_heading else body[start:]
        cleaned = re.sub(r"<!--.*?-->", "", section, flags=re.DOTALL).strip()
        if not cleaned:
            empty.append(heading)
    return missing, empty


def evaluate_pr_policy(
    *,
    title: str,
    body: str,
    is_draft: bool,
    changed_files: list[str],
) -> PolicyResult:
    title_clean = (title or "").strip()
    body_text = body or ""
    body_without_comments = re.sub(r"<!--.*?-->", "", body_text, flags=re.DOTALL).strip()
    is_lock_title = title_clean.lower().startswith(LOCK_TITLE_PREFIX)

    protected_hits = tuple(sorted({f for f in changed_files if is_protected_shared_path(f)}))
    change_records = tuple(sorted({f for f in changed_files if is_change_record_path(f)}))
    errors: list[str] = []
    notes: list[str] = []

    if is_draft and is_lock_title:
        if not body_without_comments:
            errors.append("Lock Draft PR 正文为空，请填写变更单说明（意图、涉及资源、时间窗口、备份与回滚方式）。")
        if not change_records:
            errors.append("Lock Draft PR（标题含 wip(lock):）必须附带至少一份 docs/changes/<日期>-<线名>-<对象>.md 变更单。")
        if not errors:
            notes.append("Lock Draft PR 校验通过（转正为 Ready for review 时将强制校验正式 PR 模板）。")
    elif is_draft:
        notes.append("普通 Draft PR：暂跳过正式 PR 模板三章节校验（点击 Ready for review 时强制校验）。")
    else:
        if is_lock_title:
            errors.append("Ready for review 的 PR 标题不得保留 wip(lock): 前缀，请按正式格式更新标题。")
        missing, empty = _check_ready_sections(body_text)
        if missing:
            errors.append(f"PR 正文缺少必需章节: {missing}")
        if empty:
            errors.append(f"PR 正文以下章节内容为空（请填写实际内容，不要只留模板注释）: {empty}")

    if protected_hits and not change_records:
        errors.append(
            "检测到修改全局共享只读路径 "
            f"{list(protected_hits)}，但本次 PR 未包含 docs/changes/<日期>-<线名>-<对象>.md 变更单；"
            "请先确认无其他在途 PR 占坑，并附带变更单说明意图、备份与回滚方式。"
        )

    if errors:
        return PolicyResult(
            ok=False,
            messages=tuple(errors),
            protected_hits=protected_hits,
            change_records=change_records,
        )

    if not notes:
        notes.append("PR 模板章节完整且共享路径守卫通过。")
    elif protected_hits:
        notes.append(f"受保护共享路径 {list(protected_hits)} 已附带变更单 {list(change_records)}。")
    return PolicyResult(
        ok=True,
        messages=tuple(notes),
        protected_hits=protected_hits,
        change_records=change_records,
    )


def _read_changed_files(args: argparse.Namespace) -> list[str]:
    files: list[str] = list(args.changed_file or [])
    if args.changed_files_from:
        raw = Path(args.changed_files_from).read_text(encoding="utf-8")
        files.extend(line.strip() for line in raw.splitlines() if line.strip())
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default=os.environ.get("PR_TITLE", ""))
    parser.add_argument("--body", default=None)
    parser.add_argument("--body-env", default="PR_BODY")
    parser.add_argument("--draft", default=os.environ.get("PR_DRAFT", "false"))
    parser.add_argument("--changed-file", action="append", default=[])
    parser.add_argument("--changed-files-from", type=Path, default=None)
    args = parser.parse_args(argv)

    body = args.body if args.body is not None else os.environ.get(args.body_env, "")
    is_draft = str(args.draft).strip().lower() in ("1", "true", "yes")
    changed_files = _read_changed_files(args)

    result = evaluate_pr_policy(
        title=args.title,
        body=body,
        is_draft=is_draft,
        changed_files=changed_files,
    )
    prefix = "✅" if result.ok else "❌"
    for msg in result.messages:
        print(f"{prefix} {msg}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
