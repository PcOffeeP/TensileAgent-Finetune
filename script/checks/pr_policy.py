"""PR 模板状态机、受保护共享路径守卫与前缀变更探测。

由 `.github/workflows/pr-checks.yml` 调用，也可离线运行单测：
1. 三态 PR 模板校验：
   - Ready PR（is_draft=False）：禁止 `wip(lock):` 前缀，且必须填齐三大模板章节；
   - Lock Draft PR（is_draft=True 且标题以 `wip(lock):` 开头）：跳过正式三章节，
     要求正文非空且本次新增/修改的变更中至少包含一份结果树内有效的 `docs/changes/<name>.md` 变更单；
   - Normal Draft PR（is_draft=True 且非 `wip(lock):`）：跳过正式三章节（转正时强制校验），
     但同样受下方受保护共享路径守卫约束。
2. 受保护共享只读路径守卫（覆盖 Draft 与 Ready）：
   解析 `git diff --name-status --no-renames -z`（防重命名源路径丢失、防中文路径转义失真）；
   任何对全局共享只读路径的增/改/删/移出均触发守卫，且**仅本次新增或修改（`A`/`M`）**的
   `docs/changes/<name>.md` 变更单才计为有效凭证，删除过期变更单（`D`）不计入。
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

# `docs/` 下被代码/单测读取校验 SHA-256 或承载接口/架构/占坑契约、修改后仍须跑全量 pytest 的路径。
DOCS_PYTEST_REQUIRED_EXACT = frozenset({
    "docs/label.md",
    "docs/subvideo-current-logic.md",
    "docs/split/data-split-design.md",
    "docs/data-split-design.md",
    "docs/eval/output-contract.md",
    "docs/eval/agent-handoff-contract-draft.md",
    "docs/virtual-dataset-handoff-contract.md",
})
DOCS_PYTEST_REQUIRED_PREFIXES = (
    "docs/decisions/",
    "docs/changes/",
    "docs/eval/runs/",
)
_BACKUP_DIR_NAMES = frozenset({"backup", "backups", "bak"})

ACTIVE_CHANGE_RECORD_STATUSES = frozenset({"A", "M"})


@dataclass(frozen=True)
class ChangedEntry:
    status: str
    path: str


@dataclass(frozen=True)
class PolicyResult:
    ok: bool
    messages: tuple[str, ...]
    protected_hits: tuple[str, ...] = ()
    change_records: tuple[str, ...] = ()


def _normalize_rel_path(rel_path: str) -> str:
    norm = rel_path.strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def is_protected_shared_path(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    if norm in PROTECTED_EXACT_PATHS:
        return True
    if any(norm.startswith(prefix) for prefix in PROTECTED_DIR_PREFIXES):
        return True
    if norm.startswith("data/roi/") and norm.endswith(".json"):
        return True
    return False


def is_change_record_path(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    if not norm.startswith("docs/changes/") or not norm.endswith(".md"):
        return False
    name = Path(norm).name.lower()
    return name != "readme.md"


def parse_name_status_z(raw_bytes: bytes) -> list[ChangedEntry]:
    """Parse NUL-delimited output of `git diff --name-status --no-renames -z` losslessly (handles non-UTF-8 bytes & R/C)."""
    if not raw_bytes:
        return []
    raw_tokens = raw_bytes.split(b"\0")
    entries: list[ChangedEntry] = []
    i = 0
    while i < len(raw_tokens):
        status_raw = raw_tokens[i]
        if not status_raw:
            i += 1
            continue
        status_tok = status_raw.decode("ascii", errors="strict")
        code = status_tok[0].upper()
        if code in ("R", "C"):
            if i + 2 >= len(raw_tokens):
                raise ValueError(f"malformed rename/copy record in name-status -z: {status_tok!r}")
            old_path = raw_tokens[i + 1].decode("utf-8", errors="surrogateescape")
            new_path = raw_tokens[i + 2].decode("utf-8", errors="surrogateescape")
            if code == "R":
                entries.append(ChangedEntry(status="D", path=old_path))
            entries.append(ChangedEntry(status="A", path=new_path))
            i += 3
        else:
            if i + 1 >= len(raw_tokens):
                raise ValueError(f"malformed record in name-status -z: {status_tok!r}")
            path_str = raw_tokens[i + 1].decode("utf-8", errors="surrogateescape")
            entries.append(ChangedEntry(status=code, path=path_str))
            i += 2
    return entries


def normalize_changed_entries(
    changed_files: list[str] | list[ChangedEntry],
) -> list[ChangedEntry]:
    out: list[ChangedEntry] = []
    for item in changed_files:
        if isinstance(item, ChangedEntry):
            out.append(item)
        else:
            out.append(ChangedEntry(status="M", path=str(item)))
    return out


def has_prefix_change(entries: list[ChangedEntry], prefix: str) -> bool:
    norm_prefix = _normalize_rel_path(prefix)
    return any(_normalize_rel_path(e.path).startswith(norm_prefix) for e in entries)


def _is_fast_docs_markdown_path(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    if not norm or "\\" in norm or "\x00" in norm or norm.startswith("/"):
        return False
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    if not (norm.startswith("docs/") and norm.endswith(".md")):
        return False
    if is_protected_shared_path(norm) or norm in DOCS_PYTEST_REQUIRED_EXACT:
        return False
    if "contract" in Path(norm).stem.lower():
        return False
    if any(norm.startswith(p) for p in DOCS_PYTEST_REQUIRED_PREFIXES):
        return False
    dir_parts = [p.lower() for p in parts[:-1]]
    if any(
        d in _BACKUP_DIR_NAMES or d.startswith("backup_") or d.endswith("_backup") or d.endswith("-backup")
        for d in dir_parts
    ):
        return False
    return True


def is_docs_only_change(entries: list[ChangedEntry]) -> bool:
    """Return True iff entries is non-empty and every touched path is a pure non-contract `docs/**/*.md`."""
    if not entries:
        return False
    return all(e.status in ("A", "M", "D") and _is_fast_docs_markdown_path(e.path) for e in entries)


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
    changed_files: list[str] | list[ChangedEntry],
) -> PolicyResult:
    title_clean = (title or "").strip()
    body_text = body or ""
    body_without_comments = re.sub(r"<!--.*?-->", "", body_text, flags=re.DOTALL).strip()
    is_lock_title = title_clean.lower().startswith(LOCK_TITLE_PREFIX)

    entries = normalize_changed_entries(changed_files)
    protected_hits = tuple(sorted({e.path for e in entries if is_protected_shared_path(e.path)}))
    # Only newly added or modified change records remaining in the PR tree count as active locks.
    change_records = tuple(
        sorted(
            {
                e.path
                for e in entries
                if e.status in ACTIVE_CHANGE_RECORD_STATUSES and is_change_record_path(e.path)
            }
        )
    )
    errors: list[str] = []
    notes: list[str] = []

    if is_draft and is_lock_title:
        if not body_without_comments:
            errors.append("Lock Draft PR 正文为空，请填写变更单说明（意图、涉及资源、时间窗口、备份与回滚方式）。")
        if not change_records:
            errors.append("Lock Draft PR（标题含 wip(lock):）必须新增或更新至少一份 docs/changes/<日期>-<线名>-<对象>.md 变更单（删除旧变更单不计入）。")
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
            "检测到修改/移出全局共享只读路径 "
            f"{list(protected_hits)}，但本次 PR 未新增或更新有效的 docs/changes/<日期>-<线名>-<对象>.md 变更单"
            "（仅删除过期变更单不计入）；请先确认无其他在途 PR 占坑，并附带有效变更单说明意图、备份与回滚方式。"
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
        notes.append(f"受保护共享路径 {list(protected_hits)} 已附带有效变更单 {list(change_records)}。")
    return PolicyResult(
        ok=True,
        messages=tuple(notes),
        protected_hits=protected_hits,
        change_records=change_records,
    )


def _read_changed_entries(args: argparse.Namespace) -> list[ChangedEntry]:
    entries: list[ChangedEntry] = [ChangedEntry(status="M", path=p) for p in (args.changed_file or [])]
    if args.name_status_z_from:
        raw = Path(args.name_status_z_from).read_bytes()
        entries.extend(parse_name_status_z(raw))
    if args.changed_files_from:
        raw_text = Path(args.changed_files_from).read_text(encoding="utf-8")
        for line in raw_text.splitlines():
            s = line.strip()
            if s:
                entries.append(ChangedEntry(status="M", path=s))
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default=os.environ.get("PR_TITLE", ""))
    parser.add_argument("--body", default=None)
    parser.add_argument("--body-env", default="PR_BODY")
    parser.add_argument("--draft", default=os.environ.get("PR_DRAFT", "false"))
    parser.add_argument("--changed-file", action="append", default=[])
    parser.add_argument("--changed-files-from", type=Path, default=None)
    parser.add_argument("--name-status-z-from", type=Path, default=None)
    parser.add_argument(
        "--check-prefix",
        default=None,
        help="只检测变更条目是否命中指定路径前缀（命中返回 0，未命中返回 1）",
    )
    parser.add_argument(
        "--check-docs-only",
        action="store_true",
        help="检测变更是否 100%% 为免跑全量 pytest 的纯 docs/**/*.md 文档（是返回 0，否返回 1）",
    )
    args = parser.parse_args(argv)

    try:
        entries = _read_changed_entries(args)
    except (OSError, ValueError) as exc:
        print(f"❌ 变更列表解析失败: {exc}", file=sys.stderr)
        return 2

    if args.check_prefix is not None and args.check_docs_only:
        print("❌ --check-prefix 与 --check-docs-only 互斥", file=sys.stderr)
        return 2

    if args.check_docs_only:
        return 0 if is_docs_only_change(entries) else 1

    if args.check_prefix is not None:
        matched = has_prefix_change(entries, args.check_prefix)
        return 0 if matched else 1

    body = args.body if args.body is not None else os.environ.get(args.body_env, "")
    is_draft = str(args.draft).strip().lower() in ("1", "true", "yes")

    result = evaluate_pr_policy(
        title=args.title,
        body=body,
        is_draft=is_draft,
        changed_files=entries,
    )
    prefix = "✅" if result.ok else "❌"
    for msg in result.messages:
        print(f"{prefix} {msg}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
