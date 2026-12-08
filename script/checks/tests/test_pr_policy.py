from __future__ import annotations

from pathlib import Path
import pytest

from script.checks.pr_policy import (
    evaluate_pr_policy,
    is_change_record_path,
    is_protected_shared_path,
    main,
)

VALID_READY_BODY = """## 一句话总结

更新检查门禁并清理过期文档。

## 提交步骤清单

- [x] Step 1: 落地机械检查

## 准入检查实测结果

- `pytest`: 全部通过
- `script.checks.facts --baseline`: 退出 0
"""


@pytest.mark.parametrize(
    "path",
    [
        "data/annotation-table-full.csv",
        "data/splits/dev-exclusions.json",
        "data/splits/three-fold/fold_0_train.json",
        "data/split-inputs/source-groups-20261107.json",
        "data/roi/manifest.json",
        "data/roi/decisions.json",
        "data/eval-subsets/eval-dev-v1.json",
    ],
)
def test_protected_shared_paths_are_detected(path: str) -> None:
    assert is_protected_shared_path(path) is True


@pytest.mark.parametrize(
    "path",
    [
        "data/subvideo-review/reviews.json",
        "data/README.md",
        "data/roi/README.md",
        "script/checks/facts.py",
        "docs/changes/2026-12-08-audit-lock.md",
    ],
)
def test_non_protected_paths_are_not_flagged(path: str) -> None:
    assert is_protected_shared_path(path) is False


def test_change_record_path_matches_only_docs_changes_md() -> None:
    assert is_change_record_path("docs/changes/2026-12-08-data-lock.md") is True
    assert is_change_record_path("docs/changes/README.md") is False
    assert is_change_record_path("docs/guide.md") is False


def test_ready_pr_passes_with_complete_template_and_normal_files() -> None:
    res = evaluate_pr_policy(
        title="chore(checks): tighten CI guards",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=["script/checks/facts.py"],
    )
    assert res.ok is True


def test_ready_pr_rejects_wip_lock_prefix() -> None:
    res = evaluate_pr_policy(
        title="wip(lock): update splits",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=["docs/changes/2026-12-08-splits.md"],
    )
    assert res.ok is False
    assert any("wip(lock):" in m for m in res.messages)


def test_ready_pr_rejects_missing_or_empty_sections() -> None:
    res = evaluate_pr_policy(
        title="feat: add check",
        body="## 一句话总结\n<!-- only comment -->\n",
        is_draft=False,
        changed_files=["script/checks/facts.py"],
    )
    assert res.ok is False
    assert any("缺少必需章节" in m for m in res.messages)
    assert any("内容为空" in m for m in res.messages)


def test_lock_draft_pr_passes_with_body_and_change_record() -> None:
    res = evaluate_pr_policy(
        title="wip(lock): update annotation csv",
        body="# 变更单\n意图：集中修正源标注；备份于仓外。",
        is_draft=True,
        changed_files=["docs/changes/2026-12-08-relabel.md", "data/annotation-table-full.csv"],
    )
    assert res.ok is True


def test_lock_draft_pr_rejects_missing_change_record_or_empty_body() -> None:
    res = evaluate_pr_policy(
        title="wip(lock): update splits",
        body="<!-- empty -->",
        is_draft=True,
        changed_files=["data/splits/dev-exclusions.json"],
    )
    assert res.ok is False
    assert any("正文为空" in m for m in res.messages)
    assert any("docs/changes/" in m for m in res.messages)


def test_normal_draft_pr_skips_template_sections_but_still_guards_protected_paths() -> None:
    ok_res = evaluate_pr_policy(
        title="draft: prototype helper",
        body="WIP notes",
        is_draft=True,
        changed_files=["script/checks/pr_policy.py"],
    )
    assert ok_res.ok is True

    blocked_res = evaluate_pr_policy(
        title="draft: tweak split-inputs",
        body="WIP notes",
        is_draft=True,
        changed_files=["data/split-inputs/source-groups-20261107.json"],
    )
    assert blocked_res.ok is False
    assert any("全局共享只读路径" in m for m in blocked_res.messages)


def test_ready_pr_touching_protected_path_requires_change_record() -> None:
    blocked = evaluate_pr_policy(
        title="data: update eval subset",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=["data/eval-subsets/eval-dev-v1.json"],
    )
    assert blocked.ok is False

    allowed = evaluate_pr_policy(
        title="data: update eval subset",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=[
            "data/eval-subsets/eval-dev-v1.json",
            "docs/changes/2026-12-08-eval-subset.md",
        ],
    )
    assert allowed.ok is True


def test_cli_reads_changed_files_from_file(tmp_path: Path) -> None:
    changed = tmp_path / "changed.txt"
    changed.write_text("script/checks/pr_policy.py\n", encoding="utf-8")
    code = main(
        [
            "--title",
            "chore: add policy",
            "--body",
            VALID_READY_BODY,
            "--draft",
            "false",
            "--changed-files-from",
            str(changed),
        ]
    )
    assert code == 0
