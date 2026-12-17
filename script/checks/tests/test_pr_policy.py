from __future__ import annotations

from pathlib import Path
import subprocess
import pytest

from script.checks.pr_policy import (
    ChangedEntry,
    evaluate_pr_policy,
    has_prefix_change,
    is_change_record_path,
    is_docs_only_change,
    is_protected_shared_path,
    main,
    parse_name_status_z,
)

VALID_READY_BODY = """## 一句话总结

更新检查门禁并清理过期文档。

## 提交步骤清单

- [x] Step 1: 落地机械检查

## 准入检查实测结果

- `pytest`: 全部通过
- `script.checks.facts --baseline`: 退出 0
"""


def _git(cwd: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    return repo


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
    assert is_change_record_path("docs/changes/2026-12-08-中文变更单.md") is True
    assert is_change_record_path("docs/changes/README.md") is False
    assert is_change_record_path("docs/guide.md") is False


def test_ready_pr_passes_with_complete_template_and_normal_files() -> None:
    res = evaluate_pr_policy(
        title="chore(checks): tighten CI guards",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=[ChangedEntry("M", "script/checks/facts.py")],
    )
    assert res.ok is True


def test_ready_pr_rejects_wip_lock_prefix() -> None:
    res = evaluate_pr_policy(
        title="wip(lock): update splits",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=[ChangedEntry("A", "docs/changes/2026-12-08-splits.md")],
    )
    assert res.ok is False
    assert any("wip(lock):" in m for m in res.messages)


def test_ready_pr_rejects_missing_or_empty_sections() -> None:
    res = evaluate_pr_policy(
        title="feat: add check",
        body="## 一句话总结\n<!-- only comment -->\n",
        is_draft=False,
        changed_files=[ChangedEntry("M", "script/checks/facts.py")],
    )
    assert res.ok is False
    assert any("缺少必需章节" in m for m in res.messages)
    assert any("内容为空" in m for m in res.messages)


def test_lock_draft_pr_passes_with_body_and_active_change_record() -> None:
    res = evaluate_pr_policy(
        title="wip(lock): update annotation csv",
        body="# 变更单\n意图：集中修正源标注；备份于仓外。",
        is_draft=True,
        changed_files=[
            ChangedEntry("A", "docs/changes/2026-12-08-relabel.md"),
            ChangedEntry("M", "data/annotation-table-full.csv"),
        ],
    )
    assert res.ok is True


def test_lock_draft_pr_rejects_deleted_change_record_or_empty_body() -> None:
    res = evaluate_pr_policy(
        title="wip(lock): update splits",
        body="<!-- empty -->",
        is_draft=True,
        changed_files=[
            ChangedEntry("D", "docs/changes/2026-11-23-expired.md"),
            ChangedEntry("M", "data/splits/dev-exclusions.json"),
        ],
    )
    assert res.ok is False
    assert any("正文为空" in m for m in res.messages)
    assert any("docs/changes/" in m for m in res.messages)


def test_normal_draft_pr_skips_template_sections_but_still_guards_protected_paths() -> None:
    ok_res = evaluate_pr_policy(
        title="draft: prototype helper",
        body="WIP notes",
        is_draft=True,
        changed_files=[ChangedEntry("M", "script/checks/pr_policy.py")],
    )
    assert ok_res.ok is True

    blocked_res = evaluate_pr_policy(
        title="draft: tweak split-inputs",
        body="WIP notes",
        is_draft=True,
        changed_files=[ChangedEntry("M", "data/split-inputs/source-groups-20261107.json")],
    )
    assert blocked_res.ok is False
    assert any("全局共享只读路径" in m for m in blocked_res.messages)


def test_real_git_diff_rejects_protected_edit_with_only_deleted_old_change_record(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "data").mkdir()
    (repo / "docs/changes").mkdir(parents=True)
    (repo / "data/annotation-table-full.csv").write_text("id,label\n1,a\n", encoding="utf-8")
    (repo / "docs/changes/2026-11-20-expired.md").write_text("expired\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD").decode().strip()

    # Modify protected CSV and ONLY delete an expired change record -> must FAIL!
    (repo / "data/annotation-table-full.csv").write_text("id,label\n1,b\n", encoding="utf-8")
    (repo / "docs/changes/2026-11-20-expired.md").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "bad pr")

    raw_z = _git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base_sha}...HEAD")
    z_file = tmp_path / "diff_bad.z"
    z_file.write_bytes(raw_z)
    code_bad = main(
        [
            "--title",
            "data: update csv and clean expired doc",
            "--body",
            VALID_READY_BODY,
            "--draft",
            "false",
            "--name-status-z-from",
            str(z_file),
        ]
    )
    assert code_bad == 1, "仅删除过期变更单不得放行受保护路径修改"

    # Now add a real active change record with a Chinese filename -> must PASS!
    (repo / "docs/changes/2026-12-08-源表修正-变更单.md").write_text("有效变更单\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add active change record")

    raw_z_ok = _git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base_sha}...HEAD")
    z_ok_file = tmp_path / "diff_ok.z"
    z_ok_file.write_bytes(raw_z_ok)
    code_ok = main(
        [
            "--title",
            "data: update csv with change record",
            "--body",
            VALID_READY_BODY,
            "--draft",
            "false",
            "--name-status-z-from",
            str(z_ok_file),
        ]
    )
    assert code_ok == 0, "附带中文名有效变更单应通过守卫"


def test_real_git_diff_catches_rename_out_of_protected_and_subvideo_dirs(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "data/splits/three-fold").mkdir(parents=True)
    (repo / "script/subvideo_generation").mkdir(parents=True)
    (repo / "data/splits/three-fold/fold_0_train.json").write_text('{"members": [1, 2, 3]}\n', encoding="utf-8")
    (repo / "script/subvideo_generation/中文规则.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD").decode().strip()

    # Exact-content move out of protected data/splits/ and out of script/subvideo_generation/
    (repo / "other").mkdir()
    _git(repo, "mv", "data/splits/three-fold/fold_0_train.json", "other/fold_0_train.json")
    _git(repo, "mv", "script/subvideo_generation/中文规则.py", "other/中文规则.py")
    _git(repo, "commit", "-m", "move files out")

    # --no-renames -z preserves the source paths even on 100% identical renames and non-ASCII names
    raw_z = _git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base_sha}...HEAD")
    entries = parse_name_status_z(raw_z)
    assert any(e.status == "D" and e.path == "data/splits/three-fold/fold_0_train.json" for e in entries)
    assert has_prefix_change(entries, "script/subvideo_generation/") is True

    z_file = tmp_path / "move.z"
    z_file.write_bytes(raw_z)
    assert main(["--check-prefix", "script/subvideo_generation/", "--name-status-z-from", str(z_file)]) == 0
    assert main(["--check-prefix", "script/unrelated/", "--name-status-z-from", str(z_file)]) == 1

    res = evaluate_pr_policy(
        title="refactor: move split file",
        body=VALID_READY_BODY,
        is_draft=False,
        changed_files=entries,
    )
    assert res.ok is False, "将受保护文件原样移出 data/splits/ 必须被守卫拦截"
    assert "data/splits/three-fold/fold_0_train.json" in res.protected_hits

    # Also verify parse_name_status_z handles R100 records safely if caller ever forgets --no-renames
    raw_rename_z = _git(repo, "diff", "--name-status", "-M", "-z", f"{base_sha}...HEAD")
    rename_entries = parse_name_status_z(raw_rename_z)
    assert any(e.status == "D" and e.path == "data/splits/three-fold/fold_0_train.json" for e in rename_entries)
    assert has_prefix_change(rename_entries, "script/subvideo_generation/") is True


def test_non_utf8_raw_bytes_and_hidden_dir_do_not_break_or_false_trigger(tmp_path: Path) -> None:
    # Raw 0xFF byte in an unrelated filename alongside a real script/subvideo_generation/ edit
    raw_z = b"A\x00weird_\xff_name.bin\x00M\x00script/subvideo_generation/generate.py\x00"
    z_file = tmp_path / "non_utf8.z"
    z_file.write_bytes(raw_z)

    entries = parse_name_status_z(raw_z)
    assert len(entries) == 2
    assert has_prefix_change(entries, "script/subvideo_generation/") is True
    assert main(["--check-prefix", "script/subvideo_generation/", "--name-status-z-from", str(z_file)]) == 0
    assert (
        main(
            [
                "--title",
                "fix: handle non-utf8 paths",
                "--body",
                VALID_READY_BODY,
                "--draft",
                "false",
                "--name-status-z-from",
                str(z_file),
            ]
        )
        == 0
    )

    # Malformed name-status-z must exit 2 (error), never 1 (not-matched/skip)
    bad_z = tmp_path / "malformed.z"
    bad_z.write_bytes(b"M")
    assert main(["--check-prefix", "script/subvideo_generation/", "--name-status-z-from", str(bad_z)]) == 2

    # Hidden dot-directory `.script/subvideo_generation/` must NOT falsely match `script/subvideo_generation/`
    hidden_entries = [
        ChangedEntry("M", ".script/subvideo_generation/fake.py"),
        ChangedEntry("M", ".data/splits/fake.json"),
    ]
    assert has_prefix_change(hidden_entries, "script/subvideo_generation/") is False
    assert is_protected_shared_path(".data/splits/fake.json") is False


def test_check_docs_only_fast_path_allows_pure_docs_and_rejects_code_contracts_renames_or_backups(
    tmp_path: Path,
) -> None:
    assert is_docs_only_change([]) is False
    assert is_docs_only_change([ChangedEntry("M", "docs/TODO.md"), ChangedEntry("A", "docs/research/note.md")]) is True
    assert is_docs_only_change([ChangedEntry("T", "docs/TODO.md")]) is False
    # Standalone modifications/additions of split design (current & legacy) and contract docs MUST return False (exit 1)
    assert is_docs_only_change([ChangedEntry("M", "docs/split/data-split-design.md")]) is False
    assert is_docs_only_change([ChangedEntry("A", "docs/data-split-design.md")]) is False
    assert is_docs_only_change([ChangedEntry("M", "docs/eval/output-contract.md")]) is False
    assert is_docs_only_change([ChangedEntry("M", "docs/virtual-dataset-handoff-contract.md")]) is False
    for must_run_pytest in (
        "AGENTS.md",
        "README.md",
        "docs/facts.yaml",
        "docs/label.md",
        "docs/subvideo-current-logic.md",
        "docs/split/data-split-design.md",
        "docs/data-split-design.md",
        "docs/eval/output-contract.md",
        "docs/eval/agent-handoff-contract-draft.md",
        "docs/virtual-dataset-handoff-contract.md",
        "docs/decisions/0009-streaming.md",
        "docs/changes/2026-12-17-lock.md",
        "docs/eval/runs/20261207-qwen3-vl-8b-vllm-temporal-probe-dev-v1/compare/report.md",
        "docs/backup/note.md",
        "docs/old_backup/note.md",
        "docs/TODO.md.bak",
        "script/jev_cls/README.md",
        "script/jev_cls/model.py",
    ):
        assert is_docs_only_change([ChangedEntry("M", "docs/TODO.md"), ChangedEntry("M", must_run_pytest)]) is False, (
            must_run_pytest
        )

    # Real git rename from script/foo.py -> docs/foo.md MUST return 1 (not docs-only)
    repo = _init_repo(tmp_path)
    (repo / "docs").mkdir()
    (repo / "script").mkdir()
    (repo / "docs/TODO.md").write_text("# todo\n", encoding="utf-8")
    (repo / "script/foo.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD").decode().strip()

    (repo / "docs/TODO.md").write_text("# todo v2\n", encoding="utf-8")
    _git(repo, "add", "docs/TODO.md")
    _git(repo, "commit", "-m", "pure docs")
    pure_z = tmp_path / "pure.z"
    pure_z.write_bytes(_git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base_sha}...HEAD"))
    assert main(["--check-docs-only", "--name-status-z-from", str(pure_z)]) == 0

    split_curr_z = tmp_path / "split_curr.z"
    split_curr_z.write_bytes(b"M\x00docs/split/data-split-design.md\x00")
    assert main(["--check-docs-only", "--name-status-z-from", str(split_curr_z)]) == 1

    split_legacy_z = tmp_path / "split_legacy.z"
    split_legacy_z.write_bytes(b"A\x00docs/data-split-design.md\x00")
    assert main(["--check-docs-only", "--name-status-z-from", str(split_legacy_z)]) == 1

    _git(repo, "mv", "script/foo.py", "docs/foo.md")
    _git(repo, "commit", "-m", "rename code to docs")
    mixed_z = tmp_path / "mixed.z"
    mixed_z.write_bytes(_git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base_sha}...HEAD"))
    assert main(["--check-docs-only", "--name-status-z-from", str(mixed_z)]) == 1
    assert main(["--check-docs-only", "--check-prefix", "docs/", "--name-status-z-from", str(pure_z)]) == 2
