"""仓库卫生机械守卫（替代 AGENTS.md 里的散文禁令）。

仅扫描受 Git 跟踪的路径（`git ls-files`），拦截仓库内误提交的备份目录或临时备份文件，
同时以明确反例确保合法源码（如 `backup.py`、`backup_helper.py`）不被误杀。
"""
from __future__ import annotations

from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]

BACKUP_DIR_NAMES = frozenset({"backup", "backups", "bak"})
BACKUP_FILE_SUFFIXES = (".bak", ".orig")


def find_backup_artifact_paths(tracked_paths: list[str]) -> list[str]:
    violations: list[str] = []
    for raw in tracked_paths:
        rel = raw.strip().lstrip("./")
        if not rel or rel.startswith("LlamaFactory/"):
            continue
        parts = Path(rel).parts
        dir_parts = [p.lower() for p in parts[:-1]]
        file_name = parts[-1].lower()
        if any(
            d in BACKUP_DIR_NAMES or d.startswith("backup_") or d.endswith("_backup") or d.endswith("-backup")
            for d in dir_parts
        ):
            violations.append(rel)
            continue
        if file_name.endswith(BACKUP_FILE_SUFFIXES):
            violations.append(rel)
    return sorted(violations)


def test_repo_contains_no_tracked_backup_directories_or_files() -> None:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in completed.stdout.splitlines() if line.strip()]
    violations = find_backup_artifact_paths(tracked)
    assert violations == [], f"仓库内不得跟踪备份目录或备份文件，发现：{violations}"


def test_backup_detector_flags_backup_dirs_and_suffixes_without_false_positives() -> None:
    sample = [
        "backup/data.json",
        "data/splits_backup/fold_0.json",
        "docs/guide.md.bak",
        "script/foo.py.orig",
        # 合法反例（不得误杀）
        "versioning/backup.py",
        "script/backup_helper.py",
        "docs/decisions/0001-annotation-baseline.md",
        "LlamaFactory/backup/ignored_submodule.txt",
    ]
    assert find_backup_artifact_paths(sample) == [
        "backup/data.json",
        "data/splits_backup/fold_0.json",
        "docs/guide.md.bak",
        "script/foo.py.orig",
    ]
