"""仓库卫生与盲测消融高频失败模式机械守卫。

覆盖：
1. 仓库内不得跟踪备份目录或备份文件（仅扫 `git ls-files`，附合法命名反例）；
2. `AGENTS.md` 字节预算（≤ 2,500 B）且禁止恢复冷启动强制通读全仓台账指令；
3. 高频失败模式 #1：`assert_safe_output_path` 无论目标是否存在均拦截 `data/` 写入与软链接；
4. 高频失败模式 #3：锁定 `script/five_label/frame_correspondence/loader.py` 核心校验函数符号防意外破坏性重命名。
"""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from script.checks.output_guard import UnsafeOutputPathError, assert_safe_output_path
from script.five_label.frame_correspondence import loader as fc_loader

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD_MAX_BYTES = 2500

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


def test_agents_md_stays_compact_without_cold_start_ledger_mandate() -> None:
    agents_path = REPO_ROOT / "AGENTS.md"
    raw = agents_path.read_bytes()
    text = raw.decode("utf-8")
    assert len(raw) <= AGENTS_MD_MAX_BYTES, (
        f"AGENTS.md ({len(raw)} B) 超过精简上限 {AGENTS_MD_MAX_BYTES} B，"
        "请把可机械强制的规则搬进 CI/lint/测试，不要堆叠散文"
    )
    assert "依次阅读" not in text, "AGENTS.md 不得恢复冷启动强制通读全仓大文档指令"


def test_output_guard_blocks_both_new_and_existing_files_under_data_and_symlinks(tmp_path: Path) -> None:
    fake_data = tmp_path / "data"
    fake_data.mkdir()
    existing_in_data = fake_data / "existing.json"
    existing_in_data.write_text("{}", encoding="utf-8")
    nonexistent_in_data = fake_data / "subdir" / "brand_new.json"

    # Both existing AND non-existent paths under forbidden data/ must be rejected unconditionally
    with pytest.raises(UnsafeOutputPathError):
        assert_safe_output_path(existing_in_data, forbidden_roots=(fake_data,))
    assert existing_in_data.read_text(encoding="utf-8") == "{}"

    with pytest.raises(UnsafeOutputPathError):
        assert_safe_output_path(nonexistent_in_data, forbidden_roots=(fake_data,))
    assert not nonexistent_in_data.exists()
    assert not nonexistent_in_data.parent.exists()

    # Symlink target and symlink parent must be rejected
    outside_dir = tmp_path / "out"
    outside_dir.mkdir()
    real_file = outside_dir / "real.json"
    real_file.write_text("{}", encoding="utf-8")
    sym_file = outside_dir / "link.json"
    sym_file.symlink_to(real_file)
    with pytest.raises(UnsafeOutputPathError):
        assert_safe_output_path(sym_file, forbidden_roots=(fake_data,))

    sym_dir = tmp_path / "sym_out"
    sym_dir.symlink_to(outside_dir)
    with pytest.raises(UnsafeOutputPathError):
        assert_safe_output_path(sym_dir / "report.json", forbidden_roots=(fake_data,))

    # Safe normal path outside data/ passes (even when file does not yet exist)
    safe_target = outside_dir / "new_report.json"
    assert assert_safe_output_path(safe_target, forbidden_roots=(fake_data,)) == safe_target.resolve()


def test_frame_correspondence_loader_validator_symbol_remains_stable() -> None:
    assert callable(getattr(fc_loader, "_validate_v3_record_strict", None)), (
        "script/five_label/frame_correspondence/loader.py 的 _validate_v3_record_strict 不得被顺手破坏性重命名"
    )


def test_flattened_local_artifacts_are_ignored_by_git() -> None:
    """训练等本地产物、数据视频和 ROI 运行锁不得进入 Git。"""
    not_ignored = [
        path
        for path in (
            "mlflow/probe",
            "audits/probe",
            "base-models/probe",
            "trains/probe",
            "data/videos/probe.mp4",
            "data/roi/.roi.lock",
        )
        if subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        != 0
    ]
    assert not_ignored == [], f".gitignore 未覆盖这些本地产物路径：{not_ignored}"
