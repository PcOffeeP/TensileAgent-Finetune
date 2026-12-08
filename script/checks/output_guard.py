"""供后续只读 CLI 复用的通用输出路径安全守卫（沉淀自 2026-12-08 盲测消融高频失败模式）。

在消融实验中 6/9 轮 T2 实现误把 `data/` 写保护挂在 `if path.exists():` 之后，
导致 `--out data/new_file.json` 仍可绕过保护在 `data/` 下新建文件。
本模块作为可复用工具原语（供新增或改造后的只读 CLI 调用，不代表所有历史入口已全部接入），
提供单一事实源的无条件路径守卫：无论目标文件是否存在，均拒绝软链接与落入禁止目录。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORBIDDEN_OUTPUT_ROOTS: tuple[Path, ...] = (REPO_ROOT / "data",)


class UnsafeOutputPathError(ValueError):
    """Raised when a CLI output path points to a symlink or inside a protected directory."""


def assert_safe_output_path(
    output_path: Path | str,
    *,
    forbidden_roots: Iterable[Path] = DEFAULT_FORBIDDEN_OUTPUT_ROOTS,
) -> Path:
    """Validate that `output_path` is not a symlink (nor via symlink parent) and not under forbidden dirs.

    Checks are unconditional: both existing AND non-existent paths under a forbidden directory
    (e.g. `data/new_report.json`) are rejected before any file is opened or created.
    """
    raw = Path(output_path)
    if raw.is_symlink():
        raise UnsafeOutputPathError(f"refusing symlink output path: {raw}")

    # Walk ancestor chain to detect symlink parents without needing target to exist
    for ancestor in (raw.parent, *raw.parent.parents):
        if ancestor.is_symlink():
            raise UnsafeOutputPathError(f"refusing output under symlink parent directory: {ancestor}")

    resolved_parent = raw.parent.resolve()
    resolved_target = resolved_parent / raw.name

    for forbidden in forbidden_roots:
        forbidden_resolved = Path(forbidden).resolve()
        if resolved_target == forbidden_resolved or resolved_target.is_relative_to(forbidden_resolved):
            raise UnsafeOutputPathError(
                f"refusing to write CLI output inside protected directory {forbidden_resolved}: {raw}"
            )

    return resolved_target
