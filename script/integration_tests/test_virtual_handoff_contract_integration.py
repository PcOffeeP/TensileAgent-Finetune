"""上游虚拟视频交付包 → 下游虚拟子视频切窗与列契约的离线集成测试。

覆盖范围：
1. 合成交付包端到端链路（全离线、零 GPU、CI 必跑）：
   `script.checks.virtual_dataset` 准入校验 → `script.subvideo_generation.virtual` 输入扫描、
   20s/15s 滑窗与尾窗规划、输出目录隔离护栏与上游输入只读保证。
2. 下游真实标签契约防漂移对齐：
   `REQUIRED_LABEL_COLUMNS`（28 列）与 `data/annotation-table-full.csv`、`script.roi`、
   `script.data_split`、`script.five_label_eval`、`script.subvideo_review` 及
   `script.subvideo_generation.rules` 的列名契约一致性。
3. 已入 Git 的 `data/virtual/video-V1/` 真实元数据静态回归核验（兼容无 `.mp4` 的 GitHub CI）。

失效条件：当 `tensile-virtual-dataset/1` 或 `tensile-virtual-sub-video/1` 契约、28 列头定义、
虚拟输出目录隔离规则变更时，本文件须同步更新。
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import pytest

from script.checks import virtual_dataset as validator
from script.data_split.generate import FIELDS, normalize_row
from script.five_label_eval.score import MULTIS, SINGLES
from script.roi.core import labels_by_id
from script.roi.label_fields import FIELDS_BY_COLUMN, values_from_labels
from script.subvideo_generation import virtual
from script.subvideo_generation.rules import COVERAGE_ANCHOR_FIELDS
from script.subvideo_review.server import OPTIONS

ROOT = Path(__file__).resolve().parents[2]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot_tree(directory: Path) -> dict[Path, tuple[bool, str | None]]:
    return {
        p.relative_to(directory): (
            p.is_symlink(),
            _sha256_bytes(p.read_bytes()) if p.is_file() and not p.is_symlink() else None,
        )
        for p in sorted(directory.rglob("*"))
    }


def _build_handoff_package(
    virtual_root: Path,
    *,
    dataset_id: str,
    videos_spec: dict[str, tuple[bytes, dict[str, Any], dict[str, str]]],
) -> Path:
    dataset_dir = virtual_root / dataset_id
    videos_dir = dataset_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    manifest_videos: list[dict[str, Any]] = []
    csv_rows: list[dict[str, str]] = []
    total_bytes = 0

    for vid, (payload, media_meta, row_overrides) in videos_spec.items():
        rel_path = f"videos/{vid}.mp4"
        (dataset_dir / rel_path).write_bytes(payload)
        total_bytes += len(payload)
        manifest_videos.append(
            {
                "id": vid,
                "video_path": rel_path,
                "sha256": _sha256_bytes(payload),
                "bytes": len(payload),
                "duration_s": media_meta["duration_s"],
                "fps": media_meta["fps"],
                "frames": media_meta["frames"],
            }
        )
        base_row = {
            "id": vid,
            "video_path": rel_path,
            "断裂时间点": "2.0",
            "断裂模式": "韧性断裂",
            "材料类型": "金属",
            "清晰度": "64×48",
            "断裂位置": "标距内",
            "视频时长": str(media_meta["duration_s"]),
            "视频帧率": str(media_meta["fps"]),
            "视频总帧数": str(media_meta["frames"]),
            "标注状态": "已标注·有断裂",
            "断裂帧_前": "19",
            "断裂帧_后": "20",
            "断裂状态": "发生断裂",
            "异常_未夹紧": "否",
            "异常_视频异常": "否",
            "异常_爆炸性断裂": "否",
            "现象_伸长": "是",
            "现象_颈缩": "否",
            "现象_开裂": "否",
            "现象_界面分离": "否",
            "现象_断后脱夹": "否",
        }
        base_row.update(row_overrides)
        csv_rows.append(base_row)

    labels_path = dataset_dir / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(validator.REQUIRED_LABEL_COLUMNS)
        for row in csv_rows:
            writer.writerow([row.get(col, "") for col in validator.REQUIRED_LABEL_COLUMNS])
    labels_bytes = labels_path.read_bytes()

    manifest = {
        "schema": validator.EXPECTED_SCHEMA,
        "dataset_id": dataset_id,
        "source_domain": validator.EXPECTED_SOURCE_DOMAIN,
        "upstream": {
            "repo": "BlenderTensileVideo",
            "dataset_path": f"datasets/{dataset_id}",
            "git_branch": "main",
            "git_head": "a" * 40,
            "working_tree_dirty": False,
            "manifest_sha256": "b" * 64,
            "omitted_upstream_assets": ["metadata/"],
        },
        "labels": {
            "path": "labels.csv",
            "sha256": _sha256_bytes(labels_bytes),
            "row_count": len(csv_rows),
            "format_reference": "annotation-table-full.csv",
        },
        "video_count": len(manifest_videos),
        "total_video_bytes": total_bytes,
        "videos": manifest_videos,
    }
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return dataset_dir


def test_downstream_column_contract_alignment(tmp_path: Path) -> None:
    columns = validator.REQUIRED_LABEL_COLUMNS
    assert len(columns) == len(set(columns)) == 28

    annotation_csv = ROOT / "data/annotation-table-full.csv"
    if annotation_csv.is_file():
        with annotation_csv.open(encoding="utf-8-sig", newline="") as fh:
            assert tuple(next(csv.reader(fh))) == columns

    assert set(FIELDS_BY_COLUMN) <= set(columns)
    assert len(set(COVERAGE_ANCHOR_FIELDS)) == 5
    assert set(COVERAGE_ANCHOR_FIELDS) <= set(columns)

    singles = {"断裂状态", "断裂模式", "断裂位置"}
    prefixes = {"异常情况": "异常_", "断裂现象": "现象_"}
    leaves = singles | {c for c in columns if c.startswith(("异常_", "现象_"))}
    assert len(leaves) == 11
    assert set(FIELDS) == leaves
    assert set(SINGLES) == singles
    assert set(MULTIS) == set(prefixes)
    assert set(OPTIONS) == singles | set(prefixes)
    for mapping in (MULTIS, OPTIONS):
        assert leaves == singles | {
            prefix + item for group, prefix in prefixes.items() for item in mapping[group]
        }

    ds = _build_handoff_package(
        tmp_path / "virtual",
        dataset_id="video-V-cols",
        videos_spec={
            "sample_a": (
                b"placeholder-video-bytes",
                {"duration_s": 20, "fps": 30, "frames": 600},
                {"断裂时间点": "16.0", "断裂帧_前": "479", "断裂帧_后": "480"},
            )
        },
    )
    labels_path = ds / "labels.csv"
    with labels_path.open(encoding="utf-8", newline="") as fh:
        expected = {r["id"]: r for r in csv.DictReader(fh)}

    parsed = labels_by_id(labels_path)
    assert parsed == expected
    for vid, row in parsed.items():
        assert values_from_labels(row) == {c: expected[vid][c] for c in FIELDS_BY_COLUMN}
        normalized = normalize_row(row)
        for leaf in leaves:
            assert normalized[leaf] == expected[vid][leaf]


def test_synthetic_handoff_end_to_end_pipeline_and_output_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project_root"
    short_media = {"duration": 3.0, "fps": 10.0, "total_frames": 30}
    long_media = {"duration": 22.0, "fps": 10.0, "total_frames": 220}

    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        short_clip = tmp_path / "short_03s.mp4"
        long_clip = tmp_path / "long_22s.mp4"
        for target, sec in ((short_clip, "3"), (long_clip, "22")):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x48:r=10",
                    "-t",
                    sec,
                    "-threads",
                    "1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(target),
                ],
                check=True,
            )
        short_bytes = short_clip.read_bytes()
        long_bytes = long_clip.read_bytes()
    else:
        short_bytes = b"offline-short-media-placeholder"
        long_bytes = b"offline-long-media-placeholder"
        media_by_stem = {"clip_01_short": short_media, "clip_02_long": long_media}
        monkeypatch.setattr(
            virtual.aligned,
            "probe_video",
            lambda path: dict(media_by_stem[Path(path).stem]),
        )

        def _fake_crop(source: Path, dest: Path, candidate: dict[str, Any], media: dict[str, Any]) -> dict[str, Any]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.read_bytes() + f":{candidate['sequence']}".encode("ascii"))
            return {
                "sha256": virtual.base.sha256_file(dest),
                "media": {"total_frames": candidate["end_frame"] - candidate["start_frame"]},
            }

        monkeypatch.setattr(virtual.base, "crop_video", _fake_crop)

    ds = _build_handoff_package(
        project_root / "data/virtual",
        dataset_id="video-V-synth",
        videos_spec={
            "clip_01_short": (
                short_bytes,
                {"duration_s": 3, "fps": 10, "frames": 30},
                {"断裂时间点": "2.0", "断裂帧_前": "19", "断裂帧_后": "20"},
            ),
            "clip_02_long": (
                long_bytes,
                {"duration_s": 22, "fps": 10, "frames": 220},
                {"断裂时间点": "16.0", "断裂帧_前": "159", "断裂帧_后": "160"},
            ),
        },
    )
    videos_dir = ds / "videos"
    allowed_output = ds / "sub_video"

    # 1) 准入校验通过（退出码 0）
    assert validator.main(["--dataset-dir", str(ds)]) == 0
    check_res = validator.check_dataset(ds)
    assert check_res["ok"] is True
    assert check_res["stats"] == {
        "label_rows": 2,
        "video_count": 2,
        "total_video_bytes": len(short_bytes) + len(long_bytes),
    }

    # 2) 输入扫描拒绝软链接并按文件名顺序返回顶层 .mp4
    symlink_mp4 = videos_dir / "zzz_link.mp4"
    symlink_mp4.symlink_to(videos_dir / "clip_01_short.mp4")
    with pytest.raises(virtual.VirtualError, match="symlink"):
        virtual.scan_videos_dir(videos_dir)
    symlink_mp4.unlink()
    assert virtual.scan_videos_dir(videos_dir) == [
        videos_dir / "clip_01_short.mp4",
        videos_dir / "clip_02_long.mp4",
    ]

    # 3) 切窗策略与输出路径隔离护栏校验
    assert [(w["start_seconds"], w["end_seconds"]) for w in virtual.plan_virtual_windows(short_media)] == [(0.0, 3.0)]
    assert [(w["start_seconds"], w["end_seconds"]) for w in virtual.plan_virtual_windows(long_media)] == [
        (0.0, 20.0),
        (15.0, 22.0),
    ]
    assert virtual._is_allowed_virtual_output(allowed_output.resolve(), project_root / "data") is True
    assert virtual._safe_output(project_root, allowed_output) == allowed_output.resolve()

    before_handoff_files = _snapshot_tree(ds)

    forbidden_targets = [
        project_root / "data/virtual",
        ds,
        videos_dir,
        videos_dir / "nested",
        ds / "labels.csv",
        ds / "manifest.json",
        project_root / "data/sub_video",
        project_root / "data/sub_video/batch_1",
        project_root / "data/videos",
        project_root / "data/splits",
        project_root / "data/splits/three-fold",
        project_root / "data/roi",
        project_root / "data/annotation-table-full.csv",
        project_root / "script",
        project_root / "docs",
    ]
    for forbidden in forbidden_targets:
        with pytest.raises(virtual.VirtualError):
            virtual._safe_output(project_root, forbidden)
        with pytest.raises(virtual.VirtualError):
            virtual.run(project_root, videos_dir, forbidden, plan_only=True)

    # 4) 允许在 data/virtual/<dataset>/<stage> 下生成批次，且不触碰源交付包只读文件
    batch = virtual.run(project_root, videos_dir, allowed_output)
    assert batch == json.loads((allowed_output / "manifest.json").read_text(encoding="utf-8"))
    assert batch["schema"] == "tensile-virtual-sub-video/1"
    assert batch["for_training"] is False
    assert batch["published"] is False
    assert batch["complete"] is True
    assert [(c["source_video_id"], c["start_frame"], c["end_frame"]) for c in batch["candidates"]] == [
        ("clip_01_short", 0, 30),
        ("clip_02_long", 0, 200),
        ("clip_02_long", 150, 220),
    ]

    after_handoff_files = {
        rel: info for rel, info in _snapshot_tree(ds).items() if rel.parts[0] != "sub_video"
    }
    assert after_handoff_files == before_handoff_files
    assert validator.check_dataset(ds)["ok"] is True

    # 5) 反向守卫：破坏跨文件 ID 一致性后，准入校验必须返回退出码 1
    manifest_path = ds / "manifest.json"
    tampered_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered_manifest["videos"][0]["id"] = "orphan_id"
    manifest_path.write_text(json.dumps(tampered_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    assert validator.main(["--dataset-dir", str(ds)]) == 1
    assert validator.check_dataset(ds)["checks"]["labels"] is False


def test_tracked_video_v1_static_and_conditional_media_regression() -> None:
    ds = ROOT / "data/virtual/video-V1"
    manifest_path = ds / "manifest.json"
    labels_path = ds / "labels.csv"

    assert manifest_path.is_file() and not manifest_path.is_symlink()
    assert labels_path.is_file() and not labels_path.is_symlink()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert _sha256_bytes(labels_path.read_bytes()) == manifest["labels"]["sha256"]

    with labels_path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = tuple(next(reader))
        rows = [dict(zip(header, cells)) for cells in reader]

    assert header == validator.REQUIRED_LABEL_COLUMNS
    assert len(rows) == manifest["labels"]["row_count"] == manifest["video_count"] == 65
    assert {r["id"]: r["video_path"] for r in rows} == {
        v["id"]: v["video_path"] for v in manifest["videos"]
    }
    assert sum(v["bytes"] for v in manifest["videos"]) == manifest["total_video_bytes"] == 28732471

    result = validator.check_dataset(ds)
    assert result["dataset_id"] == "video-V1"
    assert result["checks"]["manifest"] is True, result["errors"]
    assert result["checks"]["upstream"] is True, result["errors"]
    assert result["checks"]["labels"] is True, result["errors"]
    assert result["stats"]["label_rows"] == 65
    assert result["stats"]["video_count"] == 65

    videos_dir = ds / "videos"
    local_mp4s = list(videos_dir.rglob("*.mp4")) if videos_dir.is_dir() and not videos_dir.is_symlink() else []
    if local_mp4s:
        assert result["checks"]["videos"] is True, result["errors"]
        assert result["ok"] is True, result["errors"]
        assert result["errors"] == []
        assert validator.main(["--dataset-dir", str(ds)]) == 0
    else:
        # GitHub Actions CI 或未同步 gitignored 视频的新建 worktree：仅允许缺失本地视频报错。
        assert result["checks"]["videos"] is False
        assert result["ok"] is False
        assert result["errors"]
        assert all(
            err.startswith(("缺少 videos/ 目录", "缺少视频文件: videos/", "total_video_bytes 不匹配: expected=28732471, actual=0"))
            for err in result["errors"]
        ), result["errors"]
