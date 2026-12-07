"""`script/checks/virtual_dataset.py` 的单元测试。

使用 `tmp_path` 构造合成虚拟数据集，覆盖契约通过与核心失败场景：
- 正常通过（含 `--dataset-dir` 与 `--all` CLI 退出码 0）
- 脏工作树（`upstream.working_tree_dirty: true`）失败
- SHA-256 不匹配失败（视频与 `labels.csv`）
- 软链接视频失败
- `videos/` 目录存在清单外多余 `.mp4` 文件失败
- `labels.csv` 缺失必需列头失败
- 非法 `git_head` / `manifest_sha256` / `schema` / `source_domain` 失败

失效条件：`script/checks/virtual_dataset.py` 的校验口径、28 列头定义或输出 JSON 结构变更时，
本测试文件需同步修订。
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from script.checks.virtual_dataset import (
    EXPECTED_SCHEMA,
    EXPECTED_SOURCE_DOMAIN,
    REQUIRED_LABEL_COLUMNS,
    check_dataset,
    main,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_labels_csv(
    path: Path,
    columns: list[str] | tuple[str, ...],
    rows: list[dict[str, str]],
) -> bytes:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(col, "") for col in columns])
    return path.read_bytes()


def _build_synthetic_dataset(
    base_dir: Path,
    *,
    dataset_id: str = "video-V-test",
    working_tree_dirty: bool = False,
    git_head: str = "a" * 40,
    upstream_manifest_sha256: str = "b" * 64,
    columns: list[str] | tuple[str, ...] = REQUIRED_LABEL_COLUMNS,
    video_payloads: dict[str, bytes] | None = None,
    row_overrides: dict[str, dict[str, str]] | None = None,
    manifest_overrides: dict[str, Any] | None = None,
) -> Path:
    dataset_dir = base_dir / dataset_id
    videos_dir = dataset_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    payloads = video_payloads or {
        "sample_01": b"\x00\x00\x00\x18ftypmp42sample-video-one",
        "sample_02": b"\x00\x00\x00\x18ftypmp42sample-video-two-longer",
    }

    video_entries: list[dict[str, Any]] = []
    label_rows: list[dict[str, str]] = []
    total_bytes = 0

    for vid, content in payloads.items():
        rel_path = f"videos/{vid}.mp4"
        vfile = dataset_dir / rel_path
        vfile.write_bytes(content)
        total_bytes += len(content)
        video_entries.append(
            {
                "id": vid,
                "video_path": rel_path,
                "sha256": _sha256_bytes(content),
                "bytes": len(content),
                "duration_s": 20,
                "fps": 30,
                "frames": 600,
            }
        )
        label_rows.append(
            {
                "id": vid,
                "video_path": rel_path,
                "断裂模式": "韧性断裂",
                "材料类型": "金属",
                "断裂状态": "发生断裂", "标注状态": "已标注·有断裂",
                "视频时长": "20.0", "视频帧率": "30.0", "视频总帧数": "600",
                "断裂时间点": "16.0", "断裂帧_前": "479", "断裂帧_后": "480",
                **dict.fromkeys((c for c in columns if c.startswith(("异常_", "现象_"))), "否"),
                "现象_伸长": "是",
                **(row_overrides or {}).get(vid, {}),
            }
        )

    labels_path = dataset_dir / "labels.csv"
    labels_bytes = _write_labels_csv(labels_path, columns, label_rows)

    manifest: dict[str, Any] = {
        "schema": EXPECTED_SCHEMA,
        "dataset_id": dataset_id,
        "source_domain": EXPECTED_SOURCE_DOMAIN,
        "upstream": {
            "repo": "BlenderTensileVideo",
            "dataset_path": f"datasets/{dataset_id}",
            "git_branch": "main",
            "git_head": git_head,
            "working_tree_dirty": working_tree_dirty,
            "manifest_sha256": upstream_manifest_sha256,
            "omitted_upstream_assets": ["metadata/"],
        },
        "labels": {
            "path": "labels.csv",
            "sha256": _sha256_bytes(labels_bytes),
            "row_count": len(label_rows),
            "format_reference": "annotation-table-full.csv",
        },
        "video_count": len(video_entries),
        "total_video_bytes": total_bytes,
        "videos": video_entries,
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)

    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return dataset_dir


def test_valid_synthetic_dataset_passes(tmp_path: Path, capsys) -> None:
    dataset_dir = _build_synthetic_dataset(tmp_path)

    result = check_dataset(dataset_dir)
    assert result["ok"] is True
    assert result["dataset_id"] == "video-V-test"
    assert result["checks"] == {
        "manifest": True,
        "upstream": True,
        "labels": True,
        "videos": True,
    }
    assert result["stats"]["label_rows"] == 2
    assert result["stats"]["video_count"] == 2
    assert result["errors"] == []

    rc = main(["--dataset-dir", str(dataset_dir)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checked_count"] == 1
    assert payload["passed_count"] == 1
    assert payload["failed_count"] == 0


def test_cli_all_scans_virtual_root(tmp_path: Path, capsys) -> None:
    _build_synthetic_dataset(tmp_path, dataset_id="video-V1")
    _build_synthetic_dataset(tmp_path, dataset_id="video-V2")

    rc = main(["--all", "--virtual-root", str(tmp_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checked_count"] == 2
    assert [d["dataset_id"] for d in payload["datasets"]] == ["video-V1", "video-V2"]


def test_dirty_working_tree_fails(tmp_path: Path, capsys) -> None:
    dataset_dir = _build_synthetic_dataset(tmp_path, working_tree_dirty=True)

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["upstream"] is False
    assert any("working_tree_dirty" in err for err in result["errors"])

    rc = main(["--dataset-dir", str(dataset_dir)])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False


def test_video_sha256_mismatch_fails(tmp_path: Path) -> None:
    dataset_dir = _build_synthetic_dataset(tmp_path)
    # 保持字节数一致，仅修改内容以触发 SHA-256 不匹配
    target_video = dataset_dir / "videos" / "sample_01.mp4"
    original = target_video.read_bytes()
    tampered = bytes([original[0] ^ 0xFF]) + original[1:]
    assert len(tampered) == len(original)
    target_video.write_bytes(tampered)

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["videos"] is False
    assert any("SHA-256 不匹配" in err and "sample_01.mp4" in err for err in result["errors"])


def test_labels_sha256_mismatch_fails(tmp_path: Path) -> None:
    dataset_dir = _build_synthetic_dataset(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["labels"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["labels"] is False
    assert any("labels.csv SHA-256 不匹配" in err for err in result["errors"])


def test_symlink_video_fails(tmp_path: Path) -> None:
    dataset_dir = _build_synthetic_dataset(tmp_path)
    target_video = dataset_dir / "videos" / "sample_01.mp4"
    external_file = tmp_path / "external_real.mp4"
    external_file.write_bytes(target_video.read_bytes())
    target_video.unlink()
    target_video.symlink_to(external_file)

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["videos"] is False
    assert any("软链接" in err and "sample_01.mp4" in err for err in result["errors"])


def test_extra_mp4_in_videos_dir_fails(tmp_path: Path) -> None:
    dataset_dir = _build_synthetic_dataset(tmp_path)
    extra_video = dataset_dir / "videos" / "untracked_extra.mp4"
    extra_video.write_bytes(b"extra-video-content")

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["videos"] is False
    assert any("多余 .mp4" in err and "untracked_extra.mp4" in err for err in result["errors"])


def test_missing_required_label_column_fails(tmp_path: Path) -> None:
    truncated_columns = [col for col in REQUIRED_LABEL_COLUMNS if col != "现象_断后脱夹"]
    dataset_dir = _build_synthetic_dataset(tmp_path, columns=truncated_columns)

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["labels"] is False
    assert any("缺少必需列头" in err and "现象_断后脱夹" in err for err in result["errors"])


def test_invalid_git_head_and_schema_fail(tmp_path: Path) -> None:
    dataset_dir = _build_synthetic_dataset(
        tmp_path,
        git_head="not-a-40-char-sha",
        upstream_manifest_sha256="short",
        manifest_overrides={"schema": "tensile-virtual-dataset/999", "source_domain": "real"},
    )

    result = check_dataset(dataset_dir)
    assert result["ok"] is False
    assert result["checks"]["manifest"] is False
    assert result["checks"]["upstream"] is False
    assert any("schema" in err for err in result["errors"])
    assert any("source_domain" in err for err in result["errors"])
    assert any("git_head" in err for err in result["errors"])
    assert any("manifest_sha256" in err for err in result["errors"])


UNBROKEN = {"断裂状态": "未断裂", "断裂帧_前": "无", "断裂帧_后": "", "断裂时间点": "不适用"}


@pytest.mark.parametrize("changes", [
    {"断裂帧_前": "480"}, {"断裂帧_前": "481"}, {"断裂帧_前": "-1"}, {"断裂帧_后": "600"},
    {"断裂帧_前": "4_79"}, {"视频总帧数": "9" * 4301},
    {"视频帧率": "0"}, {"视频时长": "-1"}, {"视频总帧数": "0"}, {"视频总帧数": "600.5"},
    {"断裂状态": ""}, {"视频帧率": "nan"}, {"断裂时间点": "20.002"}, {"断裂时间点": "无"},
    {"断裂时间范围_上界": "1"}, {"断裂时间范围_下界": "5", "断裂时间范围_上界": "5"},
    {"断裂时间点": "", "断裂帧_前": "无", "断裂帧_后": "无", "断裂时间范围_下界": "无", "断裂时间范围_上界": "0"},
    {"断裂状态": "发生断裂", "异常_未夹紧": "否", "断裂帧_前": "600", "断裂帧_后": "无", "断裂时间点": "无"},
    {"断裂时间点": "", "断裂帧_前": "无", "断裂帧_后": "无"},
    *[{**UNBROKEN, field: value} for field, value in [
        ("断裂帧_前", "0"), ("断裂时间点", "0"), ("异常_爆炸性断裂", "是"), ("现象_断后脱夹", "是")]],
    {"video_path": "videos/sample_02.mp4"}, {"id": "sample_02", "video_path": "videos/sample_02.mp4"},
])
def test_bad_row(tmp_path, changes):
    ds = _build_synthetic_dataset(tmp_path, row_overrides={"sample_01": changes})
    result = check_dataset(ds)
    assert not result["checks"]["labels"]
    if changes.get("id") == "sample_02":
        assert any("labels.csv" in e and "重复 id" in e for e in result["errors"])


@pytest.mark.parametrize("changes", [
    UNBROKEN,
    {"断裂状态": "无法判断", "断裂帧_前": "无法确认", "断裂帧_后": "无法判断", "断裂时间点": "无",
     "断裂模式": "不适用", "断裂位置": "无法判断"},
    {"断裂时间点": "", "断裂帧_前": "无", "断裂帧_后": "无", "断裂时间范围_下界": "4", "断裂时间范围_上界": "5"},
    {"断裂状态": "已断裂", "断裂帧_前": "无", "断裂帧_后": "0", "断裂时间点": "0"},
    {"断裂状态": "发生断裂", "异常_未夹紧": "是", "断裂模式": "无", "断裂位置": "无",
     "断裂帧_前": "无", "断裂帧_后": "无", "断裂时间点": "无", "断裂时间范围_下界": "4", "断裂时间范围_上界": "5"},
    {"断裂状态": "发生断裂", "断裂帧_前": "无", "断裂帧_后": "无", "断裂时间点": "无",
     "断裂时间范围_下界": "无", "断裂时间范围_上界": "5"},
    {"断裂状态": "发生断裂", "断裂帧_前": "无", "断裂帧_后": "无", "断裂时间点": "无",
     "断裂时间范围_下界": "4", "断裂时间范围_上界": "无"},
    {"断裂状态": "发生断裂", "异常_未夹紧": "否", "断裂帧_前": "479", "断裂帧_后": "无", "断裂时间点": "无"},
    {"断裂状态": "发生断裂", "断裂帧_前": "479", "断裂帧_后": "无", "断裂时间点": ""},
])
def test_valid_special_values(tmp_path, changes):
    ds = _build_synthetic_dataset(tmp_path, video_payloads={"sample_01": b"one", "sample_v0.3": b"two"},
                                  row_overrides={"sample_01": changes})
    assert check_dataset(ds)["ok"]
    assert main(["--dataset-dir", str(ds)]) == 0


def test_extreme_numeric_overflow_returns_structured_json_exit_1(tmp_path: Path, capsys) -> None:
    ds_fps = _build_synthetic_dataset(tmp_path, dataset_id="video-V-huge-fps")
    m = _manifest(ds_fps)
    m["videos"][0]["fps"] = 10**309
    _save(ds_fps, m)

    rc_fps = main(["--dataset-dir", str(ds_fps)])
    assert rc_fps == 1
    out_fps = json.loads(capsys.readouterr().out)
    assert out_fps["ok"] is False
    assert out_fps["datasets"][0]["checks"]["videos"] is False

    ds_frames = _build_synthetic_dataset(
        tmp_path,
        dataset_id="video-V-huge-frames",
        row_overrides={"sample_01": {"视频总帧数": "9" * 4301}},
    )
    rc_frames = main(["--dataset-dir", str(ds_frames)])
    assert rc_frames == 1
    out_frames = json.loads(capsys.readouterr().out)
    assert out_frames["ok"] is False
    assert out_frames["datasets"][0]["checks"]["labels"] is False

    # --all 扫描遇到极端数值数据集时不得中断其余数据集检查
    ds_huge_json = _build_synthetic_dataset(tmp_path, dataset_id="video-V-huge-json")
    raw_json = (ds_huge_json / "manifest.json").read_text(encoding="utf-8")
    (ds_huge_json / "manifest.json").write_text(
        raw_json.replace('"fps": 30', f'"fps": {"9" * 4301}'),
        encoding="utf-8",
    )
    _build_synthetic_dataset(tmp_path, dataset_id="video-V-good")
    rc_all = main(["--all", "--virtual-root", str(tmp_path)])
    assert rc_all == 1
    out_all = json.loads(capsys.readouterr().out)
    assert out_all["checked_count"] == 4
    assert out_all["passed_count"] == 1
    assert out_all["failed_count"] == 3


def test_disjoint_ids_without_media(tmp_path):
    ds = _build_synthetic_dataset(tmp_path, row_overrides={
        "sample_01": {"id": "orphan", "video_path": "videos/orphan.mp4"}})
    for video in (ds / "videos").iterdir():
        video.unlink()
    result = check_dataset(ds)
    assert not result["checks"]["labels"]
    assert any("orphan" in err for err in result["errors"])
    assert any("sample_01" in err and "labels.csv" in err for err in result["errors"])


def _manifest(ds):
    return json.loads((ds / "manifest.json").read_text())


def _save(ds, manifest):
    (ds / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("field,value", [
    ("id", "sample_02"), ("id", ""), ("id", " x"), ("id", ".."), ("id", "a/b"),
    ("video_path", "videos/sample_02.mp4"), ("fps", True), ("fps", float("inf")),
    ("duration_s", 0), ("duration_s", "20"), ("frames", True), ("frames", 0), ("frames", 1.5),
    ("bytes", 0), ("total_video_bytes", 0),
])
def test_bad_manifest_video(tmp_path, field, value):
    ds = _build_synthetic_dataset(tmp_path)
    manifest = _manifest(ds)
    target = manifest if field == "total_video_bytes" else manifest["videos"][0]
    target[field] = value
    _save(ds, manifest)
    result = check_dataset(ds)
    assert not result["checks"]["videos"]
    if field == "id" and value == "sample_02":
        assert any("重复 id" in e for e in result["errors"])
    if field == "video_path":
        assert not result["checks"]["labels"]
        assert any("labels.csv" in e and "video_path" in e and "sample_01" in e for e in result["errors"])


@pytest.mark.parametrize("field", ["repo", "dataset_path"])
@pytest.mark.parametrize("blank", [False, True])
def test_upstream_provenance(tmp_path, field, blank):
    ds = _build_synthetic_dataset(tmp_path)
    m = _manifest(ds)
    del m["upstream"][field]
    if blank:
        m["upstream"][field] = "   "
    _save(ds, m)
    assert not check_dataset(ds)["checks"]["upstream"]


@pytest.mark.parametrize("columns", [REQUIRED_LABEL_COLUMNS[::-1], (*REQUIRED_LABEL_COLUMNS, "extra"),
                                     (*REQUIRED_LABEL_COLUMNS, "id")])
def test_exact_header(tmp_path, columns):
    ds = _build_synthetic_dataset(tmp_path, columns=columns)
    assert not check_dataset(ds)["checks"]["labels"]


def _csv_rows(ds):
    with (ds / "labels.csv").open(newline="") as stream:
        return list(csv.reader(stream))


def _replace_rows(ds, rows):
    path = ds / "labels.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    m = _manifest(ds)
    m["labels"]["sha256"] = _sha256_bytes(path.read_bytes())
    _save(ds, m)


@pytest.mark.parametrize("shape", ["short", "long", "empty"])
def test_csv_shape(tmp_path, shape):
    ds = _build_synthetic_dataset(tmp_path)
    rows = _csv_rows(ds)
    if shape == "short":
        rows[1].pop()
    elif shape == "long":
        rows[1].append("")
    else:
        rows.clear()
    _replace_rows(ds, rows)
    assert not check_dataset(ds)["checks"]["labels"]


@pytest.mark.parametrize("path", ["../outside.mp4", "videos/../outside.mp4", r"videos\..\outside.mp4",
                                  "/tmp/outside.mp4", "videos/./a.mp4", ""])
@pytest.mark.parametrize("location", ["manifest_video", "labels_path", "label_video"])
def test_unsafe_paths(tmp_path, path, location):
    changes = {"video_path": path} if location == "label_video" else {}
    ds = _build_synthetic_dataset(tmp_path, row_overrides={"sample_01": changes})
    m = _manifest(ds)
    if location == "manifest_video":
        m["videos"][0]["video_path"] = path
    elif location == "labels_path":
        m["labels"]["path"] = path
    _save(ds, m)
    result = check_dataset(ds)
    assert not result["checks"]["videos" if location == "manifest_video" else "labels"]
    assert any("非法" in e or "合法相对路径" in e for e in result["errors"])


@pytest.mark.parametrize("registered", [False, True])
def test_nested_video(tmp_path, registered):
    ds = _build_synthetic_dataset(tmp_path)
    nested = ds / "videos/sub/sample_01.mp4"
    nested.parent.mkdir()
    original = ds / "videos/sample_01.mp4"
    nested.write_bytes(original.read_bytes())
    if registered:
        original.unlink()
        m = _manifest(ds)
        m["videos"][0]["video_path"] = "videos/sub/sample_01.mp4"
        _save(ds, m)
    assert not check_dataset(ds)["checks"]["videos"]


@pytest.mark.parametrize("entry,check", [("videos", "videos"), ("manifest.json", "manifest"),
                                         ("labels.csv", "labels"), ("label_parent", "labels")])
def test_symlink_inputs(tmp_path, entry, check):
    ds = _build_synthetic_dataset(tmp_path)
    if entry == "label_parent":
        (ds / entry).symlink_to(ds, target_is_directory=True)
        m = _manifest(ds)
        m["labels"]["path"] = entry + "/labels.csv"
        _save(ds, m)
    else:
        target = (ds / entry).rename(tmp_path / entry)
        (ds / entry).symlink_to(target, target_is_directory=target.is_dir())
    assert not check_dataset(ds)["checks"][check]


@pytest.mark.parametrize("reverse_manifest,reverse_csv", [(True, False), (False, True), (True, True)])
def test_order_independence(tmp_path, reverse_manifest, reverse_csv):
    ds = _build_synthetic_dataset(tmp_path, video_payloads={"a": b"a", "b": b"bb", "c": b"ccc"})
    expected = check_dataset(ds)
    assert expected["ok"]
    if reverse_manifest:
        m = _manifest(ds)
        m["videos"].reverse()
        _save(ds, m)
    if reverse_csv:
        header, *rows = _csv_rows(ds)
        _replace_rows(ds, [header, *reversed(rows)])
    assert check_dataset(ds) == expected


def _snapshot(ds):
    return {p.relative_to(ds): (p.is_symlink(), _sha256_bytes(p.read_bytes()) if p.is_file() else None)
            for p in ds.rglob("*")}


@pytest.mark.parametrize("invalid", [False, True])
def test_checks_are_read_only(tmp_path, invalid):
    ds = _build_synthetic_dataset(tmp_path, working_tree_dirty=invalid)
    if invalid:
        (ds / "labels.csv").write_bytes(b"")
    before = _snapshot(ds)
    result = check_dataset(ds)
    assert result["ok"] is not invalid
    assert _snapshot(ds) == before
    assert main(["--dataset-dir", str(ds)]) == int(invalid)
    assert _snapshot(ds) == before
