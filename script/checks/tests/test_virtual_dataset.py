"""Tests for tensile-virtual-dataset/2 contract artifact, validator, and isolation guards."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from script.checks.virtual_dataset import (
    CONTRACT_VERSION,
    DEFAULT_CONTRACT_PATH,
    EXPECTED_CONTRACT_HASH,
    VirtualDatasetError,
    canonical_contract_bytes,
    compute_pts_sha256,
    load_contract,
    load_virtual_split,
    validate_virtual_dataset,
    validate_virtual_timeline_entry,
)
from script.data_split.exclusions import assert_training_ids_allowed


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj: object) -> str:
    raw = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _write_gzip_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    with gzip.GzipFile(path, "wb", mtime=0) as gz:
        gz.write(text.encode("utf-8"))
    return _sha256_bytes(path.read_bytes())


def _make_timeline(
    sid: str,
    role: str,
    *,
    material: str = "金属",
    state: str = "发生断裂",
    pts: list[float],
    qa_status: str = "machine_ready",
    necking: bool = False,
    unclamped: bool = False,
    anomaly_spans: list[list[float]] | None = None,
    severe_spans: list[list[float]] | None = None,
    audit_flags: list[str] | None = None,
) -> dict:
    is_comp = material == "复材"
    fractured = state == "发生断裂"
    duration = round(pts[-1] + (pts[1] - pts[0]), 6)
    return {
        "source_id": sid,
        "fold_assignment": {"virtual": role},
        "material_type": material,
        "fps": 30,
        "total_frames": len(pts),
        "duration_sec": duration,
        "source_state": state,
        "fracture_frame_pre": 2 if fractured else None,
        "fracture_frame_post": 3 if fractured else None,
        "t_frac_pre": pts[2] if fractured else None,
        "t_frac_post": pts[3] if fractured else None,
        "authoritative_mode": "韧性断裂" if fractured else None,
        "authoritative_site": "标距内" if fractured else None,
        "is_composite": is_comp,
        "fracture_range_lower_sec": None,
        "fracture_range_upper_sec": None,
        "has_delamination": False,
        "t_necking_start": pts[1] if necking else None,
        "delamination_start_sec": None,
        "fracture_window_unjudgeable": False,
        "video_anomaly_spans": anomaly_spans or [],
        "video_anomaly_unknown_spans": [],
        "source_video_anomaly_unknown": False,
        "source_video_anomaly_unlocalized": False,
        "audit_flags": audit_flags or [],
        "unreviewed_jump_spans": [],
        "review_version": 2,
        "qa_status": qa_status,
        "boundary_reviewed": qa_status == "reviewed",
        "anomaly_reviewed": qa_status == "reviewed",
        "delamination_reviewed": qa_status == "reviewed" if is_comp else False,
        "has_unclamped": unclamped,
        "has_explosive_fracture": False,
        "unclamped_start_sec": pts[1] if unclamped else None,
        "necking_status": "has_necking" if necking else "no_visible_necking",
        "necking_site": "标距内" if necking else None,
        "state_unjudgeable_spans": severe_spans or [],
        "requires_anomaly_span": False,
    }


def _build_bundle(
    root: Path,
    *,
    train_acceptance: dict | None = None,
    val_acceptance: dict | None = None,
    dirty: bool = False,
    val_qa: str = "reviewed",
) -> Path:
    pts = [0.0, 0.033333, 0.066667, 0.1, 0.133333]
    pts_sha = compute_pts_sha256(pts)
    train_acc = train_acceptance or {
        "status": "sampled_accepted",
        "method": "stratified_sampling",
        "sampled_n": 59,
        "error_count": 0,
        "reviewed_at": "2026-12-21T12:00:00Z",
        "notes": "stratified ok",
    }
    val_acc = val_acceptance or {
        "status": "human_accepted",
        "method": "full_human_review",
        "sampled_n": 2,
        "error_count": 0,
        "reviewed_at": "2026-12-21T12:00:00Z",
        "notes": "full ok",
    }
    test_acc = {
        "status": "preview",
        "method": "none",
        "sampled_n": 0,
        "error_count": 0,
        "reviewed_at": None,
        "notes": "",
    }
    curves_acc = {
        "status": "sampled_accepted",
        "method": "stratified_sampling",
        "sampled_n": 1,
        "error_count": 0,
        "reviewed_at": "2026-12-21T12:00:00Z",
        "notes": "",
    }

    split_specs = [
        ("train", "train_augment", "train", train_acc, [
            ("s_train000000001", "金属", "发生断裂", None, None, True, False, "machine_ready"),
        ]),
        ("validation", "virtual_val", "val", val_acc, [
            # Control pair sharing same physics & scene_family within validation (allowed!)
            ("s_val00000000001", "金属", "发生断裂", 8, "a" * 64, False, False, val_qa),
            ("s_val00000000002", "金属", "发生断裂", 8, "a" * 64, False, False, val_qa),
        ]),
        ("test", "held_out", "test", test_acc, [
            ("s_test0000000001", "复材", "发生断裂", 11, "b" * 64, False, False, "machine_ready"),
            ("s_test0000000002", "复材", "未断裂", 12, "c" * 64, False, False, "machine_ready"),
        ]),
        ("curves", "paired_curves", "paired_only", curves_acc, [
            ("s_curve000000001", "高分子", "未断裂", 14, "d" * 64, False, True, "machine_ready"),
        ]),
    ]

    top_splits = {}
    guard_by_split = {}

    for split_name, use, role, acc, items in split_specs:
        sdir = root / split_name
        (sdir / "videos").mkdir(parents=True, exist_ok=True)
        members = []
        timelines = []
        ts_rows = []
        files = {}
        for idx, (sid, mat, state, sf, phys, neck, unclamped, qa) in enumerate(items):
            vbytes = f"fake-mp4-{split_name}-{sid}-{idx}".encode("utf-8")
            vpath = sdir / "videos" / f"{sid}.mp4"
            vpath.write_bytes(vbytes)
            vsha = _sha256_bytes(vbytes)
            member = {
                "id": sid,
                "video": f"videos/{sid}.mp4",
                "sha256": vsha,
                "bytes": len(vbytes),
                "frames": len(pts),
                "fps": 30,
                "width": 240,
                "height": 320,
                "time_base": "1/15360",
                "pts_sha256": pts_sha,
                "scene_family": sf,
                "physics": phys,
                "material_type": mat,
            }
            if split_name == "curves":
                # Extra columns interleaved before engineering_strain/engineering_stress_MPa (mirrors roi34)
                csv_text = (
                    "frame,time_s,crosshead_mm,load_N,jaw_opening_increment_mm,frame_deflection_mm,"
                    "gauge_length_mm,engineering_strain,engineering_stress_MPa,slip_mm\n"
                )
                for f_i, t_val in enumerate(pts):
                    # Include realistic 3.33e-7 sec unrounded drift (<= 1e-6 tol)
                    t_curve = t_val + (3.333333e-7 if f_i == 1 else 0.0)
                    csv_text += f"{f_i},{t_curve:.10f},{f_i * 0.1},{f_i * 100.0},0.0,0.0,50.0,{f_i * 0.002},{f_i * 5.0},0.0\n"
                cpath = sdir / "curves" / f"{sid}.csv"
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_text(csv_text, encoding="utf-8")
                member["curve"] = f"curves/{sid}.csv"
                member["curve_sha256"] = _sha256_bytes(cpath.read_bytes())
                member["strain_method"] = "simulation_gauge"
                member["curve_origin"] = "kinematic_model"
            members.append(member)
            timelines.append(_make_timeline(
                sid, role, material=mat, state=state, pts=pts, qa_status=qa, necking=neck, unclamped=unclamped,
                audit_flags=["projected_slip_needs_visual_confirmation"] if unclamped else [],
            ))
            ts_rows.append({
                "id": sid,
                "time_base": "1/15360",
                "frame_ticks": 512,
                "pts_sha256": pts_sha,
                "timestamp_sec": pts,
            })

        files["timeline_v2.json"] = _write_json(sdir / "timeline_v2.json", {
            "schema": CONTRACT_VERSION,
            "version": 2,
            "domain": "virtual",
            "split": split_name,
            "sources": timelines,
        })
        files["timestamps.jsonl.gz"] = _write_gzip_jsonl(sdir / "timestamps.jsonl.gz", ts_rows)
        if split_name in ("validation", "test"):
            files["pairs.json"] = _write_json(sdir / "pairs.json", [{
                "group_id": f"g_{split_name}_01",
                "criterion": "视频异常",
                "positive": items[0][0],
                "control": items[1][0],
                "original_common_end_frames": [1, 2, 4],
            }])

        split_manifest = {
            "schema": CONTRACT_VERSION,
            "contract_hash": EXPECTED_CONTRACT_HASH,
            "dataset_version": "test-bundle-v2",
            "split": split_name,
            "use": use,
            "acceptance": acc,
            "files": files,
            "members": members,
        }
        if split_name == "curves":
            split_manifest["strain_method"] = "simulation_gauge"
            split_manifest["curve_origin"] = "kinematic_model"
        msha = _write_json(sdir / "manifest.json", split_manifest)
        top_splits[split_name] = {
            "path": split_name,
            "use": use,
            "sources": len(members),
            "manifest_sha256": msha,
            "acceptance_status": acc["status"],
        }
        if split_name != "train":
            guard_by_split[split_name] = {
                "source_ids": sorted({m["id"] for m in members}),
                "video_sha256s": sorted({m["sha256"] for m in members}),
                "scene_families": sorted({m["scene_family"] for m in members if m["scene_family"] is not None}),
                "physics_signatures": sorted({m["physics"] for m in members if m["physics"] is not None}),
            }

    _write_json(root / "dataset_manifest.json", {
        "schema": CONTRACT_VERSION,
        "contract_hash": EXPECTED_CONTRACT_HASH,
        "dataset_version": "test-bundle-v2",
        "upstream": {
            "repo": "BlenderTensileVideo",
            "git_commit": "939e1803ff0de6e1e58ec63dbd4c483871dd9047",
            "working_tree_dirty": dirty,
            "exported_at": "2026-12-21T14:50:00Z",
        },
        "splits": top_splits,
        "non_train_guard": {"by_split": guard_by_split},
    })
    return root


def test_pinned_contract_hash_and_no_model_coupling() -> None:
    contract = load_contract()
    assert contract["contract_version"] == CONTRACT_VERSION
    assert contract["contract_hash"] == EXPECTED_CONTRACT_HASH
    assert hashlib.sha256(canonical_contract_bytes(contract)).hexdigest() == EXPECTED_CONTRACT_HASH
    assert "tensile-jev-4head" not in DEFAULT_CONTRACT_PATH.read_text(encoding="utf-8")


def test_sibling_blender_contract_artifact_is_byte_identical() -> None:
    repo_root = DEFAULT_CONTRACT_PATH.resolve().parents[2]
    candidates = (
        repo_root.parent / "BlenderTensileVideo-virtual-contract-v2" / "contracts" / "tensile_virtual_dataset_v2.json",
        repo_root.parent / "BlenderTensileVideo" / "contracts" / "tensile_virtual_dataset_v2.json",
    )
    sibling = next((p for p in candidates if p.is_file()), None)
    if sibling is None:
        pytest.skip("BlenderTensileVideo sibling checkout with v2 contract not available")
    assert sibling.read_bytes() == DEFAULT_CONTRACT_PATH.read_bytes()


def test_exclusions_blocks_new_virtual_diagnostic_prefixes() -> None:
    for forbidden in ("veval_01", "t1b_anom_cfrp", "vval_001", "vtest_002"):
        with pytest.raises(ValueError, match="forbidden in training"):
            assert_training_ids_allowed(forbidden)
    assert_training_ids_allowed("video_0001", "s_000f3ef2cbf96f")


def test_validate_and_load_full_and_partial_bundle(tmp_path: Path) -> None:
    bundle = _build_bundle(tmp_path / "bundle")
    res = validate_virtual_dataset(bundle)
    assert res["dataset_version"] == "test-bundle-v2"
    assert sorted(res["present_splits"].keys()) == ["curves", "test", "train", "validation"]

    # Train requires explicit allow_training=True
    with pytest.raises(VirtualDatasetError, match="allow_training=True"):
        load_virtual_split(bundle, "train")
    train_data = load_virtual_split(bundle, "train", allow_training=True)
    assert train_data["preview_only"] is False
    assert "s_val00000000001" in train_data["forbidden_source_ids"]

    # Validation & test are permanently forbidden in training
    for split in ("validation", "test", "curves"):
        with pytest.raises(VirtualDatasetError, match="permanently forbidden in training"):
            load_virtual_split(bundle, split, allow_training=True, allow_preview=True)

    # Preview test requires allow_preview=True
    with pytest.raises(VirtualDatasetError, match="allow_preview=True"):
        load_virtual_split(bundle, "test")
    preview_test = load_virtual_split(bundle, "test", allow_preview=True)
    assert preview_test["preview_only"] is True

    # Partial sync: keep only dataset_manifest.json + train/, non_train_guard still validates!
    for sub in ("validation", "test", "curves"):
        for p in sorted((bundle / sub).rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        (bundle / sub).rmdir()
    partial = load_virtual_split(bundle, "train", allow_training=True)
    assert len(partial["members"]) == 1
    assert "s_test0000000001" in partial["forbidden_source_ids"]


def test_rejects_cross_split_leakage_even_on_partial_sync(tmp_path: Path) -> None:
    bundle = _build_bundle(tmp_path / "leak")
    # Tamper non_train_guard to claim train video_sha256 belongs to test
    top_path = bundle / "dataset_manifest.json"
    top = json.loads(top_path.read_text(encoding="utf-8"))
    train_m = json.loads((bundle / "train/manifest.json").read_text(encoding="utf-8"))
    top["non_train_guard"]["by_split"]["test"]["video_sha256s"].append(train_m["members"][0]["sha256"])
    _write_json(top_path, top)
    # Remove test dir to simulate partial sync
    for p in sorted((bundle / "test").rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    (bundle / "test").rmdir()
    with pytest.raises(VirtualDatasetError, match="cross-split leakage on video_sha256s"):
        validate_virtual_dataset(bundle)


def test_rejects_dirty_formal_package_and_zero_sample_acceptance(tmp_path: Path) -> None:
    dirty_bundle = _build_bundle(tmp_path / "dirty", dirty=True)
    with pytest.raises(VirtualDatasetError, match="dirty working tree"):
        validate_virtual_dataset(dirty_bundle)

    zero_bundle = _build_bundle(
        tmp_path / "zero",
        train_acceptance={
            "status": "sampled_accepted",
            "method": "stratified_sampling",
            "sampled_n": 0,
            "error_count": 0,
            "reviewed_at": "2026-12-21T12:00:00Z",
            "notes": "",
        },
    )
    with pytest.raises(VirtualDatasetError, match="sampled_n > 0"):
        validate_virtual_dataset(zero_bundle)


def test_rejects_model_layer_coupling_duplicate_keys_nan_and_symlink_escape(tmp_path: Path) -> None:
    bundle = _build_bundle(tmp_path / "bad_meta")
    mpath = bundle / "train/manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["schema_version"] = "tensile-jev-4head/2"
    msha = _write_json(mpath, m)
    top = json.loads((bundle / "dataset_manifest.json").read_text(encoding="utf-8"))
    top["splits"]["train"]["manifest_sha256"] = msha
    _write_json(bundle / "dataset_manifest.json", top)
    with pytest.raises(VirtualDatasetError, match="forbidden model-layer keys"):
        validate_virtual_dataset(bundle)

    # Duplicate key & NaN
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    (dup_dir / "dataset_manifest.json").write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    with pytest.raises(VirtualDatasetError, match="duplicate JSON key"):
        validate_virtual_dataset(dup_dir)

    nan_dir = tmp_path / "nan"
    nan_dir.mkdir()
    (nan_dir / "dataset_manifest.json").write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(VirtualDatasetError, match="non-standard JSON constant"):
        validate_virtual_dataset(nan_dir)

    # Symlink escaping dataset root
    esc_bundle = _build_bundle(tmp_path / "esc")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside-video")
    target_v = esc_bundle / "train/videos/s_train000000001.mp4"
    target_v.unlink()
    target_v.symlink_to(outside)
    with pytest.raises(VirtualDatasetError, match="symlink escapes dataset root"):
        validate_virtual_dataset(esc_bundle)


def test_timeline_span_stop_at_duration_and_strict_rejects() -> None:
    pts = [0.0, 0.033333, 0.066667, 0.1, 0.133333]
    duration = round(pts[-1] + (pts[1] - pts[0]), 6)
    entry = _make_timeline(
        "s_span0000000001", "train", pts=pts,
        anomaly_spans=[[pts[1], duration]],
        severe_spans=[[pts[2], duration]],
        audit_flags=["visibility_during_anomaly_pending"],
    )
    validate_virtual_timeline_entry(entry, pts=pts, split="train")

    # Real fold key forbidden
    bad_fold = dict(entry, fold_assignment={"fold_0": "train"})
    with pytest.raises(VirtualDatasetError, match="fold_assignment"):
        validate_virtual_timeline_entry(bad_fold, pts=pts, split="train")

    # Pending necking forbidden
    bad_neck = dict(entry, necking_status="pending", t_necking_start=None, necking_site=None)
    with pytest.raises(VirtualDatasetError, match="pending is forbidden"):
        validate_virtual_timeline_entry(bad_neck, pts=pts, split="train")


def test_curve_tolerance_rejection(tmp_path: Path) -> None:
    bundle = _build_bundle(tmp_path / "curve_tol")
    cpath = bundle / "curves/curves/s_curve000000001.csv"
    text = cpath.read_text(encoding="utf-8").replace("0.0333333333", "0.0340000000")
    cpath.write_text(text, encoding="utf-8")
    # Update sha256 so we test the time tolerance check specifically
    csha = _sha256_bytes(cpath.read_bytes())
    mpath = bundle / "curves/manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["members"][0]["curve_sha256"] = csha
    msha = _write_json(mpath, m)
    top = json.loads((bundle / "dataset_manifest.json").read_text(encoding="utf-8"))
    top["splits"]["curves"]["manifest_sha256"] = msha
    _write_json(bundle / "dataset_manifest.json", top)
    with pytest.raises(VirtualDatasetError, match="deviates from pts"):
        validate_virtual_dataset(bundle)


def test_codex_review_regressions_guard_integrity_and_timeline_bounds(tmp_path: Path) -> None:
    # 1. Undeclared split in non_train_guard.by_split must be rejected (no silent ignore)
    b1 = _build_bundle(tmp_path / "b1")
    top_path = b1 / "dataset_manifest.json"
    top = json.loads(top_path.read_text(encoding="utf-8"))
    del top["splits"]["test"]
    _write_json(top_path, top)
    for p in sorted((b1 / "test").rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    (b1 / "test").rmdir()
    with pytest.raises(VirtualDatasetError, match="must match declared non-train splits"):
        validate_virtual_dataset(b1)

    # 2. Declared absent non-train split with empty source_ids or empty video_sha256s must be rejected
    for field in ("source_ids", "video_sha256s"):
        b2 = _build_bundle(tmp_path / f"b2_{field}")
        for p in sorted((b2 / "test").rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        (b2 / "test").rmdir()
        tp = b2 / "dataset_manifest.json"
        tdoc = json.loads(tp.read_text(encoding="utf-8"))
        tdoc["non_train_guard"]["by_split"]["test"][field] = []
        _write_json(tp, tdoc)
        with pytest.raises(VirtualDatasetError):
            validate_virtual_dataset(b2)

    # 3. Last frame PTS >= duration_sec must be rejected
    pts = [0.0, 0.033333, 0.066667, 0.1, 0.133333]
    short_dur = _make_timeline("s_short000000001", "val", pts=pts, qa_status="reviewed")
    short_dur["duration_sec"] = 0.08
    with pytest.raises(VirtualDatasetError, match="duration_sec"):
        validate_virtual_timeline_entry(short_dur, pts=pts, split="validation", require_reviewed=True)

    # 4. Integer timestamp [0, 0.033333, ...] must hash raw JSON array (not float-coerced 0.0)
    b4 = _build_bundle(tmp_path / "b4")
    int_pts = [0, 0.033333, 0.066667, 0.1, 0.133333]
    raw_int_sha = compute_pts_sha256(int_pts)
    assert raw_int_sha != compute_pts_sha256(pts)
    ts_path = b4 / "train/timestamps.jsonl.gz"
    ts_sha = _write_gzip_jsonl(ts_path, [{
        "id": "s_train000000001",
        "time_base": "1/15360",
        "frame_ticks": 512,
        "pts_sha256": raw_int_sha,
        "timestamp_sec": int_pts,
    }])
    mpath = b4 / "train/manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["files"]["timestamps.jsonl.gz"] = ts_sha
    m["members"][0]["pts_sha256"] = raw_int_sha
    msha = _write_json(mpath, m)
    tp4 = b4 / "dataset_manifest.json"
    t4 = json.loads(tp4.read_text(encoding="utf-8"))
    t4["splits"]["train"]["manifest_sha256"] = msha
    _write_json(tp4, t4)
    validate_virtual_dataset(b4)

    # 5. Missing explicit has_unclamped / has_explosive_fracture must be rejected
    for missing_key in ("has_unclamped", "has_explosive_fracture", "has_delamination"):
        bad_aux = _make_timeline("s_aux00000000001", "val", pts=pts, qa_status="reviewed")
        del bad_aux[missing_key]
        with pytest.raises(VirtualDatasetError, match=missing_key):
            validate_virtual_timeline_entry(bad_aux, pts=pts, split="validation", require_reviewed=True)

    # 6. video_anomaly_unknown_spans = None must be rejected (prevents derive_labels TypeError)
    bad_unk = _make_timeline("s_unk00000000001", "val", pts=pts, qa_status="reviewed")
    bad_unk["video_anomaly_unknown_spans"] = None
    with pytest.raises(VirtualDatasetError, match="video_anomaly_unknown_spans"):
        validate_virtual_timeline_entry(bad_unk, pts=pts, split="validation", require_reviewed=True)

    # 7. Nit: reviewed record with requires_anomaly_span=True and empty spans must be rejected
    bad_req = _make_timeline("s_req00000000001", "val", pts=pts, qa_status="reviewed")
    bad_req["requires_anomaly_span"] = True
    with pytest.raises(VirtualDatasetError, match="requires_anomaly_span"):
        validate_virtual_timeline_entry(bad_req, pts=pts, split="validation", require_reviewed=True)
