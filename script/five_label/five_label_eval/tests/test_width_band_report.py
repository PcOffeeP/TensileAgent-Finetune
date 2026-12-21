"""Offline unit & real-archive regression tests for width_band_report.py."""
from __future__ import annotations

import io
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from script.five_label.five_label_eval import score, width_band_report
from script.five_label.five_label_eval.backends.fake_backend import LEGAL
from script.five_label.five_label_eval.score import FIELDS, InputError

REPO_ROOT = Path(__file__).resolve().parents[4]
SUBVIDEO_MANIFEST = REPO_ROOT / "data/sub_video/manifest.json"
RUNS_DIR = REPO_ROOT / "docs/eval/runs"
QWEN_RUN_A = RUNS_DIR / "20261126-qwen3-vl-8b-vllm-dev-v1"
QWEN_RUN_B = RUNS_DIR / "20261126-qwen3-vl-8b-vllm-runb-noimage-dev-v1"
INTERNVL3_HF_RUN_A = RUNS_DIR / "20261126-internvl3-8b-hf-vllm-dev-v1"


def _make_synthetic_results_and_manifest(
    tmp_path: Path,
    specs: list[tuple[str, str, str, int, str, str | None]],
    *,
    run_id: str = "synth-run",
    model_id: str = "synth-model",
) -> tuple[Path, Path]:
    """Build a synthetic scored results.json (via real score.score) and matching sub-video manifest.

    Each spec is ``(candidate_id, source_id, source_type, width, status, raw_output)``.
    """
    manifest_sha = "a" * 64
    scoring_samples = []
    reviews = []
    predictions = []
    subvideo_candidates = []

    for idx, (cid, sid, stype, width, status, raw_output) in enumerate(specs):
        clip_sha = f"{idx + 1:064x}"
        rev_id = f"rev-{idx:03d}"
        scoring_samples.append({
            "manifest_sha256": manifest_sha,
            "candidate_id": cid,
            "clip_sha256": clip_sha,
            "source_id": sid,
            "source_type": stype,
            "review_id": rev_id,
        })
        reviews.append({
            "manifest_sha256": manifest_sha,
            "candidate_id": cid,
            "clip_sha256": clip_sha,
            "source_id": sid,
            "source_type": stype,
            "review_id": rev_id,
            "review_status": "confirmed",
            "labels": LEGAL,
        })
        if status != "unprocessed":
            predictions.append({
                "candidate_id": cid,
                "clip_sha256": clip_sha,
                "run_id": run_id,
                "model_id": model_id,
                "prompt_id": "prompt@sha256:" + "b" * 64,
                "input_id": f"input-{cid}",
                "request_id": f"{run_id}/{cid}",
                "status": status,
                "raw_output": raw_output,
                "input_review_id": None,
            })
        subvideo_candidates.append({
            "candidate_id": cid,
            "output": {"sha256": clip_sha, "media": {"width": width, "height": 240}},
        })

    scored = score.score(
        {"manifest_version": "synth/1", "samples": scoring_samples},
        reviews,
        predictions,
    )
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.json"
    results_path.write_text(json.dumps(scored, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    subvideo_path = tmp_path / f"{run_id}_subvideo_manifest.json"
    subvideo_path.write_text(
        json.dumps({"candidates": subvideo_candidates}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return run_dir, subvideo_path


def test_real_archived_qwen_runa_vs_runb_reproduces_width_band_breakdown_and_dec008_deltas():
    payload = width_band_report.build_width_band_report(
        [f"run_b={QWEN_RUN_B}", f"run_a={QWEN_RUN_A}"],
        subvideo_manifest_path=SUBVIDEO_MANIFEST,
        compare_pairs=["run_b:run_a"],
        require_paired=True,
    )

    assert payload["schema"] == width_band_report.REPORT_SCHEMA
    assert payload["policy"]["pooled_cross_band_metrics"] is False
    assert payload["policy"]["width_bands"] == ["w_le_200", "w_200_400", "w_gt_400"]

    runs_by_label = {r["provenance"]["label"]: r for r in payload["runs"]}
    run_a = runs_by_label["run_a"]
    run_b = runs_by_label["run_b"]

    # Confirm no cross-band pooled metric keys exist anywhere in the run summary.
    for run in (run_a, run_b):
        real_sec = run["source_types"]["real"]
        assert set(real_sec["bands"].keys()) == {"w_le_200", "w_200_400", "w_gt_400"}
        assert "overall" not in real_sec and "pooled" not in real_sec and "total" not in real_sec

    # Exact counts & values from docs/eval/runs/width-band-breakdown.md (Qwen3-VL-8B Run A)
    a_bands = run_a["source_types"]["real"]["bands"]
    assert (a_bands["w_le_200"]["sources"], a_bands["w_le_200"]["clips"]) == (48, 112)
    assert (a_bands["w_200_400"]["sources"], a_bands["w_200_400"]["clips"]) == (20, 42)
    assert (a_bands["w_gt_400"]["sources"], a_bands["w_gt_400"]["clips"]) == (19, 56)

    for b in a_bands.values():
        assert b["request_status_counts"] == {"success": b["clips"], "failed": 0, "timeout": 0, "unprocessed": 0}
        assert b["strict_format_valid"]["numerator"] == b["clips"]
        assert b["strict_format_valid"]["value"] == 1.0
        assert b["small_sample_guard"] is False

    assert a_bands["w_le_200"]["all_five_correct_supplement"]["numerator"] == 1
    assert a_bands["w_200_400"]["all_five_correct_supplement"]["numerator"] == 4
    assert a_bands["w_gt_400"]["all_five_correct_supplement"]["numerator"] == 10

    # Verify all 11 leaf fields are present and match archived width-band-breakdown.md exact numbers.
    assert list(a_bands["w_le_200"]["fields"].keys()) == list(FIELDS)
    assert a_bands["w_le_200"]["fields"]["断裂状态"]["accuracy"]["numerator"] == 50
    assert a_bands["w_le_200"]["fields"]["断裂状态"]["uncertain_rate"]["model"]["numerator"] == 4
    assert a_bands["w_le_200"]["fields"]["断裂状态"]["uncertain_rate"]["human"]["numerator"] == 7
    assert a_bands["w_le_200"]["fields"]["断裂模式"]["accuracy"]["numerator"] == 8
    assert a_bands["w_le_200"]["fields"]["断裂模式"]["accuracy"]["denominator"] == 51
    assert a_bands["w_200_400"]["fields"]["断裂状态"]["accuracy"]["numerator"] == 22
    assert a_bands["w_gt_400"]["fields"]["断裂状态"]["accuracy"]["numerator"] == 34
    assert a_bands["w_gt_400"]["fields"]["断裂现象.伸长"]["accuracy"]["numerator"] == 32
    assert a_bands["w_gt_400"]["fields"]["断裂现象.界面分离"]["accuracy"]["numerator"] == 56

    # Verify Run B 100% honest uncertain rate across all 3 width bands & all 11 leaf fields.
    b_bands = run_b["source_types"]["real"]["bands"]
    for band_name, expected_clips in (("w_le_200", 112), ("w_200_400", 42), ("w_gt_400", 56)):
        assert b_bands[band_name]["all_five_correct_supplement"]["numerator"] == 0
        for field in FIELDS:
            m_unc = b_bands[band_name]["fields"][field]["uncertain_rate"]["model"]
            assert m_unc["numerator"] == expected_clips
            assert m_unc["denominator"] == expected_clips
            assert m_unc["value"] == 1.0

    # Verify DEC-008 §1 Run A - Run B deltas strictly per width band!
    assert len(payload["comparisons"]) == 1
    comp = payload["comparisons"][0]
    assert comp["base_label"] == "run_b"
    assert comp["candidate_label"] == "run_a"
    c_bands = comp["source_types"]["real"]["bands"]
    assert all(c_bands[b]["paired_exact"] is True for b in width_band_report.WIDTH_BANDS)
    assert all(c_bands[b]["clip_identity_aligned"] is True for b in width_band_report.WIDTH_BANDS)
    assert all(c_bands[b]["clip_identity_mismatch"] == 0 for b in width_band_report.WIDTH_BANDS)
    assert all(c_bands[b]["clip_identity_mismatch_candidates"] == [] for b in width_band_report.WIDTH_BANDS)
    assert all(c_bands[b]["attempted_aligned"] is True for b in width_band_report.WIDTH_BANDS)
    assert all(c_bands[b]["attempted_mismatch"] == 0 for b in width_band_report.WIDTH_BANDS)
    assert round(c_bands["w_le_200"]["fields"]["断裂状态"]["accuracy"]["delta_pp"], 2) == 38.39
    assert round(c_bands["w_200_400"]["fields"]["断裂状态"]["accuracy"]["delta_pp"], 2) == 50.00
    assert round(c_bands["w_gt_400"]["fields"]["断裂状态"]["accuracy"]["delta_pp"], 2) == 50.00
    assert round(c_bands["w_gt_400"]["fields"]["断裂现象.伸长"]["accuracy"]["delta_pp"], 2) == 50.00
    assert round(c_bands["w_le_200"]["all_five_correct_supplement"]["delta_pp"], 2) == 0.89
    assert round(c_bands["w_200_400"]["all_five_correct_supplement"]["delta_pp"], 2) == 9.52
    assert round(c_bands["w_gt_400"]["all_five_correct_supplement"]["delta_pp"], 2) == 17.86

    # Verify Markdown output matches width-band-breakdown.md table format and includes comparison tables.
    md = width_band_report.render_markdown(payload)
    assert "| 断裂状态 | 50/112 (44.64%) | 4/112 (3.57%)（人工 7/112 (6.25%)） |" in md
    assert "| `w_gt_400` | 宽 ≥ 400 | 19 | 56 | 56 | 0 | 0 | 0 | 56/56 (100.00%) | 10/56 (17.86%) |" in md
    assert "`run_a` vs `run_b`" in md
    assert "+38.39 pp" in md
    assert "+50.00 pp" in md


def test_real_archived_internvl3_hf_fenced_strict_format_zero_and_baseline_shortcut():
    payload = width_band_report.build_width_band_report(
        [str(QWEN_RUN_A), str(INTERNVL3_HF_RUN_A)],
        subvideo_manifest_path=SUBVIDEO_MANIFEST,
        baseline="20261126-qwen3-vl-8b-vllm-dev-v1",
        require_paired=True,
    )
    assert len(payload["runs"]) == 2
    assert len(payload["comparisons"]) == 1
    ivl = payload["runs"][1]["source_types"]["real"]["bands"]
    assert ivl["w_le_200"]["strict_format_valid"]["numerator"] == 0
    assert ivl["w_le_200"]["all_five_correct_supplement"]["numerator"] == 3
    assert ivl["w_200_400"]["all_five_correct_supplement"]["numerator"] == 2
    assert ivl["w_gt_400"]["all_five_correct_supplement"]["numerator"] == 2


def test_small_sample_guard_width_boundaries_request_status_counts_and_real_virtual_isolation(tmp_path):
    legal_raw = json.dumps(LEGAL, ensure_ascii=False)
    # Width boundaries:
    # - 200 -> w_le_200 (2 real sources -> small_sample_guard=True!)
    # - 201, 399 -> w_200_400 (0 real clips -> small_sample_guard=True! put virtual clips here instead)
    # - 400, 600, 800 -> w_gt_400 (3 real sources, with 1 success, 1 request_failed, 1 timeout, 1 unprocessed!)
    specs = [
        ("c_le_1", "s1", "real", 200, "success", legal_raw),
        ("c_le_2", "s2", "real", 120, "success", legal_raw),
        ("c_gt_1", "s3", "real", 400, "success", legal_raw),
        ("c_gt_2", "s4", "real", 600, "request_failed", None),
        ("c_gt_3", "s5", "real", 800, "timeout", None),
        ("c_gt_4", "s5", "real", 800, "unprocessed", None),
        ("c_virt_1", "v1", "virtual", 201, "success", legal_raw),
        ("c_virt_2", "v2", "virtual", 399, "success", legal_raw),
    ]
    run_dir, sub_manifest = _make_synthetic_results_and_manifest(tmp_path, specs, run_id="synth-guard")

    payload = width_band_report.build_width_band_report(
        [str(run_dir)],
        subvideo_manifest_path=sub_manifest,
    )
    run_sec = payload["runs"][0]["source_types"]
    assert set(run_sec.keys()) == {"real", "virtual"}

    # real / w_le_200: 2 sources (< 3) -> small_sample_guard suppresses ratio value while keeping raw counts
    r_le = run_sec["real"]["bands"]["w_le_200"]
    assert r_le["sources"] == 2 and r_le["clips"] == 2
    assert r_le["small_sample_guard"] is True
    assert r_le["strict_format_valid"]["numerator"] == 2
    assert r_le["strict_format_valid"]["value"] is None
    assert r_le["fields"]["断裂状态"]["accuracy"]["value"] is None
    assert r_le["candidate_ids"] == ["c_le_1", "c_le_2"]

    # real / w_200_400: 0 clips -> small_sample_guard=True
    r_mid = run_sec["real"]["bands"]["w_200_400"]
    assert r_mid["sources"] == 0 and r_mid["clips"] == 0
    assert r_mid["small_sample_guard"] is True

    # real / w_gt_400: 3 sources (>= 3) -> reportable, with exact 3-way non-success counts
    r_gt = run_sec["real"]["bands"]["w_gt_400"]
    assert r_gt["sources"] == 3 and r_gt["clips"] == 4
    assert r_gt["small_sample_guard"] is False
    assert r_gt["request_status_counts"] == {"success": 1, "failed": 1, "timeout": 1, "unprocessed": 1}
    assert r_gt["strict_format_valid"]["numerator"] == 1
    assert r_gt["strict_format_valid"]["denominator"] == 3  # attempted = 3 (excludes unprocessed)
    assert r_gt["all_five_correct_supplement"]["numerator"] == 1
    assert r_gt["all_five_correct_supplement"]["denominator"] == 3

    # virtual clips isolated cleanly in virtual / w_200_400 (widths 201 and 399 both land in w_200_400)
    v_mid = run_sec["virtual"]["bands"]["w_200_400"]
    assert v_mid["sources"] == 2 and v_mid["clips"] == 2
    assert v_mid["candidate_ids"] == ["c_virt_1", "c_virt_2"]
    assert v_mid["small_sample_guard"] is True

    md = width_band_report.render_markdown(payload)
    assert "来源<3不报比例" in md
    assert "c_le_1, c_le_2" in md
    assert "（`virtual / full_clip`）" in md
    # Footnote denominator reflects attempted valid denominator (2 / 0 / 3, excluding unprocessed clip in w_gt_400)
    assert "以 `断裂状态` 为例：2 / 0 / 3" in md


def test_cli_outputs_fail_closed_guards_and_unpaired_rejection(tmp_path):
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"

    rc = width_band_report.main([
        "--run", f"runb={QWEN_RUN_B}",
        "--run", f"runa={QWEN_RUN_A}",
        "--subvideo-manifest", str(SUBVIDEO_MANIFEST),
        "--compare", "runb:runa",
        "--require-paired",
        "--json-out", str(json_out),
        "--md-out", str(md_out),
    ])
    assert rc == 0
    assert json_out.is_file() and md_out.is_file()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["schema"] == width_band_report.REPORT_SCHEMA
    assert len(parsed["comparisons"]) == 1

    # Refuses overwriting existing file without --overwrite
    err = io.StringIO()
    with redirect_stderr(err):
        rc_dup = width_band_report.main([
            "--run", str(QWEN_RUN_A),
            "--subvideo-manifest", str(SUBVIDEO_MANIFEST),
            "--json-out", str(json_out),
        ])
    assert rc_dup == 2
    assert "already exists" in err.getvalue()

    # Refuses writing through symlink output path
    sym_out = tmp_path / "sym_report.json"
    sym_out.symlink_to(tmp_path / "real_target.json")
    err = io.StringIO()
    with redirect_stderr(err):
        rc_sym = width_band_report.main([
            "--run", str(QWEN_RUN_A),
            "--subvideo-manifest", str(SUBVIDEO_MANIFEST),
            "--json-out", str(sym_out),
            "--overwrite",
        ])
    assert rc_sym == 2
    assert "symlink" in err.getvalue()

    # Stdout JSON mode works cleanly when no file outputs given
    out = io.StringIO()
    with redirect_stdout(out):
        rc_stdout = width_band_report.main([
            "--run", str(QWEN_RUN_A),
            "--subvideo-manifest", str(SUBVIDEO_MANIFEST),
            "--format", "json",
        ])
    assert rc_stdout == 0
    assert json.loads(out.getvalue())["schema"] == width_band_report.REPORT_SCHEMA

    # --require-paired rejects mismatched candidate sets fail-closed
    legal_raw = json.dumps(LEGAL, ensure_ascii=False)
    r1_dir, m1 = _make_synthetic_results_and_manifest(
        tmp_path,
        [("c1", "s1", "real", 500, "success", legal_raw)],
        run_id="r1",
    )
    r2_dir, _ = _make_synthetic_results_and_manifest(
        tmp_path,
        [("c2", "s2", "real", 500, "success", legal_raw)],
        run_id="r2",
    )
    combined_manifest = tmp_path / "combined_subvideo_manifest.json"
    combined_manifest.write_text(
        json.dumps(
            {
                "candidates": [
                    {"candidate_id": "c1", "output": {"sha256": f"{1:064x}", "media": {"width": 500, "height": 240}}},
                    {"candidate_id": "c2", "output": {"sha256": f"{1:064x}", "media": {"width": 500, "height": 240}}},
                ]
            },
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="not strictly paired"):
        width_band_report.build_width_band_report(
            [f"r1={r1_dir}", f"r2={r2_dir}"],
            subvideo_manifest_path=combined_manifest,
            compare_pairs=["r1:r2"],
            require_paired=True,
        )
    # Missing candidate in sub-video manifest fails closed
    with pytest.raises(InputError, match="not found in sub-video manifest"):
        width_band_report.build_width_band_report([str(r2_dir)], subvideo_manifest_path=m1)

    # Duplicate candidate_id in malformed results.json fails closed
    dup_dir = tmp_path / "dup_run"
    dup_dir.mkdir()
    r1_results = json.loads((r1_dir / "results.json").read_text(encoding="utf-8"))
    r1_results["samples"].append(dict(r1_results["samples"][0]))
    (dup_dir / "results.json").write_text(json.dumps(r1_results, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="duplicate candidate_id"):
        width_band_report.build_width_band_report([str(dup_dir)], subvideo_manifest_path=m1)

    # Mismatched ground-truth snapshot fails closed when --require-paired is set
    mismatch_dir = tmp_path / "truth_mismatch_run"
    mismatch_dir.mkdir()
    r1_alt = json.loads((r1_dir / "results.json").read_text(encoding="utf-8"))
    r1_alt["samples"][0]["sample"]["review_id"] = "rev-different"
    (mismatch_dir / "results.json").write_text(json.dumps(r1_alt, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match="mismatched ground truth"):
        width_band_report.build_width_band_report(
            [f"r1={r1_dir}", f"alt={mismatch_dir}"],
            subvideo_manifest_path=m1,
            compare_pairs=["r1:alt"],
            require_paired=True,
        )

    # --require-paired fails closed when source_types differ (real+virtual vs real-only)
    mixed_dir, mixed_manifest = _make_synthetic_results_and_manifest(
        tmp_path,
        [
            ("c1", "s1", "real", 500, "success", legal_raw),
            ("v1", "vs1", "virtual", 500, "success", legal_raw),
        ],
        run_id="mixed-run",
    )
    with pytest.raises(InputError, match="source_types mismatch"):
        width_band_report.build_width_band_report(
            [f"mixed={mixed_dir}", f"real_only={r1_dir}"],
            subvideo_manifest_path=mixed_manifest,
            compare_pairs=["mixed:real_only"],
            require_paired=True,
        )

    # Ambiguous run_id across two distinctly labeled runs fails closed when referenced by run_id
    dup_runid_dir = tmp_path / "dup_runid_copy"
    dup_runid_dir.mkdir()
    (dup_runid_dir / "results.json").write_text(
        (r1_dir / "results.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="ambiguous run_id"):
        width_band_report.build_width_band_report(
            [f"copy_a={r1_dir}", f"copy_b={dup_runid_dir}"],
            subvideo_manifest_path=m1,
            baseline="r1",
        )
    # Disambiguating via explicit label succeeds cleanly
    ok_payload = width_band_report.build_width_band_report(
        [f"copy_a={r1_dir}", f"copy_b={dup_runid_dir}"],
        subvideo_manifest_path=m1,
        compare_pairs=["copy_a:copy_b"],
        require_paired=True,
    )
    assert len(ok_payload["comparisons"]) == 1


def test_clip_identity_mismatch_rejected_when_strict_and_flagged_when_non_strict(tmp_path):
    """Regression test for PRRT_kwDOV_Kcts694Rqa: changed or missing clip identity must break pairing."""
    legal_raw = json.dumps(LEGAL, ensure_ascii=False)
    base_dir, sub_manifest = _make_synthetic_results_and_manifest(
        tmp_path,
        [
            ("c1", "s1", "real", 500, "success", legal_raw),
            ("c2", "s2", "real", 520, "success", legal_raw),
            ("c3", "s3", "real", 540, "success", legal_raw),
        ],
        run_id="clip-base",
    )
    base_results = json.loads((base_dir / "results.json").read_text(encoding="utf-8"))

    # 1. Regenerated clip bytes (changed clip_sha256 on c2) with identical candidate_id & truth:
    #    - Under a single shared sub-video manifest, width bucketing itself fails closed!
    alt_sha_dir = tmp_path / "clip-alt-sha"
    alt_sha_dir.mkdir()
    alt_sha_results = json.loads(json.dumps(base_results))
    alt_sha_results["samples"][1]["sample"]["clip_sha256"] = "f" * 64
    (alt_sha_dir / "results.json").write_text(
        json.dumps(alt_sha_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match=r"c2.*does not match sub-video manifest output\.sha256"):
        width_band_report.build_width_band_report(
            [f"base={base_dir}", f"alt={alt_sha_dir}"],
            subvideo_manifest_path=sub_manifest,
            compare_pairs=["base:alt"],
            require_paired=True,
        )

    #    - Even when each run is summarized against its own matching sub-video manifest (v1 vs v2),
    #      compare_runs_by_width_band MUST still detect clip_sha256 mismatch on c2!
    base_width_map = width_band_report.load_width_buckets(sub_manifest)
    alt_manifest = tmp_path / "alt_subvideo_manifest.json"
    alt_manifest_obj = json.loads(sub_manifest.read_text(encoding="utf-8"))
    alt_manifest_obj["candidates"][1]["output"]["sha256"] = "f" * 64
    alt_manifest.write_text(json.dumps(alt_manifest_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    alt_width_map = width_band_report.load_width_buckets(alt_manifest)

    base_summary = width_band_report.summarize_run_by_width_band(
        base_results,
        base_width_map,
        provenance={"label": "base", "run_id": "clip-base", "model_id": "m", "artifacts": {"results_json": "base"}},
    )
    alt_summary = width_band_report.summarize_run_by_width_band(
        alt_sha_results,
        alt_width_map,
        provenance={"label": "alt", "run_id": "clip-alt", "model_id": "m", "artifacts": {"results_json": "alt"}},
    )
    with pytest.raises(InputError, match=r"clip identity.*c2"):
        width_band_report.compare_runs_by_width_band(base_summary, alt_summary, require_paired=True)

    comp_non_strict = width_band_report.compare_runs_by_width_band(base_summary, alt_summary, require_paired=False)
    gt_delta = comp_non_strict["source_types"]["real"]["bands"]["w_gt_400"]
    assert gt_delta["paired_exact"] is False
    assert gt_delta["clip_identity_aligned"] is False
    assert gt_delta["clip_identity_mismatch"] == 1
    assert gt_delta["clip_identity_mismatch_candidates"] == ["c2"]
    assert gt_delta["truth_aligned"] is False
    assert gt_delta["shared_candidates"] == 2
    md = width_band_report.render_markdown(
        {
            "policy": {"size_bucket_source": width_band_report.SIZE_BUCKET_SOURCE},
            "runs": [base_summary, alt_summary],
            "comparisons": [comp_non_strict],
        }
    )
    assert "| `w_gt_400` | 宽 ≥ 400 | 否 | 2 |" in md
    assert "c2" in md

    # 2. Missing clip_sha256 fails closed both at summarize time AND in direct compare_runs_by_width_band (None != verified)
    missing_dir = tmp_path / "clip-missing"
    missing_dir.mkdir()
    missing_results = json.loads(json.dumps(base_results))
    del missing_results["samples"][0]["sample"]["clip_sha256"]
    (missing_dir / "results.json").write_text(
        json.dumps(missing_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match=r"c1.*missing valid lowercase SHA256 sample\.clip_sha256"):
        width_band_report.build_width_band_report([str(missing_dir)], subvideo_manifest_path=sub_manifest)

    tampered_a = json.loads(json.dumps(base_summary))
    tampered_b = json.loads(json.dumps(base_summary))
    tampered_b["provenance"]["label"] = "base_copy"
    for s in (tampered_a, tampered_b):
        s["source_types"]["real"]["bands"]["w_gt_400"]["clip_identities"]["c1"]["clip_sha256"] = None
        s["source_types"]["real"]["bands"]["w_gt_400"]["clip_identity_sha256"] = None
    with pytest.raises(InputError, match=r"clip identity.*c1"):
        width_band_report.compare_runs_by_width_band(tampered_a, tampered_b, require_paired=True)
    m_gt = width_band_report.compare_runs_by_width_band(tampered_a, tampered_b, require_paired=False)[
        "source_types"
    ]["real"]["bands"]["w_gt_400"]
    assert m_gt["paired_exact"] is False
    assert m_gt["clip_identity_aligned"] is False
    assert m_gt["clip_identity_mismatch"] == 1
    assert m_gt["clip_identity_mismatch_candidates"] == ["c1"]

    # 3. Changed manifest_sha256 or source_id also fails closed under --require-paired (and flags non-strict)
    alt_manifest_dir = tmp_path / "clip-alt-manifest"
    alt_manifest_dir.mkdir()
    alt_manifest_results = json.loads(json.dumps(base_results))
    alt_manifest_results["samples"][2]["sample"]["manifest_sha256"] = "e" * 64
    (alt_manifest_dir / "results.json").write_text(
        json.dumps(alt_manifest_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match=r"clip identity.*c3"):
        width_band_report.build_width_band_report(
            [f"base={base_dir}", f"altm={alt_manifest_dir}"],
            subvideo_manifest_path=sub_manifest,
            compare_pairs=["base:altm"],
            require_paired=True,
        )
    altm_non_strict = width_band_report.build_width_band_report(
        [f"base={base_dir}", f"altm={alt_manifest_dir}"],
        subvideo_manifest_path=sub_manifest,
        compare_pairs=["base:altm"],
        require_paired=False,
    )["comparisons"][0]["source_types"]["real"]["bands"]["w_gt_400"]
    assert altm_non_strict["paired_exact"] is False
    assert altm_non_strict["clip_identity_mismatch"] == 1
    assert altm_non_strict["clip_identity_mismatch_candidates"] == ["c3"]

    alt_source_dir = tmp_path / "clip-alt-source"
    alt_source_dir.mkdir()
    alt_source_results = json.loads(json.dumps(base_results))
    alt_source_results["samples"][0]["sample"]["source_id"] = "s999"
    (alt_source_dir / "results.json").write_text(
        json.dumps(alt_source_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match=r"clip identity.*c1"):
        width_band_report.build_width_band_report(
            [f"base={base_dir}", f"alts={alt_source_dir}"],
            subvideo_manifest_path=sub_manifest,
            compare_pairs=["base:alts"],
            require_paired=True,
        )


def test_subvideo_manifest_output_sha256_verified_before_width_bucketing(tmp_path):
    """Manifest width must belong to the exact scored clip_sha256 (prevent stale/regenerated mis-bucketing)."""
    legal_raw = json.dumps(LEGAL, ensure_ascii=False)
    specs = [
        ("c1", "s1", "real", 200, "success", legal_raw),
        ("c2", "s2", "real", 180, "success", legal_raw),
        ("c3", "s3", "real", 160, "success", legal_raw),
    ]
    run_a_dir, orig_manifest = _make_synthetic_results_and_manifest(tmp_path, specs, run_id="old-a")
    run_b_dir, _ = _make_synthetic_results_and_manifest(tmp_path, specs, run_id="old-b")

    # Matching output.sha256 places all 3 clips in w_le_200 cleanly.
    ok_payload = width_band_report.build_width_band_report(
        [f"a={run_a_dir}", f"b={run_b_dir}"],
        subvideo_manifest_path=orig_manifest,
        compare_pairs=["a:b"],
        require_paired=True,
    )
    a_bands = ok_payload["runs"][0]["source_types"]["real"]["bands"]
    assert a_bands["w_le_200"]["clips"] == 3
    assert a_bands["w_le_200"]["candidate_ids"] == ["c1", "c2", "c3"]
    assert a_bands["w_gt_400"]["clips"] == 0

    # Regenerated manifest changes c1 from width=200 (w_le_200) -> width=400 (w_gt_400) with new output.sha256.
    regen_manifest = tmp_path / "regen_manifest.json"
    regen_obj = json.loads(orig_manifest.read_text(encoding="utf-8"))
    regen_obj["candidates"][0]["output"]["media"]["width"] = 400
    regen_obj["candidates"][0]["output"]["sha256"] = "d" * 64
    regen_manifest.write_text(json.dumps(regen_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Both single-run report and --require-paired two-run report must fail closed instead of mis-bucketing into w_gt_400.
    with pytest.raises(InputError, match=r"c1.*does not match sub-video manifest output\.sha256"):
        width_band_report.build_width_band_report([str(run_a_dir)], subvideo_manifest_path=regen_manifest)

    with pytest.raises(InputError, match=r"c1.*does not match sub-video manifest output\.sha256"):
        width_band_report.build_width_band_report(
            [f"a={run_a_dir}", f"b={run_b_dir}"],
            subvideo_manifest_path=regen_manifest,
            compare_pairs=["a:b"],
            require_paired=True,
        )

    # Manifest missing output.sha256 must also fail closed at load_width_buckets().
    bad_manifest = tmp_path / "missing_sha_manifest.json"
    bad_obj = json.loads(orig_manifest.read_text(encoding="utf-8"))
    del bad_obj["candidates"][0]["output"]["sha256"]
    bad_manifest.write_text(json.dumps(bad_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(InputError, match=r"c1.*missing valid lowercase SHA256 output\.sha256"):
        width_band_report.load_width_buckets(bad_manifest)


def test_require_paired_rejects_unprocessed_denominator_skew_but_allows_failed_and_timeout(tmp_path):
    """Unprocessed clips shrink score.py denominators and must not pass --require-paired as spurious paired gain."""
    right_raw = json.dumps(LEGAL, ensure_ascii=False)
    wrong_labels = json.loads(json.dumps(LEGAL))
    wrong_labels["断裂状态"] = "未断裂"
    wrong_raw = json.dumps(wrong_labels, ensure_ascii=False)

    # Baseline: 3 sources in w_gt_400 -> 2 right (c1, c2) + 1 wrong (c3) = 2/3 (66.67%)
    base_dir, sub_manifest = _make_synthetic_results_and_manifest(
        tmp_path,
        [
            ("c1", "s1", "real", 500, "success", right_raw),
            ("c2", "s2", "real", 520, "success", right_raw),
            ("c3", "s3", "real", 540, "success", wrong_raw),
        ],
        run_id="attempted-base",
    )
    # Candidate with c3 unprocessed -> score.py excludes c3 -> 2/2 (100.00%, would fabricate +33.33 pp!)
    unproc_dir, _ = _make_synthetic_results_and_manifest(
        tmp_path,
        [
            ("c1", "s1", "real", 500, "success", right_raw),
            ("c2", "s2", "real", 520, "success", right_raw),
            ("c3", "s3", "real", 540, "unprocessed", None),
        ],
        run_id="attempted-unprocessed",
    )

    with pytest.raises(InputError, match=r"attempted candidate set mismatch.*c3"):
        width_band_report.build_width_band_report(
            [f"base={base_dir}", f"unproc={unproc_dir}"],
            subvideo_manifest_path=sub_manifest,
            compare_pairs=["base:unproc"],
            require_paired=True,
        )

    non_strict = width_band_report.build_width_band_report(
        [f"base={base_dir}", f"unproc={unproc_dir}"],
        subvideo_manifest_path=sub_manifest,
        compare_pairs=["base:unproc"],
        require_paired=False,
    )
    gt_delta = non_strict["comparisons"][0]["source_types"]["real"]["bands"]["w_gt_400"]
    assert gt_delta["paired_exact"] is False
    assert gt_delta["attempted_aligned"] is False
    assert gt_delta["attempted_mismatch"] == 1
    assert gt_delta["attempted_mismatch_candidates"] == ["c3"]
    assert gt_delta["truth_aligned"] is False
    md = width_band_report.render_markdown(non_strict)
    assert "| `w_gt_400` | 宽 ≥ 400 | 否 |" in md
    assert "c3" in md

    # Actual attempted failures (request_failed / timeout) stay in denominator (2/3 -> 2/3, 0.00 pp) & pass --require-paired!
    for fail_status in ("request_failed", "timeout"):
        cand_dir, _ = _make_synthetic_results_and_manifest(
            tmp_path,
            [
                ("c1", "s1", "real", 500, "success", right_raw),
                ("c2", "s2", "real", 520, "success", right_raw),
                ("c3", "s3", "real", 540, fail_status, None),
            ],
            run_id=f"attempted-{fail_status}",
        )
        ok = width_band_report.build_width_band_report(
            [f"base={base_dir}", f"cand={cand_dir}"],
            subvideo_manifest_path=sub_manifest,
            compare_pairs=["base:cand"],
            require_paired=True,
        )
        cand_band = ok["runs"][1]["source_types"]["real"]["bands"]["w_gt_400"]
        assert cand_band["fields"]["断裂状态"]["accuracy"]["numerator"] == 2
        assert cand_band["fields"]["断裂状态"]["accuracy"]["denominator"] == 3
        comp_band = ok["comparisons"][0]["source_types"]["real"]["bands"]["w_gt_400"]
        assert comp_band["paired_exact"] is True
        assert comp_band["attempted_aligned"] is True
        assert comp_band["attempted_mismatch"] == 0
        assert comp_band["fields"]["断裂状态"]["accuracy"]["delta_pp"] == 0.0


def test_truth_mismatch_sets_paired_exact_false_and_renders_markdown_note(tmp_path):
    """Regression test for PRRT_kwDOV_Kcts695zAX: truth-snapshot mismatch must set paired_exact=False in non-strict mode."""
    legal_raw = json.dumps(LEGAL, ensure_ascii=False)
    specs = [
        ("c1", "s1", "real", 500, "success", legal_raw),
        ("c2", "s2", "real", 520, "success", legal_raw),
        ("c3", "s3", "real", 540, "success", legal_raw),
    ]
    base_dir, sub_manifest = _make_synthetic_results_and_manifest(tmp_path, specs, run_id="truth-base")
    same_dir, _ = _make_synthetic_results_and_manifest(tmp_path, specs, run_id="truth-same")
    base_results = json.loads((base_dir / "results.json").read_text(encoding="utf-8"))

    # Case A: identical candidate_ids, clip identity, and attempted set, but changed review_id on c1
    alt_rev_dir = tmp_path / "truth-alt-rev"
    alt_rev_dir.mkdir()
    alt_rev_results = json.loads(json.dumps(base_results))
    alt_rev_results["samples"][0]["sample"]["review_id"] = "rev-reannotated-999"
    (alt_rev_dir / "results.json").write_text(
        json.dumps(alt_rev_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Case B: changed truth label value on c2 (same review_id)
    alt_lbl_dir = tmp_path / "truth-alt-label"
    alt_lbl_dir.mkdir()
    alt_lbl_results = json.loads(json.dumps(base_results))
    alt_lbl_results["samples"][1]["truth"]["断裂状态"]["value"] = "未断裂"
    (alt_lbl_dir / "results.json").write_text(
        json.dumps(alt_lbl_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for label, alt_dir in (("alt_rev", alt_rev_dir), ("alt_lbl", alt_lbl_dir)):
        # Non-strict mode: paired_exact MUST be False, truth_aligned False, Markdown shows 否 + truth warning
        non_strict = width_band_report.build_width_band_report(
            [f"base={base_dir}", f"{label}={alt_dir}"],
            subvideo_manifest_path=sub_manifest,
            compare_pairs=[f"base:{label}"],
            require_paired=False,
        )
        gt = non_strict["comparisons"][0]["source_types"]["real"]["bands"]["w_gt_400"]
        assert gt["clip_identity_aligned"] is True
        assert gt["attempted_aligned"] is True
        assert gt["truth_aligned"] is False
        assert gt["paired_exact"] is False
        md = width_band_report.render_markdown(non_strict)
        assert "| `w_gt_400` | 宽 ≥ 400 | 否 | 3 |" in md
        assert "`w_gt_400` 人审真值快照不一致" in md

        # Strict mode: fails closed with InputError
        with pytest.raises(InputError, match="mismatched ground truth"):
            width_band_report.build_width_band_report(
                [f"base={base_dir}", f"{label}={alt_dir}"],
                subvideo_manifest_path=sub_manifest,
                compare_pairs=[f"base:{label}"],
                require_paired=True,
            )

    # Identical truth still reports paired_exact=True and Markdown 是 with no truth-mismatch note
    ok = width_band_report.build_width_band_report(
        [f"base={base_dir}", f"same={same_dir}"],
        subvideo_manifest_path=sub_manifest,
        compare_pairs=["base:same"],
        require_paired=False,
    )
    ok_gt = ok["comparisons"][0]["source_types"]["real"]["bands"]["w_gt_400"]
    assert ok_gt["paired_exact"] is True
    assert ok_gt["truth_aligned"] is True
    ok_md = width_band_report.render_markdown(ok)
    assert "| `w_gt_400` | 宽 ≥ 400 | 是 | 3 |" in ok_md
    assert "人审真值快照不一致" not in ok_md


def test_newly_archived_runs_omit_cross_band_groups_and_reproduce_paired_reports():
    """Guard eval-subset.md §3: new archived runs omit pooled cross-band groups & reports, yet reproduce paired deltas."""
    new_run_names = (
        "20261127-qwen3-vl-8b-vllm-video8f-dev-v1",
        "20261127-qwen3-vl-8b-vllm-video16f-dev-v1",
        "20261207-minicpm-v45-vllm-runb-noimage-dev-v1",
    )
    for run_name in new_run_names:
        rdir = RUNS_DIR / run_name
        results = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
        assert "groups" not in results, f"{run_name}/results.json must omit cross-band pooled groups"
        assert "groups_omitted_policy" in results
        assert len(results["samples"]) == 210

        report_md = (rdir / "report.md").read_text(encoding="utf-8")

        # Single-run recomputation yields exact 112 / 42 / 56 band counts, and regenerated Markdown matches guards.
        single = width_band_report.build_width_band_report(
            [f"{run_name}={rdir}"],
            subvideo_manifest_path=SUBVIDEO_MANIFEST,
        )
        bands = single["runs"][0]["source_types"]["real"]["bands"]
        assert (bands["w_le_200"]["clips"], bands["w_200_400"]["clips"], bands["w_gt_400"]["clips"]) == (112, 42, 56)

        rendered_md = width_band_report.render_markdown(single)
        for source_label, md in (("archived", report_md), ("rendered", rendered_md)):
            assert "five-label-score/3" not in md, (
                f"{run_name} ({source_label}) must not publish raw pooled score.py report"
            )
            assert "/210" not in md, f"{run_name} ({source_label}) must not contain pooled /210 ratios"
            assert "w_le_200" in md and "w_200_400" in md and "w_gt_400" in md
            assert f"{run_name}/snapshot_identity.json" in md, (
                f"{run_name} ({source_label}) must link snapshot_identity.json"
            )
            if "video" in run_name:
                assert "video_total_pixels=[4096,25165824]" in md, (
                    f"{run_name} ({source_label}) must render video_total_pixels budget"
                )
                assert "cap_pixels_per_frame=false" in md, (
                    f"{run_name} ({source_label}) must render cap_pixels_per_frame=false"
                )
                assert "max_pixels=null/未记录" not in md, (
                    f"{run_name} ({source_label}) must not fall back to max_pixels=null/未记录"
                )

    # Paired Qwen video-channel report matches archived JSON verbatim (incl. results_sha256 & all deltas).
    qwen_recomputed = width_band_report.build_width_band_report(
        [
            f"images_8f={RUNS_DIR / '20261126-qwen3-vl-8b-vllm-dev-v1'}",
            f"video_8f={RUNS_DIR / '20261127-qwen3-vl-8b-vllm-video8f-dev-v1'}",
            f"video_16f={RUNS_DIR / '20261127-qwen3-vl-8b-vllm-video16f-dev-v1'}",
        ],
        subvideo_manifest_path=SUBVIDEO_MANIFEST,
        compare_pairs=["images_8f:video_8f", "images_8f:video_16f", "video_8f:video_16f"],
        require_paired=True,
    )
    qwen_archived = json.loads((RUNS_DIR / "qwen3-vl-video-channel-comparison.json").read_text(encoding="utf-8"))
    assert qwen_recomputed["comparisons"] == qwen_archived["comparisons"]
    for rec_run, arc_run in zip(qwen_recomputed["runs"], qwen_archived["runs"]):
        assert rec_run["provenance"]["artifacts"]["results_sha256"] == arc_run["provenance"]["artifacts"]["results_sha256"]

    # Paired MiniCPM Run A/B report matches archived JSON verbatim.
    minicpm_recomputed = width_band_report.build_width_band_report(
        [
            f"minicpm_vllm_runB={RUNS_DIR / '20261207-minicpm-v45-vllm-runb-noimage-dev-v1'}",
            f"minicpm_vllm_runA={RUNS_DIR / '20261125-minicpm-v45-vllm-dev-v1'}",
        ],
        subvideo_manifest_path=SUBVIDEO_MANIFEST,
        compare_pairs=["minicpm_vllm_runB:minicpm_vllm_runA"],
        require_paired=True,
    )
    minicpm_archived = json.loads((RUNS_DIR / "minicpm-v45-paired-ab-comparison.json").read_text(encoding="utf-8"))
    assert minicpm_recomputed["comparisons"] == minicpm_archived["comparisons"]
    for rec_run, arc_run in zip(minicpm_recomputed["runs"], minicpm_archived["runs"]):
        assert rec_run["provenance"]["artifacts"]["results_sha256"] == arc_run["provenance"]["artifacts"]["results_sha256"]


def test_newly_archived_snapshot_identities_match_run_id_and_effective_processor():
    """Guard snapshot_identity.json consistency with run_meta.json / predictions.jsonl.meta.json on newly added archives."""
    qwen_base_snap = json.loads((QWEN_RUN_A / "snapshot_identity.json").read_text(encoding="utf-8"))

    # 1. Qwen native <video> 8f & 16f
    for run_name, expected_frames in (
        ("20261127-qwen3-vl-8b-vllm-video8f-dev-v1", 8),
        ("20261127-qwen3-vl-8b-vllm-video16f-dev-v1", 16),
    ):
        rdir = RUNS_DIR / run_name
        snap = json.loads((rdir / "snapshot_identity.json").read_text(encoding="utf-8"))
        run_meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        pred_meta = json.loads((rdir / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))

        assert snap["run_id"] == run_name == run_meta["run_id"] == pred_meta["run_id"]
        assert snap["weight_snapshot_source_run_id"] == QWEN_RUN_A.name
        assert snap["file_sha256"] == qwen_base_snap["file_sha256"]
        assert snap["weight_shards"] == qwen_base_snap["weight_shards"]

        rvp = snap["resolved_visual_processor"]
        evp = run_meta["effective_video_processor"]
        assert rvp["active_channel"] == "video"
        assert rvp["video_processor_type"] == evp["processor_class"] == "Qwen3VLVideoProcessor"
        assert "image_processor_type" not in rvp
        for key in (
            "size_shortest_edge_total_pixels",
            "size_longest_edge_total_pixels",
            "patch_size",
            "merge_size",
            "temporal_patch_size",
            "do_sample_frames",
            "cap_pixels_per_frame",
            "fps",
            "num_frames",
        ):
            assert rvp[key] == evp[key], f"{run_name}: snapshot vs run_meta mismatch on {key}"
        assert rvp["num_frames"] == expected_frames

    # 2. Qwen 5-mode temporal probe
    tp_dir = RUNS_DIR / "20261207-qwen3-vl-8b-vllm-temporal-probe-dev-v1"
    tp_snap = json.loads((tp_dir / "snapshot_identity.json").read_text(encoding="utf-8"))
    tp_meta = json.loads((tp_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert tp_snap["run_id"] == tp_dir.name == tp_meta["run_id"]
    assert tp_snap["weight_snapshot_source_run_id"] == QWEN_RUN_A.name
    assert tp_snap["file_sha256"] == qwen_base_snap["file_sha256"]
    assert tp_snap["weight_shards"] == qwen_base_snap["weight_shards"]
    assert tp_snap["resolved_visual_processor"]["active_channel"] == "image"
    assert tp_snap["resolved_visual_processor"]["mm_processor_kwargs_override"] == {"max_pixels": tp_meta["max_pixels"]}
    assert tp_snap["resolved_visual_processor"]["vllm_trust_request_mm_kwargs"] is True
    for mode in tp_meta["probe_modes"]:
        mode_meta = json.loads((tp_dir / mode / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))
        assert tp_snap["probe_mode_run_ids"][mode] == mode_meta["run_id"]

    # 3. MiniCPM-V-4.5 (tf, vllm, and 20261207 paired Run B)
    minicpm_snaps = {}
    for run_name in (
        "20261125-minicpm-v45-tf-dev-v1",
        "20261125-minicpm-v45-vllm-dev-v1",
        "20261207-minicpm-v45-vllm-runb-noimage-dev-v1",
    ):
        rdir = RUNS_DIR / run_name
        snap = json.loads((rdir / "snapshot_identity.json").read_text(encoding="utf-8"))
        pred_meta = json.loads((rdir / "predictions.jsonl.meta.json").read_text(encoding="utf-8"))
        assert snap["run_id"] == run_name == pred_meta["run_id"]
        minicpm_snaps[run_name] = snap

    tf_snap = minicpm_snaps["20261125-minicpm-v45-tf-dev-v1"]
    vllm_snap = minicpm_snaps["20261125-minicpm-v45-vllm-dev-v1"]
    runb_snap = minicpm_snaps["20261207-minicpm-v45-vllm-runb-noimage-dev-v1"]
    assert tf_snap["file_sha256"] == vllm_snap["file_sha256"] == runb_snap["file_sha256"]
    assert tf_snap["weight_shards"] == vllm_snap["weight_shards"] == runb_snap["weight_shards"]
    tf_rvp = tf_snap["resolved_visual_processor"]
    assert tf_rvp["effective_max_slice_nums"] == 1
    assert tf_rvp["default_use_image_id"] is True
    assert tf_rvp["effective_use_image_id"] is False
    assert tf_rvp["use_image_id"] is False
    assert tf_rvp["mm_processor_kwargs_override"] == {"max_slice_nums": 1, "use_image_id": False}

    # Verify every historical request in MiniCPM tf predictions.jsonl.meta.json agrees with snapshot effective overrides.
    tf_pred_meta = json.loads(
        (RUNS_DIR / "20261125-minicpm-v45-tf-dev-v1/predictions.jsonl.meta.json").read_text(encoding="utf-8")
    )
    assert tf_pred_meta["backend_identity"]["max_slice_nums"] == tf_rvp["effective_max_slice_nums"]
    for fname, sha in tf_snap["file_sha256"].items():
        assert tf_pred_meta["backend_identity"]["verified_snapshot_sha256"][fname] == sha
    assert len(tf_pred_meta["requests"]) == 210
    for req in tf_pred_meta["requests"]:
        extra = req["extra_meta"]
        assert extra["max_slice_nums"] == tf_rvp["effective_max_slice_nums"]
        assert extra["use_image_id"] is tf_rvp["use_image_id"] is tf_rvp["effective_use_image_id"]

    assert vllm_snap["resolved_visual_processor"]["effective_max_slice_nums"] == 9
    runb_meta = json.loads(
        (RUNS_DIR / "20261207-minicpm-v45-vllm-runb-noimage-dev-v1/run_meta.json").read_text(encoding="utf-8")
    )
    assert runb_snap["run_id"] == runb_meta["run_id"]
    assert runb_snap["paired_with_run_id"] == runb_meta["paired_with_run_id"]
    assert runb_snap["modality"] == runb_meta["modality"] == "text_only"
    assert runb_snap["no_image"] is True
    assert runb_snap["resolved_visual_processor"]["visual_inputs_sent"] is False


_CLAUSE_SPLIT_RE = re.compile(r"[。；;！？\n]+")
_BULLET_BAND_HEADER_RE = re.compile(
    r"^\s*[-*]\s*(?:\*\*)?`?(?:w_le_200|w_200_400|w_gt_400)`?(?:\*\*)?[^。；;！？\n：:]*[：:]"
)
_BAND_CROSSREF_RE = re.compile(
    r"(?:(?:三画幅档|三档|逐档)(?:各自)?(?:明细|比例|结果|表)?\s*(?:详见|参见|见)"
    r"|(?:详见|参见|见)\s*(?:§[\d.]+)?[^，,。；;！？\n]*?(?:三画幅档|三档|逐档))"
)
_BAND_SCOPE_RE = re.compile(r"(?:w_le_200|w_200_400|w_gt_400|三画幅档|三档)")
_POOLED_SCOPE_RE = re.compile(r"(?:全体|全部|全量)\s*210\s*条?|跨画?幅?档")
_STATUS_RATIO_RE = re.compile(r"(\d+/210\b|\b\d+(?:\.\d+)?%)")
_PROSE_POOLED_RATIO_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?%\s*(?:诚实输出\s*)?`?无法判断`?"
    r"|`?unc(?:=|\s+)\d+(?:\.\d+)?%`?"
    r"|\b\d+(?:\.\d+)?%\s*`?unc`?"
    r"|(?:全体|全部|全量)\s*210\s*条[^。；;！？\n]*?\b\d+(?:\.\d+)?%)"
)


def _find_unscoped_ratio_violations(
    text: str,
    *,
    ratio_re: re.Pattern[str],
    allow_format_validity: bool = False,
) -> list[str]:
    """Return clauses where a label ratio is not bound to a preceding width-band scope."""
    violations: list[str] = []
    for raw_line in text.splitlines():
        line_band_scoped = bool(_BULLET_BAND_HEADER_RE.match(raw_line))
        for clause in _CLAUSE_SPLIT_RE.split(raw_line):
            if not clause.strip():
                continue
            for match in ratio_re.finditer(clause):
                ratio_txt = match.group(0)
                if allow_format_validity and "格式" in clause and "无法判断" not in clause and "unc" not in clause.lower():
                    continue
                if "/210" in ratio_txt or _POOLED_SCOPE_RE.search(ratio_txt):
                    violations.append(f"{ratio_txt!r} in {clause.strip()!r}")
                    continue
                prefix = _BAND_CROSSREF_RE.sub("", clause[: match.start()])
                band_matches = list(_BAND_SCOPE_RE.finditer(prefix))
                if band_matches:
                    tail_after_band = prefix[band_matches[-1].end() :]
                    if _POOLED_SCOPE_RE.search(tail_after_band):
                        violations.append(f"{ratio_txt!r} in {clause.strip()!r}")
                elif line_band_scoped:
                    if _POOLED_SCOPE_RE.search(prefix):
                        violations.append(f"{ratio_txt!r} in {clause.strip()!r}")
                else:
                    violations.append(f"{ratio_txt!r} in {clause.strip()!r}")
    return violations


def test_eval_runs_readme_omits_cross_band_label_ratios_while_keeping_format_validity():
    """Guard eval-subset.md §3: overview table & prose must bind any label ratio to a width-band scope in its clause."""
    # Self-checks for the clause-level guard (including both positive & negative boundary cases).
    assert _find_unscoped_ratio_violations(
        "已完成并归档（全体 210 条中，其余 9 项 100% `无法判断`，三档明细见 §3.1）",
        ratio_re=_STATUS_RATIO_RE,
    ), "must reject cross-band pooled status cell even when trailing '三档明细见 §3.1' is present"
    assert _find_unscoped_ratio_violations(
        "已完成并归档（三档明细见 §3.1，其余 9 项 100% `无法判断`）",
        ratio_re=_STATUS_RATIO_RE,
    ), "must not treat cross-reference '三档明细见' as width-band scope"
    assert _find_unscoped_ratio_violations(
        "`w_gt_400` 档内正常，但全体 210 条中 100% `无法判断`。",
        ratio_re=_PROSE_POOLED_RATIO_RE,
        allow_format_validity=True,
    ), "must reject clause that switches back to pooled 210 scope before ratio"
    assert _find_unscoped_ratio_violations(
        "`w_gt_400` 档内，`断裂模式` 100% `无法判断`。",
        ratio_re=_PROSE_POOLED_RATIO_RE,
        allow_format_validity=True,
    ) == [], "must accept valid single-band-scoped '无法判断' ratio in prose"
    assert _find_unscoped_ratio_violations(
        "已完成并归档（**高画幅 `w_gt_400` 领先**：`伸长` 66.07%、`五类全对` 25.00%）",
        ratio_re=_STATUS_RATIO_RE,
    ) == [], "must accept single-band-scoped percentages in status cell"

    readme_text = (RUNS_DIR / "README.md").read_text(encoding="utf-8")
    lines = readme_text.splitlines()

    # 1. Inspect §2 overview table rows: col[2] is 状态, col[3] is 格式严格合法 (allowed overall).
    sec2_start = next(i for i, ln in enumerate(lines) if ln.startswith("## 2. "))
    sec3_start = next(i for i, ln in enumerate(lines) if ln.startswith("## 3. "))
    table_rows = [
        ln for ln in lines[sec2_start:sec3_start]
        if ln.startswith("| **`")
    ]
    assert len(table_rows) == 15

    format_valid_re = re.compile(r"^[\d,]+/[\d,]+\s+\(\d+\.\d+%\)$")

    for row in table_rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        status_cell = cells[2]
        fmt_cell = cells[3]
        # Allowed overall format validity column must remain populated.
        assert format_valid_re.match(fmt_cell), f"unexpected 格式严格合法 cell: {fmt_cell!r}"
        # Status column must bind every ratio to a preceding width-band scope in its clause.
        violations = _find_unscoped_ratio_violations(status_cell, ratio_re=_STATUS_RATIO_RE)
        assert not violations, (
            f"overview status cell publishes cross-band pooled ratio without clause-level width-band scope: {violations}"
        )

    # 2. Inspect §3.2 prose (before §3.3): no unscoped cross-band pooled 无法判断/unc or 全体210条 ratios.
    sec32_start = next(i for i, ln in enumerate(lines) if ln.startswith("### 3.2 "))
    sec33_start = next(i for i, ln in enumerate(lines) if ln.startswith("### 3.3 "))
    for ln in lines[sec32_start:sec33_start]:
        violations = _find_unscoped_ratio_violations(
            ln,
            ratio_re=_PROSE_POOLED_RATIO_RE,
            allow_format_validity=True,
        )
        assert not violations, f"§3.2 prose publishes cross-band pooled label ratio: {violations}"
