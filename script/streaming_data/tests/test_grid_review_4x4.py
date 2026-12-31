"""Black-box acceptance tests for script.streaming_data.grid_review_4x4."""
from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from PIL import Image
import pytest

from script.streaming_data.grid_review_4x4 import (
    apply_decisions,
    create_app,
    main,
    classify_review_group,
    evaluate_green_bin_verdict,
    load_review_items,
    render_grid_review_4x4_html,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


class _ScriptExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_script = False
        self._current_attrs: dict[str, str | None] = {}
        self._chunks: list[str] = []
        self.scripts: list[tuple[dict[str, str | None], str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "script":
            self._in_script = True
            self._current_attrs = {k.lower(): v for k, v in attrs}
            self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self.scripts.append((self._current_attrs, "".join(self._chunks)))
            self._in_script = False
            self._current_attrs = {}
            self._chunks = []


def _write_png(path: Path, size: tuple[int, int] = (32, 24), color: tuple[int, int, int] = (40, 90, 140)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_entry(
    source_id: str = "video_9001",
    *,
    fold_0_role: str = "train",
    audit_flags: list[str] | None = None,
    source_label_override: dict | None = None,
    include_aux: bool = True,
) -> dict:
    entry = {
        "source_id": source_id,
        "fold_assignment": {"fold_0": fold_0_role, "fold_1": "train", "fold_2": "train"},
        "material_type": "金属",
        "fps": 10.0,
        "total_frames": 200,
        "duration_sec": 20.0,
        "source_state": "发生断裂",
        "fracture_frame_pre": 100,
        "fracture_frame_post": 101,
        "t_frac_pre": 10.0,
        "t_frac_post": 10.1,
        "fracture_range_lower_sec": None,
        "fracture_range_upper_sec": None,
        "authoritative_mode": "韧性断裂",
        "authoritative_site": "标距内",
        "is_composite": False,
        "has_delamination": False,
        "t_necking_start": 6.0,
        "delamination_start_sec": None,
        "necking_status": "has_necking",
        "necking_site": "标距内",
        "boundary_reviewed": True,
        "delamination_reviewed": False,
        "anomaly_reviewed": True,
        "state_unjudgeable_spans": [],
        "fracture_window_unjudgeable": False,
        "video_anomaly_spans": [],
        "video_anomaly_unknown_spans": [],
        "source_video_anomaly_unknown": False,
        "source_video_anomaly_unlocalized": False,
        "audit_flags": list(audit_flags or []),
        "unreviewed_jump_spans": [],
        "qa_status": "reviewed",
        "review_version": 2,
    }
    if include_aux:
        entry.update(
            {
                "has_unclamped": False,
                "unclamped_start_sec": None,
                "has_explosive_fracture": False,
            }
        )
    if source_label_override is not None:
        entry["source_label_override"] = source_label_override
    return entry


def _make_sample(
    source_id: str = "video_9001",
    *,
    split: str = "train",
    t_end: float = 2.0,
    last_frame_idx: int = 20,
    qa_bin: str = "train_green_bin",
    stage: str = "unfractured",
    reference: str = "anchor_0",
) -> dict:
    assert last_frame_idx >= 15
    indices = list(range(last_frame_idx - 15, last_frame_idx + 1))
    times = [round(max(0.0, t_end - 0.1 * (15 - i)), 6) for i in range(16)]
    return {
        "source_id": source_id,
        "material_type": "金属",
        "is_composite": False,
        "fold": "fold_0",
        "split": split,
        "t_end": float(t_end),
        "t_observed": times[-1],
        "frame_indices": indices,
        "frame_timestamps": times,
        "frames": [f"frames/{source_id}_{last_frame_idx:06d}/frame_{idx:06d}.png" for idx in indices],
        "targets": {
            "head_state": "未断裂",
            "head_mode": "无法判断",
            "head_site": "无法判断",
            "head_aux": [0, 0, 0, 0],
            "aux_mask": [1, 0, 1, 1],
            "is_pre_fracture_warning": False,
        },
        "authoritative_mode": "韧性断裂",
        "t_frac_post": 10.1,
        "stage": stage,
        "reference": reference,
        "recent_k": 4,
        "qa_bin": qa_bin,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _write_fixture_bundle(
    tmp_path: Path,
    *,
    entries: list[dict],
    train_rows: list[dict],
    val_rows: list[dict],
    with_schedule: bool = True,
) -> tuple[Path, Path]:
    review_dir = tmp_path / "review_dir"
    review_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = tmp_path / "timeline.json"
    timeline_path.write_text(
        json.dumps({"sources": entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if train_rows:
        _write_jsonl(review_dir / "train.jsonl", train_rows)
    if val_rows:
        _write_jsonl(review_dir / "val.jsonl", val_rows)
    if with_schedule:
        schedule = {
            "version": 2,
            "fold": 0,
            "pilot": False,
            "step": 0.5,
            "sources": [{"source_id": e["source_id"], "split": e["fold_assignment"]["fold_0"]} for e in entries],
        }
        (review_dir / "schedule.json").write_text(json.dumps(schedule), encoding="utf-8")
    for row in train_rows + val_rows:
        last_idx = row["frame_indices"][-1]
        collage = review_dir / row["qa_bin"] / f"{row['source_id']}_{last_idx:06d}.png"
        _write_png(collage)
    return review_dir, timeline_path


def test_classify_review_group_all_four_disjoint_groups_and_override_promotion() -> None:
    val_entry = _make_entry("video_val", fold_0_role="val", audit_flags=["mode_conflict_in_reviews"])
    val_sample = _make_sample("video_val", split="val", t_end=2.0, qa_bin="val_all_review")
    assert classify_review_group(val_sample, val_entry) == "val_all_review"

    hr_entry = _make_entry("video_hr", fold_0_role="train", audit_flags=[])
    hr_sample = _make_sample("video_hr", split="train", t_end=10.0, qa_bin="train_yellow_bin")
    assert classify_review_group(hr_sample, hr_entry) == "train_yellow_high_risk"

    # Stable frame with audit_flags + source_label_override MUST be promoted to train_yellow_high_risk.
    override_entry = _make_entry(
        "video_ovr",
        fold_0_role="train",
        audit_flags=["mode_conflict_in_reviews"],
        source_label_override={"original": {"authoritative_mode": "脆性断裂"}},
    )
    override_sample = _make_sample("video_ovr", split="train", t_end=2.0, qa_bin="train_yellow_bin")
    assert classify_review_group(override_sample, override_entry) == "train_yellow_high_risk"

    green_entry = _make_entry("video_grn", fold_0_role="train", audit_flags=[])
    green_sample = _make_sample("video_grn", split="train", t_end=2.0, qa_bin="train_green_bin")
    assert classify_review_group(green_sample, green_entry) == "train_green_bin"

    audit_only_entry = _make_entry("video_aud", fold_0_role="train", audit_flags=["clip_source_disagreement"])
    audit_only_sample = _make_sample("video_aud", split="train", t_end=2.0, qa_bin="train_yellow_bin")
    assert classify_review_group(audit_only_sample, audit_only_entry) == "train_yellow_audit_only"


@pytest.mark.parametrize(
    ("total_n", "reviewed_n", "error_count"),
    [
        (True, 0, 0),
        (42, False, 0),
        (42, 0, True),
        (42.0, 0, 0),
        ("42", 0, 0),
        (42, 1.5, 0),
        (42, 0, None),
        (0, 0, 0),
        (-1, 0, 0),
        (42, -1, 0),
        (42, 43, 0),
        (42, 5, -1),
        (42, 5, 6),
    ],
)
def test_evaluate_green_bin_verdict_rejects_invalid_inputs(total_n, reviewed_n, error_count) -> None:
    with pytest.raises(ValueError):
        evaluate_green_bin_verdict(total_n, reviewed_n, error_count)


@pytest.mark.parametrize(
    ("total_n", "reviewed_n", "error_count", "expected_status"),
    [
        # Small green bin (total_n == 42 < 59)
        (42, 0, 0, "CONTINUE_FULL_AUDIT"),
        (42, 41, 0, "CONTINUE_FULL_AUDIT"),
        (42, 1, 1, "CONTINUE_FULL_AUDIT"),
        (42, 41, 1, "CONTINUE_FULL_AUDIT"),
        (42, 42, 0, "PASS_FULL_AUDIT"),
        (42, 42, 1, "REVIEW_1_ERROR_FIX_REQUIRED"),
        (42, 2, 2, "FUSE_TRIPPED_FIX_TIMELINE"),
        (42, 42, 2, "FUSE_TRIPPED_FIX_TIMELINE"),
        (42, 42, 5, "FUSE_TRIPPED_FIX_TIMELINE"),
        # Medium green bin (59 <= total_n < 118)
        (80, 0, 0, "CONTINUE_TO_59"),
        (80, 58, 0, "CONTINUE_TO_59"),
        (80, 59, 0, "PASS"),
        (80, 80, 0, "PASS"),
        (80, 1, 1, "EXPAND_TO_118"),
        (80, 59, 1, "EXPAND_TO_118"),
        (80, 79, 1, "EXPAND_TO_118"),
        (80, 80, 1, "REVIEW_1_ERROR_FIX_REQUIRED"),
        (80, 2, 2, "FUSE_TRIPPED_FIX_TIMELINE"),
        # Large green bin (total_n >= 118)
        (130, 58, 0, "CONTINUE_TO_59"),
        (130, 59, 0, "PASS"),
        (130, 118, 0, "PASS"),
        (130, 1, 1, "EXPAND_TO_118"),
        (130, 117, 1, "EXPAND_TO_118"),
        (130, 118, 1, "PASS_EXPANDED"),
        (130, 130, 1, "PASS_EXPANDED"),
        (130, 118, 2, "FUSE_TRIPPED_FIX_TIMELINE"),
    ],
)
def test_evaluate_green_bin_verdict_state_machine(
    total_n: int,
    reviewed_n: int,
    error_count: int,
    expected_status: str,
) -> None:
    result = evaluate_green_bin_verdict(total_n, reviewed_n, error_count)
    assert result["status"] == expected_status


@pytest.mark.parametrize("with_schedule", [True, False])
def test_load_review_items_pairing_relpath_and_schedule_fallback(tmp_path: Path, with_schedule: bool) -> None:
    entries = [
        _make_entry("video_9001", fold_0_role="val"),
        _make_entry("video_9002", fold_0_role="train", audit_flags=[]),
        _make_entry("video_9003", fold_0_role="train", audit_flags=["clip_source_disagreement"]),
        _make_entry(
            "video_9004",
            fold_0_role="train",
            audit_flags=["mode_conflict_in_reviews"],
            source_label_override={"original": {"authoritative_mode": "脆性断裂"}},
        ),
    ]
    val_rows = [_make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=20, qa_bin="val_all_review")]
    train_rows = [
        _make_sample("video_9002", split="train", t_end=10.0, last_frame_idx=100, qa_bin="train_yellow_bin"),
        _make_sample("video_9002", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin"),
        _make_sample("video_9003", split="train", t_end=2.0, last_frame_idx=25, qa_bin="train_yellow_bin"),
        _make_sample("video_9004", split="train", t_end=2.0, last_frame_idx=30, qa_bin="train_yellow_bin"),
    ]
    review_dir, timeline_path = _write_fixture_bundle(
        tmp_path,
        entries=entries,
        train_rows=train_rows,
        val_rows=val_rows,
        with_schedule=with_schedule,
    )
    outside_output = tmp_path / "nested" / "out" / "grid_review_4x4.html"
    payload = load_review_items(review_dir, timeline_path, output_path=outside_output)
    items = payload["items"]
    assert len(items) == 5

    groups_by_key = {(item["source_id"], item["last_frame_idx"]): item["group"] for item in items}
    assert groups_by_key == {
        ("video_9001", 20): "val_all_review",
        ("video_9002", 100): "train_yellow_high_risk",
        ("video_9002", 20): "train_green_bin",
        ("video_9003", 25): "train_yellow_audit_only",
        ("video_9004", 30): "train_yellow_high_risk",
    }

    for item in items:
        img_src = item["img_src"]
        assert "\\" not in img_src
        assert not Path(img_src).is_absolute()
        resolved = (outside_output.parent / img_src).resolve()
        assert resolved.is_file()
        assert resolved.stat().st_size > 0
        expected_name = f"{item['source_id']}_{item['last_frame_idx']:06d}.png"
        assert resolved.name == expected_name


def test_load_review_items_fails_on_missing_or_zero_byte_collage(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="train")
    row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=[row], val_rows=[])
    collage = review_dir / "train_green_bin" / "video_9001_000020.png"

    collage.write_bytes(b"")
    with pytest.raises((ValueError, OSError)):
        load_review_items(review_dir, timeline_path)

    collage.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        load_review_items(review_dir, timeline_path)

    empty_dir = tmp_path / "empty_jsonl"
    empty_dir.mkdir()
    timeline_path2 = tmp_path / "timeline_empty.json"
    timeline_path2.write_text(json.dumps({"sources": [entry]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_review_items(empty_dir, timeline_path2)
    (empty_dir / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_review_items(empty_dir, timeline_path2)


def test_load_review_items_fails_on_duplicate_key_stray_png_and_qa_bin_mismatch(tmp_path: Path) -> None:
    # 1. Duplicate (source_id, last_frame_idx)
    dup_dir = tmp_path / "dup"
    entry = _make_entry("video_9001", fold_0_role="train")
    row1 = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    row2 = _make_sample("video_9001", split="train", t_end=2.1, last_frame_idx=20, qa_bin="train_green_bin")
    review_dir, timeline_path = _write_fixture_bundle(
        dup_dir, entries=[entry], train_rows=[row1, row2], val_rows=[]
    )
    with pytest.raises(ValueError):
        load_review_items(review_dir, timeline_path)

    # 2. Stray PNG without matching JSONL row
    stray_dir = tmp_path / "stray"
    review_dir2, timeline_path2 = _write_fixture_bundle(
        stray_dir, entries=[entry], train_rows=[row1], val_rows=[]
    )
    _write_png(review_dir2 / "train_yellow_bin" / "video_9001_000099.png")
    with pytest.raises(ValueError):
        load_review_items(review_dir2, timeline_path2)

    # 3. qa_bin mismatch with classify_sample_bin
    mismatch_dir = tmp_path / "mismatch"
    bad_row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_yellow_bin")
    review_dir3, timeline_path3 = _write_fixture_bundle(
        mismatch_dir, entries=[entry], train_rows=[bad_row], val_rows=[]
    )
    with pytest.raises(ValueError):
        load_review_items(review_dir3, timeline_path3)


def test_load_review_items_backfills_aux_fields_with_and_without_base_sources(tmp_path: Path) -> None:
    # With explicit base_sources
    dir_with_base = tmp_path / "with_base"
    entry_no_aux = _make_entry("video_9001", fold_0_role="train", include_aux=False)
    row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    review_dir, timeline_path = _write_fixture_bundle(
        dir_with_base, entries=[entry_no_aux], train_rows=[row], val_rows=[]
    )
    base_sources = {
        "video_9001": {
            "source_id": "video_9001",
            "has_unclamped": False,
            "unclamped_start_sec": None,
            "has_explosive_fracture": False,
        }
    }
    payload = load_review_items(review_dir, timeline_path, base_sources=base_sources)
    assert len(payload["items"]) == 1

    # Without base_sources: falls back to init_timeline.build_timeline() for real source video_0003 (fold_0 train)
    dir_no_base = tmp_path / "no_base"
    real_entry_no_aux = _make_entry("video_0003", fold_0_role="train", include_aux=False)
    real_row = _make_sample("video_0003", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    review_dir2, timeline_path2 = _write_fixture_bundle(
        dir_no_base, entries=[real_entry_no_aux], train_rows=[real_row], val_rows=[]
    )
    payload2 = load_review_items(review_dir2, timeline_path2)
    assert len(payload2["items"]) == 1


def test_render_grid_review_4x4_html_offline_escaping_and_node_verdict(tmp_path: Path) -> None:
    entries = [
        _make_entry("video_9001", fold_0_role="val"),
        _make_entry("video_9002", fold_0_role="train", audit_flags=["</script><script>alert('xss')</script>&"]),
        _make_entry("video_9003", fold_0_role="train", audit_flags=[]),
    ]
    val_rows = [_make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=20, qa_bin="val_all_review")]
    train_rows = [
        _make_sample(
            "video_9002",
            split="train",
            t_end=2.0,
            last_frame_idx=25,
            qa_bin="train_yellow_bin",
            reference="</script><img src=x onerror=alert(1)>&",
        ),
        _make_sample("video_9003", split="train", t_end=2.0, last_frame_idx=30, qa_bin="train_green_bin"),
    ]
    review_dir, timeline_path = _write_fixture_bundle(
        tmp_path, entries=entries, train_rows=train_rows, val_rows=val_rows
    )
    payload = load_review_items(review_dir, timeline_path)
    html = render_grid_review_4x4_html(payload)

    lower_html = html.lower()
    assert "<script src" not in lower_html
    assert '<link rel="stylesheet"' not in lower_html
    assert "@import" not in lower_html
    assert "http://" not in lower_html
    assert "https://" not in lower_html
    assert "fetch(" not in html
    assert "XMLHttpRequest" not in html

    assert "\\u003c/script\\u003e" in html
    assert "\\u0026" in html
    assert "localStorage" in html
    assert "audit-report.json" in html
    assert "tensile-blind-review-report/1" in html
    assert "textContent" in html

    parser = _ScriptExtractor()
    parser.feed(html)
    assert lower_html.count("<script") == len(parser.scripts)
    assert lower_html.count("</script>") == len(parser.scripts)
    json_scripts = [body for attrs, body in parser.scripts if (attrs.get("type") or "").lower() == "application/json"]
    js_scripts = [body for attrs, body in parser.scripts if (attrs.get("type") or "").lower() != "application/json"]
    assert js_scripts, "expected inline JavaScript in grid_review_4x4.html"
    for body in json_scripts:
        assert "</script>" not in body.lower()

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    combined_js = "\n;\n".join(js_scripts)
    js_file = tmp_path / "extracted.js"
    js_file.write_text(combined_js, encoding="utf-8")
    syntax = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"node --check failed:\n{syntax.stderr}"

    # Verify evaluateGreenBinVerdict function exists and handles total_n=42 (0/1/2 errors)
    assert re.search(r"\bfunction\s+evaluateGreenBinVerdict\b|\bconst\s+evaluateGreenBinVerdict\b", combined_js)
    probe_code = f"""
const vm = require('vm');
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(js_file))}, 'utf8');
function extractFn(code, name) {{
  const m = new RegExp(`(?:function\\\\s+${{name}}\\\\s*\\\\(|(?:const|let|var)\\\\s+${{name}}\\\\s*=)`).exec(code);
  if (!m) return null;
  let i = code.indexOf('{{', m.index);
  if (i === -1) return null;
  let depth = 0, quote = null, esc = false;
  for (; i < code.length; i++) {{
    const ch = code[i];
    if (esc) {{ esc = false; continue; }}
    if (quote) {{
      if (ch === '\\\\') esc = true;
      else if (ch === quote) quote = null;
      continue;
    }}
    if (ch === '"' || ch === "'" || ch === '`') {{ quote = ch; continue; }}
    if (ch === '{{') depth++;
    else if (ch === '}}') {{
      depth--;
      if (depth === 0) return code.slice(m.index, i + 1);
    }}
  }}
  return null;
}}
const fnSrc = extractFn(src, 'evaluateGreenBinVerdict');
const calls = [], timers = new Map();
let timerId = 0;
const sandbox = {{
  addEventListener: () => {{}},
  setTimeout: (fn, delay) => {{ timers.set(++timerId, {{fn, delay}}); return timerId; }},
  clearTimeout: id => timers.delete(id),
  fetch: async (path, options) => {{
    calls.push([path, options.method, options.body && JSON.parse(options.body)]);
    return {{ok:true, json:async () => ({{synced:1, decisions:{{}}}})}};
  }},
  window: {{}},
  document: {{
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {{}},
  }},
  localStorage: {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }},
  console,
}};
if (fnSrc) {{
  vm.runInNewContext(fnSrc + '; this.__fn = evaluateGreenBinVerdict;', sandbox);
}} else {{
  vm.runInNewContext(src, sandbox);
  sandbox.__fn = sandbox.evaluateGreenBinVerdict || sandbox.window.evaluateGreenBinVerdict;
}}
const fn = sandbox.__fn;
if (typeof fn !== 'function') throw new Error('evaluateGreenBinVerdict not exported/extractable');
const cases = [
  [42, 41, 0, 'CONTINUE_FULL_AUDIT'],
  [42, 42, 0, 'PASS_FULL_AUDIT'],
  [42, 42, 1, 'REVIEW_1_ERROR_FIX_REQUIRED'],
  [42, 2, 2, 'FUSE_TRIPPED_FIX_TIMELINE'],
  [42, 42, 2, 'FUSE_TRIPPED_FIX_TIMELINE'],
  [59, 59, 0, 'PASS'],
  [118, 118, 1, 'PASS_EXPANDED'],
];
for (const [t, r, e, expected] of cases) {{
  const out = fn(t, r, e);
  const status = typeof out === 'string' ? out : (out && out.status);
  if (status !== expected) {{
    throw new Error(`mismatch for (${{t}},${{r}},${{e}}): got ${{JSON.stringify(out)}}, expected ${{expected}}`);
  }}
}}
console.log('OK');
"""
    eval_res = subprocess.run([node, "-e", probe_code], capture_output=True, text=True, check=False)
    assert eval_res.returncode == 0, f"JS verdict execution failed:\n{eval_res.stdout}\n{eval_res.stderr}"
    assert eval_res.stdout.strip() == "OK"


def test_cli_writes_html_and_rejects_protected_data_dir(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="train", audit_flags=[])
    row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=[row], val_rows=[])

    # Default output -> <review_dir>/grid_review_4x4.html
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "script.streaming_data.grid_review_4x4",
            "--review-dir",
            str(review_dir),
            "--timeline",
            str(timeline_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    default_html = review_dir / "grid_review_4x4.html"
    assert default_html.is_file() and default_html.stat().st_size > 0

    # Custom output outside review_dir keeps relative image path valid
    custom_html = tmp_path / "export" / "custom_review.html"
    ok2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "script.streaming_data.grid_review_4x4",
            "--review-dir",
            str(review_dir),
            "--timeline",
            str(timeline_path),
            "--output",
            str(custom_html),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok2.returncode == 0, ok2.stderr
    assert custom_html.is_file()
    assert "../review_dir/train_green_bin/video_9001_000020.png" in custom_html.read_text(encoding="utf-8")

    # Protected data/ path MUST be rejected before any write
    forbidden = REPO_ROOT / "data" / "tmp_forbidden_grid_review_4x4.html"
    assert not forbidden.exists()
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "script.streaming_data.grid_review_4x4",
            "--review-dir",
            str(review_dir),
            "--timeline",
            str(timeline_path),
            "--output",
            str(forbidden),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert not forbidden.exists()


def test_load_review_items_rejects_corrupt_or_truncated_png(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="train")
    row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=[row], val_rows=[])
    collage = review_dir / "train_green_bin" / "video_9001_000020.png"

    collage.write_bytes(b"NOT_A_PNG_CORRUPT_DATA_1234567890")
    with pytest.raises((ValueError, OSError)):
        load_review_items(review_dir, timeline_path)

    collage.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR_TRUNCATED")
    with pytest.raises((ValueError, OSError)):
        load_review_items(review_dir, timeline_path)


def test_unreviewed_filter_mark_pass_does_not_skip_next_item(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="val")
    val_rows = [
        _make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=20, qa_bin="val_all_review"),
        _make_sample("video_9001", split="val", t_end=2.5, last_frame_idx=21, qa_bin="val_all_review"),
        _make_sample("video_9001", split="val", t_end=3.0, last_frame_idx=22, qa_bin="val_all_review"),
    ]
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=[], val_rows=val_rows)
    html = render_grid_review_4x4_html(load_review_items(review_dir, timeline_path))

    _run_viewer_js_harness(
        tmp_path, html, """
setFilter('unreviewed');
for (const [frame, count] of [[20, 3], [21, 2], [22, 1]]) {
  assertFrame(frame);
  assert.equal(elements.get('navPosition').textContent, '1 / ' + count);
  sendKey('1');
}
assert.equal(elements.get('navPosition').textContent, '0 / 0');
assert.ok(elements.get('answerPanel').hidden && elements.get('btnPass').disabled);
assert.equal(exportNow().summary.pass, 3);
""",
    )


def _run_viewer_js_harness(
    tmp_path: Path, html: str, test_script: str, *, saved: dict | None = None
) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    parser = _ScriptExtractor()
    parser.feed(html)
    js_scripts = [body for attrs, body in parser.scripts if (attrs.get("type") or "").lower() != "application/json"]
    tmp_path.mkdir(parents=True, exist_ok=True)
    js_file = tmp_path / "viewer_harness.js"
    js_file.write_text("\n;\n".join(js_scripts), encoding="utf-8")
    ids = sorted(set(re.findall(r'\bid="([^"]+)"', html)))
    harness = f"""
const fs = require('fs');
const vm = require('vm');
const jsCode = fs.readFileSync({json.dumps(str(js_file))}, 'utf8');
const ids = {json.dumps(ids)};
const assert = require('node:assert/strict');
const elements = new Map();
let autoLoad = true;
let activeEl = null;
const docListeners = new Map();
const exportedReports = [];
class El {{
  constructor(tag, id) {{
    this.tagName = tag; this.id = id; this.hidden = false; this.disabled = false;
    this.className = ''; this.value = ''; this._text = ''; this.children = [];
    this.attrs = new Map(); this.listeners = new Map(); this.src = ''; this.alt = '';
    this.href = ''; this.download = '';
  }}
  set src(url) {{
    this._src = url;
    if (autoLoad && url && this.tagName === 'IMG') this.onload();
  }}
  get src() {{ return this._src; }}
  get textContent() {{ return this.children.length ? this._text + this.children.map(c => c.textContent).join('') : this._text; }}
  set textContent(v) {{ this._text = String(v); this.children = []; }}
  appendChild(c) {{ this.children.push(c); return c; }}
  removeChild(c) {{ const idx = this.children.indexOf(c); if (idx >= 0) this.children.splice(idx, 1); return c; }}
  setAttribute(k, v) {{ this.attrs.set(k, String(v)); if (k === 'src') this.src = String(v); }}
  getAttribute(k) {{ return k === 'src' && this.src ? this.src : (this.attrs.get(k) ?? null); }}
  removeAttribute(k) {{ this.attrs.delete(k); if (k === 'src') this.src = ''; }}
  addEventListener(t, fn) {{ if (!this.listeners.has(t)) this.listeners.set(t, []); this.listeners.get(t).push(fn); }}
  dispatchEvent(ev) {{ ev.target = ev.target || this; for (const fn of (this.listeners.get(ev.type) || [])) fn(ev); }}
  click() {{
    if (this.tagName === 'A' && this.download === 'audit-report.json' && this.href && blobs.has(this.href)) {{
      exportedReports.push(JSON.parse(blobs.get(this.href)));
    }}
    this.dispatchEvent({{ type: 'click' }});
  }}
  focus() {{ activeEl = this; }}
  blur() {{ if (activeEl === this) activeEl = null; }}
}}
const blobs = new Map();
let blobSeq = 0;
for (const id of ids) {{
  const tag = id === 'filterSelect' ? 'SELECT' : id === 'noteInput' ? 'TEXTAREA' : 'DIV';
  const el = new El(tag, id);
  if (id === 'filterSelect') el.value = 'all';
  elements.set(id, el);
}}
const store = new Map();
const saved = {json.dumps(saved)};
if (saved) store.set('tensile-blind-review/v1:' + saved.fingerprint, JSON.stringify(saved));
const calls = [], timers = new Map();
let timerId = 0;
const sandbox = {{
  addEventListener: () => {{}},
  setTimeout: (fn, delay) => {{ timers.set(++timerId, {{fn, delay}}); return timerId; }},
  clearTimeout: id => timers.delete(id),
  fetch: async (path, options) => {{
    calls.push([path, options.method, options.body && JSON.parse(options.body)]);
    return {{ok:true, json:async () => ({{synced:1, decisions:{{}}}})}};
  }},
  window: null,
  document: {{
    body: new El('BODY', 'body'),
    get activeElement() {{ return activeEl; }},
    getElementById: (id) => elements.get(id),
    createElement: (tag) => new El(tag.toUpperCase(), null),
    addEventListener: (t, fn) => {{ if (!docListeners.has(t)) docListeners.set(t, []); docListeners.get(t).push(fn); }},
  }},
  localStorage: {{
    getItem: (k) => store.get(k) ?? null,
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  }},
  Blob: class {{ constructor(parts) {{ this._text = parts.join(''); }} }},
  URL: {{
    createObjectURL: (blob) => {{ const u = 'blob:' + (++blobSeq); blobs.set(u, blob._text); return u; }},
    revokeObjectURL: (u) => {{ blobs.delete(u); }},
  }},
  console, Date, Number, String, Boolean, Array, Object, Map, Set, Math, JSON, Error,
}};
sandbox.window = sandbox;
vm.runInNewContext(jsCode, sandbox);

function selected(el) {{
  return el.children.find(b=>b.getAttribute('aria-pressed') === 'true').textContent;
}}
function assertFrame(frame) {{
  assert.ok(elements.get('sampleInfo').textContent.includes('末帧 #' + frame));
}}
function sendKey(key, repeat = false, altKey = false) {{
  const code = key === ' ' ? 'Space' : (key >= '0' && key <= '9' ? 'Digit' + key : key);
  for (const fn of (docListeners.get('keydown') || [])) {{
    fn({{ type: 'keydown', key, code, repeat, ctrlKey: false, metaKey: false, altKey, preventDefault() {{}} }});
  }}
}}
function setFilter(mode) {{
  const sel = elements.get('filterSelect');
  sel.value = mode;
  sel.dispatchEvent({{ type: 'change', target: sel }});
}}
function typeNote(text) {{
  const noteEl = elements.get('noteInput');
  noteEl.value = text;
  noteEl.dispatchEvent({{ type: 'input', target: noteEl }});
}}
function exportNow() {{
  elements.get('btnExport').click();
  return exportedReports[exportedReports.length - 1];
}}
{test_script}
"""
    res = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"JS harness failed:\n{res.stdout}\n{res.stderr}"
    return res.stdout


def test_filter_mark_error_pins_note_and_exports_cleanly(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="val")
    rows_two = [
        _make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=20, qa_bin="val_all_review"),
        _make_sample("video_9001", split="val", t_end=2.5, last_frame_idx=21, qa_bin="val_all_review"),
    ]
    r1, t1 = _write_fixture_bundle(tmp_path / "two", entries=[entry], train_rows=[], val_rows=rows_two)
    html_two = render_grid_review_4x4_html(load_review_items(r1, t1))

    # 1a. unreviewed mode with [A, B]: mark A error ('2'), type note, export
    _run_viewer_js_harness(
        tmp_path / "two_unrev",
        html_two,
        """
setFilter('unreviewed');
sendKey('2', false);
if (elements.get('noteInput').disabled) throw new Error('noteInput disabled after markError');
if (activeEl !== elements.get('noteInput')) throw new Error('noteInput not focused after markError');
typeNote('A 错误');
const report = exportNow();
if (report.errors.length !== 1 || report.errors[0].key !== 'video_9001:20' || report.errors[0].note !== 'A 错误') {
  throw new Error('unexpected errors: ' + JSON.stringify(report.errors));
}
if (!report.decisions['video_9001:20'] || report.decisions['video_9001:20'].note !== 'A 错误') {
  throw new Error('missing A note in decisions');
}
if ('video_9001:21' in report.decisions) {
  throw new Error('B should not have decision/note');
}
""",
    )

    # 1b. pass mode with [A, B]: both marked pass, filter 'pass', mark A error ('2'), type note, export
    _run_viewer_js_harness(
        tmp_path / "two_pass",
        html_two,
        """
sendKey('1', false);
sendKey('1', false);
setFilter('pass');
sendKey('w', false);
sendKey('2', false);
if (elements.get('noteInput').disabled) throw new Error('noteInput disabled in pass filter');
typeNote('A 错误');
const report = exportNow();
if (report.errors.length !== 1 || report.errors[0].key !== 'video_9001:20' || report.errors[0].note !== 'A 错误') {
  throw new Error('unexpected pass-filter errors: ' + JSON.stringify(report.errors));
}
if (report.decisions['video_9001:20'].note !== 'A 错误' || report.decisions['video_9001:20'].decision !== 'error') {
  throw new Error('A decision/note mismatch');
}
if (report.decisions['video_9001:21'].decision !== 'pass' || report.decisions['video_9001:21'].note !== '') {
  throw new Error('B should remain pass with empty note');
}
""",
    )

    # 1c. unreviewed mode with only 1 item [A] remaining: mark A error ('2') -> #noteInput stays enabled
    r_one, t_one = _write_fixture_bundle(tmp_path / "one", entries=[entry], train_rows=[], val_rows=[rows_two[0]])
    html_one = render_grid_review_4x4_html(load_review_items(r_one, t_one))
    _run_viewer_js_harness(
        tmp_path / "one_unrev",
        html_one,
        """
setFilter('unreviewed');
sendKey('2', false);
if (elements.get('noteInput').disabled) throw new Error('noteInput disabled on last unreviewed item');
typeNote('唯一未审错误');
const report = exportNow();
if (report.errors.length !== 1 || report.errors[0].note !== '唯一未审错误') {
  throw new Error('single unreviewed item error note lost');
}
if (report.decisions['video_9001:20'].note !== '唯一未审错误') {
  throw new Error('single unreviewed item decision note lost');
}
""",
    )


@pytest.mark.parametrize("total_n", [80, 130])
def test_green_bin_seeded_shuffle_and_required_coverage(tmp_path: Path, total_n: int) -> None:
    entry = _make_entry("video_9001", fold_0_role="train", audit_flags=[])
    rows = [
        _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20 + i, qa_bin="train_green_bin")
        for i in range(total_n)
    ]
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=rows, val_rows=[])

    payload1 = load_review_items(review_dir, timeline_path)
    payload2 = load_review_items(review_dir, timeline_path)
    keys1 = [it["key"] for it in payload1["items"]]
    keys2 = [it["key"] for it in payload2["items"]]
    assert keys1 == keys2
    sequential_keys = [f"video_9001:{20 + i}" for i in range(total_n)]
    assert keys1 != sequential_keys, "green-bin items should be deterministically shuffled, not sequential"

    plan = payload1["green_sample_plan"]
    assert plan["primary_n"] == 59
    assert len(plan["primary_keys"]) == 59
    assert plan["primary_keys"] == keys1[:59]
    expected_expand = min(118, total_n)
    assert plan["expand_n"] == expected_expand
    assert len(plan["expand_keys"]) == expected_expand
    assert plan["expand_keys"] == keys1[:expected_expand]

    # Python verdict coverage checks
    assert evaluate_green_bin_verdict(total_n, 59, 0, primary_reviewed_n=58)["status"] == "CONTINUE_TO_59"
    assert evaluate_green_bin_verdict(total_n, 59, 0, primary_reviewed_n=59)["status"] == "PASS"

    if total_n >= 118:
        assert (
            evaluate_green_bin_verdict(total_n, 118, 1, primary_reviewed_n=59, expanded_reviewed_n=117)["status"]
            == "EXPAND_TO_118"
        )
        assert (
            evaluate_green_bin_verdict(total_n, 118, 1, primary_reviewed_n=59, expanded_reviewed_n=118)["status"]
            == "PASS_EXPANDED"
        )

        # End-to-end JS verdict checks on rendered 130-item viewer
        html = render_grid_review_4x4_html(payload1)
        _run_viewer_js_harness(
            tmp_path / "js_cov",
            html,
            """
// Step through items 0..59: skip item 0 via S, mark 1..59 pass (59 reviewed, primary[0] unreviewed)
sendKey('s', false);
for (let i = 1; i <= 59; i++) {
  sendKey('1', false);
}
let rep = exportNow();
if (rep.green_bin_verdict.status !== 'CONTINUE_TO_59') {
  throw new Error('Expected CONTINUE_TO_59 when primary[0] skipped, got ' + JSON.stringify(rep.green_bin_verdict));
}
assert.ok(elements.get('greenBanner').textContent.includes('必审 58/59'));
assert.ok(elements.get('greenBanner').textContent.includes('非必审不计入覆盖'));
// Now reset and mark exact primary[0..58] pass -> PASS
elements.get('btnReset').click();
elements.get('btnResetYes').click();
for (let i = 0; i < 59; i++) {
  sendKey('1', false);
}
rep = exportNow();
if (rep.green_bin_verdict.status !== 'PASS') {
  throw new Error('Expected PASS when all 59 primary reviewed, got ' + JSON.stringify(rep.green_bin_verdict));
}

// Reset, skip expand[0] (item 0), mark item 1 error and items 2..118 pass (118 reviewed, 1 error) -> EXPAND_TO_118
elements.get('btnReset').click();
elements.get('btnResetYes').click();
sendKey('s', false);
sendKey('2', false);
if (activeEl && activeEl.blur) activeEl.blur();
sendKey('s', false);
for (let i = 2; i <= 118; i++) {
  sendKey('1', false);
}
rep = exportNow();
if (rep.green_bin_verdict.status !== 'EXPAND_TO_118') {
  throw new Error('Expected EXPAND_TO_118 when expand[0] skipped, got ' + JSON.stringify(rep.green_bin_verdict));
}

assert.ok(elements.get('greenBanner').textContent.includes('扩抽 117/118'));
assert.ok(elements.get('greenBanner').textContent.includes('扩抽外不计入覆盖'));
// Reset, mark expand[0] error and expand[1..117] pass -> PASS_EXPANDED
elements.get('btnReset').click();
elements.get('btnResetYes').click();
sendKey('2', false);
if (activeEl && activeEl.blur) activeEl.blur();
sendKey('s', false);
for (let i = 1; i < 118; i++) {
  sendKey('1', false);
}
rep = exportNow();
if (rep.green_bin_verdict.status !== 'PASS_EXPANDED') {
  throw new Error('Expected PASS_EXPANDED when all 118 expand_keys reviewed with 1 error, got ' + JSON.stringify(rep.green_bin_verdict));
}
""",
        )


def test_dataset_fingerprint_is_content_sensitive(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="train", audit_flags=[])
    base_row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")

    r0, t0 = _write_fixture_bundle(tmp_path / "base", entries=[entry], train_rows=[base_row], val_rows=[])
    fp0 = load_review_items(r0, t0)["dataset_fingerprint"]
    assert load_review_items(r0, t0)["dataset_fingerprint"] == fp0

    # Mutate frame_indices & frame_timestamps while keeping last_frame_idx identical
    row_frames = json.loads(json.dumps(base_row))
    row_frames["frame_indices"][0] = 0
    row_frames["frame_timestamps"][0] = 0.0
    rf, tf = _write_fixture_bundle(tmp_path / "frames", entries=[entry], train_rows=[row_frames], val_rows=[])
    assert load_review_items(rf, tf)["dataset_fingerprint"] != fp0

    # Mutate collage PNG bytes
    rp, tp = _write_fixture_bundle(tmp_path / "png", entries=[entry], train_rows=[base_row], val_rows=[])
    _write_png(rp / "train_green_bin" / "video_9001_000020.png", color=(200, 10, 10))
    assert load_review_items(rp, tp)["dataset_fingerprint"] != fp0

    # Mutate targets
    row_targets = json.loads(json.dumps(base_row))
    row_targets["targets"]["head_state"] = "无法判断"
    rt, tt = _write_fixture_bundle(tmp_path / "targets", entries=[entry], train_rows=[row_targets], val_rows=[])
    assert load_review_items(rt, tt)["dataset_fingerprint"] != fp0


def test_schedule_json_timeline_sha256_verification(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="train", audit_flags=[])
    row = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20, qa_bin="train_green_bin")
    expected_sha = hashlib.sha256(
        (json.dumps(entry, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode("utf-8")
    ).hexdigest()

    # 1. Matching timeline_sha256 succeeds
    r_ok, t_ok = _write_fixture_bundle(tmp_path / "ok", entries=[entry], train_rows=[row], val_rows=[], with_schedule=False)
    (r_ok / "schedule.json").write_text(
        json.dumps({"version": 2, "fold": 0, "step": 0.5, "sources": [{"source_id": "video_9001", "timeline_sha256": expected_sha}]}),
        encoding="utf-8",
    )
    assert len(load_review_items(r_ok, t_ok)["items"]) == 1

    # 2. Mismatching timeline_sha256 fails closed naming source_id
    r_bad, t_bad = _write_fixture_bundle(tmp_path / "bad", entries=[entry], train_rows=[row], val_rows=[], with_schedule=False)
    (r_bad / "schedule.json").write_text(
        json.dumps({"version": 2, "fold": 0, "step": 0.5, "sources": [{"source_id": "video_9001", "timeline_sha256": "0" * 64}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="video_9001"):
        load_review_items(r_bad, t_bad)

    # 3. Missing schedule.json remains compatible
    r_none, t_none = _write_fixture_bundle(tmp_path / "none", entries=[entry], train_rows=[row], val_rows=[], with_schedule=False)
    assert len(load_review_items(r_none, t_none)["items"]) == 1

    # 4. Omitted timeline_sha256 in schedule.json source entry remains compatible
    r_omit, t_omit = _write_fixture_bundle(tmp_path / "omit", entries=[entry], train_rows=[row], val_rows=[], with_schedule=False)
    (r_omit / "schedule.json").write_text(
        json.dumps({"version": 2, "fold": 0, "step": 0.5, "sources": [{"source_id": "video_9001", "split": "train"}]}),
        encoding="utf-8",
    )
    assert len(load_review_items(r_omit, t_omit)["items"]) == 1


def test_hotkey_repeat_guard_ignores_held_keys(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="val")
    rows = [
        _make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=20, qa_bin="val_all_review"),
        _make_sample("video_9001", split="val", t_end=2.5, last_frame_idx=21, qa_bin="val_all_review"),
        _make_sample("video_9001", split="val", t_end=3.0, last_frame_idx=22, qa_bin="val_all_review"),
    ]
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=[], val_rows=rows)
    html = render_grid_review_4x4_html(load_review_items(review_dir, timeline_path))
    _run_viewer_js_harness(
        tmp_path / "repeat",
        html,
        """
sendKey('1', false);
sendKey('1', true);
sendKey('1', true);
let rep = exportNow();
if (rep.summary.pass !== 1 || rep.summary.reviewed !== 1) {
  throw new Error('repeat=true keys should be ignored, got ' + JSON.stringify(rep.summary));
}
assertFrame(21);
sendKey('1', false);
rep = exportNow();
if (rep.summary.pass !== 2 || rep.summary.reviewed !== 2) {
  throw new Error('second non-repeat press should mark pass, got ' + JSON.stringify(rep.summary));
}
if ('video_9001:22' in rep.decisions) {
  throw new Error('third item should remain unreviewed');
}
""",
    )


def test_noop_jump_unreviewed_preserves_pinned_item_and_note(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="val")
    rows_two = [
        _make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=20, qa_bin="val_all_review"),
        _make_sample("video_9001", split="val", t_end=2.5, last_frame_idx=21, qa_bin="val_all_review"),
    ]
    r_two, t_two = _write_fixture_bundle(tmp_path / "two", entries=[entry], train_rows=[], val_rows=rows_two)
    html_two = render_grid_review_4x4_html(load_review_items(r_two, t_two))

    # Case A: pass filter with A and B both passed -> mark A error, no-op jump, edit note, export, clear
    _run_viewer_js_harness(
        tmp_path / "case_a",
        html_two,
        """
sendKey('1', false);
sendKey('1', false);
setFilter('pass');
sendKey('w', false);
sendKey('2', false);
typeNote('A');
elements.get('btnJumpUnreviewed').click();
assertFrame(20);
if (elements.get('noteInput').disabled) {
  throw new Error('noteInput must stay enabled after no-op jump');
}
typeNote('A updated');
let rep = exportNow();
if (rep.errors.length !== 1 || rep.errors[0].key !== 'video_9001:20' || rep.errors[0].note !== 'A updated') {
  throw new Error('unexpected errors after no-op jump: ' + JSON.stringify(rep.errors));
}
if (rep.decisions['video_9001:20'].note !== 'A updated') {
  throw new Error('decision note lost after no-op jump');
}
if (rep.decisions['video_9001:21'].decision !== 'pass' || rep.decisions['video_9001:21'].note !== '') {
  throw new Error('B decision/note disturbed: ' + JSON.stringify(rep.decisions['video_9001:21']));
}
elements.get('btnClearDecision').click();
rep = exportNow();
if ('video_9001:20' in rep.decisions || rep.errors.length !== 0) {
  throw new Error('A should be cleared after btnClearDecision: ' + JSON.stringify(rep));
}
if (!rep.decisions['video_9001:21'] || rep.decisions['video_9001:21'].decision !== 'pass') {
  throw new Error('B should remain pass after clearing A');
}
""",
    )

    # Case B: unreviewed filter with only 1 unreviewed item A left -> mark A error, no-op jump, edit note, export
    r_one, t_one = _write_fixture_bundle(tmp_path / "one", entries=[entry], train_rows=[], val_rows=[rows_two[0]])
    html_one = render_grid_review_4x4_html(load_review_items(r_one, t_one))
    _run_viewer_js_harness(
        tmp_path / "case_b",
        html_one,
        """
setFilter('unreviewed');
sendKey('2', false);
elements.get('btnJumpUnreviewed').click();
assertFrame(20);
if (elements.get('noteInput').disabled) {
  throw new Error('noteInput disabled after no-op jump in unreviewed filter');
}
typeNote('last item note');
const rep = exportNow();
if (rep.errors.length !== 1 || rep.errors[0].note !== 'last item note') {
  throw new Error('unexpected errors in Case B: ' + JSON.stringify(rep.errors));
}
if (rep.decisions['video_9001:20'].note !== 'last item note') {
  throw new Error('unexpected decision note in Case B');
}
""",
    )


def test_80_item_green_bin_uses_total_80_denominator_and_wording(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="train", audit_flags=[])
    rows = [
        _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=20 + i, qa_bin="train_green_bin")
        for i in range(80)
    ]
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=rows, val_rows=[])
    html = render_grid_review_4x4_html(load_review_items(review_dir, timeline_path))
    _run_viewer_js_harness(
        tmp_path / "green80",
        html,
        """
sendKey('2', false);
if (activeEl && activeEl.blur) activeEl.blur();
const bannerText = elements.get('greenBanner').textContent;
if (!bannerText.includes('须全审') || !bannerText.includes('1/80')) {
  throw new Error('unexpected 80-item expansion banner: ' + bannerText);
}
if (bannerText.includes('/118')) {
  throw new Error('80-item banner must not use /118 denominator: ' + bannerText);
}
for (let i = 0; i < 59; i++) {
  sendKey('s', false);
}
for (let slot = 60; slot <= 80; slot++) {
  const navText = elements.get('navPosition').textContent;
  const expected = `${slot} / 80`;
  if (!navText.includes(expected)) {
    throw new Error(`missing ${expected} in navPosition: ${navText}`);
  }
  if (slot < 80) sendKey('s', false);
}
""",
    )


def test_custom_output_url_encodes_reserved_chars_in_img_src(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="val", audit_flags=[])
    row = _make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=30, qa_bin="val_all_review")
    special_root = tmp_path / "review#1?q%20dir"
    special_root.mkdir()
    review_dir, timeline_path = _write_fixture_bundle(special_root, entries=[entry], train_rows=[], val_rows=[row])
    custom_out = tmp_path / "export" / "custom_review.html"
    payload = load_review_items(review_dir, timeline_path, output_path=custom_out)
    img_src = payload["items"][0]["img_src"]
    assert img_src == "../review%231%3Fq%2520dir/review_dir/val_all_review/video_9001_000030.png"
    assert "#" not in img_src and "?" not in img_src


def test_mismatched_schedule_fold_or_split_rejected(tmp_path: Path) -> None:
    entry = _make_entry("video_9001", fold_0_role="val", audit_flags=[])
    entry["fold_assignment"]["fold_1"] = "train"
    row = _make_sample("video_9001", split="val", t_end=2.0, last_frame_idx=30, qa_bin="val_all_review")
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[entry], train_rows=[], val_rows=[row])
    entry_line = json.dumps(entry, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    entry_sha = hashlib.sha256(entry_line.encode("utf-8")).hexdigest()

    # Same source + same timeline_sha256, but schedule.json belongs to fold 1 -> must fail closed.
    (review_dir / "schedule.json").write_text(
        json.dumps({"version": 2, "fold": 1, "step": 0.5, "sources": [
            {"source_id": "video_9001", "split": "train", "timeline_sha256": entry_sha}
        ]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fold mismatch"):
        load_review_items(review_dir, timeline_path)

    # Same fold 0, but schedule.json disagrees on source split -> must fail closed.
    (review_dir / "schedule.json").write_text(
        json.dumps({"version": 2, "fold": 0, "step": 0.5, "sources": [
            {"source_id": "video_9001", "split": "train", "timeline_sha256": entry_sha}
        ]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split mismatch"):
        load_review_items(review_dir, timeline_path)

    # Same fold 0, but schedule.json lists a different source -> must fail closed.
    (review_dir / "schedule.json").write_text(
        json.dumps({"version": 2, "fold": 0, "step": 0.5, "sources": [
            {"source_id": "video_9999", "split": "val", "timeline_sha256": entry_sha}
        ]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not listed in schedule.json"):
        load_review_items(review_dir, timeline_path)


def test_mixed_recent_k_across_train_and_val_rejected(tmp_path: Path) -> None:
    e_tr = _make_entry("video_9001", fold_0_role="train", audit_flags=[])
    e_va = _make_entry("video_9002", fold_0_role="val", audit_flags=[])
    r_tr = _make_sample("video_9001", split="train", t_end=2.0, last_frame_idx=30, qa_bin="train_green_bin")
    r_va = _make_sample("video_9002", split="val", t_end=2.0, last_frame_idx=30, qa_bin="val_all_review")
    r_tr["recent_k"] = 4
    r_va["recent_k"] = 8
    review_dir, timeline_path = _write_fixture_bundle(tmp_path, entries=[e_tr, e_va], train_rows=[r_tr], val_rows=[r_va])
    with pytest.raises(ValueError, match="inconsistent recent_k"):
        load_review_items(review_dir, timeline_path)


def test_expected_labels_are_visible_without_reveal_and_follow_selection(tmp_path: Path) -> None:
    rows = [_make_sample(split="val", qa_bin="val_all_review", last_frame_idx=i) for i in (20, 21)]
    rows[0]["targets"].update(
        head_mode=-100, head_site=-100, is_pre_fracture_warning=None,
        head_aux=[1, 1, 0, 0], aux_mask=[1, 0, 1, 0],
    )
    rows[1]["targets"].update(head_mode="韧性断裂", head_site="标距内", is_pre_fracture_warning=True)
    d, t = _write_fixture_bundle(
        tmp_path, entries=[_make_entry(fold_0_role="val")], train_rows=[], val_rows=rows
    )
    html = render_grid_review_4x4_html(load_review_items(d, t))
    assert "btnReveal" not in html and "Space" not in html
    assert '<details' not in html and 'rawData' not in html
    _run_viewer_js_harness(
        tmp_path, html, """
const get = id => elements.get(id);
assert.equal(get('answerPanel').hidden, false);
assert.equal(selected(get('headState')), '未断裂');
assert.equal(selected(get('headMode')), '忽略损失');
assert.equal(selected(get('headSite')), '忽略损失');
assert.ok(get('warning').hidden);
assert.deepEqual(get('auxList').children.map(row => row._text + selected(row.children[0])),
                 ['视频异常是', '界面分离屏蔽', '未夹紧否', '爆炸性断裂屏蔽']);
sendKey(' ');
assert.equal(exportNow().summary.reviewed, 0);
sendKey('s');
assert.ok(!get('warning').hidden);
assert.equal(selected(get('headMode')), '韧性断裂');
assert.equal(selected(get('headSite')), '标距内');
sendKey('2');
typeNote('检查 12');
for (const key of ['1', '2', 'w', 's']) sendKey(key);
assertFrame(21);
const report = exportNow();
assert.equal(report.summary.pass, 0);
assert.equal(report.errors[0].note, '检查 12');
assert.equal(report.decisions['video_9001:21'].revealed, true);
sendKey('Escape');
sendKey('w');
assertFrame(20);
assert.ok(get('warning').hidden);
""",
    )


def test_failed_or_pending_collage_cannot_pass_even_after_rerender(tmp_path: Path) -> None:
    rows = [_make_sample(split="val", qa_bin="val_all_review", last_frame_idx=i) for i in (20, 21, 22)]
    d, t = _write_fixture_bundle(
        tmp_path, entries=[_make_entry(fold_0_role="val")], train_rows=[], val_rows=rows
    )
    _run_viewer_js_harness(
        tmp_path, render_grid_review_4x4_html(load_review_items(d, t)), """
autoLoad = false;
sendKey('s');
const pending = elements.get('viewer').children[0];
sendKey('1');
assertFrame(21);
sendKey('s');
const failed = elements.get('viewer').children[0];
failed.onerror();
pending.onload();
const msg = elements.get('imgFallback');
assert.match(msg.textContent, /拼图加载失败.*000022/);
sendKey('2');
typeNote('图片缺失');
sendKey('Escape');
elements.get('btnClearDecision').click();
setFilter('unreviewed');
assert.ok(!msg.hidden && elements.get('btnPass').disabled);
assert.match(msg.textContent, /拼图加载失败/);
sendKey('1');
elements.get('btnPass').click();
assert.equal(exportNow().summary.reviewed, 0);
assertFrame(22);
sendKey('w');
elements.get('viewer').children[0].onload();
failed.onerror();
assert.ok(msg.hidden && !elements.get('btnPass').disabled);
sendKey('1');
assert.equal(exportNow().summary.pass, 1);
assertFrame(22);
""",
    )


def test_green_banner_only_in_green_group_and_tracks_small_bin(tmp_path: Path) -> None:
    train = [_make_sample(last_frame_idx=i) for i in range(20, 62)]
    val = [_make_sample("video_9002", split="val", qa_bin="val_all_review")]
    d, t = _write_fixture_bundle(
        tmp_path, entries=[_make_entry(fold_0_role="train"), _make_entry("video_9002", fold_0_role="val")],
        train_rows=train, val_rows=val,
    )
    _run_viewer_js_harness(
        tmp_path, render_grid_review_4x4_html(load_review_items(d, t)), """
const tabs = elements.get('groupTabs').children;
const banner = elements.get('greenBanner');
assert.ok(banner.hidden);
tabs[2].click();
assert.ok(!banner.hidden);
assert.ok(banner.textContent.includes('全审 0/42'));
for (let i = 0; i < 42; i++) sendKey('1');
assert.match(banner.textContent, /全审通过/);
sendKey('2');
assert.match(banner.textContent, /1 错.*须修正/);
sendKey('Escape');
sendKey('w');
sendKey('2');
assert.match(banner.textContent, /2 错.*熔断/);
assert.equal(exportNow().green_bin_verdict.status, 'FUSE_TRIPPED_FIX_TIMELINE');
tabs[0].click();
assert.ok(banner.hidden);
assert.ok(tabs[2].textContent.includes('42/42'));
""",
    )


def test_resume_v1_without_reveal_and_export_preserves_old_decisions(tmp_path: Path) -> None:
    rows = [_make_sample(split="val", qa_bin="val_all_review", last_frame_idx=i) for i in (20, 21)]
    d, t = _write_fixture_bundle(
        tmp_path, entries=[_make_entry(fold_0_role="val")], train_rows=[], val_rows=rows
    )
    payload = load_review_items(d, t)
    old = {
        "version": 1, "fingerprint": payload["dataset_fingerprint"], "activeGroup": "val_all_review",
        "activeKey": "video_9001:21", "decisions": {"video_9001:20": "pass", "video_9001:21": "error"},
        "notes": {"video_9001:21": "原有备注"}, "revealed": {}, "updatedAt": None,
    }
    _run_viewer_js_harness(
        tmp_path, render_grid_review_4x4_html(payload), """
assertFrame(21);
assert.equal(elements.get('noteInput').value, '原有备注');
assert.ok(!elements.get('answerPanel').hidden);
assert.equal(elements.get('decisionBadge').textContent, '已标错');
const report = exportNow();
assert.equal(report.schema, 'tensile-blind-review-report/1');
assert.equal(report.decisions['video_9001:20'].revealed, false);
assert.equal(report.decisions['video_9001:21'].revealed, true);
assert.equal(report.errors[0].note, '原有备注');
sendKey('w');
const updated = JSON.parse(store.get('tensile-blind-review/v1:' + saved.fingerprint));
assert.equal(updated.version, 1);
assert.equal(updated.activeKey, 'video_9001:20');
assert.deepEqual(updated.decisions, saved.decisions);
assert.deepEqual(updated.notes, saved.notes);
sandbox.localStorage.setItem = () => { throw Error('storage unavailable'); };
sendKey('2');
typeNote('临时记录');
assert.ok(!elements.get('storageWarn').hidden);
assert.equal(exportNow().decisions['video_9001:20'].note, '临时记录');
""",
        saved=old,
    )


@pytest.fixture
def batch(tmp_path):
    # Real fold membership lets the production train loader check both outputs.
    return _write_fixture_bundle(
        tmp_path / "审查 目录", entries=[_make_entry("video_0002"), _make_entry("video_0001", fold_0_role="val")],
        train_rows=[_make_sample("video_0002")],
        val_rows=[_make_sample("video_0001", split="val", qa_bin="val_all_review", last_frame_idx=i)
                  for i in (20, 21)],
    )


def _client(batch, path=None):
    from fastapi.testclient import TestClient

    return TestClient(create_app(*batch, decisions_path=path))


def test_service_ledger_reloads_merges_and_resets(batch):
    d, t = batch
    file = d / "review_decisions.json"
    client = _client(batch)
    for path in ("/", "/grid_review_4x4.html", "/api/state", "/train_green_bin/video_0002_000020.png"):
        response = client.get(path)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        if path.endswith(".png"):
            assert response.content == (d / path[1:]).read_bytes()
        elif path != "/api/state":
            assert '"server_mode": true' in response.text
    url = "/api/decisions/video_0001:20"
    assert client.put(url, json={"note": "先写备注"}).status_code == 200
    assert client.get("/api/state").json()["summary"]["reviewed"] == 0
    assert client.put(url, json={"decision": "error"}).status_code == 200
    saved = json.loads(file.read_text())
    assert saved["version"] == 2
    record = saved["decisions"]["video_0001:20"]
    assert record["note"] == "先写备注" and record["targets"] == record["original_targets"]
    assert record["group"] == "val_all_review" and record["split"] == "val"
    client = _client(batch)
    assert client.get("/api/state").json() == saved
    assert "先写备注" in client.get("/").text
    body = {"fingerprint": saved["dataset_fingerprint"], "decisions": {
        "video_0001:20": "pass", "video_0001:21": "error"}, "notes": {
        "video_0001:20": "旧备注", "video_0001:21": "历史备注", "video_0002:20": "未审草稿"}}
    assert client.post("/api/sync_legacy", json=dict(body, fingerprint="other")).status_code == 422
    assert client.post("/api/sync_legacy", json=body).json()["synced"] == 2
    assert client.post("/api/sync_legacy", json=body).json()["synced"] == 0
    merged = json.loads(file.read_text())
    assert merged["decisions"]["video_0001:20"] == record
    assert merged["decisions"]["video_0001:21"]["note"] == "历史备注"
    assert merged["draft_notes"] == {"video_0002:20": "未审草稿"}
    assert merged["summary"]["groups"]["val_all_review"]["error"] == 2
    assert client.delete(url).status_code == 200
    assert set(_client(batch).get("/api/state").json()["decisions"]) == {"video_0001:21"}
    assert client.post("/api/reset").status_code == 200
    reset = json.loads(file.read_text())
    assert not reset["decisions"] and not reset["draft_notes"] and reset["summary"]["unreviewed"] == 3


def test_service_concurrent_writes_and_failed_replace(batch, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient

    path = batch[0] / "review_decisions.json"
    client = TestClient(create_app(*batch), raise_server_exceptions=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda key: client.put("/api/decisions/" + key, json={"decision": "pass"}),
                                ["video_0001:20", "video_0001:21", "video_0002:20"]))
    assert all(r.status_code == 200 for r in results)
    before = json.loads(path.read_text())
    assert before["summary"]["pass"] == 3

    def fail_replace(self, dest):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail_replace)
    assert client.delete("/api/decisions/video_0001:20").status_code == 500
    assert json.loads(path.read_text()) == client.get("/api/state").json() == before


@pytest.mark.parametrize("patch", [
    {"head_state": "已断裂"}, {"head_site": -100.0}, {"head_mode": "未知"},
    {"head_mode": "韧性断裂"}, {"head_mode": -100}, {"is_pre_fracture_warning": 0},
    {"head_aux": [0, 1, 0, 0]}, {"aux_mask": [1, 2, 1, 1]},
    {"head_aux": [0, 0, 0, 1]}, {"aux_mask": [1, 0, 1, 0]},
    {"head_aux": [True, 0, 0, 0]}, {"aux_mask": [1, 0]}, {"state": 0},
])
def test_service_rejects_invalid_training_targets(batch, patch):
    client = _client(batch)
    target = dict(_make_sample()["targets"], **patch)
    response = client.put("/api/decisions/video_0001:20", json={"decision": "corrected", "targets": target})
    assert response.status_code == 422 and response.headers["cache-control"] == "no-store"
    assert not client.get("/api/state").json()["decisions"]


def test_service_paths_and_cli_boundary(batch, tmp_path, monkeypatch):
    import uvicorn

    d, t = batch
    client = _client(batch)
    for path in ("/train.jsonl", "/other/video_0002_000020.png", "/train_green_bin/%2e%2e%2ftimeline.json",
                 "/val_all_review/%2e%2e%2ftrain_green_bin%2fvideo_0002_000020.png"):
        assert client.get(path).status_code == 404
    png = d / "train_green_bin/video_0002_000020.png"
    png.unlink()
    png.symlink_to(t)
    assert client.get("/train_green_bin/" + png.name).status_code == 404
    with pytest.raises(ValueError, match="unsafe collage"):
        _client(batch)
    png.unlink()
    _write_png(png)
    args = ["--review-dir", str(d), "--timeline", str(t)]
    for bad in (["--serve", "--host", "0.0.0.0"], ["--apply-decisions", "missing.json"],
                ["--serve", "--apply-decisions", "x"], ["--apply-output-dir", "x"]):
        with pytest.raises(SystemExit):
            main(args + bad)
    for bad_path in (REPO_ROOT / "data/ledger.json", d / "train.jsonl", d / "val.jsonl", t):
        with pytest.raises(ValueError):
            create_app(d, t, bad_path)
    for bad_path in (REPO_ROOT / "data/derived", d):
        with pytest.raises(ValueError):
            apply_decisions(d, t, tmp_path / "missing.json", bad_path)
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))
    assert main(args + ["--serve"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8768}]


@pytest.mark.parametrize("schedule", [True, False])
def test_apply_corrected_targets_verified_with_train_loader(batch, tmp_path, schedule):
    from script.jev_cls.train import load_rows

    d, t = batch
    if not schedule:
        (d / "schedule.json").unlink()
    file = tmp_path / "独立 记录.json"
    client = _client(batch, file)
    originals = {split: (d / f"{split}.jsonl").read_bytes() for split in ("train", "val")}
    for key, mode, site, warning in (("video_0001:20", -100, -100, None), ("video_0002:20", "韧性断裂", "标距内", True)):
        targets = dict(_make_sample()["targets"], head_mode=mode, head_site=site, is_pre_fracture_warning=warning)
        assert client.put("/api/decisions/" + key, json={"decision": "corrected", "targets": targets}).is_success
    assert client.put("/api/decisions/video_0001:21", json={"decision": "error"}).is_success
    before = file.read_bytes()
    out = tmp_path / "新 目录" / "reviewed"
    assert main(["--review-dir", str(d), "--timeline", str(t), "--apply-decisions", str(file),
                 "--apply-output-dir", str(out)]) == 0
    report = json.loads((out / "review_report.json").read_text())
    assert report["validated_rows"] == {"train": 1, "val": 2}
    assert report["summary"]["corrected"] == 2 and report["green_bin_verdict"]["error_count"] == 1
    assert file.read_bytes() == before
    for split in ("train", "val"):
        assert originals[split] == (d / f"{split}.jsonl").read_bytes()
        orig = load_rows(d / f"{split}.jsonl", 0, split)
        reviewed = load_rows(out / f"{split}_reviewed.jsonl", 0, split)
        assert [f.resolve() for row in reviewed for f in row["frames"]] == [
            f.resolve() for row in orig for f in row["frames"]]
        assert reviewed[0]["review_override"] is True
        assert reviewed[0]["targets"]["mode"] == (0 if split == "train" else -100)
        assert reviewed[0]["is_pre_fracture_warning"] is (True if split == "train" else None)
        if split == "val":
            assert "review_override" not in reviewed[1] and reviewed[1]["targets"] == orig[1]["targets"]


@pytest.mark.parametrize("corrupt", ["fingerprint", "target", "snapshot", "split", "missing", "changed_media"])
def test_apply_fails_closed_before_publishing(batch, tmp_path, corrupt):
    d, t = batch
    file = d / "review_decisions.json"
    client = _client(batch)
    client.put("/api/decisions/video_0001:20", json={"decision": "pass"}).raise_for_status()
    data = json.loads(file.read_text())
    rec = data["decisions"]["video_0001:20"]
    if corrupt == "fingerprint":
        data["dataset_fingerprint"] = "other"
    elif corrupt == "target":
        rec["targets"]["aux_mask"][1] = 1
    elif corrupt == "snapshot":
        rec["original_targets"]["head_site"] = "标距内"
    elif corrupt == "split":
        rec["split"] = "train"
    elif corrupt == "missing":
        del rec["targets"]
    else:
        _write_png(d / "val_all_review/video_0001_000020.png", color=(99, 99, 99))
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        apply_decisions(d, t, file, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_js_animation_hotkeys_editing_and_restoration(batch, tmp_path):
    payload = load_review_items(*batch)
    for item in payload["items"]:
        item["targets"]["aux_mask"][1] = 1
    html = render_grid_review_4x4_html(payload)
    assert "ArrowLeft" not in html and "ArrowRight" not in html
    _run_viewer_js_harness(tmp_path, html, """
const get = id => elements.get(id);
const aux = i => get('auxList').children[i].children[0];
assert.equal(get('animCanvas').hidden, false);
assert.equal(get('viewer').children[0].hidden, true);
for (let i=0; i<16; i++) {
  const [id, t] = [...timers][0];
  assert.equal(t.delay, i===15 ? 650 : i>=12 ? 360 : 180);
  timers.delete(id); t.fn();
}
sendKey('P');
assert.equal(timers.size, 0);
assert.equal(get('animCanvas').hidden, true);
sendKey('ArrowRight'); assertFrame(20);
sendKey('S'); assertFrame(21);
assert.equal(get('animCanvas').hidden, true);
sendKey('ArrowLeft'); assertFrame(21);
get('noteInput').focus(); typeNote("中文 ws12");
sendKey('w'); assertFrame(21);
sendKey('ArrowUp',false,true); assertFrame(20);
sendKey('ArrowDown',false,true); assertFrame(21);
assert.equal(get('noteInput').value, '中文 ws12');
sendKey('Escape'); sendKey('W'); sendKey('p');
assert.equal(get('animCanvas').hidden,false);
assert.ok(aux(1).children.every(b=>b.disabled));
assert.ok(aux(3).children.every(b=>b.disabled));
get('headState').children[1].click(); aux(3).children[0].click();
assert.equal(selected(aux(3)),'是');
get('headState').children[0].click();
assert.equal(selected(aux(3)),'否');
get('headMode').children[0].click();
assert.equal(get('warning').hidden,false);
assert.equal(get('decisionBadge').textContent,'已修改（标错）');
assert.equal(get('btnError').textContent,'保存修改并下一条 2');
sendKey('1'); assertFrame(20);
get('btnRestore').click();
assert.equal(get('warning').hidden,true);
assert.equal(get('btnPass').disabled,false);
get('headMode').children[4].click();
assert.equal(get('headSite').children[4].getAttribute('aria-pressed'),'true');
aux(0).children[2].click();
typeNote('新目标'); sendKey('2'); assertFrame(21);
const r=exportNow(), rec=r.decisions['video_0001:20'];
assert.equal(r.summary.corrected,1);
assert.equal(rec.decision,'corrected');
assert.equal(rec.note,'新目标');
assert.equal(rec.targets.is_pre_fracture_warning,null);
assert.equal(rec.targets.head_site,-100);
assert.deepEqual(rec.targets.aux_mask,[0,1,1,1]);
assert.deepEqual(rec.original_targets.aux_mask,[1,1,1,1]);
sendKey('w'); get('btnRestore').click(); sendKey('1');
assert.equal(exportNow().decisions['video_0001:20'].decision,'pass');
""")


def test_js_server_sync_and_note_writes_are_ordered(batch, tmp_path):
    client = _client(batch)
    client.put("/api/decisions/video_0002:20", json={"decision": "pass", "note": "服务器"}).raise_for_status()
    saved = {"fingerprint": client.get("/api/state").json()["dataset_fingerprint"],
             "decisions": {"video_0002:20": "error", "video_0001:21": "pass"},
             "notes": {"video_0002:20": "旧", "video_0001:21": "保留"}}
    _run_viewer_js_harness(tmp_path, client.get("/").text, """
assert.equal(elements.get('animCanvas').hidden,false);
assert.equal(calls[0][0],'/api/sync_legacy');
assert.deepEqual(Object.keys(calls[0][2].decisions), ['video_0001:21']);
assert.equal(exportNow().decisions['video_0002:20'].note, '服务器');
typeNote('先'); typeNote('先记录');
sendKey('s'); typeNote('另一条');
elements.get('headMode').children[0].click();
sendKey('2');
setImmediate(()=>{
  assert.match(elements.get('syncStatus').textContent,/已自动同步 1 条/);
  assert.deepEqual(calls.slice(1).map(c=>[c[0],c[1],c[2].note,c[2].decision]),[
    ['/api/decisions/video_0001%3A20','PUT','先记录',undefined],
    ['/api/decisions/video_0001%3A21','PUT','另一条',undefined],
    ['/api/decisions/video_0001%3A21','PUT','另一条','corrected'],
  ]);
  assert.equal(calls[3][2].targets.is_pre_fracture_warning,true);
  assert.equal(elements.get('saveStatus').textContent,'已落盘');
});
""", saved=saved)


def test_apply_loader_rejection_publishes_neither_split(batch, tmp_path):
    d, t = batch
    val = _make_sample("video_0001", split="val", qa_bin="val_all_review")
    val["frame_timestamps"][1] = val["frame_timestamps"][0]
    _write_jsonl(d / "val.jsonl", [val, dict(val, frame_indices=list(range(6, 22)))])
    client = _client(batch)
    client.put("/api/decisions/video_0002:20", json={"decision": "pass"}).raise_for_status()
    out = tmp_path / "reviewed"
    with pytest.raises(ValueError, match="invalid frame_timestamps"):
        apply_decisions(d, t, d / "review_decisions.json", out)
    assert not out.exists()


def test_js_note_retry_keeps_last_text_and_does_not_mark_reviewed(batch, tmp_path):
    client = _client(batch)
    html = client.get("/").text
    _run_viewer_js_harness(tmp_path, html, """
const get = id => elements.get(id);
const savedFetch = sandbox.fetch;
sandbox.fetch = async () => ({ok:false, status:500});
typeNote('第一次'); typeNote('最后一版');
assert.equal([...timers.values()].filter(t=>t.delay===300).length,1);
[...timers.values()].find(t=>t.delay===300).fn();
setImmediate(()=>{
  assert.match(get('saveStatus').textContent,/未落盘/);
  assert.equal(get('retry').hidden,false);
  const local=JSON.parse([...store.values()][0]);
  assert.equal(local.pending.length,1);
  assert.equal(local.pending[0].body.note,'最后一版');
  sandbox.fetch=savedFetch;
  get('retry').click();
  setImmediate(()=>{
    assert.equal(get('saveStatus').textContent,'已落盘');
    assert.equal(calls[0][2].note,'最后一版');
    assert.equal(exportNow().summary.reviewed,0);
    assert.equal(JSON.parse([...store.values()][0]).pending.length,0);
  });
});
""")


def test_service_rejects_stale_page_and_cross_origin_reset(batch):
    client = _client(batch)
    url = "/api/decisions/video_0001:20"
    assert client.put(url, json={"decision": "pass"}, headers={"X-Review-Fingerprint": "old"}).status_code == 409
    assert client.post("/api/reset", headers={"Origin": "http://elsewhere.invalid"}).status_code == 403
    assert client.put(url, json={"decision": "corrected"}).status_code == 422
    assert client.put(url, json={"decision": "error", "targets": dict(
        _make_sample()["targets"], head_site="标距内")}).status_code == 422
    assert client.get("/api/state").json()["summary"]["reviewed"] == 0


def test_state_switch_resets_incompatible_heads_and_backend_rejects_contradictions(tmp_path):
    from fastapi.testclient import TestClient
    from script.streaming_data.grid_review_4x4 import apply_decisions, create_app

    val_entry = _make_entry("video_0001", fold_0_role="val", audit_flags=[])
    tr_entry = _make_entry("video_0002", fold_0_role="train", audit_flags=[])
    val_row = _make_sample("video_0001", split="val", t_end=5.0, last_frame_idx=30, qa_bin="val_all_review")
    val_row["targets"] = {
        "head_state": "发生断裂",
        "head_mode": "脆性断裂",
        "head_site": "标距内",
        "head_aux": [0, 0, 0, 0],
        "aux_mask": [1, 0, 1, 1],
        "is_pre_fracture_warning": False,
    }
    tr_row = _make_sample("video_0002", split="train", t_end=2.0, last_frame_idx=30, qa_bin="train_green_bin")
    tr_row["targets"] = dict(val_row["targets"])
    d, t = _write_fixture_bundle(tmp_path, entries=[val_entry, tr_entry], train_rows=[tr_row], val_rows=[val_row])
    client = TestClient(create_app(d, t, d / "review_decisions.json"))

    # 1. Backend rejects contradictory unfractured brittle/site and unknown state with fractured mode/site or unmasked explosive.
    assert client.put("/api/decisions/video_0001:30", json={
        "decision": "corrected",
        "targets": {
            "head_state": "未断裂", "head_mode": "脆性断裂", "head_site": "标距内",
            "head_aux": [0, 0, 0, 0], "aux_mask": [1, 0, 1, 1], "is_pre_fracture_warning": False,
        },
    }).status_code == 422
    assert client.put("/api/decisions/video_0001:30", json={
        "decision": "corrected",
        "targets": {
            "head_state": "无法判断", "head_mode": "脆性断裂", "head_site": "标距内",
            "head_aux": [0, 0, 0, 0], "aux_mask": [1, 0, 1, 1], "is_pre_fracture_warning": False,
        },
    }).status_code == 422
    assert client.put("/api/decisions/video_0001:30", json={
        "decision": "corrected",
        "targets": {
            "head_state": "无法判断", "head_mode": "无法判断", "head_site": "无法判断",
            "head_aux": [0, 0, 0, 0], "aux_mask": [1, 0, 1, 1], "is_pre_fracture_warning": False,
        },
    }).status_code == 422

    # 2. Frontend state switches auto-sanitize mode/site/explosive so clicking state -> key 2 produces valid targets.
    html = client.get("/").text
    _run_viewer_js_harness(tmp_path / "js_switch", html, """
const clickChoice = (id, label) => {
  const btn = elements.get(id).children.find(b => b.textContent === label);
  assert.ok(btn && !btn.disabled, 'missing enabled choice ' + id + ':' + label);
  btn.click();
};
// Switch 发生断裂/脆性/标距内 -> 未断裂: auto-resets mode/site to 无法判断, disables 脆性/半脆半韧.
clickChoice('headState', '未断裂');
assert.equal(elements.get('headMode').children.find(b => b.textContent === '脆性断裂').disabled, true);
assert.equal(elements.get('headMode').children.find(b => b.textContent === '无法判断').getAttribute('aria-pressed'), 'true');
assert.equal(elements.get('headSite').children.find(b => b.textContent === '无法判断').getAttribute('aria-pressed'), 'true');
sendKey('2');
assert.equal(calls.length, 1);
assert.deepEqual(calls[0][2].targets, {
  head_state: '未断裂', head_mode: '无法判断', head_site: '无法判断',
  head_aux: [0, 0, 0, 0], aux_mask: [1, 0, 1, 1], is_pre_fracture_warning: false,
});

// Switch to 无法判断: auto-resets mode/site to 无法判断 and masks explosive (0, 0).
setImmediate(() => {
  clickChoice('headState', '无法判断');
  sendKey('2');
  setImmediate(() => {
    assert.equal(calls.length, 2);
    assert.deepEqual(calls[1][2].targets, {
      head_state: '无法判断', head_mode: '无法判断', head_site: '无法判断',
      head_aux: [0, 0, 0, 0], aux_mask: [1, 0, 1, 0], is_pre_fracture_warning: false,
    });
  });
});
""")

    # 3. Valid sanitized corrections persist and apply cleanly into reviewed JSONL.
    r1 = client.put("/api/decisions/video_0001:30", json={
        "decision": "corrected",
        "targets": {
            "head_state": "未断裂", "head_mode": "无法判断", "head_site": "无法判断",
            "head_aux": [0, 0, 0, 0], "aux_mask": [1, 0, 1, 1], "is_pre_fracture_warning": False,
        },
    })
    assert r1.status_code == 200, r1.text
    r2 = client.put("/api/decisions/video_0002:30", json={
        "decision": "corrected",
        "targets": {
            "head_state": "无法判断", "head_mode": "无法判断", "head_site": "无法判断",
            "head_aux": [0, 0, 0, 0], "aux_mask": [1, 0, 1, 0], "is_pre_fracture_warning": False,
        },
    })
    assert r2.status_code == 200, r2.text
    out = tmp_path / "reviewed_out"
    apply_decisions(d, t, d / "review_decisions.json", out)
    va_rows = [json.loads(line) for line in (out / "val_reviewed.jsonl").read_text(encoding="utf-8").splitlines()]
    tr_rows = [json.loads(line) for line in (out / "train_reviewed.jsonl").read_text(encoding="utf-8").splitlines()]
    assert va_rows[0]["targets"]["head_state"] == "未断裂" and va_rows[0]["targets"]["head_mode"] == "无法判断"
    assert tr_rows[0]["targets"]["head_state"] == "无法判断" and tr_rows[0]["targets"]["aux_mask"][3] == 0


def test_noncomposite_review_accepts_visible_negative(batch):
    client = _client(batch)
    target = _make_sample()["targets"]
    target["aux_mask"][1] = 1
    response = client.put("/api/decisions/video_0001:20", json={"decision": "corrected", "targets": target})
    assert response.status_code == 200
    assert client.get("/api/state").json()["decisions"]["video_0001:20"]["targets"] == target
