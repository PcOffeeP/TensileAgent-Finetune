"""Offline unit & integration tests for script/five_label/subvideo_review/b3_coverage.py.

Uses only synthetic temporary fixtures; never mutates project ``data/``.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import unittest
from unittest import mock
import uuid

from script.five_label.five_label_eval.errors import InputError
from script.five_label.five_label_eval.score import FIELDS
from script.five_label.subvideo_review import b3_coverage as cov
from script.five_label.subvideo_review.server import OPTIONS, ReviewApp, STORE_SCHEMA, canonical, digest


def make_labels(**overrides) -> dict:
    """Build a valid complete 5-category 11-leaf label object."""
    labels = {
        "断裂状态": "未断裂",
        "断裂模式": "无法判断",
        "断裂位置": "无法判断",
        "异常情况": {"未夹紧": "否", "视频异常": "否", "爆炸性断裂": "否"},
        "断裂现象": {"伸长": "否", "颈缩": "否", "开裂": "否", "界面分离": "否", "断后脱夹": "否"},
    }
    for key, val in overrides.items():
        if "." in key:
            grp, leaf = key.split(".", 1)
            labels[grp][leaf] = val
        else:
            labels[key] = val
    return labels


class SyntheticB3Workspace:
    """Self-contained synthetic workspace matching ReviewApp + DEC-007 + eval-test contracts."""

    def __init__(self, root: Path):
        self.root = root
        self.media_bytes = b"synthetic-b3-clip-bytes"
        self.clip_sha = hashlib.sha256(self.media_bytes).hexdigest()

        # Sources across all 3 width bands (testing exact boundary widths 200, 201, 399, 400):
        # fold_0_train clean: 9 sources (3 per width band)
        #   w_le_200:  s_tr_lo1 (180), s_tr_lo2 (200 - boundary!), s_tr_lo3 (150)
        #   w_200_400: s_tr_md1 (201 - boundary!), s_tr_md2 (300), s_tr_md3 (399 - boundary!)
        #   w_gt_400:  s_tr_hi1 (400 - boundary!), s_tr_hi2 (500), s_tr_hi3 (640)
        # fold_0_train DEC-007 excluded: video_0079 (220)
        # fold_0_val clean: s_val_1 (180), s_val_2 (300), s_val_3 (480)
        # fold_0_val DEC-007 excluded: video_0006 (300)
        # sealed test: s_test_1 (180), s_test_2 (480)
        self.train_clean_specs = [
            ("s_tr_lo1", 180),
            ("s_tr_lo2", 200),
            ("s_tr_lo3", 150),
            ("s_tr_md1", 201),
            ("s_tr_md2", 300),
            ("s_tr_md3", 399),
            ("s_tr_hi1", 400),
            ("s_tr_hi2", 500),
            ("s_tr_hi3", 640),
        ]
        self.val_clean_specs = [
            ("s_val_1", 180),
            ("s_val_2", 300),
            ("s_val_3", 480),
        ]
        self.excluded_train_specs = [("video_0079", 220)]
        self.excluded_val_specs = [("video_0006", 300)]
        self.test_specs = [("s_test_1", 180), ("s_test_2", 480)]

        self._write_splits()
        self._write_label_rules()
        self._write_manifest()
        self._write_dev_exclusions()
        self._write_eval_test_subset()
        self.app = ReviewApp(self.root)
        self.revisions: list[dict] = []
        self._ts_counter = 0

    def _write_splits(self) -> None:
        splits_dir = self.root / "data/splits/three-fold"
        splits_dir.mkdir(parents=True, exist_ok=True)
        train0 = [s for s, _ in self.train_clean_specs + self.excluded_train_specs]
        val0 = [s for s, _ in self.val_clean_specs + self.excluded_val_specs]
        test_ids = [s for s, _ in self.test_specs]

        (splits_dir / "test.json").write_text(json.dumps({"video_ids": test_ids}), encoding="utf-8")
        # Fold 0: train0 / val0; Fold 1 & 2 rotate val cleanly.
        (splits_dir / "fold_0_train.json").write_text(json.dumps({"video_ids": train0}), encoding="utf-8")
        (splits_dir / "fold_0_val.json").write_text(json.dumps({"video_ids": val0}), encoding="utf-8")
        # Fold 1: first 3 train_clean in val, rest in train
        f1_val = train0[:3]
        f1_train = train0[3:] + val0
        (splits_dir / "fold_1_train.json").write_text(json.dumps({"video_ids": f1_train}), encoding="utf-8")
        (splits_dir / "fold_1_val.json").write_text(json.dumps({"video_ids": f1_val}), encoding="utf-8")
        # Fold 2: next 3 train_clean in val, rest in train
        f2_val = train0[3:6]
        f2_train = train0[:3] + train0[6:] + val0
        (splits_dir / "fold_2_train.json").write_text(json.dumps({"video_ids": f2_train}), encoding="utf-8")
        (splits_dir / "fold_2_val.json").write_text(json.dumps({"video_ids": f2_val}), encoding="utf-8")

    def _write_label_rules(self) -> None:
        docs_dir = self.root / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "label.md").write_text("# synthetic label rules\n", encoding="utf-8")

    def _write_manifest(self) -> None:
        manifest_dir = self.root / "data/sub_video"
        videos_dir = manifest_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)

        sources = []
        candidates = []

        def add_clip(sid: str, cid: str, role: str, width: int, seq: int, scope: str) -> None:
            rel = f"videos/{cid}.mp4"
            (manifest_dir / rel).write_bytes(self.media_bytes)
            candidates.append(
                {
                    "candidate_id": cid,
                    "source_video_id": sid,
                    "source_type": "real",
                    "role": role,
                    "window_role": role,
                    "sequence": seq,
                    "start_frame": (seq - 1) * 60,
                    "end_frame": seq * 60,
                    "start_time": float((seq - 1) * 2),
                    "end_time": float(seq * 2),
                    "duration": 2.0,
                    "output_path": rel,
                    "output": {
                        "sha256": self.clip_sha,
                        "media": {"width": width, "height": int(width * 4 / 3), "fps": 30.0, "total_frames": 60},
                    },
                    "scope": scope,
                    "status": "cropped",
                }
            )

        all_dev = (
            self.train_clean_specs
            + self.val_clean_specs
            + self.excluded_train_specs
            + self.excluded_val_specs
        )
        for sid, width in all_dev:
            sources.append({"video_id": sid, "source_type": "real", "source_annotation": {}})
            # Give every train_clean source 1 fracture + 1 post + 6 pre (01..06);
            # s_tr_lo1 gets 9 pre (01..09) to test exact temporal spread;
            # s_tr_hi3 gets a coverage + unclamped clip too.
            if sid in {s for s, _ in self.train_clean_specs}:
                add_clip(sid, f"{sid}_fracture_01", "fracture", width, 1, "development")
                add_clip(sid, f"{sid}_post_01", "post", width, 2, "development")
                pre_n = 9 if sid == "s_tr_lo1" else 6
                for idx in range(1, pre_n + 1):
                    add_clip(sid, f"{sid}_pre_{idx:02d}", "pre", width, idx, "development")
                if sid == "s_tr_hi3":
                    add_clip(sid, f"{sid}_coverage_01", "coverage", width, 1, "development")
                    add_clip(sid, f"{sid}_unclamped_01", "unclamped", width, 1, "development")
            elif sid == "video_0079":
                add_clip(sid, "video_0079_fracture_01", "fracture", width, 1, "development")
                add_clip(sid, "video_0079_pre_01", "pre", width, 1, "development")
            elif sid == "video_0006":
                add_clip(sid, "video_0006_fracture_01", "fracture", width, 1, "development")
                add_clip(sid, "video_0006_pre_01", "pre", width, 1, "development")
            else:
                # val_clean
                add_clip(sid, f"{sid}_fracture_01", "fracture", width, 1, "development")
                add_clip(sid, f"{sid}_pre_01", "pre", width, 1, "development")
                add_clip(sid, f"{sid}_pre_02", "pre", width, 2, "development")

        for sid, width in self.test_specs:
            sources.append({"video_id": sid, "source_type": "real", "source_annotation": {}})
            add_clip(sid, f"{sid}_fracture_01", "fracture", width, 1, "test")
            add_clip(sid, f"{sid}_pre_01", "pre", width, 1, "test")

        self.manifest = {
            "schema": "tensile-unified-sub-video/1",
            "generation_batch_id": "synthetic-b3-batch",
            "complete": True,
            "published": False,
            "plan_only": False,
            "identity": {"guard_seconds": 0.5},
            "sources": sources,
            "candidates": candidates,
        }
        self.manifest_path = manifest_dir / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_dev_exclusions(self) -> None:
        excl_path = self.root / "data/splits/dev-exclusions.json"
        payload = {
            "schema": "tensile-dev-exclusions/1",
            "decision_id": "DEC-007",
            "excluded_dev_sources": [
                {
                    "source_id": "video_0006",
                    "reason": "near_duplicate_of_test_source",
                    "matched_test_source_id": "s_test_1",
                    "excluded_subvideo_ids": ["video_0006_fracture_01", "video_0006_pre_01"],
                },
                {
                    "source_id": "video_0079",
                    "reason": "near_duplicate_of_test_source",
                    "matched_test_source_id": "s_test_2",
                    "excluded_subvideo_ids": ["video_0079_fracture_01", "video_0079_pre_01"],
                },
            ],
            "isolated_virtual_videos": [
                {"virtual_video_id": "synthetic_virtual_leak_1"},
            ],
        }
        excl_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_eval_test_subset(self) -> None:
        subset_dir = self.root / "data/eval-subsets"
        subset_dir.mkdir(parents=True, exist_ok=True)
        manifest_sha = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        test_cids = sorted(c["candidate_id"] for c in self.manifest["candidates"] if c["scope"] == "test")
        payload = {
            "schema": "tensile-eval-subset/1",
            "subset_id": "eval-test-synthetic",
            "source_type": "real",
            "inputs": {
                "manifest_path": "data/sub_video/manifest.json",
                "manifest_sha256": manifest_sha,
            },
            "source_ids": sorted(s for s, _ in self.test_specs),
            "candidate_ids": test_cids,
        }
        (subset_dir / "eval-test-v1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def append_revision(
        self,
        cid: str,
        *,
        status: str = "confirmed",
        labels: dict | None = None,
        reason: str = "",
        mutate_subject_sha: bool = False,
        mutate_manifest_sha: bool = False,
        target_path: Path | None = None,
    ) -> dict:
        self._ts_counter += 1
        cand = self.app.candidates[cid]
        created_at = (
            dt.datetime(2026, 12, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
            + dt.timedelta(seconds=self._ts_counter)
        ).isoformat()
        row = {
            k: copy.deepcopy(cand[k])
            for k in (
                "candidate_id",
                "source_id",
                "source_type",
                "clip_sha256",
                "manifest_sha256",
                "candidate_record_sha256",
                "source_record_sha256",
                "generation_identity_sha256",
                "split_identity_sha256",
                "review_subject_sha256",
                "label_rules_sha256",
                "scope",
                "folds",
                "generation_batch_id",
                "generation_rule",
                "generation_schema",
                "parent_candidate",
                "source_sha256",
                "roi_sha256",
                "source_relationships",
            )
        }
        if mutate_subject_sha:
            row["review_subject_sha256"] = "0" * 64
        if mutate_manifest_sha:
            row["manifest_sha256"] = "1" * 64
        row.update(
            review_id=str(uuid.uuid4()),
            previous_review_id=None,
            created_at=created_at,
            review_status=status,
            labels=copy.deepcopy(labels if labels is not None else (make_labels() if status == "confirmed" else {})),
            note="",
            reason=reason,
            decision_origin="human_local_review",
            history_review_ids=[],
        )
        row["revision_sha256"] = digest(canonical(row))
        self.revisions.append(row)
        self.flush_reviews(target_path=target_path)
        return row

    def flush_reviews(self, *, target_path: Path | None = None) -> Path:
        out = target_path or (self.root / "data/subvideo-review/reviews.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = canonical({"schema": STORE_SCHEMA, "revisions": self.revisions}) + b"\n"
        out.write_bytes(raw)
        return out


class B3CoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "proj"
        self.root.mkdir()
        self.out_root = Path(self.temp.name) / "outputs"
        self.out_root.mkdir()
        self.ws = SyntheticB3Workspace(self.root)

    def test_coverage_identity_isolation_dec007_and_test_separation(self) -> None:
        # Confirm fractures across all 9 clean fold_0_train sources with varied labels.
        for idx, (sid, _) in enumerate(self.ws.train_clean_specs):
            lbl = make_labels(
                **{
                    "断裂状态": "发生断裂",
                    "断裂模式": "脆性断裂" if idx % 2 == 0 else "韧性断裂",
                    "断裂位置": "标距内",
                    "断裂现象.伸长": "是" if idx % 3 == 0 else "否",
                }
            )
            self.ws.append_revision(f"{sid}_fracture_01", status="confirmed", labels=lbl)

        # Put different non-confirmed states on post clips so all 5 statuses are tested.
        self.ws.append_revision("s_tr_lo1_post_01", status="confirmed", labels=make_labels(**{"断裂状态": "已断裂"}))
        self.ws.append_revision("s_tr_lo2_post_01", status="draft", labels={})
        self.ws.append_revision("s_tr_lo3_post_01", status="question", labels={}, reason="blurry")
        self.ws.append_revision("s_tr_md1_post_01", status="returned", labels={}, reason="recheck")
        # Confirmed then superseded by draft -> active status MUST be draft, NOT confirmed!
        self.ws.append_revision("s_tr_md2_post_01", status="confirmed", labels=make_labels(**{"断裂状态": "已断裂"}))
        self.ws.append_revision("s_tr_md2_post_01", status="draft", labels={})

        # Historical/mismatched revisions for unreviewed clip -> must stay unreviewed!
        self.ws.append_revision("s_tr_md3_post_01", status="confirmed", mutate_subject_sha=True)
        self.ws.append_revision("s_tr_hi1_post_01", status="confirmed", mutate_manifest_sha=True)

        # DEC-007 excluded confirmed & unreviewed clips in fold_0_train and fold_0_val.
        self.ws.append_revision("video_0079_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))
        self.ws.append_revision("video_0006_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        # Sealed test confirmed clip -> must NEVER enter dev coverage!
        self.ws.append_revision("s_test_1_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        ctx = cov.load_snapshot(self.root)
        report = cov.build_coverage_report(ctx, fold=0, split="train")

        # Revision audit isolates the 2 mismatched historical revisions cleanly.
        self.assertEqual(report["revision_audit"]["historical_or_mismatched_revisions"], 2)
        self.assertEqual(
            report["revision_audit"]["active_matching_revisions"] + report["revision_audit"]["historical_or_mismatched_revisions"],
            report["revision_audit"]["total_revisions"],
        )

        # Global inventory partitions are strictly disjoint (zero double-counting).
        inv = report["global_inventory"]
        self.assertEqual(
            inv["clean_dev"]["total_clips"]
            + inv["dec007_excluded_dev"]["total_clips"]
            + inv["sealed_test"]["total_clips"],
            inv["all_manifest_active"]["total_clips"],
        )
        self.assertEqual(inv["dec007_excluded_dev"]["source_ids"], ["video_0006", "video_0079"])
        self.assertEqual(inv["sealed_test"]["status_counts"]["confirmed"], 1)

        # Target fold_0_train: 9 clean sources (NEVER includes video_0079 or s_test_1!).
        clean = report["progress"]["clean"]
        excl = report["progress"]["dec007_excluded"]
        self.assertEqual(clean["total_sources"], 9)
        self.assertEqual(excl["source_ids"], ["video_0079"])
        self.assertEqual(excl["status_counts"]["confirmed"], 1)
        self.assertEqual(excl["status_counts"]["unreviewed"], 1)

        # Active status breakdown in clean fold_0_train:
        # 9 confirmed fractures + 1 confirmed post = 10 confirmed;
        # 2 draft (s_tr_lo2_post_01 + superseded s_tr_md2_post_01), 1 question, 1 returned.
        self.assertEqual(clean["status_counts"]["confirmed"], 10)
        self.assertEqual(clean["status_counts"]["draft"], 2)
        self.assertEqual(clean["status_counts"]["question"], 1)
        self.assertEqual(clean["status_counts"]["returned"], 1)

        # Exact size_bucket boundary check: 200->w_le_200, 201/399->w_200_400, 400->w_gt_400.
        frac_row = report["role_width_matrix"]["roles"]["fracture"]["by_width_band"]
        self.assertEqual(frac_row["w_le_200"]["confirmed_sources"], 3)
        self.assertEqual(frac_row["w_200_400"]["confirmed_sources"], 3)
        self.assertEqual(frac_row["w_gt_400"]["confirmed_sources"], 3)

        # All 11 leaf fields present and sparse cells (<3 sources or 0 clips) flagged.
        self.assertEqual(list(report["field_distributions"].keys()), list(FIELDS))
        post_cell_lo = report["field_distributions"]["断裂状态"]["已断裂"]["by_width_band"]["w_le_200"]
        self.assertEqual(post_cell_lo["confirmed_clips"], 1)
        self.assertEqual(post_cell_lo["confirmed_sources"], 1)
        self.assertEqual(post_cell_lo["flag"], "sparse_lt3_sources")
        self.assertTrue(post_cell_lo["low_source_or_empty"])
        self.assertEqual(post_cell_lo["source_ids"], ["s_tr_lo1"])

        empty_cell = report["field_distributions"]["断裂状态"]["未断裂"]["by_width_band"]["w_gt_400"]
        self.assertEqual(empty_cell["flag"], "empty")
        self.assertTrue(empty_cell["low_source_or_empty"])

        # Per-source readiness: s_tr_lo1 has all non-pre confirmed -> non_pre_done_pre_remaining;
        # s_tr_lo2 has post in draft -> non_pre_remaining.
        readiness_by_src = {s["source_id"]: s for s in report["per_source_readiness"]["sources"]}
        self.assertNotIn("video_0079", readiness_by_src)
        self.assertNotIn("s_test_1", readiness_by_src)
        self.assertEqual(readiness_by_src["s_tr_lo1"]["readiness"], "non_pre_done_pre_remaining")
        self.assertEqual(readiness_by_src["s_tr_lo2"]["readiness"], "non_pre_remaining")
        self.assertEqual(readiness_by_src["s_tr_md3"]["non_pre_unreviewed"], 1)  # historical revision ignored

        # --scope all_clean_dev covers clean train + val (12 clean sources), excludes video_0006/0079 & test.
        all_dev = cov.build_coverage_report(ctx, scope="all_clean_dev")
        self.assertEqual(all_dev["progress"]["clean"]["total_sources"], 12)
        self.assertEqual(all_dev["progress"]["dec007_excluded"]["source_ids"], ["video_0006", "video_0079"])
        with self.assertRaises(InputError):
            cov.build_coverage_report(ctx, fold=0, scope="all_clean_dev")

        # Markdown renders cleanly with zero exceptions.
        md = cov.render_coverage_markdown(report)
        self.assertIn("fold_0_train", md)
        self.assertIn("video_0079", md)
        self.assertIn("[<3源]", md)

    def test_recommend_pre_source_width_temporal_spread_and_isolation(self) -> None:
        # Confirm 1 pre clip on s_tr_lo1 (pre_01) and put draft on s_tr_lo2_pre_01.
        self.ws.append_revision("s_tr_lo1_pre_01", status="confirmed")
        self.ws.append_revision("s_tr_lo2_pre_01", status="draft", labels={})
        self.ws.flush_reviews()

        ctx = cov.load_snapshot(self.root)

        # Strictly refuses val / test / all splits.
        for bad_split in ("val", "test", "all"):
            with self.assertRaises(InputError):
                cov.build_recommend_pre(ctx, fold=0, split=bad_split, add_count=5)

        # Rejects invalid / mutually conflicting budgets.
        with self.assertRaises(InputError):
            cov.build_recommend_pre(ctx, fold=0, add_count=0)
        with self.assertRaises(InputError):
            cov.build_recommend_pre(ctx, fold=0, add_count=5, target_pre_total=10)
        with self.assertRaises(InputError):
            cov.build_recommend_pre(ctx, fold=0)

        # Priority 1 & 2: with 9 sources (s_tr_lo1 already has 1 confirmed),
        # asking for 6 picks should pick strictly from the 8 zero-confirmed sources,
        # balanced across width bands (2 from w_200_400, 2 from w_gt_400, 2 from w_le_200).
        rec6 = cov.build_recommend_pre(ctx, fold=0, add_count=6, seed=20261201)
        self.assertEqual(rec6["summary"]["actual_recommended"], 6)
        rec6_sources = [g["source_id"] for g in rec6["by_source"]]
        self.assertNotIn("s_tr_lo1", rec6_sources)  # already had 1 confirmed pre!
        self.assertEqual(len(rec6_sources), 6)
        self.assertEqual(rec6_sources, sorted(rec6_sources))  # Priority 4: source-clustered sorted order
        for wb in cov.WIDTH_BANDS:
            # w_le_200 starts with 1 confirmed, others 0 -> after +6, totals should be balanced (2 or 3 each)
            after_clips = rec6["summary"]["by_width_band"][wb]["after_projected_clips"]
            self.assertIn(after_clips, (2, 3))

        # No val / test / DEC-007 / draft / confirmed clips ever leak!
        forbidden_cids = {
            "s_tr_lo1_pre_01",
            "s_tr_lo2_pre_01",
            "video_0079_pre_01",
            "video_0006_pre_01",
            "s_val_1_pre_01",
            "s_test_1_pre_01",
        }
        rec_all = cov.build_recommend_pre(ctx, fold=0, target_pre_total=28, seed=20261201)
        self.assertEqual(rec_all["summary"]["actual_recommended"], 27)  # 1 already confirmed + 27 = 28
        self.assertTrue(forbidden_cids.isdisjoint(set(rec_all["recommended_candidate_ids"])))
        # Every single clean source (all 9) gets covered.
        self.assertEqual(rec_all["summary"]["projected_confirmed_pre_sources"], 9)

        # Priority 3: verify temporal spread within source.
        # s_tr_lo1 has 9 pre clips (01..09) with pre_01 already confirmed -> allocated 2 more should pick pre_05 and pre_09!
        by_src = {g["source_id"]: g for g in rec_all["by_source"]}
        lo1_cids = [c["candidate_id"] for c in by_src["s_tr_lo1"]["clips"]]
        self.assertEqual(lo1_cids, ["s_tr_lo1_pre_05", "s_tr_lo1_pre_09"])

        # A zero-confirmed 6-pre source allocated 3 clips picks earliest/mid/latest (01, 03 or 04, 06).
        hi1_cids = [c["candidate_id"] for c in by_src["s_tr_hi1"]["clips"]]
        self.assertEqual(len(hi1_cids), 3)
        self.assertEqual(hi1_cids[0], "s_tr_hi1_pre_01")
        self.assertEqual(hi1_cids[-1], "s_tr_hi1_pre_06")

        # Determinism check: repeated run with same seed -> identical JSON & MD.
        rec_all_2 = cov.build_recommend_pre(ctx, fold=0, target_pre_total=28, seed=20261201)
        self.assertEqual(rec_all, rec_all_2)
        self.assertEqual(cov.render_recommend_pre_markdown(rec_all), cov.render_recommend_pre_markdown(rec_all_2))

        # --max-per-source cap + shortfall reporting.
        rec_capped = cov.build_recommend_pre(ctx, fold=0, add_count=50, max_per_source=2, seed=20261201)
        for g in rec_capped["by_source"]:
            self.assertLessEqual(g["after_total_pre"], 2)
        self.assertGreater(rec_capped["summary"]["shortfall"], 0)
        self.assertIn("--max-per-source 2", rec_capped["summary"]["shortfall_reason"])

        # Target already met returns 0 recommendations cleanly.
        rec_met = cov.build_recommend_pre(ctx, fold=0, target_pre_total=1, seed=20261201)
        self.assertEqual(rec_met["summary"]["actual_recommended"], 0)
        self.assertTrue(rec_met["summary"]["target_already_met"])

    def test_drift_sample_blind_and_scope_isolation(self) -> None:
        # Confirm clips across train, val, DEC-007 excluded, and test.
        for sid, _ in self.ws.train_clean_specs:
            self.ws.append_revision(f"{sid}_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))
            self.ws.append_revision(f"{sid}_pre_01", status="confirmed", labels=make_labels(**{"断裂状态": "未断裂"}))
        self.ws.append_revision("s_val_1_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))
        self.ws.append_revision("video_0079_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))
        self.ws.append_revision("video_0006_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))
        self.ws.append_revision("s_test_1_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        ctx = cov.load_snapshot(self.root)

        # Default scope=dev_clean, blind=True: excludes test and DEC-007; omits labels from JSON & MD.
        sample_blind = cov.build_drift_sample(ctx, scope="dev_clean", count=12, seed=20261201, blind=True)
        self.assertEqual(sample_blind["summary"]["sampled_clips"], 12)
        cids = {s["candidate_id"] for s in sample_blind["samples"]}
        self.assertNotIn("s_test_1_fracture_01", cids)
        self.assertNotIn("video_0079_fracture_01", cids)
        self.assertNotIn("video_0006_fracture_01", cids)
        for item in sample_blind["samples"]:
            self.assertNotIn("baseline_labels", item)
        blind_json_text = json.dumps(sample_blind, ensure_ascii=False)
        blind_md_text = cov.render_drift_sample_markdown(sample_blind)
        for forbidden_label in ("发生断裂", "未断裂", "脆性断裂", "标距内"):
            self.assertNotIn(forbidden_label, blind_json_text)
            self.assertNotIn(forbidden_label, blind_md_text)

        # --no-blind embeds baseline_labels.
        sample_unblind = cov.build_drift_sample(ctx, scope="fold_0_train", count=6, seed=20261201, blind=False)
        self.assertTrue(all("baseline_labels" in s for s in sample_unblind["samples"]))
        self.assertTrue(all(s["source_id"] != "s_val_1" for s in sample_unblind["samples"]))

        # --scope all_confirmed can include test, but NEVER DEC-007 excluded sources!
        sample_all = cov.build_drift_sample(ctx, scope="all_confirmed", count=50, seed=20261201, blind=True)
        all_cids = {s["candidate_id"] for s in sample_all["samples"]}
        self.assertIn("s_test_1_fracture_01", all_cids)
        self.assertNotIn("video_0079_fracture_01", all_cids)
        self.assertNotIn("video_0006_fracture_01", all_cids)

    def test_drift_diff_both_formats_and_low_source_suppression(self) -> None:
        # Confirm 3 sources in w_le_200, 2 sources in w_200_400, 0 in w_gt_400
        # so w_le_200 (>=3 sources) reports ratios while w_200_400 (<3 sources) & w_gt_400 (0 clips) suppress ratios!
        confirmed_cids = [
            "s_tr_lo1_fracture_01",
            "s_tr_lo2_fracture_01",
            "s_tr_lo3_fracture_01",
            "s_tr_md1_fracture_01",
            "s_tr_md2_fracture_01",
        ]
        for cid in confirmed_cids:
            self.ws.append_revision(
                cid,
                status="confirmed",
                labels=make_labels(**{"断裂状态": "发生断裂", "断裂模式": "脆性断裂", "断裂位置": "标距内"}),
            )

        ctx = cov.load_snapshot(self.root)
        sample_doc = cov.build_drift_sample(ctx, scope="fold_0_train", count=5, seed=20261201, blind=True)
        sample_path = self.out_root / "drift_sample.json"
        sample_path.write_text(json.dumps(sample_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        # 1) Test full reviews.json rereview format:
        #    - Append newer confirmed revisions for 4 clips (1 mismatch on s_tr_lo1_fracture_01)
        #    - Append only a draft revision for s_tr_md2_fracture_01 -> MUST be counted as missing_rereview!
        rr_path = self.out_root / "rereview_store.json"
        baseline_backup = self.out_root / "baseline_reviews.json"
        baseline_backup.write_bytes((self.root / "data/subvideo-review/reviews.json").read_bytes())

        self.ws.append_revision(
            "s_tr_lo1_fracture_01",
            status="confirmed",
            labels=make_labels(**{"断裂状态": "发生断裂", "断裂模式": "半脆半韧断裂", "断裂位置": "标距内"}),
            reason="drift recheck",
            target_path=rr_path,
        )
        for cid in ("s_tr_lo2_fracture_01", "s_tr_lo3_fracture_01", "s_tr_md1_fracture_01"):
            self.ws.append_revision(
                cid,
                status="confirmed",
                labels=make_labels(**{"断裂状态": "发生断裂", "断裂模式": "脆性断裂", "断裂位置": "标距内"}),
                reason="drift recheck",
                target_path=rr_path,
            )
        self.ws.append_revision("s_tr_md2_fracture_01", status="draft", labels={}, target_path=rr_path)

        diff_store = cov.build_drift_diff(
            ctx,
            sample_path=sample_path,
            rereview_path=rr_path,
            baseline_reviews_path=baseline_backup,
        )
        self.assertEqual(diff_store["inputs"]["rereview_format"], "reviews_store_v2")
        self.assertEqual(diff_store["coverage"]["compared_clips"], 4)
        self.assertEqual(diff_store["coverage"]["missing_rereview_ids"], ["s_tr_md2_fracture_01"])
        self.assertEqual(diff_store["mismatch_count"], 1)
        self.assertEqual(diff_store["mismatches"][0]["candidate_id"], "s_tr_lo1_fracture_01")
        self.assertEqual(diff_store["mismatches"][0]["field"], "断裂模式")
        self.assertEqual(diff_store["mismatches"][0]["baseline_value"], "脆性断裂")
        self.assertEqual(diff_store["mismatches"][0]["rereview_value"], "半脆半韧断裂")

        # Overall MUST NEVER pool ratios across width bands (eval-subset.md §3 counts-only)!
        self.assertTrue(diff_store["overall"]["ratio_suppressed"])
        self.assertEqual(diff_store["overall"]["suppression_kind"], "cross_band_pooling_forbidden")
        self.assertIsNone(diff_store["overall"]["all_11_exact_match_rate"])
        self.assertEqual(diff_store["overall"]["all_11_exact_match_count"], 3)
        for field in FIELDS:
            self.assertIsNone(diff_store["overall"]["per_field"][field]["agreement_rate"])

        # Qualified single width band w_le_200 (3 sources >= 3) reports exact ratios.
        self.assertFalse(diff_store["by_width_band"]["w_le_200"]["ratio_suppressed"])
        self.assertAlmostEqual(diff_store["by_width_band"]["w_le_200"]["all_11_exact_match_rate"], round(2 / 3, 6))
        self.assertAlmostEqual(diff_store["by_width_band"]["w_le_200"]["per_field"]["断裂模式"]["agreement_rate"], round(2 / 3, 6))

        # w_200_400 (1 source < 3) & w_gt_400 (0 clips) MUST suppress ratios to None in JSON!
        for low_wb in ("w_200_400", "w_gt_400"):
            band = diff_store["by_width_band"][low_wb]
            self.assertTrue(band["ratio_suppressed"])
            self.assertIsNone(band["all_11_exact_match_rate"])
            for field in FIELDS:
                self.assertIsNone(band["per_field"][field]["agreement_rate"])
                self.assertTrue(band["per_field"][field]["ratio_suppressed"])

        # Markdown MUST NOT show any '%' in overall or suppressed width-band sections,
        # while showing '%' in the qualified w_le_200 band!
        md = cov.render_drift_diff_markdown(diff_store)
        sec_overall = md.split("## 2. 分画幅档一致率")[0]
        sec_lo = md.split("### `w_le_200`")[1].split("### `w_200_400`")[0]
        sec_md = md.split("### `w_200_400`")[1].split("### `w_gt_400`")[0]
        sec_hi = md.split("### `w_gt_400`")[1].split("## 3. 逐条分歧明细")[0]
        self.assertNotIn("%", sec_overall)
        self.assertIn("66.67%", sec_lo)
        self.assertNotIn("%", sec_md)
        self.assertNotIn("%", sec_hi)
        self.assertIn("不报比例", sec_md)
        self.assertIn("s_tr_md1_fracture_01", sec_md)

        # 2) Test lightweight rereview JSON with only 2 sources overall -> overall suppressed in BOTH JSON & MD!
        lw_path = self.out_root / "lightweight_rereview.json"
        lw_payload = [
            {
                "candidate_id": "s_tr_md1_fracture_01",
                "labels": make_labels(**{"断裂状态": "发生断裂", "断裂模式": "脆性断裂", "断裂位置": "标距内"}),
            },
            {
                "candidate_id": "s_tr_md2_fracture_01",
                "labels": make_labels(**{"断裂状态": "发生断裂", "断裂模式": "韧性断裂", "断裂位置": "标距内"}),
            },
        ]
        lw_path.write_text(json.dumps(lw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        diff_lw = cov.build_drift_diff(
            ctx,
            sample_path=sample_path,
            rereview_path=lw_path,
            baseline_reviews_path=baseline_backup,
        )
        self.assertEqual(diff_lw["inputs"]["rereview_format"], "lightweight_json")
        self.assertEqual(diff_lw["coverage"]["compared_sources"], 2)
        self.assertTrue(diff_lw["overall"]["ratio_suppressed"])
        self.assertIsNone(diff_lw["overall"]["all_11_exact_match_rate"])
        for field in FIELDS:
            self.assertIsNone(diff_lw["overall"]["per_field"][field]["agreement_rate"])
        md_lw = cov.render_drift_diff_markdown(diff_lw)
        self.assertNotIn("%", md_lw)
        self.assertIn("不报比例", md_lw)

        # Duplicate candidate_id in lightweight JSON fails closed.
        dup_path = self.out_root / "dup_rereview.json"
        dup_path.write_text(json.dumps([lw_payload[0], lw_payload[0]], ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(InputError):
            cov.build_drift_diff(ctx, sample_path=sample_path, rereview_path=dup_path, baseline_reviews_path=baseline_backup)

        # Invalid label value in lightweight JSON fails closed.
        bad_lbl = copy.deepcopy(lw_payload[0])
        bad_lbl["labels"]["断裂模式"] = "无法确定"  # legacy invalid term
        bad_path = self.out_root / "bad_rereview.json"
        bad_path.write_text(json.dumps([bad_lbl], ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(InputError):
            cov.build_drift_diff(ctx, sample_path=sample_path, rereview_path=bad_path, baseline_reviews_path=baseline_backup)

    def test_output_safety_guards_and_readonly_external_reviews(self) -> None:
        external_reviews = self.out_root / "external_reviews_snapshot.json"
        self.ws.append_revision("s_tr_lo1_fracture_01", status="confirmed", target_path=external_reviews)
        before_bytes = external_reviews.read_bytes()

        # 1) Refuse writing inside data/ directory.
        rc_data = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-json",
                str(self.root / "data/subvideo-review/should_fail.json"),
            ]
        )
        self.assertEqual(rc_data, 2)
        self.assertFalse((self.root / "data/subvideo-review/should_fail.json").exists())

        # 2) Refuse overwriting loaded external input file even with --overwrite!
        rc_inp = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-json",
                str(external_reviews),
                "--overwrite",
            ]
        )
        self.assertEqual(rc_inp, 2)
        self.assertEqual(external_reviews.read_bytes(), before_bytes)
        self.assertFalse(Path(str(external_reviews) + ".lock").exists())

        # 3) Refuse symlink output file and symlink parent directory.
        real_target = self.out_root / "real_target.json"
        sym_file = self.out_root / "sym_out.json"
        sym_file.symlink_to(real_target)
        rc_sym_file = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-json",
                str(sym_file),
            ]
        )
        self.assertEqual(rc_sym_file, 2)
        self.assertFalse(real_target.exists())

        real_dir = self.out_root / "real_dir"
        real_dir.mkdir()
        sym_dir = self.out_root / "sym_dir"
        sym_dir.symlink_to(real_dir)
        rc_sym_dir = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-dir",
                str(sym_dir),
            ]
        )
        self.assertEqual(rc_sym_dir, 2)
        self.assertEqual(list(real_dir.iterdir()), [])

        # 4) Safe output write succeeds, refuses second write without --overwrite, succeeds with --overwrite.
        ok_dir = self.out_root / "safe_run"
        rc_ok = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-dir",
                str(ok_dir),
            ]
        )
        self.assertEqual(rc_ok, 0)
        self.assertTrue((ok_dir / "coverage_fold_0_train.json").is_file())
        self.assertTrue((ok_dir / "coverage_fold_0_train.md").is_file())

        rc_exists = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-dir",
                str(ok_dir),
            ]
        )
        self.assertEqual(rc_exists, 2)

        rc_overwrite = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--reviews",
                str(external_reviews),
                "--output-dir",
                str(ok_dir),
                "--overwrite",
            ]
        )
        self.assertEqual(rc_overwrite, 0)
        # External reviews snapshot remained 100% untouched.
        self.assertEqual(external_reviews.read_bytes(), before_bytes)

    def test_cli_end_to_end_recommend_and_drift_commands(self) -> None:
        for sid, _ in self.ws.train_clean_specs:
            self.ws.append_revision(f"{sid}_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        rec_dir = self.out_root / "rec"
        rc_rec = cov.main(
            [
                "recommend-pre",
                "--project-root",
                str(self.root),
                "--fold",
                "0",
                "--add-count",
                "9",
                "--seed",
                "20261201",
                "--output-dir",
                str(rec_dir),
            ]
        )
        self.assertEqual(rc_rec, 0)
        rec_payload = json.loads((rec_dir / "recommend_pre_fold_0_train.json").read_text(encoding="utf-8"))
        self.assertEqual(rec_payload["summary"]["actual_recommended"], 9)

        ds_dir = self.out_root / "drift"
        rc_ds = cov.main(
            [
                "drift-sample",
                "--project-root",
                str(self.root),
                "--scope",
                "fold_0_train",
                "--count",
                "6",
                "--seed",
                "20261201",
                "--blind",
                "--output-dir",
                str(ds_dir),
            ]
        )
        self.assertEqual(rc_ds, 0)
        sample_json = ds_dir / "drift_sample.json"
        self.assertTrue(sample_json.is_file())
        self.assertTrue((ds_dir / "drift_sample.md").is_file())

        # Create lightweight rereview matching all sampled clips.
        sample_data = json.loads(sample_json.read_text(encoding="utf-8"))
        rr_json = self.out_root / "rr.json"
        rr_json.write_text(
            json.dumps(
                {s["candidate_id"]: make_labels(**{"断裂状态": "发生断裂"}) for s in sample_data["samples"]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        dd_dir = self.out_root / "diff"
        rc_dd = cov.main(
            [
                "drift-diff",
                "--project-root",
                str(self.root),
                "--sample",
                str(sample_json),
                "--rereview-json",
                str(rr_json),
                "--output-dir",
                str(dd_dir),
            ]
        )
        self.assertEqual(rc_dd, 0)
        diff_payload = json.loads((dd_dir / "drift_diff.json").read_text(encoding="utf-8"))
        self.assertEqual(diff_payload["mismatch_count"], 0)
        self.assertEqual(diff_payload["coverage"]["compared_clips"], 6)

    def test_adversarial_tampering_unchanged_rereview_and_nested_symlink_guards(self) -> None:
        # Confirm 3 clips so we can test drift-diff edge cases.
        for sid in ("s_tr_lo1", "s_tr_lo2", "s_tr_lo3"):
            self.ws.append_revision(f"{sid}_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        ctx = cov.load_snapshot(self.root)
        sample_unblind = cov.build_drift_sample(ctx, scope="fold_0_train", count=3, seed=20261201, blind=False)
        sample_path = self.out_root / "unblind_sample.json"
        sample_path.write_text(json.dumps(sample_unblind, ensure_ascii=False, indent=2), encoding="utf-8")

        # 1) Passing unchanged baseline reviews.json as --rereview-json MUST NOT yield fake 100% agreement!
        reviews_path = self.root / "data/subvideo-review/reviews.json"
        diff_same = cov.build_drift_diff(ctx, sample_path=sample_path, rereview_path=reviews_path)
        self.assertEqual(diff_same["coverage"]["compared_clips"], 0)
        self.assertEqual(diff_same["coverage"]["missing_rereview_count"], 3)
        self.assertTrue(diff_same["overall"]["ratio_suppressed"])
        self.assertIsNone(diff_same["overall"]["all_11_exact_match_rate"])

        # 2) Tampered embedded baseline_labels caught when verified against --baseline-reviews.
        tampered = copy.deepcopy(sample_unblind)
        tampered["samples"][0]["baseline_labels"]["断裂状态"] = "未断裂"
        tampered_path = self.out_root / "tampered_sample.json"
        tampered_path.write_text(json.dumps(tampered, ensure_ascii=False, indent=2), encoding="utf-8")
        rr_json = self.out_root / "rr_ok.json"
        rr_json.write_text(
            json.dumps({s["candidate_id"]: make_labels(**{"断裂状态": "发生断裂"}) for s in sample_unblind["samples"]}),
            encoding="utf-8",
        )
        with self.assertRaises(InputError):
            cov.build_drift_diff(
                ctx,
                sample_path=tampered_path,
                rereview_path=rr_json,
                baseline_reviews_path=reviews_path,
            )

        # 3) Corrupted revision_sha256 in reviews.json fails closed via ReviewApp.read_store().
        bad_reviews = self.out_root / "corrupted_reviews.json"
        raw_store = json.loads(reviews_path.read_text(encoding="utf-8"))
        raw_store["revisions"][0]["revision_sha256"] = "f" * 64
        bad_reviews.write_text(json.dumps(raw_store), encoding="utf-8")
        rc_bad = cov.main(["coverage", "--project-root", str(self.root), "--reviews", str(bad_reviews)])
        self.assertEqual(rc_bad, 2)

        # 4) Nested non-existent subdir under a symlink ancestor is still refused!
        real_base = self.out_root / "real_base"
        real_base.mkdir()
        sym_base = self.out_root / "sym_base"
        sym_base.symlink_to(real_base)
        rc_nested_sym = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--output-json",
                str(sym_base / "new_nested" / "out.json"),
            ]
        )
        self.assertEqual(rc_nested_sym, 2)
        self.assertFalse((real_base / "new_nested").exists())

        # 5) drift-diff refuses overwriting --sample or --rereview-json even with --overwrite!
        rc_overwrite_sample = cov.main(
            [
                "drift-diff",
                "--project-root",
                str(self.root),
                "--sample",
                str(sample_path),
                "--rereview-json",
                str(rr_json),
                "--output-json",
                str(sample_path),
                "--overwrite",
            ]
        )
        self.assertEqual(rc_overwrite_sample, 2)

        # 6) Eval-test collision with a development candidate fails closed!
        bad_et = self.out_root / "bad_eval_test.json"
        bad_et.write_text(json.dumps(["s_tr_lo1_fracture_01"]), encoding="utf-8")
        with self.assertRaises(InputError):
            cov.load_snapshot(self.root, eval_test_path=bad_et)

        # 7) Fold 1 val / Fold 2 all coverage checks work cleanly.
        f1_val = cov.build_coverage_report(ctx, fold=1, split="val")
        self.assertEqual(f1_val["scope"]["label"], "fold_1_val")
        self.assertEqual(f1_val["progress"]["clean"]["total_sources"], 3)
        f2_all = cov.build_coverage_report(ctx, fold=2, split="all")
        self.assertEqual(f2_all["progress"]["clean"]["total_sources"], 12)

    def test_drift_diff_no_cross_band_pooling_with_one_source_per_band(self) -> None:
        # Exactly 1 source in each of the 3 width bands (total 3 sources, but <3 in every band).
        cids = ["s_tr_lo1_fracture_01", "s_tr_md1_fracture_01", "s_tr_hi1_fracture_01"]
        for cid in cids:
            self.ws.append_revision(cid, status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        ctx = cov.load_snapshot(self.root)
        sample_doc = cov.build_drift_sample(ctx, scope="fold_0_train", count=3, seed=20261201, blind=True)
        sample_path = self.out_root / "one_per_band_sample.json"
        sample_path.write_text(json.dumps(sample_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        rr_path = self.out_root / "one_per_band_rr.json"
        rr_path.write_text(
            json.dumps({cid: make_labels(**{"断裂状态": "发生断裂"}) for cid in cids}, ensure_ascii=False),
            encoding="utf-8",
        )
        diff = cov.build_drift_diff(ctx, sample_path=sample_path, rereview_path=rr_path)
        self.assertEqual(diff["coverage"]["compared_sources"], 3)
        self.assertTrue(diff["overall"]["ratio_suppressed"])
        self.assertIsNone(diff["overall"]["all_11_exact_match_rate"])
        for field in FIELDS:
            self.assertIsNone(diff["overall"]["per_field"][field]["agreement_rate"])
        for wb in cov.WIDTH_BANDS:
            self.assertEqual(diff["by_width_band"][wb]["compared_sources"], 1)
            self.assertTrue(diff["by_width_band"][wb]["ratio_suppressed"])
            self.assertIsNone(diff["by_width_band"][wb]["all_11_exact_match_rate"])
        md = cov.render_drift_diff_markdown(diff)
        self.assertNotIn("%", md)

    def test_drift_diff_embedded_baseline_rejects_subject_and_clip_identity_drift(self) -> None:
        for sid in ("s_tr_lo1", "s_tr_lo2", "s_tr_lo3"):
            self.ws.append_revision(f"{sid}_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))

        ctx = cov.load_snapshot(self.root)
        sample_unblind = cov.build_drift_sample(ctx, scope="fold_0_train", count=3, seed=20261201, blind=False)
        sample_path = self.out_root / "embedded_ok.json"
        sample_path.write_text(json.dumps(sample_unblind, ensure_ascii=False, indent=2), encoding="utf-8")
        rr_path = self.out_root / "embedded_rr.json"
        rr_path.write_text(
            json.dumps(
                {s["candidate_id"]: make_labels(**{"断裂状态": "发生断裂"}) for s in sample_unblind["samples"]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Unchanged identity succeeds cleanly without --baseline-reviews.
        diff_ok = cov.build_drift_diff(ctx, sample_path=sample_path, rereview_path=rr_path)
        self.assertEqual(diff_ok["inputs"]["baseline_source"], "drift_sample_embedded")
        self.assertEqual(diff_ok["mismatch_count"], 0)

        # Mutating clip_sha256 in the embedded sample MUST be rejected fail-closed.
        bad_clip = copy.deepcopy(sample_unblind)
        bad_clip["samples"][0]["clip_sha256"] = "a" * 64
        bad_clip_path = self.out_root / "embedded_bad_clip.json"
        bad_clip_path.write_text(json.dumps(bad_clip, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(InputError, "clip_sha256"):
            cov.build_drift_diff(ctx, sample_path=bad_clip_path, rereview_path=rr_path)

        # Modifying docs/label.md changes review_subject_sha256 -> old --no-blind sample MUST be rejected!
        (self.root / "docs/label.md").write_text("# modified label rules v2\n", encoding="utf-8")
        ctx_after_rule_change = cov.load_snapshot(self.root)
        with self.assertRaisesRegex(InputError, "review_subject_sha256"):
            cov.build_drift_diff(ctx_after_rule_change, sample_path=sample_path, rereview_path=rr_path)

    def test_drift_diff_later_draft_does_not_mask_confirmed_rereview(self) -> None:
        self.ws.append_revision(
            "s_tr_lo1_fracture_01",
            status="confirmed",
            labels=make_labels(**{"断裂状态": "发生断裂", "断裂模式": "脆性断裂"}),
        )
        self.ws.append_revision(
            "s_tr_lo2_fracture_01",
            status="confirmed",
            labels=make_labels(**{"断裂状态": "发生断裂", "断裂模式": "脆性断裂"}),
        )

        ctx = cov.load_snapshot(self.root)
        baseline_backup = self.out_root / "base_draft_test.json"
        baseline_backup.write_bytes((self.root / "data/subvideo-review/reviews.json").read_bytes())

        sample_doc = cov.build_drift_sample(ctx, scope="fold_0_train", count=2, seed=20261201, blind=True)
        sample_path = self.out_root / "sample_draft_test.json"
        sample_path.write_text(json.dumps(sample_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        rr_store = self.out_root / "rr_draft_test.json"
        # Candidate A: baseline_confirmed -> rereview_confirmed (with diff) -> subsequent draft
        self.ws.append_revision(
            "s_tr_lo1_fracture_01",
            status="confirmed",
            labels=make_labels(**{"断裂状态": "发生断裂", "断裂模式": "韧性断裂"}),
            reason="drift confirmed",
            target_path=rr_store,
        )
        self.ws.append_revision(
            "s_tr_lo1_fracture_01",
            status="draft",
            labels={},
            reason="later note draft",
            target_path=rr_store,
        )
        # Candidate B: baseline_confirmed -> only draft (no confirmed rereview)
        self.ws.append_revision(
            "s_tr_lo2_fracture_01",
            status="draft",
            labels={},
            target_path=rr_store,
        )

        diff = cov.build_drift_diff(
            ctx,
            sample_path=sample_path,
            rereview_path=rr_store,
            baseline_reviews_path=baseline_backup,
        )
        self.assertEqual(diff["coverage"]["compared_clips"], 1)
        self.assertEqual(diff["coverage"]["missing_rereview_ids"], ["s_tr_lo2_fracture_01"])
        self.assertEqual(diff["mismatch_count"], 1)
        self.assertEqual(diff["mismatches"][0]["candidate_id"], "s_tr_lo1_fracture_01")
        self.assertEqual(diff["mismatches"][0]["field"], "断裂模式")
        self.assertEqual(diff["mismatches"][0]["rereview_value"], "韧性断裂")

    def test_single_read_snapshot_consistency_across_atomic_replace(self) -> None:
        # Version 1: only s_tr_lo1_fracture_01 confirmed.
        self.ws.append_revision("s_tr_lo1_fracture_01", status="confirmed")
        reviews_path = (self.root / "data/subvideo-review/reviews.json").resolve()
        v1_bytes = reviews_path.read_bytes()
        v1_sha = hashlib.sha256(v1_bytes).hexdigest()

        # Prepare version 2 bytes (adding s_tr_lo2_fracture_01) in a separate temp file.
        v2_file = self.out_root / "reviews_v2.json"
        self.ws.append_revision("s_tr_lo2_fracture_01", status="confirmed", target_path=v2_file)
        v2_bytes = v2_file.read_bytes()
        # Restore disk to version 1 before calling load_snapshot.
        reviews_path.write_bytes(v1_bytes)

        read_count = 0
        orig_read_bytes = Path.read_bytes

        def hooked_read_bytes(p: Path) -> bytes:
            nonlocal read_count
            data = orig_read_bytes(p)
            if p.resolve() == reviews_path:
                read_count += 1
                # Atomically swap reviews.json to version 2 right after the first read!
                tmp_swap = reviews_path.with_suffix(".swap")
                tmp_swap.write_bytes(v2_bytes)
                os.replace(tmp_swap, reviews_path)
            return data

        with mock.patch.object(Path, "read_bytes", hooked_read_bytes):
            ctx = cov.load_snapshot(self.root)

        self.assertEqual(read_count, 1)
        self.assertEqual(ctx.reviews_sha256, v1_sha)
        self.assertEqual(ctx.total_revisions, 1)
        self.assertEqual(ctx.records["s_tr_lo1_fracture_01"].review_status, "confirmed")
        self.assertEqual(ctx.records["s_tr_lo2_fracture_01"].review_status, "unreviewed")

        # Default baseline resolution in build_drift_diff reuses ctx.revisions without re-reading disk!
        sample_doc = cov.build_drift_sample(ctx, scope="fold_0_train", count=1, seed=20261201, blind=True)
        sample_path = self.out_root / "snap_sample.json"
        sample_path.write_text(json.dumps(sample_doc, ensure_ascii=False), encoding="utf-8")
        rr_path = self.out_root / "snap_rr.json"
        rr_path.write_text(json.dumps({"s_tr_lo1_fracture_01": make_labels()}, ensure_ascii=False), encoding="utf-8")
        diff = cov.build_drift_diff(ctx, sample_path=sample_path, rereview_path=rr_path)
        self.assertEqual(diff["inputs"]["baseline_reviews_sha256"], v1_sha)
        self.assertEqual(diff["coverage"]["compared_clips"], 1)

    def test_output_guard_rejects_hardlink_and_symlink_dotdot_traversal(self) -> None:
        self.ws.append_revision("s_tr_lo1_fracture_01", status="confirmed")
        reviews_path = self.root / "data/subvideo-review/reviews.json"
        orig_bytes = reviews_path.read_bytes()

        # 1) Hard link to reviews.json placed outside data/ MUST be refused even with --overwrite!
        hl_path = self.out_root / "hardlink_reviews.json"
        os.link(reviews_path, hl_path)
        rc_hl = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--output-json",
                str(hl_path),
                "--overwrite",
            ]
        )
        self.assertEqual(rc_hl, 2)
        self.assertEqual(reviews_path.read_bytes(), orig_bytes)

        # 2) Symlink ancestor + '..' traversal escaping into data/ MUST be refused even with --overwrite!
        sym_sub = self.out_root / "sym_to_review_dir"
        sym_sub.symlink_to(self.root / "data/subvideo-review")
        traversal_path = f"{sym_sub}/../subvideo-review/reviews.json"
        rc_trav = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--output-json",
                traversal_path,
                "--overwrite",
            ]
        )
        self.assertEqual(rc_trav, 2)
        self.assertEqual(reviews_path.read_bytes(), orig_bytes)

        # 3) Any '..' component in output path is refused fail-closed.
        plain_dotdot = f"{self.out_root}/sub/../escaped.json"
        rc_dd = cov.main(
            [
                "coverage",
                "--project-root",
                str(self.root),
                "--output-json",
                plain_dotdot,
            ]
        )
        self.assertEqual(rc_dd, 2)
        self.assertFalse((self.out_root / "escaped.json").exists())

    def test_recommend_pre_same_start_varying_end_real_manifest_shape(self) -> None:
        # Build a realistic source whose first 5 pre windows share start_time=0.0 with growing end_time
        # (matching real manifest video_0001_pre_01..05) plus two distinct later windows.
        windows = [
            ("v_real_pre_01", 0.0, 2.0),
            ("v_real_pre_02", 0.0, 3.0),
            ("v_real_pre_03", 0.0, 5.0),
            ("v_real_pre_04", 0.0, 10.0),
            ("v_real_pre_05", 0.0, 20.0),
            ("v_real_pre_06", 25.0, 35.0),
            ("v_real_pre_07", 40.0, 42.0),
        ]

        def make_rec(cid: str, st: float, et: float, seq: int, status: str = "unreviewed") -> cov.CandidateRecord:
            return cov.CandidateRecord(
                candidate_id=cid,
                source_id="v_real",
                source_type="real",
                scope="development",
                folds={"0": "train", "1": "train", "2": "val"},
                role="pre",
                width=222,
                height=296,
                width_band="w_200_400",
                clip_sha256="0" * 64,
                manifest_sha256="1" * 64,
                review_subject_sha256="2" * 64,
                sequence=seq,
                start_frame=int(st * 30),
                end_frame=int(et * 30),
                start_time=st,
                end_time=et,
                duration=et - st,
                is_dec007_excluded=False,
                is_test=False,
                review_status=status,
                latest_revision=None,
                matched_revision_count=0,
                isolated_revision_count=0,
                flat_labels=None,
            )

        # Case A: 0 confirmed, k=3 -> picks earliest (0-2s), non-overlapping mid (25-35s), latest (40-42s).
        recs_empty = [make_rec(cid, st, et, i + 1) for i, (cid, st, et) in enumerate(windows)]
        picked_3 = [r.candidate_id for _, r in cov._select_temporally_spread(recs_empty, 3)]
        self.assertEqual(picked_3, ["v_real_pre_01", "v_real_pre_06", "v_real_pre_07"])

        # Case B: 0-2s already confirmed, k=2 -> prefers non-overlapping 25-35s & 40-42s over 0-3s/0-5s!
        recs_conf = [
            make_rec(cid, st, et, i + 1, status="confirmed" if i == 0 else "unreviewed")
            for i, (cid, st, et) in enumerate(windows)
        ]
        picked_2 = [r.candidate_id for _, r in cov._select_temporally_spread(recs_conf, 2)]
        self.assertEqual(picked_2, ["v_real_pre_06", "v_real_pre_07"])

        # Case C: 0 confirmed, k=2 on [0,10], [1,2], [8,12] -> initializes pair by max interval distance
        # so it picks non-overlapping ([1,2], [8,12]) instead of overlapping ([0,10], [8,12]).
        overlap_recs = [
            make_rec("v_ov_pre_01", 0.0, 10.0, 1),
            make_rec("v_ov_pre_02", 1.0, 2.0, 2),
            make_rec("v_ov_pre_03", 8.0, 12.0, 3),
        ]
        picked_ov = [r.candidate_id for _, r in cov._select_temporally_spread(overlap_recs, 2)]
        self.assertEqual(picked_ov, ["v_ov_pre_02", "v_ov_pre_03"])

    def test_output_guard_catches_toctou_ancestor_symlink_swap_and_preserves_0600_mode(self) -> None:
        # 1) Deterministic TOCTOU ancestor symlink swap between path validation and directory open.
        data_victim = self.root / "data/subvideo-review/unlisted_victim.json"
        data_victim.parent.mkdir(parents=True, exist_ok=True)
        victim_bytes = b'{"do_not_touch": true}\n'
        data_victim.write_bytes(victim_bytes)

        mid_dir = self.out_root / "mid_parent"
        leaf_dir = mid_dir / "subvideo-review"
        leaf_dir.mkdir(parents=True)
        target = leaf_dir / "unlisted_victim.json"

        orig_open_verified = cov._open_verified_dir_fd

        def swap_then_open(directory: Path, *, project_root: Path, create: bool) -> int:
            # Swap mid_dir to a symlink pointing to root/data right after _assert_safe_output_path succeeded!
            leaf_dir.rmdir()
            mid_dir.rmdir()
            mid_dir.symlink_to(self.root / "data")
            return orig_open_verified(directory, project_root=project_root, create=create)

        with mock.patch.object(cov, "_open_verified_dir_fd", side_effect=swap_then_open):
            with self.assertRaises(InputError):
                cov.safe_write_text(
                    target,
                    "SHOULD_NOT_WRITE\n",
                    project_root=self.root,
                    protected_inputs=frozenset(),
                    overwrite=True,
                )
        self.assertEqual(data_victim.read_bytes(), victim_bytes)

        # 2) Overwriting an existing 0600 report MUST succeed and NEVER widen permissions under umask 022.
        private_report = self.out_root / "private_unblind_sample.json"
        private_report.write_text('{"old": true}\n', encoding="utf-8")
        os.chmod(private_report, 0o600)
        old_umask = os.umask(0o022)
        try:
            cov.safe_write_text(
                private_report,
                '{"updated": true}\n',
                project_root=self.root,
                protected_inputs=frozenset(),
                overwrite=True,
            )
        finally:
            os.umask(old_umask)
        self.assertEqual(private_report.read_text(encoding="utf-8"), '{"updated": true}\n')
        self.assertEqual(stat.S_IMODE(private_report.stat().st_mode), 0o600)

        # 3) Overwriting an existing 0644 report under stricter umask 077 MUST tighten output to 0600!
        public_report = self.out_root / "public_to_private_sample.json"
        public_report.write_text('{"blind": true}\n', encoding="utf-8")
        os.chmod(public_report, 0o644)
        old_umask = os.umask(0o077)
        try:
            cov.safe_write_text(
                public_report,
                '{"blind": false}\n',
                project_root=self.root,
                protected_inputs=frozenset(),
                overwrite=True,
            )
        finally:
            os.umask(old_umask)
        self.assertEqual(public_report.read_text(encoding="utf-8"), '{"blind": false}\n')
        self.assertEqual(stat.S_IMODE(public_report.stat().st_mode), 0o600)

    def test_drift_diff_requires_nonempty_matching_manifest_sha256(self) -> None:
        self.ws.append_revision("s_tr_lo1_fracture_01", status="confirmed", labels=make_labels(**{"断裂状态": "发生断裂"}))
        ctx = cov.load_snapshot(self.root)
        sample_unblind = cov.build_drift_sample(ctx, scope="fold_0_train", count=1, seed=20261201, blind=False)
        rr_path = self.out_root / "msha_rr.json"
        rr_path.write_text(json.dumps({"s_tr_lo1_fracture_01": make_labels(**{"断裂状态": "发生断裂"})}), encoding="utf-8")

        # Valid matching manifest_sha256 succeeds.
        ok_path = self.out_root / "msha_ok.json"
        ok_path.write_text(json.dumps(sample_unblind, ensure_ascii=False), encoding="utf-8")
        diff_ok = cov.build_drift_diff(ctx, sample_path=ok_path, rereview_path=rr_path)
        self.assertEqual(diff_ok["coverage"]["compared_clips"], 1)

        # Missing, null, and mismatched manifest_sha256 MUST all be rejected fail-closed!
        cases = []
        s_missing = copy.deepcopy(sample_unblind)
        del s_missing["inputs"]["manifest_sha256"]
        cases.append(("missing", s_missing))

        s_null = copy.deepcopy(sample_unblind)
        s_null["inputs"]["manifest_sha256"] = None
        cases.append(("null", s_null))

        s_mismatch = copy.deepcopy(sample_unblind)
        s_mismatch["inputs"]["manifest_sha256"] = "9" * 64
        cases.append(("mismatch", s_mismatch))

        for name, payload in cases:
            p = self.out_root / f"msha_{name}.json"
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with self.subTest(case=name):
                with self.assertRaisesRegex(InputError, "manifest_sha256"):
                    cov.build_drift_diff(ctx, sample_path=p, rereview_path=rr_path)


if __name__ == "__main__":
    unittest.main()
