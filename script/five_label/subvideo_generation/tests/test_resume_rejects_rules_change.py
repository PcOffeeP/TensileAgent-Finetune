"""R3: a different generation rule set is a different batch."""
from __future__ import annotations

import pytest

from script.five_label.subvideo_generation.tests.rules_support import rules_module


def _drift(rules, monkeypatch, **changes):
    """Change one rule value and make sure the digest really moved."""
    drifted = dict(rules.registry(), **changes)
    monkeypatch.setattr(rules, "registry", lambda: drifted)
    if hasattr(rules.digest, "cache_clear"):
        rules.digest.cache_clear()
    return drifted


def test_resume_refuses_a_changed_window_policy(project, monkeypatch):
    root, g, descriptions, encoded = project
    manifest = g.run(root, plan_only=True, verification="full")
    assert "rules" in manifest["identity"], (
        "identity must record the rules registry as {digest, fields}")
    recorded = manifest["identity"]["rules"]["digest"]
    rules = rules_module()
    drifted = _drift(rules, monkeypatch, window_seconds=25)

    assert rules.registry() == drifted
    assert rules.digest() != recorded, (
        "the patched registry must produce a different digest, otherwise the "
        "identity cannot record the rule set at all")
    manifest_path = root / "data/sub_video/manifest.json"
    before = manifest_path.read_bytes()

    with pytest.raises(g.base.PilotError) as caught:
        g.run(root, resume=True, verification="full")

    assert "rules digest differs" in str(caught.value), (
        f"a changed rule set must be named explicitly, got: {caught.value}")
    assert manifest_path.read_bytes() == before, "a refused resume must not rewrite the batch"
    assert not encoded, "a refused resume must not encode anything"


def test_resume_refuses_a_changed_coverage_criterion(project, monkeypatch):
    """The criterion string alone decides which sources get which windows."""
    root, g, descriptions, encoded = project
    manifest = g.run(root, plan_only=True, verification="full")
    recorded = manifest["identity"]["rules"]["digest"]
    rules = rules_module()
    patched = "video_id in coverage_ids"

    monkeypatch.setitem(rules.STRATEGY_RULE, "coverage", patched)

    assert rules.registry()["coverage_rule"] == patched
    assert rules.digest() != recorded, (
        "the identity digest must follow the criterion the registry publishes")
    manifest_path = root / "data/sub_video/manifest.json"
    before = manifest_path.read_bytes()

    with pytest.raises(g.base.PilotError) as caught:
        g.run(root, resume=True, verification="full")

    assert "rules digest differs" in str(caught.value), (
        f"a changed coverage criterion must be named explicitly, got: {caught.value}")
    assert manifest_path.read_bytes() == before, "a refused resume must not rewrite the batch"
    assert not encoded, "a refused resume must not encode anything"


def test_frozen_pre_retirement_batch_with_retired_virtual_rules_still_audits_and_resumes(project, monkeypatch):
    """Frozen real batches written before retiring virtual_* rules stay verifiable and resumable,
    while any real rule drift or tampered legacy constant is still rejected."""
    import hashlib
    import json

    root, g, descriptions, encoded = project
    manifest = g.run(root, plan_only=False, verification="basic")
    manifest_path = root / "data/sub_video/manifest.json"
    rules = rules_module()
    legacy_fields = dict(manifest["identity"]["rules"]["fields"], **rules._RETIRED_VIRTUAL_RULE_FIELDS)
    legacy_digest = hashlib.sha256(
        json.dumps(legacy_fields, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert legacy_digest != rules.digest()
    manifest["identity"]["rules"] = {"digest": legacy_digest, "fields": legacy_fields}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 1. Exact frozen batch passes audit and resume.
    g.audit_batch(root, root / "data/sub_video")
    resumed = g.run(root, plan_only=False, resume=True, verification="basic")
    assert resumed["identity"]["rules"]["digest"] == legacy_digest

    # 2. Tampering with a retired constant fails closed.
    bad_fields = dict(legacy_fields, virtual_step_seconds=10)
    bad_digest = hashlib.sha256(
        json.dumps(bad_fields, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest["identity"]["rules"] = {"digest": bad_digest, "fields": bad_fields}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(g.base.PilotError, match="rules digest differs"):
        g.audit_batch(root, root / "data/sub_video")

    # 3. Restore valid legacy manifest, then drift a real rule -> must still reject.
    manifest["identity"]["rules"] = {"digest": legacy_digest, "fields": legacy_fields}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _drift(rules, monkeypatch, window_seconds=25)
    with pytest.raises(g.base.PilotError, match="rules digest differs"):
        g.run(root, resume=True, verification="basic")


def test_resume_refuses_a_changed_special_rule(project, monkeypatch):
    root, g, descriptions, encoded = project
    manifest = g.run(root, plan_only=True, verification="full")
    assert "rules" in manifest["identity"], (
        "identity must record the rules registry as {digest, fields}")
    recorded = manifest["identity"]["rules"]["digest"]
    rules = rules_module()
    _drift(rules, monkeypatch, special_anchor_frames=[727, 729])

    assert rules.digest() != recorded

    with pytest.raises(g.base.PilotError) as caught:
        g.run(root, resume=True, verification="full")

    assert "rules digest differs" in str(caught.value)
    assert not encoded
