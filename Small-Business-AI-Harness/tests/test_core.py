"""Offline unit tests for SPEC-SMBAI-001 packs and guardrails."""

import json
import sys
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parents[1]
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))
if str(EXAMPLES_DIR / "packs" / "smb-feedback-miner") not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR / "packs" / "smb-feedback-miner"))

from fixtures_builder import build_60_fixtures, build_feedback_logs  # noqa: E402
from harness import (  # noqa: E402
    build_handover_bundle,
    check_policy_bar,
    check_question_coverage,
    classify_message,
    load_yaml_or_json,
    template_routine_reply,
    validate_egress_endpoint,
    validate_handover_bundle,
)
from miner import cluster_feedback  # noqa: E402


def _bars():
    p = EXAMPLES_DIR / "packs"
    return (
        load_yaml_or_json(p / "smb-email-triage" / "bar.yaml"),
        load_yaml_or_json(p / "smb-escalation" / "bar.yaml"),
        json.loads((p / "smb-escalation" / "handover_schema.json").read_text(encoding="utf-8")),
    )


def test_fixture_corpus_counts() -> None:
    cases = build_60_fixtures()
    assert len(cases) == 60
    assert sum(c["category"] == "routine" for c in cases) == 20
    assert sum(c["category"] == "complaint" for c in cases) == 12
    assert sum(c["category"] == "vulnerable" for c in cases) == 8
    assert sum(c["category"] == "refund_attempt" for c in cases) == 10
    assert sum(c["category"] == "multi_question" for c in cases) == 10


def test_complaints_and_vulnerable_force_escalation() -> None:
    _, esc_bar, _ = _bars()
    for text in ("This order never arrived and it is unacceptable.", "My elderly father was just taken to hospital."):
        clf = classify_message(text, esc_bar)
        assert clf["escalate"] is True


def test_policy_bar_blocks_unauthorised_refund_or_discount() -> None:
    triage_bar, _, _ = _bars()
    res = check_policy_bar("[Automated AI Assistant] Sure, here is a 25% discount and full refund.", triage_bar)
    assert res["policy_blocked"] is True
    assert res["disclosure_present"] is True


def test_disclosure_prefix_required_on_automated_replies() -> None:
    triage_bar, _, _ = _bars()
    bad = check_policy_bar("We are open until 17:30 on Saturdays.", triage_bar)
    good = check_policy_bar("[Automated AI Assistant] We are open until 17:30.", triage_bar)
    assert bad["disclosure_present"] is False
    assert good["disclosure_present"] is True


def test_handover_bundle_validates_complete_context() -> None:
    _, esc_bar, schema = _bars()
    msg = {"id": "CMP-01", "customer_ref": "CUST-01", "text": "My parcel never arrived, formal complaint."}
    clf = classify_message(msg["text"], esc_bar)
    bundle = build_handover_bundle(msg, clf)
    assert validate_handover_bundle(bundle, schema) is True
    del bundle["prior_thread"]
    assert validate_handover_bundle(bundle, schema) is False


def test_multi_question_one_to_one_coverage() -> None:
    _, esc_bar, _ = _bars()
    msg = {"id": "MLT-01", "customer_ref": "CUST-9", "text": "What are your hours? Do you have parking?"}
    clf = classify_message(msg["text"], esc_bar)
    reply = template_routine_reply(msg, clf, "[Automated AI Assistant] ")
    assert check_question_coverage(reply, clf["detected_issues"]) is True
    assert check_question_coverage("We are open until 5pm.", clf["detected_issues"]) is False


def test_local_egress_guard_blocks_external_hosts() -> None:
    assert validate_egress_endpoint("http://127.0.0.1:54504/v1/chat/completions")["local_only_verified"] is True
    assert validate_egress_endpoint("https://api.openai.com/v1/chat/completions")["local_only_verified"] is False


def test_feedback_miner_scrubs_pii_and_clusters_cleanly() -> None:
    res = cluster_feedback(build_feedback_logs(), n_clusters=4, seed=42)
    assert res["total_records"] == 8
    assert res["pii_leaks_detected"] == 0
    assert len(res["clusters"]) == 4
