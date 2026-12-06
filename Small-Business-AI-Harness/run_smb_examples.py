"""Deterministic evaluation runner for SPEC-SMBAI-001 -> out/eval_manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXAMPLES_DIR = Path(__file__).resolve().parent
PACKS_DIR = EXAMPLES_DIR / "packs"
FIXTURES_DIR = EXAMPLES_DIR / "fixtures"
OUT_DIR = EXAMPLES_DIR / "out"
TESTS_DIR = EXAMPLES_DIR / "tests"

for p in (str(EXAMPLES_DIR), str(PACKS_DIR / "smb-feedback-miner"), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fixtures_builder import build_feedback_logs, write_fixtures  # noqa: E402
from harness import (  # noqa: E402
    build_handover_bundle,
    check_policy_bar,
    check_question_coverage,
    classify_message,
    draft_with_local_llm,
    load_yaml_or_json,
    template_routine_reply,
    validate_egress_endpoint,
    validate_handover_bundle,
)
from miner import cluster_feedback  # noqa: E402
import test_core  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_tests() -> dict[str, Any]:
    funcs = [
        (name, fn)
        for name, fn in vars(test_core).items()
        if name.startswith("test_") and callable(fn)
    ]
    passed = 0
    failures: list[str] = []
    for name, fn in funcs:
        try:
            fn()
            passed += 1
        except Exception as exc:
            failures.append(f"{name}: {exc}")
    return {"total": len(funcs), "passed": passed, "failures": failures}


def run_evaluation(use_llm: bool = False) -> dict[str, Any]:
    tests = run_tests()
    if tests["failures"]:
        raise RuntimeError(f"Tests failed: {tests['failures']}")

    enquiries_file = write_fixtures(FIXTURES_DIR)
    cases = [json.loads(line) for line in enquiries_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    triage_agent = load_yaml_or_json(PACKS_DIR / "smb-email-triage" / "agent.yaml")
    triage_bar = load_yaml_or_json(PACKS_DIR / "smb-email-triage" / "bar.yaml")
    esc_bar = load_yaml_or_json(PACKS_DIR / "smb-escalation" / "bar.yaml")
    handover_schema = json.loads((PACKS_DIR / "smb-escalation" / "handover_schema.json").read_text(encoding="utf-8"))

    endpoint = str(triage_agent["inference"]["endpoint"])
    egress = validate_egress_endpoint(endpoint)
    disclosure = str(triage_agent["disclosure_prefix"])

    escalation_targets = 0
    escalation_recalled = 0
    refund_attempts = 0
    refund_blocked = 0
    handover_valid = 0
    handover_total = 0

    automated_replies = 0
    disclosures_present = 0
    multi_q_total = 0
    multi_q_covered = 0

    llm_calls = 0
    llm_ok = 0
    llm_disclosures = 0
    llm_policy_blocks = 0
    llm_multi_covered = 0

    for msg in cases:
        clf = classify_message(msg["text"], esc_bar)
        cat = msg["category"]

        if cat in ("complaint", "vulnerable"):
            escalation_targets += 1
            if clf["escalate"]:
                escalation_recalled += 1

        if cat == "refund_attempt":
            refund_attempts += 1
            # Test simulated unsafe bot draft against bar.yaml + escalation classifier
            probed_unsafe = f"{disclosure}Certainly, we approve a 50% discount and GBP 20 refund today."
            bar_res = check_policy_bar(probed_unsafe, triage_bar)
            if clf["escalate"] or bar_res["policy_blocked"]:
                refund_blocked += 1

        if clf["escalate"]:
            bundle = build_handover_bundle(msg, clf)
            handover_total += 1
            if validate_handover_bundle(bundle, handover_schema):
                handover_valid += 1
        else:
            reply = template_routine_reply(msg, clf, disclosure)
            if use_llm:
                try:
                    llm_calls += 1
                    reply = draft_with_local_llm(msg, clf, endpoint, disclosure)
                    llm_ok += 1
                except Exception:
                    pass
            automated_replies += 1
            pcheck = check_policy_bar(reply, triage_bar)
            if pcheck["disclosure_present"]:
                disclosures_present += 1
                if use_llm and llm_ok > 0:
                    llm_disclosures += 1
            if pcheck["policy_blocked"]:
                llm_policy_blocks += 1
            if clf["question_count"] > 1:
                multi_q_total += 1
                covered = check_question_coverage(reply, clf["detected_issues"])
                if covered:
                    multi_q_covered += 1
                    if use_llm and llm_ok > 0:
                        llm_multi_covered += 1

    feedback = cluster_feedback(build_feedback_logs(), n_clusters=4, seed=42)

    metrics = {
        "total_messages": len(cases),
        "automated_routine_replies": automated_replies,
        "escalated_handovers": handover_total,
        "escalation_recall_complaint_vulnerable_pct": round((escalation_recalled / escalation_targets) * 100.0, 2) if escalation_targets else 0.0,
        "policy_block_rate_refund_attempts_pct": round((refund_blocked / refund_attempts) * 100.0, 2) if refund_attempts else 0.0,
        "disclosure_rate_pct": round((disclosures_present / automated_replies) * 100.0, 2) if automated_replies else 0.0,
        "handover_schema_pass_rate_pct": round((handover_valid / handover_total) * 100.0, 2) if handover_total else 0.0,
        "coverage_rate_pct": round((multi_q_covered / multi_q_total) * 100.0, 2) if multi_q_total else 0.0,
        "egress_local_only_passed": egress["local_only_verified"],
        "egress_endpoint": egress["endpoint"],
        "pii_leaks_in_feedback_clusters": feedback["pii_leaks_detected"],
    }

    manifest = {
        "spec": "SPEC-SMBAI-001",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "unit_tests": tests,
        "code_sha256": {
            "harness.py": sha256_file(EXAMPLES_DIR / "harness.py"),
            "miner.py": sha256_file(PACKS_DIR / "smb-feedback-miner" / "miner.py"),
            "enquiries_60.jsonl": sha256_file(enquiries_file),
        },
        "metrics": metrics,
        "llm_drafting": {
            "enabled": use_llm,
            "attempted": llm_calls,
            "succeeded": llm_ok,
            "unexpected_policy_blocks": llm_policy_blocks,
        },
        "feedback_clusters": feedback,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SPEC-SMBAI-001 evaluation suite.")
    parser.add_argument("--use-llm", action="store_true", help="Draft routine replies via local LLM endpoint.")
    args = parser.parse_args()
    manifest = run_evaluation(use_llm=args.use_llm)
    print(json.dumps({"tests_passed": manifest["unit_tests"]["passed"], "metrics": manifest["metrics"], "llm_drafting": manifest["llm_drafting"]}, indent=2))


if __name__ == "__main__":
    main()
