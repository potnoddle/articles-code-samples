"""Offline CPU unit tests for 4-gate Definition of X linter."""

from fixtures import generate_synthetic_backlog
from gates import check_doa, check_dod, check_dodr, check_dor, evaluate_ticket, summarize_backlog


def _clean_ticket() -> dict:
    return {
        "ticket_id": "WEB-999",
        "description": "Update Optimizely header navigation block spacing across mobile breakpoints cleanly.",
        "diff_notes": "Clean build",
        "acceptance_criteria": ["Mobile breakpoint matches design token"],
        "target_url": "https://dev.example.com/header",
        "estimate_hours": 4,
        "visual_ref": "node-id=101-12",
        "tests_ref": "tests/header.spec.ts",
        "pr_link": "https://git.example.com/pull/42",
        "deployed_env": "staging",
        "rollback_note": "Revert container tag web-42",
        "uat_signoff": "QA Lead",
        "uat_signoff_date": "2026-11-15",
    }


def test_clean_ticket_passes_all_four_gates() -> None:
    res = evaluate_ticket(_clean_ticket())
    assert res["all_four_passed"] is True
    assert res["failing_rules"] == []
    assert res["earliest_failed_gate"] is None


def test_dor_catches_missing_url_stub_and_visual() -> None:
    t = _clean_ticket()
    t["description"] = "Fix UI"
    t["target_url"] = ""
    t["visual_ref"] = ""
    checks = check_dor(t)
    assert checks["dor_description_length"] is False
    assert checks["dor_url_present"] is False
    assert checks["dor_visual_or_ref"] is False


def test_dod_flags_todo_marker_and_missing_pr() -> None:
    t = _clean_ticket()
    t["diff_notes"] = "Working hack, TODO remove later"
    t["pr_link"] = ""
    checks = check_dod(t)
    assert checks["dod_no_todo"] is False
    assert checks["dod_pr_linked"] is False


def test_dodr_enforces_env_and_rollback_note() -> None:
    t = _clean_ticket()
    t["deployed_env"] = "local"
    t["rollback_note"] = ""
    checks = check_dodr(t)
    assert checks["dodr_deployed_env"] is False
    assert checks["dodr_rollback_note"] is False


def test_doa_enforces_iso_date_and_approver() -> None:
    t = _clean_ticket()
    t["uat_signoff_date"] = "15/11/2026"
    t["uat_signoff"] = ""
    checks = check_doa(t)
    assert checks["doa_signoff_date"] is False
    assert checks["doa_uat_signoff"] is False


def test_single_dod_misses_upstream_dor_defect() -> None:
    t = _clean_ticket()
    t["target_url"] = ""
    res = evaluate_ticket(t)
    assert res["single_dod_passed"] is True
    assert res["all_four_passed"] is False
    assert res["earliest_failed_gate"] == "DoR"


def test_synthetic_backlog_is_deterministic() -> None:
    b1 = generate_synthetic_backlog(count=40, seed=42)
    b2 = generate_synthetic_backlog(count=40, seed=42)
    assert b1 == b2 and len(b1) == 40
    summary = summarize_backlog(b1)
    assert summary["ticket_count"] == 40
    assert summary["boundary_defects_missed_by_single_dod"] > 0
