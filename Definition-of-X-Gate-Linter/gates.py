"""Deterministic 4-gate Definition of X linter for engineering delivery tickets."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

GATE_ORDER = ("DoR", "DoD", "DoDR", "DoA")


def check_dor(ticket: dict[str, Any]) -> dict[str, bool]:
    """Gate 1: Definition of Ready (Backlog -> Sprint)."""
    desc = str(ticket.get("description") or "").strip()
    ac = ticket.get("acceptance_criteria") or []
    url = str(ticket.get("target_url") or "").strip()
    est = ticket.get("estimate_hours")
    visual = str(ticket.get("visual_ref") or "").strip()
    return {
        "dor_description_length": len(desc) >= 40,
        "dor_acceptance_criteria": isinstance(ac, list) and len([x for x in ac if str(x).strip()]) >= 1,
        "dor_url_present": url.startswith("https://") and len(url) > 10,
        "dor_estimate_present": isinstance(est, (int, float)) and est > 0,
        "dor_visual_or_ref": len(visual) >= 4,
    }


def check_dod(ticket: dict[str, Any]) -> dict[str, bool]:
    """Gate 2: Definition of Done (In Progress -> Pull Request)."""
    tests = str(ticket.get("tests_ref") or "").strip()
    pr = str(ticket.get("pr_link") or "").strip()
    notes = f"{ticket.get('description', '')} {ticket.get('diff_notes', '')}"
    has_todo = bool(re.search(r"\b(?:TODO|FIXME)\b", notes, flags=re.IGNORECASE))
    return {
        "dod_tests_referenced": len(tests) >= 3,
        "dod_pr_linked": pr.startswith("https://") or pr.startswith("PR-"),
        "dod_no_todo": not has_todo,
    }


def check_dodr(ticket: dict[str, Any]) -> dict[str, bool]:
    """Gate 3: Definition of Deployed & Release Ready (PR Merge -> Environment)."""
    env = str(ticket.get("deployed_env") or "").strip().lower()
    rollback = str(ticket.get("rollback_note") or "").strip()
    return {
        "dodr_deployed_env": env in {"dev", "staging", "uat", "prod"},
        "dodr_rollback_note": len(rollback) >= 8,
    }


def check_doa(ticket: dict[str, Any]) -> dict[str, bool]:
    """Gate 4: Definition of Accepted (Deployed -> Client Sign-Off)."""
    signoff = str(ticket.get("uat_signoff") or "").strip()
    date_str = str(ticket.get("uat_signoff_date") or "").strip()
    return {
        "doa_uat_signoff": len(signoff) >= 3,
        "doa_signoff_date": bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str)),
    }


def evaluate_ticket(ticket: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all four gates deterministically and compare against monolithic DoD-only."""
    gate_checks = {
        "DoR": check_dor(ticket),
        "DoD": check_dod(ticket),
        "DoDR": check_dodr(ticket),
        "DoA": check_doa(ticket),
    }
    failing_rules = [
        rule
        for gate in GATE_ORDER
        for rule, ok in gate_checks[gate].items()
        if not ok
    ]
    gate_passed = {gate: all(checks.values()) for gate, checks in gate_checks.items()}
    earliest_failed_gate = next((g for g in GATE_ORDER if not gate_passed[g]), None)
    return {
        "ticket_id": ticket["ticket_id"],
        "gate_passed": gate_passed,
        "gate_checks": gate_checks,
        "failing_rules": failing_rules,
        "earliest_failed_gate": earliest_failed_gate,
        "all_four_passed": all(gate_passed.values()),
        "single_dod_passed": gate_passed["DoD"],
    }


def summarize_backlog(tickets: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-gate pass rates, top failing rules, and single-DoD vs 4-gate catch stats."""
    results = [evaluate_ticket(t) for t in tickets]
    n = len(results)
    rule_fail_counts: Counter[str] = Counter()
    gate_pass_counts: dict[str, int] = {g: 0 for g in GATE_ORDER}
    gate_defect_counts: dict[str, int] = {g: 0 for g in GATE_ORDER}

    single_dod_false_green = 0  # Passed DoD code check, yet failed >=1 boundary gate (DoR/DoDR/DoA)
    early_dor_blocked = 0       # Caught upfront at Gate 1 (DoR) before entering sprint
    late_if_single_dod = 0      # Defects leaking past DoR or ignored entirely without 4-gate audit

    for r in results:
        for g in GATE_ORDER:
            if r["gate_passed"][g]:
                gate_pass_counts[g] += 1
            gate_defect_counts[g] += sum(1 for _, ok in r["gate_checks"][g].items() if not ok)
        for rule in r["failing_rules"]:
            rule_fail_counts[rule] += 1

        if not r["gate_passed"]["DoR"]:
            early_dor_blocked += 1
        if r["single_dod_passed"] and not r["all_four_passed"]:
            single_dod_false_green += 1
        if r["failing_rules"]:
            # Under monolithic DoD, non-DoD defects are discovered late in release/UAT or block sprint work mid-flight
            non_dod_fails = sum(1 for rule in r["failing_rules"] if not rule.startswith("dod_"))
            if non_dod_fails > 0:
                late_if_single_dod += non_dod_fails

    total_defects = sum(rule_fail_counts.values())
    dod_only_defects = gate_defect_counts["DoD"]
    boundary_defects = total_defects - dod_only_defects

    return {
        "ticket_count": n,
        "all_four_passed_count": sum(1 for r in results if r["all_four_passed"]),
        "gate_pass_rates_pct": {
            g: round((gate_pass_counts[g] / n) * 100.0, 2) if n else 0.0
            for g in GATE_ORDER
        },
        "gate_defect_counts": gate_defect_counts,
        "total_defects": total_defects,
        "dod_only_defects": dod_only_defects,
        "boundary_defects_missed_by_single_dod": boundary_defects,
        "boundary_defect_share_pct": round((boundary_defects / total_defects) * 100.0, 2) if total_defects else 0.0,
        "single_dod_false_green_tickets": single_dod_false_green,
        "early_dor_blocked_tickets": early_dor_blocked,
        "non_dod_defects_leaking_late": late_if_single_dod,
        "top_failing_rules": [
            {"rule": rule, "failures": cnt}
            for rule, cnt in rule_fail_counts.most_common()
        ],
    }
