"""Deterministic synthetic 40-ticket backlog generator (seed=42) for Definition of X."""

from __future__ import annotations

import random
from typing import Any


DEFECT_RATES: dict[str, float] = {
    "missing_url": 0.40,
    "stub_description": 0.35,
    "missing_visual": 0.35,
    "missing_ac": 0.20,
    "missing_estimate": 0.15,
    "missing_tests": 0.15,
    "missing_pr": 0.10,
    "leftover_todo": 0.15,
    "missing_env": 0.20,
    "missing_rollback": 0.25,
    "missing_signoff": 0.30,
    "missing_date": 0.25,
}


def generate_synthetic_backlog(count: int = 40, seed: int = 42) -> list[dict[str, Any]]:
    """Build a reproducible synthetic enterprise web backlog with seeded boundary defects."""
    rng = random.Random(seed)
    tickets: list[dict[str, Any]] = []

    for i in range(1, count + 1):
        tid = f"WEB-{100 + i}"
        stub = rng.random() < DEFECT_RATES["stub_description"]
        no_url = rng.random() < DEFECT_RATES["missing_url"]
        no_vis = rng.random() < DEFECT_RATES["missing_visual"]
        no_ac = rng.random() < DEFECT_RATES["missing_ac"]
        no_est = rng.random() < DEFECT_RATES["missing_estimate"]
        no_tests = rng.random() < DEFECT_RATES["missing_tests"]
        no_pr = rng.random() < DEFECT_RATES["missing_pr"]
        has_todo = rng.random() < DEFECT_RATES["leftover_todo"]
        no_env = rng.random() < DEFECT_RATES["missing_env"]
        no_rb = rng.random() < DEFECT_RATES["missing_rollback"]
        no_sign = rng.random() < DEFECT_RATES["missing_signoff"]
        no_date = rng.random() < DEFECT_RATES["missing_date"]

        desc = (
            "Fix component."
            if stub
            else f"Align header navigation spacing across desktop and mobile viewports for component block {i}."
        )
        diff_notes = "Pending edge cleanup TODO before sprint end" if has_todo else "Clean PR verified locally"

        tickets.append({
            "ticket_id": tid,
            "description": desc,
            "diff_notes": diff_notes,
            "acceptance_criteria": [] if no_ac else ["Desktop header aligns at 1280px", "Mobile drawer toggles cleanly"],
            "target_url": "" if no_url else f"https://dev.example.com/section-{i}",
            "estimate_hours": 0 if no_est else rng.choice([2, 4, 8]),
            "visual_ref": "" if no_vis else f"node-id=10{i}-44",
            "tests_ref": "" if no_tests else f"tests/test_block_{i}.py",
            "pr_link": "" if no_pr else f"https://git.example.com/org/web/pull/{200 + i}",
            "deployed_env": "" if no_env else rng.choice(["dev", "staging"]),
            "rollback_note": "" if no_rb else f"Revert release tag rel-web-{100 + i}",
            "uat_signoff": "" if no_sign else f"Reviewer-{i % 4 + 1}",
            "uat_signoff_date": "" if no_date else f"2026-11-{(i % 20) + 1:02d}",
        })

    return tickets
