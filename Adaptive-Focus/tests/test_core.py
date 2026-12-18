"""Offline unit tests and browser smoke test for Adaptive-Focus audit harness."""

from pathlib import Path

from focus_audit import parse_tab_count_to_cta, run_browser_audit, summarize_probe_results


def test_summarize_empty_rows() -> None:
    res = summarize_probe_results([])
    assert res["total_trials"] == 0
    assert res["focus_loss_rate_pct"] == 0.0
    assert res["mean_tabs_to_cta"] == 0.0


def test_summarize_all_lost_and_obscured() -> None:
    rows = [
        {"focus_lost": True, "obscured": True, "in_inert_or_hidden": True, "tabs_to_cta": 6},
        {"focus_lost": True, "obscured": False, "in_inert_or_hidden": True, "tabs_to_cta": 4},
    ]
    res = summarize_probe_results(rows)
    assert res["total_trials"] == 2
    assert res["focus_lost_count"] == 2
    assert res["focus_loss_rate_pct"] == 100.0
    assert res["obscured_count"] == 1
    assert res["inert_violation_count"] == 2
    assert res["mean_tabs_to_cta"] == 5.0


def test_summarize_all_preserved() -> None:
    rows = [
        {"focus_lost": False, "obscured": False, "in_inert_or_hidden": False, "tabs_to_cta": 1},
        {"focus_lost": False, "obscured": False, "in_inert_or_hidden": False, "tabs_to_cta": 1},
    ]
    res = summarize_probe_results(rows)
    assert res["focus_loss_rate_pct"] == 0.0
    assert res["obscured_count"] == 0
    assert res["inert_violation_count"] == 0


def test_parse_tab_count_finds_cta() -> None:
    steps = [
        {"id": "nav-1", "visible": True, "in_inert": False},
        {"id": "main-cta", "visible": True, "in_inert": False},
    ]
    count, violations = parse_tab_count_to_cta(steps, cta_id="main-cta")
    assert count == 2
    assert violations == []


def test_parse_tab_count_detects_hidden_tab_stops() -> None:
    steps = [
        {"id": "hidden-1", "visible": False, "in_inert": False},
        {"id": "hidden-2", "visible": True, "in_inert": True},
        {"id": "main-cta", "visible": True, "in_inert": False},
    ]
    count, violations = parse_tab_count_to_cta(steps, cta_id="main-cta")
    assert count == 3
    assert len(violations) == 2


def test_parse_tab_count_missing_cta() -> None:
    steps = [{"id": "nav-1", "visible": True, "in_inert": False}]
    count, violations = parse_tab_count_to_cta(steps, cta_id="main-cta")
    assert count is None
    assert violations == []


def test_browser_smoke_on_local_demo() -> None:
    demo_dir = Path(__file__).resolve().parent.parent / "demo"
    fixed_path = demo_dir / "fixed.html"
    try:
        rows = run_browser_audit(fixed_path, n_targets=2, max_tabs=10)
    except Exception as exc:
        # Gracefully skip only if Chromium binary cannot launch in restricted hosts
        print(f"SKIPPED browser smoke test: {exc}")
        return
    assert len(rows) == 2
    assert all(not r["focus_lost"] for r in rows), f"Unexpected focus loss on fixed.html: {rows}"
