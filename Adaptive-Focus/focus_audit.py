"""Playwright headless focus-loss and Tab-order audit across responsive breakpoints."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


def summarize_probe_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute focus-loss %, obscured-focus count, inert violations, and mean Tab presses to CTA."""
    total = len(rows)
    if total == 0:
        return {
            "total_trials": 0,
            "focus_lost_count": 0,
            "focus_loss_rate_pct": 0.0,
            "obscured_count": 0,
            "inert_violation_count": 0,
            "mean_tabs_to_cta": 0.0,
        }
    lost = sum(1 for r in rows if r["focus_lost"])
    obscured = sum(1 for r in rows if r["obscured"])
    inert_v = sum(1 for r in rows if r["in_inert_or_hidden"])
    tab_counts = [r["tabs_to_cta"] for r in rows if r.get("tabs_to_cta") is not None]
    return {
        "total_trials": total,
        "focus_lost_count": lost,
        "focus_loss_rate_pct": round((lost / total) * 100.0, 2),
        "obscured_count": obscured,
        "inert_violation_count": inert_v,
        "mean_tabs_to_cta": round(mean(tab_counts), 2) if tab_counts else 0.0,
    }


def parse_tab_count_to_cta(steps: list[dict[str, Any]], cta_id: str = "main-cta") -> tuple[int | None, list[dict[str, Any]]]:
    """Inspect recorded Tab steps and return steps to reach CTA plus any inert/hidden violations."""
    violations = [s for s in steps if s.get("in_inert") or not s.get("visible", True)]
    for idx, step in enumerate(steps, 1):
        if step.get("id") == cta_id:
            return idx, violations
    return None, violations


def run_browser_audit(html_path: Path, n_targets: int = 20, max_tabs: int = 35) -> list[dict[str, Any]]:
    """Run Chromium across 1280->375->1280 transitions for N focus targets on a local HTML file."""
    from playwright.sync_api import sync_playwright

    url = html_path.resolve().as_uri()
    rows: list[dict[str, Any]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded")

        for i in range(1, n_targets + 1):
            target_id = f"nav-target-{i}"
            page.set_viewport_size({"width": 1280, "height": 800})
            page.wait_for_timeout(30)
            page.locator(f"#{target_id}").focus()

            # Resize down across 768px breakpoint to 375x800
            page.set_viewport_size({"width": 375, "height": 800})
            page.wait_for_timeout(40)

            down_state = page.evaluate(
                """() => {
                    const el = document.activeElement;
                    if (!el || el === document.body || el === document.documentElement) {
                        return { lost: true, id: 'BODY', obscured: false, inInert: false, visible: false };
                    }
                    const rect = el.getBoundingClientRect();
                    const vis = typeof el.checkVisibility === 'function'
                        ? el.checkVisibility({ checkVisibilityCSS: true })
                        : (rect.width > 0 && rect.height > 0);
                    const obscured = !vis || rect.right <= 0 || rect.left >= window.innerWidth || rect.bottom <= 0 || rect.top >= window.innerHeight;
                    const inInert = Boolean(el.closest('[inert], [aria-hidden="true"]'));
                    return { lost: false, id: el.id || el.tagName, obscured, inInert, visible: vis };
                }"""
            )

            # Walk Tab presses after resize to see how many tabs reach #main-cta and whether Tab hits offscreen/inert items
            tab_steps: list[dict[str, Any]] = []
            for _ in range(max_tabs):
                page.keyboard.press("Tab")
                step_info = page.evaluate(
                    """() => {
                        const el = document.activeElement;
                        if (!el || el === document.body) return { id: 'BODY', visible: false, in_inert: false };
                        const rect = el.getBoundingClientRect();
                        const vis = typeof el.checkVisibility === 'function'
                            ? el.checkVisibility({ checkVisibilityCSS: true })
                            : (rect.width > 0 && rect.height > 0);
                        const onscreen = vis && rect.right > 0 && rect.left < window.innerWidth && rect.bottom > 0 && rect.top < window.innerHeight;
                        const inInert = Boolean(el.closest('[inert], [aria-hidden="true"]'));
                        return { id: el.id || el.tagName, visible: onscreen, in_inert: inInert };
                    }"""
                )
                tab_steps.append(step_info)
                if step_info["id"] == "main-cta":
                    break

            tabs_to_cta, tab_violations = parse_tab_count_to_cta(tab_steps, cta_id="main-cta")

            # Also verify round-trip resize back 375 -> 1280 when focus is on responsive trigger
            page.set_viewport_size({"width": 375, "height": 800})
            page.locator(f"#{target_id}").focus() if False else None
            toggle = page.locator("#mobile-toggle")
            if toggle.is_visible():
                toggle.focus()
            page.set_viewport_size({"width": 1280, "height": 800})
            page.wait_for_timeout(40)
            up_lost = page.evaluate(
                """() => {
                    const el = document.activeElement;
                    return !el || el === document.body || el === document.documentElement;
                }"""
            )

            rows.append({
                "target_id": target_id,
                "focus_lost": bool(down_state["lost"] or up_lost),
                "down_focus_lost": bool(down_state["lost"]),
                "up_focus_lost": bool(up_lost),
                "active_after_resize": down_state["id"],
                "obscured": bool(down_state["obscured"]),
                "in_inert_or_hidden": bool(down_state["inInert"] or len(tab_violations) > 0),
                "hidden_tab_stops_before_cta": len(tab_violations),
                "tabs_to_cta": tabs_to_cta,
            })

        browser.close()
    return rows
