"""End-to-end Playwright and unit test runner writing results/audit_manifest.json."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPERIMENTS_DIR = Path(__file__).resolve().parent
DEMO_DIR = EXPERIMENTS_DIR / "demo"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
TESTS_DIR = EXPERIMENTS_DIR / "tests"

if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from focus_audit import run_browser_audit, summarize_probe_results  # noqa: E402
import test_core  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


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


def main() -> None:
    tests = run_tests()
    if tests["failures"]:
        raise RuntimeError(f"Tests failed: {tests['failures']}")

    broken_path = DEMO_DIR / "broken.html"
    fixed_path = DEMO_DIR / "fixed.html"

    broken_rows = run_browser_audit(broken_path, n_targets=20, max_tabs=35)
    fixed_rows = run_browser_audit(fixed_path, n_targets=20, max_tabs=35)

    manifest = {
        "spec": "SPEC-A11Y-FOCUS-001",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "viewport_transition": "1280x800 -> 375x800 -> 1280x800",
        "targets_per_page": 20,
        "unit_tests": tests,
        "demo_sha256": {
            "broken.html": sha256_file(broken_path),
            "fixed.html": sha256_file(fixed_path),
        },
        "broken": summarize_probe_results(broken_rows),
        "fixed": summarize_probe_results(fixed_rows),
        "trials": {
            "broken": broken_rows,
            "fixed": fixed_rows,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "tests_passed": tests["passed"],
                "broken": manifest["broken"],
                "fixed": manifest["fixed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
