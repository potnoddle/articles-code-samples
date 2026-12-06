"""Runs unit tests and 4-gate backlog audit, writing results/audit_manifest.json."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPERIMENTS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENTS_DIR / "results"
TESTS_DIR = EXPERIMENTS_DIR / "tests"

if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from fixtures import DEFECT_RATES, generate_synthetic_backlog  # noqa: E402
from gates import summarize_backlog  # noqa: E402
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


def main() -> None:
    tests = run_tests()
    if tests["failures"]:
        raise RuntimeError(f"Tests failed: {tests['failures']}")

    backlog = generate_synthetic_backlog(count=40, seed=42)
    summary = summarize_backlog(backlog)

    manifest = {
        "spec": "SPEC-DOX-001",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "synthetic_backlog_40_seed_42",
        "configured_defect_rates": DEFECT_RATES,
        "unit_tests": tests,
        "code_sha256": {
            "gates.py": sha256_file(EXPERIMENTS_DIR / "gates.py"),
            "fixtures.py": sha256_file(EXPERIMENTS_DIR / "fixtures.py"),
        },
        "audit_summary": summary,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"tests_passed": tests["passed"], "audit_summary": summary}, indent=2))


if __name__ == "__main__":
    main()
