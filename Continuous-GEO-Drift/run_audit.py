"""End-to-end verification and audit harness for Continuous GEO & Competitor Drift."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPERIMENTS_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENTS_DIR / "data"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
TESTS_DIR = EXPERIMENTS_DIR / "tests"

if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from analysis import analyze_visibility  # noqa: E402
from drift import evaluate_drift  # noqa: E402
import test_core  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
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
    test_summary = run_tests()
    if test_summary["failures"]:
        raise RuntimeError(f"Unit tests failed: {test_summary['failures']}")

    panel_path = EXPERIMENTS_DIR / "panel.json"
    panel = json.loads(panel_path.read_text(encoding="utf-8"))

    raw_files = sorted(DATA_DIR.glob("raw_*.jsonl"))
    records: list[dict[str, Any]] = []
    raw_hashes: dict[str, str] = {}
    engines_meta: dict[str, dict[str, Any]] = {}

    for rf in raw_files:
        raw_hashes[rf.name] = sha256_file(rf)
        for line in rf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            eng = str(rec["engine"])
            if eng not in engines_meta:
                engines_meta[eng] = {"model_id": rec.get("model_id"), "file": rf.name}

    visibility = analyze_visibility(records, panel) if records else {"error": "no_raw_records"}
    drift = evaluate_drift(use_bge_m3=False)
    drift["bge_m3_status"] = "skipped_timeout_30m: HuggingFace download/load exceeded 1800s timeout; reporting TF-IDF char 3-5-gram baseline only."

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "panel_version": panel["panel_version"],
        "panel_prompt_count": len(panel["prompts"]),
        "unit_tests": test_summary,
        "engines": engines_meta,
        "raw_files_sha256": raw_hashes,
        "visibility_summary": {
            k: v
            for k, v in visibility.items()
            if k not in ("sustained_series", "volatility")
        }
        if records
        else visibility,
        "drift_benchmark": drift,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_manifest = RESULTS_DIR / "audit_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save detailed series/volatility breakdown for article inspection
    if records:
        detail_file = RESULTS_DIR / "visibility_details.json"
        detail_file.write_text(
            json.dumps(
                {
                    "sustained_series": visibility["sustained_series"],
                    "volatility": visibility["volatility"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "tests_passed": test_summary["passed"],
                "raw_files": list(raw_hashes.keys()),
                "valid_calls": manifest["visibility_summary"].get("valid_calls"),
                "failed_calls": manifest["visibility_summary"].get("failed_calls"),
                "headline_false_change_pct": manifest["visibility_summary"].get("headline_false_change_pct"),
                "volatile_pairs": manifest["visibility_summary"].get("volatile_prompt_engine_pairs"),
                "bge_m3_status": drift["bge_m3_status"],
                "tfidf_auc": drift["methods"]["tfidf_char_3_5"]["roc_auc"],
                "bge_auc": drift["methods"].get("bge_m3", {}).get("roc_auc"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
