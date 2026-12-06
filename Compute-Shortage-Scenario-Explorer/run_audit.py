"""Run scenario projections + unit tests and write results/audit_manifest.json."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from model import load_assumptions, run_all_scenarios, sensitivity_tornado  # noqa: E402
import test_core  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    test_funcs = [v for k, v in vars(test_core).items() if k.startswith("test_") and callable(v)]
    for fn in test_funcs:
        fn()

    assumptions = load_assumptions()
    scenarios = run_all_scenarios(assumptions)
    tornado = sensitivity_tornado(assumptions, perturbation=0.20, target_quarter_index=11)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "verified_anchors_plus_illustrative_scenario_model",
        "tests_passed": len(test_funcs),
        "test_names": [fn.__name__ for fn in test_funcs],
        "sha256": {
            "model.py": _sha256(ROOT / "model.py"),
            "assumptions.json": _sha256(ROOT / "assumptions.json"),
        },
        "verified_industry_anchors": assumptions["verified_industry_anchors"],
        "scenario_summary": {
            name: {
                "label": data["label"],
                "crossover_quarter": data["crossover_quarter"],
                "q1_2026_reserve_pct": data["reserve_pct"][0],
                "q4_2027_reserve_pct": data["end_2027_q4_reserve_pct"],
                "q4_2028_reserve_pct": data["end_2028_q4_reserve_pct"],
                "bottleneck_sequence_unique": list(dict.fromkeys(data["active_bottleneck"])),
                "spot_usd_range": [
                    min(data["indicative_h100_spot_usd"]),
                    max(data["indicative_h100_spot_usd"]),
                ],
            }
            for name, data in scenarios.items()
        },
        "scenarios": scenarios,
        "sensitivity_tornado": tornado,
    }

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "audit_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"tests_passed={len(test_funcs)} manifest={out_path}")
    for name, s in manifest["scenario_summary"].items():
        print(
            f"  {name}: crossover={s['crossover_quarter']} "
            f"2026Q1={s['q1_2026_reserve_pct']}% "
            f"2027Q4={s['q4_2027_reserve_pct']}% "
            f"2028Q4={s['q4_2028_reserve_pct']}% "
            f"bottlenecks={s['bottleneck_sequence_unique']}"
        )


if __name__ == "__main__":
    main()
