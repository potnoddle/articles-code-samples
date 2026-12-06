"""Offline unit tests for Continuous GEO analysis and drift selection."""

import json
from pathlib import Path

from analysis import (
    analyze_visibility,
    compile_variant_patterns,
    compute_baseline,
    compute_daily_sov,
    detect_sustained_days,
    match_brands,
    prompt_volatility,
)
from drift import build_synthetic_pairs, evaluate_drift, select_best_f1_threshold


def test_variant_matching_case_and_boundaries() -> None:
    patterns = compile_variant_patterns({
        "Starling": ["Starling Bank", "Starling"],
        "Chase UK": ["Chase UK", "Chase"],
    })
    hits = match_brands("starling bank and chase uk beat starlings in practice.", patterns)
    assert hits == {"Starling": 1, "Chase UK": 1}, f"Unexpected hits: {hits}"


def test_sov_math_with_excluded_failures() -> None:
    patterns = compile_variant_patterns({"Starling": ["Starling"], "Monzo": ["Monzo"]})
    records = [
        {"engine": "e1", "day": 1, "ok": True, "response": "Starling has zero FX fees."},
        {"engine": "e1", "day": 1, "ok": True, "response": "Starling and Monzo both support pots."},
        {"engine": "e1", "day": 1, "ok": False, "response": "Monzo failed timeout"},
    ]
    sov = compute_daily_sov(records, patterns, ["Starling", "Monzo"])
    # Valid mentions on day 1: Starling=2, Monzo=1 -> 66.67% vs 33.33%
    assert abs(sov["e1"][1]["Starling"] - 66.67) < 0.05
    assert abs(sov["e1"][1]["Monzo"] - 33.33) < 0.05


def test_baseline_mean_and_sd() -> None:
    mu, sd = compute_baseline([20.0, 22.0, 18.0, 20.0, 21.0, 19.0, 20.0])
    assert abs(mu - 20.0) < 1e-6
    assert abs(sd - 1.291) < 1e-3


def test_sustained_rule_true_case() -> None:
    # 7-day baseline around 20 +- 1.29, then 3 consecutive days around 30 (> ~22.58)
    vals = [20.0, 21.0, 19.0, 20.0, 22.0, 18.0, 20.0, 30.0, 31.0, 29.0, 20.0]
    res = detect_sustained_days(vals, baseline_len=7, k=2.0, min_run=3)
    assert res["windows"] == [(7, 9)], f"Expected sustained window (7,9), got {res}"
    assert res["sustained_indices"] == [7, 8, 9]


def test_sustained_rule_false_single_spike_case() -> None:
    # 1-day or 2-day spike does not confirm under 3+ day rule
    vals = [20.0, 21.0, 19.0, 20.0, 22.0, 18.0, 20.0, 40.0, 20.0, 42.0, 38.0, 20.0]
    res = detect_sustained_days(vals, baseline_len=7, k=2.0, min_run=3)
    assert res["windows"] == []
    assert res["sustained_indices"] == []


def test_jaccard_volatility_flag() -> None:
    volatile = prompt_volatility([{"Starling"}, {"Monzo"}, {"Revolut"}, {"Barclays"}], threshold=0.5)
    stable = prompt_volatility([{"Starling", "Monzo"}, {"Starling", "Monzo"}, {"Starling", "Monzo"}], threshold=0.5)
    assert volatile["volatile"] is True and volatile["mean_jaccard"] == 0.0
    assert stable["volatile"] is False and stable["mean_jaccard"] == 1.0


def test_threshold_selection_and_synthetic_drift_baseline() -> None:
    pairs = build_synthetic_pairs()
    assert len(pairs) == 40
    assert sum(p.label == 0 for p in pairs) == 20
    assert sum(p.label == 1 for p in pairs) == 20
    m = select_best_f1_threshold([0, 0, 1, 1], [0.05, 0.1, 0.4, 0.5])
    assert m["roc_auc"] == 1.0 and m["f1"] == 1.0
    res = evaluate_drift(use_bge_m3=False)
    assert res["methods"]["tfidf_char_3_5"]["roc_auc"] > 0.7
    # Sanity-check analyze_visibility wiring against panel.json
    panel = json.loads((Path(__file__).resolve().parent.parent / "panel.json").read_text(encoding="utf-8"))
    summary = analyze_visibility(
        [
            {"engine": "mock", "day": d, "prompt_id": "DISC-01", "ok": True, "response": "Starling and Monzo" if d != 8 else "Chase UK"}
            for d in range(1, 11)
        ],
        panel,
    )
    assert summary["total_calls"] == 10
    assert summary["delta_window"] == "days 8-10 (post-baseline)"
    assert summary["single_day_deltas_over_10pts"] > 0
    assert summary["headline_false_change_pct"] == 100.0


def test_prompt_level_lineup_change_and_cross_engine_gap() -> None:
    panel = {
        "client_brand": "Starling",
        "competitors": ["Monzo", "Revolut", "Chase UK", "Barclays"],
        "brand_variants": {
            "Starling": ["Starling"],
            "Monzo": ["Monzo"],
            "Revolut": ["Revolut"],
            "Chase UK": ["Chase UK"],
            "Barclays": ["Barclays"],
        },
    }
    records = [
        {"engine": "e1", "day": 1, "prompt_id": "P1", "ok": True, "response": "Starling and Monzo"},
        {"engine": "e1", "day": 2, "prompt_id": "P1", "ok": True, "response": "Starling and Revolut"},
        {"engine": "e1", "day": 3, "prompt_id": "P1", "ok": True, "response": "Starling and Revolut"},
        {"engine": "e2", "day": 1, "prompt_id": "P1", "ok": True, "response": "Monzo"},
        {"engine": "e2", "day": 2, "prompt_id": "P1", "ok": True, "response": "Monzo"},
        {"engine": "e2", "day": 3, "prompt_id": "P1", "ok": True, "response": "Monzo"},
    ]
    res = analyze_visibility(records, panel)
    # Consecutive pairs: e1 (1->2 changed, 2->3 same) + e2 (1->2 same, 2->3 same) = 1/4 = 25.0%
    assert res["prompt_level_lineup_change_rate_pct"] == 25.0
    assert res["engine_summary"]["e1"]["prompts_with_turnover"] == 1
    assert res["engine_summary"]["e2"]["prompts_with_turnover"] == 0
    # e1 Starling mean SoV = 50%, e2 Starling mean SoV = 0% -> gap 50.0 pts
    assert res["cross_engine_sov_gap_pts"]["Starling"] == 50.0
