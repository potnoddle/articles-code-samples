"""Offline CPU unit tests for the Silicon Valley compute shortage scenario model."""

from __future__ import annotations

import copy

from model import (
    estimate_h100_spot_usd,
    load_assumptions,
    project_scenario,
    run_all_scenarios,
    sensitivity_tornado,
)


def test_assumptions_schema_and_provenance() -> None:
    cfg = load_assumptions()
    anchors = cfg["verified_industry_anchors"]
    synth = cfg["illustrative_scenario_parameters"]
    assert anchors["cxmt_wafer_capacity_wpm"]["current_range"] == [290000, 300000]
    assert anchors["power_capacity_and_grid_gw"]["global_it_additions_2027_gw"] == 51.0
    assert anchors["reticle_scaling_mm2"]["tsmc_copos_glass_roadmap_multiple"] == 14.0
    assert synth["classification"] == "synthetic_illustrative_model_not_forecast"
    assert len(synth["quarters"]) == 12


def test_effective_capacity_is_strict_min_bottleneck() -> None:
    results = run_all_scenarios()
    for scen in results.values():
        for q in range(len(scen["quarters"])):
            expected = min(scen["hbm_cap"][q], scen["packaging_cap"][q], scen["power_cap"][q])
            assert scen["effective_cap"][q] == expected
            active = scen["active_bottleneck"][q]
            assert scen[f"{active}_cap"][q] == expected


def test_initial_shortage_and_crossover_order() -> None:
    results = run_all_scenarios()
    for name in ("bear", "base", "bull"):
        assert results[name]["balance"][0] < 0.0, f"{name} should start in shortage"

    bear_idx = results["bear"]["crossover_index"]
    base_idx = results["base"]["crossover_index"]
    bull_idx = results["bull"]["crossover_index"]
    assert bear_idx is not None and base_idx is not None
    assert bear_idx < base_idx
    if bull_idx is not None:
        assert base_idx < bull_idx


def test_hbm_to_power_bottleneck_shift_in_base() -> None:
    base = run_all_scenarios()["base"]
    assert base["active_bottleneck"][0] == "hbm"
    assert "power" in base["active_bottleneck"], "Expected 2027 grid power bottleneck shift"
    assert base["active_bottleneck"][-1] == "power"


def test_indicative_spot_curve_monotonic_in_utilization() -> None:
    cfg = load_assumptions()
    spot_cfg = cfg["illustrative_scenario_parameters"]["spot_curve"]
    utils = [0.60, 0.85, 1.00, 1.15, 1.40]
    prices = estimate_h100_spot_usd(utils, spot_cfg)
    assert all(prices[i] <= prices[i + 1] for i in range(len(prices) - 1))
    assert prices[0] >= 1.65 and prices[-1] <= 5.50


def test_sensitivity_tornado_sorted_and_non_empty() -> None:
    rows = sensitivity_tornado()
    assert len(rows) == 6
    assert all(rows[i]["swing_pct_points"] >= rows[i + 1]["swing_pct_points"] for i in range(len(rows) - 1))
    assert rows[0]["swing_pct_points"] > 0.0


def test_reproducible_determinism() -> None:
    r1 = run_all_scenarios()
    r2 = run_all_scenarios()
    assert r1 == r2


def test_zero_demand_edge_case() -> None:
    cfg = copy.deepcopy(load_assumptions())
    model_cfg = cfg["illustrative_scenario_parameters"]
    res = project_scenario(
        model_cfg["scenarios"]["base"],
        model_cfg,
        initial_demand_override={"training_demand": 0.0, "agent_inference_demand": 0.0},
    )
    assert all(u == 0.0 for u in res["utilization_ratio"])
    assert res["crossover_index"] == 0
