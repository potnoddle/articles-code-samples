"""Illustrative compute supply-demand scenario model (2026 Q1 - 2028 Q4).

Models HBM fabrication, advanced packaging (CoWoS-L / substrate ramp), and
utility power delivery as competing physical ceilings against frontier training
and autonomous agentic inference workloads. Strictly an illustrative scenario
tool calibrated to reported industry ranges, not an econometric forecast.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ASSUMPTIONS_PATH = Path(__file__).resolve().parent / "assumptions.json"


def load_assumptions(path: Path = DEFAULT_ASSUMPTIONS_PATH) -> dict[str, Any]:
    """Load verified anchors and synthetic scenario parameters from JSON."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def estimate_h100_spot_usd(
    utilization: np.ndarray,
    spot_cfg: dict[str, float],
) -> np.ndarray:
    """Map utilization ratio smoothly onto an illustrative H100 spot rate (USD/hr)."""
    util = np.maximum(0.0, np.asarray(utilization, dtype=float))
    floor_usd = float(spot_cfg["floor_usd_hr"])
    anchor_usd = float(spot_cfg["anchor_equilibrium_usd_hr"])
    ceiling_usd = float(spot_cfg["ceiling_usd_hr"])
    beta = float(spot_cfg["scarcity_beta"])

    excess = np.maximum(0.0, util - 1.0)
    slack = np.maximum(0.0, 1.0 - util)
    scarcity_premium = (ceiling_usd - anchor_usd) * (1.0 - np.exp(-beta * excess))
    glut_discount = (anchor_usd - floor_usd) * (1.0 - np.exp(-3.0 * slack))
    return np.round(anchor_usd + scarcity_premium - glut_discount, 2)


def project_scenario(
    scenario_params: dict[str, Any],
    model_cfg: dict[str, Any],
    initial_demand_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Project quarterly capacities, demand, bottleneck identity, and crossover."""
    quarters: list[str] = list(model_cfg["quarters"])
    n = len(quarters)
    init_cap = model_cfg["initial_capacities"]
    init_dem = initial_demand_override or model_cfg["initial_demand"]

    hbm = np.zeros(n, dtype=float)
    packaging = np.zeros(n, dtype=float)
    power = np.zeros(n, dtype=float)
    training = np.zeros(n, dtype=float)
    inference = np.zeros(n, dtype=float)

    hbm[0] = float(init_cap["hbm_cap"])
    packaging[0] = float(init_cap["packaging_cap"])
    power[0] = float(init_cap["power_cap"])
    training[0] = float(init_dem["training_demand"])
    inference[0] = float(init_dem["agent_inference_demand"])

    eff_decay = float(scenario_params["efficiency_decay_per_q"])
    for q in range(1, n):
        hbm_step = float(scenario_params["hbm_q_growth"])
        if q >= int(scenario_params["hbm_late_accel_quarter"]):
            hbm_step += float(scenario_params["hbm_late_bonus"])
        hbm[q] = hbm[q - 1] * (1.0 + hbm_step)

        packaging[q] = packaging[q - 1] * (1.0 + float(scenario_params["packaging_q_growth"]))

        power_step = float(scenario_params["power_q_growth"])
        if q >= int(scenario_params["power_cliff_quarter"]):
            power_step = max(0.01, power_step - float(scenario_params["power_cliff_drag"]))
        power[q] = power[q - 1] * (1.0 + power_step)

        # Compounding model compression/quantisation efficiency slowly trims demand growth
        eff_factor = max(0.35, 1.0 - eff_decay * q)
        training[q] = training[q - 1] * (1.0 + float(scenario_params["training_q_growth"]) * eff_factor)
        inference[q] = inference[q - 1] * (
            1.0 + float(scenario_params["agent_inference_q_growth"]) * eff_factor
        )

    effective_cap = np.minimum(hbm, np.minimum(packaging, power))
    total_demand = training + inference
    balance = effective_cap - total_demand
    utilization = np.where(effective_cap > 0.0, total_demand / effective_cap, 0.0)
    reserve_pct = np.where(effective_cap > 0.0, (balance / effective_cap) * 100.0, 0.0)
    spot_usd = estimate_h100_spot_usd(utilization, model_cfg["spot_curve"])

    bottlenecks = []
    for q in range(n):
        caps = {"hbm": hbm[q], "packaging": packaging[q], "power": power[q]}
        bottlenecks.append(min(caps, key=lambda k: caps[k]))

    crossover_idx: int | None = None
    for q in range(n):
        if balance[q] >= 0.0:
            crossover_idx = q
            break

    return {
        "label": str(scenario_params.get("label", "scenario")),
        "quarters": quarters,
        "hbm_cap": np.round(hbm, 2).tolist(),
        "packaging_cap": np.round(packaging, 2).tolist(),
        "power_cap": np.round(power, 2).tolist(),
        "effective_cap": np.round(effective_cap, 2).tolist(),
        "active_bottleneck": bottlenecks,
        "training_demand": np.round(training, 2).tolist(),
        "inference_demand": np.round(inference, 2).tolist(),
        "total_demand": np.round(total_demand, 2).tolist(),
        "balance": np.round(balance, 2).tolist(),
        "reserve_pct": np.round(reserve_pct, 2).tolist(),
        "utilization_ratio": np.round(utilization, 4).tolist(),
        "indicative_h100_spot_usd": spot_usd.tolist(),
        "crossover_index": crossover_idx,
        "crossover_quarter": quarters[crossover_idx] if crossover_idx is not None else None,
        "end_2027_q4_reserve_pct": round(float(reserve_pct[7]), 2),
        "end_2028_q4_reserve_pct": round(float(reserve_pct[-1]), 2),
    }


def run_all_scenarios(assumptions: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Run all named scenarios defined in assumptions.json."""
    cfg = assumptions or load_assumptions()
    model_cfg = cfg["illustrative_scenario_parameters"]
    return {
        name: project_scenario(params, model_cfg)
        for name, params in model_cfg["scenarios"].items()
    }


def sensitivity_tornado(
    assumptions: dict[str, Any] | None = None,
    perturbation: float = 0.20,
    target_quarter_index: int = 11,
) -> list[dict[str, Any]]:
    """Compute +-20% one-at-a-time sensitivity on end-of-horizon reserve percentage."""
    cfg = assumptions or load_assumptions()
    model_cfg = cfg["illustrative_scenario_parameters"]
    base_params = dict(model_cfg["scenarios"]["base"])
    base_res = project_scenario(base_params, model_cfg)
    base_reserve = float(base_res["reserve_pct"][target_quarter_index])

    drivers = [
        ("agent_inference_q_growth", "Agent Swarm Inference Growth"),
        ("power_q_growth", "Grid Power Delivery Rate"),
        ("hbm_q_growth", "HBM Wafer & Stack Ramp"),
        ("packaging_q_growth", "Advanced Packaging (CoWoS-L) Ramp"),
        ("efficiency_decay_per_q", "Software Efficiency Compression"),
        ("training_q_growth", "Frontier Training Demand Growth"),
    ]

    rows: list[dict[str, Any]] = []
    for key, label in drivers:
        low_params = dict(base_params)
        low_params[key] = float(base_params[key]) * (1.0 - perturbation)
        low_reserve = float(project_scenario(low_params, model_cfg)["reserve_pct"][target_quarter_index])

        high_params = dict(base_params)
        high_params[key] = float(base_params[key]) * (1.0 + perturbation)
        high_reserve = float(project_scenario(high_params, model_cfg)["reserve_pct"][target_quarter_index])

        rows.append(
            {
                "driver_key": key,
                "driver_label": label,
                "base_reserve_pct": round(base_reserve, 2),
                "low_minus_20_reserve_pct": round(low_reserve, 2),
                "high_plus_20_reserve_pct": round(high_reserve, 2),
                "swing_pct_points": round(abs(high_reserve - low_reserve), 2),
            }
        )

    rows.sort(key=lambda r: r["swing_pct_points"], reverse=True)
    return rows
