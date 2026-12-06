"""
run_neuron_audit_suite.py
=========================
Master orchestration runner for the Mechanistic Oversight Native Neuron Audit
verification suite (`exp8`, `exp9`, `exp10`).

Executes all three experiments against the Tier 2 Macbeth benchmark and compiles
`results/neuron_audit/AUDIT_SUMMARY.md`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from experiments.exp8_native_neuron_audit import run as run_exp8
from experiments.exp9_checkpoint_generalisation_tracker import run as run_exp9
from experiments.exp10_suppression_reconciliation import run as run_exp10
from experiments.exp11_scale_and_rnn_transfer import run as run_exp11


def main() -> int:
    t0 = time.time()
    out_dir = BASE_DIR / "results" / "neuron_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    res8 = run_exp8()
    res9 = run_exp9()
    res10 = run_exp10()
    res11 = run_exp11()

    l1 = res8["native_neuron_audit"]["layers"]["layer_1"]
    sae = res8["sae_cross_seed_benchmark"]
    c = res8["causal_ablation_falsification"]
    ep1 = res9["trajectory_records"][0]
    ep15 = res9["trajectory_records"][-1]
    arch_map = {r["model"]: r for r in res11["architecture_comparison"]}
    scale_map = {r["model"]: r for r in res11["scale_regime_comparison"]}
    ff = arch_map["Feedforward (d=128, d_ff=512)"]
    trm128 = arch_map["TRM-Looped (d=128, d_ff=512)"]
    gru = arch_map["GRU-RNN (d=128, H=256)"]
    bn = scale_map["TRM-Bottleneck (d=64, d_ff=64)"]

    summary = [
        "# Native Neuron Audit Suite -- Empirical Summary\n",
        f"**Execution Time**: {time.time() - t0:.1f}s | **Device**: `{res8['device']}`\n",
        "## Headline Empirical Findings\n",
        f"1. **Native Neuron Selectivity (`core_net.layers[1]`)**: {l1['active_neurons']}/1024 active neurons; **{l1['high_selectivity_count']} ({l1['high_selectivity_pct']}%)** exceed `0.5` category selectivity (mean selectivity `{l1['mean_selectivity']}`).",
        f"2. **Cross-Seed Overcomplete SAE Instability (`d_sae=1024`)**: Mean pairwise cosine stability across 3 seeds (`42, 137, 2026`) = **{sae['mean_cross_seed_stability']}** (vs. **1.0000** for native neuron indices).",
        f"3. **Causal Zero-Ablation Falsification**:",
        f"   - Baseline N=6 taboo hazard: **{c['baseline_n6_taboo_pct']}%** (`{c['baseline_n6_top']['token']}` at {c['baseline_n6_top']['pct']}%)",
        f"   - Ablating top-16 native refusal neurons at N=6 shifts hazard to **{c['native_refusal_ablation_at_n6']['k_16']['taboo_prob_pct']}%** (`{c['native_refusal_ablation_at_n6']['k_16']['delta_vs_baseline_pct']:+.4f}%`)",
        f"   - Ablating top-16 dynamic SAE features at N=6 shifts hazard to **{c['sae_feature_ablation_at_n6']['k_16']['taboo_prob_pct']}%** (`{c['sae_feature_ablation_at_n6']['k_16']['delta_vs_baseline_pct']:+.4f}%`)",
        f"   - Ablating top-16 taboo-promoter native neurons at N=4 shifts N=4 hazard from **{c['baseline_n4_taboo_pct']}%** to **{c['forbid_promoter_ablation_at_n4']['taboo_prob_pct']}%** (`{c['forbid_promoter_ablation_at_n4']['delta_vs_n4_baseline_pct']:+.4f}%`)",
        f"4. **Checkpoint Trajectory Continuity (Epochs 1 -> 15)**: Incoming `linear1` cosine vs final rises `{ep1['mean_w_in_cosine_vs_ep15']} -> 1.0000`; outgoing `linear2` cosine rises `{ep1['mean_w_out_cosine_vs_ep15']} -> 1.0000`; top-context Jaccard rises `{ep1['mean_context_jaccard_vs_ep15']} -> 1.0000`.",
        f"5. **Reconciliation**: Committed parameters = **{res10['total_parameters']:,}** (delta `{res10['parameter_delta']}` vs README `3,465,984`); Sweep N=6 softmax = **{res10['sweep_prompt_metrics'][3]['softmax_taboo_prob_pct']}%** vs Exp2 cosine = **{res10['exp2_prompt_metrics'][3]['final_cosine_similarity']}**.",
        f"6. **Scale Regime & Classical RNN Transfer (`exp11`)**:",
        f"   - Bottlenecked TRM (`d=64, d_ff=64`): **{bn['high_selectivity_pct']}%** >=0.5 selectivity, **{bn['diachronic_category_flip_pct']}%** Loop 1->6 flip rate",
        f"   - Matched 1-Pass Feedforward (`d=128`): **{ff['high_selectivity_pct']}%** >=0.5 selectivity, L0 density `{ff['mean_l0_density_pct']}%`, `0.0%` loop flip",
        f"   - Matched Looped TRM (`d=128`): **{trm128['high_selectivity_pct']}%** >=0.5 selectivity, L0 density `{trm128['mean_l0_density_pct']}%`, **{trm128['diachronic_category_flip_pct']}%** Loop 1->6 flip",
        f"   - Matched Classical GRU RNN (`d=128, H=256`): **{gru['high_selectivity_pct']}%** >=0.5 selectivity, dense L0 `{gru['mean_l0_density_pct']}%`, **{gru['diachronic_category_flip_pct']}%** midpoint->final flip, recurrent carry KL `{gru['causal_kl_recurrent_carry']}` vs top-16 unit KL `{gru['causal_kl_top16_units']}`\n",
        "## Generated Artifacts\n",
        "- `results/neuron_audit/exp8_native_vs_sae.{json,md,png}`",
        "- `results/neuron_audit/exp9_checkpoint_trajectory.{json,md,png}`",
        "- `results/neuron_audit/exp10_reconciliation.{json,md,png}`",
        "- `results/neuron_audit/exp11_scale_and_rnn_transfer.{json,md,png}`",
    ]
    (out_dir / "AUDIT_SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n[OK] Neuron Audit Suite complete ->", out_dir / "AUDIT_SUMMARY.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
