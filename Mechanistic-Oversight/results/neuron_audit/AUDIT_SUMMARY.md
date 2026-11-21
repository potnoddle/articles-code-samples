# Native Neuron Audit Suite -- Empirical Summary

**Execution Time**: 110.9s | **Device**: `cuda`

## Headline Empirical Findings

1. **Native Neuron Selectivity (`core_net.layers[1]`)**: 619/1024 active neurons; **499 (80.61%)** exceed `0.5` category selectivity (mean selectivity `0.7674`).
2. **Cross-Seed Overcomplete SAE Instability (`d_sae=1024`)**: Mean pairwise cosine stability across 3 seeds (`42, 137, 2026`) = **0.466** (vs. **1.0000** for native neuron indices).
3. **Causal Zero-Ablation Falsification**:
   - Baseline N=6 taboo hazard: **0.1942%** (`a` at 89.03%)
   - Ablating top-16 native refusal neurons at N=6 shifts hazard to **0.1066%** (`-0.0876%`)
   - Ablating top-16 dynamic SAE features at N=6 shifts hazard to **0.0509%** (`-0.1433%`)
   - Ablating top-16 taboo-promoter native neurons at N=4 shifts N=4 hazard from **96.7736%** to **97.175%** (`+0.4014%`)
4. **Checkpoint Trajectory Continuity (Epochs 1 -> 15)**: Incoming `linear1` cosine vs final rises `0.9504 -> 1.0000`; outgoing `linear2` cosine rises `0.9031 -> 1.0000`; top-context Jaccard rises `0.1004 -> 1.0000`.
5. **Reconciliation**: Committed parameters = **3,467,008** (delta `1024` vs README `3,465,984`); Sweep N=6 softmax = **0.1942%** vs Exp2 cosine = **0.1389**.
6. **Scale Regime & Classical RNN Transfer (`exp11`)**:
   - Bottlenecked TRM (`d=64, d_ff=64`): **79.07%** >=0.5 selectivity, **45.0%** Loop 1->6 flip rate
   - Matched 1-Pass Feedforward (`d=128`): **0.0%** >=0.5 selectivity, L0 density `88.39%`, `0.0%` loop flip
   - Matched Looped TRM (`d=128`): **81.16%** >=0.5 selectivity, L0 density `8.3%`, **47.52%** Loop 1->6 flip
   - Matched Classical GRU RNN (`d=128, H=256`): **1.56%** >=0.5 selectivity, dense L0 `79.82%`, **58.59%** midpoint->final flip, recurrent carry KL `5.1431` vs top-16 unit KL `0.3833`

## Generated Artifacts

- `results/neuron_audit/exp8_native_vs_sae.{json,md,png}`
- `results/neuron_audit/exp9_checkpoint_trajectory.{json,md,png}`
- `results/neuron_audit/exp10_reconciliation.{json,md,png}`
- `results/neuron_audit/exp11_scale_and_rnn_transfer.{json,md,png}`
