# Experiment 11: Model Scale & Classical RNN Transfer Audit

**Device**: `cuda` | **Execution Time**: 62.13s

## Axis A: Model Capacity & MLP Width Regime (TRM Scale Sweep)

| Model Regime | Params | Active / Width | Mean L0 Density | >=0.5 Selectivity | Mean Mono | Loop 1->6 Flip | KL (Top-16 MLP) | KL (Recurrent Carry) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TRM-Bottleneck (d=64, d_ff=64) | 460,864 | 43/64 (67.19%) | 16.95% | **79.07%** | 0.6203 | 45.0% | 0.1596 | 7.0174 |
| TRM-Looped (d=128, d_ff=512) | 1,258,368 | 207/512 (40.43%) | 8.3% | **81.16%** | 0.5968 | 47.52% | 0.0156 | 10.1929 |
| TRM-Tier2 (d=256, d_ff=1024) | 3,467,008 | 619/1024 (60.45%) | 10.7% | **80.61%** | 0.6452 | 52.13% | 0.0148 | 8.4046 |

## Axis B: Architecture Comparison at Matched d_model=128 Scale

| Architecture | Params | Basis | Mean L0 Density | >=0.5 Selectivity | Mean Mono | Temporal/Loop Flip | KL (Top-16 Units) | KL (Recurrent Carry) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Feedforward (d=128, d_ff=512) | 979,072 | Post-ReLU MLP (d_ff=512) | 88.39% | **0.0%** | 0.0027 | 0.0% | 0.0058 | **10.3276** |
| TRM-Looped (d=128, d_ff=512) | 1,258,368 | Post-ReLU MLP (d_ff=512) | 8.3% | **81.16%** | 0.5968 | 47.52% | 0.0156 | **10.1929** |
| GRU-RNN (d=128, H=256) | 1,241,088 | Dense Tanh GRU State |h_t| (H=256) | 79.82% | **1.56%** | 0.0372 | 58.59% | 0.3833 | **5.1431** |
