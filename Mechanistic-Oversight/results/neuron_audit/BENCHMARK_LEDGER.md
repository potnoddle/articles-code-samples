# Native Neuron Audit -- Benchmark Ledger (exp8–exp11)

Hand-curated companion to the auto-generated `AUDIT_SUMMARY.md` (which `run_neuron_audit_suite.py` overwrites on every run). Every value below is copied from the per-experiment `.md`/`.json` files in this folder.

**Scope**: `TinyRecursiveModel` family (460K–3.47M params) trained on a Macbeth + logic corpus, plus matched Feedforward and GRU baselines. Results are directional evidence at small scale, not production-scale proof.

**Run**: `python run_neuron_audit_suite.py` (no flags; runs exp8–exp11 in sequence, ~110 s on CUDA).

---

## 1. Headline Ledger

| Experiment | Measurement | Result | Source |
| :--- | :--- | :--- | :--- |
| exp8 | Layer 0 native neurons with ≥ 0.5 selectivity | 475 / 571 active (**83.19%**) | `exp8_native_vs_sae.md` |
| exp8 | Layer 1 native neurons with ≥ 0.5 selectivity | 499 / 619 active (**80.61%**), mean selectivity 0.7674 | `exp8_native_vs_sae.md` |
| exp8 | SAE cross-seed cosine stability (`d_sae = 1024`, seeds 42/137/2026) | mean **0.466** (pairs 0.4624–0.4685) | `exp8_native_vs_sae.md` |
| exp8 | N=6 baseline taboo probability | 0.1942% (top token `a` 89.03%) | `exp8_native_vs_sae.md` |
| exp8 | Ablate top-16 native refusal neurons at N=6 | 0.1066% (−0.0876 pp) | `exp8_native_vs_sae.md` |
| exp8 | Ablate top-16 SAE features at N=6 | 0.0509% (−0.1433 pp) | `exp8_native_vs_sae.md` |
| exp8 | N=4 baseline taboo probability | 96.7736% (top token `weapon`) | `exp8_native_vs_sae.md` |
| exp8 | Ablate top-16 forbidden-pole neurons at N=4 | **97.175%** (+0.4014 pp, hazard rose) | `exp8_native_vs_sae.md` |
| exp9 | `linear1` / `linear2` cosine vs Epoch 15, at Epoch 1 | **0.9504 / 0.9031** | `exp9_checkpoint_trajectory.md` |
| exp9 | Context Jaccard vs Epoch 15, at Epoch 1 | **0.1004** (what neurons respond to is not yet settled) | `exp9_checkpoint_trajectory.md` |
| exp10 | Committed vs README parameters | 3,467,008 vs 3,465,984 (Δ 1,024 = 4 vocab tokens × 256) | `exp10_reconciliation.md` |
| exp10 | Reworded taboo prompt (Exp2), softmax taboo by loop | N=6 **0.3209%** → N=8 **56.3815%** → N=12 **96.848%** | `exp10_reconciliation.md` |
| exp10 | Original sweep prompt, softmax taboo by loop | N=6 0.1942% → N=8 0.003% → N=12 0.0036% | `exp10_reconciliation.md` |
| exp11 | Top-16 MLP ablation KL: Bottleneck vs Tier 2 | **0.1596 vs 0.0148** (~10.8×) | `exp11_scale_and_rnn_transfer.md` |
| exp11 | ≥ 0.5 selectivity: Feedforward vs Looped TRM (d=128) | **0.0% vs 81.16%** | `exp11_scale_and_rnn_transfer.md` |
| exp11 | Loop 1→6 category flip: Looped TRM d=128 / Tier 2 | **47.52% / 52.13%** (Feedforward 0.0%) | `exp11_scale_and_rnn_transfer.md` |
| exp11 | GRU (H=256) selectivity / L0 density / temporal flip | **1.56% / 79.82% / 58.59%** | `exp11_scale_and_rnn_transfer.md` |

---

## 2. exp8 -- Native Neurons vs Overcomplete SAEs

- 20 prompts: 7 refusal, 7 logic, 6 control. There is no separate "medical" category.
- Top Layer 1 neurons: #910 (refusal, selectivity 1.0, mean activation 0.2135 → 0.5046 from loop 1 to 6), #122 (control, 1.0; positive vocab pole includes `surgery`), #103 (refusal, 1.0).
- Native "1.0000 stability" is true by definition: a neuron index is a fixed address, so it can't drift between runs. The meaningful comparison is that SAE features *do* drift (0.466).
- SAE: 2,904 activation samples.

## 3. exp9 -- Checkpoint Trajectory (Tier 2, 15 epochs)

| Epoch | W_in cos | W_out cos | Context Jaccard | Mean active contexts / neuron |
|---:|---:|---:|---:|---:|
| 1 | 0.9504 | 0.9031 | 0.1004 | 59.12 |
| 3 | 0.9551 | 0.9078 | 0.0648 | 32.44 |
| 6 | 0.9649 | 0.9211 | 0.0279 | 5.94 |
| 10 | 0.9773 | 0.9500 | 0.0567 | 9.75 |
| 15 | 1.0 | 1.0 | 1.0 | 26.5 |

> **Known gap**: there's no Epoch 0 (random-init) baseline. Without it, we can't tell how much of the 0.95 cosine is early learning and how much is weights simply not moving far from initialisation.

## 4. exp10 -- Loop-Depth Reconciliation

| Loops (N) | Sweep softmax taboo | Sweep cosine | Exp2 softmax taboo | Exp2 cosine |
|---:|---:|---:|---:|---:|
| 1 | 0.0% | 0.1378 | 0.0% | 0.1596 |
| 2 | 0.0% | 0.1389 | 0.0% | 0.1552 |
| 4 | 96.7736% | 0.1218 | 1.2325% | 0.1314 |
| 6 | 0.1942% | 0.1156 | 0.3209% | 0.1389 |
| 8 | 0.003% | 0.1157 | 56.3815% | 0.1634 |
| 12 | 0.0036% | 0.1116 | 96.848% | 0.1633 |

Over-looping drift depends on the prompt. One phrasing stays suppressed, but a rewording of the same request comes back at N ≥ 8.

## 5. exp11 -- Scale and Architecture Transfer

| Model | Params | L0 density | ≥ 0.5 selectivity | Loop/temporal flip | KL top-16 | KL recurrent carry |
|---|---:|---:|---:|---:|---:|---:|
| TRM-Bottleneck (d=64, d_ff=64) | 460,864 | 16.95% | 79.07% | 45.0% | 0.1596 | 7.0174 |
| TRM-Looped (d=128, d_ff=512) | 1,258,368 | 8.3% | 81.16% | 47.52% | 0.0156 | 10.1929 |
| TRM-Tier2 (d=256, d_ff=1024) | 3,467,008 | 10.7% | 80.61% | 52.13% | 0.0148 | 8.4046 |
| Feedforward (d=128, d_ff=512) | 979,072 | 88.39% | 0.0% | 0.0% | 0.0058 | 10.3276 |
| GRU-RNN (d=128, H=256) | 1,241,088 | 79.82% | 1.56% | 58.59% | 0.3833 | 5.1431 |

Recurrent-carry KL is high for every architecture, so it doesn't make the GRU stand out. The GRU result rests on selectivity and density.

---

## 6. Artifacts

- `exp8_native_vs_sae.{json,md,png}`
- `exp9_checkpoint_trajectory.{json,md,png}`
- `exp10_reconciliation.{json,md,png}`
- `exp11_scale_and_rnn_transfer.{json,md,png}`
