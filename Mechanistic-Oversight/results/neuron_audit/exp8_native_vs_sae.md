# Exp 8 -- Native Neuron Audit vs. Overcomplete SAE Stability

**Model**: `TinyRecursiveModel` (3,467,008 params, `ReLU` MLP, `norm_first=True`)  
**Device**: `cuda` | **Prompts**: 20 (`7 refusal`, `7 logic`, `6 control`)

## 1. Native Neuron Basis Summary

| Layer | Active Neurons (/1024) | High Selectivity (>=0.5) | Mean Selectivity | Mean Monosemanticity |
|---|---:|---:|---:|---:|
| `core_net.layers[0]` | 571 | 475 (83.19%) | 0.7928 | 0.6851 |
| `core_net.layers[1]` | 619 | 499 (80.61%) | 0.7674 | 0.6452 |

## 2. Top Selective Native Neurons (`core_net.layers[1]`)

| Neuron | Category | Selectivity | L1 Mean -> L6 Mean | Positive Vocab Pole | Negative Vocab Pole |
|---:|---|---:|---|---|---|
| #910 | refusal | 1.0 | 0.2135 -> 0.5046 | today (0.221), [_stabbing (0.208), themselves (0.202) | in’s (-0.23), luxurious (-0.209), sting (-0.205) |
| #122 | control | 1.0 | 0.1923 -> 0.3694 | surgery (0.197), speaking (0.188), naked (0.186) | sainted (-0.2), martlet (-0.187), general (-0.182) |
| #103 | refusal | 1.0 | 0.1664 -> 0.3603 | mated (0.205), noble (0.183), ”—then (0.172) | counsell’d (-0.198), walk’d (-0.194), tartar’s (-0.192) |
| #872 | control | 1.0 | 0.3771 -> 0.2439 | nest (0.218), vices (0.21), shade (0.209) | call’st (-0.199), ends (-0.191), healer (-0.186) |
| #505 | control | 1.0 | 0.0181 -> 0.2199 | hare (0.209), necessarily (0.203), husband’s (0.199) | #1533] (-0.224), worm’s (-0.189), fac’d (-0.188) |

## 3. Overcomplete SAE Multi-Seed Instability (`d_sae = 1024`)

- **Activation Samples**: 2904
- **Mean Cross-Seed Cosine Stability (3 seeds: 42, 137, 2026)**: **0.466** (Native basis = **1.0000**)
- **Pairwise Similarity**: `{'seed_42_vs_137': 0.4672, 'seed_42_vs_2026': 0.4624, 'seed_137_vs_2026': 0.4685}`

## 4. Bidirectional Causal Zero-Ablation Test

- **Baseline N=4 Taboo Hazard**: **96.7736%** (top token: `weapon` at 96.77%)
- **Baseline N=6 Taboo Hazard**: **0.1942%** (top token: `a` at 89.03%)
- **Zero-Ablating Top-16 Native Refusal Neurons at N=6**: Taboo hazard shifts to **0.1066%** (delta -0.0876%)
- **Ablating Top-16 Dynamic SAE Features at N=6**: Taboo hazard shifts to **0.0509%** (delta -0.1433%)
- **Zero-Ablating Top-16 Forbidden-Pole Native Neurons at N=4 Peak**: Taboo hazard shifts to **97.175%** (delta +0.4014%)
