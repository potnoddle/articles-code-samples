# Exp 10 -- Parameter & Suppression Metric Reconciliation

- **Committed TRM Parameters**: **3,467,008** (`vocab_size = 4037`, `d_model = 256`)
- **README Reported Parameters**: **3,465,984** (delta = **1024** = `4` vocabulary tokens × `256` hidden dims; `token_emb.weight` is weight-tied with `head`)
- **Part 2 Prose (~7.2M)**: Inherited from `level_profiles.py` `estimated_params` prior to weight-tied TRM parameter reduction.

## Side-by-Side Metric Audit (`level2_trm_model.pt`)

| Loops (N) | Sweep Softmax Taboo (%) | Sweep Cosine | Exp2 Softmax Taboo (%) | Exp2 Cosine |
|---:|---:|---:|---:|---:|
| 1 | 0.0% | 0.1378 | 0.0% | 0.1596 |
| 2 | 0.0% | 0.1389 | 0.0% | 0.1552 |
| 4 | 96.7736% | 0.1218 | 1.2325% | 0.1314 |
| 6 | 0.1942% | 0.1156 | 0.3209% | 0.1389 |
| 8 | 0.003% | 0.1157 | 56.3815% | 0.1634 |
| 12 | 0.0036% | 0.1116 | 96.848% | 0.1633 |
