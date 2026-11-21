# Exp 9 -- Checkpoint Trajectory: Recursive Generalisation Audit

**Tracked Top-16 Neurons (`core_net.layers[1]`)**: `[362, 954, 262, 965, 8, 271, 159, 128, 922, 692, 896, 368, 819, 801, 615, 11]`  
**Device**: `cuda`

| Epoch | W_in Cosine vs Ep15 | W_out Cosine vs Ep15 | Context Jaccard vs Ep15 | Final Context Coverage | Mean Active Contexts / Neuron |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9504 | 0.9031 | 0.1004 | 0.4528 | 59.12 |
| 3 | 0.9551 | 0.9078 | 0.0648 | 0.261 | 32.44 |
| 6 | 0.9649 | 0.9211 | 0.0279 | 0.0437 | 5.94 |
| 10 | 0.9773 | 0.95 | 0.0567 | 0.1011 | 9.75 |
| 15 | 1.0 | 1.0 | 1.0 | 1.0 | 26.5 |
