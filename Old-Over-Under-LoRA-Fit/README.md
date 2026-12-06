# SPEC-LLM-FIT-001 Experiment Harness (`The Old Over-Under`)

Controlled offline CUDA harness measuring under-training, capacity limits, noisy-label memorisation, general-text forgetting, and early-stopping timing on `Qwen/Qwen2.5-0.5B-Instruct`.

## Environment Used

Recorded directly from [results/audit_manifest.json](results/audit_manifest.json):

- **Hardware**: NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU, `117.8 GB` reported device memory, ARM64 host)
- **OS**: Windows 11 (`Windows-11-10.0.28120-SP0`)
- **Python**: `3.12.10` (`C:\Projects\lora-onnx-pipeline\.venv\Scripts\python.exe`)
- **Stack**: `torch 2.14.0+cu134`, `transformers 5.20.2`, `peft 0.21.2`, `numpy`, `pyyaml`, `huggingface_hub`
- **Precision & Wake-Lock**: Model loaded in `float32` with `TF32` enabled (`allow_tf32 = True`, `set_float32_matmul_precision("high")`); Windows `SetThreadExecutionState` keeps the host awake during long sweeps.

## Run it yourself

Needs a CUDA GPU for the sweeps. Run from this folder:

```bash
pip install -r requirements.txt
python -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_core; f=[v for k,v in vars(test_core).items() if k.startswith('test_')]; [x() for x in f]; print(f'passed={len(f)}')"   # CPU unit tests
python run_audit.py --quick   # ~1 min smoke run
python run_audit.py           # full suite (~23 min on an RTX-class GPU)
python run_audit.py --only capacity   # or: --only datasize
```

Results are written to `results/` locally. They are not shipped in this repo.

## Files & Design

- `task.py`: Deterministic 4-department synthetic ticket router (`QV-17`, `ZR-04`, `LM-63`, `TD-28`) with strictly disjoint `64` train / `32` held-out nouns and `6` train / `2` held-out templates, `20%` exact train label corruption, `100` generic non-ticket sentences, and target-only `-100` prompt loss masking (`build_masked_batch`).
- `fit_sweep.py`: Runs `capacity` (`r in {1, 4, 16, 64}`, `train_size = 192`, `20` epochs) and `datasize` (`train_size in {48, 192, 768}`, `r = 16`, `12` epochs) across seeds `42, 43, 44`, logging epoch `0..N` metrics (`train_eval_clean_cap = 192`, `eval_batch_size = 160`) and computing best-val, patience-2 early-stop, and oracle epochs.
- `run_audit.py`: Orchestrator writing cryptographic SHA-256 receipts to `results/audit_manifest.json`.
- `config.yaml`, `common.py`, `requirements.txt`, `tests/test_core.py`, `.gitignore`.

## Outputs

- `results/fit_curves.csv`: All `369` epoch-level rows across the `21` runs.
- `results/fit_summary.json`: Per-run summaries and cross-seed `mean ± std` tables.
- `results/samples.json`: Held-out predictions from each completed run.
- `results/audit_manifest.json`: SHA-256 digests and timings.
- `RESULTS.md`: Human-readable tables and empirical takeaways.
