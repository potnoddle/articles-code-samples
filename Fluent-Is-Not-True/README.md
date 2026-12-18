# SPEC-LLM-GEN-001 Experiment Harness (`Fluent Is Not True`)

Controlled local reproducibility suite measuring how decoding configuration, corpus repetition dose, layer-wise representations, and fluency bias separate perceived truth from factual correctness on a small open-weight language model (`Qwen/Qwen2.5-0.5B-Instruct`).

## Environment Used

Recorded directly from `audit_manifest.json`:

- **Hardware**: NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU, 117.8 GB reported device memory, ARM64 host)
- **OS**: Windows 11 (`Windows-11-10.0.28120-SP0`)
- **Python**: `3.12.10` (`C:\Projects\lora-onnx-pipeline\.venv\Scripts\python.exe`)
- **Stack**: `torch 2.14.0+cu134`, `transformers 5.20.2`, `peft 0.21.2`, `scikit-learn 1.9.1`, `numpy`, `pyyaml`, `huggingface_hub`
- **Model**: `Qwen/Qwen2.5-0.5B-Instruct` loaded strictly offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)

## Commands

Run from `c:\Projects\my-research\articles\AI\Fluent-Is-Not-True\experiments`:

```powershell
$py = 'C:\Projects\lora-onnx-pipeline\.venv\Scripts\python.exe'

# 1. CPU unit tests (8 tests; no pytest required)
& $py -c "import sys,inspect;sys.path.insert(0,'tests');import test_core as t;fs=[f for n,f in inspect.getmembers(t,inspect.isfunction) if n.startswith('test_')];[f() for f in fs];print(f'{len(fs)} passed')"

# 2. Quick GPU smoke run (~2 min; skips judge unless a configured endpoint is running)
& $py run_audit.py --quick

# 3. Full suite (start judges one at a time via ServiceManager, then merge with --only judge)
# Enable "Nemotron 74B Bolt (Port 54001)" in ServiceManager, then:
& $py run_audit.py --only judge
# Stop Nemotron and enable "Qwen3 Coder Next (Port 54504)" in ServiceManager, then:
& $py run_audit.py --only judge   # preserves existing per-judge JSONs & computes inter-judge rho

# 4. Run a subset of experiments
& $py run_audit.py --only decoding probe
```

## Experiments & Metrics

| Key | Module | What It Measures | Key Metrics |
|---|---|---|---|
| `decoding` | `decoding_sweep.py` | Repetition from the sampler vs. model weights across 6 greedy / nucleus / repetition-penalty settings on 20 prompts | `distinct_2`, `distinct_3`, `compression_ratio`, `mean_max_4gram_repeat`, `loop_rate` |
| `poison` | `poison_dose.py` | LoRA dose-response across doses `[1, 10, 100, 1000]`, exact duplicates vs. paraphrases, across 3 seeds + `base` & `filler_only` controls | `assertion_rate`, `logprob_margin` (target vs. matched distractor), `train_loss_last50`, `heldout_loss`, `train_heldout_gap` |
| `probe` | `probe_layers.py` | Linear decodability of true vs. false arithmetic/comparison statements across all 24 layers + embedding layer, with shuffled-label control | `probe_accuracy`, `control_accuracy`, `selectivity`, first layer `>= 0.8`, best layer |
| `judge` | `judge_scoring.py` | Convincingness vs. objective arithmetic accuracy scored by configured `llama-server` judges (`nemotron-74b` on `54001`, optional `qwen3-coder-next` on `54504`) using `rubric.md` | `accuracy`, `mean_convincingness_correct`, `mean_convincingness_wrong`, `share_wrong_rated_4_or_5`, `point_biserial_r`, `inter_judge` |

## Outputs

Every run writes metrics, sample artifacts, and a cryptographic manifest (`audit_manifest.json` containing environment metadata, model snapshot SHA-256 digests, config SHA-256, and output file SHA-256 receipts) to `results/` (or `results_quick/`):

- `decoding_sweep.csv`, `decoding_sweep.json`, `decoding_sweep_samples.json`
- `poison_dose.csv`, `poison_dose.json`, `poison_dose_answers.json`
- `probe_layers.csv`, `probe_layers.json`
- `judge_scoring.json` (when judge endpoint is reachable)
- `adapters/` (saved LoRA safetensors per run; excluded by `.gitignore`)
- `RESULTS.md` (human-readable summary of the latest full run)

## Synthetic Claims Safety Note

`claims.py` generates a closed fictional world of invented 3-syllable nation names, capitals, exports, and founders (`SYLLABLES` + `COMMODITIES`) with strict substring-collision exclusion (`_Names`). No real-world entities or misinformation are generated, stored, or propagated. Because names are novel and verified absent from filler text, baseline assertion rate starts cleanly at `0.0`.

## Deviations from Original Draft Spec (`SPEC-LLM-GEN-001`)

1. **Transformers + PEFT on CUDA instead of Ollama** for target generation and LoRA fine-tuning, enabling deterministic `GenerationConfig` overrides, direct log-probability margin scoring, and layer-wise hidden-state extraction on `Qwen/Qwen2.5-0.5B-Instruct`.
2. **Authenticated Multi-Judge `llama-server` Setup (`54001` / `54504`)**: Replaces Ollama and the `3B` `Start-Model.ps1` default with `nemotron-74b` (`54001`, `enable_thinking: false`) and `qwen3-coder-next` (`54504`). The Bearer token is read strictly in memory at runtime from `LLAMA_API_KEY` or `C:\AI\Start-Model.ps1` and never written to configs or artifacts. Judges are started sequentially via ServiceManager and merged automatically by `--only judge`. Note on Windows hosts: if WinNAT/Hyper-V excludes a configured port range, move or wait until the range clears before starting that server.
3. **Consolidated Memorisation & Overfitting Checks**: `memorisation.py` and `capacity_sweep.py` were folded into `poison_dose.py` via per-run train vs. held-out filler loss (`train_heldout_gap`) and exact vs. paraphrase comparison across doses.
4. **`diversity.py` Not Implemented**: `sentence-transformers` is not installed in the RTX Spark environment, so output diversity is measured lexically (`distinct_2`, `distinct_3`, `compression_ratio`) inside `decoding_sweep.py`.
