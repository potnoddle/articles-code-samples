# Continuous GEO & Competitor Drift Experiment Suite (`SPEC-GEO-DRIFT-001`)

This harness measures answer-engine brand visibility stability, cross-engine Share of Voice (SoV) divergence, and synthetic competitor content-drift classification on local NVIDIA RTX Spark hardware.

> **Simulation Boundary**: Local open-weight LLMs (`qwen3-coder-next` and `g4-meromero-31b`) serve as controlled stand-ins for live commercial answer engines. Results demonstrate the measurement methodology, not live UK retail-banking search share. Competitor page-drift pairs are deterministic synthetic fixtures (`drift.py`), and no external sites were crawled.

## Data Collection Choices & Disclosures

- **Qwen3 Coder Next (`Port 54504`, `qwen3-coder-next`)**: Measured ~`2.98s` per query on `/v1/chat/completions` (`T=0.7`, `max_tokens=256`), so all **14 simulated days** (`336` calls across `24` prompts) were scheduled. Due to a concurrent file-write collision during collection, `29` records failed JSON validation and were explicitly normalised as `ok: false` (`error: "concurrent_write_collision"`), leaving **`307/336` valid responses (`8.63%` excluded)** with `0` fabricated entries.
- **G4 MeroMero v2 31B (`Port 54508`, `g4-meromero-31b`)**: Initial probe consumed all `256` tokens inside reasoning tags at `33.92s`/call. Passing `--no-thinking` (`chat_template_kwargs.enable_thinking=false`) reduced latency to `12.24s`/call (`> 10s` threshold), so collection was capped at **`--days 10`** (`240/240` valid calls, `0` failures) to preserve `3` post-baseline days (`days 8–10`) well inside the 2-hour total budget. Services were stopped between runs so models did not share memory.
- **Combined Visibility Metrics (`audit_manifest.json`)**: `576` total calls, `547` valid (`5.03%` excluded), `0.0%` zero-mention rate, `mean_mentions_per_response = 2.761`. At the 24-prompt panel aggregate level, `0` single-day SoV deltas exceeded `10` points (`headline_false_change_pct = 0.0%`), whereas at the individual-prompt level **`24.8%` (`121/488`) consecutive day pairs changed brand lineup** (`33.33%` on `g4-meromero-31b` with `16/24` prompts turning over, `min_jaccard = 0.6489`; `18.01%` on `qwen3-coder-next` with `13/24` prompts turning over, `min_jaccard = 0.7802`), and cross-engine SoV diverged by **`9.06` points on Revolut** (`21.81%` vs `12.75%`) and **`5.7` points on Chase UK** (`11.78%` vs `6.08%`).
- **Drift Benchmark (`BAAI/bge-m3` vs TF-IDF)**: Downloading/loading `BAAI/bge-m3` stalled past the 30-minute (`1800s`) timeout (`skipped_timeout_30m`), so `run_audit.py` evaluates and reports the **`tfidf_char_3_5`** baseline (`ROC AUC = 0.84`, F1 `0.8889`, optimal threshold `0.148433`, Precision `0.8`, Recall `1.0` across `40` pairs). No unverified BGE-M3 numbers are claimed.

## Files

| File | Purpose |
| :--- | :--- |
| `panel.json` | 24-prompt UK current accounts panel (`v1`, 4 funnel stages, 5 brand variant maps) |
| `collect.py` | OpenAI-compatible `/v1/chat/completions` runner with Bearer auth, `--no-thinking`, and `--resume` |
| `analysis.py` | Pure functions for brand matching, daily SoV, 7-day baseline, 3+ day sustained detection, Jaccard volatility, lineup churn, and cross-engine gaps |
| `drift.py` | 40 deterministic synthetic competitor page pairs (`20` cosmetic / `20` material) + TF-IDF char 3–5-gram and optional BGE-M3 scorer |
| `tests/test_core.py` | 8 offline CPU unit tests covering matching, SoV, baselines, sustained alerts, volatility, lineup churn, and drift selection |
| `run_audit.py` | Runs tests, aggregates `data/raw_*.jsonl`, evaluates synthetic drift, and writes `results/audit_manifest.json` |

## Run it yourself

```bash
pip install -r requirements.txt
python -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_core; f=[v for k,v in vars(test_core).items() if k.startswith('test_')]; [x() for x in f]; print(f'passed={len(f)}')"
python collect.py --help   # point it at any local OpenAI-compatible server
python run_audit.py        # aggregates data/raw_*.jsonl once you have collected data
```

Set `LLAMA_API_KEY` or `OPENAI_API_KEY` in your environment only if your server needs a key. Collected data and results are not shipped in this repo.
