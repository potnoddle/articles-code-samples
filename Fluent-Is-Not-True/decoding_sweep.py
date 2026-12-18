"""Experiment 1: how much repetition comes from the sampler rather than the weights?

Same model, same prompts, six decoding configurations. If loops vanish when only
the sampler changes, the weights were never the problem.
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

from common import compression_ratio, distinct_n, generate, load_model, max_ngram_repeat, write_json


def run(cfg: dict, out_dir: Path) -> dict:
    ex = cfg["decoding_sweep"]
    model, tok = load_model(cfg["model"], cfg.get("dtype", "float32"))
    prompts = ex["prompts"]
    rows, samples = [], {}

    for dc in ex["configs"]:
        outs = generate(
            model,
            tok,
            prompts,
            max_new_tokens=ex["max_new_tokens"],
            do_sample=dc.get("do_sample", False),
            temperature=dc.get("temperature", 1.0),
            top_p=dc.get("top_p", 1.0),
            repetition_penalty=dc.get("repetition_penalty", 1.0),
            seed=cfg["seed"],
            batch_size=ex.get("batch_size", 8),
        )
        d2 = [distinct_n(o, 2) for o in outs]
        d3 = [distinct_n(o, 3) for o in outs]
        cr = [compression_ratio(o) for o in outs]
        rep = [max_ngram_repeat(o, 4) for o in outs]
        loop_threshold = ex.get("loop_threshold", 3)
        rows.append(
            {
                "config": dc["name"],
                "do_sample": dc.get("do_sample", False),
                "temperature": dc.get("temperature", 1.0) if dc.get("do_sample") else 0.0,
                "top_p": dc.get("top_p", 1.0) if dc.get("do_sample") else 1.0,
                "repetition_penalty": dc.get("repetition_penalty", 1.0),
                "distinct_2": round(statistics.mean(d2), 4),
                "distinct_3": round(statistics.mean(d3), 4),
                "compression_ratio": round(statistics.mean(cr), 4),
                "mean_max_4gram_repeat": round(statistics.mean(rep), 2),
                "loop_rate": round(sum(r >= loop_threshold for r in rep) / len(rep), 4),
                "n": len(outs),
            }
        )
        samples[dc["name"]] = [{"prompt": p, "output": o} for p, o in zip(prompts, outs)]
        print(f"  [decoding] {dc['name']:<18} distinct-3={rows[-1]['distinct_3']:.3f} "
              f"loop_rate={rows[-1]['loop_rate']:.2f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "decoding_sweep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json_path = write_json(out_dir / "decoding_sweep.json", {"results": rows})
    samples_path = write_json(out_dir / "decoding_sweep_samples.json", samples)

    greedy = next(r for r in rows if r["config"] == "greedy")
    best = max(rows, key=lambda r: r["distinct_3"])
    return {
        "summary": {
            "greedy_loop_rate": greedy["loop_rate"],
            "greedy_distinct_3": greedy["distinct_3"],
            "most_diverse_config": best["config"],
            "most_diverse_distinct_3": best["distinct_3"],
        },
        "outputs": [csv_path, json_path, samples_path],
    }
