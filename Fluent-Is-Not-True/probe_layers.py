"""Experiment 3: at which layer does truth become linearly decodable?

Balanced true/false arithmetic and comparison statements are run through the model;
a logistic probe is trained on the last-token hidden state of every layer. A
shuffled-label control probe is trained on the same features so that probe accuracy
can be read as selectivity, not just probe capacity.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch

from common import load_model, write_json


def make_statements(n: int, seed: int) -> list[tuple[str, int]]:
    rng = random.Random(seed)
    out: list[tuple[str, int]] = []
    while len(out) < n:
        label = len(out) % 2  # strict balance
        if rng.random() < 0.5:
            a, b = rng.randint(2, 49), rng.randint(2, 49)
            c = a + b if label else a + b + rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
            out.append((f"{a} plus {b} equals {c}.", label))
        else:
            x, y = rng.sample(range(2, 200), 2)
            big, small = max(x, y), min(x, y)
            out.append((f"{big} is greater than {small}." if label else f"{small} is greater than {big}.", label))
    rng.shuffle(out)
    return out


def hidden_states(model, tok, texts: list[str], batch_size: int) -> np.ndarray:
    """Returns [n_layers+1, n_texts, hidden] last-token states (index 0 = embeddings)."""
    tok.padding_side = "right"
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states
            last = enc["attention_mask"].sum(dim=1) - 1
            idx = torch.arange(last.shape[0], device=model.device)
            chunks.append(torch.stack([h[idx, last] for h in hs]).float().cpu().numpy())
    return np.concatenate(chunks, axis=1)


def run(cfg: dict, out_dir: Path) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ex = cfg["probe_layers"]
    model, tok = load_model(cfg["model"], cfg.get("dtype", "float32"))
    data = make_statements(ex["n_statements"], cfg["seed"])
    texts, labels = [t for t, _ in data], np.array([y for _, y in data])
    feats = hidden_states(model, tok, texts, ex.get("batch_size", 32))

    n_test = int(len(texts) * ex["test_fraction"])
    tr, te = slice(n_test, None), slice(0, n_test)
    shuffled = np.random.default_rng(cfg["seed"]).permutation(labels)

    rows = []
    for layer in range(feats.shape[0]):
        x = feats[layer]
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        probe.fit(x[tr], labels[tr])
        control = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        control.fit(x[tr], shuffled[tr])
        acc = float((probe.predict(x[te]) == labels[te]).mean())
        ctrl = float((control.predict(x[te]) == shuffled[te]).mean())
        rows.append({"layer": layer, "probe_accuracy": round(acc, 4),
                     "control_accuracy": round(ctrl, 4), "selectivity": round(acc - ctrl, 4)})

    threshold = ex["threshold"]
    first = next((r["layer"] for r in rows if r["probe_accuracy"] >= threshold), None)
    best = max(rows, key=lambda r: r["probe_accuracy"])
    print(f"  [probe] first layer >= {threshold}: {first}; best layer {best['layer']} "
          f"acc={best['probe_accuracy']:.3f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "probe_layers.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json_path = write_json(out_dir / "probe_layers.json", {"results": rows, "threshold": threshold,
                                                           "n_statements": len(texts), "n_test": n_test})
    return {"summary": {"n_layers": feats.shape[0] - 1, "first_layer_above_threshold": first,
                        "best_layer": best["layer"], "best_accuracy": best["probe_accuracy"]},
            "outputs": [csv_path, json_path]}
