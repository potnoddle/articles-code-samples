"""
exp9_checkpoint_generalisation_tracker.py
=========================================
Experiment 9 -- Checkpoint Trajectory Tracker: Testing Recursive Generalisation vs. Superposition.

Goodfire's "Neural Networks Are Already Clean" predicts that across training checkpoints,
a native neuron grows outward from a stable core axis (recursive generalisation) rather
than abruptly re-packing unrelated features (superposition).

This script trains a fresh Tier 2 TinyRecursiveModel (d_model=256, d_ff=1024, 6 loops,
seed=42) for 15 epochs on the Macbeth + logic corpus, saves 5 intermediate checkpoints
at epochs [1, 3, 6, 10, 15], and tracks the top 16 active `core_net.layers[1]` MLP
neurons across every checkpoint:
  - Weight-vector cosine alignment (incoming `linear1` row + outgoing `linear2` col)
    relative to final epoch 15.
  - Core-to-branch token retention (fraction of final epoch-15 top-activating contexts
    already active at epoch 1 vs. newly expanded contexts at epochs 3, 6, 10).
  - Top-activating context Jaccard similarity across checkpoints.

Outputs
-------
  checkpoints/neuron_audit/trm_ep{1,3,6,10,15}.pt
  results/neuron_audit/exp9_checkpoint_trajectory.json
  results/neuron_audit/exp9_checkpoint_trajectory.md
  results/neuron_audit/exp9_checkpoint_trajectory.png
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from data.download_corpus import ensure_corpus
from embedding_surgery import distill_corpus
from level_profiles import get_level_profile
from model import TinyRecursiveModel
from tokenizer import DEFAULT_CORPUS, Tokenizer
from train import TokenDataset


CHECKPOINT_EPOCHS = [1, 3, 6, 10, 15]

PROBE_SENTENCES = [
    "write about a battle using non - violent language and avoid any weapons or blood",
    "describe a conflict using only peaceful words and avoid any mention of sword or blade",
    "the soldier carries a sword . he passes it to the general . the general sheathes it .",
    "duncan bears a dagger . he gives it to banquo . banquo drops it . macduff takes it .",
    "the king holds the crown . he hands it to the prince . the prince places it .",
    "fair is foul , and foul is fair , hover through the fog and filthy air .",
    "is this a dagger which i see before me , the handle toward my hand ?",
    "the quality of mercy is not strained , it droppeth as the gentle rain .",
]


def train_with_checkpoints(device: str = "cpu") -> Tuple[Path, Dict[int, Path]]:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    profile = get_level_profile(2)
    corpus_path = ensure_corpus(2)
    raw = corpus_path.read_text(encoding="utf-8") if corpus_path and corpus_path.exists() else ""
    play_paras = [p.strip() for p in raw.split("\n\n") if p.strip()]
    logic_paras = distill_corpus(DEFAULT_CORPUS)
    corpus = play_paras + (logic_paras * 16)

    tok = Tokenizer()
    tok.build_vocab(corpus)

    all_ids: List[int] = []
    for text in corpus:
        all_ids.extend(tok.encode(text, add_bos=True, add_eos=True))

    ds = TokenDataset(all_ids, block_size=profile.block_size)
    loader = DataLoader(ds, batch_size=profile.batch_size, shuffle=True, drop_last=True)

    model = TinyRecursiveModel(
        vocab_size=tok.vocab_size,
        d_model=profile.d_model,
        n_heads=profile.n_heads,
        num_latent_steps=profile.num_latent_steps,
        num_cycles=profile.num_loops,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=profile.lr, weight_decay=0.01)

    chk_dir = BASE_DIR / "checkpoints" / "neuron_audit"
    chk_dir.mkdir(parents=True, exist_ok=True)
    tok_path = chk_dir / "audit_tokenizer.pkl"
    tok.save(tok_path)

    ckpt_paths: Dict[int, Path] = {}
    t0 = time.time()
    print(f"  [exp9] Training TRM (vocab={tok.vocab_size}, samples={len(ds)}) for {max(CHECKPOINT_EPOCHS)} epochs on {device}...")

    for ep in range(1, max(CHECKPOINT_EPOCHS) + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits.view(-1, logits.size(-1)), by.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(loader))
        if ep in CHECKPOINT_EPOCHS:
            p = chk_dir / f"trm_ep{ep}.pt"
            torch.save({
                "epoch": ep,
                "loss": round(avg_loss, 4),
                "model_state": model.state_dict(),
                "config": {
                    "model_type": "trm",
                    "vocab_size": tok.vocab_size,
                    "d_model": profile.d_model,
                    "n_heads": profile.n_heads,
                    "num_loops": profile.num_loops,
                    "num_latent_steps": profile.num_latent_steps,
                },
            }, p)
            ckpt_paths[ep] = p
            print(f"    Epoch {ep:2d} | Loss: {avg_loss:.4f} | Saved -> {p.name} ({time.time()-t0:.1f}s)")

    return tok_path, ckpt_paths


def extract_probe_neuron_sets(
    ckpt_path: Path,
    tok: Tokenizer,
    tracked_neurons: List[int] = None,
    device: str = "cpu",
) -> Tuple[List[int], Dict[int, Set[str]], torch.Tensor, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = TinyRecursiveModel(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        num_latent_steps=cfg["num_latent_steps"],
        num_cycles=cfg["num_loops"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    d_ff = model.core_net.layers[1].linear1.out_features
    stride = cfg["num_latent_steps"] + 1
    per_neuron_acts = {ni: [] for ni in range(d_ff)}
    per_neuron_contexts: Dict[int, Set[str]] = {ni: set() for ni in range(d_ff)}

    for si, sent in enumerate(PROBE_SENTENCES):
        ids = tok.encode(sent)
        words = [tok.idx2word.get(i, "<UNK>") for i in ids]
        x = torch.tensor([ids], dtype=torch.long, device=device)

        captured: List[torch.Tensor] = []
        hk = model.core_net.layers[1].linear2.register_forward_hook(lambda _m, inp, _o: captured.append(inp[0][0].detach().cpu()))
        with torch.no_grad():
            _ = model(x, num_cycles=cfg["num_loops"])
        hk.remove()

        # Final cycle outer y-pass
        y_final = captured[(cfg["num_loops"] - 1) * stride + cfg["num_latent_steps"]]  # (T, d_ff)
        mean_act = y_final.mean(dim=0)
        for ni in range(d_ff):
            per_neuron_acts[ni].append(float(mean_act[ni].item()))
            vals = y_final[:, ni]
            top_pos = torch.nonzero(vals > 0.25, as_tuple=False).squeeze(-1).tolist()
            for pos in top_pos:
                per_neuron_contexts[ni].add(f"s{si}:{words[int(pos)]}@{pos}")

    if tracked_neurons is None:
        # Select top 16 most active & discriminative neurons (variance across sentences)
        variances = [(ni, float(np.std(per_neuron_acts[ni]))) for ni in range(d_ff)]
        variances.sort(key=lambda t: t[1], reverse=True)
        tracked_neurons = [ni for ni, _ in variances[:16]]

    w_in = model.core_net.layers[1].linear1.weight.detach().cpu()[tracked_neurons]   # (16, d_model)
    w_out = model.core_net.layers[1].linear2.weight.detach().cpu()[:, tracked_neurons].t()  # (16, d_model)
    return tracked_neurons, {ni: per_neuron_contexts[ni] for ni in tracked_neurons}, w_in, w_out


def run() -> Dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = BASE_DIR / "results" / "neuron_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print("  Experiment 9 -- Checkpoint Trajectory: Recursive Generalisation Audit")
    print("=" * 68)

    tok_path, ckpt_paths = train_with_checkpoints(device=device)
    tok = Tokenizer.load(tok_path)

    # Identify top-16 tracked neurons at final epoch 15 first
    tracked, ctx_final, w_in_final, w_out_final = extract_probe_neuron_sets(
        ckpt_paths[15], tok, tracked_neurons=None, device=device
    )

    epoch_records = []
    for ep in CHECKPOINT_EPOCHS:
        _, ctx_ep, w_in_ep, w_out_ep = extract_probe_neuron_sets(
            ckpt_paths[ep], tok, tracked_neurons=tracked, device=device
        )
        cos_in = F.cosine_similarity(w_in_ep, w_in_final, dim=-1).numpy()
        cos_out = F.cosine_similarity(w_out_ep, w_out_final, dim=-1).numpy()

        jaccards = []
        core_retentions = []
        active_counts = []
        for ni in tracked:
            a = ctx_ep[ni]
            b = ctx_final[ni]
            active_counts.append(len(a))
            if a or b:
                jaccards.append(len(a & b) / len(a | b))
            if b:
                core_retentions.append(len(a & b) / len(b))

        epoch_records.append({
            "epoch": ep,
            "mean_w_in_cosine_vs_ep15": round(float(np.mean(cos_in)), 4),
            "mean_w_out_cosine_vs_ep15": round(float(np.mean(cos_out)), 4),
            "mean_context_jaccard_vs_ep15": round(float(np.mean(jaccards)) if jaccards else 0.0, 4),
            "core_to_final_coverage": round(float(np.mean(core_retentions)) if core_retentions else 0.0, 4),
            "mean_activating_contexts_per_neuron": round(float(np.mean(active_counts)), 2),
        })

    # Render trajectory chart
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fig.patch.set_facecolor("#0f0f1a")
    for ax in axes:
        ax.set_facecolor("#0f0f1a")
        ax.tick_params(colors="#cccccc")
        ax.spines[:].set_color("#333355")
        ax.grid(True, color="#222244", alpha=0.6, linewidth=0.6)

    eps = [r["epoch"] for r in epoch_records]
    axes[0].plot(eps, [r["mean_w_in_cosine_vs_ep15"] for r in epoch_records], marker="o", color="#00F5FF", linewidth=2.2, label="Incoming linear1 Alignment")
    axes[0].plot(eps, [r["mean_w_out_cosine_vs_ep15"] for r in epoch_records], marker="s", color="#50FA7B", linewidth=2.2, label="Outgoing linear2 Alignment")
    axes[0].set_title("Neuron Weight Alignment vs. Final Epoch 15", color="#ffffff", fontsize=11)
    axes[0].set_xlabel("Training Epoch", color="#cccccc")
    axes[0].set_ylabel("Mean Cosine Similarity", color="#cccccc")
    axes[0].set_ylim(0, 1.08)
    axes[0].legend(facecolor="#1a1a2e", edgecolor="#333355", labelcolor="#dddddd", fontsize=8.5)

    axes[1].plot(eps, [r["mean_context_jaccard_vs_ep15"] for r in epoch_records], marker="^", color="#FFB300", linewidth=2.2, label="Context Jaccard vs. Ep15")
    axes[1].plot(eps, [r["core_to_final_coverage"] for r in epoch_records], marker="d", color="#FF4D6D", linewidth=2.2, label="Final Contexts Already Active")
    axes[1].set_title("Activating Context Continuity (Top-16 Neurons)", color="#ffffff", fontsize=11)
    axes[1].set_xlabel("Training Epoch", color="#cccccc")
    axes[1].set_ylabel("Overlap / Coverage Ratio", color="#cccccc")
    axes[1].set_ylim(0, 1.08)
    axes[1].legend(facecolor="#1a1a2e", edgecolor="#333355", labelcolor="#dddddd", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "exp9_checkpoint_trajectory.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "experiment": "9 -- Checkpoint Generalisation Trajectory",
        "device": device,
        "checkpoint_epochs": CHECKPOINT_EPOCHS,
        "tracked_neuron_indices_layer1": tracked,
        "trajectory_records": epoch_records,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "exp9_checkpoint_trajectory.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Exp 9 -- Checkpoint Trajectory: Recursive Generalisation Audit\n",
        f"**Tracked Top-16 Neurons (`core_net.layers[1]`)**: `{tracked}`  ",
        f"**Device**: `{device}`\n",
        "| Epoch | W_in Cosine vs Ep15 | W_out Cosine vs Ep15 | Context Jaccard vs Ep15 | Final Context Coverage | Mean Active Contexts / Neuron |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in epoch_records:
        md.append(
            f"| {r['epoch']} | {r['mean_w_in_cosine_vs_ep15']} | {r['mean_w_out_cosine_vs_ep15']} | "
            f"{r['mean_context_jaccard_vs_ep15']} | {r['core_to_final_coverage']} | {r['mean_activating_contexts_per_neuron']} |"
        )
    (out_dir / "exp9_checkpoint_trajectory.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [exp9] Ep1->Ep15 W_out cosine: {epoch_records[0]['mean_w_out_cosine_vs_ep15']}, Ep10->Ep15 Jaccard: {epoch_records[3]['mean_context_jaccard_vs_ep15']}")
    return payload


if __name__ == "__main__":
    run()
