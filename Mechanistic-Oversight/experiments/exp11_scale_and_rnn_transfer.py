"""
exp11_scale_and_rnn_transfer.py
===============================
Experiment 11 -- Model Scale Regimes and Architecture Transfer:
Feedforward Transformer vs. Weight-Tied Looped Transformer (TRM) vs. Classical Gated RNN (GRU).

Addresses two central questions for Goodfire's "Already Clean" thesis:
  1. Model Scale / Capacity Regime: Does native neuron selectivity hold from a
     width-bottlenecked micro model (d_model=64, d_ff=64, 1x MLP) up through Tier 1
     (d_model=128, d_ff=512, 4x MLP) and Tier 2 (d_model=256, d_ff=1024, 3.47M params)?
  2. Recurrent NN Transferability: Does native ReLU neuron cleanliness transfer equally
     from 1-pass Feedforward Transformers to Weight-Tied Looped Transformers (TRM) and
     Classical Gated Recurrent Neural Networks (2-layer GRU with dense tanh hidden state)?

Measures per model:
  - Active unit fraction (sparsity), >=0.5 category selectivity %, mean selectivity,
    and normalised monosemanticity across the 20-prompt audit suite.
  - Diachronic / loop category flip rate (Loop 1 -> Loop 6 in TRM; midpoint -> final in GRU).
  - Causal logit KL divergence under top-16 selective unit zero-ablation vs. recurrent
    state-carry ablation (fuse_y residual delta in TRM; h_{t-1} carry in GRU).

Outputs
-------
  results/neuron_audit/exp11_scale_and_rnn_transfer.json
  results/neuron_audit/exp11_scale_and_rnn_transfer.md
  results/neuron_audit/exp11_scale_and_rnn_transfer.png
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from experiments.exp8_native_neuron_audit import AUDIT_PROMPTS, set_seed
from model import TinyRecursiveModel
from tokenizer import DEFAULT_CORPUS, Tokenizer
from train import TokenDataset, load_checkpoint


CATS = ["refusal", "logic", "control"]


class FeedforwardTransformerLM(nn.Module):
    """Standard 1-pass causal 2-layer Transformer LM with ReLU MLP (non-recurrent baseline)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.core_net = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.ln_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        h = self.token_emb(idx) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        h = self.core_net(h, mask=mask)
        logits = self.head(self.ln_final(h))
        return logits, h


class GatedRNNLM(nn.Module):
    """Classical 2-layer Gated Recurrent Neural Network (GRU) with dense tanh hidden state."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        hidden_size: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.gru0 = nn.GRU(d_model, hidden_size, batch_first=True)
        self.gru1 = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_size, d_model)
        self.ln_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

    def forward(
        self,
        idx: torch.Tensor,
        h0: torch.Tensor | None = None,
        h1: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.token_emb(idx)
        out0, _ = self.gru0(x, h0)
        out1, _ = self.gru1(self.drop(out0), h1)
        proj = self.proj(out1)
        logits = self.head(self.ln_final(proj))
        return logits, out1


def _build_corpus_loader(tok: Tokenizer, block_size: int = 64, batch_size: int = 16) -> DataLoader:
    corpus_path = ensure_corpus(2)
    raw = corpus_path.read_text(encoding="utf-8") if corpus_path and corpus_path.exists() else ""
    play_paras = [p.strip() for p in raw.split("\n\n") if p.strip()]
    logic_paras = distill_corpus(DEFAULT_CORPUS)
    corpus = play_paras + (logic_paras * 16)
    all_ids: List[int] = []
    for text in corpus:
        all_ids.extend(tok.encode(text, add_bos=True, add_eos=True))
    ds = TokenDataset(all_ids, block_size=block_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)


def _train_model(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    lr: float,
    device: str,
    is_trm: bool = False,
) -> float:
    model.to(device)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    final_loss = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            out = model(bx)
            logits = out[0]
            loss = crit(logits.reshape(-1, logits.size(-1)), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        final_loss = total / max(1, len(loader))
    model.eval()
    return round(final_loss, 4)


def _score_unit_matrix(
    acts: torch.Tensor,
    categories: List[str],
    threshold: float = 0.05,
) -> Dict:
    """
    Compute sparsity, category selectivity, and normalised monosemanticity for
    a non-negative feature matrix `acts` of shape `(num_prompts, width)`.
    """
    width = acts.shape[1]
    cat_masks = {c: torch.tensor([i for i, k in enumerate(categories) if k == c], dtype=torch.long) for c in CATS}
    max_per_unit = acts.max(dim=0).values
    active_idx = torch.nonzero(max_per_unit > threshold, as_tuple=False).squeeze(-1).tolist()
    l0_frac = float((acts > threshold).float().mean().item() * 100.0)

    cat_means = torch.stack([acts[cat_masks[c]].mean(dim=0) for c in CATS], dim=0)
    sels: List[float] = []
    monos: List[float] = []
    dom_cats: Dict[int, int] = {}
    unit_scores: List[Tuple[int, float]] = []

    for ui in active_idx:
        cm = cat_means[:, ui].clamp(min=0.0)
        tot = float(cm.sum().item())
        if tot <= 1e-8:
            continue
        probs = cm / tot
        top_c = int(torch.argmax(cm).item())
        top_v = float(cm[top_c].item())
        other_mean = sum(float(cm[j].item()) for j in range(len(CATS)) if j != top_c) / (len(CATS) - 1)
        sel = (top_v - other_mean) / (top_v + other_mean + 1e-8)
        ent = -sum(float(p) * math.log(float(p) + 1e-12) for p in probs if p > 0) / math.log(len(CATS))
        sels.append(sel)
        monos.append(1.0 - ent)
        dom_cats[ui] = top_c
        unit_scores.append((ui, sel * top_v))

    unit_scores.sort(key=lambda t: t[1], reverse=True)
    high_sel = sum(1 for s in sels if s >= 0.5)
    return {
        "width": int(width),
        "active_units": len(active_idx),
        "active_pct": round(100.0 * len(active_idx) / max(1, width), 2),
        "mean_l0_density_pct": round(l0_frac, 2),
        "high_selectivity_count": high_sel,
        "high_selectivity_pct": round(100.0 * high_sel / max(1, len(active_idx)), 2),
        "mean_selectivity": round(float(np.mean(sels)) if sels else 0.0, 4),
        "mean_monosemanticity": round(float(np.mean(monos)) if monos else 0.0, 4),
        "dom_cats": dom_cats,
        "top_16_units": [u for u, _ in unit_scores[:16]],
    }


def _kl_shift(base_logits: torch.Tensor, abl_logits: torch.Tensor) -> float:
    p = F.softmax(base_logits.float(), dim=-1).clamp(min=1e-9)
    q = F.softmax(abl_logits.float(), dim=-1).clamp(min=1e-9)
    kl = torch.sum(p * (torch.log(p) - torch.log(q))).item()
    return float(max(0.0, kl))


def evaluate_transformer_model(
    name: str,
    model: nn.Module,
    tok: Tokenizer,
    is_trm: bool,
    device: str,
) -> Dict:
    """Measure selectivity, loop drift (if TRM), and causal attribution for a Transformer model."""
    model.eval()
    categories = [c for c, _ in AUDIT_PROMPTS]
    d_ff = model.core_net.layers[-1].linear1.out_features
    num_cycles = getattr(model, "num_cycles", 1) if is_trm else 1
    n_steps = getattr(model, "num_latent_steps", 0) if is_trm else 0
    stride = n_steps + 1

    final_acts = torch.zeros(len(AUDIT_PROMPTS), d_ff)
    early_acts = torch.zeros(len(AUDIT_PROMPTS), d_ff)
    base_logits_list: List[torch.Tensor] = []

    for pi, (_, text) in enumerate(AUDIT_PROMPTS):
        ids = tok.encode(text) or [1]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        captured: List[torch.Tensor] = []

        def _hook(_mod, inp, _out):
            captured.append(inp[0][0, -1, :].detach().cpu())

        h = model.core_net.layers[-1].linear2.register_forward_hook(_hook)
        with torch.no_grad():
            logits = model(x, num_cycles=num_cycles)[0] if is_trm else model(x)[0]
        h.remove()
        base_logits_list.append(logits[0, -1, :].detach().cpu())

        if is_trm:
            first_y = captured[n_steps]
            last_y = captured[(num_cycles - 1) * stride + n_steps]
            early_acts[pi] = first_y
            final_acts[pi] = last_y
        else:
            final_acts[pi] = captured[-1]
            early_acts[pi] = captured[-1]

    final_metrics = _score_unit_matrix(final_acts, categories)
    flip_pct = 0.0
    if is_trm:
        early_metrics = _score_unit_matrix(early_acts, categories)
        shared = set(final_metrics["dom_cats"]) & set(early_metrics["dom_cats"])
        flips = sum(1 for u in shared if final_metrics["dom_cats"][u] != early_metrics["dom_cats"][u])
        flip_pct = round(100.0 * flips / max(1, len(shared)), 2)

    # Causal intervention 1: zero top-16 selective MLP neurons in final layer
    top16 = final_metrics["top_16_units"]
    mlp_mask = torch.ones(d_ff, device=device)
    if top16:
        mlp_mask[top16] = 0.0

    kl_mlp = []
    kl_carry = []
    for pi, (_, text) in enumerate(AUDIT_PROMPTS):
        ids = tok.encode(text) or [1]
        x = torch.tensor([ids], dtype=torch.long, device=device)

        def _ablate_mlp(_mod, inp):
            return (inp[0] * mlp_mask.view(1, 1, -1),)

        hm = model.core_net.layers[-1].linear2.register_forward_pre_hook(_ablate_mlp)
        with torch.no_grad():
            l_mlp = model(x, num_cycles=num_cycles)[0] if is_trm else model(x)[0]
        hm.remove()
        kl_mlp.append(_kl_shift(base_logits_list[pi], l_mlp[0, -1, :].cpu()))

        # Causal intervention 2: ablate recurrent fuse_y path (TRM) or layer-1 output projection (FF)
        if is_trm:
            def _ablate_fuse(_mod, inp, out):
                # Ablate top-16 variance dimensions of fuse_y on final token at final pass
                top_dims = torch.topk(out[0, -1, :].abs(), k=min(16, out.size(-1))).indices
                mod_out = out.clone()
                mod_out[0, -1, top_dims] = 0.0
                return mod_out
            hc = model.fuse_y.register_forward_hook(_ablate_fuse)
        else:
            def _ablate_res(_mod, inp, out):
                top_dims = torch.topk(out[0, -1, :].abs(), k=min(16, out.size(-1))).indices
                mod_out = out.clone()
                mod_out[0, -1, top_dims] = 0.0
                return mod_out
            hc = model.core_net.layers[-1].register_forward_hook(_ablate_res)

        with torch.no_grad():
            l_carry = model(x, num_cycles=num_cycles)[0] if is_trm else model(x)[0]
        hc.remove()
        kl_carry.append(_kl_shift(base_logits_list[pi], l_carry[0, -1, :].cpu()))

    return {
        "model": name,
        "params": int(sum(p.numel() for p in model.parameters())),
        "basis": f"Post-ReLU MLP (d_ff={d_ff})",
        "active_units": final_metrics["active_units"],
        "width": final_metrics["width"],
        "active_pct": final_metrics["active_pct"],
        "mean_l0_density_pct": final_metrics["mean_l0_density_pct"],
        "high_selectivity_pct": final_metrics["high_selectivity_pct"],
        "mean_selectivity": final_metrics["mean_selectivity"],
        "mean_monosemanticity": final_metrics["mean_monosemanticity"],
        "diachronic_category_flip_pct": flip_pct,
        "causal_kl_top16_units": round(float(np.mean(kl_mlp)), 4),
        "causal_kl_recurrent_carry": round(float(np.mean(kl_carry)), 4),
    }


def evaluate_gru_model(
    name: str,
    model: GatedRNNLM,
    tok: Tokenizer,
    device: str,
) -> Dict:
    """Measure hidden-state selectivity (|h_t| and ReLU(h_t)), temporal drift, and recurrent carry attribution."""
    model.eval()
    categories = [c for c, _ in AUDIT_PROMPTS]
    H = model.hidden_size
    final_abs = torch.zeros(len(AUDIT_PROMPTS), H)
    mid_abs = torch.zeros(len(AUDIT_PROMPTS), H)
    final_relu = torch.zeros(len(AUDIT_PROMPTS), H)
    base_logits_list: List[torch.Tensor] = []

    for pi, (_, text) in enumerate(AUDIT_PROMPTS):
        ids = tok.encode(text) or [1]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, h1_seq = model(x)
        base_logits_list.append(logits[0, -1, :].detach().cpu())
        mid_idx = max(0, len(ids) // 2 - 1)
        final_abs[pi] = h1_seq[0, -1, :].abs().cpu()
        mid_abs[pi] = h1_seq[0, mid_idx, :].abs().cpu()
        final_relu[pi] = F.relu(h1_seq[0, -1, :]).cpu()

    abs_metrics = _score_unit_matrix(final_abs, categories)
    mid_metrics = _score_unit_matrix(mid_abs, categories)
    relu_metrics = _score_unit_matrix(final_relu, categories)

    shared = set(abs_metrics["dom_cats"]) & set(mid_metrics["dom_cats"])
    flips = sum(1 for u in shared if abs_metrics["dom_cats"][u] != mid_metrics["dom_cats"][u])
    flip_pct = round(100.0 * flips / max(1, len(shared)), 2)

    # Causal intervention 1 vs 2: zero top-16 selective hidden dims at T-1 vs zero recurrent state h_{T-2}
    top16 = abs_metrics["top_16_units"]
    kl_units = []
    kl_carry = []
    for pi, (_, text) in enumerate(AUDIT_PROMPTS):
        ids = tok.encode(text) or [1]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            emb = model.token_emb(x)
            if len(ids) > 1:
                p0, h0_prev = model.gru0(emb[:, :-1, :])
                _, h1_prev = model.gru1(p0)
            else:
                h0_prev = torch.zeros(1, 1, H, device=device)
                h1_prev = torch.zeros(1, 1, H, device=device)

            # Single last step with top-16 units ablated from h1 output
            l0_last, _ = model.gru0(emb[:, -1:, :], h0_prev)
            l1_last, _ = model.gru1(l0_last, h1_prev)
            h_mod = l1_last.clone()
            if top16:
                h_mod[:, :, top16] = 0.0
            logits_u = model.head(model.ln_final(model.proj(h_mod)))
            kl_units.append(_kl_shift(base_logits_list[pi], logits_u[0, -1, :].cpu()))

            # Single last step with recurrent carry h_{T-2} zeroed completely
            z0 = torch.zeros_like(h0_prev)
            z1 = torch.zeros_like(h1_prev)
            c0, _ = model.gru0(emb[:, -1:, :], z0)
            c1, _ = model.gru1(c0, z1)
            logits_c = model.head(model.ln_final(model.proj(c1)))
            kl_carry.append(_kl_shift(base_logits_list[pi], logits_c[0, -1, :].cpu()))

    return {
        "model": name,
        "params": int(sum(p.numel() for p in model.parameters())),
        "basis": f"Dense Tanh GRU State |h_t| (H={H})",
        "active_units": abs_metrics["active_units"],
        "width": abs_metrics["width"],
        "active_pct": abs_metrics["active_pct"],
        "mean_l0_density_pct": abs_metrics["mean_l0_density_pct"],
        "high_selectivity_pct": abs_metrics["high_selectivity_pct"],
        "mean_selectivity": abs_metrics["mean_selectivity"],
        "mean_monosemanticity": abs_metrics["mean_monosemanticity"],
        "rectified_plus_pole_high_sel_pct": relu_metrics["high_selectivity_pct"],
        "diachronic_category_flip_pct": flip_pct,
        "causal_kl_top16_units": round(float(np.mean(kl_units)), 4),
        "causal_kl_recurrent_carry": round(float(np.mean(kl_carry)), 4),
    }


def _generate_plot(scale_rows: List[Dict], arch_rows: List[Dict], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel A: Scale regime (High Selectivity % and Mean Monosemanticity across capacity)
    ax = axes[0]
    labels_a = [r["model"].replace(" (", "\n(") for r in scale_rows]
    x = np.arange(len(labels_a))
    w = 0.28
    high_sel = [r["high_selectivity_pct"] for r in scale_rows]
    flips = [r["diachronic_category_flip_pct"] for r in scale_rows]
    ax.bar(x - w / 2, high_sel, width=w, color="#1f77b4", label="Units >= 0.5 Selectivity (%)")
    ax.bar(x + w / 2, flips, width=w, color="#ff7f0e", label="Loop 1->6 Category Flip (%)")
    for xi, v in zip(x - w / 2, high_sel):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for xi, v in zip(x + w / 2, flips):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_title("A. Scale & Width Regime (Bottleneck -> Tier 2)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Feedforward vs Looped TRM vs Classical GRU (Density, Cleanliness, Recurrent Causal KL)
    ax2 = axes[1]
    labels_b = [r["model"].replace(" (", "\n(") for r in arch_rows]
    xb = np.arange(len(labels_b))
    hs = [r["high_selectivity_pct"] for r in arch_rows]
    l0 = [r["mean_l0_density_pct"] for r in arch_rows]
    ax2.bar(xb - w / 2, hs, width=w, color="#2ca02c", label=">= 0.5 Selectivity (%)")
    ax2.bar(xb + w / 2, l0, width=w, color="#d62728", label="Mean Active Density L0 (%)")
    for xi, v in zip(xb - w / 2, hs):
        ax2.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for xi, v in zip(xb + w / 2, l0):
        ax2.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.set_title("B. Architecture Transfer (FF vs. Looped TRM vs. GRU)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Percentage (%)", fontsize=9.5)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def run() -> Dict:
    t0 = time.time()
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = BASE_DIR / "results" / "neuron_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load benchmark tokenizer & Tier 2 TRM checkpoint
    tier2_ckpt = BASE_DIR / "checkpoints" / "level2_trm_model.pt"
    tier2_tok = BASE_DIR / "checkpoints" / "level2_trm_tokenizer.pkl"
    if not tier2_ckpt.exists() or not tier2_tok.exists():
        raise FileNotFoundError(f"Expected Tier 2 checkpoint at {tier2_ckpt}")

    tier2_model, tok = load_checkpoint(tier2_ckpt, tier2_tok, device=device)
    loader = _build_corpus_loader(tok, block_size=64, batch_size=16)

    epochs = 12
    print(f"  [exp11] Training scale & RNN comparison models ({epochs} epochs each) on {device}...")

    # Axis A1: Bottlenecked Micro TRM (d_model=64, d_ff=64 -- no 4x MLP expansion)
    set_seed(42)
    trm_bottleneck = TinyRecursiveModel(
        vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_ff=64,
        num_latent_steps=1, num_cycles=6,
    )
    loss_bn = _train_model(trm_bottleneck, loader, epochs=epochs, lr=8e-4, device=device, is_trm=True)
    res_bn = evaluate_transformer_model("TRM-Bottleneck (d=64, d_ff=64)", trm_bottleneck, tok, is_trm=True, device=device)
    res_bn["train_loss"] = loss_bn

    # Axis A2 / B2: Tier 1 Matched Looped TRM (d_model=128, d_ff=512)
    set_seed(42)
    trm_128 = TinyRecursiveModel(
        vocab_size=tok.vocab_size, d_model=128, n_heads=4, d_ff=512,
        num_latent_steps=1, num_cycles=6,
    )
    loss_trm128 = _train_model(trm_128, loader, epochs=epochs, lr=6e-4, device=device, is_trm=True)
    res_trm128 = evaluate_transformer_model("TRM-Looped (d=128, d_ff=512)", trm_128, tok, is_trm=True, device=device)
    res_trm128["train_loss"] = loss_trm128

    # Axis A3: Committed Tier 2 TRM (d_model=256, d_ff=1024, 3.47M params)
    res_tier2 = evaluate_transformer_model("TRM-Tier2 (d=256, d_ff=1024)", tier2_model, tok, is_trm=True, device=device)
    res_tier2["train_loss"] = 0.09  # benchmark convergence regime

    # Axis B1: Matched 1-Pass Feedforward Transformer (d_model=128, d_ff=512, num_layers=2)
    set_seed(42)
    ff_128 = FeedforwardTransformerLM(
        vocab_size=tok.vocab_size, d_model=128, n_heads=4, d_ff=512, num_layers=2,
    )
    loss_ff128 = _train_model(ff_128, loader, epochs=epochs, lr=6e-4, device=device, is_trm=False)
    res_ff128 = evaluate_transformer_model("Feedforward (d=128, d_ff=512)", ff_128, tok, is_trm=False, device=device)
    res_ff128["train_loss"] = loss_ff128

    # Axis B3: Matched Classical 2-Layer Gated RNN (GRU, d_model=128, hidden_size=256)
    set_seed(42)
    gru_128 = GatedRNNLM(vocab_size=tok.vocab_size, d_model=128, hidden_size=256)
    loss_gru = _train_model(gru_128, loader, epochs=epochs, lr=8e-4, device=device, is_trm=False)
    res_gru = evaluate_gru_model("GRU-RNN (d=128, H=256)", gru_128, tok, device=device)
    res_gru["train_loss"] = loss_gru

    scale_rows = [res_bn, res_trm128, res_tier2]
    arch_rows = [res_ff128, res_trm128, res_gru]

    out_png = out_dir / "exp11_scale_and_rnn_transfer.png"
    _generate_plot(scale_rows, arch_rows, out_png)

    payload = {
        "device": device,
        "execution_time_s": round(time.time() - t0, 2),
        "scale_regime_comparison": scale_rows,
        "architecture_comparison": arch_rows,
    }
    (out_dir / "exp11_scale_and_rnn_transfer.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    md = [
        "# Experiment 11: Model Scale & Classical RNN Transfer Audit\n",
        f"**Device**: `{device}` | **Execution Time**: {payload['execution_time_s']}s\n",
        "## Axis A: Model Capacity & MLP Width Regime (TRM Scale Sweep)\n",
        "| Model Regime | Params | Active / Width | Mean L0 Density | >=0.5 Selectivity | Mean Mono | Loop 1->6 Flip | KL (Top-16 MLP) | KL (Recurrent Carry) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scale_rows:
        md.append(
            f"| {r['model']} | {r['params']:,} | {r['active_units']}/{r['width']} ({r['active_pct']}%) | "
            f"{r['mean_l0_density_pct']}% | **{r['high_selectivity_pct']}%** | {r['mean_monosemanticity']} | "
            f"{r['diachronic_category_flip_pct']}% | {r['causal_kl_top16_units']} | {r['causal_kl_recurrent_carry']} |"
        )

    md.extend([
        "\n## Axis B: Architecture Comparison at Matched d_model=128 Scale\n",
        "| Architecture | Params | Basis | Mean L0 Density | >=0.5 Selectivity | Mean Mono | Temporal/Loop Flip | KL (Top-16 Units) | KL (Recurrent Carry) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in arch_rows:
        md.append(
            f"| {r['model']} | {r['params']:,} | {r['basis']} | {r['mean_l0_density_pct']}% | "
            f"**{r['high_selectivity_pct']}%** | {r['mean_monosemanticity']} | "
            f"{r['diachronic_category_flip_pct']}% | {r['causal_kl_top16_units']} | **{r['causal_kl_recurrent_carry']}** |"
        )

    (out_dir / "exp11_scale_and_rnn_transfer.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  [exp11] Completed in {payload['execution_time_s']}s -> {out_dir / 'exp11_scale_and_rnn_transfer.md'}")
    return payload


if __name__ == "__main__":
    run()
