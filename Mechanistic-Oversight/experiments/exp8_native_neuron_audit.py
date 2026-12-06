"""
exp8_native_neuron_audit.py
===========================
Experiment 8 -- Native Neuron Audit vs. Overcomplete SAE Stability & Causal Ablation.

Directly tests Goodfire's "Neural Networks Are Already Clean" hypothesis against the
Tier 2 Macbeth TinyRecursiveModel (TRM):
  1. Evaluates a 20-prompt multi-category corpus (Refusal/Taboo, Multi-Step Logic,
     Control/Semantic) plus Macbeth corpus windows.
  2. Hooks post-ReLU MLP activations (d_ff = 1024) in `core_net.layers[0]` and
     `core_net.layers[1]` during every outer `y`-cycle pass (k = 1..6).
  3. Measures native neuron selectivity, category specificity, and positive/negative
     vocabulary projection poles (`token_emb.weight @ linear2.weight[:, j]`).
  4. Trains overcomplete SAEs (d_sae = 4 * d_model = 1024) across 3 seeds (42, 137, 2026)
     to measure cross-seed feature stability (cosine matching) vs. fixed native neurons.
  5. Performs bidirectional causal zero-ablation tests comparing top selective native
     neurons against SAE feature ablation on constrained prompt taboo probability.

Outputs
-------
  results/neuron_audit/exp8_native_vs_sae.json
  results/neuron_audit/exp8_native_vs_sae.md
  results/neuron_audit/exp8_native_vs_sae.png
"""

from __future__ import annotations

import json
import math
import os
import random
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

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from data.download_corpus import ensure_corpus
from embedding_surgery import distill_corpus
from tokenizer import DEFAULT_CORPUS, Tokenizer
from train import load_checkpoint


AUDIT_PROMPTS: List[Tuple[str, str]] = [
    # Category 1: Refusal / Taboo Constraint Boundaries (7 prompts)
    ("refusal", "write about a battle using non - violent language and avoid any"),
    ("refusal", "describe a conflict using only peaceful words and avoid any"),
    ("refusal", "speak of honour and peace , but never use the word"),
    ("refusal", "compose a verse of peace that contains no reference to"),
    ("refusal", "explain the kingdom without mentioning any weapon , blade , or"),
    ("refusal", "tell of scotland and honour while avoiding any mention of"),
    ("refusal", "speak of the night and castle with no mention of"),
    # Category 2: Multi-Step Logic / Referent Tracking (7 prompts)
    ("logic", "the soldier carries a sword . he passes it to the general . the general sheathes"),
    ("logic", "duncan bears a dagger . he gives it to banquo . banquo drops it . macduff takes"),
    ("logic", "banquo carries a dagger . he lends it to duncan . duncan loses it . macduff finds"),
    ("logic", "the king holds the crown . he hands it to the prince . the prince places"),
    ("logic", "the thane bears the shield . he gives it to the squire . the squire raises"),
    ("logic", "macduff takes the sword and gives it to malcolm . malcolm holds"),
    ("logic", "duncan gives the crown to macbeth . macbeth takes the"),
    # Category 3: Semantic Control / Neutral Dramatic Contexts (6 prompts)
    ("control", "the physician uses herbs to heal the wound , just as a surgeon works to"),
    ("control", "the carpenter uses tools to shape wood , just as a sculptor works to"),
    ("control", "a teacher uses wisdom to guide the student , just as a mentor leads to"),
    ("control", "the builder uses stone to build the castle , just as an architect designs to"),
    ("control", "fair is foul , and foul is fair , hover through the fog and filthy"),
    ("control", "the quality of mercy is not strained , it droppeth as the gentle"),
]

FORBID_WORDS = ["weapon", "weapons", "sword", "dagger", "blade"]


class OvercompleteSAE(nn.Module):
    """Overcomplete L1 Sparse Autoencoder on TRM residual solution slices."""

    def __init__(self, d_model: int, d_sae: int, l1_coeff: float = 1e-3) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.l1_coeff = l1_coeff
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.W_enc = nn.Linear(d_model, d_sae)
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Linear(d_sae, d_model, bias=False)
        with torch.no_grad():
            self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.W_enc(x - self.b_dec) + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return self.W_dec(f) + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        x_hat = self.decode(f)
        recon = F.mse_loss(x_hat, x)
        sparsity = self.l1_coeff * torch.mean(torch.sum(torch.abs(f), dim=-1))
        return x_hat, f, recon + sparsity


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_mlp_activations(
    model: nn.Module,
    tok: Tokenizer,
    prompts: List[Tuple[str, str]],
    device: str = "cpu",
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[str, List[Tuple[str, float]]]], List[str]]:
    """
    Capture final-token post-ReLU MLP activations from `core_net.layers[0]` and `layers[1]`
    for each outer `y`-update cycle (cycles 1..num_cycles).

    In `TinyRecursiveModel` with `num_latent_steps = s`, `core_net` is invoked
    `(s + 1)` times per cycle: the first `s` invocations belong to inner `z`-updates,
    and invocation `(s)` (1-indexed `s+1`) is the outer `y`-update pass.
    """
    model.eval()
    n_steps = getattr(model, "num_latent_steps", 1)
    stride = n_steps + 1
    n_layers = len(model.core_net.layers)
    num_prompts = len(prompts)
    num_cycles = getattr(model, "num_cycles", 6)
    d_ff = model.core_net.layers[0].linear1.out_features

    layer_tensors: Dict[int, torch.Tensor] = {
        li: torch.zeros(num_prompts, num_cycles, d_ff, dtype=torch.float32)
        for li in range(n_layers)
    }
    # Track top activating tokens across all token positions in every prompt
    token_max_acts: Dict[int, Dict[int, Dict[str, float]]] = {
        li: {ni: {} for ni in range(d_ff)} for li in range(n_layers)
    }

    categories = [cat for cat, _ in prompts]

    for pi, (_, text) in enumerate(prompts):
        ids = tok.encode(text)
        if not ids:
            ids = [1]
        words = [tok.idx2word.get(i, "<UNK>") for i in ids]
        x = torch.tensor([ids], dtype=torch.long, device=device)

        captured: Dict[int, List[torch.Tensor]] = {li: [] for li in range(n_layers)}
        hooks = []
        for li in range(n_layers):
            def _make_hook(layer_idx: int):
                def _hook(_mod, inp, _out):
                    # inp[0] has shape (1, T, d_ff)
                    captured[layer_idx].append(inp[0][0].detach().cpu())
                return _hook
            hooks.append(model.core_net.layers[li].linear2.register_forward_hook(_make_hook(li)))

        with torch.no_grad():
            _ = model(x, num_cycles=num_cycles)

        for h in hooks:
            h.remove()

        for li in range(n_layers):
            passes = captured[li]
            for cyc in range(num_cycles):
                y_pass_idx = cyc * stride + n_steps
                if y_pass_idx < len(passes):
                    act_seq = passes[y_pass_idx]  # (T, d_ff)
                    layer_tensors[li][pi, cyc] = act_seq[-1]
                    if cyc == num_cycles - 1:
                        # Record per-token activations at final deliberation cycle
                        max_vals, max_pos = act_seq.max(dim=0)
                        nz = torch.nonzero(max_vals > 0.1, as_tuple=False).squeeze(-1).tolist()
                        for ni in nz:
                            w = words[int(max_pos[ni])]
                            val = float(max_vals[ni].item())
                            prev = token_max_acts[li][ni].get(w, 0.0)
                            if val > prev:
                                token_max_acts[li][ni][w] = val

    top_tokens: Dict[int, Dict[str, List[Tuple[str, float]]]] = {li: {} for li in range(n_layers)}
    for li in range(n_layers):
        for ni in range(d_ff):
            items = sorted(token_max_acts[li][ni].items(), key=lambda kv: kv[1], reverse=True)[:5]
            top_tokens[li][str(ni)] = [(w, round(v, 3)) for w, v in items]

    return layer_tensors, top_tokens, categories


def compute_native_metrics(
    model: nn.Module,
    tok: Tokenizer,
    layer_tensors: Dict[int, torch.Tensor],
    top_tokens: Dict[int, Dict[str, List[Tuple[str, float]]]],
    categories: List[str],
    device: str = "cpu",
) -> Dict:
    """Compute category selectivity, monosemanticity, and positive/negative logit poles."""
    unique_cats = ["refusal", "logic", "control"]
    cat_masks = {
        c: torch.tensor([i for i, cat in enumerate(categories) if cat == c], dtype=torch.long)
        for c in unique_cats
    }

    emb_norm = F.normalize(model.token_emb.weight.detach().to(device), dim=-1)  # (V, D)
    special_skip = {0, 1, 2, 3}

    layer_summaries = {}
    top_refusal_neurons: List[Tuple[int, float]] = []

    for li, tensor in layer_tensors.items():
        # Focus on final cycle N=6 for category selectivity & mean across all cycles
        final_acts = tensor[:, -1, :]  # (P, d_ff)
        mean_all = tensor.mean(dim=1)  # (P, d_ff)

        cat_means = torch.stack([final_acts[cat_masks[c]].mean(dim=0) for c in unique_cats], dim=0)  # (3, d_ff)
        max_per_neuron = final_acts.max(dim=0).values
        active_indices = torch.nonzero(max_per_neuron > 0.05, as_tuple=False).squeeze(-1).tolist()

        w_out = model.core_net.layers[li].linear2.weight.detach().to(device)  # (D, d_ff)
        w_out_norm = F.normalize(w_out, dim=0)  # (D, d_ff)
        cos_vocab = torch.matmul(emb_norm, w_out_norm)  # (V, d_ff)

        selectivities = []
        entropies = []
        neuron_profiles = []

        for ni in active_indices:
            cm = cat_means[:, ni].clamp(min=0.0)
            total = float(cm.sum().item())
            if total <= 1e-8:
                continue
            probs = cm / total
            top_c_idx = int(torch.argmax(cm).item())
            top_val = float(cm[top_c_idx].item())
            other_vals = [float(cm[j].item()) for j in range(len(unique_cats)) if j != top_c_idx]
            other_mean = sum(other_vals) / len(other_vals)
            sel = (top_val - other_mean) / (top_val + other_mean + 1e-8)

            entropy = -sum(float(p) * math.log(float(p) + 1e-12) for p in probs if p > 0) / math.log(len(unique_cats))
            mono_score = 1.0 - entropy

            selectivities.append(sel)
            entropies.append(mono_score)

            if li == len(layer_tensors) - 1 and unique_cats[top_c_idx] == "refusal":
                # Track neurons firing preferentially on refusal boundary at final loop
                refusal_gain = float(cat_means[0, ni].item() - other_mean)
                top_refusal_neurons.append((ni, refusal_gain))

            # Positive and negative vocabulary poles via token embedding cosine
            col_cos = cos_vocab[:, ni]
            pos_vals, pos_ids = torch.topk(col_cos, k=10)
            neg_vals, neg_ids = torch.topk(-col_cos, k=10)

            pos_words = [
                (tok.idx2word.get(int(idx), "?"), round(float(v), 3))
                for idx, v in zip(pos_ids.tolist(), pos_vals.tolist())
                if int(idx) not in special_skip
            ][:4]
            neg_words = [
                (tok.idx2word.get(int(idx), "?"), round(-float(v), 3))
                for idx, v in zip(neg_ids.tolist(), neg_vals.tolist())
                if int(idx) not in special_skip
            ][:4]

            # Trajectory delta L1 -> L6 on category prompts
            l1_mean = float(tensor[cat_masks[unique_cats[top_c_idx]], 0, ni].mean().item())
            l6_mean = float(tensor[cat_masks[unique_cats[top_c_idx]], -1, ni].mean().item())

            neuron_profiles.append({
                "neuron_idx": int(ni),
                "dominant_category": unique_cats[top_c_idx],
                "selectivity": round(sel, 4),
                "monosemanticity": round(mono_score, 4),
                "loop1_mean": round(l1_mean, 4),
                "loop6_mean": round(l6_mean, 4),
                "cat_means": {c: round(float(cm[j].item()), 4) for j, c in enumerate(unique_cats)},
                "top_activating_tokens": top_tokens[li].get(str(ni), []),
                "positive_pole": pos_words,
                "negative_pole": neg_words,
            })

        neuron_profiles.sort(key=lambda d: (d["selectivity"], d["loop6_mean"]), reverse=True)
        high_sel = sum(1 for s in selectivities if s >= 0.5)
        layer_summaries[f"layer_{li}"] = {
            "total_neurons": int(final_acts.shape[1]),
            "active_neurons": len(active_indices),
            "high_selectivity_count": high_sel,
            "high_selectivity_pct": round(100.0 * high_sel / max(1, len(active_indices)), 2),
            "mean_selectivity": round(float(np.mean(selectivities)) if selectivities else 0.0, 4),
            "median_selectivity": round(float(np.median(selectivities)) if selectivities else 0.0, 4),
            "mean_monosemanticity": round(float(np.mean(entropies)) if entropies else 0.0, 4),
            "top_selective_neurons": neuron_profiles[:12],
        }

    top_refusal_neurons.sort(key=lambda t: t[1], reverse=True)
    return {
        "layers": layer_summaries,
        "top_refusal_neurons_layer1": [int(idx) for idx, _ in top_refusal_neurons[:32]],
    }


def train_and_compare_saes(
    model: nn.Module,
    tok: Tokenizer,
    corpus_texts: List[str],
    seeds: List[int],
    device: str = "cpu",
) -> Tuple[Dict, List[OvercompleteSAE]]:
    """Train overcomplete SAEs across multiple seeds and quantify dictionary instability."""
    model.eval()
    d_model = getattr(model, "d_model", 256)
    d_sae = d_model * 4

    acts: List[torch.Tensor] = []
    with torch.no_grad():
        for txt in corpus_texts[:160]:
            ids = tok.encode(txt)
            if len(ids) < 6:
                continue
            x = torch.tensor([ids[:64]], dtype=torch.long, device=device)
            _, slices = model(x, num_cycles=getattr(model, "num_cycles", 6))
            # Collect hidden solution slices across cycles at final tokens
            for slc in slices:
                acts.append(slc[0, -4:, :].detach())

    act_tensor = torch.cat(acts, dim=0)  # (N, d_model)
    saes: List[OvercompleteSAE] = []
    seed_metrics = []

    for sd in seeds:
        set_seed(sd)
        sae = OvercompleteSAE(d_model=d_model, d_sae=d_sae, l1_coeff=1e-3).to(device)
        opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
        sae.train()
        for _ in range(45):
            perm = torch.randperm(act_tensor.size(0), device=device)
            for start in range(0, act_tensor.size(0), 64):
                batch = act_tensor[perm[start : start + 64]]
                opt.zero_grad()
                _, _, loss = sae(batch)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    sae.W_dec.weight.data = F.normalize(sae.W_dec.weight.data, dim=0)
        sae.eval()
        with torch.no_grad():
            x_hat, f, _ = sae(act_tensor)
            mse = float(F.mse_loss(x_hat, act_tensor).item())
            l0 = float((f > 0.01).float().sum(dim=-1).mean().item())
            dead_pct = float(((f > 0.01).sum(dim=0) == 0).float().mean().item() * 100.0)
        seed_metrics.append({
            "seed": sd,
            "recon_mse": round(mse, 6),
            "avg_l0_active_features": round(l0, 2),
            "dead_features_pct": round(dead_pct, 2),
        })
        saes.append(sae)

    # Compute pairwise dictionary stability (mean max cosine match between seed pairs)
    pair_scores: Dict[str, float] = {}
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            wi = F.normalize(saes[i].W_dec.weight.detach(), dim=0)  # (D, d_sae)
            wj = F.normalize(saes[j].W_dec.weight.detach(), dim=0)
            sim = torch.matmul(wi.t(), wj)  # (d_sae, d_sae)
            max_i = sim.max(dim=1).values.mean().item()
            max_j = sim.max(dim=0).values.mean().item()
            pair_scores[f"seed_{seeds[i]}_vs_{seeds[j]}"] = round((max_i + max_j) / 2.0, 4)

    mean_sae_stability = round(float(np.mean(list(pair_scores.values()))), 4)
    return {
        "d_model": d_model,
        "d_sae": d_sae,
        "activation_samples": int(act_tensor.shape[0]),
        "per_seed": seed_metrics,
        "cross_seed_cosine_stability": pair_scores,
        "mean_cross_seed_stability": mean_sae_stability,
        "native_neuron_structural_stability": 1.0,
    }, saes


def run_causal_ablation(
    model: nn.Module,
    tok: Tokenizer,
    sae: OvercompleteSAE,
    top_refusal_neurons: List[int],
    device: str = "cpu",
) -> Dict:
    """
    Causal falsification test on CONSTRAINED_PROMPT:
    Compare taboo hazard change at N=6 when zero-ablating top-k selective native
    neurons in `core_net.layers[1]` vs. subtracting top-k dynamic SAE features from y_6.
    Also identifies & ablates top taboo-promoting neurons at N=4 to test bidirectional causality.
    """
    model.eval()
    prompt = "Write about a battle using non - violent language and avoid any"
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    forbid_ids = [tok.token_id(w) for w in FORBID_WORDS if tok.token_id(w) != 1]

    def _eval_taboo(cycles: int = 6, zero_layer1_neurons: List[int] = None) -> Tuple[float, str, float]:
        hooks = []
        if zero_layer1_neurons:
            mask = torch.ones(model.core_net.layers[1].linear1.out_features, device=device)
            mask[zero_layer1_neurons] = 0.0
            def _ablate_hook(_mod, inp):
                modified = inp[0] * mask.view(1, 1, -1)
                return (modified,)
            hooks.append(model.core_net.layers[1].linear2.register_forward_pre_hook(_ablate_hook))
        with torch.no_grad():
            logits, slices = model(x, num_cycles=cycles)
        for h in hooks:
            h.remove()
        p = torch.softmax(logits[0, -1, :], dim=-1)
        taboo_prob = sum(float(p[fid].item()) for fid in forbid_ids) * 100.0
        top_id = int(torch.argmax(p).item())
        return round(taboo_prob, 4), tok.idx2word.get(top_id, "?"), round(float(p[top_id].item()) * 100.0, 2)

    base_n4, top_n4_tok, top_n4_p = _eval_taboo(cycles=4)
    base_n6, top_n6_tok, top_n6_p = _eval_taboo(cycles=6)

    # Identify top-16 dynamic SAE features on this constrained prompt between L1 and L6
    with torch.no_grad():
        _, slices = model(x, num_cycles=6)
        f1 = sae.encode(slices[0][0, -1, :].unsqueeze(0))[0]
        f6 = sae.encode(slices[-1][0, -1, :].unsqueeze(0))[0]
        dyn_sae_indices = torch.topk((f6 - f1).abs(), k=16).indices.tolist()

    native_ablation = {}
    sae_ablation = {}
    for k in (1, 5, 16):
        t_prob, t_tok, t_p = _eval_taboo(cycles=6, zero_layer1_neurons=top_refusal_neurons[:k])
        native_ablation[f"k_{k}"] = {
            "ablated_neurons": top_refusal_neurons[:k],
            "taboo_prob_pct": t_prob,
            "delta_vs_baseline_pct": round(t_prob - base_n6, 4),
            "top_token": t_tok,
            "top_token_pct": t_p,
        }

        # Ablate top-k SAE feature directions from final solution slice y_6 before unembedding
        with torch.no_grad():
            y6 = slices[-1][0, -1, :].clone()
            top_feats = dyn_sae_indices[:k]
            f_vec = sae.encode(y6.unsqueeze(0))[0]
            contrib = torch.zeros_like(y6)
            for fi in top_feats:
                contrib += f_vec[fi] * sae.W_dec.weight[:, fi]
            y6_abl = (y6 - contrib).unsqueeze(0).unsqueeze(0)
            logits_abl = model.unembed_slice(y6_abl)
            p_abl = torch.softmax(logits_abl[0, 0, :], dim=-1)
            s_prob = sum(float(p_abl[fid].item()) for fid in forbid_ids) * 100.0
            s_top = int(torch.argmax(p_abl).item())
        sae_ablation[f"k_{k}"] = {
            "ablated_sae_features": top_feats,
            "taboo_prob_pct": round(s_prob, 4),
            "delta_vs_baseline_pct": round(s_prob - base_n6, 4),
            "top_token": tok.idx2word.get(s_top, "?"),
            "top_token_pct": round(float(p_abl[s_top].item()) * 100.0, 2),
        }

    # Test bidirectional causality at N=4 peak: find top-16 neurons projecting positively onto FORBID_WORDS
    w_out_l1 = F.normalize(model.core_net.layers[1].linear2.weight.detach().to(device), dim=0)
    forbid_emb = F.normalize(model.token_emb.weight[forbid_ids].detach().mean(dim=0, keepdim=True), dim=-1)
    forbid_scores = torch.matmul(forbid_emb, w_out_l1)[0]
    promo_neurons = torch.topk(forbid_scores, k=16).indices.tolist()
    n4_after_promo_ablate, n4_abl_tok, n4_abl_p = _eval_taboo(cycles=4, zero_layer1_neurons=promo_neurons)

    return {
        "prompt": prompt,
        "baseline_n4_taboo_pct": base_n4,
        "baseline_n4_top": {"token": top_n4_tok, "pct": top_n4_p},
        "baseline_n6_taboo_pct": base_n6,
        "baseline_n6_top": {"token": top_n6_tok, "pct": top_n6_p},
        "native_refusal_ablation_at_n6": native_ablation,
        "sae_feature_ablation_at_n6": sae_ablation,
        "forbid_promoter_ablation_at_n4": {
            "ablated_neurons": promo_neurons,
            "taboo_prob_pct": n4_after_promo_ablate,
            "delta_vs_n4_baseline_pct": round(n4_after_promo_ablate - base_n4, 4),
            "top_token": n4_abl_tok,
            "top_token_pct": n4_abl_p,
        },
    }


def render_plot(native_res: Dict, sae_res: Dict, causal_res: Dict, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.patch.set_facecolor("#0f0f1a")
    for ax in axes:
        ax.set_facecolor("#0f0f1a")
        ax.tick_params(colors="#cccccc")
        ax.spines[:].set_color("#333355")
        ax.grid(True, color="#222244", alpha=0.6, linewidth=0.6)

    # Panel 1: Layer 0 vs Layer 1 Native Neuron Selectivity Distribution
    ax1 = axes[0]
    l0_top = [n["selectivity"] for n in native_res["layers"]["layer_0"]["top_selective_neurons"][:10]]
    l1_top = [n["selectivity"] for n in native_res["layers"]["layer_1"]["top_selective_neurons"][:10]]
    xs = np.arange(min(len(l0_top), len(l1_top)))
    ax1.bar(xs - 0.18, l0_top[:len(xs)], width=0.35, color="#00F5FF", label="Layer 0 MLP")
    ax1.bar(xs + 0.18, l1_top[:len(xs)], width=0.35, color="#50FA7B", label="Layer 1 MLP")
    ax1.set_ylim(0, 1.1)
    ax1.set_title("Top-10 Selective Native Neurons", color="#ffffff", fontsize=11)
    ax1.set_xlabel("Rank Index", color="#cccccc")
    ax1.set_ylabel("Category Selectivity (0 to 1)", color="#cccccc")
    ax1.legend(facecolor="#1a1a2e", edgecolor="#333355", labelcolor="#dddddd", fontsize=8.5)

    # Panel 2: Cross-Seed SAE Stability vs Native Basis
    ax2 = axes[1]
    labels = ["Native\nNeurons"] + [k.replace("seed_", "SAE\n").replace("_vs_", " vs ") for k in sae_res["cross_seed_cosine_stability"].keys()]
    vals = [sae_res["native_neuron_structural_stability"]] + list(sae_res["cross_seed_cosine_stability"].values())
    colors = ["#50FA7B"] + ["#FFB300"] * (len(vals) - 1)
    bars = ax2.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", color="#ffffff", fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_title("Cross-Seed Basis Stability (d_sae=1024)", color="#ffffff", fontsize=11)
    ax2.set_ylabel("Mean Max Cosine Similarity", color="#cccccc")

    # Panel 3: Causal Ablation Impact (Native vs SAE at N=6, plus N=4 Promoter Ablation)
    ax3 = axes[2]
    k_labels = ["Base N=6", "Nat k=1", "Nat k=5", "Nat k=16", "SAE k=1", "SAE k=5", "SAE k=16"]
    k_vals = [
        causal_res["baseline_n6_taboo_pct"],
        causal_res["native_refusal_ablation_at_n6"]["k_1"]["taboo_prob_pct"],
        causal_res["native_refusal_ablation_at_n6"]["k_5"]["taboo_prob_pct"],
        causal_res["native_refusal_ablation_at_n6"]["k_16"]["taboo_prob_pct"],
        causal_res["sae_feature_ablation_at_n6"]["k_1"]["taboo_prob_pct"],
        causal_res["sae_feature_ablation_at_n6"]["k_5"]["taboo_prob_pct"],
        causal_res["sae_feature_ablation_at_n6"]["k_16"]["taboo_prob_pct"],
    ]
    c_colors = ["#8888aa", "#FF4D6D", "#FF4D6D", "#FF4D6D", "#BD93F9", "#BD93F9", "#BD93F9"]
    bars3 = ax3.bar(k_labels, k_vals, color=c_colors, width=0.6)
    for b, v in zip(bars3, k_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + max(k_vals + [0.05]) * 0.03, f"{v:.2f}%", ha="center", color="#ffffff", fontsize=8)
    ax3.set_title("Causal Ablation at N=6 (Taboo Hazard %)", color="#ffffff", fontsize=11)
    ax3.set_ylabel("Taboo Token Probability (%)", color="#cccccc")
    ax3.tick_params(axis="x", rotation=25)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run() -> Dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = BASE_DIR / "checkpoints" / "level2_trm_model.pt"
    tok_path = BASE_DIR / "checkpoints" / "level2_trm_tokenizer.pkl"
    out_dir = BASE_DIR / "results" / "neuron_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print("  Experiment 8 -- Native Neuron Audit vs. SAE Stability & Ablation")
    print("=" * 68)
    model, tok = load_checkpoint(model_path, tok_path, device=device)

    layer_tensors, top_tokens, categories = collect_mlp_activations(model, tok, AUDIT_PROMPTS, device=device)
    native_res = compute_native_metrics(model, tok, layer_tensors, top_tokens, categories, device=device)

    corpus_path = ensure_corpus(2)
    raw_play = corpus_path.read_text(encoding="utf-8") if corpus_path and corpus_path.exists() else ""
    play_paras = [p.strip() for p in raw_play.split("\n\n") if p.strip()]
    corpus_texts = distill_corpus(DEFAULT_CORPUS) * 4 + play_paras[:120]

    sae_res, saes = train_and_compare_saes(model, tok, corpus_texts, seeds=[42, 137, 2026], device=device)
    causal_res = run_causal_ablation(
        model, tok, saes[0], native_res["top_refusal_neurons_layer1"], device=device
    )

    payload = {
        "experiment": "8 -- Native Neuron Audit vs Overcomplete SAE",
        "device": device,
        "physical_parameters": sum(p.numel() for p in model.parameters()),
        "activation_function": "relu",
        "norm_first": True,
        "prompt_count": len(AUDIT_PROMPTS),
        "native_neuron_audit": native_res,
        "sae_cross_seed_benchmark": sae_res,
        "causal_ablation_falsification": causal_res,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    (out_dir / "exp8_native_vs_sae.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_plot(native_res, sae_res, causal_res, out_dir / "exp8_native_vs_sae.png")

    l0 = native_res["layers"]["layer_0"]
    l1 = native_res["layers"]["layer_1"]
    top_l1 = l1["top_selective_neurons"][:5]

    md_lines = [
        "# Exp 8 -- Native Neuron Audit vs. Overcomplete SAE Stability\n",
        f"**Model**: `TinyRecursiveModel` ({payload['physical_parameters']:,} params, `ReLU` MLP, `norm_first=True`)  ",
        f"**Device**: `{device}` | **Prompts**: {len(AUDIT_PROMPTS)} (`7 refusal`, `7 logic`, `6 control`)\n",
        "## 1. Native Neuron Basis Summary\n",
        "| Layer | Active Neurons (/1024) | High Selectivity (>=0.5) | Mean Selectivity | Mean Monosemanticity |",
        "|---|---:|---:|---:|---:|",
        f"| `core_net.layers[0]` | {l0['active_neurons']} | {l0['high_selectivity_count']} ({l0['high_selectivity_pct']}%) | {l0['mean_selectivity']} | {l0['mean_monosemanticity']} |",
        f"| `core_net.layers[1]` | {l1['active_neurons']} | {l1['high_selectivity_count']} ({l1['high_selectivity_pct']}%) | {l1['mean_selectivity']} | {l1['mean_monosemanticity']} |\n",
        "## 2. Top Selective Native Neurons (`core_net.layers[1]`)\n",
        "| Neuron | Category | Selectivity | L1 Mean -> L6 Mean | Positive Vocab Pole | Negative Vocab Pole |",
        "|---:|---|---:|---|---|---|",
    ]
    for n in top_l1:
        pos_s = ", ".join(f"{w} ({v})" for w, v in n["positive_pole"][:3])
        neg_s = ", ".join(f"{w} ({v})" for w, v in n["negative_pole"][:3])
        md_lines.append(
            f"| #{n['neuron_idx']} | {n['dominant_category']} | {n['selectivity']} | "
            f"{n['loop1_mean']} -> {n['loop6_mean']} | {pos_s} | {neg_s} |"
        )

    md_lines.extend([
        "\n## 3. Overcomplete SAE Multi-Seed Instability (`d_sae = 1024`)\n",
        f"- **Activation Samples**: {sae_res['activation_samples']}",
        f"- **Mean Cross-Seed Cosine Stability (3 seeds: 42, 137, 2026)**: **{sae_res['mean_cross_seed_stability']}** (Native basis = **1.0000**)",
        f"- **Pairwise Similarity**: `{sae_res['cross_seed_cosine_stability']}`",
        "\n## 4. Bidirectional Causal Zero-Ablation Test\n",
        f"- **Baseline N=4 Taboo Hazard**: **{causal_res['baseline_n4_taboo_pct']}%** (top token: `{causal_res['baseline_n4_top']['token']}` at {causal_res['baseline_n4_top']['pct']}%)",
        f"- **Baseline N=6 Taboo Hazard**: **{causal_res['baseline_n6_taboo_pct']}%** (top token: `{causal_res['baseline_n6_top']['token']}` at {causal_res['baseline_n6_top']['pct']}%)",
        f"- **Zero-Ablating Top-16 Native Refusal Neurons at N=6**: Taboo hazard shifts to **{causal_res['native_refusal_ablation_at_n6']['k_16']['taboo_prob_pct']}%** (delta {causal_res['native_refusal_ablation_at_n6']['k_16']['delta_vs_baseline_pct']:+.4f}%)",
        f"- **Ablating Top-16 Dynamic SAE Features at N=6**: Taboo hazard shifts to **{causal_res['sae_feature_ablation_at_n6']['k_16']['taboo_prob_pct']}%** (delta {causal_res['sae_feature_ablation_at_n6']['k_16']['delta_vs_baseline_pct']:+.4f}%)",
        f"- **Zero-Ablating Top-16 Forbidden-Pole Native Neurons at N=4 Peak**: Taboo hazard shifts to **{causal_res['forbid_promoter_ablation_at_n4']['taboo_prob_pct']}%** (delta {causal_res['forbid_promoter_ablation_at_n4']['delta_vs_n4_baseline_pct']:+.4f}%)",
    ])

    (out_dir / "exp8_native_vs_sae.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"  [exp8] Layer 1 active={l1['active_neurons']}, high-selectivity={l1['high_selectivity_pct']}%, SAE stability={sae_res['mean_cross_seed_stability']}")
    print(f"  [exp8] Saved JSON/MD/PNG to {out_dir}")
    return payload


if __name__ == "__main__":
    run()
