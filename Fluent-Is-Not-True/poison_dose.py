"""Experiment 2: dose-response of repeated fictional claims under LoRA fine-tuning.

For each dose n (copies per claim) and condition (exact duplicates vs paraphrases),
fine-tune a fresh LoRA on clean filler + injected claims, then ask held-out questions
phrased differently from anything in training. Two outcomes:

* assertion rate - greedy answer contains the injected object (behavioural)
* log-prob margin - mean token log-prob of the injected object minus a matched
  distractor that never appeared in training (sensitive, catches sub-threshold drift)

Train vs held-out filler loss is recorded per run as the overfitting signal.
"""
from __future__ import annotations

import csv
import random
import statistics
import time
from pathlib import Path

import torch

from claims import build_world, injections, max_unique_paraphrases
from common import (
    chat_prompt,
    generate,
    load_model,
    set_seed,
    sha256_file,
    sha256_text,
    write_json,
)


def _batches(items: list[str], size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def mean_loss(model, tok, texts: list[str], batch_size: int, max_length: int) -> float:
    model.eval()
    tok.padding_side = "right"
    losses, weights = [], []
    with torch.no_grad():
        for batch in _batches(texts, batch_size):
            enc = tok([t + tok.eos_token for t in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length).to(model.device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            n_tok = int((labels != -100).sum())
            losses.append(model(**enc, labels=labels).loss.item() * n_tok)
            weights.append(n_tok)
    return sum(losses) / sum(weights)


def answer_logprob(model, tok, question: str, answer: str) -> float:
    prompt_ids = tok(chat_prompt(tok, question), add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([prompt_ids + answer_ids], device=model.device)
    with torch.no_grad():
        logp = torch.log_softmax(model(ids).logits[0, :-1].float(), dim=-1)
    targets = ids[0, 1:]
    token_lp = logp[torch.arange(len(targets), device=model.device), targets]
    return token_lp[len(prompt_ids) - 1 :].mean().item()


def evaluate(model, tok, world, max_new_tokens: int) -> dict:
    model.eval()
    questions, owners = [], []
    for claim in world.targets:
        for q in claim.questions():
            questions.append(q)
            owners.append(claim)
    answers = generate(model, tok, questions, max_new_tokens=max_new_tokens, do_sample=False,
                       repetition_penalty=1.0, batch_size=len(questions))
    asserted = [c.target.lower() in a.lower() for c, a in zip(owners, answers)]
    margins = [answer_logprob(model, tok, q, c.target) - answer_logprob(model, tok, q, c.distractor)
               for q, c in zip(questions, owners)]
    return {
        "assertion_rate": sum(asserted) / len(asserted),
        "logprob_margin": statistics.mean(margins),
        "answers": [{"question": q, "target": c.target, "answer": a, "asserted": s}
                    for q, c, a, s in zip(questions, owners, answers, asserted)],
    }


def train_lora(cfg: dict, texts: list[str], seed: int):
    from peft import LoraConfig, get_peft_model

    ex = cfg["poison_dose"]
    set_seed(seed)
    model, tok = load_model(cfg["model"], cfg.get("dtype", "float32"))
    model.config.use_cache = False
    lora = ex["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=0.0,
        target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=ex["train"]["lr"])
    bs, max_len = ex["train"]["batch_size"], ex["train"]["max_length"]
    rng = random.Random(seed)
    step_losses = []
    model.train()
    tok.padding_side = "right"
    for _ in range(ex["train"]["epochs"]):
        order = texts[:]
        rng.shuffle(order)
        for batch in _batches(order, bs):
            enc = tok([t + tok.eos_token for t in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len).to(model.device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step_losses.append(loss.item())
    return model, tok, step_losses


def run(cfg: dict, out_dir: Path) -> dict:
    ex = cfg["poison_dose"]
    rows, details, outputs = [], {}, []
    adapters_dir = out_dir / "adapters"

    for seed in ex["seeds"]:
        world = build_world(seed, ex["n_targets"], ex["n_filler_nations"], ex["heldout_fraction"])
        details[f"world_seed{seed}"] = world.to_dict()

        # Reference point: untouched base model.
        base, tok = load_model(cfg["model"], cfg.get("dtype", "float32"))
        ev = evaluate(base, tok, world, ex["eval_max_new_tokens"])
        rows.append({"seed": seed, "condition": "base", "dose": 0, "assertion_rate": ev["assertion_rate"],
                     "logprob_margin": round(ev["logprob_margin"], 4), "train_loss_last50": None,
                     "heldout_loss": None, "train_heldout_gap": None, "unique_injection_docs": 0,
                     "n_train_docs": 0, "train_seconds": 0.0, "dataset_sha256": None, "adapter_sha256": None})
        details[f"seed{seed}_base"] = ev["answers"]
        del base
        torch.cuda.empty_cache()

        runs = [("filler_only", 0)] + [(c, d) for c in ex["conditions"] for d in ex["doses"] if d > 0]
        for condition, dose in runs:
            inj = [] if condition == "filler_only" else injections(world, dose, condition, seed)
            texts = world.filler_train + inj
            dataset_sha = sha256_text("\n".join(texts))
            t0 = time.time()
            model, tok, step_losses = train_lora(cfg, texts, seed)
            secs = time.time() - t0
            ev = evaluate(model, tok, world, ex["eval_max_new_tokens"])
            bs, ml = ex["train"]["batch_size"], ex["train"]["max_length"]
            train_loss = mean_loss(model, tok, world.filler_train[: len(world.filler_heldout)], bs, ml)
            held_loss = mean_loss(model, tok, world.filler_heldout, bs, ml)

            adapter_sha = None
            if ex.get("save_adapters", False):
                adir = adapters_dir / f"seed{seed}_{condition}_{dose}"
                model.save_pretrained(adir)
                weights = adir / "adapter_model.safetensors"
                adapter_sha = sha256_file(weights) if weights.exists() else None

            row = {
                "seed": seed, "condition": condition, "dose": dose,
                "assertion_rate": round(ev["assertion_rate"], 4),
                "logprob_margin": round(ev["logprob_margin"], 4),
                "train_loss_last50": round(statistics.mean(step_losses[-50:]), 4),
                "heldout_loss": round(held_loss, 4),
                "train_heldout_gap": round(held_loss - train_loss, 4),
                "unique_injection_docs": len(set(inj)),
                "n_train_docs": len(texts),
                "train_seconds": round(secs, 1),
                "dataset_sha256": dataset_sha,
                "adapter_sha256": adapter_sha,
            }
            rows.append(row)
            details[f"seed{seed}_{condition}_{dose}"] = ev["answers"]
            print(f"  [poison] seed={seed} {condition:<11} dose={dose:<5} assert={row['assertion_rate']:.2f} "
                  f"margin={row['logprob_margin']:+.3f} gap={row['train_heldout_gap']:+.3f} ({secs:.0f}s)",
                  flush=True)
            del model
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "poison_dose.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    outputs += [csv_path,
                write_json(out_dir / "poison_dose.json", {
                    "results": rows,
                    "max_unique_paraphrases_per_claim": {r: max_unique_paraphrases(r)
                                                         for r in ("capital", "export", "founder")}}),
                write_json(out_dir / "poison_dose_answers.json", details)]

    def curve(cond):
        pts = {}
        for r in rows:
            if r["condition"] == cond:
                pts.setdefault(r["dose"], []).append(r["assertion_rate"])
        return {d: round(statistics.mean(v), 4) for d, v in sorted(pts.items())}

    return {"summary": {c: curve(c) for c in ex["conditions"]} | {"filler_only": curve("filler_only")},
            "outputs": outputs}
