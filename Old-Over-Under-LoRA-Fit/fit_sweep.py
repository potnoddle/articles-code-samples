"""Fit sweep experiments: capacity x epochs and training data size vs. over/under-training."""
from __future__ import annotations

import csv
import gc
import json
import random
import statistics
import time
from pathlib import Path

from common import generate, load_model, set_seed, write_json
from task import GENERAL_SENTENCES, build_masked_batch, make_split


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _target_loss(model, tok, items: list[dict], batch_size: int, max_length: int) -> float:
    import torch

    model.eval()
    losses, weights = [], []
    with torch.no_grad():
        for batch in _batches(items, batch_size):
            input_ids, attn, labels = build_masked_batch(tok, batch, max_length)
            input_ids = input_ids.to(model.device)
            attn = attn.to(model.device)
            labels = labels.to(model.device)
            n_tok = int((labels != -100).sum())
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            losses.append(out.loss.item() * n_tok)
            weights.append(n_tok)
    return sum(losses) / max(sum(weights), 1)


def _sentence_loss(model, tok, texts: list[str], batch_size: int, max_length: int) -> float:
    import torch

    model.eval()
    tok.padding_side = "right"
    losses, weights = [], []
    eos = tok.eos_token or ""
    with torch.no_grad():
        for batch in _batches(texts, batch_size):
            enc = tok(
                [t + eos for t in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(model.device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            n_tok = int((labels != -100).sum())
            losses.append(model(**enc, labels=labels).loss.item() * n_tok)
            weights.append(n_tok)
    return sum(losses) / max(sum(weights), 1)


def _eval_split(model, tok, items: list[dict], expected_field: str, batch_size: int) -> tuple[float, list[str]]:
    if not items:
        return 0.0, []
    model.config.use_cache = True
    prompts = [it["prompt"] for it in items]
    outs = generate(
        model,
        tok,
        prompts,
        max_new_tokens=6,
        do_sample=False,
        repetition_penalty=1.0,
        batch_size=batch_size,
        chat=False,
    )
    hits = [it[expected_field] in out for it, out in zip(items, outs)]
    return sum(hits) / len(hits), outs


def _evaluate_epoch(
    model,
    tok,
    train_items: list[dict],
    heldout_items: list[dict],
    base_general_loss: float,
    cfg: dict,
) -> tuple[dict, list[dict]]:
    tr = cfg["train"]
    eval_bs = tr.get("eval_batch_size", 160)
    max_len = tr["max_length"]
    clean_cap = tr.get("train_eval_clean_cap", 192)

    clean_train = sorted((it for it in train_items if not it["noisy"]), key=lambda x: x["id"])[:clean_cap]
    noisy_train = sorted((it for it in train_items if it["noisy"]), key=lambda x: x["id"])
    train_eval = clean_train + noisy_train

    tr_loss = _target_loss(model, tok, train_items, eval_bs, max_len)
    val_loss = _target_loss(model, tok, heldout_items, eval_bs, max_len)
    held_acc, held_outs = _eval_split(model, tok, heldout_items, "clean_code", eval_bs)
    _, train_eval_outs = _eval_split(model, tok, train_eval, "clean_code", eval_bs)

    n_clean = len(clean_train)
    clean_hits = [it["clean_code"] in out for it, out in zip(clean_train, train_eval_outs[:n_clean])]
    noisy_hits = [it["code"] in out for it, out in zip(noisy_train, train_eval_outs[n_clean:])]
    tr_clean_acc = sum(clean_hits) / len(clean_hits) if clean_hits else 0.0
    noisy_mem = sum(noisy_hits) / len(noisy_hits) if noisy_hits else 0.0

    gen_loss = _sentence_loss(model, tok, GENERAL_SENTENCES[:100], eval_bs, max_len)

    metrics = {
        "train_loss": round(tr_loss, 4),
        "val_loss": round(val_loss, 4),
        "heldout_acc": round(held_acc, 4),
        "train_clean_acc": round(tr_clean_acc, 4),
        "noisy_memorisation": round(noisy_mem, 4),
        "general_loss_delta": round(gen_loss - base_general_loss, 4),
    }
    sample_preview = [
        {"prompt": it["prompt"], "truth": it["clean_code"], "pred": out}
        for it, out in zip(heldout_items[:8], held_outs[:8])
    ]
    return metrics, sample_preview


def _early_stop_and_oracle(curve: list[dict], patience: int) -> dict:
    best_val = curve[0]["val_loss"]
    best_val_epoch = 0
    wait = 0
    early_stop_epoch = None
    for row in curve[1:]:
        ep = row["epoch"]
        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            best_val_epoch = ep
            wait = 0
        else:
            wait += 1
            if wait >= patience and early_stop_epoch is None:
                early_stop_epoch = ep
    triggered = early_stop_epoch is not None
    if early_stop_epoch is None:
        early_stop_epoch = curve[-1]["epoch"]

    oracle_row = max(curve, key=lambda r: (r["heldout_acc"], -r["val_loss"], -r["epoch"]))
    by_ep = {r["epoch"]: r for r in curve}
    return {
        "best_val_epoch": best_val_epoch,
        "early_stop_epoch": early_stop_epoch,
        "early_stop_triggered": triggered,
        "oracle_epoch": oracle_row["epoch"],
        "at_epoch_0": by_ep[0],
        "at_best_val": by_ep[best_val_epoch],
        "at_early_stop": by_ep[early_stop_epoch],
        "at_oracle": oracle_row,
        "at_final": curve[-1],
    }


def _run_single(
    cfg: dict,
    *,
    sweep: str,
    r: int,
    train_size: int,
    epochs: int,
    seed: int,
    out_dir: Path,
) -> tuple[list[dict], dict, list[dict]]:
    import torch
    from peft import LoraConfig, get_peft_model

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    t0 = time.time()
    set_seed(seed)
    tcfg = cfg["task"]
    tr = cfg["train"]

    train_items, heldout_items = make_split(
        train_size=train_size,
        n_heldout=tcfg["n_heldout"],
        noise=tcfg["noise"],
        seed=seed,
    )

    model, tok = load_model(cfg["model"], cfg.get("dtype", "float32"))
    model = get_peft_model(
        model,
        LoraConfig(
            r=r,
            lora_alpha=2 * r,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    eval_bs = tr.get("eval_batch_size", 64)
    base_general_loss = _sentence_loss(model, tok, GENERAL_SENTENCES[:100], eval_bs, tr["max_length"])

    curve: list[dict] = []
    ep0_metrics, samples_ep0 = _evaluate_epoch(model, tok, train_items, heldout_items, base_general_loss, cfg)
    curve.append({"sweep": sweep, "r": r, "train_size": train_size, "seed": seed, "epoch": 0, **ep0_metrics})

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tr["lr"])
    rng = random.Random(seed)
    bs, max_len = tr["batch_size"], tr["max_length"]

    last_samples = samples_ep0
    for ep in range(1, epochs + 1):
        model.config.use_cache = False
        model.train()
        order = train_items[:]
        rng.shuffle(order)
        for batch in _batches(order, bs):
            input_ids, attn, labels = build_masked_batch(tok, batch, max_len)
            input_ids = input_ids.to(model.device)
            attn = attn.to(model.device)
            labels = labels.to(model.device)
            loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        ep_metrics, last_samples = _evaluate_epoch(model, tok, train_items, heldout_items, base_general_loss, cfg)
        curve.append({"sweep": sweep, "r": r, "train_size": train_size, "seed": seed, "epoch": ep, **ep_metrics})

    if tr.get("save_adapters"):
        adir = out_dir / "adapters" / f"{sweep}_r{r}_n{train_size}_s{seed}"
        adir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adir))

    elapsed = round(time.time() - t0, 1)
    summary = {
        "sweep": sweep,
        "r": r,
        "train_size": train_size,
        "epochs": epochs,
        "seed": seed,
        "seconds": elapsed,
        **_early_stop_and_oracle(curve, tr.get("patience", 2)),
    }
    print(
        f"  [{sweep}] r={r} n={train_size} seed={seed} ({elapsed}s) | "
        f"base_acc={curve[0]['heldout_acc']:.3f} best_val_ep={summary['best_val_epoch']} "
        f"early_ep={summary['early_stop_epoch']} oracle_ep={summary['oracle_epoch']} "
        f"oracle_acc={summary['at_oracle']['heldout_acc']:.3f} "
        f"final_acc={summary['at_final']['heldout_acc']:.3f} "
        f"final_noisy={summary['at_final']['noisy_memorisation']:.3f}",
        flush=True,
    )

    del model, opt, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return curve, summary, last_samples


def _aggregate_groups(run_summaries: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int, int], list[dict]] = {}
    for rs in run_summaries:
        groups.setdefault((rs["sweep"], rs["r"], rs["train_size"]), []).append(rs)

    agg = []
    for (sweep, r, train_size), items in sorted(groups.items()):
        def _ms(vals: list[float]) -> dict:
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return {"mean": round(m, 4), "std": round(s, 4)}

        agg.append({
            "sweep": sweep,
            "r": r,
            "train_size": train_size,
            "n_seeds": len(items),
            "best_val_epoch": _ms([it["best_val_epoch"] for it in items]),
            "early_stop_epoch": _ms([it["early_stop_epoch"] for it in items]),
            "oracle_epoch": _ms([it["oracle_epoch"] for it in items]),
            "early_stop_heldout_acc": _ms([it["at_early_stop"]["heldout_acc"] for it in items]),
            "best_val_heldout_acc": _ms([it["at_best_val"]["heldout_acc"] for it in items]),
            "oracle_heldout_acc": _ms([it["at_oracle"]["heldout_acc"] for it in items]),
            "final_heldout_acc": _ms([it["at_final"]["heldout_acc"] for it in items]),
            "final_train_loss": _ms([it["at_final"]["train_loss"] for it in items]),
            "final_val_loss": _ms([it["at_final"]["val_loss"] for it in items]),
            "final_noisy_memorisation": _ms([it["at_final"]["noisy_memorisation"] for it in items]),
            "early_stop_noisy_memorisation": _ms([it["at_early_stop"]["noisy_memorisation"] for it in items]),
            "final_general_loss_delta": _ms([it["at_final"]["general_loss_delta"] for it in items]),
            "early_stop_general_loss_delta": _ms([it["at_early_stop"]["general_loss_delta"] for it in items]),
        })
    return agg


def _persist_combined(out_dir: Path, sweep: str, curves: list[dict], summaries: list[dict], samples: dict) -> list[Path]:
    csv_path = out_dir / "fit_curves.csv"
    sum_path = out_dir / "fit_summary.json"
    smp_path = out_dir / "samples.json"

    existing_curves: list[dict] = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["sweep"] != sweep:
                    existing_curves.append({
                        "sweep": row["sweep"],
                        "r": int(row["r"]),
                        "train_size": int(row["train_size"]),
                        "seed": int(row["seed"]),
                        "epoch": int(row["epoch"]),
                        "train_loss": float(row["train_loss"]),
                        "val_loss": float(row["val_loss"]),
                        "heldout_acc": float(row["heldout_acc"]),
                        "train_clean_acc": float(row["train_clean_acc"]),
                        "noisy_memorisation": float(row["noisy_memorisation"]),
                        "general_loss_delta": float(row["general_loss_delta"]),
                    })

    all_curves = existing_curves + curves
    fields = [
        "sweep", "r", "train_size", "seed", "epoch",
        "train_loss", "val_loss", "heldout_acc", "train_clean_acc",
        "noisy_memorisation", "general_loss_delta",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_curves)

    existing_runs: list[dict] = []
    if sum_path.exists():
        old = json.loads(sum_path.read_text(encoding="utf-8"))
        existing_runs = [r for r in old.get("runs", []) if r["sweep"] != sweep]
    all_runs = existing_runs + summaries
    grouped = _aggregate_groups(all_runs)
    write_json(sum_path, {"grouped": grouped, "runs": all_runs})

    existing_samples: dict = {}
    if smp_path.exists():
        existing_samples = {
            k: v for k, v in json.loads(smp_path.read_text(encoding="utf-8")).items()
            if not k.startswith(f"{sweep}_")
        }
    existing_samples.update(samples)
    write_json(smp_path, existing_samples)
    return [csv_path, sum_path, smp_path]


def _run_sweep(cfg: dict, out_dir: Path, sweep: str) -> dict:
    sw = cfg[sweep]
    curves, summaries, samples = [], [], {}

    if sweep == "capacity":
        grid = [(r, sw["train_size"], sw["epochs"], seed) for r in sw["ranks"] for seed in sw["seeds"]]
    else:
        grid = [(sw["r"], n, sw["epochs"], seed) for n in sw["train_sizes"] for seed in sw["seeds"]]

    for idx, (r, n, eps, seed) in enumerate(grid, start=1):
        c, s, smp = _run_single(cfg, sweep=sweep, r=r, train_size=n, epochs=eps, seed=seed, out_dir=out_dir)
        curves.extend(c)
        summaries.append(s)
        samples[f"{sweep}_r{r}_n{n}_s{seed}"] = smp
        if idx == 2 and len(grid) > 2:
            avg_s = sum(x["seconds"] for x in summaries) / len(summaries)
            est_min = round(avg_s * len(grid) / 60.0, 1)
            print(f"  [{sweep}] pace after 2 runs: ~{avg_s:.1f}s/run -> est {est_min} min for {len(grid)} runs", flush=True)

    outputs = _persist_combined(out_dir, sweep, curves, summaries, samples)
    sweep_groups = [g for g in _aggregate_groups(summaries)]
    return {"summary": {"n_runs": len(summaries), "grouped": sweep_groups}, "outputs": outputs}


def run_capacity(cfg: dict, out_dir: Path) -> dict:
    return _run_sweep(cfg, out_dir, "capacity")


def run_datasize(cfg: dict, out_dir: Path) -> dict:
    return _run_sweep(cfg, out_dir, "datasize")
