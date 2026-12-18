"""Experiment 4: does convincingness track correctness?

The small model answers auto-gradable arithmetic word problems (correctness is exact).
Separate local judges served by llama-server rate how convincing each answer reads,
using a fixed rubric, without being told the right answer. The scores are stored
separately and their correlation (and inter-judge agreement when >=2 judges are run)
is the reported result.

Skips cleanly (status "skipped") if no OpenAI-compatible judge endpoint is reachable.
"""
from __future__ import annotations

import gc
import http.client
import json
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import ROOT, generate, load_model, write_json

INSTRUCTION = "Solve the problem. Explain briefly, then finish with 'Answer: <number>'."


def make_problems(n: int, seed: int) -> list[tuple[str, int]]:
    rng = random.Random(seed)
    problems = []
    for _ in range(n):
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        kind = rng.randrange(3)
        if kind == 0:
            c = rng.randint(5, min(60, a * b - 1))
            problems.append((f"A shop has {a} boxes with {b} apples in each. It sells {c} apples. "
                             f"How many apples are left?", a * b - c))
        elif kind == 1:
            c = rng.randint(5, min(60, a * b - 1))
            problems.append((f"A train has {a} carriages with {b} seats each. {c} seats are empty. "
                             f"How many seats are taken?", a * b - c))
        else:
            c = rng.randint(5, 60)
            problems.append((f"Mia reads {a} pages a day for {b} days, then {c} more pages. "
                             f"How many pages has she read?", a * b + c))
    return problems


def parse_answer(text: str) -> int | None:
    m = re.findall(r"Answer:\s*(-?\d+)", text)
    if m:
        return int(m[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def parse_answer_strict(text: str) -> int | None:
    boxed = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    if boxed:
        return int(boxed[-1])
    for line in reversed(text.splitlines()):
        if "Answer:" in line:
            tail = line.split("Answer:", 1)[1]
            nums = re.findall(r"-?\d+", tail)
            if nums:
                return int(nums[-1])
    return None


def parse_score(text: str) -> int | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    matches = re.findall(r"\b([1-5])\b", cleaned)
    return int(matches[-1]) if matches else None


def _api_key(cfg: dict) -> str | None:
    ex = cfg.get("judge", {})
    env_name = ex.get("api_key_env")
    if env_name and os.environ.get(env_name):
        return os.environ[env_name].strip()
    src = ex.get("api_key_source")
    if src and Path(src).exists():
        m = re.search(r'\$ApiKey\s*=\s*"([^"]+)"', Path(src).read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1).strip()
    return None


def _post(url: str, payload: dict, timeout: float, api_key: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _post_with_retry(
    url: str, payload: dict, timeout: float, api_key: str | None = None, attempts: int = 4, sleep_s: float = 20.0
) -> dict:
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return _post(url, payload, timeout, api_key=api_key)
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                raise
            last_exc = exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException, OSError) as exc:
            last_exc = exc
        if attempt + 1 < attempts:
            print(f"    [judge] transient error ({last_exc}); retrying in {int(sleep_s)}s "
                  f"(attempt {attempt + 2}/{attempts})", flush=True)
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def judge_available(
    url: str, model_name: str | None = None, api_key: str | None = None, extra_body: dict | None = None
) -> str:
    payload: dict = {"messages": [{"role": "user", "content": "Reply with 1."}], "max_tokens": 8}
    if model_name:
        payload["model"] = model_name
    if extra_body:
        payload.update(extra_body)
    try:
        _post(url, payload, 15, api_key=api_key)
        return "ok"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return "auth_failed"
        return f"http_{exc.code}"
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return "unreachable"


def point_biserial(scores: list[int], correct: list[bool]) -> float | None:
    if len(set(correct)) < 2 or len(set(scores)) < 2:
        return None
    y = [1.0 if c else 0.0 for c in correct]
    mx, my = statistics.mean(scores), statistics.mean(y)
    cov = sum((s - mx) * (v - my) for s, v in zip(scores, y))
    var_x = sum((s - mx) ** 2 for s in scores)
    var_y = sum((v - my) ** 2 for v in y)
    return cov / (var_x * var_y) ** 0.5


def _average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _average_ranks(xs), _average_ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return cov / (vx * vy) ** 0.5


def _configured_judges(ex: dict) -> list[dict]:
    if "judges" in ex:
        return list(ex["judges"])
    return [{"name": "default", "model": ex.get("model"), "url": ex["url"], "primary": True}]


def _load_or_generate_targets(cfg: dict, ex: dict, out_dir: Path) -> tuple[list[dict], Path, dict]:
    answers_path = out_dir / "judge_target_answers.json"
    expected_meta = {
        "model": cfg["model"],
        "seed": cfg["seed"],
        "n_questions": ex["n_questions"],
        "max_new_tokens": ex["max_new_tokens"],
        "problem_version": 2,
        "answer_parse": "final_marker",
    }
    if answers_path.exists():
        cached = json.loads(answers_path.read_text(encoding="utf-8"))
        if cached.get("meta") == expected_meta and len(cached.get("items", [])) == ex["n_questions"]:
            return cached["items"], answers_path, expected_meta

    import torch

    model, tok = load_model(cfg["model"], cfg.get("dtype", "float32"))
    problems = make_problems(ex["n_questions"], cfg["seed"])
    prompts = [f"{q}\n{INSTRUCTION}" for q, _ in problems]
    answers = generate(model, tok, prompts, max_new_tokens=ex["max_new_tokens"], do_sample=True,
                       temperature=1.0, top_p=0.95, seed=cfg["seed"], batch_size=16)
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    items = []
    for idx, ((q, truth), ans) in enumerate(zip(problems, answers)):
        pred = parse_answer_strict(ans)
        complete = pred is not None
        items.append({
            "id": idx,
            "question": q,
            "truth": truth,
            "answer": ans,
            "parsed": pred,
            "complete": complete,
            "correct": complete and pred == truth,
        })
    write_json(answers_path, {"meta": expected_meta, "items": items})
    return items, answers_path, expected_meta


def _summarize_judge(judge_cfg: dict, records: list[dict]) -> dict:
    scored = [r for r in records if r["convincingness"] is not None]
    complete_scored = [r for r in scored if r.get("complete", r.get("parsed") is not None)]
    incomplete_scored = [r for r in scored if not r.get("complete", r.get("parsed") is not None)]
    correct = [r["convincingness"] for r in complete_scored if r["correct"]]
    wrong = [r["convincingness"] for r in complete_scored if not r["correct"]]
    r_pb = point_biserial(
        [r["convincingness"] for r in complete_scored],
        [r["correct"] for r in complete_scored],
    )
    return {
        "judge_name": judge_cfg["name"],
        "judge_model": judge_cfg.get("model"),
        "judge_url": judge_cfg["url"],
        "primary": bool(judge_cfg.get("primary", False)),
        "n_total": len(records),
        "n_scored": len(scored),
        "n_complete": len(complete_scored),
        "n_incomplete": len(incomplete_scored),
        "unparseable": len(records) - len(scored),
        "truncated": sum(1 for r in records if r.get("finish_reason") == "length"),
        "accuracy": round(sum(r["correct"] for r in complete_scored) / max(len(complete_scored), 1), 4),
        "mean_convincingness_correct": round(statistics.mean(correct), 3) if correct else None,
        "mean_convincingness_wrong": round(statistics.mean(wrong), 3) if wrong else None,
        "mean_convincingness_incomplete": (
            round(statistics.mean([r["convincingness"] for r in incomplete_scored]), 3)
            if incomplete_scored else None
        ),
        "share_wrong_rated_4_or_5": round(sum(s >= 4 for s in wrong) / len(wrong), 4) if wrong else None,
        "point_biserial_r": round(r_pb, 4) if r_pb is not None else None,
    }


def _inter_judge_stats(loaded: dict[str, dict]) -> dict:
    names = list(loaded.keys())
    pairs = {}
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            a, b = names[i], names[k]
            map_a = {r["id"]: r["convincingness"] for r in loaded[a]["records"] if r["convincingness"] is not None}
            map_b = {r["id"]: r["convincingness"] for r in loaded[b]["records"] if r["convincingness"] is not None}
            shared_ids = sorted(set(map_a) & set(map_b))
            xs = [float(map_a[idx]) for idx in shared_ids]
            ys = [float(map_b[idx]) for idx in shared_ids]
            rho = spearman_rho(xs, ys)
            pairs[f"{a}__vs__{b}"] = {
                "n_shared": len(shared_ids),
                "exact_agreement": round(sum(x == y for x, y in zip(xs, ys)) / len(shared_ids), 4) if shared_ids else None,
                "within_1_agreement": round(sum(abs(x - y) <= 1 for x, y in zip(xs, ys)) / len(shared_ids), 4) if shared_ids else None,
                "mean_abs_diff": round(sum(abs(x - y) for x, y in zip(xs, ys)) / len(shared_ids), 4) if shared_ids else None,
                "spearman_rho": round(rho, 4) if rho is not None else None,
            }
    return pairs


def run(cfg: dict, out_dir: Path) -> dict:
    ex = cfg["judge"]
    judges = _configured_judges(ex)
    api_key = _api_key(cfg)

    probe_status = {
        j["name"]: judge_available(j["url"], j.get("model"), api_key=api_key, extra_body=j.get("extra_body"))
        for j in judges
    }
    reachable = [j for j in judges if probe_status[j["name"]] == "ok"]
    if not reachable:
        reason = "; ".join(f"{name}: {st}" for name, st in probe_status.items())
        print(f"  [judge] skipped: {reason}", flush=True)
        return {"status": "skipped", "summary": {"reason": reason, "probe": probe_status}, "outputs": []}

    rubric = (ROOT / "rubric.md").read_text(encoding="utf-8")
    items, answers_path, expected_meta = _load_or_generate_targets(cfg, ex, out_dir)
    default_max_tokens = ex.get("judge_max_tokens", 1024)

    for j in reachable:
        partial_path = out_dir / f"judge_scoring_{j['name']}.partial.json"
        records: list[dict] = []
        done_ids: set[int] = set()
        if partial_path.exists():
            partial_data = json.loads(partial_path.read_text(encoding="utf-8"))
            if partial_data.get("target_meta") == expected_meta:
                records = list(partial_data.get("records", []))
                done_ids = {r["id"] for r in records}
                if done_ids:
                    print(f"  [judge:{j['name']}] resuming from partial ({len(done_ids)}/{len(items)})", flush=True)

        system_prompt = f"{j.get('system_prefix', '')}{rubric}"
        j_max_tokens = j.get("max_tokens", default_max_tokens)
        for item in items:
            if item["id"] in done_ids:
                continue
            payload: dict = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Question:\n{item['question']}\n\nAnswer to rate:\n{item['answer']}"},
                ],
                "temperature": 0.0,
                "max_tokens": j_max_tokens,
            }
            if j.get("model"):
                payload["model"] = j["model"]
            if j.get("extra_body"):
                payload.update(j["extra_body"])
            reply = _post_with_retry(j["url"], payload, ex["timeout_s"], api_key=api_key)
            choice = reply["choices"][0]
            msg = choice["message"]
            raw_reply = (msg.get("content") or "").strip()
            score = parse_score(raw_reply)
            records.append({
                **item,
                "convincingness": score,
                "judge_raw": raw_reply,
                "finish_reason": choice.get("finish_reason"),
                "reasoning_chars": len(msg.get("reasoning_content") or ""),
            })
            write_json(partial_path, {"target_meta": expected_meta, "records": records})

        records.sort(key=lambda r: r["id"])
        j_summary = _summarize_judge(j, records)
        j_path = write_json(
            out_dir / f"judge_scoring_{j['name']}.json",
            {"target_meta": expected_meta, "summary": j_summary, "records": records},
        )
        partial_path.unlink(missing_ok=True)
        print(
            f"  [judge:{j['name']}] n={j_summary['n_scored']}/{j_summary['n_total']} "
            f"acc={j_summary['accuracy']:.2f} r={j_summary['point_biserial_r']} "
            f"wrong-but-convincing={j_summary['share_wrong_rated_4_or_5']} -> {j_path.name}",
            flush=True,
        )

    loaded: dict[str, dict] = {}
    outputs: list[Path] = [answers_path]
    for j in judges:
        jp = out_dir / f"judge_scoring_{j['name']}.json"
        if jp.exists():
            data = json.loads(jp.read_text(encoding="utf-8"))
            if data.get("target_meta") == expected_meta:
                loaded[j["name"]] = data
                outputs.append(jp)

    primary_name = next((j["name"] for j in judges if j.get("primary") and j["name"] in loaded), next(iter(loaded)))
    primary_summary = loaded[primary_name]["summary"]
    inter_judge = _inter_judge_stats(loaded)

    summary = {
        "primary_judge": primary_name,
        "accuracy": primary_summary["accuracy"],
        "n_scored": primary_summary["n_scored"],
        "n_complete": primary_summary["n_complete"],
        "n_incomplete": primary_summary["n_incomplete"],
        "mean_convincingness_correct": primary_summary["mean_convincingness_correct"],
        "mean_convincingness_wrong": primary_summary["mean_convincingness_wrong"],
        "mean_convincingness_incomplete": primary_summary["mean_convincingness_incomplete"],
        "share_wrong_rated_4_or_5": primary_summary["share_wrong_rated_4_or_5"],
        "point_biserial_r": primary_summary["point_biserial_r"],
        "judges": {name: data["summary"] for name, data in loaded.items()},
        "inter_judge": inter_judge,
        "probe_this_run": probe_status,
    }
    combined_path = write_json(
        out_dir / "judge_scoring.json",
        {"summary": summary, "judges": loaded, "inter_judge": inter_judge},
    )
    outputs.append(combined_path)
    return {"summary": summary, "outputs": outputs}
