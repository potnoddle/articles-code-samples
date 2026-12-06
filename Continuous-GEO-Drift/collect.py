"""Local OpenAI-compatible answer collection harness for Continuous GEO."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


SYSTEM_PROMPT = (
    "You are a knowledgeable UK retail banking adviser. Answer directly in 3 to 4 concise "
    "sentences using UK English, naming relevant UK current account providers and key features."
)


def resolve_api_key() -> str | None:
    """Resolve an optional local inference API key from LLAMA_API_KEY or OPENAI_API_KEY."""
    for env_name in ("LLAMA_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()
    return None


def probe_model_id(base_url: str, headers: dict[str, str] | None = None, timeout: float = 15.0) -> str:
    """Query /v1/models and return the active model id."""
    url = f"{base_url.rstrip('/')}/v1/models"
    resp = requests.get(url, headers=headers or {}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data") or []
    if not data:
        raise RuntimeError(f"No models returned from {url}: {payload}")
    return str(data[0]["id"])


def clean_response_text(msg: dict[str, Any]) -> str:
    """Extract content, falling back cleanly if a reasoning model leaves partial <think> tags."""
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = str(msg["reasoning_content"]).strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def collect_engine(
    engine_slug: str,
    base_url: str,
    panel_path: Path,
    out_path: Path,
    days: int = 14,
    temperature: float = 0.7,
    max_tokens: int = 256,
    timeout: float = 120.0,
    no_thinking: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run panel prompts across simulated days and write raw JSONL outputs."""
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    api_key = resolve_api_key()
    headers: dict[str, str] = {"Content-Type": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    model_id = probe_model_id(base_url, headers=headers)
    prompts = panel["prompts"]
    panel_version = panel["panel_version"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    done_keys: set[tuple[int, str]] = set()
    existing_lines: list[str] = []
    ok_count = 0
    fail_count = 0
    if resume and out_path.exists():
        for raw_line in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
                key = (int(rec["day"]), str(rec["prompt_id"]))
                if rec.get("ok") and key not in done_keys:
                    done_keys.add(key)
                    existing_lines.append(json.dumps(rec, ensure_ascii=False))
                    ok_count += 1
            except Exception:
                continue
        out_path.write_text("\n".join(existing_lines) + ("\n" if existing_lines else ""), encoding="utf-8")

    total = days * len(prompts)
    t0 = time.perf_counter()
    mode = "a" if resume and out_path.exists() else "w"

    with out_path.open(mode, encoding="utf-8") as fh:
        for day in range(1, days + 1):
            day_t0 = time.perf_counter()
            for idx_p, item in enumerate(prompts, 1):
                if (day, item["id"]) in done_keys:
                    continue
                ts = datetime.now(timezone.utc).isoformat()
                record: dict[str, Any] = {
                    "timestamp": ts,
                    "engine": engine_slug,
                    "model_id": model_id,
                    "prompt_id": item["id"],
                    "funnel_stage": item["funnel_stage"],
                    "market": item["market"],
                    "language": item["language"],
                    "panel_version": panel_version,
                    "day": day,
                    "ok": False,
                    "response": "",
                    "error": None,
                }
                try:
                    req_body: dict[str, Any] = {
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": item["prompt"]},
                        ],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if no_thinking:
                        req_body["chat_template_kwargs"] = {"enable_thinking": False}
                    resp = requests.post(
                        endpoint,
                        headers=headers,
                        json=req_body,
                        timeout=(15.0, timeout),
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    msg = body["choices"][0]["message"]
                    text = clean_response_text(msg)
                    record["response"] = text
                    record["ok"] = bool(text)
                    if not text:
                        record["error"] = "empty_response"
                        fail_count += 1
                    else:
                        ok_count += 1
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    fail_count += 1

                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                if idx_p % 6 == 0:
                    print(
                        f"[{engine_slug}] day {day}/{days} prompt {idx_p}/{len(prompts)} "
                        f"(ok={ok_count}/{total}, fail={fail_count}, elapsed={time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            day_dt = time.perf_counter() - day_t0
            elapsed = time.perf_counter() - t0
            print(
                f"[{engine_slug}] day {day}/{days} done in {day_dt:.1f}s "
                f"(ok={ok_count}/{total}, fail={fail_count}, elapsed={elapsed:.1f}s)",
                flush=True,
            )

    return {
        "engine": engine_slug,
        "model_id": model_id,
        "total_calls": total,
        "ok_calls": ok_count,
        "failed_calls": fail_count,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "output_file": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect GEO panel responses from a local LLM.")
    parser.add_argument("--engine", required=True, help="Engine slug used in output filename and records.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:54504")
    parser.add_argument("--panel", default="panel.json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--no-thinking", action="store_true", help="Send chat_template_kwargs.enable_thinking=false")
    parser.add_argument("--resume", action="store_true", help="Resume existing raw JSONL skipping already succeeded (day, prompt_id) rows.")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path("data") / f"raw_{args.engine}.jsonl"
    summary = collect_engine(
        engine_slug=args.engine,
        base_url=args.base_url,
        panel_path=Path(args.panel),
        out_path=out_path,
        days=args.days,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        no_thinking=args.no_thinking,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
