"""Shared helpers: config, seeding, model loading, generation, metrics and receipts."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import zlib
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- config / io
def load_config(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- determinism
def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def env_info() -> dict:
    import torch
    import transformers

    info = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    try:
        import peft

        info["peft"] = peft.__version__
    except ImportError:
        pass
    return info


# ---------------------------------------------------------------- model
def load_model(name: str, dtype: str = "float32"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch_dtype = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype)
    except TypeError:  # transformers < 4.56
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype)
    model.to(device()).eval()
    return model, tok


def model_fingerprint(name: str) -> dict:
    """SHA-256 of the cached config + weights, so every result is tied to exact bytes."""
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(name, local_files_only=True))
    files = {}
    for fname in ("config.json", "model.safetensors", "tokenizer.json"):
        p = snap / fname
        if p.exists():
            files[fname] = sha256_file(p)
    return {"repo": name, "snapshot": snap.name, "sha256": files}


def chat_prompt(tok, user_text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True
    )


def generate(
    model,
    tok,
    prompts: list[str],
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float = 1.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seed: int = 42,
    batch_size: int = 8,
    chat: bool = True,
) -> list[str]:
    """Generate with an explicit GenerationConfig.

    Qwen2.5 ships generation defaults (temperature 0.7, top_p 0.8, top_k 20,
    repetition_penalty 1.05). We override every field so a "greedy" run really is
    greedy and the reported decoding configuration is the one actually used.
    """
    import torch
    from transformers import GenerationConfig

    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else 1.0,
        top_p=top_p if do_sample else 1.0,
        top_k=0,
        repetition_penalty=repetition_penalty,
        pad_token_id=tok.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    tok.padding_side = "left"
    outs: list[str] = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            texts = [chat_prompt(tok, p) if chat else p for p in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            set_seed(seed + i)
            out = model.generate(**enc, generation_config=gen_cfg)
            for row in out[:, enc["input_ids"].shape[1] :]:
                outs.append(tok.decode(row, skip_special_tokens=True).strip())
    return outs


# ---------------------------------------------------------------- metrics
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def word_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(text: str, n: int) -> float:
    """|unique n-grams| / |n-grams|. 1.0 = no repetition, near 0 = loops."""
    grams = ngrams(word_tokens(text), n)
    return len(set(grams)) / len(grams) if grams else 0.0


def compression_ratio(text: str) -> float:
    """Raw bytes / zlib bytes. Repetitive text compresses well, so higher = more repetitive."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data, 9)) if data else 0.0


def max_ngram_repeat(text: str, n: int = 4) -> int:
    grams = ngrams(word_tokens(text), n)
    return max(Counter(grams).values()) if grams else 0
