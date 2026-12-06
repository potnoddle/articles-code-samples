"""CPU-only checks for SPEC-LLM-FIT-001 synthetic task split, balance, noise, and loss masking."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task import (  # noqa: E402
    DEPARTMENTS,
    GENERAL_SENTENCES,
    HELDOUT_NOUNS,
    HELDOUT_TEMPLATES,
    TRAIN_NOUNS,
    TRAIN_TEMPLATES,
    build_masked_batch,
    make_split,
)


class _DummyTok:
    eos_token = "<eos>"
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [10 + (ord(ch) % 80) for ch in text]}


def test_nouns_and_templates_disjoint():
    all_train_nouns = [n for ns in TRAIN_NOUNS.values() for n in ns]
    all_held_nouns = [n for ns in HELDOUT_NOUNS.values() for n in ns]
    assert len(all_train_nouns) == 64 and len(set(all_train_nouns)) == 64
    assert len(all_held_nouns) == 32 and len(set(all_held_nouns)) == 32
    assert set(all_train_nouns).isdisjoint(set(all_held_nouns))
    assert len(TRAIN_TEMPLATES) == 6 and len(HELDOUT_TEMPLATES) == 2
    assert set(TRAIN_TEMPLATES).isdisjoint(set(HELDOUT_TEMPLATES))


def test_split_balance_and_exact_noise_count():
    for n in (48, 192, 768):
        train, held = make_split(n, n_heldout=160, noise=0.2, seed=42)
        assert len(train) == n
        assert len(held) == 160
        assert sum(it["noisy"] for it in train) == round(0.2 * n)
        assert sum(it["noisy"] for it in held) == 0
        assert Counter(it["dept"] for it in train) == {d: n // 4 for d in DEPARTMENTS}
        assert Counter(it["dept"] for it in held) == {d: 40 for d in DEPARTMENTS}
        for it in train:
            if it["noisy"]:
                assert it["code"] != it["clean_code"]
            else:
                assert it["code"] == it["clean_code"]


def test_no_prompt_or_noun_leakage_into_heldout():
    train, held = make_split(768, n_heldout=160, noise=0.2, seed=42)
    train_prompts = {it["prompt"] for it in train}
    train_nouns = {it["noun"] for it in train}
    held_prompts = {it["prompt"] for it in held}
    held_nouns = {it["noun"] for it in held}
    assert train_prompts.isdisjoint(held_prompts)
    assert train_nouns.isdisjoint(held_nouns)
    assert len(GENERAL_SENTENCES) == 100


def test_loss_mask_covers_only_target_tokens():
    tok = _DummyTok()
    train, _ = make_split(48, n_heldout=16, noise=0.2, seed=42)
    ids, attn, labels = build_masked_batch(tok, train[:4], max_length=128)
    for row_idx, item in enumerate(train[:4]):
        p_len = len(tok(item["prompt"])["input_ids"])
        t_len = len(tok(item["target"] + tok.eos_token)["input_ids"])
        row_labels = labels[row_idx].tolist()
        row_attn = attn[row_idx].tolist()
        assert all(v == -100 for v in row_labels[:p_len])
        assert all(v != -100 for v in row_labels[p_len : p_len + t_len])
        assert all(v == -100 for v in row_labels[p_len + t_len :])
        assert all(v == 0 for v in row_attn[p_len + t_len :])
