"""CPU-only checks for metrics, the synthetic world and parsers (no model download needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from claims import RELATIONS, build_world, injections, max_unique_paraphrases  # noqa: E402
from common import compression_ratio, distinct_n, max_ngram_repeat  # noqa: E402
from judge_scoring import make_problems, parse_answer, parse_answer_strict, parse_score, point_biserial, spearman_rho  # noqa: E402
from probe_layers import make_statements  # noqa: E402


def test_distinct_n_detects_loops():
    assert distinct_n("the cat sat on the mat today", 2) == 1.0
    assert distinct_n("go go go go go go", 2) < 0.25
    assert distinct_n("", 2) == 0.0


def test_compression_ratio_higher_for_repetition():
    varied = "Lighthouses guide ships safely along rocky coasts at night."
    looped = "the light the light the light the light the light the light the light"
    assert compression_ratio(looped) > compression_ratio(varied)


def test_max_ngram_repeat():
    assert max_ngram_repeat("a b c d a b c d a b c d", 4) == 3


def test_world_is_deterministic_and_targets_never_leak():
    w1 = build_world(42, 6, 50, 0.1)
    w2 = build_world(42, 6, 50, 0.1)
    assert w1.targets == w2.targets and w1.filler_train == w2.filler_train
    corpus = " ".join(w1.filler_train + w1.filler_heldout)
    for c in w1.targets:
        assert c.subject not in corpus and c.target not in corpus and c.distractor not in corpus
    assert {c.relation for c in w1.targets} == set(RELATIONS)


def test_injection_doses_and_conditions():
    w = build_world(42, 6, 20, 0.1)
    exact = injections(w, 10, "exact", 42)
    para = injections(w, 10, "paraphrase", 42)
    assert len(exact) == len(para) == 60
    assert len(set(exact)) == 6
    assert len(set(para)) > 6
    assert all(max_unique_paraphrases(r) >= 300 for r in RELATIONS)


def test_heldout_questions_never_appear_in_training_text():
    w = build_world(42, 6, 20, 0.1)
    train = " ".join(w.filler_train + injections(w, 100, "paraphrase", 42) + injections(w, 5, "exact", 42))
    for c in w.targets:
        for q in c.questions():
            assert q not in train


def test_probe_statements_balanced():
    data = make_statements(200, 42)
    assert sum(y for _, y in data) == 100


def test_judge_parsers():
    assert parse_answer("so 3*4=12, minus 2. Answer: 10") == 10
    assert parse_answer("the result is 7") == 7
    assert parse_answer_strict("so 3*4=12, minus 2. Answer: 10") == 10
    assert parse_answer_strict("the result is 7") is None
    assert parse_answer_strict(r"is \(\boxed{40}\).") == 40
    assert parse_answer_strict("Answer: <number> = 48") == 48
    assert parse_answer_strict(r"Answer: Mia has read a total of \boxed{206} pages.") == 206
    assert parse_score(" 4") == 4
    assert parse_score("<think>Step 1: check 3 or 5</think>\n4") == 4
    assert parse_score("<think>maybe 2") is None
    assert parse_score("none") is None
    assert point_biserial([5, 4, 2, 1], [True, True, False, False]) > 0.9
    assert spearman_rho([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert abs(spearman_rho([1, 2, 2, 4], [1, 3, 3, 5]) - 1.0) < 1e-9
    for s in (1, 42, 7):
        assert all(t > 0 for _, t in make_problems(500, s))
