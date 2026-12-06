"""Pure analysis functions for Continuous GEO visibility tracking."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from statistics import mean, stdev
from typing import Any


def compile_variant_patterns(brand_variants: dict[str, list[str]]) -> dict[str, list[re.Pattern[str]]]:
    """Compile word-boundary, case-insensitive patterns ordered longest-first."""
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for brand, variants in brand_variants.items():
        ordered = sorted(variants, key=len, reverse=True)
        compiled[brand] = [
            re.compile(rf"\b{re.escape(variant)}\b", flags=re.IGNORECASE)
            for variant in ordered
        ]
    return compiled


def match_brands(text: str, patterns: dict[str, list[re.Pattern[str]]]) -> dict[str, int]:
    """Return variant match counts per brand present in text (word-boundary, case-insensitive)."""
    if not text:
        return {}
    counts: dict[str, int] = {}
    for brand, pats in patterns.items():
        occupied: list[tuple[int, int]] = []
        hits = 0
        for pat in pats:
            for m in pat.finditer(text):
                span = (m.start(), m.end())
                if any(not (span[1] <= s or span[0] >= e) for s, e in occupied):
                    continue
                occupied.append(span)
                hits += 1
        if hits > 0:
            counts[brand] = hits
    return counts


def brand_presence(text: str, patterns: dict[str, list[re.Pattern[str]]]) -> set[str]:
    """Return the set of brands mentioned at least once in text."""
    return set(match_brands(text, patterns).keys())


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute Jaccard similarity; two empty sets are considered identical (1.0)."""
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union)


def prompt_volatility(run_brand_sets: list[set[str]], threshold: float = 0.5) -> dict[str, Any]:
    """Compute mean pairwise Jaccard across runs for one prompt and flag if < threshold."""
    n = len(run_brand_sets)
    if n < 2:
        return {"mean_jaccard": 1.0, "volatile": False, "pairs": 0}
    scores: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            scores.append(jaccard_similarity(run_brand_sets[i], run_brand_sets[j]))
    avg = mean(scores)
    return {
        "mean_jaccard": round(avg, 4),
        "volatile": avg < threshold,
        "pairs": len(scores),
    }


def compute_daily_sov(
    records: list[dict[str, Any]],
    patterns: dict[str, list[re.Pattern[str]]],
    brands: list[str],
) -> dict[str, dict[int, dict[str, float]]]:
    """Compute daily share of voice (0-100%) per engine -> day -> brand."""
    # Count 1 mention per brand per response so verbose repetition cannot skew SoV
    buckets: dict[tuple[str, int], dict[str, int]] = defaultdict(lambda: {b: 0 for b in brands})
    for rec in records:
        if not rec.get("ok", True):
            continue
        engine = str(rec["engine"])
        day = int(rec["day"])
        present = brand_presence(str(rec.get("response", "")), patterns)
        for b in present:
            if b in buckets[(engine, day)]:
                buckets[(engine, day)][b] += 1

    out: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for (engine, day), counts in sorted(buckets.items()):
        total = sum(counts.values())
        if total == 0:
            out[engine][day] = {b: 0.0 for b in brands}
        else:
            out[engine][day] = {b: round((counts[b] / total) * 100.0, 2) for b in brands}
    return {k: dict(v) for k, v in out.items()}


def compute_baseline(values: list[float]) -> tuple[float, float]:
    """Compute mean and sample standard deviation for a 7-day baseline window."""
    if not values:
        return 0.0, 0.0
    mu = mean(values)
    sd = stdev(values) if len(values) >= 2 else 0.0
    return round(mu, 4), round(sd, 4)


def detect_sustained_days(
    ordered_values: list[float],
    baseline_len: int = 7,
    k: float = 2.0,
    min_run: int = 3,
) -> dict[str, Any]:
    """Flag sustained runs (>= min_run consecutive days) beyond baseline mean +- k*sd."""
    if len(ordered_values) <= baseline_len:
        return {"mean": 0.0, "sd": 0.0, "sustained_indices": [], "windows": []}
    base = ordered_values[:baseline_len]
    mu, sd = compute_baseline(base)
    band = k * sd
    outside = [
        abs(val - mu) > band + 1e-9
        for val in ordered_values
    ]
    # Only confirm sustained shifts starting after or spanning past baseline checks cleanly
    windows: list[tuple[int, int]] = []
    sustained_indices: set[int] = set()
    run_start: int | None = None
    for idx in range(baseline_len, len(ordered_values)):
        if outside[idx]:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None and (idx - run_start) >= min_run:
                windows.append((run_start, idx - 1))
                sustained_indices.update(range(run_start, idx))
            run_start = None
    if run_start is not None and (len(ordered_values) - run_start) >= min_run:
        windows.append((run_start, len(ordered_values) - 1))
        sustained_indices.update(range(run_start, len(ordered_values)))

    return {
        "mean": mu,
        "sd": sd,
        "lower": round(mu - band, 4),
        "upper": round(mu + band, 4),
        "sustained_indices": sorted(sustained_indices),
        "windows": windows,
    }


def analyze_visibility(
    records: list[dict[str, Any]],
    panel: dict[str, Any],
    baseline_days: int = 7,
    delta_threshold_pts: float = 10.0,
    volatility_threshold: float = 0.5,
) -> dict[str, Any]:
    """Aggregate exclusion rates, brand mentions, SoV series, false single-day spikes, and prompt volatility."""
    brands = [panel["client_brand"], *panel["competitors"]]
    patterns = compile_variant_patterns(panel["brand_variants"])

    total_calls = len(records)
    valid = [r for r in records if r.get("ok", True)]
    failed_calls = total_calls - len(valid)
    exclusion_rate = round((failed_calls / total_calls) * 100.0, 2) if total_calls else 0.0

    # Mentions & zero-mention diagnostics
    mentions_counts: list[int] = []
    prompt_day_sets: dict[tuple[str, str], list[tuple[int, set[str]]]] = defaultdict(list)
    engine_valid_counts: dict[str, int] = defaultdict(int)
    engine_zero_counts: dict[str, int] = defaultdict(int)
    engine_brand_mentions: dict[str, dict[str, int]] = defaultdict(lambda: {b: 0 for b in brands})

    for rec in valid:
        eng = str(rec["engine"])
        pid = str(rec["prompt_id"])
        day = int(rec["day"])
        present = brand_presence(str(rec.get("response", "")), patterns)
        mentions_counts.append(len(present))
        prompt_day_sets[(eng, pid)].append((day, present))
        engine_valid_counts[eng] += 1
        if not present:
            engine_zero_counts[eng] += 1
        for b in present:
            if b in engine_brand_mentions[eng]:
                engine_brand_mentions[eng][b] += 1

    zero_mention_responses = sum(1 for c in mentions_counts if c == 0)
    zero_mention_rate = round((zero_mention_responses / len(valid)) * 100.0, 2) if valid else 0.0
    mean_mentions_per_response = round(mean(mentions_counts), 3) if mentions_counts else 0.0

    daily_sov = compute_daily_sov(valid, patterns, brands)

    # Evaluate sustained rule & post-baseline single-day deltas > 10 pts
    large_deltas_total = 0
    large_deltas_unconfirmed = 0
    sustained_series: dict[str, dict[str, Any]] = defaultdict(dict)
    max_days = 0

    for eng, day_map in daily_sov.items():
        days_sorted = sorted(day_map.keys())
        max_days = max(max_days, len(days_sorted))
        for b in brands:
            series = [day_map[d][b] for d in days_sorted]
            sust = detect_sustained_days(series, baseline_len=baseline_days, k=2.0, min_run=3)
            sust_set = set(sust["sustained_indices"])
            sustained_series[eng][b] = {
                "days": days_sorted,
                "sov": series,
                **sust,
            }
            for i in range(max(1, baseline_days), len(series)):
                if abs(series[i] - series[i - 1]) > delta_threshold_pts:
                    large_deltas_total += 1
                    if i not in sust_set:
                        large_deltas_unconfirmed += 1

    false_change_pct = (
        round((large_deltas_unconfirmed / large_deltas_total) * 100.0, 2)
        if large_deltas_total > 0
        else 0.0
    )

    # Volatility & consecutive-day lineup churn per (engine, prompt)
    volatility_details: dict[str, dict[str, Any]] = defaultdict(dict)
    volatile_count_total = 0
    total_prompt_engine_pairs = 0
    consec_pairs_total = 0
    consec_pairs_changed = 0
    engine_consec_total: dict[str, int] = defaultdict(int)
    engine_consec_changed: dict[str, int] = defaultdict(int)

    for (eng, pid), day_sets in sorted(prompt_day_sets.items()):
        ordered = sorted(day_sets, key=lambda x: x[0])
        sets = [s for _, s in ordered]
        v = prompt_volatility(sets, threshold=volatility_threshold)
        volatility_details[eng][pid] = v
        total_prompt_engine_pairs += 1
        if v["volatile"]:
            volatile_count_total += 1
        for i in range(1, len(ordered)):
            if ordered[i][0] == ordered[i - 1][0] + 1:
                consec_pairs_total += 1
                engine_consec_total[eng] += 1
                if ordered[i][1] != ordered[i - 1][1]:
                    consec_pairs_changed += 1
                    engine_consec_changed[eng] += 1

    prompt_lineup_change_rate_pct = (
        round((consec_pairs_changed / consec_pairs_total) * 100.0, 2)
        if consec_pairs_total > 0
        else 0.0
    )

    engine_summary: dict[str, dict[str, Any]] = {}
    for eng in sorted(engine_valid_counts.keys()):
        mean_sov = (
            {
                b: round(mean([daily_sov[eng][d][b] for d in sorted(daily_sov[eng].keys())]), 2)
                for b in brands
            }
            if daily_sov.get(eng)
            else {}
        )
        jaccards = [v["mean_jaccard"] for v in volatility_details.get(eng, {}).values()]
        turnover_cnt = sum(1 for j in jaccards if j < 1.0)
        e_tot = engine_consec_total[eng]
        e_chg = engine_consec_changed[eng]
        engine_summary[eng] = {
            "valid_calls": engine_valid_counts[eng],
            "zero_mention_rate_pct": round((engine_zero_counts[eng] / engine_valid_counts[eng]) * 100.0, 2)
            if engine_valid_counts[eng]
            else 0.0,
            "brand_mentions": dict(engine_brand_mentions[eng]),
            "mean_sov_pct": mean_sov,
            "min_prompt_mean_jaccard": round(min(jaccards), 4) if jaccards else 1.0,
            "prompts_with_turnover": turnover_cnt,
            "prompt_level_lineup_change_rate_pct": round((e_chg / e_tot) * 100.0, 2) if e_tot else 0.0,
        }

    cross_engine_sov_gap_pts: dict[str, float] = {}
    if len(engine_summary) >= 2:
        for b in brands:
            vals = [es["mean_sov_pct"][b] for es in engine_summary.values() if b in es.get("mean_sov_pct", {})]
            if len(vals) >= 2:
                cross_engine_sov_gap_pts[b] = round(max(vals) - min(vals), 2)

    return {
        "total_calls": total_calls,
        "valid_calls": len(valid),
        "failed_calls": failed_calls,
        "exclusion_rate_pct": exclusion_rate,
        "zero_mention_responses": zero_mention_responses,
        "zero_mention_rate_pct": zero_mention_rate,
        "mean_mentions_per_response": mean_mentions_per_response,
        "brands": brands,
        "engine_summary": engine_summary,
        "cross_engine_sov_gap_pts": cross_engine_sov_gap_pts,
        "delta_window": (
            f"days {baseline_days + 1}-{max_days} (post-baseline)"
            if max_days > baseline_days
            else "insufficient post-baseline days"
        ),
        "single_day_deltas_over_10pts": large_deltas_total,
        "unconfirmed_single_day_deltas": large_deltas_unconfirmed,
        "headline_false_change_pct": false_change_pct,
        "prompt_level_lineup_change_rate_pct": prompt_lineup_change_rate_pct,
        "consecutive_day_pairs": consec_pairs_total,
        "consecutive_day_changed_pairs": consec_pairs_changed,
        "volatile_prompt_engine_pairs": volatile_count_total,
        "total_prompt_engine_pairs": total_prompt_engine_pairs,
        "sustained_series": dict(sustained_series),
        "volatility": dict(volatility_details),
    }
