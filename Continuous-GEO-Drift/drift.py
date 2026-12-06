"""Synthetic competitor content-drift benchmark (BAAI/bge-m3 + TF-IDF char 3-5 baseline)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class PagePair:
    """Deterministic competitor page version pair with binary ground-truth drift label."""

    pair_id: str
    competitor: str
    change_type: str
    label: int  # 0 = cosmetic, 1 = material
    before: str
    after: str


def build_synthetic_pairs() -> list[PagePair]:
    """Build 40 deterministic page-version pairs (20 cosmetic, 20 material)."""
    base_templates = [
        (
            "Monzo",
            "Last updated: 12 October 2026 | Navigation: Personal | Business | Savings | Help\n"
            "Monzo Personal Current Account costs GBP 0 per month for the standard plan, includes "
            "fee-free card spending abroad with no FX markup, a GBP 200 fee-free overseas ATM "
            "allowance every 30 days (3% fee thereafter), and instant FSCS protection up to GBP 85,000.\n"
            "Privacy notice: We use essential cookies to operate this website and measure page health.",
        ),
        (
            "Chase UK",
            "Updated 14 Oct 2026 | Menu: Current Account | Saver | Investments | Support\n"
            "The Chase UK current account charges GBP 0 monthly fee, pays 1% cashback on eligible "
            "everyday debit card spending up to GBP 15 per month when you pay in GBP 500 monthly, "
            "and offers linked Saver access with FSCS protection up to GBP 85,000 per depositor.\n"
            "Cookie preferences: Manage analytics and essential site storage at any time.",
        ),
        (
            "Revolut",
            "Published: October 2026 | Links: Personal | Plans | Transfers | Security\n"
            "Revolut Standard UK costs GBP 0 per month, supports weekday currency exchange up to "
            "GBP 1,000 per rolling month with no Revolut fee (1% weekend surcharge applies), and "
            "includes GBP 200 monthly fee-free ATM withdrawals. Protected under UK safeguarding rules.\n"
            "Legal footer: Revolut Ltd is authorised by the FCA under the Electronic Money Regulations.",
        ),
        (
            "Barclays",
            "Page reviewed October 2026 | Top links: Everyday | Mortgages | Loans | Help\n"
            "Barclays Bank Account has GBP 0 monthly account fee, access to Blue Rewards for "
            "GBP 5 per month, 24/7 telephone support, and UK branch counter cash deposits. "
            "Eligible balances are protected up to GBP 85,000 by the Financial Services Compensation Scheme.\n"
            "Accessibility statement: Compatible with WCAG 2.2 AA assistive technologies.",
        ),
        (
            "Starling",
            "Date stamp: 15 October 2026 | Header: Personal | Joint | Kite | Business\n"
            "Starling Bank personal current account carries GBP 0 monthly fee, unlimited fee-free "
            "debit spending abroad at Mastercard rates, up to GBP 300 daily ATM withdrawals without "
            "Starling charges, and Post Office cash deposits. Authorised UK bank with GBP 85,000 FSCS cover.\n"
            "Cookie banner: Accept necessary session cookies or review preference settings.",
        ),
    ]

    pairs: list[PagePair] = []

    # 20 cosmetic pairs (4 cosmetic edit variants across 5 competitor templates)
    cosmetic_variants = [
        ("date-bump", lambda txt: txt.replace("October 2026", "November 2026").replace("Oct 2026", "Nov 2026")),
        ("typo-fix", lambda txt: txt.replace("every 30 days", "each 30 days").replace("authorised", "authorized").replace("everyday", "daily").replace("eligible", "qualifying").replace("assisting", "assisting") + " "),
        ("nav-reorder", lambda txt: "\n".join([txt.splitlines()[0][::-1] if False else " | ".join(reversed(txt.splitlines()[0].split(" | ")))] + txt.splitlines()[1:])),
        ("cookie-wording", lambda txt: txt.rsplit("\n", 1)[0] + "\nNotice: Site storage preferences can be updated anytime via our privacy centre."),
    ]
    for v_idx, (ctype, fn) in enumerate(cosmetic_variants):
        for t_idx, (brand, before) in enumerate(base_templates):
            after = fn(before)
            if after == before:
                after = before.replace("per month", "a month", 1)
            pairs.append(
                PagePair(
                    pair_id=f"COS-{v_idx * 5 + t_idx + 1:02d}",
                    competitor=brand,
                    change_type=ctype,
                    label=0,
                    before=before,
                    after=after,
                )
            )

    # 20 material pairs (4 substantive product changes across 5 templates)
    material_edits = [
        (
            "price-change",
            [
                ("costs GBP 0 per month for the standard plan", "now introduces a GBP 4.99 monthly platform fee while keeping standard features"),
                ("charges GBP 0 monthly fee, pays 1% cashback", "introduces a GBP 3.00 monthly fee and cuts cashback to 0.5%"),
                ("costs GBP 0 per month, supports weekday", "moves to a GBP 5.99 monthly subscription with GBP 1.50 fee per FX trade"),
                ("has GBP 0 monthly account fee, access to Blue Rewards for GBP 5", "raises Blue Rewards to GBP 9 monthly and adds a GBP 2.75% non-sterling transaction fee"),
                ("carries GBP 0 monthly fee, unlimited fee-free debit spending", "introduces a GBP 6 monthly account fee and a 2.5% overseas debit surcharge"),
            ],
        ),
        (
            "new-feature",
            [
                ("instant FSCS protection up to GBP 85,000.", "instant FSCS protection up to GBP 85,000, plus a newly launched 4.75% AER Easy-Access Cash ISA and multi-currency IBAN support."),
                ("FSCS protection up to GBP 85,000 per depositor.", "FSCS protection up to GBP 85,000, now joined by automated round-up investing and fee-free US equity trading inside the same app."),
                ("Protected under UK safeguarding rules.", "Now operates as a full UK-licensed banking entity with FSCS deposit protection up to GBP 85,000 and instant tax-free ISA pots."),
                ("UK branch counter cash deposits.", "UK branch counter deposits alongside a brand-new 5.0% AER Regular Saver exclusively for mobile current-account holders."),
                ("Post Office cash deposits.", "Post Office cash deposits plus a new AI bill-negotiation assistant and automated direct-debit forecasting engine."),
            ],
        ),
        (
            "removed-claim",
            [
                ("fee-free card spending abroad with no FX markup, a GBP 200 fee-free overseas ATM allowance every 30 days (3% fee thereafter), and ", ""),
                ("pays 1% cashback on eligible everyday debit card spending up to GBP 15 per month when you pay in GBP 500 monthly, and ", ""),
                ("supports weekday currency exchange up to GBP 1,000 per rolling month with no Revolut fee (1% weekend surcharge applies), and ", ""),
                ("access to Blue Rewards for GBP 5 per month, 24/7 telephone support, and UK branch counter cash deposits. ", ""),
                ("unlimited fee-free debit spending abroad at Mastercard rates, up to GBP 300 daily ATM withdrawals without Starling charges, and ", ""),
            ],
        ),
        (
            "new-comparison-table",
            [
                ("", "\nComparison Table | Monzo vs Incumbent Banks: Monthly Fee GBP 0 vs GBP 5 | FX Markup 0% vs 2.99% | Saving Pot 4.6% AER vs 1.25% AER | Open Banking Export CSV + JSON."),
                ("", "\nComparison Matrix | Chase UK vs High-Street Rivals: Debit Cashback 1% vs 0% | Linked Saver 4.75% AER vs 1.50% | Direct Debit Switch 7 working days."),
                ("", "\nTier Comparison | Standard GBP 0 vs Plus GBP 3.99 vs Metal GBP 14.99: FX Cap GBP 1,000 vs Unlimited | Priority Support In-App | Travel Insurance Included on Paid Tiers."),
                ("", "\nAccount Comparison | Barclays Premier vs Challenger Accounts: Minimum Income Requirement GBP 75,000 | Worldwide Travel Pack Optional | Avios Rewards Opt-In Available."),
                ("", "\nBenchmark Summary | Starling vs Revolut vs Barclays: Full UK Bank Licence Yes | Weekend FX Surcharge 0% vs 1% vs 2.75% | Joint Account Native Support Yes."),
            ],
        ),
    ]

    for m_idx, (ctype, replacements) in enumerate(material_edits):
        for t_idx, (brand, before) in enumerate(base_templates):
            old, new = replacements[t_idx]
            if old:
                after = before.replace(old, new)
                assert after != before, f"Replacement failed for {brand}/{ctype}"
            else:
                after = before + new
            pairs.append(
                PagePair(
                    pair_id=f"MAT-{m_idx * 5 + t_idx + 1:02d}",
                    competitor=brand,
                    change_type=ctype,
                    label=1,
                    before=before,
                    after=after,
                )
            )

    return pairs


def select_best_f1_threshold(labels: list[int], scores: list[float]) -> dict[str, Any]:
    """Select the drift score threshold maximising F1 and return precision, recall, F1, and ROC AUC."""
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    auc = float(roc_auc_score(y_true, y_score))

    candidates = sorted(set(float(s) for s in y_score))
    best = {"threshold": 0.0, "precision": 0.0, "recall": 0.0, "f1": -1.0, "roc_auc": round(auc, 4)}
    for thr in candidates:
        preds = (y_score >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
        if f1 > best["f1"] or (abs(f1 - best["f1"]) < 1e-9 and thr < best["threshold"]):
            best = {
                "threshold": round(thr, 6),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "roc_auc": round(auc, 4),
            }
    return best


def score_tfidf_cosine_drift(pairs: list[PagePair]) -> list[float]:
    """Compute 1 - cosine_similarity for each pair using TF-IDF char 3-5-grams."""
    corpus = [p.before for p in pairs] + [p.after for p in pairs]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    mat = vec.fit_transform(corpus)
    n = len(pairs)
    before_mat = mat[:n]
    after_mat = mat[n:]
    # Rows are L2-normalised by TfidfVectorizer by default
    sims = np.asarray(before_mat.multiply(after_mat).sum(axis=1)).ravel()
    return [float(max(0.0, 1.0 - s)) for s in sims]


def score_bge_m3_drift(pairs: list[PagePair], model_name: str = "BAAI/bge-m3") -> tuple[list[float] | None, str]:
    """Try embedding pairs with BAAI/bge-m3 CLS pooling + L2 norm on CUDA; return (distances, status)."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()

        texts = [p.before for p in pairs] + [p.after for p in pairs]
        embs_list = []
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tokenizer(
                    texts[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                out = model(**enc)
                cls = out.last_hidden_state[:, 0]
                normed = torch.nn.functional.normalize(cls, p=2, dim=1)
                embs_list.append(normed.detach().cpu().numpy())

        embs = np.vstack(embs_list)
        n = len(pairs)
        sims = np.sum(embs[:n] * embs[n:], axis=1)
        dists = [float(max(0.0, 1.0 - s)) for s in sims]
        return dists, f"loaded:{model_name}:device={device}"
    except Exception as exc:
        return None, f"unavailable:{type(exc).__name__}: {exc}"


def evaluate_drift(use_bge_m3: bool = True) -> dict[str, Any]:
    """Run synthetic drift benchmark on TF-IDF baseline and optionally BAAI/bge-m3."""
    pairs = build_synthetic_pairs()
    labels = [p.label for p in pairs]

    tfidf_dists = score_tfidf_cosine_drift(pairs)
    tfidf_metrics = select_best_f1_threshold(labels, tfidf_dists)
    tfidf_metrics["cosmetic_mean_drift"] = round(float(np.mean([d for d, y in zip(tfidf_dists, labels) if y == 0])), 6)
    tfidf_metrics["material_mean_drift"] = round(float(np.mean([d for d, y in zip(tfidf_dists, labels) if y == 1])), 6)

    result: dict[str, Any] = {
        "pair_count": len(pairs),
        "cosmetic_count": sum(1 for y in labels if y == 0),
        "material_count": sum(1 for y in labels if y == 1),
        "methods": {
            "tfidf_char_3_5": tfidf_metrics,
        },
        "bge_m3_status": "skipped",
    }

    if use_bge_m3:
        bge_dists, status = score_bge_m3_drift(pairs)
        result["bge_m3_status"] = status
        if bge_dists is not None:
            bge_metrics = select_best_f1_threshold(labels, bge_dists)
            bge_metrics["cosmetic_mean_drift"] = round(float(np.mean([d for d, y in zip(bge_dists, labels) if y == 0])), 6)
            bge_metrics["material_mean_drift"] = round(float(np.mean([d for d, y in zip(bge_dists, labels) if y == 1])), 6)
            result["methods"]["bge_m3"] = bge_metrics

    return result
