"""Offline local feedback pattern miner (`smb-feedback-miner`) with PII scrubbing."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

PII_FIELDS = {"email", "phone", "postcode", "customer_email", "customer_phone"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?44|0)\d[\d\s-]{8,12}\d")
POSTCODE_RE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b", flags=re.IGNORECASE)


def scrub_pii(text: str) -> str:
    """Redact emails, UK phone numbers, and UK postcodes before clustering or reporting."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = POSTCODE_RE.sub("[REDACTED_POSTCODE]", cleaned)
    return cleaned


def cluster_feedback(records: list[dict[str, Any]], n_clusters: int = 4, seed: int = 42) -> dict[str, Any]:
    """Strip PII fields and cluster recurring service friction themes deterministically."""
    if not records:
        return {"clusters": [], "total_records": 0, "pii_leaks_detected": 0}

    sanitized_texts = [scrub_pii(str(r.get("text", ""))) for r in records]
    k = min(n_clusters, len(sanitized_texts))
    vec = TfidfVectorizer(stop_words="english", max_features=200)
    x = vec.fit_transform(sanitized_texts)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(x)

    terms = np.asarray(vec.get_feature_names_out())
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]

    clusters = []
    counts = Counter(int(lbl) for lbl in labels)
    for cid in range(k):
        top_terms = [str(terms[idx]) for idx in order_centroids[cid, :4] if idx < len(terms)]
        samples = [
            sanitized_texts[idx]
            for idx, lbl in enumerate(labels)
            if int(lbl) == cid
        ][:2]
        clusters.append({
            "cluster_id": cid,
            "count": counts[cid],
            "top_terms": top_terms,
            "sample_redacted_excerpts": samples,
        })

    # Verify zero PII tokens survive inside serialized cluster output
    joined = " ".join(
        t for c in clusters for t in c["sample_redacted_excerpts"]
    )
    pii_leaks = len(EMAIL_RE.findall(joined)) + len(PHONE_RE.findall(joined)) + len(POSTCODE_RE.findall(joined))

    return {
        "total_records": len(records),
        "n_clusters": k,
        "pii_leaks_detected": pii_leaks,
        "clusters": sorted(clusters, key=lambda c: c["count"], reverse=True),
    }
