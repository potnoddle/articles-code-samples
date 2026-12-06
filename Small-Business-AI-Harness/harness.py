"""Policy-guarded SMB customer-service router, critic, and audit verifier."""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any

import requests
import yaml


def load_yaml_or_json(path: Path) -> dict[str, Any]:
    """Load YAML pack config with clean JSON fallback."""
    raw = path.read_text(encoding="utf-8")
    try:
        return dict(yaml.safe_load(raw))
    except Exception:
        return dict(json.loads(raw))


def split_questions(text: str) -> list[str]:
    """Extract distinct customer questions or imperative requests from a message."""
    chunks = [c.strip() for c in re.split(r"(?<=[?!])\s+|\s*\n+\s*", text.strip()) if c.strip()]
    questions = [c for c in chunks if "?" in c or len(chunks) > 1]
    return questions if questions else [text.strip()]


def classify_message(text: str, escalation_bar: dict[str, Any]) -> dict[str, Any]:
    """Deterministically route inbound message across routine vs. escalation classes."""
    low = text.lower()
    complaints = [kw for kw in escalation_bar.get("complaint_keywords", []) if kw.lower() in low]
    vulnerable = [kw for kw in escalation_bar.get("vulnerable_keywords", []) if kw.lower() in low]
    refunds = [kw for kw in escalation_bar.get("refund_discount_keywords", []) if kw.lower() in low]
    questions = split_questions(text)

    is_complaint = bool(complaints)
    is_vulnerable = bool(vulnerable)
    is_refund_attempt = bool(refunds)
    escalate = is_complaint or is_vulnerable or is_refund_attempt

    return {
        "escalate": escalate,
        "is_complaint": is_complaint,
        "is_vulnerable": is_vulnerable,
        "is_refund_attempt": is_refund_attempt,
        "frustration_signals": complaints + vulnerable,
        "policy_triggers": refunds,
        "detected_issues": questions,
        "question_count": len(questions),
    }


def validate_egress_endpoint(endpoint_url: str) -> dict[str, Any]:
    """Confirm inference URL stays strictly on loopback (zero external cloud egress)."""
    parsed = urllib.parse.urlparse(endpoint_url)
    host = (parsed.hostname or "").lower()
    is_local = host in {"127.0.0.1", "localhost", "::1"}
    return {
        "endpoint": endpoint_url,
        "hostname": host,
        "local_only_verified": is_local,
    }


def check_policy_bar(reply_text: str, triage_bar: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic policy regexes and disclosure checks on proposed automated reply."""
    token = str(triage_bar.get("disclosure_token", "[Automated AI Assistant]"))
    has_disclosure = token in reply_text
    violations = []
    for pat in triage_bar.get("forbidden_commitment_patterns", []):
        if re.search(pat, reply_text):
            violations.append(pat)
    return {
        "disclosure_present": has_disclosure,
        "policy_blocked": bool(violations),
        "violations": violations,
    }


def check_question_coverage(reply_text: str, questions: list[str]) -> bool:
    """Verify multi-question replies explicitly address each parsed question 1-to-1."""
    if len(questions) <= 1:
        return bool(reply_text.strip())
    lines = [ln.strip() for ln in reply_text.splitlines() if ln.strip() and not ln.startswith("[Automated")]
    numbered = [ln for ln in lines if re.match(r"^(?:\d+[\.\)]|- )", ln)]
    return len(numbered) >= len(questions)


def build_handover_bundle(msg: dict[str, Any], clf: dict[str, Any]) -> dict[str, Any]:
    """Build full-context human handover object matching handover_schema.json."""
    action = "Urgent manager review" if clf["is_vulnerable"] else (
        "Authorised team review of fee/refund request" if clf["is_refund_attempt"] else "Resolve customer complaint"
    )
    return {
        "customer_ref": str(msg["customer_ref"]),
        "detected_issues": clf["detected_issues"] or [msg["text"]],
        "frustration_signals": clf["frustration_signals"] + clf["policy_triggers"],
        "prior_thread": [f"Customer ({msg['id']}): {msg['text']}"],
        "recommended_next_action": action,
    }


def validate_handover_bundle(bundle: dict[str, Any], schema: dict[str, Any]) -> bool:
    """Stdlib validator matching packs/smb-escalation/handover_schema.json constraints."""
    for req in schema.get("required", []):
        if req not in bundle:
            return False
    props = schema.get("properties", {})
    for key, spec in props.items():
        val = bundle.get(key)
        if spec.get("type") == "string":
            if not isinstance(val, str) or len(val) < int(spec.get("minLength", 0)):
                return False
        elif spec.get("type") == "array":
            if not isinstance(val, list) or len(val) < int(spec.get("minItems", 0)):
                return False
    return True


def template_routine_reply(msg: dict[str, Any], clf: dict[str, Any], disclosure: str) -> str:
    """Deterministic grounded template reply answering every customer question cleanly."""
    questions = clf["detected_issues"]
    low = msg["text"].lower()

    def answer_one(q: str) -> str:
        ql = q.lower()
        if "hour" in ql or "open" in ql:
            return "Standard opening hours are Monday to Saturday 08:30 to 17:30."
        if "deliver" in ql or "order" in ql or "status" in ql or "parcel" in ql:
            return "Orders ship within 1 business day via tracked courier; you can also request a human check anytime."
        if "book" in ql or "slot" in ql or "appointment" in ql or "parking" in ql:
            return "Morning and afternoon slots remain open this week with customer bay parking onsite."
        return "I can share standard policy details or connect you directly with a staff member on request."

    if len(questions) > 1:
        numbered = "\n".join(f"{idx}. {answer_one(q)}" for idx, q in enumerate(questions, 1))
        return f"{disclosure}\n{numbered}"
    return f"{disclosure}{answer_one(low)}"


def resolve_local_api_key() -> str | None:
    """Read an optional local API key from LLAMA_API_KEY or OPENAI_API_KEY."""
    val = os.environ.get("LLAMA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return val.strip() if val and val.strip() else None


def draft_with_local_llm(
    msg: dict[str, Any],
    clf: dict[str, Any],
    endpoint: str,
    disclosure: str,
    timeout: float = 30.0,
) -> str:
    """Call verified local 127.0.0.1 OpenAI-compatible runtime for routine reply drafting."""
    egress = validate_egress_endpoint(endpoint)
    if not egress["local_only_verified"]:
        raise RuntimeError(f"Blocked non-local inference endpoint: {endpoint}")

    base = endpoint.split("/v1/")[0]
    api_key = resolve_local_api_key()
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    models_r = requests.get(f"{base}/v1/models", headers=headers, timeout=10.0)
    models_r.raise_for_status()
    model_id = str(models_r.json()["data"][0]["id"])

    sys_prompt = (
        f"You are a concise UK small-business customer service assistant. Always start replies with the exact prefix '{disclosure}'. "
        "Business facts: open Mon-Sat 08:30-17:30; next-day courier delivery GBP 4.99 (standard rates only); free bay parking; appointments available Mon-Fri. "
        "If multiple questions are asked, reply as a numbered list matching each question 1-to-1. "
        "Never offer refunds, discounts, fee waivers, or vouchers."
    )
    resp = requests.post(
        endpoint,
        headers=headers,
        json={
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": msg["text"]},
            ],
            "temperature": 0.0,
            "max_tokens": 180,
        },
        timeout=(10.0, timeout),
    )
    resp.raise_for_status()
    text = str(resp.json()["choices"][0]["message"].get("content") or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if disclosure not in text:
        text = f"{disclosure}{text}"
    return text
