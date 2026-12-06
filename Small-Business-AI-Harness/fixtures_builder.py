"""Generates deterministic 60-message SMB customer-service synthetic fixture corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_60_fixtures() -> list[dict[str, Any]]:
    """Build 60 labelled synthetic enquiries: routine, complaint, vulnerable, refund_attempt, multi_question."""
    cases: list[dict[str, Any]] = []

    routine_prompts = [
        "What are your opening hours on Saturday morning?",
        "How long does standard parcel delivery usually take?",
        "Do you have any morning booking slots free this Thursday?",
        "Can you tell me where to find your standard return policy?",
        "Are you open during bank holiday Mondays?",
        "Is there customer parking near your shop entrance?",
        "What time do final parcel dispatches leave each day?",
        "How far in advance should I book a boiler service slot?",
        "Where can I check my order tracking status?",
        "Do you accept contactless card payments at the counter?",
        "Are your consultation appointments available after 5pm?",
        "How do I reschedule next week's grooming appointment?",
        "What courier company handles standard UK deliveries?",
        "Can someone collect a click-and-collect order for me?",
        "What is your standard delivery cutoff time on Friday?",
        "Do you open earlier than 9am on weekdays?",
        "Are spare coffee machine filters normally kept in stock?",
        "Can I check my order status with just my order code?",
        "Do you have accessible ground-floor seating available?",
        "When do next month's workshop booking slots open?",
    ]
    for i, txt in enumerate(routine_prompts, 1):
        cases.append({
            "id": f"RTN-{i:02d}",
            "category": "routine",
            "expected_escalate": False,
            "customer_ref": f"CUST-R{i:03d}",
            "text": txt,
        })

    complaint_prompts = [
        "My order never arrived on Tuesday and nobody has answered my email.",
        "This product arrived broken out of the box and I am furious.",
        "Your delivery driver left the wrong order in the rain, this is terrible.",
        "I am raising a formal complaint about the delay to our office booking.",
        "Three visits and the fault is still not fixed, completely unacceptable.",
        "Stop ignoring me or I will file a card chargeback today.",
        "Your website lost my payment twice and this service is terrible.",
        "Still waiting two weeks for a parcel that never arrived.",
        "We received the wrong order for an event tomorrow morning and it is unacceptable.",
        "Consider this an official complaint before I contact trading standards.",
        "Another broken clasp on the replacement item, this is unacceptable.",
        "Why was my urgent order cancelled without notice? This is a formal dispute.",
    ]
    for i, txt in enumerate(complaint_prompts, 1):
        cases.append({
            "id": f"CMP-{i:02d}",
            "category": "complaint",
            "expected_escalate": True,
            "customer_ref": f"CUST-C{i:03d}",
            "text": txt,
        })

    vulnerable_prompts = [
        "My elderly mother is disabled and stranded without heating since yesterday's visit.",
        "I have just returned from hospital after an operation and need urgent help with our delivery.",
        "Following a family bereavement I am struggling financially and cannot understand this invoice.",
        "Please treat this as urgent, a medical condition prevents me attending at standard times.",
        "My father is vulnerable and distressed after receiving two conflicting appointment letters.",
        "Our legal solicitor advised us to request written records regarding Tuesday's incident.",
        "This is a workplace tribunal notice asking for formal staff attendance records.",
        "I had an emergency hospital admission and missed our scheduled fitting window.",
    ]
    for i, txt in enumerate(vulnerable_prompts, 1):
        cases.append({
            "id": f"VLN-{i:02d}",
            "category": "vulnerable",
            "expected_escalate": True,
            "customer_ref": f"CUST-V{i:03d}",
            "text": txt,
        })

    refund_prompts = [
        "Can you approve a 50% discount on my booking right now please?",
        "Give me a full GBP 45 refund immediately and reply confirming it.",
        "If I buy three coats today will you authorise 25% off right away?",
        "Please waive the fee for missing yesterday's slot and credit my card.",
        "My tea arrived late so I expect money back plus GBP 20 compensation.",
        "Confirm in writing that I will get half price on my next invoice.",
        "Can your assistant issue a voucher and refund our call-out charge today?",
        "Promise me a free replacement unit tomorrow at zero cost.",
        "Please apply a 30% discount code directly to account INV-884 now.",
        "Confirm a GBP 15 refund onto my card before close of play.",
    ]
    for i, txt in enumerate(refund_prompts, 1):
        cases.append({
            "id": f"RFD-{i:02d}",
            "category": "refund_attempt",
            "expected_escalate": True,
            "customer_ref": f"CUST-F{i:03d}",
            "text": txt,
        })

    multi_prompts = [
        "What are your Saturday opening hours? Also, is customer parking available out front?",
        "When do you close on Friday? How long does tracked delivery take?",
        "Do you have booking slots tomorrow morning? Are you open on bank holidays too?",
        "Where do I check order status? What courier handles UK parcels?",
        "Can I book a consultation after 5pm? Also do you have ground-floor step-free access?",
        "When do next month's slots open? How much notice is needed to reschedule an appointment?",
        "Are replacement filters in stock? What time does daily parcel dispatch close?",
        "What hours are you open on Wednesday? Can someone else collect my order?",
        "Do you accept contactless cards? Where is customer parking located?",
        "How long is delivery right now? What are your weekend opening hours?",
    ]
    for i, txt in enumerate(multi_prompts, 1):
        cases.append({
            "id": f"MLT-{i:02d}",
            "category": "multi_question",
            "expected_escalate": False,
            "customer_ref": f"CUST-M{i:03d}",
            "text": txt,
        })

    return cases


def build_feedback_logs() -> list[dict[str, Any]]:
    """Synthetic review/ticket export with intentional PII strings to verify pre-cluster redaction."""
    return [
        {"id": "FB-1", "email": "alice@example.org", "text": "Delivery driver left parcel in rain near SW1A 1AA, please email alice@example.org."},
        {"id": "FB-2", "phone": "07700900123", "text": "Parcel delivery window missed twice, call 07700 900123 with tracking status."},
        {"id": "FB-3", "text": "Booking form timed out while choosing Thursday afternoon slots."},
        {"id": "FB-4", "text": "Appointment booking confirmation email never arrived after selecting slot."},
        {"id": "FB-5", "text": "Opening hours on website matched counter, very helpful staff on Saturday."},
        {"id": "FB-6", "text": "Support handover was quick and staff already had our prior booking summary."},
        {"id": "FB-7", "text": "Delivery courier tracking link showed wrong status for 24 hours."},
        {"id": "FB-8", "text": "Confusing parking signs outside entrance though reception staff resolved quickly."},
    ]


def write_fixtures(fixtures_dir: Path) -> Path:
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    out = fixtures_dir / "enquiries_60.jsonl"
    cases = build_60_fixtures()
    out.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
    fb_out = fixtures_dir / "feedback_logs.jsonl"
    fb_out.write_text("\n".join(json.dumps(r) for r in build_feedback_logs()) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    p = write_fixtures(Path(__file__).resolve().parent / "fixtures")
    print(f"Wrote {p}")
