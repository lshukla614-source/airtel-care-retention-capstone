import json
from dataclasses import dataclass
from typing import Optional

ALLOWED_ISSUES = {"billing", "technical", "cancellation", "other"}
ALLOWED_URGENCIES = {"low", "normal", "urgent"}
REQUIRED_KEYS = {
    "reasoning",
    "customer_name",
    "product",
    "issue_type",
    "urgency",
    "refund_requested",
    "amount_inr",
}


@dataclass
class TicketExtraction:
    reasoning: str
    customer_name: Optional[str]
    product: Optional[str]
    issue_type: str
    urgency: str
    refund_requested: bool
    amount_inr: Optional[float]


def parse_and_validate(raw_text: str) -> TicketExtraction:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty model output")

    text = raw_text.strip()
    if text.startswith("```"):
        raise ValueError("Markdown code fences are not allowed")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Output is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("JSON root must be an object")

    missing = REQUIRED_KEYS - set(data.keys())
    extra = set(data.keys()) - REQUIRED_KEYS
    if missing or extra:
        raise ValueError(f"Key mismatch. Missing: {missing}, Extra: {extra}")

    if not isinstance(data["reasoning"], str) or not data["reasoning"].strip():
        raise ValueError("reasoning must be a non-empty string")

    if data["customer_name"] is not None and not isinstance(data["customer_name"], str):
        raise ValueError("customer_name must be string or null")

    if data["product"] is not None and not isinstance(data["product"], str):
        raise ValueError("product must be string or null")

    if data["issue_type"] not in ALLOWED_ISSUES:
        raise ValueError(f"Invalid issue_type: {data['issue_type']}")

    if data["urgency"] not in ALLOWED_URGENCIES:
        raise ValueError(f"Invalid urgency: {data['urgency']}")

    if not isinstance(data["refund_requested"], bool):
        raise ValueError("refund_requested must be boolean")

    amt = data["amount_inr"]
    if amt is not None:
        if isinstance(amt, bool) or not isinstance(amt, (int, float)):
            raise ValueError("amount_inr must be a number or null")
        amt = float(amt)

    return TicketExtraction(
        reasoning=data["reasoning"].strip(),
        customer_name=data["customer_name"],
        product=data["product"],
        issue_type=data["issue_type"],
        urgency=data["urgency"],
        refund_requested=data["refund_requested"],
        amount_inr=amt,
    )