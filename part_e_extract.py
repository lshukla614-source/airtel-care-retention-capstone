from dataclasses import asdict
import json
import os
import pandas as pd
from contract import parse_and_validate
from mock_llm import mock_extract


def extract_ticket(ticket_id: str, text: str, max_attempts: int = 3):
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        if attempt == 1:
            prompt = (
                "Extract ticket fields as strict JSON with keys reasoning, customer_name, product, "
                "issue_type, urgency, refund_requested, amount_inr.\nMESSAGE: " + text
            )
        else:
            prompt = (
                f"Previous output was invalid ({last_error}). Return strictly valid JSON only, "
                "no markdown fences.\nMESSAGE: " + text
            )
        raw = mock_extract(prompt, ticket_id=ticket_id, attempt=attempt)
        try:
            obj = parse_and_validate(raw)
            return obj, attempt
        except ValueError as exc:
            last_error = str(exc)
    return None, max_attempts


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").head(300).copy()

    # Run 1-attempt vs 3-attempt tradeoff on the first 300 tickets
    tradeoff_rows = []
    for max_att in [1,3]:
        acc = 0
        rej = 0
        total_calls = 0
        for _, row in tickets.iterrows():
            obj, calls = extract_ticket(row["ticket_id"], row["text"], max_attempts=max_att)
            total_calls += calls
            if obj is not None:
                acc += 1
            else:
                rej += 1
        tradeoff_rows.append(
            {
                "max_attempts": max_att,
                "tickets_processed": len(tickets),
                "accepted": acc,
                "rejected": rej,
                "total_llm_calls": total_calls,
                "accept_rate_pct": round(100.0 * acc / len(tickets), 2),
            }
        )

    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_df.to_csv("outputs/extraction_tradeoff.csv", index=False)

    # Save full 3-attempt results for the 300 tickets
    records = []
    for _, row in tickets.iterrows():
        obj, calls = extract_ticket(row["ticket_id"], row["text"], max_attempts=3)
        rec = {
            "ticket_id": row["ticket_id"],
            "subscriber_id": row["subscriber_id"],
            "attempts_used": calls,
            "valid": obj is not None,
        }
        if obj is not None:
            rec.update(asdict(obj))
        else:
            rec.update(
                {
                    "reasoning": None,
                    "customer_name": None,
                    "product": None,
                    "issue_type": None,
                    "urgency": None,
                    "refund_requested": None,
                    "amount_inr": None,
                }
            )
        records.append(rec)

    with open("outputs/extracted_tickets.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print("Extraction tradeoff:\n", tradeoff_df.to_string(index=False))


if __name__ == "__main__":
    main()