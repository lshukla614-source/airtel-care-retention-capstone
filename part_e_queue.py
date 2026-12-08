import json
import os
import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/extracted_tickets.json", "r", encoding="utf-8") as f:
        extracted = pd.DataFrame(json.load(f))

    tickets = pd.read_csv("data/clean/tickets.csv")
    scores = pd.read_csv("outputs/churn_scores.csv")

    merged = extracted.merge(
        tickets[["ticket_id", "created_at", "category", "channel", "city", "text"]],
        on="ticket_id",
        how="left",
    ).merge(
        scores[["subscriber_id", "churn_prob", "risk_band"]],
        on="subscriber_id",
        how="left",
    )

    merged["final_urgency"] = merged["urgency"].fillna("normal").astype(str)
    merged["final_issue_type"] = merged["issue_type"].fillna("other").astype(str)
    merged["urgency_rank"] = merged["final_urgency"].map(URGENCY_RANK).fillna(1).astype(int)

    queue = merged.sort_values(
        by=["urgency_rank", "churn_prob", "ticket_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    queue["queue_rank"] = queue.index + 1
    out_cols = [
        "queue_rank",
        "ticket_id",
        "subscriber_id",
        "city",
        "final_urgency",
        "final_issue_type",
        "refund_requested",
        "amount_inr",
        "churn_prob",
        "risk_band",
        "valid",
    ]
    queue[out_cols].to_csv("outputs/priority_queue.csv", index=False)
    print("Saved outputs/priority_queue.csv | Rows:", len(queue))
    print("Top 5 urgent retention tickets:\n", queue[out_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()