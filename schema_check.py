import pandas as pd

REQUIRED_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "total_billed_inr",
    "support_calls_30d", "autopay", "signup_date", "last_updated",
    "cancellation_reason", "retention_offer_declined", "churned"
]

NON_NULL_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "total_billed_inr",
    "support_calls_30d", "autopay", "signup_date", "last_updated",
    "retention_offer_declined", "churned"
]


def validate_subscribers(df: pd.DataFrame) -> list[int]:
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    bad_idx = set()

    for col in NON_NULL_COLS:
        s = df[col]
        is_null = s.isna() | (s.astype(str).str.strip() == "")
        bad_idx.update(df.index[is_null].tolist())

    bad_autopay = ~df["autopay"].astype(str).str.strip().isin(["Yes", "No"])
    bad_idx.update(df.index[bad_autopay].tolist())

    churn_num = pd.to_numeric(df["churned"], errors="coerce")
    bad_churn = churn_num.isna() | (~churn_num.isin([0, 1]))
    bad_idx.update(df.index[bad_churn].tolist())

    return sorted(bad_idx)


if __name__ == "__main__":
    raw_df = pd.read_csv("data/raw_subscribers.csv", keep_default_na=False)
    print("Raw bad row count:", len(validate_subscribers(raw_df)))