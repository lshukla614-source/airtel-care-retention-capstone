import json
import os
import re
import numpy as np
import pandas as pd
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import validate_subscribers

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan"}
VALID_PLANS = {"P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"}


def is_missing_val(val):
    if pd.isna(val):
        return True
    return str(val).strip().lower() in MISSING_TOKENS


def audit_raw(raw_df):
    missing_counts = {}
    for col in raw_df.columns:
        cnt = int(raw_df[col].apply(is_missing_val).sum())
        if cnt > 0:
            missing_counts[col] = cnt

    dup_keys = int(raw_df["subscriber_id"].duplicated().sum())
    exact_dups = int(raw_df.duplicated().sum())

    tenure_num = pd.to_numeric(raw_df["tenure_months"], errors="coerce")
    charges_num = pd.to_numeric(raw_df["monthly_charges_inr"], errors="coerce")
    billed_num = pd.to_numeric(raw_df["total_billed_inr"], errors="coerce")

    impossible_tenure = int(((tenure_num < 1) | (tenure_num > 120)).sum())
    impossible_charges = int((charges_num <= 0).sum())

    both_valid = tenure_num.notna() & charges_num.notna() & billed_num.notna()
    inconsistent_billed = int((both_valid & ((tenure_num * charges_num - billed_num).abs() > 1)).sum())

    bad_dates = int(pd.to_datetime(raw_df["signup_date"], format="%Y-%m-%d", errors="coerce").isna().sum())
    orphan_plans = int((~raw_df["plan_id"].astype(str).str.strip().isin(VALID_PLANS | {""})).sum())
    missing_plans = int(raw_df["plan_id"].apply(is_missing_val).sum())

    return {
        "raw_row_count": int(len(raw_df)),
        "missing_counts": missing_counts,
        "duplicate_subscriber_ids": dup_keys,
        "exact_duplicate_rows": exact_dups,
        "impossible_tenure_rows": impossible_tenure,
        "impossible_charges_rows": impossible_charges,
        "inconsistent_total_billed_rows": inconsistent_billed,
        "unparseable_signup_date_rows": bad_dates,
        "orphan_plan_id_rows": orphan_plans,
        "missing_plan_id_rows": missing_plans,
    }


def norm_contract(val):
    s = str(val).strip().lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    if "month" in s or "mnth" in s:
        return "month-to-month"
    if "one" in s or "1" in s:
        return "one-year"
    if "two" in s or "2" in s:
        return "two-year"
    return s


def norm_phone(val):
    digits = re.sub(r"\D", "", str(val))
    if len(digits) > 10:
        digits = digits[-10:]
    return digits
def clean_subscribers(raw_df):
    report = {"raw_rows": int(len(raw_df))}
    df = raw_df.copy()

    # 1. Exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().copy()
    report["step1_exact_duplicates_dropped"] = int(before - len(df))

    # 2. Stale duplicate subscriber_id (keep latest last_updated)
    before = len(df)
    df = df.sort_values("last_updated", ascending=False).drop_duplicates(subset=["subscriber_id"], keep="first")
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    report["step2_stale_duplicates_dropped"] = int(before - len(df))

    # 3. Missing / orphan plan_id (drop before imputation)
    before = len(df)
    df["plan_id"] = df["plan_id"].astype(str).str.strip()
    df = df[df["plan_id"].isin(VALID_PLANS)].reset_index(drop=True)
    report["step3_bad_plan_id_dropped"] = int(before - len(df))

    # 4. Standardise text: name, city, contract, phone
    df["name"] = df["name"].astype(str).str.strip().apply(lambda x: re.sub(r"\s+", " ", x).title())
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["contract"] = df["contract"].apply(norm_contract)
    df["phone"] = df["phone"].apply(norm_phone)
    report["step4_text_standardised"] = True

    # 5. Missing values -> NaN, then impute (do NOT impute total_billed_inr)
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col] = df[col].apply(lambda x: np.nan if is_missing_val(x) else x)
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 6. Impossible tenure_months (<1 or >120) -> NaN
    imp_tenure = (df["tenure_months"] < 1) | (df["tenure_months"] > 120)
    report["step6_impossible_tenure_nulled"] = int(imp_tenure.sum())
    df.loc[imp_tenure, "tenure_months"] = np.nan

    # 7. Impossible monthly_charges_inr (<=0) -> NaN
    imp_charges = df["monthly_charges_inr"] <= 0
    report["step7_impossible_charges_nulled"] = int(imp_charges.sum())
    df.loc[imp_charges, "monthly_charges_inr"] = np.nan

    # Impute Step 5 after nulling impossible values
    report["step5_tenure_imputed"] = int(df["tenure_months"].isna().sum())
    df["tenure_months"] = df["tenure_months"].fillna(df.groupby("contract")["tenure_months"].transform("median")).round().astype(int)

    report["step5_charges_imputed"] = int(df["monthly_charges_inr"].isna().sum())
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(df.groupby("plan_id")["monthly_charges_inr"].transform("median")).round().astype(int)

    report["step5_support_calls_imputed"] = int(df["support_calls_30d"].isna().sum())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median()).round().astype(int)

    # 8. Recompute total_billed_inr where |tenure * charges - total_billed| > 1
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    expected_billed = df["tenure_months"] * df["monthly_charges_inr"]
    inconsistent = df["total_billed_inr"].isna() | ((expected_billed - df["total_billed_inr"]).abs() > 1)
    report["step8_total_billed_recomputed"] = int(inconsistent.sum())
    df.loc[inconsistent, "total_billed_inr"] = expected_billed.loc[inconsistent]
    df["total_billed_inr"] = df["total_billed_inr"].round().astype(int)

    # 9. Unparseable signup_date -> 2026-10-31 - round(tenure_months * 30.4) days
    parsed_dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    bad_date_mask = parsed_dates.isna()
    report["step9_signup_dates_repaired"] = int(bad_date_mask.sum())
    repaired_dates = pd.Timestamp("2026-10-31") - pd.to_timedelta((df.loc[bad_date_mask, "tenure_months"] * 30.4).round().astype(int), unit="D")
    parsed_dates.loc[bad_date_mask] = repaired_dates
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # 10. Validate with schema_check.py
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").fillna(0).astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").fillna(0).astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("").astype(str).str.strip()

    bad_rows = validate_subscribers(df)
    report["step10_post_clean_bad_rows"] = len(bad_rows)
    report["clean_rows"] = int(len(df))
    assert len(bad_rows) == 0, f"Validation failed on rows: {bad_rows}"
    return df, report


def clean_tickets(unique_rows):
    tdf = pd.DataFrame(unique_rows)
    tdf["category"] = tdf["category"].astype(str).str.strip().str.lower()
    tdf["channel"] = tdf["channel"].astype(str).str.strip().str.lower()
    tdf["priority"] = tdf["priority"].astype(str).str.strip().str.title()
    tdf["city"] = tdf["city"].astype(str).str.strip().str.title()
    tdf["text"] = tdf["text"].astype(str).apply(lambda x: re.sub(r"\s+", " ", x).strip())
    tdf = tdf.sort_values("ticket_id").reset_index(drop=True)
    return tdf


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", keep_default_na=False)
    audit = audit_raw(raw_df)
    with open("outputs/audit_raw.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    clean_df, report = clean_subscribers(raw_df)
    with open("outputs/clean_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    clean_df.to_csv("data/clean/subscribers.csv", index=False)

    api = MockTicketAPI()
    unique_tickets, _ = fetch_all(api, per_page=50, sleep=lambda s: None)
    tickets_df = clean_tickets(unique_tickets)
    tickets_df.to_csv("data/clean/tickets.csv", index=False)

    print("Clean subscribers:", len(clean_df), "| Clean tickets:", len(tickets_df))
    print("Clean report:", report)


if __name__ == "__main__":
    main()