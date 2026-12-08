from decimal import Decimal, ROUND_HALF_UP
import json
import numpy as np
import pandas as pd


def sql_round2(val):
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main():
    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    plans = pd.read_csv("data/plans.csv")
    usage = pd.read_csv("data/monthly_usage.csv")
    usage = usage[usage["subscriber_id"].isin(set(subs["subscriber_id"]))].copy()

    # 1. Reconcile churn_by_contract
    sql_q1 = pd.read_csv("outputs/sql_churn_by_contract.csv")
    pd_q1 = (
        subs.groupby("contract", as_index=False)
        .agg(subscribers=("subscriber_id", "count"), churned=("churned", "sum"))
    )
    pd_q1["churn_rate_pct"] = (100.0 * pd_q1["churned"] / pd_q1["subscribers"]).apply(sql_round2)
    pd_q1 = pd_q1.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)
    diff_q1 = round(float(np.max(np.abs(sql_q1["churn_rate_pct"] - pd_q1["churn_rate_pct"]))), 6)

    # 2. Reconcile plan_revenue_and_usage
    sql_q2 = pd.read_csv("outputs/sql_plan_revenue_and_usage.csv")
    sub_plan = plans.merge(subs, on="plan_id", how="left")
    rev_grp = sub_plan.groupby(["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"], as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        mrr_inr=("monthly_charges_inr", lambda s: int(s.fillna(0).sum())),
    )
    use_merge = plans[["plan_id", "data_cap_gb"]].merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left").merge(
        usage, on="subscriber_id", how="left"
    )
    use_grp = use_merge.groupby("plan_id", as_index=False).agg(raw_avg_gb=("data_gb", "mean"))
    pd_q2 = rev_grp.merge(use_grp, on="plan_id", how="left")
    pd_q2["avg_monthly_gb"] = pd_q2["raw_avg_gb"].fillna(0.0).apply(sql_round2)
    pd_q2["cap_utilisation_pct"] = (100.0 * pd_q2["raw_avg_gb"].fillna(0.0) / pd_q2["data_cap_gb"]).apply(sql_round2)
    pd_q2 = pd_q2.sort_values("plan_id").reset_index(drop=True)
    diff_q2 = round(
        float(
            max(
                np.max(np.abs(sql_q2["mrr_inr"] - pd_q2["mrr_inr"])),
                np.max(np.abs(sql_q2["avg_monthly_gb"] - pd_q2["avg_monthly_gb"])),
                np.max(np.abs(sql_q2["cap_utilisation_pct"] - pd_q2["cap_utilisation_pct"])),
            )
        ),
        6,
    )

    # 3. Reconcile usage_drop_vs_churn
    sql_q4 = pd.read_csv("outputs/sql_usage_drop_vs_churn.csv")
    oct_u = usage[usage["month"] == "2026-10"][["subscriber_id", "data_gb"]].rename(columns={"data_gb": "oct_gb"})
    prev_u = (
        usage[usage["month"].isin(["2026-05", "2026-06", "2026-07", "2026-08", "2026-09"])]
        .groupby("subscriber_id", as_index=False)["data_gb"]
        .mean()
        .rename(columns={"data_gb": "prev5_avg_gb"})
    )
    m4 = subs[["subscriber_id", "churned"]].merge(oct_u, on="subscriber_id").merge(prev_u, on="subscriber_id")
    m4["usage_trend"] = np.where(m4["oct_gb"] < 0.70 * m4["prev5_avg_gb"], "drop_gt_30pct", "stable_or_mild")
    pd_q4 = m4.groupby("usage_trend", as_index=False).agg(subscribers=("subscriber_id", "count"), churned=("churned", "sum"))
    pd_q4["churn_rate_pct"] = (100.0 * pd_q4["churned"] / pd_q4["subscribers"]).apply(sql_round2)
    pd_q4 = pd_q4.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)
    diff_q4 = round(float(np.max(np.abs(sql_q4["churn_rate_pct"] - pd_q4["churn_rate_pct"]))), 6)

    max_diff = round(max(diff_q1, diff_q2, diff_q4), 6)
    assert max_diff <= 0.01, f"Reconciliation failed: max_diff={max_diff}"

    report = {
        "churn_by_contract_max_diff": diff_q1,
        "plan_revenue_and_usage_max_diff": diff_q2,
        "usage_drop_vs_churn_max_diff": diff_q4,
        "overall_max_diff": max_diff,
        "passed": bool(max_diff <= 0.01),
    }
    with open("outputs/reconcile_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Reconciliation passed:", report)


if __name__ == "__main__":
    main()