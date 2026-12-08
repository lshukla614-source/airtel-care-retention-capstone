import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_resolution_by_category(tickets_df: pd.DataFrame) -> matplotlib.figure.Figure:
    closed = tickets_df[tickets_df["resolution_hours"].notna()].copy()
    order = (
        closed.groupby("category")["resolution_hours"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    data = [closed[closed["category"] == cat]["resolution_hours"].to_numpy() for cat in order]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(data, tick_labels=order, showfliers=False, patch_artist=True)
    ax.set_title("Ticket Resolution Hours by Category (Closed Tickets)")
    ax.set_xlabel("Category")
    ax.set_ylabel("Resolution Hours")
    fig.tight_layout()
    return fig


def plot_churn_by_contract_and_autopay(subs_df: pd.DataFrame) -> matplotlib.figure.Figure:
    grp = (
        subs_df.groupby(["contract", "autopay"], as_index=False)["churned"]
        .mean()
    )
    grp["churn_pct"] = grp["churned"] * 100.0

    contracts = ["month-to-month", "one-year", "two-year"]
    yes_vals = [
        float(grp[(grp["contract"] == c) & (grp["autopay"] == "Yes")]["churn_pct"].iloc[0])
        for c in contracts
    ]
    no_vals = [
        float(grp[(grp["contract"] == c) & (grp["autopay"] == "No")]["churn_pct"].iloc[0])
        for c in contracts
    ]

    x = np.arange(len(contracts))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, yes_vals, width, label="Autopay: Yes")
    ax.bar(x + width / 2, no_vals, width, label="Autopay: No")
    ax.set_title("Subscriber Churn Rate by Contract and Autopay")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(contracts)
    ax.legend()
    fig.tight_layout()
    return fig