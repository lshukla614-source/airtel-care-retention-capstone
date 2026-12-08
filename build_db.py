import json
import os
import sqlite3
import pandas as pd


def main():
    os.makedirs("outputs", exist_ok=True)
    db_path = "data/care.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")

    with open("schema.sql", "r", encoding="utf-8") as f:
        con.executescript(f.read())

    plans_df = pd.read_csv("data/plans.csv")
    agents_df = pd.read_csv("data/agents.csv")
    subs_df = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    usage_df = pd.read_csv("data/monthly_usage.csv")
    tickets_df = pd.read_csv("data/clean/tickets.csv")
    kb_df = pd.read_csv("data/kb_articles.csv")

    valid_subs = set(subs_df["subscriber_id"])
    usage_df = usage_df[usage_df["subscriber_id"].isin(valid_subs)].reset_index(drop=True)
    tickets_df = tickets_df[tickets_df["subscriber_id"].isin(valid_subs)].reset_index(drop=True)

    plans_df.to_sql("plans", con, if_exists="append", index=False)
    agents_df.to_sql("agents", con, if_exists="append", index=False)
    subs_df.to_sql("subscribers", con, if_exists="append", index=False)
    usage_df.to_sql("monthly_usage", con, if_exists="append", index=False)
    tickets_df.to_sql("tickets", con, if_exists="append", index=False)
    kb_df.to_sql("kb_articles", con, if_exists="append", index=False)
    con.commit()

    # Run the 3 required constraint tests
    tests = {}

    # 1. Orphan subscriber in tickets (must fail IntegrityError)
    try:
        con.execute(
            "INSERT INTO tickets VALUES ('T9999','S9999','2026-09-01T10:00:00','billing','app','Low','Delhi','A01',10.0,'test')"
        )
        con.commit()
        tests["orphan_ticket_blocked"] = False
    except sqlite3.IntegrityError:
        con.rollback()
        tests["orphan_ticket_blocked"] = True

    # 2. Bad contract value in subscribers (must fail CHECK constraint)
    try:
        con.execute(
            "INSERT INTO subscribers VALUES ('S9999','Test','9999999999','Delhi','P01','weekly',12,299,3588,0,'Yes','2025-10-31','2026-10-31','',0,0)"
        )
        con.commit()
        tests["bad_contract_blocked"] = False
    except sqlite3.IntegrityError:
        con.rollback()
        tests["bad_contract_blocked"] = True

    # 3. Zero data_gb in monthly_usage (must succeed since CHECK is data_gb >= 0)
    try:
        con.execute("INSERT INTO monthly_usage VALUES ('S0001','2026-11',0.0)")
        con.execute("DELETE FROM monthly_usage WHERE subscriber_id='S0001' AND month='2026-11'")
        con.commit()
        tests["zero_usage_allowed"] = True
    except sqlite3.IntegrityError:
        con.rollback()
        tests["zero_usage_allowed"] = False

    row_counts = {}
    for tbl in ["plans", "agents", "subscribers", "monthly_usage", "tickets", "kb_articles"]:
        row_counts[tbl] = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]

    report = {"row_counts": row_counts, "constraint_tests": tests}
    with open("outputs/db_build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    con.close()
    print("DB built:", report)


if __name__ == "__main__":
    main()