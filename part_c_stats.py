import json
import os
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_sd = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    return float((np.mean(x) - np.mean(y)) / pooled_sd)


def main():
    os.makedirs("outputs", exist_ok=True)
    con = sqlite3.connect("data/care.db")
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    agents = pd.read_sql_query("SELECT * FROM agents", con)
    con.close()

    closed = tickets[tickets["resolution_hours"].notna()].copy()
    res = closed["resolution_hours"].to_numpy()

    # 1. Descriptive stats on closed tickets
    q1 = float(np.percentile(res, 25))
    med = float(np.percentile(res, 50))
    q3 = float(np.percentile(res, 75))
    iqr = float(q3 - q1)
    p90 = float(np.percentile(res, 90))
    p95 = float(np.percentile(res, 95))
    mean_val = float(np.mean(res))
    sd_val = float(np.std(res, ddof=1))
    skew_val = float(stats.skew(res, bias=False))
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    iqr_outliers = int(((res < lower_fence) | (res > upper_fence)).sum())

    # 2. Hypothesis Test 1: app vs call resolution_hours (Welch's two-sample t-test)
    app_hrs = closed[closed["channel"] == "app"]["resolution_hours"].to_numpy()
    call_hrs = closed[closed["channel"] == "call"]["resolution_hours"].to_numpy()
    t1_stat, p1_val = stats.ttest_ind(app_hrs, call_hrs, equal_var=False)
    d1_val = cohens_d(app_hrs, call_hrs)

    # 3. Hypothesis Test 2: resolution_hours across 6 categories (one-way ANOVA + Kruskal-Wallis)
    cat_groups = [g["resolution_hours"].to_numpy() for _, g in closed.groupby("category")]
    f_stat, p_anova = stats.f_oneway(*cat_groups)
    kw_stat, p_kw = stats.kruskal(*cat_groups)

    # 4. Hypothesis Test 3: category vs priority independence (Chi-square + Cramers V)
    ct = pd.crosstab(closed["category"], closed["priority"])
    chi2_stat, p_chi2, dof_chi2, _ = stats.chi2_contingency(ct)
    n_ct = ct.to_numpy().sum()
    r_ct, k_ct = ct.shape
    cramers_v = float(np.sqrt(chi2_stat / (n_ct * min(r_ct - 1, k_ct - 1))))

    # 5. Agent before vs after training (paired t-test on agents.csv)
    t_paired, p_paired = stats.ttest_rel(agents["hours_before"], agents["hours_after"])
    diff_agents = agents["hours_before"] - agents["hours_after"]
    d_paired = float(np.mean(diff_agents) / np.std(diff_agents, ddof=1))
 # 6. Sampling comparison (n=200, random_state=42)
    pop_mean = float(np.mean(res))
    srs_sample = closed.sample(n=200, random_state=42)
    srs_mean = float(srs_sample["resolution_hours"].mean())

    # Proportional stratified by category (exact sum = 200)
    cat_props = closed["category"].value_counts(normalize=True)
    raw_alloc = cat_props * 200
    alloc = np.floor(raw_alloc).astype(int)
    remainder = 200 - int(alloc.sum())
    if remainder > 0:
        top_cats = (raw_alloc - alloc).sort_values(ascending=False).index[:remainder]
        alloc.loc[top_cats] += 1

    strat_parts = []
    for idx_i, (cat_name, n_take) in enumerate(alloc.sort_index().items()):
        grp = closed[closed["category"] == cat_name]
        strat_parts.append(grp.sample(n=int(n_take), random_state=42 + idx_i))
    strat_sample = pd.concat(strat_parts, ignore_index=True)
    strat_mean = float(strat_sample["resolution_hours"].mean())

    # 7. Central Limit Theorem simulation (1,000 samples of size n=40, seed=42)
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(res, size=40, replace=True).mean() for _ in range(1000)])
    clt_mean = float(np.mean(sample_means))
    clt_se_emp = float(np.std(sample_means, ddof=1))
    clt_se_theo = float(sd_val / np.sqrt(40))
    clt_skew = float(stats.skew(sample_means, bias=False))

    report = {
        "closed_tickets_count": int(len(closed)),
        "open_tickets_count": int(len(tickets) - len(closed)),
        "descriptive": {
            "mean": round(mean_val, 4),
            "sd": round(sd_val, 4),
            "median": round(med, 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "p90": round(p90, 4),
            "p95": round(p95, 4),
            "skewness": round(skew_val, 4),
            "iqr_outlier_count": iqr_outliers,
        },
        "test1_app_vs_call_welch": {
            "app_mean": round(float(np.mean(app_hrs)), 4),
            "call_mean": round(float(np.mean(call_hrs)), 4),
            "t_stat": round(float(t1_stat), 4),
            "p_value": float(p1_val),
            "cohens_d": round(d1_val, 4),
        },
        "test2_category_anova_kw": {
            "f_stat": round(float(f_stat), 4),
            "p_anova": float(p_anova),
            "kw_stat": round(float(kw_stat), 4),
            "p_kruskal": float(p_kw),
        },
        "test3_category_priority_chi2": {
            "chi2_stat": round(float(chi2_stat), 4),
            "dof": int(dof_chi2),
            "p_value": float(p_chi2),
            "cramers_v": round(cramers_v, 4),
        },
        "agent_paired_ttest": {
            "mean_before": round(float(agents["hours_before"].mean()), 4),
            "mean_after": round(float(agents["hours_after"].mean()), 4),
            "t_stat": round(float(t_paired), 4),
            "p_value": float(p_paired),
            "cohens_d": round(d_paired, 4),
        },
        "sampling_n200": {
            "population_mean": round(pop_mean, 4),
            "srs_mean": round(srs_mean, 4),
            "srs_abs_error": round(abs(srs_mean - pop_mean), 4),
            "stratified_mean": round(strat_mean, 4),
            "stratified_abs_error": round(abs(strat_mean - pop_mean), 4),
        },
        "clt_n40_1000runs": {
            "mean_of_sample_means": round(clt_mean, 4),
            "empirical_se": round(clt_se_emp, 4),
            "theoretical_se": round(clt_se_theo, 4),
            "sample_means_skewness": round(clt_skew, 4),
        },
    }

    with open("outputs/stats_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved outputs/stats_report.json | Closed tickets:", len(closed))
    print("Mean:", round(mean_val, 2), "| Median:", round(med, 2), "| P90:", round(p90, 2))


if __name__ == "__main__":
    main()    