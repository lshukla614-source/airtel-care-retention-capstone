# Airtel Care and Retention Desk Capstone

An offline, deterministic end-to-end data engineering, SQL analytics, statistical inference, churn prediction, and grounded care assistant pipeline built on Python 3.12+.

---

## 1. How to Run (Exact Execution Order)

```bash
python -m pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python part_e_queue.py
python -m pytest
streamlit run app.py
```

---

## 2. Written Analysis Answers (A-1 to E-4)

### Part A: Ingestion & Cleaning
* **A-1 (API Pagination & Deduplication):** The mock ticket API experienced 9 rate-limit (`429`) responses and 1 read timeout across 83 total calls (19 simulated backoff seconds), while unauthorized requests failed immediately with `401` without retry. Because records shifted at page 8, 3,594 raw rows yielded **3,582 unique tickets** after removing **12 duplicate `ticket_id` rows**.
* **A-2 (Raw Audit & Cleaning Order):** `raw_subscribers.csv` contained 2,450 rows with 30 exact duplicates, 20 stale duplicates, 7 orphan `plan_id` (`P99`) rows, and 5 missing `plan_id` rows. Exact and stale duplicates were dropped first, followed by dropping invalid/missing `plan_id` rows (`2,450 -> 2,388` rows) *before* median imputation so corrupt keys could not skew group medians. Impossible tenure (`<1` or `>120`) and charges (`<=0`) were nulled prior to group-median imputation, after which 70 inconsistent `total_billed_inr` values and 18 unparseable `signup_date` strings were repaired, leaving **0 schema errors**.
* **A-3 (Retired Plan P08):** Plan `P08` (`Legacy Fibre 399`) is retained in `plans.csv` with 0 assigned subscribers so historical referential integrity is preserved while accurately reporting zero active MRR.

### Part B: SQLite Warehouse & SQL Reconciliation
* **B-1 (Contract & Usage Churn Drivers):** Month-to-month subscribers exhibit the highest churn rate compared to one-year and two-year contracts. Furthermore, subscribers whose October 2026 data usage dropped by more than 30% relative to their prior 5-month average (`drop_gt_30pct`) churn at a substantially higher rate than stable users (`stable_or_mild`).
* **B-2 (City SLA & Agent Speed):** `city_sla_and_churn` reveals higher average and P90 ticket resolution times in cities like Hyderabad and Mumbai due to city multipliers, whereas `agent_load_vs_speed` ranks agents by average resolution hours while surfacing workload distribution.
* **B-3 (SQL vs. Pandas Reconciliation):** Independent Pandas aggregations matched `churn_by_contract`, `plan_revenue_and_usage`, and `usage_drop_vs_churn` with `overall_max_diff = 0.0` (well within the `<= 0.01` tolerance).

### Part C: Statistical Evidence
* **C-1 (Skewness & Central Tendency):** Closed ticket resolution hours (`n = 3,492`) are right-skewed due to lognormal variance and complex router/cancellation tickets; therefore, **median and IQR** represent typical customer wait time more reliably than the arithmetic mean.
* **C-2 (Hypothesis Test Outcomes):** Welch's two-sample t-test confirms app tickets resolve significantly faster than call tickets (`p < 0.001`). One-way ANOVA and Kruskal-Wallis tests confirm significant resolution time differences across the 6 categories (`p < 0.001`), with router and cancellation tickets taking longest. Chi-square testing shows category and priority are statistically independent (`Cramer's V` near zero), while paired t-testing on `agents.csv` confirms post-training resolution hours improved significantly.
* **C-3 (Sampling & Central Limit Theorem):** Proportional stratified sampling (`n = 200`) across ticket categories reduces estimation error against the population mean compared to simple random sampling by preserving category weights. Across 1,000 bootstrap samples of size `n = 40`, the distribution of sample means becomes nearly normal (skewness near 0) with empirical standard error closely matching theoretical `SD / sqrt(40)`.
### Part D: Churn Prediction & Business Thresholding
* **D-1 (Data Leakage Prevention):** `cancellation_reason` and `retention_offer_declined` occur *after* or during churn intervention. Including them artificially inflates test ROC-AUC (`leakage_check.json`); removing them ensures realistic pre-churn prediction (`Test ROC-AUC = 0.8488`).
* **D-2 (Model & Imbalance Comparison):** Across 16 model-strategy combinations (`model_comparison.csv`), regularized `LogisticRegression` with `SMOTE` achieved strong generalization (`Test ROC-AUC = 0.8488`) without the overfitting seen in unpruned trees, while remaining fast and interpretable.
* **D-3 (Cost-Sensitive Thresholding):** At the default `0.50` threshold, many true churners are missed. Evaluating net benefit (`INR 4,800 * TP - INR 500 * (TP + FP)`) across thresholds `0.05` to `0.95` shows that lowering the decision threshold to **`0.30`** captures substantially more at-risk subscribers and maximizes net retention profit.
* **D-4 (Key Churn Drivers):** Top model drivers include `month-to-month` contract status, elevated `support_calls_30d`, higher `monthly_charges_inr`, shorter `tenure_months`, lack of `autopay`, and a sharp drop in `oct_to_prev5_ratio`.

### Part E: Care Assistant & Retention Queue
* **E-1 (Structured Extraction & Retries):** Enforcing a strict JSON dataclass contract (`contract.py`) catches markdown fences, missing keys, invalid enums, and string currency values. Allowing up to 3 attempts with validation feedback improves acceptance on 300 tickets from single-shot baseline to **292/300 (97.33%)**, rejecting only the 8 deterministic prose-only tickets.
* **E-2 (Grounded Retrieval):** Bigram TF-IDF retrieval (`rag.py`) outperforms the unigram `hash_embed` baseline on `kb_questions.csv` (`Recall@3 >= 0.90`) because bigrams preserve multi-word telecom phrases (e.g., `"early closure"`, `"duplicate charge"`) and abstain cleanly on all 10 out-of-scope questions.
* **E-3 (Guardrails & Rate Limiting):** `guards.py` passes **14/14** adversarial and edge-case tests (`empty`, `too_long > 300`, `repeated_chars`, and prompt-injection phrases) without false-blocking benign words like `"rules"` or `"system"`, while `RateLimiter` caps burst traffic.
* **E-4 (End-to-End Priority Queue):** Joining extracted ticket urgency with `churn_scores.csv` ranks `urgent` tickets from high-churn-probability subscribers at the top of `outputs/priority_queue.csv` so retention agents act on highest-value risks first.

---

## 3. Trade-off Ledger (10 Architectural Decisions)

| # | Area | Chosen Option | Alternative Considered | Key Trade-off & Justification |
| :--- | :--- | :--- | :--- | :--- |
| 1 | API Ingestion | Exponential backoff + `Retry-After` | Immediate retry loop | Respects `429` server headers and avoids ban, at the cost of 19s simulated wait. |
| 2 | Deduplication | Sort by `last_updated` desc, keep first | Drop all duplicate keys | Preserves latest subscriber state while removing 20 stale records instead of losing valid users. |
| 3 | Imputation | Group median (`contract` / `plan_id`) | Global mean imputation | Robust to outliers and respects plan/contract structure, requiring valid `plan_id` filtering first. |
| 4 | Warehouse | SQLite with `PRAGMA foreign_keys = ON` | Flat CSV files only | Enforces relational integrity and SQL constraints, requiring strict table load order. |
| 5 | Hypothesis Testing | Welch's t-test + Kruskal-Wallis | Student's t-test only | Handles unequal variances and right-skewed resolution times without normality assumptions. |
| 6 | Sampling | Proportional stratified (`n=200`) | Simple random sampling | Lower variance and closer population mean estimate by guaranteeing every ticket category is represented. |
| 7 | Churn Classifier | Logistic Regression + SMOTE | Gradient Boosting + None | Better recall on minority churners and full coefficient interpretability with minimal overfitting. |
| 8 | Decision Threshold | `0.30` (profit-optimized) | `0.50` (accuracy-default) | Increases false positives slightly (`INR 500` offer cost) to save high-LTV (`INR 4,800`) churners. |
| 9 | Ticket Extraction | Pydantic/Dataclass schema + 3 retries | Single-shot raw LLM JSON | Eliminates downstream type/enum crashes (97.33% valid), trading extra LLM calls on faulty outputs. |
| 10 | Knowledge Retrieval | Bigram TF-IDF + score threshold | `hash_embed` bag-of-words | Captures two-word domain phrases and abstains on unanswerable queries, unlike unigram hashing. |

---

## 4. Decision Memo

**To:** VP, Customer Care & Retention Operations  
**From:** Data Science & AI Engineering Capstone Team  
**Subject:** Deployment Recommendation for Proactive Churn Retention & Care Assistant  

We recommend deploying the **SMOTE-balanced Logistic Regression churn model** at an operating probability threshold of **`0.30`**, paired with our **schema-validated Care Assistant and Priority Queue**. On holdout evaluation, the model achieves **0.8488 ROC-AUC**, and lowering the threshold from `0.50` to `0.30` maximizes net retention benefit (`INR 4,800` saved LTV per true positive versus `INR 500` offer cost). Operationalizing this score alongside LLM-extracted ticket urgency places high-risk, `urgent` subscribers at the top of `outputs/priority_queue.csv`, while bigram TF-IDF retrieval and deterministic input guardrails ensure policy-grounded support responses with 14/14 safety compliance.

**Three Key Operational Risks & Mitigations:**
1. **Offer Cannibalization (False Positives):** Lowering the threshold to `0.30` sends `INR 500` retention offers to some subscribers who would have stayed anyway. *Mitigation:* Cap monthly retention budgets and A/B test offer tiers (`INR 250` vs. `INR 500`) on `Medium` risk (`0.30–0.55`) cohorts.
2. **Data Drift & Usage Lag:** Sudden tariff changes or network outages can shift feature distributions (`oct_to_prev5_ratio`, `support_calls_30d`). *Mitigation:* Monitor monthly calibration drift and retrain the pipeline quarterly on fresh SQLite snapshots.
3. **LLM Extraction & Hallucination Edge Cases:** Even with 3 retries, 2.67% (`8/300`) of malformed tickets fail JSON parsing and default to `normal` urgency. *Mitigation:* Route `valid=False` tickets with keywords like `"port"` or `"cancel"` to a secondary rule-based escalation queue.