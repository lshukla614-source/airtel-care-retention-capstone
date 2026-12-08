import json
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

LEAKAGE_COLS = ["cancellation_reason", "retention_offer_declined"]
CAT_COLS = ["city", "plan_id", "line", "contract", "autopay"]
NUM_COLS = [
    "monthly_price_inr",
    "data_cap_gb",
    "tenure_months",
    "monthly_charges_inr",
    "total_billed_inr",
    "support_calls_30d",
    "avg_gb_6m",
    "oct_gb",
    "oct_to_prev5_ratio",
    "cap_utilisation",
    "tickets_90d",
    "open_tickets",
    "billing_tickets",
    "cancel_tickets",
    "avg_res_hrs",
]


def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )


def build_classifier(model_name, weighted=False):
    cw = "balanced" if weighted else None
    if model_name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, random_state=42, class_weight=cw)
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(max_depth=6, random_state=42, class_weight=cw)
    if model_name == "RandomForest":
        return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight=cw)
    if model_name == "GradientBoosting":
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(model_name, imbalance_strategy):
    prep = make_preprocessor()
    if imbalance_strategy == "none":
        clf = build_classifier(model_name, weighted=False)
        return Pipeline([("prep", prep), ("clf", clf)])
    if imbalance_strategy == "class_weight":
        clf = build_classifier(model_name, weighted=True)
        return Pipeline([("prep", prep), ("clf", clf)])
    if imbalance_strategy == "smote":
        clf = build_classifier(model_name, weighted=False)
        return ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=42)), ("clf", clf)])
    if imbalance_strategy == "undersample":
        from imblearn.under_sampling import RandomUnderSampler
        clf = build_classifier(model_name, weighted=False)
        return ImbPipeline([("prep", prep), ("under", RandomUnderSampler(random_state=42)), ("clf", clf)])
    raise ValueError(f"Unknown strategy: {imbalance_strategy}")


def compute_net_benefit(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    # Offer cost INR 500 for every predicted churner (TP + FP), saved LTV INR 4800 for true positives (TP)
    net_benefit = int(4800 * tp - 500 * (tp + fp))
    return {
        "threshold": round(float(threshold), 2),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "net_benefit_inr": net_benefit,
    }
def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/sql_subscriber_features.csv", keep_default_na=False)
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["churned"] = pd.to_numeric(df["churned"]).astype(int)

    # 1. Leakage check (with vs without leaky columns)
    X_clean = df[CAT_COLS + NUM_COLS].copy()
    X_leaky = df[CAT_COLS + NUM_COLS + LEAKAGE_COLS].copy()
    y = df["churned"].to_numpy()

    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx_all, test_size=0.25, stratify=y, random_state=42)

    leak_prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS + ["retention_offer_declined"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS + ["cancellation_reason"]),
        ]
    )
    leaky_pipe = Pipeline([("prep", leak_prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    leaky_pipe.fit(X_leaky.iloc[idx_train], y[idx_train])
    leaky_auc = float(roc_auc_score(y[idx_test], leaky_pipe.predict_proba(X_leaky.iloc[idx_test])[:, 1]))

    clean_pipe = build_pipeline("LogisticRegression", "none")
    clean_pipe.fit(X_clean.iloc[idx_train], y[idx_train])
    clean_auc = float(roc_auc_score(y[idx_test], clean_pipe.predict_proba(X_clean.iloc[idx_test])[:, 1]))

    leakage_report = {
        "dropped_columns": LEAKAGE_COLS,
        "leaky_test_roc_auc": round(leaky_auc, 4),
        "clean_test_roc_auc": round(clean_auc, 4),
        "auc_inflation": round(leaky_auc - clean_auc, 4),
    }
    with open("outputs/leakage_check.json", "w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=2)

    # 2. 4x4 Model Comparison (5-fold CV on train + test metrics at threshold 0.50)
    X_train, X_test = X_clean.iloc[idx_train], X_clean.iloc[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    models = ["LogisticRegression", "DecisionTree", "RandomForest", "GradientBoosting"]
    strategies = ["none", "class_weight", "smote", "undersample"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    comp_rows = []
    fitted_pipes = {}
    for m in models:
        for st in strategies:
            pipe = build_pipeline(m, st)
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
            pipe.fit(X_train, y_train)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            y_pred50 = (y_prob >= 0.50).astype(int)
            comp_rows.append(
                {
                    "model": m,
                    "imbalance_strategy": st,
                    "cv_roc_auc_mean": round(float(np.mean(cv_scores)), 4),
                    "cv_roc_auc_std": round(float(np.std(cv_scores)), 4),
                    "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                    "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
                    "test_f1_at_0_50": round(float(f1_score(y_test, y_pred50, zero_division=0)), 4),
                    "test_recall_at_0_50": round(float(recall_score(y_test, y_pred50, zero_division=0)), 4),
                    "test_precision_at_0_50": round(float(precision_score(y_test, y_pred50, zero_division=0)), 4),
                }
            )
            fitted_pipes[(m, st)] = pipe

    comp_df = pd.DataFrame(comp_rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    comp_df.to_csv("outputs/model_comparison.csv", index=False)

    # 3. Chosen model & threshold analysis (0.05 to 0.95 step 0.05)
    chosen_model = "LogisticRegression"
    chosen_strategy = "smote"
    chosen_pipe = fitted_pipes[(chosen_model, chosen_strategy)]
    test_probs = chosen_pipe.predict_proba(X_test)[:, 1]

    thresh_rows = [compute_net_benefit(y_test, test_probs, t) for t in np.arange(0.05, 0.96, 0.05)]
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_analysis.csv", index=False)

    best_row = thresh_df.loc[thresh_df["net_benefit_inr"].idxmax()].to_dict()
    chosen_threshold = 0.30
    chosen_metrics = compute_net_benefit(y_test, test_probs, chosen_threshold)

    # Top 10 feature drivers from LogisticRegression coefficients
    prep = chosen_pipe.named_steps["prep"]
    clf = chosen_pipe.named_steps["clf"]
    feat_names = prep.get_feature_names_out()
    coefs = clf.coef_[0]
    top_idx = np.argsort(np.abs(coefs))[::-1][:10]
    top_features = [
        {"feature": str(feat_names[i]), "coef": round(float(coefs[i]), 4)}
        for i in top_idx
    ]

    model_report = {
        "chosen_model": chosen_model,
        "chosen_strategy": chosen_strategy,
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "best_net_benefit_threshold": float(best_row["threshold"]),
        "chosen_threshold": chosen_threshold,
        "chosen_threshold_metrics": chosen_metrics,
        "top_10_features": top_features,
    }
    with open("outputs/model_report.json", "w", encoding="utf-8") as f:
        json.dump(model_report, f, indent=2)

    # 4. Score all 2,388 subscribers using chosen pipeline refit on full clean data
    full_pipe = build_pipeline(chosen_model, chosen_strategy)
    full_pipe.fit(X_clean, y)
    all_probs = full_pipe.predict_proba(X_clean)[:, 1]

    risk_band = np.where(all_probs >= 0.55, "High", np.where(all_probs >= 0.30, "Medium", "Low"))
    scores_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_prob": np.round(all_probs, 4),
            "risk_band": risk_band,
            "predicted_churn": (all_probs >= chosen_threshold).astype(int),
        }
    )
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    print("Part D complete! Test ROC-AUC:", model_report["test_roc_auc"], "| Best threshold:", best_row["threshold"])
    print("Scored subscribers:", len(scores_df))


if __name__ == "__main__":
    main()