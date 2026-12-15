"""Train, evaluate, rank risk percentiles, and perform error analysis on churn models."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from generate_data import generate_churn_dataset
from preprocess import build_preprocessor, prepare_features

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def get_models() -> dict:
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=250, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        )
    else:
        models["gradient_boosting"] = GradientBoostingClassifier(
            n_estimators=220, max_depth=3, learning_rate=0.06, random_state=42
        )
    return models


def run_pipeline() -> dict:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "customer_churn.parquet"
    reports_dir = root / "reports"
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        generate_churn_dataset().to_parquet(data_path, index=False)

    df = pd.read_parquet(data_path)
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.20, stratify=y, random_state=42
    )

    models = get_models()
    results = {}
    best_name, best_auc, best_pipe, best_probs = None, -1.0, None, None

    plt.figure(figsize=(7, 5))
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.50).astype(int)

        auc = roc_auc_score(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        f1 = f1_score(y_test, preds)
        results[name] = {
            "roc_auc": round(float(auc), 4),
            "pr_auc": round(float(pr_auc), 4),
            "f1_score": round(float(f1), 4),
        }

        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipe = pipe
            best_probs = probs

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Customer Churn Model ROC Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curves.png", dpi=150)
    plt.close()

    # Risk percentile ranking
    scored = df.loc[idx_test, ["customer_id", "contract_type", "tenure_months", "monthly_spend", "churned"]].copy()
    scored["churn_probability"] = np.round(best_probs, 4)
    scored["risk_percentile"] = np.round(scored["churn_probability"].rank(pct=True) * 100, 1)
    scored["risk_tier"] = pd.cut(
        scored["risk_percentile"],
        bins=[0, 50, 80, 95, 100],
        labels=["Low", "Medium", "High", "Critical"],
        include_lowest=True,
    )
    scored.sort_values("churn_probability", ascending=False).to_csv(reports_dir / "risk_percentiles.csv", index=False)

    # Feature importance
    clf = best_pipe.named_steps["classifier"]
    feature_names = best_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
    fi_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    fi_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5))
    top_fi = fi_df.head(10).iloc[::-1]
    plt.barh(top_fi["feature"], top_fi["importance"], color="#2563eb")
    plt.xlabel("Importance")
    plt.title(f"Top 10 Churn Drivers ({best_name})")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance.png", dpi=150)
    plt.close()

    # Segment error analysis
    scored["predicted"] = (scored["churn_probability"] >= 0.50).astype(int)
    scored["error_type"] = np.where(
        (scored["churned"] == 1) & (scored["predicted"] == 0), "False Negative",
        np.where((scored["churned"] == 0) & (scored["predicted"] == 1), "False Positive", "Correct")
    )
    err_summary = scored.groupby(["contract_type", "error_type"]).size().unstack(fill_value=0)
    tier_capture = scored.groupby("risk_tier", observed=False)["churned"].agg(["count", "mean"])

    summary_md = [
        f"# Error Analysis & Retention Targeting Report ({best_name})",
        f"- **Best Model:** `{best_name}` (ROC-AUC = **{best_auc:.4f}**)",
        "",
        "## Churn Capture by Risk Tier",
        tier_capture.to_markdown(),
        "",
        "## Error Breakdown by Contract Type",
        err_summary.to_markdown(),
    ]
    (reports_dir / "error_analysis.md").write_text("\n".join(summary_md), encoding="utf-8")

    payload = {"best_model": best_name, "models": results}
    (reports_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    run_pipeline()
