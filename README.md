# Customer Churn & Behavioral Predictive Modeling Pipeline

A modular Python machine learning pipeline for preprocessing behavioral and transactional Parquet datasets, training binary classification models (`Scikit-learn` / `XGBoost`), ranking customer churn risk percentiles, and performing segment-level error analysis.

## Pipeline Architecture

```
data/customer_churn.parquet
        │
        ▼
src/preprocess.py  ──▶ Behavioral feature engineering (spend_per_tx, ticket_intensity)
        │              + ColumnTransformer (StandardScaler, OneHotEncoder)
        ▼
src/train.py       ──▶ Stratified 80/20 split, Logistic Regression / Random Forest / XGBoost
        │
        ├──▶ reports/metrics.json           (ROC-AUC, PR-AUC, F1)
        ├──▶ reports/risk_percentiles.csv   (Customer-level risk tiers: Low/Medium/High/Critical)
        ├──▶ reports/error_analysis.md      (False positive/negative breakdown by contract type)
        └──▶ reports/figures/               (ROC curves & top feature importance plots)
```

## Quick Start

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
pytest
```

## Outputs & Retention Strategy
- **Risk Percentiles (`reports/risk_percentiles.csv`):** Ranks every customer from 0–100 to prioritize outreach for the top 5% (`Critical`) and top 20% (`High`) tiers.
- **Feature Importance & Error Analysis:** Evaluates contract type, login recency, support ticket intensity, and usage trends to guide targeted retention incentives.
