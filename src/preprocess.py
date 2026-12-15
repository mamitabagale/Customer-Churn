"""Feature engineering and preprocessing pipeline for Parquet churn datasets."""

from typing import Tuple, List
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "tenure_months",
    "monthly_spend",
    "total_spend",
    "tx_count_90d",
    "days_since_last_login",
    "support_tickets_90d",
    "late_payments_12m",
    "usage_trend_pct",
    "autopay_enabled",
    "spend_per_tx",
    "ticket_intensity",
]

CATEGORICAL_FEATURES: List[str] = ["contract_type"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create behavioral ratio features from raw transactional columns."""
    out = df.copy()
    out["spend_per_tx"] = out["monthly_spend"] / (out["tx_count_90d"] + 1.0)
    out["ticket_intensity"] = out["support_tickets_90d"] / (out["tenure_months"] + 1.0)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Construct a scikit-learn ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Engineer features and separate feature matrix X and target vector y."""
    engineered = engineer_features(df)
    X = engineered[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = engineered["churned"].astype(int)
    return X, y
