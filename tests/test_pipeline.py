"""Unit tests for the customer churn preprocessing and training pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate_data import generate_churn_dataset
from preprocess import prepare_features
from train import run_pipeline


def test_feature_engineering_shape():
    df = generate_churn_dataset(n_customers=500, seed=7)
    X, y = prepare_features(df)
    assert len(X) == 500
    assert len(y) == 500
    assert "spend_per_tx" in X.columns
    assert "ticket_intensity" in X.columns


def test_pipeline_roc_auc_threshold():
    metrics = run_pipeline()
    best_model = metrics["best_model"]
    assert metrics["models"][best_model]["roc_auc"] >= 0.80
