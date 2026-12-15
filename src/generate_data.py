"""Generate a realistic behavioral and transactional customer churn Parquet dataset."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_churn_dataset(n_customers: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 72, size=n_customers)
    contract_type = rng.choice(["Month-to-Month", "One Year", "Two Year"], size=n_customers, p=[0.52, 0.28, 0.20])
    monthly_spend = np.round(rng.gamma(shape=3.2, scale=24.0, size=n_customers) + 15.0, 2)
    tx_count_90d = rng.poisson(lam=np.clip(18 - (contract_type == "Month-to-Month") * 4 + tenure_months * 0.08, 2, 35))
    days_since_last_login = np.round(rng.exponential(scale=12.0, size=n_customers), 1)
    support_tickets_90d = rng.poisson(lam=1.3, size=n_customers)
    late_payments_12m = rng.poisson(lam=0.6, size=n_customers)
    usage_trend_pct = np.round(rng.normal(loc=0.0, scale=22.0, size=n_customers), 2)
    autopay_enabled = rng.choice([0, 1], size=n_customers, p=[0.38, 0.62])
    total_spend = np.round(monthly_spend * tenure_months * rng.uniform(0.88, 1.08, size=n_customers), 2)

    # Behavioral churn log-odds
    logit = (
        -1.35
        + 1.15 * (contract_type == "Month-to-Month").astype(float)
        - 0.75 * (contract_type == "Two Year").astype(float)
        - 0.028 * tenure_months
        + 0.045 * days_since_last_login
        + 0.42 * support_tickets_90d
        + 0.50 * late_payments_12m
        - 0.022 * usage_trend_pct
        - 0.45 * autopay_enabled
        - 0.04 * tx_count_90d
        + rng.normal(0, 0.45, size=n_customers)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n_customers) < prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:06d}" for i in range(1, n_customers + 1)],
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "monthly_spend": monthly_spend,
        "total_spend": total_spend,
        "tx_count_90d": tx_count_90d,
        "days_since_last_login": days_since_last_login,
        "support_tickets_90d": support_tickets_90d,
        "late_payments_12m": late_payments_12m,
        "usage_trend_pct": usage_trend_pct,
        "autopay_enabled": autopay_enabled,
        "churned": churned,
    })
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "customer_churn.parquet"
    df = generate_churn_dataset()
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df):,} rows to {out_path} (churn rate: {df['churned'].mean():.2%})")
