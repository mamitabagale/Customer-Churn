# Error Analysis & Retention Targeting Report (logistic_regression)
- **Best Model:** `logistic_regression` (ROC-AUC = **0.8263**)

## Churn Capture by Risk Tier
| risk_tier   |   count |      mean |
|:------------|--------:|----------:|
| Low         |    1001 | 0.0689311 |
| Medium      |     600 | 0.283333  |
| High        |     300 | 0.53      |
| Critical    |      99 | 0.868687  |

## Error Breakdown by Contract Type
| contract_type   |   Correct |   False Negative |   False Positive |
|:----------------|----------:|-----------------:|-----------------:|
| Month-to-Month  |       649 |               44 |              330 |
| One Year        |       490 |               44 |               65 |
| Two Year        |       338 |               20 |               20 |