# Customer Churn Prediction using XGBoost and LightGBM

Predicting which telecom customers are likely to cancel their service, comparing XGBoost and LightGBM against a logistic regression baseline, and using SHAP to explain the predictions.

## Problem

Keeping an existing customer costs less than winning a new one. If a company can tell in advance which customers are likely to leave, it can contact them with an offer before they go. This project builds a model that ranks customers by churn risk and explains what drives it.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data): 7,043 customers, 20 features covering demographics, account details, subscribed services and billing, plus a `Churn` label.

Only 26.5% of customers churned, so the classes are imbalanced. Plain accuracy is misleading here (predicting "no churn" for everyone already gives about 73.5%), so models are compared mainly on AUCPR (area under the precision-recall curve) and churn-class recall.

## Approach

1. **Preprocessing**: convert `TotalCharges` to numeric, drop `customerID`, one-hot encode categorical columns, encode the target as 1/0.
2. **Split**: 80/20 stratified train/test split.
3. **Baseline**: logistic regression with feature scaling.
4. **Models**: XGBoost and LightGBM, using `scale_pos_weight` to handle the imbalance.
5. **Tuning**: `RandomizedSearchCV` with 5-fold stratified cross-validation, optimizing average precision (AUCPR).
6. **Evaluation**: precision, recall, AUCPR and confusion matrices on the held-out test set.
7. **Explainability**: SHAP summary plot and a per-customer explanation.
8. **Targeting analysis**: customers ranked by predicted risk, showing how many churners are reached by contacting only the top slice.

## Results

Test set: 1,409 customers (374 churners).

| Model | Accuracy | Churn precision | Churn recall | AUCPR |
|---|---|---|---|---|
| Logistic Regression | 0.81 | 0.66 | 0.57 | 0.632 |
| XGBoost (tuned) | 0.75 | 0.52 | 0.79 | 0.658 |
| LightGBM (tuned) | 0.74 | 0.50 | 0.80 | 0.659 |

- The tuned boosted models catch about 80% of churners, compared with 57% for the baseline.
- Accuracy is lower than the baseline because the models are weighted toward finding churners, which means more false alarms. For churn this is usually the better trade, since a missed churner costs more than an unnecessary offer.
- XGBoost and LightGBM perform almost identically. The AUCPR gap (0.001) is well within the noise of a single train/test split.
- Both boosted models beat logistic regression only modestly. In this dataset most of the signal comes from a few simple features such as contract type and tenure. For example, month-to-month customers churn at about 43%, compared with about 3% for two-year contracts.

### Targeting the highest-risk customers (XGBoost)

| Contact top | Customers | Churners caught | Hit rate |
|---|---|---|---|
| 10% | 140 | 106 (28%) | 76% |
| 20% | 281 | 185 (49%) | 66% |
| 30% | 422 | 247 (66%) | 59% |
| 40% | 563 | 292 (78%) | 52% |
| 50% | 704 | 330 (88%) | 47% |

Contacting a random 30% of customers would reach about 26% churners. Contacting the 30% the model ranks highest reaches 59%.

## Limitations

- SHAP shows what the model relies on, which is correlation, not proven cause and effect.
- Results come from a single train/test split, so small differences between models should not be over-interpreted.
- The dataset comes with a ready-made churn label. In real settings, churn often has to be defined from activity logs.

## Project structure

```
churn-prediction/
├── churn_prediction.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## Run it

```bash
git clone https://github.com/<your-username>/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```

The full tuning step takes a few minutes. It also runs in Google Colab (run `!pip install shap` first and upload the CSV).

## Tech stack

Python, pandas, scikit-learn, XGBoost, LightGBM, SHAP, matplotlib, seaborn.
