# From Data to Loyalty: Predictive Analytics for Customer Retention

**Course:** MIS444 — Predictive Analytics in Business
**Problem type:** Classification (will a customer churn? Yes/No)
**Topic:** Predict behavior to retain customers

## Project Overview
Losing customers is costly, and keeping an existing customer is usually cheaper than winning a new one. This project builds a predictive model that identifies credit card customers who are likely to leave, so the bank can act before they close their accounts.

## Dataset
- **Source:** [Kaggle — Credit Card Customers (BankChurners)](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
- **Size:** 10,127 customers, 20 features (demographics, account history, spending behaviour)
- **Target:** `Attrition_Flag` (Attrited Customer = churn)
- **Class balance:** about 16% churned, 84% stayed

## Workflow
1. **Data collection:** loaded the Kaggle dataset
2. **Preprocessing:** dropped the ID and two leakage columns, handled hidden "Unknown" values, capped outliers (IQR), one-hot encoded categories, stratified 70/30 train/test split, scaled using training data only
3. **EDA:** churn distribution, feature distributions, churned vs existing comparisons, segment churn rates, correlation heatmap
4. **Feature selection:** Pearson correlation, Random Forest importance and a multicollinearity check (17 features kept)
5. **Model building:** Random Forest, Gradient Boosting, HistGradientBoosting, Voting Ensemble
6. **Optimization:** GridSearchCV with 5-fold stratified cross-validation
7. **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, ROC curves, threshold trade-off
8. **Business insights:** key predictors, risk tiers, recommendations, limitations

## Results (test set, optimized models)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 95.79% | 91.86% | 80.94% | 86.06% | 98.68% |
| Gradient Boosting | 96.84% | 93.95% | 85.86% | 89.72% | 99.22% |
| Voting Ensemble | 97.07% | 93.85% | 87.50% | 90.56% | 99.19% |
| **HistGradientBoosting** | **97.07%** | **92.90%** | **88.52%** | **90.66%** | **99.29%** |

5-fold cross-validation accuracy of the optimized models: 96.3% to 97.2%.

### Recall-focused threshold
Because missing a churner is usually costlier than sending an extra retention offer, the decision threshold of the best model was lowered to about 0.015. It was chosen using training data only.

| Setting | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Default threshold (0.50) | 97.07% | 92.90% | 88.52% | 90.66% |
| Recall-focused threshold | 95.92% | 81.82% | 95.90% | 88.30% |

## Key Findings
- **Declining transaction count and amount** are the strongest churn signals.
- **Customers with only 1-2 products** churn the most; those with 4+ products are the most loyal.
- **Frequent contacts with the bank** and **long inactivity** are linked to higher churn.
- **Low revolving balance** means less attachment to the card.
- Demographics (gender, marital status, education) matter very little.

## Business Recommendations
- Score customers monthly and group them into risk tiers.
- Target strong retention offers at the high-risk group instead of everyone.
- Cross-sell products to customers holding only 1-2 products.
- Re-activate customers whose spending or activity is falling.
- Give priority follow-up to customers who contact the bank often.

## Limitations
- Single snapshot from one bank, not a time series
- Accuracy is flattered by the 84% majority class, so Recall and F1 matter most
- The Platinum card group is very small (20 customers)
- The model shows who will churn, not why

## Repository Structure
```
├── Customer_Churn_Prediction_Project.ipynb   # full analysis
├── BankChurners.csv                          # dataset (from Kaggle)
└── README.md
```


## How to Run
1. Download `BankChurners.csv` from the Kaggle link above and place it in the same folder as the notebook.
2. Install the libraries:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

