# Credit Card Fraud Detection

A machine learning project that explores multiple models and class-imbalance strategies to detect fraudulent credit card transactions.

## Dataset

This project uses the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset from Kaggle.

Download `creditcard.csv` and place it in the project root before running the notebook.

## Contents

| File | Description |
|------|-------------|
| `fraud_detection.ipynb` | Main analysis notebook |
| `fraud_detection.md` | Exported notebook in Markdown |
| `fig_*.png` | Generated figures |

## Workflow

1. **Exploratory Data Analysis** — class distribution, amount distribution, correlation heatmap, t-SNE visualization
2. **Preprocessing** — standardize `Time` and `Amount`; stratified train/test split
3. **Class Imbalance Handling** — original, SMOTE oversampling, random undersampling
4. **Model Training** — Logistic Regression, Random Forest, XGBoost, MLP (3 strategies × 4 models = 12 experiments)
5. **Evaluation** — ROC-AUC, PR-AUC, F1, confusion matrix
6. **Threshold Tuning** — maximize F1 on the best model
7. **Clustering Analysis** — K-Means on fraud transactions
8. **SHAP Explainability** — feature importance for the best model

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
shap
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap
```
