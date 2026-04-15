```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", palette="muted")

df = pd.read_csv("creditcard.csv")
print(f"Shape: {df.shape}")
print(f"\nClass distribution:\n{df['Class'].value_counts()}")
print(f"\nFraud ratio: {df['Class'].mean():.4%}")
df.describe()
```


```python
from sklearn.preprocessing import StandardScaler

# Time and Amount are raw features that need standardization (V1-V28 are already PCA-transformed)
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled'] = scaler.fit_transform(df[['Time']])

# Drop the original Time and Amount columns
df.drop(['Time', 'Amount'], axis=1, inplace=True)

print("Preprocessing done.")
df.head()
```

    Preprocessing done.





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>V1</th>
      <th>V2</th>
      <th>V3</th>
      <th>V4</th>
      <th>V5</th>
      <th>V6</th>
      <th>V7</th>
      <th>V8</th>
      <th>V9</th>
      <th>V10</th>
      <th>...</th>
      <th>V22</th>
      <th>V23</th>
      <th>V24</th>
      <th>V25</th>
      <th>V26</th>
      <th>V27</th>
      <th>V28</th>
      <th>Class</th>
      <th>Amount_scaled</th>
      <th>Time_scaled</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-1.359807</td>
      <td>-0.072781</td>
      <td>2.536347</td>
      <td>1.378155</td>
      <td>-0.338321</td>
      <td>0.462388</td>
      <td>0.239599</td>
      <td>0.098698</td>
      <td>0.363787</td>
      <td>0.090794</td>
      <td>...</td>
      <td>0.277838</td>
      <td>-0.110474</td>
      <td>0.066928</td>
      <td>0.128539</td>
      <td>-0.189115</td>
      <td>0.133558</td>
      <td>-0.021053</td>
      <td>0</td>
      <td>0.244964</td>
      <td>-1.996583</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.191857</td>
      <td>0.266151</td>
      <td>0.166480</td>
      <td>0.448154</td>
      <td>0.060018</td>
      <td>-0.082361</td>
      <td>-0.078803</td>
      <td>0.085102</td>
      <td>-0.255425</td>
      <td>-0.166974</td>
      <td>...</td>
      <td>-0.638672</td>
      <td>0.101288</td>
      <td>-0.339846</td>
      <td>0.167170</td>
      <td>0.125895</td>
      <td>-0.008983</td>
      <td>0.014724</td>
      <td>0</td>
      <td>-0.342475</td>
      <td>-1.996583</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-1.358354</td>
      <td>-1.340163</td>
      <td>1.773209</td>
      <td>0.379780</td>
      <td>-0.503198</td>
      <td>1.800499</td>
      <td>0.791461</td>
      <td>0.247676</td>
      <td>-1.514654</td>
      <td>0.207643</td>
      <td>...</td>
      <td>0.771679</td>
      <td>0.909412</td>
      <td>-0.689281</td>
      <td>-0.327642</td>
      <td>-0.139097</td>
      <td>-0.055353</td>
      <td>-0.059752</td>
      <td>0</td>
      <td>1.160686</td>
      <td>-1.996562</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-0.966272</td>
      <td>-0.185226</td>
      <td>1.792993</td>
      <td>-0.863291</td>
      <td>-0.010309</td>
      <td>1.247203</td>
      <td>0.237609</td>
      <td>0.377436</td>
      <td>-1.387024</td>
      <td>-0.054952</td>
      <td>...</td>
      <td>0.005274</td>
      <td>-0.190321</td>
      <td>-1.175575</td>
      <td>0.647376</td>
      <td>-0.221929</td>
      <td>0.062723</td>
      <td>0.061458</td>
      <td>0</td>
      <td>0.140534</td>
      <td>-1.996562</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-1.158233</td>
      <td>0.877737</td>
      <td>1.548718</td>
      <td>0.403034</td>
      <td>-0.407193</td>
      <td>0.095921</td>
      <td>0.592941</td>
      <td>-0.270533</td>
      <td>0.817739</td>
      <td>0.753074</td>
      <td>...</td>
      <td>0.798278</td>
      <td>-0.137458</td>
      <td>0.141267</td>
      <td>-0.206010</td>
      <td>0.502292</td>
      <td>0.219422</td>
      <td>0.215153</td>
      <td>0</td>
      <td>-0.073403</td>
      <td>-1.996541</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 31 columns</p>
</div>




```python
from sklearn.model_selection import train_test_split

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train fraud ratio: {y_train.mean():.4%}")
print(f"Test fraud ratio:  {y_test.mean():.4%}")
```

    Train: (227845, 30), Test: (56962, 30)
    Train fraud ratio: 0.1729%
    Test fraud ratio:  0.1720%



```python
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(x='Class', data=df, ax=ax)
ax.set_xticklabels(['Legitimate', 'Fraud'])
ax.set_title('Class Distribution')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height()):,}', 
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom')
plt.tight_layout()
plt.savefig('fig_class_distribution.png', dpi=150)
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_3_0.png)
    



```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, cls in enumerate([0, 1]):
    subset = df[df['Class'] == cls]['Amount_scaled']
    axes[i].hist(subset, bins=50, edgecolor='black', alpha=0.7)
    axes[i].set_title(f'{"Legitimate" if cls == 0 else "Fraud"} - Amount Distribution')
    axes[i].set_xlabel('Amount (scaled)')
plt.tight_layout()
plt.savefig('fig_amount_distribution.png', dpi=150)
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_4_0.png)
    



```python
# Select the top 10 features most correlated with Class
corr = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
top_features = corr.head(10).index.tolist() + ['Class']

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(df[top_features].corr(), annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, ax=ax)
ax.set_title('Correlation Heatmap (Top 10 Features)')
plt.tight_layout()
plt.savefig('fig_correlation_heatmap.png', dpi=150)
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_5_0.png)
    



```python
from sklearn.manifold import TSNE

# Sample a subset to keep runtime manageable
sample = df.sample(n=5000, random_state=42)
X_sample = sample.drop('Class', axis=1)
y_sample = sample['Class']

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_2d = tsne.fit_transform(X_sample)

fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_sample, cmap='coolwarm', 
                     alpha=0.6, s=10)
ax.legend(*scatter.legend_elements(), labels=['Legitimate', 'Fraud'])
ax.set_title('t-SNE Visualization')
plt.tight_layout()
plt.savefig('fig_tsne.png', dpi=150)
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_6_0.png)
    



```python
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# Three sampling strategies
strategies = {}

# 1. No resampling (original class distribution)
strategies['Original'] = (X_train, y_train)

# 2. SMOTE oversampling
smote = SMOTE(random_state=42)
X_sm, y_sm = smote.fit_resample(X_train, y_train)
strategies['SMOTE'] = (X_sm, y_sm)

# 3. Random Undersampling
rus = RandomUnderSampler(random_state=42)
X_rus, y_rus = rus.fit_resample(X_train, y_train)
strategies['Undersampling'] = (X_rus, y_rus)

for name, (X, y) in strategies.items():
    print(f"{name:15s} → Total: {len(y):>7,}  |  Fraud: {y.sum():>6,}  |  Ratio: {y.mean():.2%}")
```

    Original        → Total: 227,845  |  Fraud:    394  |  Ratio: 0.17%
    SMOTE           → Total: 454,902  |  Fraud: 227,451  |  Ratio: 50.00%
    Undersampling   → Total:     788  |  Fraud:    394  |  Ratio: 50.00%



```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, f1_score
)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', verbosity=0),
    'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
}

def evaluate(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    return {
        'f1': f1_score(y_te, y_pred),
        'roc_auc': roc_auc_score(y_te, y_prob),
        'pr_auc': average_precision_score(y_te, y_prob),
        'y_pred': y_pred,
        'y_prob': y_prob,
    }
```


```python
from copy import deepcopy

results = {}

for strat_name, (X_tr, y_tr) in strategies.items():
    for model_name, model in models.items():
        key = f"{model_name} + {strat_name}"
        print(f"Training: {key} ...")
        m = deepcopy(model)
        res = evaluate(m, X_tr, y_tr, X_test, y_test)
        results[key] = res
        # Store the trained model for SHAP analysis
        results[key]['model'] = m

print("\nAll 12 experiments done.")
```

    Training: Logistic Regression + Original ...
    Training: Random Forest + Original ...
    Training: XGBoost + Original ...
    Training: MLP + Original ...
    Training: Logistic Regression + SMOTE ...
    Training: Random Forest + SMOTE ...
    Training: XGBoost + SMOTE ...
    Training: MLP + SMOTE ...
    Training: Logistic Regression + Undersampling ...
    Training: Random Forest + Undersampling ...
    Training: XGBoost + Undersampling ...
    Training: MLP + Undersampling ...
    
    All 12 experiments done.



```python
summary = pd.DataFrame({
    k: {'F1': v['f1'], 'ROC-AUC': v['roc_auc'], 'PR-AUC': v['pr_auc']}
    for k, v in results.items()
}).T.sort_values('PR-AUC', ascending=False)

summary.style.format('{:.4f}').background_gradient(cmap='YlGn', axis=0)
```




<style type="text/css">
#T_b4416_row0_col0 {
  background-color: #005c32;
  color: #f1f1f1;
}
#T_b4416_row0_col1 {
  background-color: #005d33;
  color: #f1f1f1;
}
#T_b4416_row0_col2, #T_b4416_row2_col0, #T_b4416_row10_col1 {
  background-color: #004529;
  color: #f1f1f1;
}
#T_b4416_row1_col0, #T_b4416_row3_col2 {
  background-color: #005530;
  color: #f1f1f1;
}
#T_b4416_row1_col1 {
  background-color: #349a52;
  color: #f1f1f1;
}
#T_b4416_row1_col2 {
  background-color: #004a2b;
  color: #f1f1f1;
}
#T_b4416_row2_col1 {
  background-color: #c3e698;
  color: #000000;
}
#T_b4416_row2_col2 {
  background-color: #004f2d;
  color: #f1f1f1;
}
#T_b4416_row3_col0 {
  background-color: #006234;
  color: #f1f1f1;
}
#T_b4416_row3_col1 {
  background-color: #12763d;
  color: #f1f1f1;
}
#T_b4416_row4_col0 {
  background-color: #006837;
  color: #f1f1f1;
}
#T_b4416_row4_col1, #T_b4416_row9_col2 {
  background-color: #58b669;
  color: #f1f1f1;
}
#T_b4416_row4_col2 {
  background-color: #066d39;
  color: #f1f1f1;
}
#T_b4416_row5_col0 {
  background-color: #00522e;
  color: #f1f1f1;
}
#T_b4416_row5_col1, #T_b4416_row10_col0, #T_b4416_row11_col2 {
  background-color: #ffffe5;
  color: #000000;
}
#T_b4416_row5_col2 {
  background-color: #0c723b;
  color: #f1f1f1;
}
#T_b4416_row6_col0 {
  background-color: #0e743c;
  color: #f1f1f1;
}
#T_b4416_row6_col1 {
  background-color: #9cd687;
  color: #000000;
}
#T_b4416_row6_col2 {
  background-color: #2c8f4b;
  color: #f1f1f1;
}
#T_b4416_row7_col0 {
  background-color: #fbfed0;
  color: #000000;
}
#T_b4416_row7_col1 {
  background-color: #2f934d;
  color: #f1f1f1;
}
#T_b4416_row7_col2 {
  background-color: #359c53;
  color: #f1f1f1;
}
#T_b4416_row8_col0 {
  background-color: #fdfedd;
  color: #000000;
}
#T_b4416_row8_col1 {
  background-color: #006435;
  color: #f1f1f1;
}
#T_b4416_row8_col2 {
  background-color: #42ab5d;
  color: #f1f1f1;
}
#T_b4416_row9_col0 {
  background-color: #feffdf;
  color: #000000;
}
#T_b4416_row9_col1 {
  background-color: #0a703a;
  color: #f1f1f1;
}
#T_b4416_row10_col2 {
  background-color: #6bc072;
  color: #000000;
}
#T_b4416_row11_col0 {
  background-color: #ffffe4;
  color: #000000;
}
#T_b4416_row11_col1 {
  background-color: #228343;
  color: #f1f1f1;
}
</style>
<table id="T_b4416">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_b4416_level0_col0" class="col_heading level0 col0" >F1</th>
      <th id="T_b4416_level0_col1" class="col_heading level0 col1" >ROC-AUC</th>
      <th id="T_b4416_level0_col2" class="col_heading level0 col2" >PR-AUC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_b4416_level0_row0" class="row_heading level0 row0" >XGBoost + SMOTE</th>
      <td id="T_b4416_row0_col0" class="data row0 col0" >0.8018</td>
      <td id="T_b4416_row0_col1" class="data row0 col1" >0.9792</td>
      <td id="T_b4416_row0_col2" class="data row0 col2" >0.8774</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row1" class="row_heading level0 row1" >Random Forest + SMOTE</th>
      <td id="T_b4416_row1_col0" class="data row1 col0" >0.8205</td>
      <td id="T_b4416_row1_col1" class="data row1 col1" >0.9688</td>
      <td id="T_b4416_row1_col2" class="data row1 col2" >0.8678</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row2" class="row_heading level0 row2" >Random Forest + Original</th>
      <td id="T_b4416_row2_col0" class="data row2 col0" >0.8681</td>
      <td id="T_b4416_row2_col1" class="data row2 col1" >0.9528</td>
      <td id="T_b4416_row2_col2" class="data row2 col2" >0.8608</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row3" class="row_heading level0 row3" >MLP + Original</th>
      <td id="T_b4416_row3_col0" class="data row3 col0" >0.7847</td>
      <td id="T_b4416_row3_col1" class="data row3 col1" >0.9747</td>
      <td id="T_b4416_row3_col2" class="data row3 col2" >0.8484</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row4" class="row_heading level0 row4" >MLP + SMOTE</th>
      <td id="T_b4416_row4_col0" class="data row4 col0" >0.7670</td>
      <td id="T_b4416_row4_col1" class="data row4 col1" >0.9641</td>
      <td id="T_b4416_row4_col2" class="data row4 col2" >0.8082</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row5" class="row_heading level0 row5" >XGBoost + Original</th>
      <td id="T_b4416_row5_col0" class="data row5 col0" >0.8298</td>
      <td id="T_b4416_row5_col1" class="data row5 col1" >0.9390</td>
      <td id="T_b4416_row5_col2" class="data row5 col2" >0.7973</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row6" class="row_heading level0 row6" >Logistic Regression + Original</th>
      <td id="T_b4416_row6_col0" class="data row6 col0" >0.7241</td>
      <td id="T_b4416_row6_col1" class="data row6 col1" >0.9573</td>
      <td id="T_b4416_row6_col2" class="data row6 col2" >0.7439</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row7" class="row_heading level0 row7" >Logistic Regression + SMOTE</th>
      <td id="T_b4416_row7_col0" class="data row7 col0" >0.1094</td>
      <td id="T_b4416_row7_col1" class="data row7 col1" >0.9698</td>
      <td id="T_b4416_row7_col2" class="data row7 col2" >0.7249</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row8" class="row_heading level0 row8" >Random Forest + Undersampling</th>
      <td id="T_b4416_row8_col0" class="data row8 col0" >0.0806</td>
      <td id="T_b4416_row8_col1" class="data row8 col1" >0.9782</td>
      <td id="T_b4416_row8_col2" class="data row8 col2" >0.7010</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row9" class="row_heading level0 row9" >Logistic Regression + Undersampling</th>
      <td id="T_b4416_row9_col0" class="data row9 col0" >0.0738</td>
      <td id="T_b4416_row9_col1" class="data row9 col1" >0.9760</td>
      <td id="T_b4416_row9_col2" class="data row9 col2" >0.6778</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row10" class="row_heading level0 row10" >MLP + Undersampling</th>
      <td id="T_b4416_row10_col0" class="data row10 col0" >0.0606</td>
      <td id="T_b4416_row10_col1" class="data row10 col1" >0.9831</td>
      <td id="T_b4416_row10_col2" class="data row10 col2" >0.6580</td>
    </tr>
    <tr>
      <th id="T_b4416_level0_row11" class="row_heading level0 row11" >XGBoost + Undersampling</th>
      <td id="T_b4416_row11_col0" class="data row11 col0" >0.0648</td>
      <td id="T_b4416_row11_col1" class="data row11 col1" >0.9721</td>
      <td id="T_b4416_row11_col2" class="data row11 col2" >0.4099</td>
    </tr>
  </tbody>
</table>





```python
fig, ax = plt.subplots(figsize=(8, 6))
for model_name in models:
    key = f"{model_name} + SMOTE"
    fpr, tpr, _ = roc_curve(y_test, results[key]['y_prob'])
    ax.plot(fpr, tpr, label=f"{model_name} (AUC={results[key]['roc_auc']:.4f})")
ax.plot([0,1], [0,1], 'k--', alpha=0.3)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Comparison (SMOTE)')
ax.legend()
plt.tight_layout()
plt.savefig('fig_roc_curve.png', dpi=150)
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_11_0.png)
    



```python
fig, ax = plt.subplots(figsize=(8, 6))
for model_name in models:
    key = f"{model_name} + SMOTE"
    prec, rec, _ = precision_recall_curve(y_test, results[key]['y_prob'])
    ax.plot(rec, prec, label=f"{model_name} (PR-AUC={results[key]['pr_auc']:.4f})")
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curve Comparison (SMOTE)')
ax.legend()
plt.tight_layout()
plt.savefig('fig_pr_curve.png', dpi=150)
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_12_0.png)
    



```python
# Select the combination with the highest PR-AUC
best_key = summary.index[0]
print(f"Best: {best_key}")

cm = confusion_matrix(y_test, results[best_key]['y_pred'])
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Legitimate', 'Fraud'],
            yticklabels=['Legitimate', 'Fraud'])
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix — {best_key}')
plt.tight_layout()
plt.savefig('fig_confusion_matrix.png', dpi=150)
plt.show()
```

    Best: XGBoost + SMOTE



    
![png](fraud_detection_files/fraud_detection_13_1.png)
    



```python
import shap

# Select the combination with the highest PR-AUC
best_key = summary.index[0]
best_model = results[best_key]['model']
print(f"Best model: {best_key}")

# Use a subset of the test set (SHAP computation is slow)
X_explain = X_test.sample(n=500, random_state=42)

# Create SHAP explainer
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_explain)

# For binary classification, shap_values is a list; take the fraud class (index 1)
if isinstance(shap_values, list):
    sv = shap_values[1]
else:
    sv = shap_values
```

    Best model: XGBoost + SMOTE



```python
plt.figure(figsize=(10, 8))
shap.summary_plot(sv, X_explain, show=False)
plt.title('SHAP Feature Importance')
plt.tight_layout()
plt.savefig('fig_shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](fraud_detection_files/fraud_detection_15_0.png)
    



```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Use only fraud samples
fraud_df = df[df['Class'] == 1].drop('Class', axis=1)
print(f"Total fraud samples: {len(fraud_df)}")

# Reduce to 2D with PCA for visualization
pca = PCA(n_components=2, random_state=42)
fraud_2d = pca.fit_transform(fraud_df)

# Elbow method to choose K
inertias = []
sil_scores = []
K_range = range(2, 8)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(fraud_df)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(fraud_df, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(K_range, inertias, 'o-')
axes[0].set_title('Elbow Method')
axes[0].set_xlabel('K')
axes[0].set_ylabel('Inertia')

axes[1].plot(K_range, sil_scores, 'o-', color='orange')
axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('K')
axes[1].set_ylabel('Score')

plt.tight_layout()
plt.savefig('fig_kmeans_elbow.png', dpi=150)
plt.show()
```

    Total fraud samples: 492



    
![png](fraud_detection_files/fraud_detection_16_1.png)
    



```python
best_k = 3  # Adjust based on the elbow plot

km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = km_best.fit_predict(fraud_df)

fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(fraud_2d[:, 0], fraud_2d[:, 1], 
                     c=cluster_labels, cmap='tab10', alpha=0.7, s=30)
ax.set_title(f'K-means Clustering of Fraud Transactions (K={best_k})')
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
plt.colorbar(scatter, ax=ax, label='Cluster')
plt.tight_layout()
plt.savefig('fig_fraud_clusters.png', dpi=150)
plt.show()

# Compare mean feature values across clusters
fraud_df_copy = fraud_df.copy()
fraud_df_copy['Cluster'] = cluster_labels
print(fraud_df_copy.groupby('Cluster').mean().T)
```


    
![png](fraud_detection_files/fraud_detection_17_0.png)
    


    Cluster                0         1          2
    V1             -5.701486 -1.287239 -18.484436
    V2              4.974258  1.459819  11.037439
    V3             -8.470058 -3.206674 -21.498435
    V4              5.968016  3.162304   8.464093
    V5             -4.635278 -0.208812 -13.733672
    V6             -1.657237 -1.003056  -2.731111
    V7             -8.392989 -1.512783 -19.046824
    V8              0.564507 -0.152192   3.698417
    V9             -3.813172 -1.325162  -6.245434
    V10            -8.402122 -2.904956 -13.755404
    V11             6.114107  2.487978   6.165821
    V12           -10.486388 -3.666479 -11.425975
    V13             0.087011 -0.288067   0.382186
    V14           -10.875287 -5.230041  -8.925957
    V15             0.106605 -0.025453  -0.668361
    V16            -8.176916 -1.790663  -8.525960
    V17           -13.517284 -2.403621 -15.296621
    V18            -4.913316 -0.472393  -6.101302
    V19             1.816900  0.142326   1.384851
    V20             0.242582  0.208151   1.265550
    V21             2.902287  0.445264  -1.246719
    V22            -0.354615  0.010620   0.554066
    V23             0.102358 -0.105638   0.038345
    V24            -0.176256 -0.142002   0.155304
    V25            -0.015967  0.026229   0.188920
    V26             0.148020  0.051023  -0.082950
    V27             0.810317  0.201751  -0.875367
    V28             0.328237  0.116243  -0.459245
    Amount_scaled   0.045630  0.219541  -0.099903
    Time_scaled    -0.733503 -0.026267  -0.838127



```python
from sklearn.metrics import f1_score
import numpy as np

y_prob = results['XGBoost + SMOTE']['y_prob']
thresholds = np.arange(0.1, 0.9, 0.01)

f1s, precs, recs = [], [], []
for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    from sklearn.metrics import precision_score, recall_score
    f1s.append(f1_score(y_test, y_pred_t))
    precs.append(precision_score(y_test, y_pred_t, zero_division=0))
    recs.append(recall_score(y_test, y_pred_t))

best_t = thresholds[np.argmax(f1s)]
print(f"Best threshold: {best_t:.2f}, F1: {max(f1s):.4f}")

plt.figure(figsize=(10, 5))
plt.plot(thresholds, f1s, label='F1')
plt.plot(thresholds, precs, label='Precision')
plt.plot(thresholds, recs, label='Recall')
plt.axvline(best_t, color='red', linestyle='--', label=f'Best threshold={best_t:.2f}')
plt.xlabel('Threshold')
plt.title('Threshold Optimization — XGBoost + SMOTE')
plt.legend()
plt.tight_layout()
plt.savefig('fig_threshold.png', dpi=150)
plt.show()
```

    Best threshold: 0.86, F1: 0.8513



    
![png](fraud_detection_files/fraud_detection_18_1.png)
    



```python
from imblearn.over_sampling import SMOTE

ratios = [0.1, 0.3, 0.5, 0.7, 1.0]
ratio_results = {}

for r in ratios:
    sm = SMOTE(sampling_strategy=r, random_state=42)
    X_r, y_r = sm.fit_resample(X_train, y_train)
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', verbosity=0)
    res = evaluate(m, X_r, y_r, X_test, y_test)
    ratio_results[r] = res
    print(f"ratio={r:.1f} | PR-AUC={res['pr_auc']:.4f} | F1={res['f1']:.4f}")
```

    ratio=0.1 | PR-AUC=0.8747 | F1=0.8293
    ratio=0.3 | PR-AUC=0.8681 | F1=0.8195
    ratio=0.5 | PR-AUC=0.8587 | F1=0.8155
    ratio=0.7 | PR-AUC=0.8490 | F1=0.7788
    ratio=1.0 | PR-AUC=0.8774 | F1=0.8018



```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=2.5, min_samples=5)
db_labels = dbscan.fit_predict(fraud_df)

n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
n_noise = list(db_labels).count(-1)
print(f"DBSCAN: {n_clusters} clusters, {n_noise} noise points")

# Visualize comparison: K-Means vs DBSCAN
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(fraud_2d[:, 0], fraud_2d[:, 1], c=cluster_labels, cmap='tab10', s=20, alpha=0.7)
axes[0].set_title(f'K-means (K={best_k})')
axes[1].scatter(fraud_2d[:, 0], fraud_2d[:, 1], c=db_labels, cmap='tab10', s=20, alpha=0.7)
axes[1].set_title('DBSCAN')
for ax in axes:
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
plt.tight_layout()
plt.savefig('fig_clustering_comparison.png', dpi=150)
plt.show()
```

    DBSCAN: 6 clusters, 448 noise points



    
![png](fraud_detection_files/fraud_detection_20_1.png)
    



```python

```
