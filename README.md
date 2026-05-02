## 📌 Churn Prediction — Summary

### 1) Preprocessing

* **Numerical features**

  * Missing values → `median`
  * Scaling → `StandardScaler`
* **Categorical features**

  * Missing values → `most_frequent`
  * Encoding → `OneHotEncoder(handle_unknown="ignore")`
* Implemented using **`ColumnTransformer + Pipeline`**

---

### 2) Model

* Algorithm: **XGBoost (best performing)**
* Tuned using **GridSearchCV**
* Final parameters:

  * `n_estimators=300`
  * `max_depth=5`
  * `learning_rate=0.1`
  * `subsample=0.8`
  * `colsample_bytree=0.8`
  * `scale_pos_weight≈4.98` (handles class imbalance)

---

### 3) Evaluation

* **ROC-AUC:** ~0.99

* **F1 Score:** ~0.94

* **Confusion Matrix:**

  ```
  [[620   9]
   [  6 120]]
  ```

* Performance on **churn class (1)**:

  * Precision ≈ 0.93
  * Recall ≈ 0.95

---

### 4) Feature Importance

Top features:

* **Tenure** (most important)
* **Complain**
* **Preferred Order Category**
* **Device & Payment preferences**
* **SatisfactionScore / DaySinceLastOrder**

**Interpretation:**

* Lower tenure + complaints → higher churn risk
* Higher tenure → lower churn (customer retention)

---

### ✅ Conclusion

* End-to-end pipeline: preprocessing → model → prediction
* Proper handling of **categorical data, imbalance, and tuning**
* Model is production-ready (saved with `joblib`)
