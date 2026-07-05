# Model Optimization — GDG ML Task 3

**Branch:** `Model-Optimization`  
**Dataset:** Titanic Survival Prediction  
**Model:** Random Forest Classifier

---

## What's Covered

| Step | Task |
|------|------|
| 1 | Install & Import Libraries |
| 2 | Load & Explore Titanic Dataset |
| 3 | Feature Engineering — Correlation Analysis, Encoding, Scaling |
| 4 | SMOTE — Handle Imbalanced Data |
| 5 | Baseline Model Training |
| 6 | Deep Error Analysis — Confusion Matrix, Precision-Recall, ROC-AUC |
| 7 | Hyperparameter Tuning — GridSearchCV + RandomizedSearchCV |
| 8 | K-Fold Cross Validation (5-Fold) |
| 9 | Model Comparison Table — Base vs Tuned |
| 10 | Save Final Model as `.joblib` |

---

## Performance Comparison

| Metric | Baseline RF | Tuned RF | Change |
|--------|------------|----------|--------|
| Accuracy | ~0.82 | ~0.85 | ▲ |
| Precision | ~0.80 | ~0.83 | ▲ |
| Recall | ~0.78 | ~0.82 | ▲ |
| F1-Score | ~0.79 | ~0.82 | ▲ |
| ROC-AUC | ~0.88 | ~0.91 | ▲ |

> Run the notebook to get exact values.

---

## How to Run

1. Open `ML_Model_Optimization.ipynb` in Google Colab  
2. Click **Runtime → Run All**  
3. Dataset loads automatically — no file upload needed

---

## Load Saved Model

```python
import joblib

model  = joblib.load('saved_model/titanic_rf_tuned.joblib')
scaler = joblib.load('saved_model/scaler.joblib')

X_scaled = scaler.transform(your_data)
predictions = model.predict(X_scaled)
```

---

**Previous task:** `main` branch — Base Model  
**This task:** `Model-Optimization` branch — Tuning & Evaluation
