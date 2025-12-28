# Model Card — Week 3 (Draft)

## 1) What is the prediction?
- **Target (y):** `is_high_value`
- **Unit of analysis:** one row = one user
- **Decision supported:** Identify high-value customers for targeted marketing and retention programs

## 2) Data contract (inference)
- **ID passthrough columns:** `user_id`
- **Required feature columns (X):** `country`, `n_orders`, `avg_amount`, `total_amount`
- **Forbidden columns:** `is_high_value` (target), `user_id` (ID passthrough)

## 3) Evaluation plan (fill on Day 2–3)
- **Split strategy:** 80/20 train/test split (random_state=42)
- **Primary metric:** Accuracy
- **Secondary metrics:** Precision, Recall, F1-Score

## 4) Dataset Summary
- **Training Data**: Synthetically generated (1000 samples)
- **Target Distribution**: 970 high-value (97%), 30 low-value (3%)
- **Features**: 4 input features (country, n_orders, avg_amount, total_amount)
- **Data Location**: `data/processed/features.csv`
- **Model Type**: Binary Classification
- **Algorithm**: Logistic Regression with StandardScaler

## Model Performance (Day 2–3)
### Training Metrics
- Accuracy: [To be filled]
- Precision: [To be filled]
- Recall: [To be filled]
- F1-Score: [To be filled]

### Test Metrics
- Accuracy: [To be filled]
- Precision: [To be filled]
- Recall: [To be filled]
- F1-Score: [To be filled]

# Make predictions
python src/ML_BASELINE.py predict --input data/processed/features.csv
```

## Changelog
- v0.1.0: Initial baseline model release
