# Loom Presentation Script (2–3 Minutes)
**Project:** Spotter Freight Rate Prediction Challenge

---

### 1. Introduction (0:00 – 0:25)
Hi, I'm presenting my solution for the Spotter Freight Rate Prediction Challenge. The goal is to predict spot freight `posted_rate` in dollars using shipment attributes, lane geography, and market signals, and to generate predictions for 12,000 validation loads in November–December 2025 as well as 31 daily December chart inputs.

### 2. Dataset Findings & Data-Quality Issues (0:25 – 1:00)
In Phase 1, I inspected all four datasets. `train-test.csv` has 48,000 rows from January to October 2025, and `validation.csv` has 12,000 rows from November to December 2025.
Key findings:
- `distance` is the strongest driver of `posted_rate` (Spearman correlation `+0.976`).
- Equipment type (`Dry Van`, `Flatbed`, `Reefer`) significantly shifts rate per mile.
- Data-quality issues included 292 negative `weight` values in training and 145 in validation, missing values in `weight` and `market_index`, and 8 unseen cities in `validation.csv` that never appear in training.

### 3. Feature Engineering & Preprocessing (1:00 – 1:35)
To prevent target leakage, all preprocessing is fit strictly on training data:
- Negative weights are converted to `NaN` and median-imputed.
- `OrdinalEncoder` maps unseen cities safely to `-1`, while `pickup_lat/lon` and `delivery_lat/lon` preserve spatial signal.
- I engineered `haversine_distance`, `lat_diff`, `lon_diff`, `distance_to_haversine_ratio`, `log_distance`, `weight_per_mile`, `lane`, and cyclical calendar features (`month_sin/cos`, `dow_sin/cos`). `load_id` is excluded.

### 4. Chronological Validation & Model Selection (1:35 – 2:15)
Instead of random K-Fold, I used a strict chronological split: January–August 2025 for training, and September–October 2025 for validation.
I compared `DummyRegressor`, `LinearRegression`, `RandomForest`, `CatBoost`, and `XGBoost` on both original and `log1p`-transformed targets.
`RandomForest` on the original target achieved the best validation RMSE of **639.42**, MAE of **130.67**, R² of **0.8244**, and RMSLE of **0.1638**.

### 5. Final Outputs & Wrap-Up (2:15 – 2:45)
After selecting `RandomForest`, I retrained it on all 48,000 labeled rows to generate `validation_predictions.csv` (12,000 positive, finite predictions) and built a dedicated 6-feature pipeline for `data/december-chart-inputs.csv` (31 daily predictions).
Everything is modularly organized under `src/`, with full diagnostics and the final PDF report in `reports/Spotter_ML_Assessment_Report.pdf`. Thank you!
