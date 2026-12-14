# Spotter Freight Rate Prediction Challenge

End-to-end Machine Learning solution for predicting spot freight `posted_rate` ($) across US lanes, equipment types, and seasonal market conditions.

## Technologies Used
- **Python 3.12**
- **Data & ML**: `pandas`, `numpy`, `scikit-learn`, `catboost`, `xgboost`, `scipy`
- **Visualization & Reporting**: `matplotlib`, `seaborn`, `reportlab`

## Project Structure
```
Spotter-Freight-ML/
├── data/                              # Input CSV datasets (and completed december-chart-inputs.csv)
├── models/                            # Saved trained models & preprocessors (.joblib)
├── outputs/                           # EDA report, metrics, model comparison, plots, predictions
├── reports/                           # Final PDF report & Loom presentation script
├── src/
│   ├── eda.py                         # Phase 1: Exploratory Data Analysis
│   ├── preprocessing.py               # Leak-free data cleaning & encoding
│   ├── features.py                    # Geo, temporal, lane, distance & weight features
│   ├── train.py                       # Chronological validation & model training
│   ├── predict.py                     # Final validation & December predictions
│   └── generate_report.py             # December chart & PDF report generation
├── requirements.txt
└── validation_predictions.csv         # Final 12,000 validation predictions
```

## Setup & Installation
1. Place the assessment CSV files inside `data/`:
   - `data/train-test.csv`
   - `data/validation.csv`
   - `data/validation-predictions-template.csv`
   - `data/december-chart-inputs.csv`
2. Create and activate a virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install catboost xgboost reportlab
   ```

## Execution
```powershell
# 1. Exploratory Data Analysis
.\.venv\Scripts\python.exe src/eda.py

# 2. Train & Evaluate Models (Chronological Split: Jan-Aug train, Sep-Oct val)
.\.venv\Scripts\python.exe src/train.py

# 3. Generate Validation & December Predictions
.\.venv\Scripts\python.exe src/predict.py

# 4. Generate December Chart & Final PDF Report
.\.venv\Scripts\python.exe src/generate_report.py
```

## Validation Methodology & Performance
- **Chronological Split**: Trained on Jan–Aug 2025, validated on **Sep–Oct 2025** (no random shuffling, no target leakage).
- **Best Model** (`RandomForest`, original target) — **Sep–Oct 2025 Measured Performance**:
  - **RMSE**: `639.4235`
  - **MAE**: `130.6665`
  - **R²**: `0.8244`
  - **RMSLE**: `0.1638`
- **Important Limitations**:
  - `data/validation.csv` (Nov–Dec 2025) has **no `posted_rate` column**; therefore, Nov–Dec prediction accuracy is **not** directly verified against ground truth.
  - `data/december-chart-inputs.csv` uses a dedicated 6-feature pipeline (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date` + derived non-geo/non-market features) and does not use `lat`/`lon`, `market_index`, or `quote_signal`.

## Outputs
- `validation_predictions.csv` & `outputs/validation_predictions.csv`: 12,000 predicted rates.
- `data/december-chart-inputs.csv`: 31 daily predictions for Dec 2025.
- `outputs/model_comparison.csv` & `outputs/validation_metrics.json`: Full benchmark & slice metrics.
- `reports/Spotter_ML_Assessment_Report.pdf`: Complete technical report.
