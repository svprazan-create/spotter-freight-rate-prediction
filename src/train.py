import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_log_error
from xgboost import XGBRegressor

from features import engineer_features
from preprocessing import FreightPreprocessor, clean_base_dataframe

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

FULL_NUM_COLS = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight", "market_index", "quote_signal",
    "month", "day", "day_of_week", "is_weekend",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "log_distance", "weight_missing", "weight_per_mile", "is_heavy_load",
    "haversine_distance", "lat_diff", "lon_diff", "distance_to_haversine_ratio",
]
FULL_CAT_COLS = ["pickup", "delivery", "equipment", "lane"]

DEC_NUM_COLS = [
    "distance", "weight",
    "month", "day", "day_of_week", "is_weekend",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "log_distance", "weight_missing", "weight_per_mile", "is_heavy_load",
]
DEC_CAT_COLS = ["pickup", "delivery", "equipment", "lane"]


def compute_metrics(y_true, y_pred):
    y_pred_pos = np.clip(y_pred, 0.0, None)
    mae = mean_absolute_error(y_true, y_pred_pos)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_pos)))
    r2 = r2_score(y_true, y_pred_pos)
    rmsle = root_mean_squared_log_error(np.clip(y_true, 0.0, None), y_pred_pos)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4), "RMSLE": round(rmsle, 4)}


def build_models():
    return {
        "DummyRegressor": DummyRegressor(strategy="median"),
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=120, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "CatBoost": CatBoostRegressor(
            iterations=600, learning_rate=0.06, depth=7, random_seed=42, verbose=0
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500, learning_rate=0.06, max_depth=7, subsample=0.8,
            colsample_bytree=0.8, n_jobs=-1, random_state=42, verbosity=0
        ),
    }


def evaluate_error_slices(val_raw, y_true, y_pred):
    df = val_raw.copy()
    df["y_true"] = y_true
    df["y_pred"] = np.clip(y_pred, 0.0, None)
    df["abs_err"] = np.abs(df["y_true"] - df["y_pred"])

    slices = {}
    # By equipment
    eq = {}
    for k, g in df.groupby("equipment"):
        eq[str(k)] = compute_metrics(g["y_true"], g["y_pred"])
    slices["by_equipment"] = eq

    # By distance range
    df["dist_bin"] = pd.cut(df["distance"], bins=[0, 300, 800, 1500, 5000], labels=["0-300", "300-800", "800-1500", "1500+"])
    dist_s = {}
    for k, g in df.groupby("dist_bin", observed=True):
        dist_s[str(k)] = compute_metrics(g["y_true"], g["y_pred"])
    slices["by_distance_range"] = dist_s

    # By month
    df["month_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
    m_s = {}
    for k, g in df.groupby("month_str"):
        m_s[str(k)] = compute_metrics(g["y_true"], g["y_pred"])
    slices["by_month"] = m_s

    return slices


def plot_diagnostics(best_name, best_model, feature_names, y_val, y_pred):
    # 1. Feature Importance
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(9, 6))
        imp.plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title(f"Top 15 Feature Importances ({best_name})")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "feature_importance.png")
        plt.close(fig)

    # 2. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(7, 6))
    idx = np.random.RandomState(42).choice(len(y_val), size=min(4000, len(y_val)), replace=False)
    ax.scatter(y_val.iloc[idx], y_pred[idx], alpha=0.35, s=15, color="navy")
    lims = [0, max(y_val.max(), y_pred.max()) * 1.02]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted posted_rate ($)")
    ax.set_title(f"Actual vs Predicted ({best_name} - Sep-Oct 2025)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png")
    plt.close(fig)

    # 3. Residual Analysis
    residuals = y_val.values - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(y_pred[idx], residuals[idx], alpha=0.35, s=15, color="teal")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[0].set_title("Residuals vs Predicted")
    axes[0].set_xlabel("Predicted posted_rate ($)")
    axes[0].set_ylabel("Residual ($)")

    sns.histplot(residuals, bins=60, kde=True, ax=axes[1], color="purple")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residual_analysis.png")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(DATA_DIR / "train-test.csv")
    clean_df = clean_base_dataframe(raw_df)
    feat_df = engineer_features(clean_df, include_geo=True)

    # Chronological split: Jan-Aug 2025 train, Sep-Oct 2025 validation
    train_mask = feat_df["date"] < pd.Timestamp("2025-09-01")
    val_mask = feat_df["date"] >= pd.Timestamp("2025-09-01")

    train_df = feat_df.loc[train_mask].copy()
    val_df = feat_df.loc[val_mask].copy()
    y_train = train_df["posted_rate"]
    y_val = val_df["posted_rate"]

    prep = FreightPreprocessor(FULL_NUM_COLS, FULL_CAT_COLS)
    X_train = prep.fit_transform(train_df)
    X_val = prep.transform(val_df)

    models = build_models()
    results = []
    fitted_models = {}

    for name, model in models.items():
        # Original target
        model.fit(X_train, y_train)
        pred_orig = model.predict(X_val)
        m_orig = compute_metrics(y_val, pred_orig)
        results.append({"model": name, "target_transform": "original", **m_orig})
        fitted_models[(name, "original")] = (model, pred_orig)

        # log1p target (skip DummyRegressor)
        if name != "DummyRegressor":
            model_log = build_models()[name]
            model_log.fit(X_train, np.log1p(y_train))
            pred_log = np.expm1(model_log.predict(X_val))
            m_log = compute_metrics(y_val, pred_log)
            results.append({"model": name, "target_transform": "log1p", **m_log})
            fitted_models[(name, "log1p")] = (model_log, pred_log)

    comp_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    comp_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\n=== MODEL COMPARISON (Chronological Val: Sep-Oct 2025) ===")
    print(comp_df.to_string(index=False))

    best_row = comp_df.iloc[0]
    best_name = best_row["model"]
    best_transform = best_row["target_transform"]
    best_model_val, best_pred_val = fitted_models[(best_name, best_transform)]

    slices = evaluate_error_slices(val_df, y_val, best_pred_val)
    metrics_payload = {
        "best_model": best_name,
        "target_transform": best_transform,
        "overall_validation_metrics": {
            "MAE": float(best_row["MAE"]),
            "RMSE": float(best_row["RMSE"]),
            "R2": float(best_row["R2"]),
            "RMSLE": float(best_row["RMSLE"]),
        },
        "error_slices": slices,
    }
    (OUTPUT_DIR / "validation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    plot_diagnostics(best_name, best_model_val, X_train.columns.tolist(), y_val, best_pred_val)

    # Retrain best model on ALL labeled training data (Jan-Oct 2025)
    full_prep = FreightPreprocessor(FULL_NUM_COLS, FULL_CAT_COLS)
    X_full = full_prep.fit_transform(feat_df)
    y_full = feat_df["posted_rate"]

    final_model = build_models()[best_name]
    if best_transform == "log1p":
        final_model.fit(X_full, np.log1p(y_full))
    else:
        final_model.fit(X_full, y_full)

    joblib.dump({"model": final_model, "transform": best_transform, "name": best_name}, MODELS_DIR / "best_model.joblib")
    joblib.dump(full_prep, MODELS_DIR / "preprocessor.joblib")

    # Train December-compatible model on the 6-feature subset
    dec_feat_df = engineer_features(clean_df, include_geo=False)
    dec_prep = FreightPreprocessor(DEC_NUM_COLS, DEC_CAT_COLS)
    X_dec = dec_prep.fit_transform(dec_feat_df)
    dec_model = build_models()[best_name]
    if best_transform == "log1p":
        dec_model.fit(X_dec, np.log1p(y_full))
    else:
        dec_model.fit(X_dec, y_full)

    joblib.dump({"model": dec_model, "transform": best_transform, "name": best_name}, MODELS_DIR / "december_model.joblib")
    joblib.dump(dec_prep, MODELS_DIR / "december_preprocessor.joblib")
    print(f"\nSaved best model ({best_name}, {best_transform}) and December model to {MODELS_DIR}")


if __name__ == "__main__":
    main()
