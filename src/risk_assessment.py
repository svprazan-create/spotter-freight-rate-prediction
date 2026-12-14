import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import engineer_features
from preprocessing import clean_base_dataframe


def main():
    train_raw = pd.read_csv("data/train-test.csv")
    val_raw = pd.read_csv("data/validation.csv")
    val_preds = pd.read_csv("validation_predictions.csv")

    unseen_cities = {"Allentown", "Charlotte", "Chicago", "Jackson", "Knoxville", "Laredo", "Norfolk", "San Diego"}
    val_merged = val_raw.merge(val_preds, on="load_id")
    val_merged["has_unseen_city"] = val_merged["pickup"].isin(unseen_cities) | val_merged["delivery"].isin(unseen_cities)
    val_merged["pred_rpm"] = val_merged["predicted_rate"] / val_merged["distance"]

    print("=== 1. VALIDATION.CSV: UNSEEN VS KNOWN CITIES (PREDICTION DISTRIBUTION) ===")
    for flag, g in val_merged.groupby("has_unseen_city"):
        label = "Unseen City" if flag else "Known Cities Only"
        print(
            f"{label}: count={len(g):,}, mean_pred=${g['predicted_rate'].mean():.2f}, "
            f"median_pred=${g['predicted_rate'].median():.2f}, mean_rpm=${g['pred_rpm'].mean():.3f}"
        )

    print("\n=== 2. MARKET_INDEX DISTRIBUTION SHIFT ===")
    print(
        f"Train-Test market_index: mean={train_raw['market_index'].mean():.4f}, "
        f"std={train_raw['market_index'].std():.4f}, min={train_raw['market_index'].min():.4f}, "
        f"max={train_raw['market_index'].max():.4f}"
    )
    print(
        f"Validation market_index: mean={val_raw['market_index'].mean():.4f}, "
        f"std={val_raw['market_index'].std():.4f}, min={val_raw['market_index'].min():.4f}, "
        f"max={val_raw['market_index'].max():.4f}"
    )

    bundle = joblib.load("models/best_model.joblib")
    prep = joblib.load("models/preprocessor.joblib")
    sep_oct = train_raw[pd.to_datetime(train_raw["date"]) >= "2025-09-01"].copy()
    sep_oct_feat = engineer_features(clean_base_dataframe(sep_oct), include_geo=True)
    sep_oct["pred"] = bundle["model"].predict(prep.transform(sep_oct_feat))
    sep_oct["mi_bin"] = pd.cut(
        sep_oct["market_index"],
        bins=[0, 0.85, 0.95, 1.05, 2.0],
        labels=["<0.85", "0.85-0.95", "0.95-1.05", "1.05+"],
    )
    print("\n=== 3. ERROR ACROSS MARKET_INDEX RANGES (Sep-Oct 2025) ===")
    for b, g in sep_oct.groupby("mi_bin", observed=True):
        mae = mean_absolute_error(g["posted_rate"], g["pred"])
        rmse = np.sqrt(mean_squared_error(g["posted_rate"], g["pred"]))
        print(f"mi_bin={b}: count={len(g):,}, MAE=${mae:.2f}, RMSE=${rmse:.2f}")


if __name__ == "__main__":
    main()
