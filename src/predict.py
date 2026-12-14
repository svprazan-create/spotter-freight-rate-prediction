from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import engineer_features
from preprocessing import clean_base_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"


def predict_with_bundle(bundle, prep, df_feat: pd.DataFrame) -> np.ndarray:
    X = prep.transform(df_feat)
    preds = bundle["model"].predict(X)
    if bundle["transform"] == "log1p":
        preds = np.expm1(preds)
    preds = np.clip(preds, 1.0, None)
    return np.round(preds, 2)


def main():
    # 1. Validation predictions
    val_raw = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(DATA_DIR / "validation-predictions-template.csv")

    val_clean = clean_base_dataframe(val_raw)
    val_feat = engineer_features(val_clean, include_geo=True)

    best_bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    full_prep = joblib.load(MODELS_DIR / "preprocessor.joblib")

    val_preds = predict_with_bundle(best_bundle, full_prep, val_feat)
    pred_map = pd.Series(val_preds, index=val_raw["load_id"].values)

    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)

    assert len(out_val) == 12000, f"Expected 12000 rows, got {len(out_val)}"
    assert out_val["load_id"].nunique() == 12000, "Duplicate load_id found!"
    assert np.isfinite(out_val["predicted_rate"]).all(), "Non-finite predictions found!"
    assert (out_val["predicted_rate"] > 0).all(), "Non-positive predictions found!"

    val_out_root = BASE_DIR / "validation_predictions.csv"
    val_out_dir = OUTPUT_DIR / "validation_predictions.csv"
    out_val.to_csv(val_out_root, index=False)
    out_val.to_csv(val_out_dir, index=False)
    print(f"Saved validation predictions ({len(out_val):,} rows) to {val_out_root} and {val_out_dir}")
    print(f"  Summary: min={out_val['predicted_rate'].min():.2f}, median={out_val['predicted_rate'].median():.2f}, max={out_val['predicted_rate'].max():.2f}")

    # 2. December chart predictions
    dec_raw = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")
    orig_cols = dec_raw.columns.tolist()
    dec_clean = clean_base_dataframe(dec_raw)
    dec_feat = engineer_features(dec_clean, include_geo=False)

    dec_bundle = joblib.load(MODELS_DIR / "december_model.joblib")
    dec_prep = joblib.load(MODELS_DIR / "december_preprocessor.joblib")

    dec_preds = predict_with_bundle(dec_bundle, dec_prep, dec_feat)
    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = dec_preds
    dec_out = dec_out[orig_cols]

    assert len(dec_out) == 31, f"Expected 31 rows, got {len(dec_out)}"
    assert np.isfinite(dec_out["predicted_rate"]).all(), "Non-finite December predictions!"
    assert (dec_out["predicted_rate"] > 0).all(), "Non-positive December predictions!"

    dec_path = DATA_DIR / "december-chart-inputs.csv"
    dec_out.to_csv(dec_path, index=False)
    print(f"Saved December predictions ({len(dec_out)} rows) to {dec_path}")
    print(f"  Summary: min={dec_out['predicted_rate'].min():.2f}, median={dec_out['predicted_rate'].median():.2f}, max={dec_out['predicted_rate'].max():.2f}")


if __name__ == "__main__":
    main()
