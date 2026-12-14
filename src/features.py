import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in miles between two lat/lon points."""
    r = 3958.8
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


def engineer_features(df: pd.DataFrame, include_geo: bool = True) -> pd.DataFrame:
    """Create temporal, lane, distance, weight, and optional geo features safely."""
    out = df.copy()

    # Temporal features
    dt = pd.to_datetime(out["date"], errors="coerce")
    out["month"] = dt.dt.month.fillna(1).astype(int)
    out["day"] = dt.dt.day.fillna(1).astype(int)
    out["day_of_week"] = dt.dt.dayofweek.fillna(0).astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Cyclical encodings
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)

    # Lane feature
    out["lane"] = out["pickup"].astype(str) + "->" + out["delivery"].astype(str)

    # Distance & weight features (safe for missing/zero)
    safe_dist = out["distance"].clip(lower=1.0)
    out["log_distance"] = np.log1p(out["distance"].clip(lower=0.0))
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight_per_mile"] = out["weight"] / safe_dist
    out["is_heavy_load"] = (out["weight"] >= 35000.0).astype(int)

    if include_geo and all(
        c in out.columns for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    ):
        hav = haversine_miles(
            out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
        )
        out["haversine_distance"] = hav
        out["lat_diff"] = out["delivery_lat"] - out["pickup_lat"]
        out["lon_diff"] = out["delivery_lon"] - out["pickup_lon"]
        out["distance_to_haversine_ratio"] = out["distance"] / np.maximum(hav, 1.0)

    return out
