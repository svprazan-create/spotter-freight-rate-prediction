import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# Set plotting style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
VIZ_DIR = OUTPUT_DIR / "visualizations"
REPORT_PATH = OUTPUT_DIR / "eda_report.txt"

DATASETS = [
    "train-test.csv",
    "validation.csv",
    "validation-predictions-template.csv",
    "december-chart-inputs.csv",
]


def haversine_miles(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in miles between two lat/lon points."""
    r = 3958.8  # Earth radius in miles
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


def load_datasets():
    dfs = {}
    for name in DATASETS:
        path = DATA_DIR / name
        dfs[name] = pd.read_csv(path)
    return dfs


def inspect_basic_info(dfs, lines):
    lines.append("=" * 80)
    lines.append("1. DATASET OVERVIEW (ROWS, COLUMNS, DTYPES, MISSING VALUES, DUPLICATES)")
    lines.append("=" * 80)
    for name, df in dfs.items():
        lines.append(f"\n--- {name} ---")
        lines.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        lines.append(f"Duplicate rows: {df.duplicated().sum():,}")
        if "load_id" in df.columns:
            lines.append(f"Unique load_id: {df['load_id'].nunique():,}")
        lines.append("\nColumns, Dtypes, Non-Null Counts, Missing Counts & %:")
        for col in df.columns:
            n_miss = df[col].isna().sum()
            pct_miss = (n_miss / len(df) * 100) if len(df) > 0 else 0.0
            lines.append(
                f"  - {col:<20} | dtype={str(df[col].dtype):<10} | "
                f"missing={n_miss:>6,} ({pct_miss:5.2f}%) | nunique={df[col].nunique():>6,}"
            )


def analyse_numerical_features(df, name, lines):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    lines.append(f"\n--- Numerical Features: {name} ---")
    if not num_cols:
        lines.append("  No numerical columns.")
        return
    desc = df[num_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    desc["skew"] = df[num_cols].skew()
    desc["kurtosis"] = df[num_cols].kurtosis()
    lines.append(desc.to_string())


def analyse_categorical_features(df, name, lines):
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    lines.append(f"\n--- Categorical / Object Features: {name} ---")
    if not cat_cols:
        lines.append("  No categorical columns.")
        return
    for col in cat_cols:
        nunique = df[col].nunique(dropna=True)
        lines.append(f"\n  Column: {col} (unique={nunique:,})")
        if col == "load_id":
            lines.append(f"    Sample values: {df[col].dropna().head(3).tolist()} ... {df[col].dropna().tail(2).tolist()}")
            continue
        if col == "date":
            dates = pd.to_datetime(df[col], errors="coerce")
            lines.append(f"    Date range: {dates.min()} to {dates.max()} (unique dates={dates.nunique():,})")
            lines.append(f"    Unparseable dates: {dates.isna().sum() - df[col].isna().sum()}")
            continue
        vc = df[col].value_counts(dropna=False).head(10)
        for val, cnt in vc.items():
            lines.append(f"    {str(val):<25}: {cnt:>6,} ({cnt / len(df) * 100:5.2f}%)")


def check_outliers_and_quality(df, name, lines):
    lines.append(f"\n--- Outliers (IQR Method) & Data Quality Checks: {name} ---")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = ((s < lower) | (s > upper)).sum()
        n_neg = (s < 0).sum()
        n_zero = (s == 0).sum()
        lines.append(
            f"  {col:<18} | IQR=[{lower:10.3f}, {upper:10.3f}] | "
            f"outliers={n_out:>5,} ({n_out / len(s) * 100:5.2f}%) | "
            f"neg={n_neg:>4,} | zero={n_zero:>4,}"
        )

    # Coordinate & distance sanity checks
    coord_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    if all(c in df.columns for c in coord_cols) and "distance" in df.columns:
        valid = df[coord_cols + ["distance"]].dropna()
        hav = haversine_miles(
            valid["pickup_lat"], valid["pickup_lon"],
            valid["delivery_lat"], valid["delivery_lon"]
        )
        ratio = valid["distance"] / np.maximum(hav, 1e-6)
        lines.append(
            f"\n  Haversine vs Reported Distance (valid rows={len(valid):,}):\n"
            f"    Ratio (reported / haversine) median={ratio.median():.3f}, "
            f"p05={ratio.quantile(0.05):.3f}, p95={ratio.quantile(0.95):.3f}, "
            f"min={ratio.min():.3f}, max={ratio.max():.3f}"
        )
        lines.append(
            f"    Rows where reported distance < haversine * 0.9: {(ratio < 0.9).sum():,}"
        )
        lines.append(
            f"    Rows where reported distance > haversine * 2.5: {(ratio > 2.5).sum():,}"
        )


def analyse_target_relationships(train_df, lines):
    lines.append("\n" + "=" * 80)
    lines.append("4. TARGET VARIABLE (posted_rate) & FEATURE RELATIONSHIPS")
    lines.append("=" * 80)

    target = "posted_rate"
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    pearson = train_df[num_cols].corr(method="pearson")[target].sort_values(ascending=False)
    spearman = train_df[num_cols].corr(method="spearman")[target].sort_values(ascending=False)

    lines.append("\nPearson & Spearman Correlations with posted_rate:")
    for col in pearson.index:
        lines.append(f"  {col:<18} | Pearson={pearson[col]:+.4f} | Spearman={spearman[col]:+.4f}")

    # Rate per mile
    valid_dist = train_df[train_df["distance"] > 0].copy()
    valid_dist["rate_per_mile"] = valid_dist[target] / valid_dist["distance"]
    lines.append(
        f"\nRate per mile (posted_rate / distance) summary:\n"
        f"  mean={valid_dist['rate_per_mile'].mean():.4f}, "
        f"median={valid_dist['rate_per_mile'].median():.4f}, "
        f"std={valid_dist['rate_per_mile'].std():.4f}, "
        f"min={valid_dist['rate_per_mile'].min():.4f}, "
        f"max={valid_dist['rate_per_mile'].max():.4f}"
    )

    # Equipment breakdown
    if "equipment" in train_df.columns:
        lines.append("\nposted_rate by equipment:")
        eq_stats = train_df.groupby("equipment")[target].agg(["count", "mean", "median", "std", "min", "max"])
        lines.append(eq_stats.to_string())

        eq_rpm = valid_dist.groupby("equipment")["rate_per_mile"].agg(["mean", "median", "std"])
        lines.append("\nrate_per_mile by equipment:")
        lines.append(eq_rpm.to_string())

    # Top lanes
    if "pickup" in train_df.columns and "delivery" in train_df.columns:
        train_df = train_df.copy()
        train_df["lane"] = train_df["pickup"].astype(str) + " -> " + train_df["delivery"].astype(str)
        lines.append(f"\nUnique lanes (pickup -> delivery): {train_df['lane'].nunique():,}")
        top_lanes = train_df.groupby("lane")[target].agg(["count", "mean", "std"]).sort_values("count", ascending=False).head(10)
        lines.append("Top 10 most frequent lanes:")
        lines.append(top_lanes.to_string())


def analyse_date_patterns(train_df, val_df, dec_df, lines):
    lines.append("\n" + "=" * 80)
    lines.append("5. DATE-WISE FREIGHT RATE PATTERNS & TEMPORAL SPLIT")
    lines.append("=" * 80)

    for name, df in [("train-test.csv", train_df), ("validation.csv", val_df), ("december-chart-inputs.csv", dec_df)]:
        if "date" in df.columns:
            d = pd.to_datetime(df["date"], errors="coerce")
            lines.append(f"  {name:<28}: {d.min().date()} to {d.max().date()} ({d.nunique()} unique dates, {len(df):,} rows)")

    t = train_df.copy()
    t["date_dt"] = pd.to_datetime(t["date"])
    t["month"] = t["date_dt"].dt.to_period("M")
    t["dayofweek"] = t["date_dt"].dt.day_name()

    lines.append("\nMonthly posted_rate in train-test.csv:")
    monthly = t.groupby("month")["posted_rate"].agg(["count", "mean", "median", "std"])
    lines.append(monthly.to_string())

    lines.append("\nDay-of-week posted_rate in train-test.csv:")
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = t.groupby("dayofweek")["posted_rate"].agg(["count", "mean", "median", "std"]).reindex(dow_order)
    lines.append(dow.to_string())


def analyse_leakage_and_schema_gaps(train_df, val_df, dec_df, lines):
    lines.append("\n" + "=" * 80)
    lines.append("6. DATA LEAKAGE & SCHEMA CONSISTENCY ANALYSIS")
    lines.append("=" * 80)

    train_cols = set(train_df.columns)
    val_cols = set(val_df.columns)
    dec_cols = set(dec_df.columns)

    lines.append(f"Columns in train-test.csv but NOT in validation.csv: {sorted(train_cols - val_cols)}")
    lines.append(f"Columns in train-test.csv but NOT in december-chart-inputs.csv: {sorted(train_cols - dec_cols)}")
    lines.append(f"Columns in december-chart-inputs.csv: {sorted(dec_cols)}")

    # Check quote_signal and market_index correlations
    for feat in ["quote_signal", "market_index"]:
        if feat in train_df.columns:
            corr = train_df[feat].corr(train_df["posted_rate"])
            lines.append(f"\nLeakage check - {feat} correlation with posted_rate: {corr:+.4f}")

    # Check overlap of cities/lanes between train and validation
    for col in ["pickup", "delivery", "equipment"]:
        if col in train_df.columns and col in val_df.columns:
            unseen = set(val_df[col].dropna()) - set(train_df[col].dropna())
            lines.append(f"Unseen {col} values in validation.csv: {len(unseen)} {sorted(list(unseen))[:10]}")


def generate_visualizations(train_df, val_df):
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Target distribution (posted_rate & log1p(posted_rate))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(train_df["posted_rate"].dropna(), bins=60, kde=True, ax=axes[0], color="steelblue")
    axes[0].set_title("Distribution of posted_rate")
    axes[0].set_xlabel("posted_rate ($)")

    sns.histplot(np.log1p(train_df["posted_rate"].dropna()), bins=60, kde=True, ax=axes[1], color="teal")
    axes[1].set_title("Distribution of log1p(posted_rate)")
    axes[1].set_xlabel("log1p(posted_rate)")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "01_target_distribution.png")
    plt.close(fig)

    # 2. Correlation heatmap
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = train_df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Numerical Feature Correlation Matrix (train-test.csv)")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "02_correlation_heatmap.png")
    plt.close(fig)

    # 3. Distance vs posted_rate colored by equipment
    sample = train_df.dropna(subset=["distance", "posted_rate", "equipment"]).sample(
        n=min(5000, len(train_df)), random_state=42
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(
        data=sample, x="distance", y="posted_rate", hue="equipment",
        alpha=0.45, s=20, ax=ax
    )
    ax.set_title("Distance vs posted_rate by Equipment (5,000-row sample)")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "03_distance_vs_rate.png")
    plt.close(fig)

    # 4. Equipment boxplot
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=train_df, x="equipment", y="posted_rate", ax=ax, palette="Set2")
    ax.set_title("posted_rate Distribution by Equipment Type")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "04_equipment_boxplot.png")
    plt.close(fig)

    # 5. Date-wise daily average posted_rate
    t = train_df.copy()
    t["date_dt"] = pd.to_datetime(t["date"])
    daily = t.groupby("date_dt")["posted_rate"].agg(["mean", "median"]).reset_index()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily["date_dt"], daily["mean"], label="Daily Mean", color="navy", linewidth=1.2)
    ax.plot(daily["date_dt"], daily["median"], label="Daily Median", color="orange", linewidth=1.0, alpha=0.8)
    ax.set_title("Daily Average & Median posted_rate Over Time (train-test.csv)")
    ax.set_xlabel("Date")
    ax.set_ylabel("posted_rate ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "05_daily_rate_trend.png")
    plt.close(fig)

    # 6. Train vs Validation feature distributions (distance, weight, market_index, quote_signal)
    compare_cols = [c for c in ["distance", "weight", "market_index", "quote_signal"] if c in train_df.columns and c in val_df.columns]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, compare_cols):
        sns.kdeplot(train_df[col].dropna(), label="Train-Test", ax=ax, fill=True, alpha=0.3)
        sns.kdeplot(val_df[col].dropna(), label="Validation", ax=ax, fill=True, alpha=0.3)
        ax.set_title(f"Train-Test vs Validation: {col}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "06_train_vs_val_distributions.png")
    plt.close(fig)

    # 7. quote_signal & market_index vs posted_rate
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(data=sample, x="quote_signal", y="posted_rate", alpha=0.35, s=18, ax=axes[0], color="crimson")
    axes[0].set_title("quote_signal vs posted_rate")
    sns.scatterplot(data=sample, x="market_index", y="posted_rate", alpha=0.35, s=18, ax=axes[1], color="purple")
    axes[1].set_title("market_index vs posted_rate")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "07_signals_vs_rate.png")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    dfs = load_datasets()
    train_df = dfs["train-test.csv"]
    val_df = dfs["validation.csv"]
    dec_df = dfs["december-chart-inputs.csv"]

    lines = [
        "FREIGHT RATE PREDICTION CHALLENGE - PHASE 1: EXPLORATORY DATA ANALYSIS REPORT",
        f"Generated from: {DATA_DIR}",
        "",
    ]

    inspect_basic_info(dfs, lines)

    lines.append("\n" + "=" * 80)
    lines.append("2. NUMERICAL & CATEGORICAL FEATURE ANALYSIS")
    lines.append("=" * 80)
    for name in ["train-test.csv", "validation.csv", "december-chart-inputs.csv"]:
        analyse_numerical_features(dfs[name], name, lines)
        analyse_categorical_features(dfs[name], name, lines)

    lines.append("\n" + "=" * 80)
    lines.append("3. OUTLIERS & DATA QUALITY CHECKS")
    lines.append("=" * 80)
    for name in ["train-test.csv", "validation.csv"]:
        check_outliers_and_quality(dfs[name], name, lines)

    analyse_target_relationships(train_df, lines)
    analyse_date_patterns(train_df, val_df, dec_df, lines)
    analyse_leakage_and_schema_gaps(train_df, val_df, dec_df, lines)

    report_text = "\n".join(lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"Saved EDA report to: {REPORT_PATH}")

    generate_visualizations(train_df, val_df)
    print(f"Saved visualizations to: {VIZ_DIR}")


if __name__ == "__main__":
    main()
