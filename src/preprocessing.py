from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


def clean_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates and convert invalid negative weights to NaN without modifying input."""
    out = df.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if "weight" in out.columns:
        out.loc[out["weight"] < 0, "weight"] = np.nan
    return out


class FreightPreprocessor:
    """Leak-free preprocessor fit strictly on training data."""

    def __init__(self, num_cols: List[str], cat_cols: List[str]):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        self.is_fitted_ = False

    def fit(self, df: pd.DataFrame) -> "FreightPreprocessor":
        if self.num_cols:
            self.num_imputer.fit(df[self.num_cols])
        if self.cat_cols:
            self.cat_encoder.fit(df[self.cat_cols].astype(str))
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("FreightPreprocessor must be fitted before calling transform.")
        out = pd.DataFrame(index=df.index)
        if self.num_cols:
            out[self.num_cols] = self.num_imputer.transform(df[self.num_cols])
        if self.cat_cols:
            out[self.cat_cols] = self.cat_encoder.transform(df[self.cat_cols].astype(str))
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
