from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

LEAK_HOTEL = {"reservation_status", "reservation_status_date"}
LEAK_ACC = {"End_Time", "End Time", "Weather_Timestamp", "EndTime"}

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Frequency-encodes categorical columns using counts computed on fit() data only."""
    def __init__(self, columns: List[str]):
        self.columns = columns
        self.maps_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        for c in self.columns:
            counts = X[c].value_counts(dropna=False)
            total = counts.sum()
            # normalized frequency
            self.maps_[c] = (counts / total).to_dict()
        return self

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        for c in self.columns:
            mapping = self.maps_.get(c, {})
            X[c] = X[c].map(mapping).fillna(0.0).astype(np.float32)
        return X

class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Impute numerics, scale numerics, encode categoricals by frequency; cast to float32."""
    def __init__(self, encoding: str = "frequency"):
        assert encoding in ("frequency", "target")
        self.encoding = encoding
        self.num_cols_: List[str] = []
        self.cat_cols_: List[str] = []
        self.num_imputer_ = None
        self.scaler_ = None
        self.freq_enc_: Optional[FrequencyEncoder] = None
        # For target encoding we would implement a mean-encoder with smoothing; default uses frequency to avoid y-leakage.

    def _infer_columns(self, X: pd.DataFrame):
        self.num_cols_ = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.cat_cols_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        self._infer_columns(X)
        # Impute numerics
        self.num_imputer_ = SimpleImputer(strategy="median")
        X_num = self.num_imputer_.fit_transform(X[self.num_cols_])
        # Scale
        self.scaler_ = StandardScaler(with_mean=True, with_std=True)
        self.scaler_.fit(X_num.astype(np.float32))
        # Encode categoricals
        if len(self.cat_cols_) > 0:
            self.freq_enc_ = FrequencyEncoder(self.cat_cols_).fit(X[self.cat_cols_])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X.copy()
        # Apply imputer and scaler for numerics
        if len(self.num_cols_):
            X_num = self.num_imputer_.transform(X[self.num_cols_])
            X_num = self.scaler_.transform(X_num.astype(np.float32))
        else:
            X_num = np.zeros((len(X), 0), dtype=np.float32)
        # Encode categoricals
        if len(self.cat_cols_) and self.freq_enc_ is not None:
            X_cat = self.freq_enc_.transform(X[self.cat_cols_]).astype(np.float32).values
        else:
            X_cat = np.zeros((len(X), 0), dtype=np.float32)
        X_all = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)
        return X_all

def drop_leakage_cols(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    cols = set(df.columns)
    if dataset == "hotel":
        leak = LEAK_HOTEL & cols
    else:
        leak = LEAK_ACC & cols
    return df.drop(columns=list(leak), errors="ignore")

def load_hotel(csv_path: str) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(csv_path)
    df = drop_leakage_cols(df, "hotel")
    y = df["is_canceled"].astype(int).values
    X = df.drop(columns=["is_canceled"])
    return X, y

def load_us_accidents(csv_path: str) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(csv_path)
    df = drop_leakage_cols(df, "us_accidents")
    if "Severity" not in df.columns:
        raise ValueError("Severity column not found in US Accidents file")
    y = df["Severity"].astype(int).values
    X = df.drop(columns=["Severity"])
    return X, y
