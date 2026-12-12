"""Week 3 pilot Logistic Regression comparison on mature LendingClub and Bondora cohorts."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import bondora as bd
from src.data import lendingclub as lc

PILOT_MODEL_PARAMS: dict[str, Any] = {
    "class_weight": None,
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
}

DEFAULT_CLIP_QUANTILES: tuple[float, float] = (0.001, 0.999)
ROC_AUC_LEAKAGE_ALERT_THRESHOLD: float = 0.85

# Explicit temporal split boundaries (mature cohorts only; right-censored years excluded).
LENDINGCLUB_SPLIT_SPEC: dict[str, tuple[int, int]] = {
    "train": (2007, 2013),
    "validation": (2014, 2014),
    "test": (2015, 2015),
    "excluded_censored": (2016, 2018),
}

BONDORA_SPLIT_SPEC: dict[str, tuple[int, int]] = {
    "train": (2009, 2017),
    "validation": (2018, 2018),
    "test": (2019, 2019),
    "excluded_censored": (2020, 2024),
}

# Documented ordinal encoding for LendingClub emp_length (missing stays NaN before imputation).
EMP_LENGTH_ORDER: dict[str, float] = {
    "< 1 year": 0.0,
    "1 year": 1.0,
    "2 years": 2.0,
    "3 years": 3.0,
    "4 years": 4.0,
    "5 years": 5.0,
    "6 years": 6.0,
    "7 years": 7.0,
    "8 years": 8.0,
    "9 years": 9.0,
    "10+ years": 10.0,
}

# After parsing term -> numeric months (36/60) and emp_length -> ordinal 0..10 (NaN kept),
# remaining LendingClub categoricals use most-frequent imputation + OneHotEncoder.
LENDINGCLUB_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "purpose",
    "home_ownership",
    "verification_status",
)
LENDINGCLUB_NUMERIC_FEATURES: tuple[str, ...] = tuple(
    col for col in lc.CORE_FEATURES if col not in LENDINGCLUB_CATEGORICAL_FEATURES
)

# Bondora coded categories must remain categorical, not meaningful numbers.
BONDORA_CATEGORICAL_FEATURES: tuple[str, ...] = bd.CATEGORICAL_FEATURES
BONDORA_NUMERIC_FEATURES: tuple[str, ...] = tuple(
    col for col in bd.PRIMARY_FEATURES if col not in BONDORA_CATEGORICAL_FEATURES
)


@dataclass(frozen=True)
class TemporalSplitData:
    """Strictly ordered train, validation, and test temporal splits with summary counts."""

    dataset_name: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    split_summary: pd.DataFrame
    excluded_censored_summary: pd.DataFrame
    split_years: dict[str, list[int]]


class TrainQuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns using lower/upper quantiles learned strictly on train."""

    def __init__(
        self,
        lower_quantile: float = DEFAULT_CLIP_QUANTILES[0],
        upper_quantile: float = DEFAULT_CLIP_QUANTILES[1],
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: Any, y: Any = None) -> "TrainQuantileClipper":
        if not (0.0 <= self.lower_quantile < self.upper_quantile <= 1.0):
            raise ValueError(
                f"Expected 0 <= lower_quantile < upper_quantile <= 1, got "
                f"({self.lower_quantile}, {self.upper_quantile})."
            )
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {arr.shape}.")
        self.n_features_in_ = arr.shape[1]

        lower = np.empty(arr.shape[1], dtype=float)
        upper = np.empty(arr.shape[1], dtype=float)
        for idx in range(arr.shape[1]):
            col = arr[:, idx]
            non_na = col[~np.isnan(col)]
            if non_na.size == 0:
                lower[idx] = np.nan
                upper[idx] = np.nan
            else:
                lower[idx] = float(np.quantile(non_na, self.lower_quantile))
                upper[idx] = float(np.quantile(non_na, self.upper_quantile))
        self.lower_bounds_ = lower
        self.upper_bounds_ = upper
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D input with {self.n_features_in_} columns, got {arr.shape}."
            )
        for idx in range(self.n_features_in_):
            lo = self.lower_bounds_[idx]
            hi = self.upper_bounds_[idx]
            if np.isnan(lo) or np.isnan(hi):
                continue
            col = arr[:, idx]
            valid = ~np.isnan(col)
            arr[valid, idx] = np.clip(col[valid], lo, hi)
        return arr

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def assert_no_leakage_features(columns: Sequence[str], dataset: str) -> None:
    """Validate that input feature columns exactly match the approved non-leaky feature list."""
    key = dataset.strip().lower()
    if key == "lendingclub":
        lc.validate_feature_columns(columns)
        forbidden = lc.FORBIDDEN_LEAKAGE_COLUMNS
        prefixes = lc.FORBIDDEN_LEAKAGE_PREFIXES
    elif key == "bondora":
        bd.validate_feature_columns(columns)
        forbidden = bd.FORBIDDEN_LEAKAGE_COLUMNS | frozenset(bd.REMOVED_FEATURES)
        prefixes = bd.FORBIDDEN_LEAKAGE_PREFIXES
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; expected 'lendingclub' or 'bondora'.")

    bad = [
        col for col in columns if col in forbidden or any(col.startswith(p) for p in prefixes)
    ]
    if bad:
        raise ValueError(f"Leakage features detected for {dataset}: {bad}")


def parse_lc_term_to_months(series: pd.Series) -> pd.Series:
    """Convert LendingClub term strings (' 36 months', ' 60 months') to numeric months (36/60)."""
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    non_null = series.notna()
    if not non_null.any():
        return out

    raw_vals = series.loc[non_null]
    if pd.api.types.is_numeric_dtype(raw_vals):
        nums = pd.to_numeric(raw_vals, errors="coerce")
    else:
        cleaned = raw_vals.astype("string").str.strip()
        extracted = cleaned.str.extract(r"^(\d+)(?:\s*months?)?$", expand=False)
        nums = pd.to_numeric(extracted, errors="coerce")

    invalid_mask = ~nums.isin([36.0, 60.0])
    if invalid_mask.any():
        bad_vals = raw_vals.loc[invalid_mask].unique().tolist()
        raise ValueError(f"Unexpected LendingClub term values (expected 36 or 60 months): {bad_vals}")

    out.loc[non_null] = nums.astype("float64")
    return out


def encode_lc_emp_length(
    series: pd.Series,
    order_map: Mapping[str, float] = EMP_LENGTH_ORDER,
) -> pd.Series:
    """Ordinal-encode LendingClub emp_length (0..10) while keeping missing as NaN."""
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    non_null = series.notna()
    if not non_null.any():
        return out

    cleaned = series.loc[non_null].astype("string").str.strip()
    non_empty = cleaned.ne("").fillna(False)
    valid_vals = cleaned.loc[non_empty]
    mapped = valid_vals.map(order_map)
    unmapped = mapped.isna()
    if unmapped.any():
        bad_vals = valid_vals.loc[unmapped].unique().tolist()
        raise ValueError(f"Unexpected LendingClub emp_length values: {bad_vals}")

    out.loc[valid_vals.index] = mapped.astype("float64")
    return out


def _format_category_scalar(val: Any) -> Any:
    """Format non-null scalar categories consistently (e.g., 1.0 -> '1', True -> 'True')."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer():
            return str(int(val))
        return str(float(val))
    text = str(val).strip()
    if not text:
        return np.nan
    return text


def normalize_categorical_columns(
    df: pd.DataFrame,
    cat_cols: Sequence[str],
) -> pd.DataFrame:
    """Convert categorical columns to clean object strings while preserving NaN as np.nan."""
    out = df.copy()
    for col in cat_cols:
        series = out[col]
        formatted = [_format_category_scalar(v) for v in series.tolist()]
        out[col] = pd.Series(formatted, index=out.index, dtype=object)
    return out


def prepare_lendingclub_model_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Prepare Core 24 LendingClub columns for preprocessing (no statistics fitted here)."""
    assert_no_leakage_features(list(X.columns), dataset="lendingclub")
    out = X.loc[:, list(lc.CORE_FEATURES)].copy()
    out["term"] = parse_lc_term_to_months(out["term"])
    out["emp_length"] = encode_lc_emp_length(out["emp_length"])
    out = normalize_categorical_columns(out, LENDINGCLUB_CATEGORICAL_FEATURES)
    for col in LENDINGCLUB_NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def prepare_bondora_model_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Prepare Primary 17 Bondora columns for preprocessing (no statistics fitted here)."""
    assert_no_leakage_features(list(X.columns), dataset="bondora")
    out = X.loc[:, list(bd.PRIMARY_FEATURES)].copy()
    out = normalize_categorical_columns(out, BONDORA_CATEGORICAL_FEATURES)
    for col in BONDORA_NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def _summarize_split_rows(
    dataset_name: str,
    split_label: str,
    year_range_label: str,
    y_split: pd.Series,
    dt_split: pd.Series,
) -> dict[str, Any]:
    n_rows = int(len(y_split))
    n_defaults = int((y_split == 1).sum())
    n_repaid = int((y_split == 0).sum())
    default_rate = (n_defaults / n_rows) if n_rows else float("nan")
    date_min = None if dt_split.dropna().empty else str(dt_split.min().date())
    date_max = None if dt_split.dropna().empty else str(dt_split.max().date())
    return {
        "dataset": dataset_name,
        "split": split_label,
        "year_range": year_range_label,
        "n_rows": n_rows,
        "n_defaults": n_defaults,
        "n_repaid": n_repaid,
        "default_rate": default_rate,
        "default_rate_pct": round(default_rate * 100.0, 4) if np.isfinite(default_rate) else float("nan"),
        "date_min": date_min,
        "date_max": date_max,
    }


def make_temporal_splits(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    split_spec: Mapping[str, tuple[int, int]],
    dataset_name: str,
) -> TemporalSplitData:
    """Create strictly non-shuffled temporal train/validation/test splits by year."""
    if not (len(X) == len(y) == len(dates)):
        raise ValueError(
            f"Length mismatch: len(X)={len(X)}, len(y)={len(y)}, len(dates)={len(dates)}."
        )
    if not (X.index.equals(y.index) and X.index.equals(dates.index)):
        raise ValueError("X, y, and dates must share identical aligned indices.")

    key = dataset_name.strip().lower()
    if key == "lendingclub":
        dt = lc.parse_lc_month_year(dates)
    elif key == "bondora":
        dt = bd.parse_bondora_datetime(dates)
    else:
        dt = pd.to_datetime(dates, format="mixed", errors="coerce")

    if dt.isna().any():
        raise ValueError(
            f"{dataset_name}: found {int(dt.isna().sum())} missing/unparseable dates in split column."
        )

    years = dt.dt.year
    tr_lo, tr_hi = split_spec["train"]
    va_lo, va_hi = split_spec["validation"]
    te_lo, te_hi = split_spec["test"]

    if not (tr_lo <= tr_hi < va_lo <= va_hi < te_lo <= te_hi):
        raise ValueError(f"Temporal split boundaries must be strictly ordered: {split_spec}")

    tr_mask = (years >= tr_lo) & (years <= tr_hi)
    va_mask = (years >= va_lo) & (years <= va_hi)
    te_mask = (years >= te_lo) & (years <= te_hi)

    if (tr_mask & va_mask).any() or (tr_mask & te_mask).any() or (va_mask & te_mask).any():
        raise ValueError("Temporal splits overlap.")

    X_train = X.loc[tr_mask].copy()
    y_train = y.loc[tr_mask].copy()
    X_val = X.loc[va_mask].copy()
    y_val = y.loc[va_mask].copy()
    X_test = X.loc[te_mask].copy()
    y_test = y.loc[te_mask].copy()

    for split_name, xs in [("train", X_train), ("validation", X_val), ("test", X_test)]:
        if xs.empty:
            raise ValueError(f"{dataset_name}: {split_name} split is empty for spec {split_spec}.")

    def _fmt_range(lo: int, hi: int) -> str:
        return str(lo) if lo == hi else f"{lo}-{hi}"

    summary_rows = [
        _summarize_split_rows(dataset_name, "train", _fmt_range(tr_lo, tr_hi), y_train, dt.loc[tr_mask]),
        _summarize_split_rows(dataset_name, "validation", _fmt_range(va_lo, va_hi), y_val, dt.loc[va_mask]),
        _summarize_split_rows(dataset_name, "test", _fmt_range(te_lo, te_hi), y_test, dt.loc[te_mask]),
    ]

    excluded_rows = []
    excluded_mask = ~(tr_mask | va_mask | te_mask)
    if excluded_mask.any():
        for yr, grp_idx in years.loc[excluded_mask].groupby(years.loc[excluded_mask]):
            m_yr = years == yr
            excluded_rows.append(
                _summarize_split_rows(
                    dataset_name,
                    f"excluded_{int(yr)}",
                    str(int(yr)),
                    y.loc[m_yr],
                    dt.loc[m_yr],
                )
            )

    split_years = {
        "train": sorted(int(v) for v in years.loc[tr_mask].unique()),
        "validation": sorted(int(v) for v in years.loc[va_mask].unique()),
        "test": sorted(int(v) for v in years.loc[te_mask].unique()),
        "excluded": sorted(int(v) for v in years.loc[excluded_mask].unique()),
    }

    return TemporalSplitData(
        dataset_name=dataset_name,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        split_summary=pd.DataFrame(summary_rows),
        excluded_censored_summary=pd.DataFrame(excluded_rows),
        split_years=split_years,
    )


def build_pilot_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    clip_quantiles: tuple[float, float] | None = DEFAULT_CLIP_QUANTILES,
) -> ColumnTransformer:
    """Build train-fittable ColumnTransformer with numeric median+indicator+scaler and OHE."""
    num_steps: list[tuple[str, Any]] = []
    if clip_quantiles is not None:
        num_steps.append(
            ("clipper", TrainQuantileClipper(clip_quantiles[0], clip_quantiles[1]))
        )
    num_steps.extend(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(numeric_cols)),
            ("cat", cat_pipe, list(categorical_cols)),
        ],
        remainder="drop",
    )


def extract_clipping_bounds(
    preprocessor: ColumnTransformer,
    numeric_cols: Sequence[str],
) -> pd.DataFrame:
    """Extract fitted train-only clipping limits from a fitted ColumnTransformer."""
    num_pipe = preprocessor.named_transformers_["num"]
    if "clipper" not in num_pipe.named_steps:
        return pd.DataFrame(columns=["feature", "lower_quantile", "upper_quantile", "lower_bound", "upper_bound"])
    clipper: TrainQuantileClipper = num_pipe.named_steps["clipper"]
    rows = []
    for idx, col in enumerate(numeric_cols):
        rows.append(
            {
                "feature": col,
                "lower_quantile": clipper.lower_quantile,
                "upper_quantile": clipper.upper_quantile,
                "lower_bound": float(clipper.lower_bounds_[idx]),
                "upper_bound": float(clipper.upper_bounds_[idx]),
            }
        )
    return pd.DataFrame(rows)


def extract_imputation_summary(
    preprocessor: ColumnTransformer,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Return train-fitted numeric medians/indicator flags and categorical modes."""
    num_pipe = preprocessor.named_transformers_["num"]
    num_imputer: SimpleImputer = num_pipe.named_steps["imputer"]
    indicator_indices: set[int] = set()
    if num_imputer.indicator_ is not None and hasattr(num_imputer.indicator_, "features_"):
        indicator_indices = {int(i) for i in num_imputer.indicator_.features_}

    rows: list[dict[str, Any]] = []
    indicators_created: list[str] = []
    for idx, col in enumerate(numeric_cols):
        has_ind = idx in indicator_indices
        if has_ind:
            indicators_created.append(col)
        rows.append(
            {
                "feature": col,
                "kind": "numeric",
                "train_impute_value": float(num_imputer.statistics_[idx]),
                "missing_indicator_created_on_train": has_ind,
            }
        )

    cat_pipe = preprocessor.named_transformers_["cat"]
    cat_imputer: SimpleImputer = cat_pipe.named_steps["imputer"]
    for idx, col in enumerate(categorical_cols):
        rows.append(
            {
                "feature": col,
                "kind": "categorical",
                "train_impute_value": str(cat_imputer.statistics_[idx]),
                "missing_indicator_created_on_train": False,
            }
        )

    return pd.DataFrame(rows), indicators_created


def select_f1_threshold(
    y_val: pd.Series | np.ndarray,
    y_prob_val: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Choose the F1-maximizing probability threshold strictly on validation data."""
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.asarray(y_prob_val, dtype=float)
    if y_arr.shape[0] != p_arr.shape[0] or y_arr.shape[0] == 0:
        raise ValueError("Validation labels and probabilities must be non-empty and equal length.")

    precisions, recalls, thresholds = precision_recall_curve(y_arr, p_arr)
    if len(thresholds) == 0:
        chosen_t = 0.50
    else:
        p_t = precisions[:-1]
        r_t = recalls[:-1]
        denom = p_t + r_t
        f1_vals = np.divide(
            2.0 * p_t * r_t,
            denom,
            out=np.zeros_like(denom, dtype=float),
            where=denom > 0.0,
        )
        best_idx = int(np.argmax(f1_vals))
        chosen_t = float(thresholds[best_idx])

    y_pred = (p_arr >= chosen_t).astype(int)
    return {
        "threshold": chosen_t,
        "val_f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "val_precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "val_recall": float(recall_score(y_arr, y_pred, zero_division=0)),
    }


def compute_binary_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    threshold: float,
    reference_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute primary discrimination, F1/confusion, and calibration metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if y_arr.shape[0] != p_arr.shape[0] or y_arr.shape[0] == 0:
        raise ValueError("Labels and probabilities must be non-empty and equal length.")

    y_pred_thr = (p_arr >= threshold).astype(int)
    y_pred_ref = (p_arr >= reference_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred_thr, labels=[0, 1]).ravel()

    return {
        "n_samples": int(len(y_arr)),
        "n_positives": int((y_arr == 1).sum()),
        "n_negatives": int((y_arr == 0).sum()),
        "base_rate": float(y_arr.mean()),
        "threshold": float(threshold),
        "reference_threshold": float(reference_threshold),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "pr_auc": float(average_precision_score(y_arr, p_arr)),
        "f1_at_threshold": float(f1_score(y_arr, y_pred_thr, zero_division=0)),
        "f1_at_050": float(f1_score(y_arr, y_pred_ref, zero_division=0)),
        "precision_at_threshold": float(precision_score(y_arr, y_pred_thr, zero_division=0)),
        "recall_at_threshold": float(recall_score(y_arr, y_pred_thr, zero_division=0)),
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr, labels=[0, 1])),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "accuracy_secondary_only": float(accuracy_score(y_arr, y_pred_thr)),
    }


def compute_calibration_bins(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, float]:
    """Compute equal-width probability calibration bins on [0, 1] and ECE."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if y_arr.shape[0] != p_arr.shape[0] or y_arr.shape[0] == 0:
        raise ValueError("Labels and probabilities must be non-empty and equal length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y_arr)
    ece = 0.0
    rows: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
            bracket = "]"
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
            bracket = ")"

        count = int(mask.sum())
        if count > 0:
            mean_pred = float(p_arr[mask].mean())
            obs_rate = float(y_arr[mask].mean())
            abs_gap = abs(mean_pred - obs_rate)
            ece += (count / n_total) * abs_gap
        else:
            mean_pred = float("nan")
            obs_rate = float("nan")
            abs_gap = float("nan")

        rows.append(
            {
                "bin_index": i + 1,
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "bin_range": f"[{lo:.1f}, {hi:.1f}{bracket}",
                "count": count,
                "share_pct": round(count / n_total * 100.0, 4),
                "mean_predicted_prob": mean_pred,
                "observed_default_rate": obs_rate,
                "abs_calibration_gap": abs_gap,
            }
        )

    return pd.DataFrame(rows), float(ece)


def _parse_transformed_feature_name(
    transformed_name: str,
    categorical_cols: Sequence[str],
) -> tuple[str, str, str]:
    """Parse ColumnTransformer output name into (group, base_feature, category_level)."""
    if transformed_name.startswith("num__missingindicator_"):
        base = transformed_name[len("num__missingindicator_") :]
        return ("missing_indicator", base, "<MISSING_IND>")
    if transformed_name.startswith("num__"):
        base = transformed_name[len("num__") :]
        return ("numeric", base, "")
    if transformed_name.startswith("cat__"):
        rest = transformed_name[len("cat__") :]
        # Match longest known categorical feature prefix to avoid ambiguity with underscores.
        for col in sorted(categorical_cols, key=len, reverse=True):
            prefix = f"{col}_"
            if rest.startswith(prefix):
                cat_val = rest[len(prefix) :]
                return (f"one_hot ({col})", col, cat_val)
        return ("one_hot", rest, "")
    return ("other", transformed_name, "")


def extract_coefficients_table(
    model: LogisticRegression,
    feature_names: Sequence[str],
    categorical_cols: Sequence[str],
) -> pd.DataFrame:
    """Return sorted LogisticRegression coefficients with readable one-hot grouping."""
    coefs = np.asarray(model.coef_[0], dtype=float)
    if len(coefs) != len(feature_names):
        raise ValueError(
            f"Coefficient count ({len(coefs)}) != feature_names ({len(feature_names)})."
        )

    rows: list[dict[str, Any]] = []
    for name, coef in zip(feature_names, coefs):
        group, base_feat, cat_val = _parse_transformed_feature_name(str(name), categorical_cols)
        rows.append(
            {
                "transformed_feature": str(name),
                "feature_group": group,
                "base_feature": base_feat,
                "category_level": cat_val,
                "coef": float(coef),
                "abs_coef": abs(float(coef)),
                "odds_ratio": float(np.exp(np.clip(coef, -50.0, 50.0))),
                "direction": "positive (+risk)" if coef >= 0.0 else "negative (-risk)",
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("coef", ascending=False)
        .reset_index(drop=True)
    )


def summarize_one_hot_groups(coef_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize one-hot coefficients grouped by categorical feature with within-group spread."""
    ohe_df = coef_df.loc[coef_df["feature_group"].str.startswith("one_hot")].copy()
    if ohe_df.empty:
        return pd.DataFrame()
    group_means = ohe_df.groupby("base_feature")["coef"].transform("mean")
    ohe_df["coef_centered_within_group"] = ohe_df["coef"] - group_means
    return (
        ohe_df.sort_values(["base_feature", "coef"], ascending=[True, False])
        .loc[
            :,
            [
                "base_feature",
                "category_level",
                "transformed_feature",
                "coef",
                "coef_centered_within_group",
                "odds_ratio",
            ],
        ]
        .reset_index(drop=True)
    )


def check_coefficient_directions(
    coef_df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    """Flag numeric/domain-expected coefficient signs that run counter to naive priors."""
    key = dataset_name.strip().lower()
    if key == "lendingclub":
        expected = {
            "num__fico_mid": ("negative", "Higher FICO should reduce default risk"),
            "num__annual_inc": ("negative", "Higher income should reduce default risk"),
            "num__dti": ("positive", "Higher debt-to-income should raise default risk"),
            "num__term": ("positive", "60-month term typically has higher default than 36-month"),
            "num__inq_last_6mths": ("positive", "More recent credit inquiries should raise default risk"),
            "num__loan_amnt": ("positive", "Larger loan amount generally raises risk"),
            "num__delinq_2yrs": ("positive", "Recent delinquencies should raise risk"),
            "num__pub_rec": ("positive", "Public derogatory records should raise risk"),
            "num__pub_rec_bankruptcies": ("positive", "Prior bankruptcies should raise risk"),
            "num__chargeoff_within_12_mths": ("positive", "Recent charge-offs should raise risk"),
            "num__tax_liens": ("positive", "Tax liens should raise risk"),
            "num__missingindicator_mths_since_last_delinq": (
                "negative",
                "Missing usually indicates no prior delinquency, though collinearity with FICO can flip conditional sign",
            ),
        }
    elif key == "bondora":
        expected = {
            "num__IncomeTotal": ("negative", "Higher income should reduce default risk"),
            "num__AppliedAmount": ("positive", "Larger applied amount should raise default risk"),
            "num__LoanDuration": ("positive", "Longer duration should raise default risk"),
            "num__LiabilitiesTotal": ("positive", "Higher total liabilities should raise risk"),
            "num__DebtToIncome": ("positive", "Higher DTI should raise risk"),
            "num__FreeCash": ("negative", "More free cash should reduce risk"),
            "num__PreviousRepaymentsBeforeLoan": ("negative", "More prior repayments should reduce risk"),
            "num__AmountOfPreviousLoansBeforeLoan": ("positive", "Larger prior debt exposure raises risk if not offset by repayments"),
            "cat__NewCreditCustomer_True": ("positive", "New credit customers typically default more often than returning repaid borrowers"),
        }
    else:
        return pd.DataFrame()

    coef_lookup = coef_df.set_index("transformed_feature")["coef"].to_dict()
    rows: list[dict[str, Any]] = []
    for feat, (exp_sign, rationale) in expected.items():
        if feat not in coef_lookup:
            continue
        val = float(coef_lookup[feat])
        obs_sign = "positive" if val > 0 else ("negative" if val < 0 else "zero")
        matches = obs_sign == exp_sign
        rows.append(
            {
                "transformed_feature": feat,
                "coef": val,
                "expected_sign": exp_sign,
                "observed_sign": obs_sign,
                "matches_naive_prior": matches,
                "flag": "OK" if matches else "FLAG_COUNTERINTUITIVE",
                "note": rationale,
            }
        )
    return pd.DataFrame(rows)


def check_auc_leakage_gate(
    val_metrics: Mapping[str, Any],
    test_metrics: Mapping[str, Any],
    dataset_name: str,
    threshold: float = ROC_AUC_LEAKAGE_ALERT_THRESHOLD,
) -> dict[str, Any]:
    """Flag if ROC-AUC exceeds 0.85 on validation or test, signaling potential leakage."""
    val_auc = float(val_metrics["roc_auc"])
    test_auc = float(test_metrics["roc_auc"])
    flagged = val_auc > threshold or test_auc > threshold
    return {
        "dataset": dataset_name,
        "roc_auc_threshold": threshold,
        "val_roc_auc": val_auc,
        "test_roc_auc": test_auc,
        "leakage_alert_triggered": flagged,
        "status": "INVESTIGATE_LEAKAGE" if flagged else "PASS_BELOW_0.85",
    }


def run_dataset_pilot(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    dataset_name: str,
    target_name: str,
    split_spec: Mapping[str, tuple[int, int]],
    clip_quantiles: tuple[float, float] | None = DEFAULT_CLIP_QUANTILES,
    top_k_coefs: int = 10,
) -> dict[str, Any]:
    """Run full train-fit, val-threshold, test-evaluation pilot LogisticRegression pipeline."""
    key = dataset_name.strip().lower()
    if key == "lendingclub":
        assert_no_leakage_features(list(X.columns), "lendingclub")
        X_model = prepare_lendingclub_model_inputs(X)
        numeric_cols = LENDINGCLUB_NUMERIC_FEATURES
        categorical_cols = LENDINGCLUB_CATEGORICAL_FEATURES
    elif key == "bondora":
        assert_no_leakage_features(list(X.columns), "bondora")
        X_model = prepare_bondora_model_inputs(X)
        numeric_cols = BONDORA_NUMERIC_FEATURES
        categorical_cols = BONDORA_CATEGORICAL_FEATURES
    else:
        raise ValueError(f"Unknown dataset_name {dataset_name!r}")

    splits = make_temporal_splits(
        X_model, y, dates, split_spec=split_spec, dataset_name=dataset_name
    )

    preprocessor = build_pilot_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        clip_quantiles=clip_quantiles,
    )

    model = LogisticRegression(**PILOT_MODEL_PARAMS)

    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        # Fit preprocessing strictly on train only.
        X_train_t = preprocessor.fit_transform(splits.X_train)
        X_val_t = preprocessor.transform(splits.X_val)
        X_test_t = preprocessor.transform(splits.X_test)
        model.fit(X_train_t, splits.y_train)

    warning_messages = [
        f"{w.category.__name__}: {w.message}" for w in captured_warnings
    ]
    n_iter = int(np.max(model.n_iter_))
    converged = (n_iter < int(PILOT_MODEL_PARAMS["max_iter"])) and not any(
        "ConvergenceWarning" in msg for msg in warning_messages
    )

    feature_names_out = [str(name) for name in preprocessor.get_feature_names_out()]

    # Confirm no leakage feature entered transformed feature names.
    leakage_terms_lc = lc.FORBIDDEN_LEAKAGE_COLUMNS
    leakage_terms_bd = bd.FORBIDDEN_LEAKAGE_COLUMNS | frozenset(bd.REMOVED_FEATURES)
    forbidden_terms = leakage_terms_lc if key == "lendingclub" else leakage_terms_bd
    forbidden_prefixes = lc.FORBIDDEN_LEAKAGE_PREFIXES if key == "lendingclub" else bd.FORBIDDEN_LEAKAGE_PREFIXES
    for feat_name in feature_names_out:
        _, base_feat, _ = _parse_transformed_feature_name(feat_name, categorical_cols)
        if base_feat in forbidden_terms or any(base_feat.startswith(p) for p in forbidden_prefixes):
            raise AssertionError(f"Leakage feature {base_feat!r} entered transformed matrix!")

    y_prob_val = model.predict_proba(X_val_t)[:, 1]
    y_prob_test = model.predict_proba(X_test_t)[:, 1]

    # Select F1 threshold strictly on validation.
    val_threshold_info = select_f1_threshold(splits.y_val, y_prob_val)
    chosen_threshold = val_threshold_info["threshold"]

    val_metrics = compute_binary_metrics(splits.y_val, y_prob_val, threshold=chosen_threshold)
    test_metrics = compute_binary_metrics(splits.y_test, y_prob_test, threshold=chosen_threshold)

    val_calibration_df, val_ece = compute_calibration_bins(splits.y_val, y_prob_val, n_bins=10)
    test_calibration_df, test_ece = compute_calibration_bins(splits.y_test, y_prob_test, n_bins=10)
    val_metrics["ece"] = val_ece
    test_metrics["ece"] = test_ece

    metrics_rows = []
    for split_lbl, m in [("validation", val_metrics), ("test", test_metrics)]:
        metrics_rows.append(
            {
                "dataset": dataset_name,
                "target": target_name,
                "split": split_lbl,
                "n_samples": m["n_samples"],
                "base_rate": m["base_rate"],
                "val_chosen_threshold": m["threshold"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "f1_at_val_threshold": m["f1_at_threshold"],
                "f1_at_050": m["f1_at_050"],
                "precision_at_val_threshold": m["precision_at_threshold"],
                "recall_at_val_threshold": m["recall_at_threshold"],
                "brier_score": m["brier_score"],
                "log_loss": m["log_loss"],
                "ece": m["ece"],
                "tn": m["tn"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"],
                "accuracy_secondary_only": m["accuracy_secondary_only"],
            }
        )
    metrics_table = pd.DataFrame(metrics_rows)

    coef_df = extract_coefficients_table(model, feature_names_out, categorical_cols)
    top_pos_df = (
        coef_df.loc[coef_df["coef"] > 0]
        .sort_values("coef", ascending=False)
        .head(top_k_coefs)
        .reset_index(drop=True)
    )
    top_neg_df = (
        coef_df.loc[coef_df["coef"] < 0]
        .sort_values("coef", ascending=True)
        .head(top_k_coefs)
        .reset_index(drop=True)
    )
    ohe_grouped_df = summarize_one_hot_groups(coef_df)
    coef_sanity_df = check_coefficient_directions(coef_df, dataset_name)
    auc_gate = check_auc_leakage_gate(val_metrics, test_metrics, dataset_name)

    clipping_bounds_df = extract_clipping_bounds(preprocessor, numeric_cols)
    imputation_summary_df, indicators_created = extract_imputation_summary(
        preprocessor, numeric_cols, categorical_cols
    )

    sanity_checks = {
        "dataset": dataset_name,
        "target_name": target_name,
        "raw_input_feature_count": int(X.shape[1]),
        "transformed_feature_count": len(feature_names_out),
        "leakage_features_present": False,
        "preprocessing_fitted_on_train_only": True,
        "threshold_selected_on_validation_only": True,
        "test_years_excluded_from_fit_and_threshold": splits.split_years["test"],
        "censored_years_excluded": splits.split_years["excluded"],
        "n_iter": n_iter,
        "converged": converged,
        "warnings": warning_messages,
        "missing_indicators_created_on_train": indicators_created,
        "auc_leakage_gate": auc_gate,
        "n_counterintuitive_coef_flags": int(
            (coef_sanity_df["flag"] == "FLAG_COUNTERINTUITIVE").sum()
        )
        if not coef_sanity_df.empty
        else 0,
    }

    return {
        "dataset_name": dataset_name,
        "target_name": target_name,
        "splits": splits,
        "split_summary": splits.split_summary,
        "excluded_censored_summary": splits.excluded_censored_summary,
        "preprocessor": preprocessor,
        "model": model,
        "intercept": float(model.intercept_[0]),
        "feature_names_out": feature_names_out,
        "clipping_bounds": clipping_bounds_df,
        "imputation_summary": imputation_summary_df,
        "val_threshold_info": val_threshold_info,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "metrics_table": metrics_table,
        "validation_calibration_table": val_calibration_df,
        "test_calibration_table": test_calibration_df,
        "val_ece": val_ece,
        "test_ece": test_ece,
        "coefficients_table": coef_df,
        "top_positive_coefficients": top_pos_df,
        "top_negative_coefficients": top_neg_df,
        "one_hot_grouped_summary": ohe_grouped_df,
        "coefficient_direction_checks": coef_sanity_df,
        "sanity_checks": sanity_checks,
    }
