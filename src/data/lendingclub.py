"""Reusable target construction and core-24 feature preparation for LendingClub."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = Path("data/raw/lendingclub/accepted_2007_to_2018Q4.csv")

TARGET_COL = "target"

# Canonical resolved loan_status mappings.
DEFAULT_STATUSES: tuple[str, ...] = (
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
)

FULLY_PAID_STATUSES: tuple[str, ...] = (
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
)

# Normalized keys (case/whitespace/colon-spacing insensitive) for exact/near-exact variants.
_CANONICAL_DEFAULT_KEYS = frozenset(
    re.sub(r"\s*:\s*", ":", " ".join(s.split())).lower() for s in DEFAULT_STATUSES
)
_CANONICAL_PAID_KEYS = frozenset(
    re.sub(r"\s*:\s*", ":", " ".join(s.split())).lower() for s in FULLY_PAID_STATUSES
)

# Core 24 application-time model features ONLY (no mort_acc, no leakage fields).
CORE_FEATURES: tuple[str, ...] = (
    # Loan request (3)
    "loan_amnt",
    "term",
    "purpose",
    # Borrower profile (5)
    "annual_inc",
    "emp_length",
    "home_ownership",
    "verification_status",
    "dti",
    # Credit history (14)
    "fico_mid",
    "credit_history_months",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "pub_rec",
    "pub_rec_bankruptcies",
    "delinq_2yrs",
    "mths_since_last_delinq",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "chargeoff_within_12_mths",
    "tax_liens",
    "tot_cur_bal",
    # Revolving credit (2)
    "revol_bal",
    "revol_util",
)

DERIVED_FEATURES: tuple[str, ...] = ("fico_mid", "credit_history_months")
RAW_CORE_FEATURES: tuple[str, ...] = tuple(
    col for col in CORE_FEATURES if col not in DERIVED_FEATURES
)

DERIVED_SOURCE_COLUMNS: tuple[str, ...] = (
    "fico_range_low",
    "fico_range_high",
    "earliest_cr_line",
    "issue_d",
)

FILTER_AND_TARGET_COLUMNS: tuple[str, ...] = ("loan_status", "application_type")

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    RAW_CORE_FEATURES + DERIVED_SOURCE_COLUMNS + FILTER_AND_TARGET_COLUMNS
)

CATEGORICAL_CORE_FEATURES: tuple[str, ...] = (
    "term",
    "purpose",
    "home_ownership",
    "verification_status",
    "emp_length",
)

EXTENDED_TIER_FEATURES: tuple[str, ...] = ("mort_acc",)

FORBIDDEN_LEAKAGE_PREFIXES: tuple[str, ...] = (
    "sec_app_",
    "hardship_",
    "settlement_",
)

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        # Target & filtering/date/identifier fields
        "loan_status",
        "target",
        "issue_d",
        "earliest_cr_line",
        "fico_range_low",
        "fico_range_high",
        "application_type",
        "id",
        "member_id",
        "url",
        # Pricing / platform-assigned grades / installment / funded amounts
        "grade",
        "sub_grade",
        "int_rate",
        "installment",
        "funded_amnt",
        "funded_amnt_inv",
        "initial_list_status",
        "policy_code",
        "disbursement_method",
        # Post-origination payment, balance, recovery, credit-pull fields
        "pymnt_plan",
        "out_prncp",
        "out_prncp_inv",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "last_credit_pull_d",
        "last_fico_range_high",
        "last_fico_range_low",
        "debt_settlement_flag",
        "debt_settlement_flag_date",
        "payment_plan_start_date",
        "orig_projected_additional_accrued_interest",
        "deferral_term",
        # Free text / geographic / joint fields
        "emp_title",
        "desc",
        "title",
        "zip_code",
        "addr_state",
        "annual_inc_joint",
        "dti_joint",
        "verification_status_joint",
        "revol_bal_joint",
        # Extended tier explicitly excluded from core 24
        "mort_acc",
    }
)


def _normalize_status_key(value: Any) -> str | None:
    """Normalize loan_status strings for matching spacing variants without altering raw text."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*:\s*", ":", text)
    return text.lower()


def compute_sha256(path: Path | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-compute SHA256 hex digest of a local file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_raw_file(
    path: Path | str = DEFAULT_CSV_PATH, compute_hash: bool = True
) -> dict[str, Any]:
    """Return file metadata and header column list without loading full rows."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"LendingClub CSV not found: {file_path}")
    header_cols = pd.read_csv(file_path, nrows=0).columns.tolist()
    info: dict[str, Any] = {
        "filename": file_path.name,
        "path": str(file_path.resolve()),
        "size_bytes": file_path.stat().st_size,
        "n_cols_full": len(header_cols),
        "header_columns": header_cols,
    }
    if compute_hash:
        info["sha256"] = compute_sha256(file_path)
    return info


def load_lendingclub_raw(
    path: Path | str = DEFAULT_CSV_PATH,
    usecols: Sequence[str] | None = REQUIRED_RAW_COLUMNS,
) -> pd.DataFrame:
    """Load the LendingClub accepted-loans CSV safely with column validation."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"LendingClub CSV not found: {file_path}")
    header_cols = set(pd.read_csv(file_path, nrows=0).columns.tolist())
    if usecols is not None:
        missing_cols = [col for col in usecols if col not in header_cols]
        if missing_cols:
            raise ValueError(f"Missing expected columns in {file_path}: {missing_cols}")
        return pd.read_csv(file_path, usecols=list(usecols), low_memory=False)
    return pd.read_csv(file_path, low_memory=False)


def parse_lc_month_year(series: pd.Series) -> pd.Series:
    """Parse LendingClub month-year strings (e.g. 'Dec-2015') into datetimes."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    parsed = pd.to_datetime(series, format="%b-%Y", errors="coerce")
    fallback_mask = series.notna() & parsed.isna()
    if fallback_mask.any():
        fallback = pd.to_datetime(
            series.loc[fallback_mask], format="mixed", errors="coerce"
        ).astype(parsed.dtype)
        parsed = parsed.copy()
        parsed.loc[fallback_mask] = fallback
    return parsed


def map_loan_status_to_target(loan_status: pd.Series) -> pd.Series:
    """Map resolved loan_status values to 1.0 (default) or 0.0 (fully paid), else NaN."""
    unique_values = loan_status.dropna().unique().tolist()
    value_map: dict[Any, float] = {}
    for val in unique_values:
        key = _normalize_status_key(val)
        if key in _CANONICAL_DEFAULT_KEYS:
            value_map[val] = 1.0
        elif key in _CANONICAL_PAID_KEYS:
            value_map[val] = 0.0
    mapped = loan_status.map(value_map)
    return mapped.astype("float64")


def summarize_loan_statuses(loan_status: pd.Series) -> pd.DataFrame:
    """Return exact observed loan_status strings, counts, shares, and target bucket."""
    counts = loan_status.value_counts(dropna=False)
    total = len(loan_status)
    rows: list[dict[str, Any]] = []
    for raw_val, count in counts.items():
        key = _normalize_status_key(raw_val)
        if key in _CANONICAL_DEFAULT_KEYS:
            bucket = "default (1)"
        elif key in _CANONICAL_PAID_KEYS:
            bucket = "fully_paid (0)"
        else:
            bucket = "excluded"
        rows.append(
            {
                "loan_status": "<MISSING>" if pd.isna(raw_val) else str(raw_val),
                "count": int(count),
                "pct": round((int(count) / total * 100.0) if total else 0.0, 4),
                "target_bucket": bucket,
            }
        )
    return pd.DataFrame(rows)


def compute_fico_mid(df: pd.DataFrame) -> pd.Series:
    """Derive fico_mid = (fico_range_low + fico_range_high) / 2."""
    low = pd.to_numeric(df["fico_range_low"], errors="coerce")
    high = pd.to_numeric(df["fico_range_high"], errors="coerce")
    return (low + high) / 2.0


def compute_credit_history_months(df: pd.DataFrame) -> pd.Series:
    """Derive credit_history_months from earliest_cr_line to issue_d in whole months."""
    issue_dt = parse_lc_month_year(df["issue_d"])
    earliest_dt = parse_lc_month_year(df["earliest_cr_line"])
    months = (issue_dt.dt.year - earliest_dt.dt.year) * 12 + (
        issue_dt.dt.month - earliest_dt.dt.month
    )
    return months.astype("float64")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with derived core features fico_mid and credit_history_months."""
    out = df.copy()
    out["fico_mid"] = compute_fico_mid(out)
    out["credit_history_months"] = compute_credit_history_months(out)
    return out


def validate_feature_columns(feature_cols: Sequence[str] = CORE_FEATURES) -> None:
    """Validate that the feature list matches the exact non-leaky 24 core features."""
    cols = list(feature_cols)
    if len(cols) != 24:
        raise ValueError(f"Expected exactly 24 core features, found {len(cols)}: {cols}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"Duplicate feature columns found: {cols}")
    for col in cols:
        if col in FORBIDDEN_LEAKAGE_COLUMNS or col.startswith(FORBIDDEN_LEAKAGE_PREFIXES):
            raise ValueError(f"Leakage or non-core feature detected: {col}")
    if tuple(cols) != CORE_FEATURES:
        raise ValueError(
            f"Feature list does not match CORE_FEATURES: {cols} != {list(CORE_FEATURES)}"
        )


def filter_resolved_loans(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map loan_status to binary target and drop unresolved/missing loan_status rows."""
    status_table = summarize_loan_statuses(df["loan_status"])
    mapped_target = map_loan_status_to_target(df["loan_status"])
    resolved_mask = mapped_target.notna()

    resolved = df.loc[resolved_mask].copy()
    resolved[TARGET_COL] = mapped_target.loc[resolved_mask].astype("int64")

    n_total = len(df)
    n_resolved = len(resolved)
    n_defaults = int((resolved[TARGET_COL] == 1).sum())
    n_fully_paid = int((resolved[TARGET_COL] == 0).sum())

    matched_default_strings = status_table.loc[
        status_table["target_bucket"] == "default (1)", "loan_status"
    ].tolist()
    matched_paid_strings = status_table.loc[
        status_table["target_bucket"] == "fully_paid (0)", "loan_status"
    ].tolist()
    excluded_rows = status_table.loc[status_table["target_bucket"] == "excluded"]
    excluded_counts = dict(zip(excluded_rows["loan_status"], excluded_rows["count"]))

    summary: dict[str, Any] = {
        "n_raw_rows": n_total,
        "n_resolved": n_resolved,
        "n_excluded_unresolved": n_total - n_resolved,
        "n_defaults": n_defaults,
        "n_fully_paid": n_fully_paid,
        "default_rate": (n_defaults / n_resolved) if n_resolved else float("nan"),
        "matched_default_strings": matched_default_strings,
        "matched_fully_paid_strings": matched_paid_strings,
        "excluded_status_counts": excluded_counts,
        "status_table": status_table,
    }
    return resolved, summary


def filter_individual_applications(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep Individual applications only and report pre-filter counts and rows removed."""
    app_counts_series = df["application_type"].value_counts(dropna=False)
    app_counts = {
        ("<MISSING>" if pd.isna(k) else str(k)): int(v)
        for k, v in app_counts_series.items()
    }
    keep_mask = df["application_type"].astype("string").str.strip().eq("Individual").fillna(False)
    filtered = df.loc[keep_mask].copy()

    n_before = len(df)
    n_after = len(filtered)
    summary: dict[str, Any] = {
        "application_type_counts_before": app_counts,
        "n_before_individual_filter": n_before,
        "n_after_individual_filter": n_after,
        "n_removed_by_individual_filter": n_before - n_after,
    }
    return filtered, summary


def summarize_missingness(
    df: pd.DataFrame, feature_cols: Sequence[str] = CORE_FEATURES
) -> pd.DataFrame:
    """Compute missing counts, percentages, and dtypes for selected features."""
    n_rows = len(df)
    records = []
    for col in feature_cols:
        missing_count = int(df[col].isna().sum())
        records.append(
            {
                "feature": col,
                "dtype": str(df[col].dtype),
                "missing_count": missing_count,
                "missing_pct": round((missing_count / n_rows * 100.0) if n_rows else 0.0, 4),
            }
        )
    return (
        pd.DataFrame(records)
        .sort_values(["missing_count", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def summarize_categoricals(
    df: pd.DataFrame, cat_cols: Sequence[str] = CATEGORICAL_CORE_FEATURES
) -> dict[str, pd.DataFrame]:
    """Compute value counts and percentages for categorical core features."""
    tables: dict[str, pd.DataFrame] = {}
    n_rows = len(df)
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        tables[col] = pd.DataFrame(
            {
                "value": ["<MISSING>" if pd.isna(k) else str(k) for k in vc.index],
                "count": [int(v) for v in vc.values],
                "pct": [round((int(v) / n_rows * 100.0) if n_rows else 0.0, 4) for v in vc.values],
            }
        )
    return tables


def summarize_by_issue_year(
    issue_d: pd.Series,
    target: pd.Series,
    all_individual_issue_d: pd.Series | None = None,
) -> pd.DataFrame:
    """Summarize resolved count, defaults, default rate, and optional censoring by issue year."""
    issue_dt = parse_lc_month_year(issue_d)
    frame = pd.DataFrame(
        {
            "issue_year": issue_dt.dt.year.astype("Int64"),
            TARGET_COL: target.astype("int64"),
        }
    )
    grouped = (
        frame.groupby("issue_year", dropna=False)
        .agg(
            resolved_count=(TARGET_COL, "count"),
            defaults=(TARGET_COL, "sum"),
            fully_paid=(TARGET_COL, lambda s: int((s == 0).sum())),
            default_rate=(TARGET_COL, "mean"),
        )
        .reset_index()
        .sort_values("issue_year")
    )
    grouped["default_rate_pct"] = (grouped["default_rate"] * 100.0).round(2)

    if all_individual_issue_d is not None:
        all_years = parse_lc_month_year(all_individual_issue_d).dt.year.astype("Int64")
        all_counts = (
            all_years.value_counts(dropna=False)
            .rename_axis("issue_year")
            .reset_index(name="all_individual_count")
        )
        grouped = grouped.merge(all_counts, on="issue_year", how="left")
        grouped["resolved_share_pct"] = (
            grouped["resolved_count"] / grouped["all_individual_count"] * 100.0
        ).round(2)

    return grouped


def prepare_lendingclub_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Run full target-building, Individual filtering, derived features, and core-24 selection."""
    validate_feature_columns(CORE_FEATURES)

    raw_issue_dt = parse_lc_month_year(df["issue_d"])
    raw_app_counts = {
        ("<MISSING>" if pd.isna(k) else str(k)): int(v)
        for k, v in df["application_type"].value_counts(dropna=False).items()
    }
    all_individual_mask = (
        df["application_type"].astype("string").str.strip().eq("Individual").fillna(False)
    )
    all_individual_issue_d = df.loc[all_individual_mask, "issue_d"]

    resolved_df, target_summary = filter_resolved_loans(df)
    filtered_df, ind_summary = filter_individual_applications(resolved_df)
    prepared_df = add_derived_features(filtered_df)

    X = prepared_df.loc[:, list(CORE_FEATURES)].copy()
    y = prepared_df[TARGET_COL].astype("int64").copy()
    issue_d_filtered = prepared_df["issue_d"].copy()

    n_filtered = len(X)
    n_defaults_filtered = int((y == 1).sum())
    n_paid_filtered = int((y == 0).sum())

    summary: dict[str, Any] = {
        "raw_shape": (int(df.shape[0]), int(df.shape[1])),
        "raw_issue_d_missing_or_unparseable": int(raw_issue_dt.isna().sum()),
        "raw_issue_d_non_null_unparseable": int((df["issue_d"].notna() & raw_issue_dt.isna()).sum()),
        "raw_issue_d_min": None if raw_issue_dt.dropna().empty else str(raw_issue_dt.min().date()),
        "raw_issue_d_max": None if raw_issue_dt.dropna().empty else str(raw_issue_dt.max().date()),
        "raw_application_type_counts": raw_app_counts,
        **target_summary,
        **ind_summary,
        "n_final": n_filtered,
        "n_defaults_final": n_defaults_filtered,
        "n_fully_paid_final": n_paid_filtered,
        "default_rate_final": (n_defaults_filtered / n_filtered) if n_filtered else float("nan"),
        "missingness_table": summarize_missingness(X, CORE_FEATURES),
        "categorical_tables": summarize_categoricals(X, CATEGORICAL_CORE_FEATURES),
        "issue_year_table": summarize_by_issue_year(
            issue_d_filtered, y, all_individual_issue_d=all_individual_issue_d
        ),
        "filtered_issue_d": issue_d_filtered,
    }
    return X, y, summary
