"""Reusable target construction, feature selection, and sentinel handling for Bondora."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = Path("data/raw/bondora/LoanData.csv")

# Two explicit target definitions to avoid conflating Bondora ever-default with
# LendingClub final-outcome targets (Charged Off vs. Fully Paid):
# - target_ever_default:
#     1 = DefaultDate present (including cured Repaid, Current, or Late with DefaultDate)
#     0 = Status == "Repaid" and DefaultDate missing
#     excluded = Current/Late without DefaultDate, missing/blank Status
# - target_final_status (sensitivity / terminal-outcome target):
#     1 = Status == "Late" and DefaultDate present
#     0 = Status == "Repaid" (whether DefaultDate is present or missing)
#     excluded = all Current, Late without DefaultDate, missing/blank Status
TARGET_EVER_DEFAULT_COL = "target_ever_default"
TARGET_FINAL_STATUS_COL = "target_final_status"
TARGET_COL = TARGET_EVER_DEFAULT_COL
TARGET_COLUMNS: tuple[str, ...] = (
    TARGET_EVER_DEFAULT_COL,
    TARGET_FINAL_STATUS_COL,
)

DATE_COL = "LoanDate"
REPAID_STATUS = "Repaid"
LATE_STATUS = "Late"
CURRENT_STATUS = "Current"
EXCLUDED_UNRESOLVED_STATUSES: tuple[str, ...] = (CURRENT_STATUS, LATE_STATUS)

# Removed from Bondora model feature list due to fairness/proxy risk, weak utility,
# or extreme unknown rate (OccupationArea is -1/unknown for ~85% of filtered rows).
REMOVED_FEATURES: tuple[str, ...] = (
    "Age",
    "Gender",
    "Country",
    "LanguageCode",
    "ApplicationSignedHour",
    "ApplicationSignedWeekday",
    "OccupationArea",
)

# Candidate application-time fields to verify against the raw CSV header before adding.
CANDIDATE_APPLICATION_FEATURES: tuple[str, ...] = (
    "UseOfLoan",
    "EmploymentStatus",
    "WorkExperience",
    "NrOfDependants",
)

# Primary Bondora application-time feature set (17 features; not forced to 24).
PRIMARY_FEATURES: tuple[str, ...] = (
    # Loan request (3)
    "AppliedAmount",
    "LoanDuration",
    "RefinanceLiabilities",
    # Borrower profile & verification (4)
    "Education",
    "EmploymentDurationCurrentEmployer",
    "HomeOwnershipType",
    "VerificationType",
    # Income, cashflow & liabilities (5)
    "IncomeTotal",
    "DebtToIncome",
    "FreeCash",
    "ExistingLiabilities",
    "LiabilitiesTotal",
    # Prior Bondora history (5)
    "NewCreditCustomer",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
)

# Alias kept for cross-module symmetry with src.data.lendingclub.CORE_FEATURES.
CORE_FEATURES: tuple[str, ...] = PRIMARY_FEATURES

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "Education",
    "EmploymentDurationCurrentEmployer",
    "HomeOwnershipType",
    "VerificationType",
    "NewCreditCustomer",
)
CATEGORICAL_CORE_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES

# Per-column unknown sentinel codes converted to missing (NaN):
# - Education: valid codes are 1..5; -1 (unknown) and 0 (not set in early rows) are unknown.
# - HomeOwnershipType: 0 means Homeless (valid category, NOT sentinel); only -1 is unknown.
# - VerificationType: valid codes are 1..4; 0 means Not set.
SENTINEL_MISSING_MAP: dict[str, tuple[int | float, ...]] = {
    "Education": (-1, 0),
    "HomeOwnershipType": (-1,),
    "VerificationType": (0,),
}

# Country-specific bureau scores: extended tier only (excluded from primary feature matrix).
EXTENDED_TIER_FEATURES: tuple[str, ...] = (
    "CreditScoreEeMini",
    "CreditScoreEsMicroL",
    "CreditScoreEsEquifaxRisk",
    "CreditScoreFiAsiakasTietoRiskGrade",
)

FILTER_AND_TARGET_COLUMNS: tuple[str, ...] = (
    "Status",
    "DefaultDate",
    "LoanCancelled",
    DATE_COL,
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = PRIMARY_FEATURES + FILTER_AND_TARGET_COLUMNS

FORBIDDEN_LEAKAGE_PREFIXES: tuple[str, ...] = (
    "Planned",
    "Principal",
    "InterestAndPenalty",
    "ActiveLate",
    "WorseLate",
    "Bids",
)

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        # Target / filter / date / identifiers
        "Status",
        "DefaultDate",
        "target",
        TARGET_EVER_DEFAULT_COL,
        TARGET_FINAL_STATUS_COL,
        "LoanCancelled",
        "LoanDate",
        "LoanApplicationStartedDate",
        "ListedOnUTC",
        "BiddingStartedOn",
        "LoanId",
        "LoanNumber",
        # Pricing / platform grade / model scores (LC grade/int_rate analogues)
        "Interest",
        "Rating",
        "ProbabilityOfDefault",
        "ExpectedLoss",
        "ExpectedReturn",
        "LossGivenDefault",
        "ModelVersion",
        "Amount",  # funded amount; use AppliedAmount
        "MonthlyPayment",  # depends on Interest/duration pricing
        "MonthlyPaymentDay",
        # Post-origination / recovery / schedule / balance
        "ContractEndDate",
        "FirstPaymentDate",
        "MaturityDate_Original",
        "MaturityDate_Last",
        "ActiveScheduleFirstPaymentReached",
        "LastPaymentOn",
        "CurrentDebtDaysPrimary",
        "DebtOccuredOn",
        "CurrentDebtDaysSecondary",
        "DebtOccuredOnForSecondary",
        "PrincipalOverdueBySchedule",
        "PlannedPrincipalTillDate",
        "PlannedInterestTillDate",
        "PlannedPrincipalPostDefault",
        "PlannedInterestPostDefault",
        "EAD1",
        "EAD2",
        "PrincipalRecovery",
        "InterestRecovery",
        "RecoveryStage",
        "StageActiveSince",
        "Restructured",
        "ActiveLateCategory",
        "WorseLateCategory",
        "ActiveLateLastPaymentCategory",
        "PrincipalPaymentsMade",
        "InterestAndPenaltyPaymentsMade",
        "PrincipalWriteOffs",
        "InterestAndPenaltyWriteOffs",
        "PrincipalBalance",
        "InterestAndPenaltyBalance",
        "GracePeriodStart",
        "GracePeriodEnd",
        "NextPaymentDate",
        "NextPaymentNr",
        "NrOfScheduledPayments",
        "ReScheduledOn",
        "PrincipalDebtServicingCost",
        "InterestAndPenaltyDebtServicingCost",
        "PreviousEarlyRepaymentsBeforeLoan",  # extreme missingness; not in primary features
        # Extended country scores
        "CreditScoreEeMini",
        "CreditScoreEsMicroL",
        "CreditScoreEsEquifaxRisk",
        "CreditScoreFiAsiakasTietoRiskGrade",
        # Bid marketplace fields
        "BidsPortfolioManager",
        "BidsApi",
        "BidsManual",
    }
)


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
        raise FileNotFoundError(f"Bondora CSV not found: {file_path}")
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


def check_candidate_columns(
    header_columns: Sequence[str],
    candidates: Sequence[str] = CANDIDATE_APPLICATION_FEATURES,
) -> pd.DataFrame:
    """Check whether optional candidate application-time columns exist in the raw CSV header."""
    header_set = set(header_columns)
    rows = []
    for col in candidates:
        exists = col in header_set
        rows.append(
            {
                "candidate_column": col,
                "exists_in_raw_csv": exists,
                "status": "added_to_primary" if exists else "not_in_csv_skipped",
            }
        )
    return pd.DataFrame(rows)


def load_bondora_raw(
    path: Path | str = DEFAULT_CSV_PATH,
    usecols: Sequence[str] | None = REQUIRED_RAW_COLUMNS,
) -> pd.DataFrame:
    """Load the Bondora LoanData CSV safely with column validation."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Bondora CSV not found: {file_path}")
    header_cols = set(pd.read_csv(file_path, nrows=0).columns.tolist())
    if usecols is not None:
        missing_cols = [col for col in usecols if col not in header_cols]
        if missing_cols:
            raise ValueError(f"Missing expected columns in {file_path}: {missing_cols}")
        return pd.read_csv(file_path, usecols=list(usecols), low_memory=False)
    return pd.read_csv(file_path, low_memory=False)


def parse_bondora_datetime(series: pd.Series) -> pd.Series:
    """Parse Bondora datetime strings (date-only and ISO-8601) into datetimes."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, format="mixed", errors="coerce")


def _normalize_status_series(status: pd.Series) -> pd.Series:
    """Strip whitespace from Status values and treat empty/blank strings as missing."""
    norm = status.astype("string").str.strip()
    return norm.mask(norm.eq(""), pd.NA)


def _is_present(series: pd.Series) -> pd.Series:
    """Return boolean mask for non-missing, non-blank values."""
    present = series.notna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        stripped = series.astype("string").str.strip()
        present = present & stripped.ne("").fillna(False)
    return present.fillna(False)


def _validate_target_name(target_name: str) -> None:
    if target_name not in TARGET_COLUMNS:
        raise ValueError(
            f"Unknown target_name {target_name!r}; expected one of {TARGET_COLUMNS}."
        )


def map_bondora_to_target_ever_default(
    status: pd.Series, default_date: pd.Series
) -> pd.Series:
    """Map Status/DefaultDate to ever-default binary target (1.0, 0.0, or NaN).

    Rules:
    - 1.0 = DefaultDate present (including Repaid/Current/Late with DefaultDate)
    - 0.0 = Status == "Repaid" and DefaultDate missing
    - NaN = Current/Late without DefaultDate, or missing/blank Status
    """
    has_default_date = _is_present(default_date)
    status_norm = _normalize_status_series(status)
    repaid = status_norm.eq(REPAID_STATUS).fillna(False) & ~has_default_date

    mapped = pd.Series(np.nan, index=status.index, dtype="float64")
    mapped = mapped.mask(has_default_date, 1.0)
    mapped = mapped.mask(repaid, 0.0)
    return mapped


def map_bondora_to_target_final_status(
    status: pd.Series, default_date: pd.Series
) -> pd.Series:
    """Map Status/DefaultDate to final-outcome sensitivity target (1.0, 0.0, or NaN).

    Rules:
    - 1.0 = Status == "Late" and DefaultDate present
    - 0.0 = Status == "Repaid" (whether DefaultDate is present or missing)
    - NaN = all Current, Late without DefaultDate, or missing/blank Status
    """
    has_default_date = _is_present(default_date)
    status_norm = _normalize_status_series(status)
    is_late_default = status_norm.eq(LATE_STATUS).fillna(False) & has_default_date
    is_repaid = status_norm.eq(REPAID_STATUS).fillna(False)

    mapped = pd.Series(np.nan, index=status.index, dtype="float64")
    mapped = mapped.mask(is_late_default, 1.0)
    mapped = mapped.mask(is_repaid, 0.0)
    return mapped


def map_bondora_to_target(
    status: pd.Series,
    default_date: pd.Series,
    target_name: str = TARGET_EVER_DEFAULT_COL,
) -> pd.Series:
    """Dispatch target mapping to `target_ever_default` or `target_final_status`."""
    _validate_target_name(target_name)
    if target_name == TARGET_EVER_DEFAULT_COL:
        return map_bondora_to_target_ever_default(status, default_date)
    return map_bondora_to_target_final_status(status, default_date)


def _bucket_label_from_mapped(val: float) -> str:
    if pd.isna(val):
        return "excluded"
    return "default (1)" if val == 1.0 else "repaid (0)"


def summarize_status_default_outcomes(
    status: pd.Series, default_date: pd.Series
) -> pd.DataFrame:
    """Return Status × DefaultDate counts with bucket labels for both target definitions."""
    status_norm = _normalize_status_series(status)
    status_label = status_norm.fillna("<MISSING>")
    default_present = _is_present(default_date)
    default_flag = default_present.map(
        {True: "DefaultDate present", False: "DefaultDate missing"}
    )

    frame = pd.DataFrame(
        {
            "Status": status_label,
            "default_date_presence": default_flag,
            "ever_default_val": map_bondora_to_target_ever_default(status, default_date),
            "final_status_val": map_bondora_to_target_final_status(status, default_date),
        }
    )
    grouped = (
        frame.groupby(["Status", "default_date_presence"], dropna=False)
        .agg(
            count=("Status", "size"),
            ever_default_val=("ever_default_val", "first"),
            final_status_val=("final_status_val", "first"),
        )
        .reset_index()
        .sort_values(["Status", "default_date_presence"])
        .reset_index(drop=True)
    )
    total = int(grouped["count"].sum())
    grouped["pct"] = [
        round((int(c) / total * 100.0) if total else 0.0, 4) for c in grouped["count"]
    ]
    grouped["target_ever_default_bucket"] = grouped["ever_default_val"].map(
        _bucket_label_from_mapped
    )
    grouped["target_final_status_bucket"] = grouped["final_status_val"].map(
        _bucket_label_from_mapped
    )
    return grouped.drop(columns=["ever_default_val", "final_status_val"])


def validate_feature_columns(feature_cols: Sequence[str] = PRIMARY_FEATURES) -> None:
    """Validate that the feature list matches the exact non-leaky primary Bondora features."""
    cols = list(feature_cols)
    if len(set(cols)) != len(cols):
        raise ValueError(f"Duplicate feature columns found: {cols}")
    removed_set = frozenset(REMOVED_FEATURES)
    for col in cols:
        if col in removed_set:
            raise ValueError(f"Removed fairness/weak/high-unknown feature detected: {col}")
        if col in FORBIDDEN_LEAKAGE_COLUMNS or col.startswith(FORBIDDEN_LEAKAGE_PREFIXES):
            raise ValueError(f"Leakage or non-model feature detected: {col}")
    if len(cols) != len(PRIMARY_FEATURES) or tuple(cols) != PRIMARY_FEATURES:
        raise ValueError(
            f"Feature list does not match PRIMARY_FEATURES ({len(PRIMARY_FEATURES)} cols): "
            f"{cols} != {list(PRIMARY_FEATURES)}"
        )


def filter_resolved_loans(
    df: pd.DataFrame, target_name: str = TARGET_EVER_DEFAULT_COL
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map Status/DefaultDate to the chosen binary target and drop unresolved rows."""
    _validate_target_name(target_name)
    outcome_table = summarize_status_default_outcomes(df["Status"], df["DefaultDate"])
    mapped_target = map_bondora_to_target(
        df["Status"], df["DefaultDate"], target_name=target_name
    )
    resolved_mask = mapped_target.notna()

    resolved = df.loc[resolved_mask].copy()
    resolved[target_name] = mapped_target.loc[resolved_mask].astype("int64")

    n_total = len(df)
    n_resolved = len(resolved)
    n_defaults = int((resolved[target_name] == 1).sum())
    n_repaid = int((resolved[target_name] == 0).sum())

    bucket_col = f"{target_name}_bucket"
    excluded_rows = outcome_table.loc[outcome_table[bucket_col] == "excluded"]
    excluded_counts = {
        f"{row['Status']} | {row['default_date_presence']}": int(row["count"])
        for _, row in excluded_rows.iterrows()
    }

    summary: dict[str, Any] = {
        "target_name": target_name,
        "n_raw_rows": n_total,
        "n_resolved": n_resolved,
        "n_excluded_unresolved": n_total - n_resolved,
        "n_defaults": n_defaults,
        "n_repaid": n_repaid,
        "default_rate": (n_defaults / n_resolved) if n_resolved else float("nan"),
        "excluded_outcome_counts": excluded_counts,
        "outcome_table": outcome_table,
    }
    return resolved, summary


def filter_active_loans(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop cancelled loans (`LoanCancelled == True`); keep False/missing as active."""
    cancel_counts_series = df["LoanCancelled"].value_counts(dropna=False)
    cancel_counts = {
        ("<MISSING>" if pd.isna(k) else str(k)): int(v)
        for k, v in cancel_counts_series.items()
    }
    keep_mask = ~df["LoanCancelled"].eq(True)
    filtered = df.loc[keep_mask].copy()

    n_before = len(df)
    n_after = len(filtered)
    summary: dict[str, Any] = {
        "loan_cancelled_counts_before": cancel_counts,
        "n_before_cancelled_filter": n_before,
        "n_after_cancelled_filter": n_after,
        "n_removed_by_cancelled_filter": n_before - n_after,
    }
    return filtered, summary


def convert_sentinel_missing_values(
    df: pd.DataFrame,
    sentinel_map: Mapping[str, Sequence[int | float]] = SENTINEL_MISSING_MAP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert clearly unknown per-column coded sentinel values to missing (NaN).

    Only columns explicitly configured in `sentinel_map` are inspected and modified.
    Legitimate 0 values in numeric counts/amounts or HomeOwnershipType (0 = Homeless)
    are preserved.
    """
    out = df.copy()
    n_rows = len(out)
    records: list[dict[str, Any]] = []

    for col, sentinel_codes in sentinel_map.items():
        if col not in out.columns:
            continue
        series = out[col]
        if pd.api.types.is_bool_dtype(series):
            raise TypeError(f"Boolean column {col!r} cannot use numeric sentinels.")

        missing_before = int(series.isna().sum())
        if pd.api.types.is_numeric_dtype(series):
            numeric_series = series
        else:
            numeric_series = pd.to_numeric(series, errors="coerce")

        codes_list = list(sentinel_codes)
        sentinel_mask = numeric_series.isin(codes_list).fillna(False)
        breakdown = {
            code: int(numeric_series.eq(code).fillna(False).sum())
            for code in codes_list
        }
        count_converted = int(sentinel_mask.sum())

        out[col] = series.mask(sentinel_mask, np.nan)
        missing_after = int(out[col].isna().sum())

        records.append(
            {
                "feature": col,
                "sentinel_values": ", ".join(str(code) for code in codes_list),
                "sentinel_breakdown": ", ".join(
                    f"{code}: {cnt}" for code, cnt in breakdown.items()
                ),
                "count_converted": count_converted,
                "missing_count_before": missing_before,
                "missing_pct_before": round(
                    (missing_before / n_rows * 100.0) if n_rows else 0.0, 4
                ),
                "missing_count_after": missing_after,
                "missing_pct_after": round(
                    (missing_after / n_rows * 100.0) if n_rows else 0.0, 4
                ),
            }
        )

    report_cols = [
        "feature",
        "sentinel_values",
        "sentinel_breakdown",
        "count_converted",
        "missing_count_before",
        "missing_pct_before",
        "missing_count_after",
        "missing_pct_after",
    ]
    report_df = pd.DataFrame(records, columns=report_cols)
    return out, report_df


def summarize_missingness(
    df: pd.DataFrame, feature_cols: Sequence[str] = PRIMARY_FEATURES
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
    df: pd.DataFrame, cat_cols: Sequence[str] = CATEGORICAL_FEATURES
) -> dict[str, pd.DataFrame]:
    """Compute value counts and percentages for categorical features."""
    tables: dict[str, pd.DataFrame] = {}
    n_rows = len(df)
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        tables[col] = pd.DataFrame(
            {
                "value": ["<MISSING>" if pd.isna(k) else str(k) for k in vc.index],
                "count": [int(v) for v in vc.values],
                "pct": [
                    round((int(v) / n_rows * 100.0) if n_rows else 0.0, 4) for v in vc.values
                ],
            }
        )
    return tables


def summarize_by_loan_year(
    loan_date: pd.Series,
    target: pd.Series,
    all_active_loan_date: pd.Series | None = None,
) -> pd.DataFrame:
    """Summarize resolved count, defaults, default rate, and optional censoring by LoanDate year."""
    target_col = str(target.name) if target.name else TARGET_COL
    loan_dt = parse_bondora_datetime(loan_date)
    frame = pd.DataFrame(
        {
            "loan_year": loan_dt.dt.year.astype("Int64"),
            target_col: target.astype("int64"),
        }
    )
    grouped = (
        frame.groupby("loan_year", dropna=False)
        .agg(
            resolved_count=(target_col, "count"),
            defaults=(target_col, "sum"),
            repaid=(target_col, lambda s: int((s == 0).sum())),
            default_rate=(target_col, "mean"),
        )
        .reset_index()
        .sort_values("loan_year")
    )
    grouped["default_rate_pct"] = (grouped["default_rate"] * 100.0).round(2)

    if all_active_loan_date is not None:
        all_years = parse_bondora_datetime(all_active_loan_date).dt.year.astype("Int64")
        all_counts = (
            all_years.value_counts(dropna=False)
            .rename_axis("loan_year")
            .reset_index(name="all_active_count")
        )
        grouped = grouped.merge(all_counts, on="loan_year", how="left")
        grouped["resolved_share_pct"] = (
            grouped["resolved_count"] / grouped["all_active_count"] * 100.0
        ).round(2)

    return grouped


def compare_bondora_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact resolved and post-cancel counts/default rates for both targets."""
    rows: list[dict[str, Any]] = []
    for tname in TARGET_COLUMNS:
        resolved_df, t_sum = filter_resolved_loans(df, target_name=tname)
        filtered_df, c_sum = filter_active_loans(resolved_df)
        n_final = len(filtered_df)
        n_def_final = int((filtered_df[tname] == 1).sum())
        n_rep_final = int((filtered_df[tname] == 0).sum())
        rate_final = (n_def_final / n_final) if n_final else float("nan")
        rows.append(
            {
                "target_name": tname,
                "n_raw_rows": t_sum["n_raw_rows"],
                "n_resolved_before_cancel": t_sum["n_resolved"],
                "n_excluded_unresolved": t_sum["n_excluded_unresolved"],
                "n_defaults_before_cancel": t_sum["n_defaults"],
                "n_repaid_before_cancel": t_sum["n_repaid"],
                "default_rate_before_cancel_pct": round(t_sum["default_rate"] * 100.0, 4)
                if pd.notna(t_sum["default_rate"])
                else float("nan"),
                "n_removed_by_cancelled_filter": c_sum["n_removed_by_cancelled_filter"],
                "n_final": n_final,
                "n_defaults_final": n_def_final,
                "n_repaid_final": n_rep_final,
                "default_rate_final": round(rate_final, 6)
                if pd.notna(rate_final)
                else float("nan"),
                "default_rate_final_pct": round(rate_final * 100.0, 4)
                if pd.notna(rate_final)
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def prepare_bondora_dataset(
    df: pd.DataFrame,
    target_name: str = TARGET_EVER_DEFAULT_COL,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Run target-building, cancelled-loan filter, primary feature selection, and sentinel cleaning."""
    _validate_target_name(target_name)
    validate_feature_columns(PRIMARY_FEATURES)

    raw_loan_dt = parse_bondora_datetime(df[DATE_COL])
    raw_cancel_counts = {
        ("<MISSING>" if pd.isna(k) else str(k)): int(v)
        for k, v in df["LoanCancelled"].value_counts(dropna=False).items()
    }
    all_active_mask = ~df["LoanCancelled"].eq(True)
    all_active_loan_date = df.loc[all_active_mask, DATE_COL]

    resolved_df, target_summary = filter_resolved_loans(df, target_name=target_name)
    filtered_df, cancel_summary = filter_active_loans(resolved_df)

    X_raw = filtered_df.loc[:, list(PRIMARY_FEATURES)].copy()
    missingness_before_sentinel_table = summarize_missingness(X_raw, PRIMARY_FEATURES)
    X, sentinel_conversion_table = convert_sentinel_missing_values(X_raw)
    missingness_table = summarize_missingness(X, PRIMARY_FEATURES)

    y = filtered_df[target_name].astype("int64").copy()
    y.name = target_name
    loan_date_filtered = filtered_df[DATE_COL].copy()

    n_filtered = len(X)
    n_defaults_filtered = int((y == 1).sum())
    n_repaid_filtered = int((y == 0).sum())

    prev_rep_missing = int(X["PreviousRepaymentsBeforeLoan"].isna().sum())
    prev_rep_missing_pct = round(
        (prev_rep_missing / n_filtered * 100.0) if n_filtered else 0.0, 4
    )

    loan_year_tables: dict[str, pd.DataFrame] = {}
    for tname in TARGET_COLUMNS:
        if tname == target_name:
            loan_year_tables[tname] = summarize_by_loan_year(
                loan_date_filtered, y, all_active_loan_date=all_active_loan_date
            )
        else:
            other_resolved, _ = filter_resolved_loans(df, target_name=tname)
            other_filtered, _ = filter_active_loans(other_resolved)
            loan_year_tables[tname] = summarize_by_loan_year(
                other_filtered[DATE_COL],
                other_filtered[tname].astype("int64"),
                all_active_loan_date=all_active_loan_date,
            )

    summary: dict[str, Any] = {
        "raw_shape": (int(df.shape[0]), int(df.shape[1])),
        "raw_loan_date_missing_or_unparseable": int(raw_loan_dt.isna().sum()),
        "raw_loan_date_non_null_unparseable": int(
            (df[DATE_COL].notna() & raw_loan_dt.isna()).sum()
        ),
        "raw_loan_date_min": (
            None if raw_loan_dt.dropna().empty else str(raw_loan_dt.min().date())
        ),
        "raw_loan_date_max": (
            None if raw_loan_dt.dropna().empty else str(raw_loan_dt.max().date())
        ),
        "raw_loan_cancelled_counts": raw_cancel_counts,
        "all_active_count": int(all_active_mask.sum()),
        **target_summary,
        **cancel_summary,
        "n_final": n_filtered,
        "n_defaults_final": n_defaults_filtered,
        "n_repaid_final": n_repaid_filtered,
        "default_rate_final": (
            (n_defaults_filtered / n_filtered) if n_filtered else float("nan")
        ),
        "target_comparison_table": compare_bondora_targets(df),
        "sentinel_conversion_table": sentinel_conversion_table,
        "missingness_before_sentinel_table": missingness_before_sentinel_table,
        "missingness_table": missingness_table,
        "previous_repayments_missing_count": prev_rep_missing,
        "previous_repayments_missing_pct": prev_rep_missing_pct,
        "categorical_tables": summarize_categoricals(X, CATEGORICAL_FEATURES),
        "loan_year_table": loan_year_tables[target_name],
        "loan_year_tables": loan_year_tables,
        "filtered_loan_date": loan_date_filtered,
    }
    return X, y, summary
