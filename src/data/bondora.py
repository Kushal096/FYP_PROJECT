"""Reusable target construction and core-24 feature preparation for Bondora."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

DEFAULT_CSV_PATH = Path("data/raw/bondora/LoanData.csv")

TARGET_COL = "target"
DATE_COL = "LoanDate"

# Resolved-outcome rules (Bondora equivalent of LendingClub loan_status mapping):
#   default (1)     = DefaultDate is present (ever defaulted, including cured Repaid)
#   repaid (0)      = Status == "Repaid" and DefaultDate is missing
#   excluded        = Current; Late without DefaultDate; missing/blank Status
REPAID_STATUS = "Repaid"
EXCLUDED_UNRESOLVED_STATUSES: tuple[str, ...] = ("Current", "Late")

# Core 24 application-time model features ONLY (no Rating/Interest/PoD, no post-default fields).
CORE_FEATURES: tuple[str, ...] = (
    # Loan request (3)
    "AppliedAmount",
    "LoanDuration",
    "RefinanceLiabilities",
    # Borrower profile (8)
    "Age",
    "Gender",
    "Education",
    "EmploymentDurationCurrentEmployer",
    "HomeOwnershipType",
    "VerificationType",
    "IncomeTotal",
    "DebtToIncome",
    # Cashflow / liabilities (3)
    "FreeCash",
    "ExistingLiabilities",
    "LiabilitiesTotal",
    # Prior Bondora history (6)
    "NewCreditCustomer",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
    "Country",
    # Application context (4)
    "LanguageCode",
    "OccupationArea",
    "ApplicationSignedHour",
    "ApplicationSignedWeekday",
)

CATEGORICAL_CORE_FEATURES: tuple[str, ...] = (
    "EmploymentDurationCurrentEmployer",
    "HomeOwnershipType",
    "VerificationType",
    "Education",
    "Gender",
    "NewCreditCustomer",
    "Country",
    "LanguageCode",
    "OccupationArea",
    "ApplicationSignedWeekday",
)

# Country-specific bureau scores: extended tier only (high / structural missingness).
EXTENDED_TIER_FEATURES: tuple[str, ...] = (
    "CreditScoreEeMini",
    "CreditScoreEsMicroL",
    "CreditScoreEsEquifaxRisk",
    "CreditScoreFiAsiakasTietoRiskGrade",
    "MonthlyPayment",
)

FILTER_AND_TARGET_COLUMNS: tuple[str, ...] = (
    "Status",
    "DefaultDate",
    "LoanCancelled",
    DATE_COL,
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = CORE_FEATURES + FILTER_AND_TARGET_COLUMNS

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
        "PreviousEarlyRepaymentsBeforeLoan",  # extreme missingness; not in Core 24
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


def _normalize_status(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def map_bondora_to_target(status: pd.Series, default_date: pd.Series) -> pd.Series:
    """Map Bondora Status/DefaultDate to 1.0 (default), 0.0 (repaid), or NaN (excluded)."""
    has_default_date = default_date.notna()
    status_norm = status.map(_normalize_status)
    repaid = status_norm.eq(REPAID_STATUS) & ~has_default_date

    mapped = pd.Series(pd.NA, index=status.index, dtype="Float64")
    mapped = mapped.mask(has_default_date, 1.0)
    mapped = mapped.mask(repaid, 0.0)
    return mapped.astype("float64")


def summarize_status_default_outcomes(
    status: pd.Series, default_date: pd.Series
) -> pd.DataFrame:
    """Return Status × DefaultDate-presence counts with target bucket labels."""
    status_label = status.map(
        lambda v: "<MISSING>" if _normalize_status(v) is None else str(v).strip()
    )
    default_flag = default_date.notna().map({True: "DefaultDate present", False: "DefaultDate missing"})
    frame = pd.DataFrame({"Status": status_label, "default_date_presence": default_flag})
    grouped = (
        frame.value_counts(dropna=False)
        .rename("count")
        .reset_index()
        .sort_values(["Status", "default_date_presence"])
    )
    total = int(grouped["count"].sum())
    mapped = map_bondora_to_target(status, default_date)

    def _bucket_for_row(status_val: str, presence: str) -> str:
        if presence == "DefaultDate present":
            return "default (1)"
        if status_val == REPAID_STATUS:
            return "repaid (0)"
        return "excluded"

    grouped["target_bucket"] = [
        _bucket_for_row(s, p)
        for s, p in zip(grouped["Status"], grouped["default_date_presence"])
    ]
    grouped["pct"] = [
        round((int(c) / total * 100.0) if total else 0.0, 4) for c in grouped["count"]
    ]
    # Attach overall mapped sanity (unused by callers but useful in debugging).
    grouped.attrs["n_mapped_default"] = int((mapped == 1.0).sum())
    grouped.attrs["n_mapped_repaid"] = int((mapped == 0.0).sum())
    grouped.attrs["n_mapped_excluded"] = int(mapped.isna().sum())
    return grouped.reset_index(drop=True)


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
    """Map Status/DefaultDate to binary target and drop unresolved/missing outcomes."""
    outcome_table = summarize_status_default_outcomes(df["Status"], df["DefaultDate"])
    mapped_target = map_bondora_to_target(df["Status"], df["DefaultDate"])
    resolved_mask = mapped_target.notna()

    resolved = df.loc[resolved_mask].copy()
    resolved[TARGET_COL] = mapped_target.loc[resolved_mask].astype("int64")

    n_total = len(df)
    n_resolved = len(resolved)
    n_defaults = int((resolved[TARGET_COL] == 1).sum())
    n_repaid = int((resolved[TARGET_COL] == 0).sum())

    excluded_rows = outcome_table.loc[outcome_table["target_bucket"] == "excluded"]
    excluded_counts = {
        f"{row['Status']} | {row['default_date_presence']}": int(row["count"])
        for _, row in excluded_rows.iterrows()
    }

    summary: dict[str, Any] = {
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
    # Only explicit True is cancelled; False and NA are retained.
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
    loan_dt = parse_bondora_datetime(loan_date)
    frame = pd.DataFrame(
        {
            "loan_year": loan_dt.dt.year.astype("Int64"),
            TARGET_COL: target.astype("int64"),
        }
    )
    grouped = (
        frame.groupby("loan_year", dropna=False)
        .agg(
            resolved_count=(TARGET_COL, "count"),
            defaults=(TARGET_COL, "sum"),
            repaid=(TARGET_COL, lambda s: int((s == 0).sum())),
            default_rate=(TARGET_COL, "mean"),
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


def prepare_bondora_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Run full target-building, cancelled-loan filter, and core-24 selection."""
    validate_feature_columns(CORE_FEATURES)

    raw_loan_dt = parse_bondora_datetime(df[DATE_COL])
    raw_cancel_counts = {
        ("<MISSING>" if pd.isna(k) else str(k)): int(v)
        for k, v in df["LoanCancelled"].value_counts(dropna=False).items()
    }
    all_active_mask = ~df["LoanCancelled"].eq(True)
    all_active_loan_date = df.loc[all_active_mask, DATE_COL]

    resolved_df, target_summary = filter_resolved_loans(df)
    filtered_df, cancel_summary = filter_active_loans(resolved_df)

    X = filtered_df.loc[:, list(CORE_FEATURES)].copy()
    y = filtered_df[TARGET_COL].astype("int64").copy()
    loan_date_filtered = filtered_df[DATE_COL].copy()

    n_filtered = len(X)
    n_defaults_filtered = int((y == 1).sum())
    n_repaid_filtered = int((y == 0).sum())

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
        **target_summary,
        **cancel_summary,
        "n_final": n_filtered,
        "n_defaults_final": n_defaults_filtered,
        "n_repaid_final": n_repaid_filtered,
        "default_rate_final": (
            (n_defaults_filtered / n_filtered) if n_filtered else float("nan")
        ),
        "missingness_table": summarize_missingness(X, CORE_FEATURES),
        "categorical_tables": summarize_categoricals(X, CATEGORICAL_CORE_FEATURES),
        "loan_year_table": summarize_by_loan_year(
            loan_date_filtered, y, all_active_loan_date=all_active_loan_date
        ),
        "filtered_loan_date": loan_date_filtered,
    }
    return X, y, summary
