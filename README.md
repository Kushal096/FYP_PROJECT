# Explainable AI for Credit-Risk Assessment in a Blockchain-Auditable Peer-to-Peer Lending Platform

Final Year Project repository for evaluating explainable credit-risk models across public peer-to-peer lending datasets before selecting one primary dataset for the platform prototype.

## Week 3 Pilot Purpose

This branch (`week3-pilot`) covers **only** the Week 3 LendingClub target-building and first-check verification step:

- Construct a clean binary default target from resolved `loan_status` categories (`Charged Off`, `Default`, `Does not meet the credit policy. Status:Charged Off` vs. `Fully Paid`, `Does not meet the credit policy. Status:Fully Paid`), excluding unresolved statuses (`Current`, `Late`, `In Grace Period`, missing).
- Filter to `Individual` applications (`application_type == "Individual"`).
- Prepare the fixed **Core 24** application-time, non-leaky feature set (including derived `fico_mid` and `credit_history_months`), keeping `issue_d` strictly for date-range and temporal-split inspection.
- Verify shapes, missingness, categorical distributions, and cohort censoring before any model training or Bondora pilot work begins.

Model training, Bondora analysis, and merging to the default branch are intentionally out of scope for this step.

## Python 3.11 Setup (fish shell)

Python version is pinned in `.python-version` (`3.11`). From the repository root in `fish`:

```fish
python3.11 -m venv venv
source venv/bin/activate.fish
pip install -r requirements.txt
```

## Raw Data Placement

Place raw datasets locally under `data/raw/` (never committed):

- `data/raw/lendingclub/accepted_2007_to_2018Q4.csv` — LendingClub accepted loans CSV (used in Week 3; rejected loans CSV is not used).
- `data/raw/bondora/LoanData.csv` — Bondora loan data CSV (reserved for the upcoming Bondora pilot step).

> **Important:** Raw data, processed data, `.env` files, model artifacts, and secrets are ignored by Git and must **never** be committed.

## Running Tests and the First-Check Notebook

With `venv` activated (or using `./venv/bin/python` directly):

```fish
# Run unit tests (target mapping, leakage exclusions, feature derivations)
python -m unittest discover -s tests -v

# Execute the Week 3 EDA / first-check notebook headlessly
jupyter nbconvert --to notebook --execute --inplace notebooks/01_lendingclub_eda.ipynb

# Or open interactively in Jupyter
jupyter notebook notebooks/01_lendingclub_eda.ipynb
```

## Repository Structure

- `src/data/lendingclub.py` — reusable LendingClub inspection, target mapping, filtering, and Core 24 feature preparation
- `notebooks/01_lendingclub_eda.ipynb` — summary-only LendingClub first-check notebook calling `src/data/lendingclub.py`
- `reports/lendingclub_first_check.md` — verified summary tables, counts, missingness, cohort breakdown, and caveats
- `tests/` — unit tests for target rules, feature derivations, and leakage exclusions
- `docs/` — pilot decision criteria, dataset licence log, and platform-layer documentation
