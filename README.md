# Explainable AI for Credit-Risk Assessment in a Blockchain-Auditable Peer-to-Peer Lending Platform

Final Year Project repository for evaluating explainable credit-risk models across public peer-to-peer lending datasets before selecting one primary dataset for the platform prototype.

## Week 3 Pilot Purpose

This branch (`week3-pilot`) covers the Week 3 **first-check** verification step for both public pilot datasets. No model training and no merge to the default branch yet.

### LendingClub

- Construct a clean binary default target from resolved `loan_status` categories (`Charged Off`, `Default`, `Does not meet the credit policy. Status:Charged Off` vs. `Fully Paid`, `Does not meet the credit policy. Status:Fully Paid`), excluding unresolved statuses (`Current`, `Late`, `In Grace Period`, missing).
- Filter to `Individual` applications (`application_type == "Individual"`).
- Prepare the fixed **Core 24** application-time, non-leaky feature set (including derived `fico_mid` and `credit_history_months`), keeping `issue_d` strictly for date-range and temporal-split inspection.

### Bondora

- Construct a clean binary default target from resolved outcomes: `DefaultDate` present -> `1`; `Status == "Repaid"` with missing `DefaultDate` -> `0`; exclude `Current`, `Late` without `DefaultDate`, and missing/blank `Status`.
- Drop cancelled loans (`LoanCancelled == True`).
- Prepare the fixed **Core 24** application-time, non-leaky Bondora feature set, keeping `LoanDate` strictly for date-range and temporal-split inspection.
- Verify shapes, missingness, categorical distributions, and cohort censoring before any model training.

## Python 3.11 Setup (fish shell)

Python version is pinned in `.python-version` (`3.11`). From the repository root in `fish`:

```fish
python3.11 -m venv venv
source venv/bin/activate.fish
pip install -r requirements.txt
```

## Raw Data Placement

Place raw datasets locally under `data/raw/` (never committed):

- `data/raw/lendingclub/accepted_2007_to_2018Q4.csv` - LendingClub accepted loans CSV (rejected loans CSV is not used).
- `data/raw/bondora/LoanData.csv` - Bondora loan data CSV.

> **Important:** Raw data, processed data, `.env` files, model artifacts, and secrets are ignored by Git and must **never** be committed.

## Running First-Check Notebooks

With `venv` activated (or using `./venv/bin/python` directly):

```fish
# Execute first-check notebooks headlessly
jupyter nbconvert --to notebook --execute --inplace notebooks/01_lendingclub_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_bondora_eda.ipynb

# Or open interactively in Jupyter
jupyter notebook notebooks/01_lendingclub_eda.ipynb
jupyter notebook notebooks/02_bondora_eda.ipynb
```

## Repository Structure

- `src/data/lendingclub.py` - LendingClub inspection, target mapping, filtering, and Core 24 feature preparation
- `src/data/bondora.py` - Bondora inspection, target mapping, filtering, and Core 24 feature preparation
- `notebooks/01_lendingclub_eda.ipynb` - summary-only LendingClub first-check notebook
- `notebooks/02_bondora_eda.ipynb` - summary-only Bondora first-check notebook
