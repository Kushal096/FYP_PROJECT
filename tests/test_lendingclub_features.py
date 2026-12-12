"""Unit tests for LendingClub derived features and pipeline summaries."""

import unittest

import numpy as np
import pandas as pd

from src.data.lendingclub import (
    CORE_FEATURES,
    compute_credit_history_months,
    compute_fico_mid,
    prepare_lendingclub_dataset,
)


class TestLendingClubDerivedFeatures(unittest.TestCase):
    def test_fico_mid_derivation(self) -> None:
        df = pd.DataFrame(
            {
                "fico_range_low": [680, 700, np.nan, 750],
                "fico_range_high": [684, 705, 714, np.nan],
            }
        )
        mid = compute_fico_mid(df)
        self.assertAlmostEqual(mid.iloc[0], 682.0)
        self.assertAlmostEqual(mid.iloc[1], 702.5)
        self.assertTrue(pd.isna(mid.iloc[2]))
        self.assertTrue(pd.isna(mid.iloc[3]))

    def test_credit_history_months_derivation(self) -> None:
        df = pd.DataFrame(
            {
                "earliest_cr_line": ["Aug-2003", "Dec-2010", None, "bad-date"],
                "issue_d": ["Dec-2015", "Jan-2011", "Jun-2016", "Jun-2016"],
            }
        )
        months = compute_credit_history_months(df)
        self.assertAlmostEqual(months.iloc[0], 148.0)
        self.assertAlmostEqual(months.iloc[1], 1.0)
        self.assertTrue(pd.isna(months.iloc[2]))
        self.assertTrue(pd.isna(months.iloc[3]))

    def test_end_to_end_pipeline_filters_and_derivations(self) -> None:
        base = {
            "loan_amnt": 12000.0,
            "term": " 36 months",
            "purpose": "credit_card",
            "annual_inc": 72000.0,
            "emp_length": "3 years",
            "home_ownership": "MORTGAGE",
            "verification_status": "Source Verified",
            "dti": 12.5,
            "fico_range_low": 710.0,
            "fico_range_high": 714.0,
            "earliest_cr_line": "Jan-2006",
            "issue_d": "Jan-2016",
            "inq_last_6mths": 0.0,
            "open_acc": 10.0,
            "total_acc": 22.0,
            "pub_rec": 0.0,
            "pub_rec_bankruptcies": 0.0,
            "delinq_2yrs": 0.0,
            "mths_since_last_delinq": np.nan,
            "collections_12_mths_ex_med": 0.0,
            "acc_now_delinq": 0.0,
            "chargeoff_within_12_mths": 0.0,
            "tax_liens": 0.0,
            "tot_cur_bal": 120000.0,
            "revol_bal": 5200.0,
            "revol_util": 24.0,
        }
        rows = [
            {**base, "loan_status": "Fully Paid", "application_type": "Individual"},
            {**base, "loan_status": "Charged Off", "application_type": "Individual"},
            {**base, "loan_status": "Charged Off", "application_type": "Joint App"},
            {**base, "loan_status": "Current", "application_type": "Individual"},
        ]
        df = pd.DataFrame(rows)
        X, y, summary = prepare_lendingclub_dataset(df)

        self.assertEqual(tuple(X.columns), CORE_FEATURES)
        self.assertEqual(len(X), 2)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertTrue((X["fico_mid"] == 712.0).all())
        self.assertTrue((X["credit_history_months"] == 120.0).all())
        self.assertEqual(summary["n_resolved"], 3)
        self.assertEqual(summary["n_removed_by_individual_filter"], 1)
        self.assertEqual(summary["n_final"], 2)
        self.assertEqual(summary["n_defaults_final"], 1)
        self.assertEqual(summary["n_fully_paid_final"], 1)


if __name__ == "__main__":
    unittest.main()
