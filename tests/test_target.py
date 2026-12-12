"""Unit tests for LendingClub target mapping and filtering."""

import unittest

import numpy as np
import pandas as pd

from src.data.lendingclub import (
    filter_individual_applications,
    filter_resolved_loans,
    map_loan_status_to_target,
    summarize_loan_statuses,
)


class TestLendingClubTargetMapping(unittest.TestCase):
    def test_default_statuses_map_to_one(self) -> None:
        statuses = pd.Series(
            [
                "Charged Off",
                "Default",
                "Does not meet the credit policy. Status:Charged Off",
                "Does not meet the credit policy. Status: Charged Off",
                "  Charged Off ",
            ]
        )
        mapped = map_loan_status_to_target(statuses)
        self.assertTrue((mapped == 1.0).all())

    def test_fully_paid_statuses_map_to_zero(self) -> None:
        statuses = pd.Series(
            [
                "Fully Paid",
                "Does not meet the credit policy. Status:Fully Paid",
                "Does not meet the credit policy. Status: Fully Paid",
                " Fully Paid  ",
            ]
        )
        mapped = map_loan_status_to_target(statuses)
        self.assertTrue((mapped == 0.0).all())

    def test_unresolved_and_missing_statuses_are_excluded(self) -> None:
        statuses = pd.Series(
            [
                "Current",
                "Late (31-120 days)",
                "Late (16-30 days)",
                "In Grace Period",
                None,
                np.nan,
                "",
                "Issued",
            ]
        )
        mapped = map_loan_status_to_target(statuses)
        self.assertTrue(mapped.isna().all())

    def test_filter_resolved_loans_counts_and_drops_unresolved(self) -> None:
        df = pd.DataFrame(
            {
                "loan_status": [
                    "Fully Paid",
                    "Does not meet the credit policy. Status:Fully Paid",
                    "Charged Off",
                    "Default",
                    "Does not meet the credit policy. Status:Charged Off",
                    "Current",
                    "Late (31-120 days)",
                    "Late (16-30 days)",
                    "In Grace Period",
                    np.nan,
                ]
            }
        )
        resolved, summary = filter_resolved_loans(df)

        self.assertEqual(summary["n_raw_rows"], 10)
        self.assertEqual(summary["n_resolved"], 5)
        self.assertEqual(summary["n_excluded_unresolved"], 5)
        self.assertEqual(summary["n_defaults"], 3)
        self.assertEqual(summary["n_fully_paid"], 2)
        self.assertAlmostEqual(summary["default_rate"], 0.6)
        self.assertEqual(len(resolved), 5)
        self.assertEqual(resolved["target"].tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(
            summary["excluded_status_counts"],
            {
                "Current": 1,
                "Late (31-120 days)": 1,
                "Late (16-30 days)": 1,
                "In Grace Period": 1,
                "<MISSING>": 1,
            },
        )

    def test_summarize_loan_statuses_reports_exact_strings(self) -> None:
        statuses = pd.Series(["Fully Paid", "Charged Off", "Current", None])
        table = summarize_loan_statuses(statuses)
        buckets = dict(zip(table["loan_status"], table["target_bucket"]))
        self.assertEqual(buckets["Fully Paid"], "fully_paid (0)")
        self.assertEqual(buckets["Charged Off"], "default (1)")
        self.assertEqual(buckets["Current"], "excluded")
        self.assertEqual(buckets["<MISSING>"], "excluded")

    def test_filter_individual_applications(self) -> None:
        df = pd.DataFrame(
            {
                "application_type": ["Individual", "Joint App", "Individual", np.nan],
                "target": [0, 1, 1, 0],
            }
        )
        filtered, summary = filter_individual_applications(df)
        self.assertEqual(len(filtered), 2)
        self.assertEqual(summary["n_before_individual_filter"], 4)
        self.assertEqual(summary["n_after_individual_filter"], 2)
        self.assertEqual(summary["n_removed_by_individual_filter"], 2)
        self.assertEqual(
            summary["application_type_counts_before"],
            {"Individual": 2, "Joint App": 1, "<MISSING>": 1},
        )


if __name__ == "__main__":
    unittest.main()
