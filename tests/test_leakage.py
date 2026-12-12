"""Unit tests verifying core-24 feature constraints and zero leakage."""

import unittest

import pandas as pd

from src.data.lendingclub import (
    CORE_FEATURES,
    prepare_lendingclub_dataset,
    validate_feature_columns,
)

EXPECTED_CORE_24 = (
    "loan_amnt",
    "term",
    "purpose",
    "annual_inc",
    "emp_length",
    "home_ownership",
    "verification_status",
    "dti",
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
    "revol_bal",
    "revol_util",
)


class TestLendingClubLeakageAndCoreFeatures(unittest.TestCase):
    def test_core_features_has_exact_24_unique_columns(self) -> None:
        self.assertEqual(len(CORE_FEATURES), 24)
        self.assertEqual(len(set(CORE_FEATURES)), 24)
        self.assertEqual(CORE_FEATURES, EXPECTED_CORE_24)
        validate_feature_columns(CORE_FEATURES)

    def test_forbidden_and_extended_fields_excluded_from_core(self) -> None:
        forbidden = [
            "mort_acc",
            "loan_status",
            "target",
            "grade",
            "sub_grade",
            "int_rate",
            "installment",
            "funded_amnt",
            "funded_amnt_inv",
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
            "hardship_flag",
            "hardship_type",
            "settlement_status",
            "settlement_amount",
            "debt_settlement_flag",
            "id",
            "member_id",
            "url",
            "emp_title",
            "desc",
            "title",
            "zip_code",
            "addr_state",
            "initial_list_status",
            "application_type",
            "issue_d",
            "earliest_cr_line",
            "fico_range_low",
            "fico_range_high",
            "annual_inc_joint",
            "dti_joint",
            "verification_status_joint",
            "sec_app_fico_range_low",
        ]
        for col in forbidden:
            with self.subTest(col=col):
                self.assertNotIn(col, CORE_FEATURES)
                bad_list = list(CORE_FEATURES[:-1]) + [col]
                with self.assertRaises(ValueError):
                    validate_feature_columns(bad_list)

    def test_prepare_dataset_drops_leakage_columns_if_present(self) -> None:
        row = {
            "loan_amnt": 10000.0,
            "term": " 36 months",
            "purpose": "debt_consolidation",
            "annual_inc": 65000.0,
            "emp_length": "5 years",
            "home_ownership": "RENT",
            "verification_status": "Verified",
            "dti": 14.2,
            "fico_range_low": 700.0,
            "fico_range_high": 704.0,
            "earliest_cr_line": "Jan-2005",
            "issue_d": "Jan-2015",
            "inq_last_6mths": 1.0,
            "open_acc": 8.0,
            "total_acc": 16.0,
            "pub_rec": 0.0,
            "pub_rec_bankruptcies": 0.0,
            "delinq_2yrs": 0.0,
            "mths_since_last_delinq": 24.0,
            "collections_12_mths_ex_med": 0.0,
            "acc_now_delinq": 0.0,
            "chargeoff_within_12_mths": 0.0,
            "tax_liens": 0.0,
            "tot_cur_bal": 25000.0,
            "revol_bal": 4500.0,
            "revol_util": 32.5,
            "loan_status": "Fully Paid",
            "application_type": "Individual",
            # Leakage and non-core columns present in raw input:
            "mort_acc": 2.0,
            "grade": "B",
            "int_rate": 11.99,
            "installment": 332.1,
            "recoveries": 0.0,
            "id": "12345",
        }
        df = pd.DataFrame([row])
        X, y, _ = prepare_lendingclub_dataset(df)
        self.assertEqual(tuple(X.columns), CORE_FEATURES)
        self.assertEqual(len(X.columns), 24)
        self.assertEqual(y.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
