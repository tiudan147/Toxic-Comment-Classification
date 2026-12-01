import unittest

from src.evaluation.bias_metrics import audit_groups


class BiasMetricsTests(unittest.TestCase):
    def test_group_rates_and_descriptive_gaps(self):
        report = audit_groups(
            y_true=[1, 1, 0, 0, 1, 1, 0, 0],
            y_pred=[1, 0, 0, 0, 1, 1, 1, 0],
            groups=["A"] * 4 + ["B"] * 4,
            min_group_size=4,
        )
        by_group = {row["group"]: row for row in report["groups"]}
        self.assertEqual(by_group["A"]["toxic_recall_tpr"], 0.5)
        self.assertEqual(by_group["B"]["toxic_recall_tpr"], 1.0)
        self.assertAlmostEqual(report["descriptive_gaps"]["toxic_recall_tpr_gap"], 0.5)
        self.assertEqual(report["eligible_group_count"], 2)

    def test_small_groups_do_not_enter_gap_calculation(self):
        report = audit_groups([1, 0, 1], [1, 0, 0], ["A", "A", "B"], min_group_size=2)
        self.assertIsNone(report["descriptive_gaps"]["toxic_recall_tpr_gap"])
        self.assertFalse(next(row for row in report["groups"] if row["group"] == "B")["meets_min_group_size"])

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            audit_groups([0], [2], ["A"])
        with self.assertRaises(ValueError):
            audit_groups([0, 1], [0], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
