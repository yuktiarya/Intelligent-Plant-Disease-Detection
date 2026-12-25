import unittest

from src.evaluation.evaluation_utils import calculate_metrics


class CalculateMetricsTests(unittest.TestCase):
    def test_metrics_include_classes_not_present_in_ground_truth_or_predictions(self):
        metrics, report, matrix = calculate_metrics(
            true_labels=[0, 0, 1, 1],
            predicted_labels=[0, 2, 1, 2],
            label_ids=[0, 1, 2, 3],
            target_names=["class-0", "class-1", "class-2", "class-3"],
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_precision"], 0.5)
        self.assertAlmostEqual(metrics["macro_recall"], 0.25)
        self.assertEqual(list(matrix.shape), [4, 4])
        self.assertIn("class-3", report.index)
        self.assertEqual(report.loc["class-3", "support"], 0)

    def test_prediction_in_an_unmapped_model_class_counts_as_an_error(self):
        metrics, _, matrix = calculate_metrics(
            true_labels=[0, 1],
            predicted_labels=[0, 3],
            label_ids=[0, 1, 2, 3],
            target_names=["mapped-0", "mapped-1", "other-2", "other-3"],
        )

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(int(matrix[1, 3]), 1)

    def test_rejects_mismatched_label_lengths(self):
        with self.assertRaisesRegex(ValueError, "counts differ"):
            calculate_metrics([0], [0, 1], [0, 1], ["zero", "one"])


if __name__ == "__main__":
    unittest.main()
