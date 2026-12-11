import unittest

import numpy as np

from segformer_baseline.dataset import IGNORE_LABEL
from segformer_baseline.metrics import confusion_matrix, metrics_from_confusion
from segformer_baseline.occupancy_diagnostics import OccupancyDiagnostics
from segformer_baseline.visualization import error_rgb, mask_rgb


class IgnoredMetricsTests(unittest.TestCase):
    def test_confusion_discards_ignored_pixels_for_both_prediction_classes(self):
        target = np.array([[0, 0, 1, 1, IGNORE_LABEL, IGNORE_LABEL]])
        prediction = np.array([[0, 1, 0, 1, 0, 1]])
        expected = np.ones((2, 2), dtype=np.int64)
        np.testing.assert_array_equal(confusion_matrix(target, prediction), expected)
        ignored = confusion_matrix(np.full_like(target, IGNORE_LABEL), prediction)
        np.testing.assert_array_equal(ignored, np.zeros((2, 2), dtype=np.int64))
        self.assertIsNone(metrics_from_confusion(ignored)["pixel_accuracy"])

    def test_occupancy_uses_valid_cell_area_and_skips_unlabeled_cells(self):
        ignore = IGNORE_LABEL
        target = np.array([
            [1, ignore, ignore, ignore],
            [0, ignore, ignore, ignore],
            [0, 0, ignore, ignore],
            [ignore, 0, ignore, ignore],
        ])
        prediction = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1]])
        diagnostics = OccupancyDiagnostics(stride=2, occupancy_threshold=0.25)
        diagnostics.update(prediction, target)
        diagnostics.update(prediction, np.full_like(target, ignore))
        report = diagnostics.report()
        self.assertEqual(report["num_images"], 1)
        self.assertEqual(report["num_native_pixels"], 5)
        self.assertEqual(report["num_reference_cells"], 2)
        self.assertEqual(report["low_occupancy_positive_cells"]["num_cells"], 0)
        empty = report["ground_truth_empty_cells"]
        self.assertEqual((empty["num_cells"], empty["background_pixels"], empty["false_positive_pixels"]), (1, 3, 1))
        diagnostics = OccupancyDiagnostics(stride=2)
        diagnostics.update(prediction, np.where(target == 1, 0, target))
        background = diagnostics.report()["all_background_tiles"]
        self.assertEqual((background["background_pixels"], background["false_positive_pixels"]), (5, 2))

    def test_comparison_colors_ignored_ground_truth_gray(self):
        target = np.array([[0, 1, IGNORE_LABEL]])
        prediction = np.array([[1, 0, 1]])
        np.testing.assert_array_equal(mask_rgb(target), [[[0, 0, 0], [255, 255, 255], [127, 127, 127]]])
        np.testing.assert_array_equal(error_rgb(target, prediction), [[[255, 0, 0], [0, 100, 255], [127, 127, 127]]])


    def test_intervention_metrics_exclude_ignored_pixels(self):
        import torch

        from diagnose import InterventionTotals

        target = torch.tensor([[[0, IGNORE_LABEL], [1, IGNORE_LABEL]]])
        logits = torch.tensor([[[[1.0, -1.0], [-1.0, 1.0]], [[-1.0, 1.0], [1.0, -1.0]]]])
        totals = InterventionTotals()
        rows = totals.update(logits, target, torch.zeros_like(target, dtype=torch.float32),
                             torch.zeros_like(target), ["tile"])
        report = totals.report("intervention")
        self.assertEqual((report["num_pixels"], report["prediction_changed_pixels"]), (2, 1))
        self.assertEqual(report["foreground_union_pixels"], 1)
        self.assertEqual(rows[0]["prediction_changed_fraction"], 0.5)
        self.assertEqual(report["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertAlmostEqual(report["cross_entropy"], 0.126928, places=6)

        totals = InterventionTotals()
        target.fill_(IGNORE_LABEL)
        totals.update(logits, target, torch.zeros_like(target, dtype=torch.float32),
                      torch.zeros_like(target), ["tile"])
        report = totals.report("intervention")
        self.assertEqual(report["num_pixels"], 0)
        self.assertIsNone(report["cross_entropy"])
        self.assertIsNone(report["foreground_probability_mad"])


if __name__ == "__main__":
    unittest.main()
