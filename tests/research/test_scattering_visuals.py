"""Check that grayscale proxy metrics do not overcount retained centers."""
import unittest

import numpy as np

from advpur.research.sar_structure.collect_visuals import (
    contrast_peaks, heatmap_centers, peak_recall,
)


class ScatteringVisualMetricsTests(unittest.TestCase):
    def test_one_output_peak_cannot_explain_two_reference_centers(self):
        reference = np.array([[4, 4], [6, 4]], dtype=np.float32)
        predicted = np.array([[5, 4]], dtype=np.float32)
        self.assertEqual(peak_recall(reference, predicted, 1), .5)
        self.assertEqual(peak_recall(reference, reference, 1), 1)
        self.assertEqual(peak_recall(reference, reference + 20, 1), 0)
        self.assertEqual(peak_recall(reference, predicted[:0], 3), 0)

    def test_contrast_peaks_use_image_coordinates_and_do_not_invent_points(self):
        response = np.zeros((12, 12), dtype=np.float32)
        response[3, 4] = .8
        np.testing.assert_array_equal(contrast_peaks(response), [[6, 5]])
        self.assertEqual(len(contrast_peaks(np.zeros_like(response))), 0)

    def test_heatmap_reference_is_rasterized_and_merges_local_plateaus(self):
        heat = np.zeros((16, 16), dtype=np.float32)
        heat[4, 4:6] = 1
        heat[8, 8] = 1
        np.testing.assert_array_equal(heatmap_centers(heat), [[4, 4], [8, 8]])


if __name__ == '__main__':
    unittest.main()
