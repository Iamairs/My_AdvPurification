import unittest

import numpy as np
from advpur.research.aaopt_puriflow import report


class TestReport(unittest.TestCase):
    def test_paired_statistics_exclude_original_mistakes(self):
        y = np.arange(200) % 10
        raw = np.zeros((4, 200), dtype=bool)
        raw[0, :190] = True
        raw[1:, 0] = True
        paths = raw.copy()
        paths[0, 3] = False
        paths[0, 196] = True
        paths[1:, 1:32] = True
        paths[1:, 195:] = True
        a = dict(hit=raw)
        b = dict(hit=paths)
        for k in ("ssim", "rmse"):
            a[k] = raw.astype(float)
            b[k] = paths.astype(float)
        inputs = {"input": a, "puriflow": b}
        rows = report.summary(inputs, y, ("ssim", "rmse"))
        self.assertEqual(rows[5]["lost_from_clean"], 1)
        self.assertEqual(rows[5]["rescued"], 1)
        self.assertEqual(rows[-1]["eligible"], 3*189)
        self.assertEqual(rows[-1]["recovered"], 3*31)
        self.assertEqual(rows[-1]["all_three_correct"], 37)
        paired = report.compare(inputs, y, ("ssim", "rmse"))
        self.assertEqual(len(paired), 5)
        for key in ("delta_pp", "low", "high"):
            self.assertAlmostEqual(paired[-1][key], paired[1][key])
        self.assertEqual(paired[-1]["gain"], 3*36)
        self.assertEqual(paired[-1]["loss"], 0)

    def test_table_guard(self):
        with self.assertRaises(ValueError):
            report.csv_text([{"x": 1}, {"z": 2}])
