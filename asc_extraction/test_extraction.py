"""Regression tests for physical coordinates, phase planes and fitted atoms."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .display_alignment import to_display_xy
from .fit import extract, synthesize
from .model import Geometry, LineResponseModel, ResponseModel
from .phoenix import read_phoenix
from .validate import match, read_journal


class PhoenixTest(unittest.TestCase):
    def test_display_xy_transpose_and_rescale_rectangular_chip(self):
        xy = np.array([[23.5, 17.5], [79.5, 59.5]])
        display = to_display_xy(xy, (120, 160), 80)
        np.testing.assert_allclose(display, [[11.5, 11.5], [39.5, 39.5]])

    def test_nonsquare_big_endian_planes_and_truncation(self):
        magnitude = np.arange(15).reshape(3, 5)
        phase = np.arange(15).reshape(3, 5) * 0.2
        header = ("[PhoenixHeaderVer01.05]\nPhoenixHeaderLength= {offset:05}\n"
                  "PhoenixSigSize= {size:08}\nNumberOfRows= 3\nNumberOfColumns= 5\n"
                  "native_header_length= 0\n[EndofPhoenixHeader]\n")
        offset = len(header.format(offset=0, size=0))
        payload = np.array([magnitude, phase], dtype=">f4").tobytes()
        data = header.format(offset=offset, size=offset + len(payload)).encode("utf-8") + payload
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.000"
            path.write_bytes(data)
            chip = read_phoenix(path)
            np.testing.assert_array_equal(chip.magnitude, magnitude)
            np.testing.assert_allclose(chip.image, magnitude * np.exp(1j * phase), atol=2e-6)
            path.write_bytes(data[:-4])
            with self.assertRaisesRegex(ValueError, "two contiguous"):
                read_phoenix(path)


class FitTest(unittest.TestCase):
    def test_line_derivatives(self):
        model = LineResponseModel(Geometry((16, 18), 0.7, 0.8))
        parameters = np.array([7.4, 5.8, 0.4, 3.2, 0.8])
        mask = np.arange(len(model.weight)) % 3 == 0
        atom, derivatives = model.atom_with_derivatives(parameters, mask)
        np.testing.assert_allclose(atom, model.atom(parameters, mask))
        for index, derivative in enumerate(derivatives):
            delta = np.zeros(len(parameters))
            delta[index] = 1e-5
            numerical = (model.atom(parameters + delta, mask) - model.atom(parameters - delta, mask)) / 2e-5
            np.testing.assert_allclose(derivative, numerical, atol=1e-9, rtol=1e-6)

    def test_recovers_off_grid_centers_and_does_not_fit_held_frequencies(self):
        model = ResponseModel(Geometry((32, 40), 0.7, 0.8))
        parameters = np.array([[10.34, 12.38, 0.5], [14.65, 15.80, -0.5]])
        amplitude = np.array([1.3 + 0.3j, -0.6 + 0.5j])
        image = synthesize(model, parameters, amplitude)
        with threadpool_limits(limits=1):
            fit = extract(image, model, method="relax", count=2, holdout_fraction=0.2, estimate_alpha=True)
            clean = extract(image, model, method="clean", count=2, holdout_fraction=0.2)
        np.testing.assert_allclose(fit.parameters[:, :2], parameters[:, :2], atol=0.01)
        np.testing.assert_allclose(fit.parameters[:, 2], parameters[:, 2], atol=0.05)
        self.assertLess(fit.holdout_nmse, clean.holdout_nmse * 0.01)

    def test_zero_complex_chip_has_no_centers(self):
        model = ResponseModel(Geometry((8, 11), 0.7, 0.8))
        image = np.zeros(model.shape, dtype=complex)
        fit = extract(image, model, method="relax", count=2)
        self.assertEqual(fit.parameters.shape, (0, 3))
        self.assertEqual(fit.image_nmse, 0)

    def test_sparse_and_joint_refinement_localize_known_points(self):
        model = ResponseModel(Geometry((28, 34), 0.67, 0.79))
        truth = np.array([[10.35, 13.60, 0.], [13.1, 13.15, 0.], [22.15, 17.70, 0.]])
        image = synthesize(model, truth, np.array([1.25 + .15j, .65 - .50j, .45 + .23j]))
        options = {"count": 3, "holdout_fraction": .2, "seed": 23}
        with threadpool_limits(limits=1):
            regular = extract(image, model, method="relax", **options)
            sparse = extract(image, model, method="fista_relax", sparse_penalty=.15, **options)
            joint = extract(image, model, method="joint_relax", **options)
        for fit in (sparse, joint):
            i, _, distances = match(truth[:, :2], fit.parameters[:, :2], .1)
            self.assertEqual(len(i), 3)
            self.assertLess(float(distances.max()), .02)
        self.assertLessEqual(joint.training_nmse, regular.training_nmse + 1e-12)

    def test_matching_prioritizes_hits_over_closest_pair(self):
        truth = np.array([[0., 0.], [.8, 0.]])
        predictions = np.array([[.2, 0.], [-.7, 0.]])
        i, j, _ = match(truth, predictions, 1.)
        np.testing.assert_array_equal(i, [0, 1])
        np.testing.assert_array_equal(j, [1, 0])

    def test_validation_journal_drops_an_interrupted_last_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "completed.jsonl"
            path.write_bytes(b'[{"chip":1}]\n[{"chip":2')
            count, rows = read_journal(path)
            self.assertEqual(count, 1)
            self.assertEqual(rows, [{"chip": 1}])
            self.assertEqual(path.read_bytes(), b'[{"chip":1}]\n')


if __name__ == "__main__":
    unittest.main()
