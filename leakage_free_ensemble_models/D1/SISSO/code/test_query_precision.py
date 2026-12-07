"""Scientific invariance and boundary checks for SISSO query weighting."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('query_weight_test', Path(__file__).with_name('query_precision.py'))
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(1907)
        self.fitting = random.normal(size=(65, 3))
        self.query = random.normal(size=(11, 3))

    def test_independent_linear_solve(self):
        g = score.prepare_geometry(self.fitting)
        actual = score.predictive_score(g, self.query)
        design = np.column_stack([np.ones(65), self.fitting])
        query = np.column_stack([np.ones(11), self.query])
        coordinates = np.linalg.lstsq(design.T, query.T, rcond=None)[0]
        expected = 1 + np.sum(coordinates**2, axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_change_units_offsets_and_fitting_row_order(self):
        factors = np.asarray([1e5, 1e-4, -7.0])
        offsets = np.asarray([3e5, -0.001, 30.0])
        expected = score.predictive_score(score.prepare_geometry(self.fitting), self.query)
        altered = score.predictive_score(score.prepare_geometry((self.fitting*factors+offsets)[::-1]),
                                         self.query*factors+offsets)
        np.testing.assert_allclose(altered, expected, rtol=1e-12, atol=1e-12)

    def test_query_batch_and_order_invariance(self):
        g = score.prepare_geometry(self.fitting)
        u = score.predictive_score(g, self.query)
        np.testing.assert_allclose(score.predictive_score(g, self.query[::-1])[::-1], u, rtol=1e-13)
        np.testing.assert_allclose(np.concatenate([score.predictive_score(g, x[None, :]) for x in self.query]), u, rtol=1e-13)

    def test_extrapolation_increases_score(self):
        g = score.prepare_geometry(self.fitting)
        center = self.fitting.mean(axis=0)
        u = score.predictive_score(g, np.vstack([center, center+1000]))
        self.assertGreater(u[1], 1000*u[0])

    def test_singular_basis_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            score.prepare_geometry(np.column_stack([self.fitting[:, 0], self.fitting[:, 0]]))

    def test_constant_score_reduces_to_validation_inverse_mse(self):
        core = score.krr_core()
        components = np.arange(40, dtype=float).reshape(2, 20)/100
        scales = [core.scale_from_validation([0., 0.], [a, a], [1., 1.]) for a in np.linspace(.01, .2, 20)]
        prediction, weights, _ = score.combine(components, np.ones_like(components), scales)
        expected = 1/np.asarray(scales)
        expected /= expected.sum()
        np.testing.assert_allclose(weights, np.broadcast_to(expected, weights.shape), rtol=1e-14)
        np.testing.assert_allclose(prediction, components @ expected, rtol=1e-14)

    def test_same_krr_calibration_and_pooling(self):
        core = score.krr_core()
        truth = np.asarray([.2, -.3, .1])
        pred = np.asarray([.15, -.25, .12])
        u = np.asarray([1.2, 1.5, 4.0])
        c = core.scale_from_validation(truth, pred, u)
        self.assertEqual(c, float(np.mean(((pred-truth)**2+1e-6)/u)))
        C = np.arange(40, dtype=float).reshape(2, 20)
        U = C+1
        scales = np.arange(1, 21, dtype=float)
        a, w, risks = score.combine(C, U, scales)
        b, expected = core.combine(C, risks)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(w, expected)

    def test_target_bearing_query_is_rejected(self):
        with self.assertRaises(ValueError):
            score.model_values({}, pd.DataFrame({'energy_diff': [0.]}, index=['unknown']))

    def test_positive_normalized_query_dependent_weights(self):
        C = np.arange(40, dtype=float).reshape(2, 20)/100
        U = np.ones_like(C)
        U[1, 0] = 1e8
        _, W, _ = score.combine(C, U, np.ones(20))
        self.assertTrue((W > 0).all())
        np.testing.assert_allclose(W.sum(axis=1), 1, rtol=1e-14)
        self.assertLess(W[1, 0], W[0, 0]/1e6)


if __name__ == '__main__':
    unittest.main()
