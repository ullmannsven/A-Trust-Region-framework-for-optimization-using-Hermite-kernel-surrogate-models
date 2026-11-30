import unittest

import numpy as np

from functions.HKTR.kernel import Gauss, QuadWendland


class KernelDistanceTests(unittest.TestCase):
    def test_gaussian_width_matches_paper_and_derivatives(self):
        for width in (.75, 2., 10.):
            kernel = Gauss(gamma=width)
            r = np.array([0., .01, .1])
            np.testing.assert_allclose(kernel.phi(r), np.exp(-(width*r)**2))
            self.assertEqual(kernel.phiR(0.), -2*width**2)
            self.assertEqual(kernel.phiRR(0.), 4*width**4)
            r = np.array([.01, .1])
            step = 1e-6
            np.testing.assert_allclose(
                kernel.phiR(r), (kernel.phi(r+step)-kernel.phi(r-step))/(2*step*r),
                rtol=1e-7)
            np.testing.assert_allclose(
                kernel.phiRR(r), (kernel.phiR(r+step)-kernel.phiR(r-step))/(2*step*r),
                rtol=1e-7)

    def test_nearby_points_are_translation_invariant(self):
        # Binary-exact offsets isolate cancellation in squared-norm distances
        # from rounding when the translated input coordinates are constructed.
        origin = np.array([.05, .05, 11.3917561, 13.3597997, 69.3618047,
                           78.4050808, 50.0537412, 61.3139577, 19.3674708,
                           .025, .025, .025]).reshape(-1, 1)
        x = np.zeros((12, 2))
        x[2, 1] = 2.**-20
        y = np.zeros((12, 1))
        y[2, 0] = 2.**-22
        y[5, 0] = 2.**-24
        # A narrow Gaussian makes errors at this separation readily visible;
        # also exercise the actual 12D Wendland kernel and width.
        for kernel in (Gauss(gamma=2.**20), QuadWendland(gamma=.0008, d=12)):
            with self.subTest(kernel=type(kernel).__name__):
                translated_x, translated_y = x + origin, y + origin
                alpha = np.random.default_rng(1).normal(size=(26, 1))
                np.testing.assert_allclose(
                    kernel.getGramHermite(translated_y, translated_x),
                    kernel.getGramHermite(y, x), rtol=1e-14, atol=0.)
                np.testing.assert_allclose(
                    kernel.evalFunc(translated_y[:, 0], translated_x, alpha),
                    kernel.evalFunc(y[:, 0], x, alpha), rtol=1e-14, atol=0.)
                np.testing.assert_allclose(
                    kernel.evalGrad(translated_y[:, 0], translated_x, alpha),
                    kernel.evalGrad(y[:, 0], x, alpha), rtol=1e-14, atol=0.)

    def test_hermite_evaluations_match_matrix_blocks(self):
        kernel = QuadWendland(gamma=.0008, d=12)
        rng = np.random.default_rng(2)
        x = rng.uniform(0., 100., size=(12, 3))
        y = x[:, :1].copy()
        y[4, 0] += 1e-7
        alpha = rng.normal(size=(39, 1))
        matrix_values = kernel.getGramHermite(y, x) @ alpha
        np.testing.assert_allclose(kernel.evalFunc(y, x, alpha), matrix_values[0, 0])
        np.testing.assert_allclose(kernel.evalGrad(y, x, alpha), matrix_values[1:])


if __name__ == '__main__':
    unittest.main()
