import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from functions.HKTR import kernel_width_hermite_TR as hktr
from functions.HKTR.kernel import Gauss
from test_hktr_subproblem import Model, parameters


class RecoveryTests(unittest.TestCase):
    def test_numerical_failure_rebuilds_without_fom_or_radius_shrink(self):
        model, params = Model(), parameters()
        attempts = []
        def solve(model, kernel, alpha, X, rhs, mu, params, *args, **kwargs):
            attempts.append(mu.copy())
            if len(attempts) == 1:
                params['inner_failure_reason'] = 'numerical'
                return mu, None, None, 1.5, np.array([[1.], [0.]]), False
            self.assertEqual(params['radius'], .25)
            self.assertEqual(model.calls, [1.])
            np.testing.assert_array_equal(X, mu)
            candidate = np.array([[0.], [1.]])
            return candidate, 1.1, candidate, 1., np.zeros((2, 1)), True
        with patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve), \
             contextlib.redirect_stdout(io.StringIO()):
            result = hktr.tr_Kernel(model, Gauss(1.), params)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(model.calls, [1., 0.])
        self.assertEqual(result[0][0, 0], 0.)

    def test_consistent_fom_rejection_still_shrinks(self):
        params = parameters()
        attempts = []
        def solve(model, kernel, alpha, X, rhs, mu, params, *args, **kwargs):
            attempts.append(mu.copy())
            if len(attempts) == 1:
                candidate = np.array([[.5], [1.]])
                return candidate, 1., candidate, 1., np.array([[.5], [0.]]), True
            self.assertEqual(params['radius'], .125)
            candidate = np.array([[0.], [1.]])
            return candidate, 1.1, candidate, 1., np.zeros((2, 1)), True
        with patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve), \
             contextlib.redirect_stdout(io.StringIO()):
            hktr.tr_Kernel(Model(), Gauss(1.), params)
        self.assertEqual(len(attempts), 2)

    def test_finite_interpolation_error_does_not_prevent_ordinary_rejection(self):
        params = parameters()
        attempts = []
        def solve(model, kernel, alpha, X, rhs, mu, params, *args, **kwargs):
            attempts.append(mu.copy())
            if len(attempts) == 1:
                # Mimic loss of interpolation accuracy in a numerical solve.
                alpha[0, 0] += .1
                candidate = np.array([[.5], [1.]])
                return candidate, 1., candidate, 1., np.array([[.5], [0.]]), True
            self.assertEqual(params['radius'], .125)
            self.assertAlmostEqual(kernel.evalFunc(mu[:-1], X[:-1], alpha), 1.5)
            candidate = np.array([[0.], [1.]])
            return candidate, 1.1, candidate, 1., np.zeros((2, 1)), True
        with patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve), \
             contextlib.redirect_stdout(io.StringIO()):
            hktr.tr_Kernel(Model(), Gauss(1.), params)
        self.assertEqual(len(attempts), 2)

    def test_guarded_acceptance_and_protection(self):
        cases = [
            # value, gradient, gap to AGC, relative tolerance, accepted
            (1.125, .5, 5e-13, 1e-12, True),
            (1.5, 0., 5e-13, 1e-12, True),
            (1.5, .5, 5e-13, 1e-12, False),
            (1.5 + 1e-13, 0., 5e-13, 1e-12, False),
            (1.125, .5, 1e-8, 1e-12, False),
            (1.125, .5, 5e-13, 0., False),
        ]
        for value, grad, gap, rtol, accepted in cases:
            with self.subTest(value=value, grad=grad, gap=gap, rtol=rtol):
                model = Model()
                params = parameters(acceptance_rtol=rtol, max_amount_interpolation_points=1)
                candidate = np.array([[.5], [1.]])
                inner = (candidate, value-gap, candidate, value-gap,
                         np.array([[grad], [0.]]), True)
                attempts = []
                def solve(*args, **kwargs):
                    attempts.append(1)
                    if len(attempts) == 1:
                        return inner
                    # End a rejected run without more FOM evaluations.
                    args[6]['inner_failure_reason'] = 'numerical'
                    return args[5], None, None, 1.5, np.array([[1.], [0.]]), False
                with patch.object(model, 'getFuncAndGradient', side_effect=[
                        (1.5, np.array([1.])), (value, np.array([grad]))]), \
                     patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve), \
                     patch.object(hktr, '_surrogate_inconsistency', return_value=None), \
                     patch.object(hktr, 'remove_similar_points', wraps=hktr.remove_similar_points) as prune, \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = hktr.tr_Kernel(model, Gauss(1.), params)
                self.assertEqual(result[0][0, 0], .5 if accepted else 1.)
                np.testing.assert_array_equal(prune.call_args.kwargs['protected_mu'], result[0])
                if not accepted:
                    self.assertEqual(params['radius'], .125)

    def test_rebuild_reports_finite_errors_without_extra_pruning(self):
        for corrupt_gradient in (False, True):
            with self.subTest(corrupt_gradient=corrupt_gradient):
                kernel = Gauss(1.)
                X = np.array([[0., .5, -.5, 1., -1., 1.5], [1.] * 6])
                values = (1. + .5 * X[0]**2).reshape(-1, 1)
                gradients = X[:1].copy()
                name = 'evalGrad' if corrupt_gradient else 'evalFunc'
                original = getattr(kernel, name)
                def inaccurate(mu, points, alpha):
                    value = original(mu, points, alpha)
                    return value + .01 if points.shape[1] > 1 else value
                with patch.object(kernel, name, side_effect=inaccurate), \
                     contextlib.redirect_stdout(io.StringIO()) as log:
                    kept, _, _, alpha = hktr._rebuild_local_surrogate(
                        kernel, X, values, gradients, X[:, :1], 1., np.array([0.]),
                        parameters(cond_threshold=np.inf))
                    self.assertEqual(kept.shape[1], 3)
                    self.assertIsNone(hktr._interpolation_inconsistency(
                        kernel, alpha, kept, X[:, :1], 1., np.array([0.])))
                self.assertIn('error=', log.getvalue())

    def test_rebuild_fails_if_single_point_is_nonfinite(self):
        kernel = Gauss(1.)
        mu = np.array([[1.], [1.]])
        with patch.object(kernel, 'evalFunc', return_value=np.nan), \
             contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(np.linalg.LinAlgError, 'nonfinite'):
            hktr._rebuild_local_surrogate(
                kernel, mu, np.array([[1.5]]), np.array([[1.]]), mu,
                1.5, np.array([1.]), parameters())

    def test_precheck_recovers_before_inner_solve_or_extra_fom(self):
        model, params = Model(), parameters()
        original = hktr._interpolation_inconsistency
        calls = []
        def check(*args):
            calls.append(1)
            return 'nonfinite surrogate value or gradient' if len(calls) == 1 else original(*args)
        def solve(*args, **kwargs):
            self.assertEqual(model.calls, [1.])
            self.assertEqual(params['radius'], .25)
            candidate = np.array([[0.], [1.]])
            return candidate, 1.1, candidate, 1., np.zeros((2, 1)), True
        with patch.object(hktr, '_interpolation_inconsistency', side_effect=check), \
             patch.object(hktr, '_rebuild_local_surrogate', wraps=hktr._rebuild_local_surrogate) as rebuild, \
             patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve) as inner, \
             contextlib.redirect_stdout(io.StringIO()):
            hktr.tr_Kernel(model, Gauss(1.), params)
        rebuild.assert_called_once()
        inner.assert_called_once()
        self.assertEqual(model.calls, [1., 0.])

    def test_rebuild_restores_missing_current_iterate_from_known_data(self):
        kernel = Gauss(1.)
        X = np.array([[0., .5, -.5, -1.], [1., 1., 1., 1.]])
        values = (1. + .5*X[0]**2).reshape(-1, 1)
        gradients = X[:1].copy()
        mu = np.array([[1.], [1.]])
        kept, values, gradients, alpha = hktr._rebuild_local_surrogate(
            kernel, X, values, gradients, mu, 1.5, np.array([1.]), parameters())
        self.assertLess(kept.shape[1], X.shape[1])
        np.testing.assert_array_equal(kept[:, 0], mu[:, 0])
        self.assertIsNone(hktr._surrogate_inconsistency(
            Model(), kernel, alpha, kept, mu, 1.5, np.array([1.]), parameters(), 1.))


if __name__ == '__main__':
    unittest.main()
