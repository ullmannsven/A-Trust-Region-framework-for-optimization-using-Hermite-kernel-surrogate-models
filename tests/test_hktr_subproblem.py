import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from functions.HKTR import kernel_width_hermite_TR as hktr
from functions.HKTR.kernel import Gauss


def parameters(**overrides):
    params = dict(radius=0.25, beta_2=0.95, gamma_adaptive=False,
                  sub_tolerance=1e-8, max_iterations_subproblem=30,
                  RKHS_norm=1., RKHS_train_values=None, RKHS_rhs=None,
                  starting_parameter=np.array([1., 1.]), max_iterations=1,
                  FOC_tolerance=1e-8, J_tolerance=1e-12, beta_1=0.5,
                  rho=0.9, max_amount_interpolation_points=5,
                  cond_threshold=1e19)
    params.update(overrides)
    return params


class QuadraticKernel:
    """Exact surrogate with a controllable power function; no FOM calls."""

    def __init__(self, power=lambda x: abs(x[0] - 1.)):
        self.power = power
        self.accepted = []
        self.norm_calls = 0

    def evalFunc(self, mu, *args):
        x = np.asarray(mu).reshape(-1)
        return 1. + 0.5 * (x @ x)

    def evalGrad(self, mu, *args):
        x = np.asarray(mu).reshape(-1)
        self.accepted.append(x.copy())
        return x.reshape(-1, 1)

    def powerFuncSingle(self, mu, *args):
        return self.power(np.asarray(mu).reshape(-1))

    def getRKHSNorm(self, *args):
        self.norm_calls += 1
        return 1.


class Model:
    dim = 1
    pyMOR = False
    parameter_space = (-2., 2.)
    RKHS_explicit = False

    def __init__(self):
        self.calls = []

    def getFuncAndGradient(self, mu):
        x = float(np.asarray(mu).reshape(-1)[0])
        self.calls.append(x)
        return 1. + 0.5*x*x, np.array([x])


class SubproblemTests(unittest.TestCase):
    def solve(self, kernel, params=None, model=None, mu=None, **kwargs):
        params = parameters() if params is None else params
        model = Model() if model is None else model
        mu = np.array([[1.], [1.]]) if mu is None else mu
        return hktr.solve_subproblem_BFGS(
            model, kernel, None, mu, None, mu, params, None, None, **kwargs)

    def test_every_inner_step_is_feasible_and_decreases_surrogate(self):
        kernel = QuadraticKernel()
        model = Model()
        mu, J_AGC, mu_AGC, J, gradient, success = self.solve(kernel, model=model)
        self.assertTrue(success)
        self.assertEqual(mu_AGC[0, 0], 0.75)
        self.assertEqual(J_AGC, kernel.evalFunc(mu_AGC[:-1]))
        self.assertLessEqual(J, J_AGC)
        for previous, current in zip(kernel.accepted, kernel.accepted[1:]):
            s = current - previous
            self.assertLessEqual(kernel.evalFunc(current),
                                 kernel.evalFunc(previous) + 1e-4*(previous @ s))
            self.assertLessEqual(kernel.power(current),
                                 0.25*kernel.evalFunc(current))
        self.assertGreaterEqual(kernel.power(mu[:-1, 0]), 0.95*0.25*J)
        self.assertEqual(kernel.norm_calls, 1)
        self.assertEqual(model.calls, [])

    def test_supplied_norm_is_reused(self):
        kernel = QuadraticKernel()
        self.solve(kernel, RKHS_norm=1.)
        self.assertEqual(kernel.norm_calls, 0)

    def test_iteration_limit_still_returns_first_feasible_agc(self):
        result = self.solve(QuadraticKernel(), parameters(max_iterations_subproblem=1))
        self.assertTrue(result[-1])
        np.testing.assert_array_equal(result[0], result[2])

    def test_inner_tolerance_does_not_skip_agc(self):
        result = self.solve(QuadraticKernel(), parameters(sub_tolerance=2.))
        self.assertTrue(result[-1])
        self.assertIsNotNone(result[2])

    def test_failure_before_agc_has_no_acceptance_threshold(self):
        result = self.solve(QuadraticKernel(power=lambda x: 100.),
                            parameters(max_backtracking=3))
        self.assertFalse(result[-1])
        self.assertIsNone(result[1])
        self.assertIsNone(result[2])
        self.assertEqual(result[0][0, 0], 1.)

    def test_failure_after_agc_returns_last_feasible_point(self):
        kernel = QuadraticKernel(power=lambda x: 0. if x[0] >= 0.5 else 100.)
        result = self.solve(kernel, parameters(max_backtracking=3))
        self.assertTrue(result[-1])
        self.assertEqual(result[0][0, 0], 0.5)
        self.assertEqual(result[2][0, 0], 0.5)

    def test_projection_respects_pymor_component_ranges(self):
        model = SimpleNamespace(
            dim=2, pyMOR=True, RKHS_explicit=False,
            parameter_space=SimpleNamespace(
                parameters={'a': 1, 'b': 1},
                ranges={'a': (0.5, 1.), 'b': (1., 2.)}))
        kernel = QuadraticKernel(power=lambda x: 0.)
        mu = np.array([[0.8], [1.5], [1.]])
        result = self.solve(kernel, model=model, mu=mu)
        self.assertTrue(result[-1])
        np.testing.assert_allclose(result[0][:2, 0], [0.5, 1.])

    def test_adaptive_width_fails_explicitly(self):
        with self.assertRaises(NotImplementedError):
            self.solve(QuadraticKernel(), parameters(gamma_adaptive=True))


class OuterIntegrationTests(unittest.TestCase):
    def test_ball_mode_skips_all_norm_computation(self):
        model = Model()
        kernel = Gauss(gamma=1.)
        params = parameters(balls=True)
        del params['RKHS_norm']
        with patch.object(hktr, 'computeDataForRKHSNorm', side_effect=AssertionError), \
             patch.object(kernel, 'getRKHSNorm', side_effect=AssertionError), \
             patch.object(kernel, 'powerFuncSingle', side_effect=AssertionError), \
             contextlib.redirect_stdout(io.StringIO()):
            result = hktr.tr_Kernel(model, kernel, params)
        self.assertEqual(result[3:6], (None, None, None))
        self.assertEqual(params['RKHS_offline_evaluations'], 0)

    def test_offline_cost_is_measured_rather_than_assumed(self):
        class CountedModel(Model):
            fomCounter = 0

            def getFuncAndGradient(self, mu):
                self.fomCounter += 1
                return super().getFuncAndGradient(mu)

        model = CountedModel()
        kernel = Gauss(gamma=1.)
        params = parameters(RKHS_norm=None, RKHS_norm_samples=99)

        def sample(model, params):
            for x in (0., 0.1, 0.2):
                model.getFuncAndGradient(np.array([x]))
            return np.array([[0.]]), np.array([[1.], [0.]])

        mu = np.array([[0.], [1.]])
        accepted = (mu, 1.1, mu.copy(), 1., np.array([[0.], [0.]]), True)
        with patch.object(hktr, 'computeDataForRKHSNorm', side_effect=sample), \
             patch.object(kernel, 'getRKHSNorm', return_value=1.), \
             patch.object(hktr, 'solve_subproblem_BFGS', return_value=accepted), \
             contextlib.redirect_stdout(io.StringIO()):
            hktr.tr_Kernel(model, kernel, params)
        self.assertEqual(params['RKHS_offline_evaluations'], 3)
        self.assertEqual(model.fomCounter, 5)

    def test_zero_rkhs_samples_uses_unit_norm_without_offline_work(self):
        for explicit, cached in ((False, None), (True, None), (False, 9.)):
            with self.subTest(explicit=explicit, cached=cached):
                model = Model()
                model.RKHS_explicit = explicit
                kernel = Gauss(1.)
                params = parameters(RKHS_norm_samples=0, RKHS_norm=cached)
                mu = np.array([[0.], [1.]])
                accepted = (mu, 1.1, mu.copy(), 1., np.zeros((2, 1)), True)
                with patch.object(hktr, 'computeDataForRKHSNorm', side_effect=AssertionError), \
                     patch.object(model, 'compute_RKHS_norm', create=True, side_effect=AssertionError), \
                     patch.object(kernel, 'getRKHSNorm', side_effect=AssertionError), \
                     patch.object(hktr, 'solve_subproblem_BFGS', return_value=accepted) as inner, \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = hktr.tr_Kernel(model, kernel, params)
                self.assertEqual(result[3:6], (1., None, None))
                self.assertEqual(inner.call_args.kwargs['RKHS_norm'], 1.)
                self.assertEqual(params['RKHS_offline_evaluations'], 0)
                self.assertEqual(model.calls, [1., 0.])

    def test_repeated_failure_stops_with_current_foc_available(self):
        model = Model()
        mu = np.array([[1.], [1.]])
        failed_result = (mu, None, None, 1.5, np.array([[1.], [0.]]), False)
        with patch.object(hktr, 'solve_subproblem_BFGS', return_value=failed_result) as solve, \
             contextlib.redirect_stdout(io.StringIO()):
            params = parameters(radius=np.finfo(float).eps)
            result = hktr.tr_Kernel(model, Gauss(gamma=1.), params)
        self.assertEqual(solve.call_count, 4)
        np.testing.assert_array_equal(result[0], mu)
        self.assertEqual(result[1], [1., 1., 1.])
        self.assertEqual(params['radius'], np.finfo(float).eps)
        self.assertEqual(params['termination_reason'], 'subproblem_stagnation')
        self.assertEqual(model.calls, [1., 0.])

    def test_initial_stationarity_avoids_subproblem_and_duplicate_fom(self):
        model = Model()
        with patch.object(hktr, 'solve_subproblem_BFGS') as solve, \
             contextlib.redirect_stdout(io.StringIO()):
            result = hktr.tr_Kernel(
                model, Gauss(gamma=1.), parameters(starting_parameter=np.array([0., 1.])))
        solve.assert_not_called()
        self.assertEqual(model.calls, [0.])
        self.assertEqual(result[1], [0.])

    def test_missing_agc_enriches_and_retries_at_same_iterate(self):
        model = Model()
        attempts = []

        def solve(model, kernel, alpha, X_train, rhs, mu_k, params, *args, **kwargs):
            attempts.append(mu_k.copy())
            if len(attempts) == 1:
                return mu_k.copy(), None, None, 1.5, np.array([[1.], [0.]]), False
            np.testing.assert_array_equal(mu_k[:, 0], [1., 1.])
            self.assertIn(0., X_train[0])
            self.assertEqual(params['radius'], 0.25)
            self.assertAlmostEqual(kernel.evalFunc(np.array([0.]), X_train[:-1], alpha), 1.)
            mu = np.array([[0.5], [1.]])
            return mu, 1.2, mu.copy(), 1.125, np.array([[0.5], [0.]]), True

        with patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve), \
             patch.object(hktr, 'remove_far_away_points', wraps=hktr.remove_far_away_points) as far, \
             patch.object(hktr, 'remove_similar_points', wraps=hktr.remove_similar_points) as similar, \
             contextlib.redirect_stdout(io.StringIO()):
            result = hktr.tr_Kernel(model, Gauss(gamma=1.), parameters())
        self.assertEqual(len(attempts), 2)
        self.assertEqual(model.calls, [1., 0., 0.5])
        self.assertEqual(result[0][0, 0], 0.5)
        self.assertGreaterEqual(far.call_count, 2)
        self.assertGreaterEqual(similar.call_count, 2)


class ProtectedIterateTests(unittest.TestCase):
    def test_condition_cleanup_preserves_each_protected_position(self):
        X = np.array([[0., 0.001, 0.002], [1., 1., 1.]])
        y = np.array([[10.], [20.], [30.]])
        grad = np.array([[11., 21., 31.]])
        for idx in range(3):
            with self.subTest(idx=idx), contextlib.redirect_stdout(io.StringIO()):
                kept, values, gradients = hktr.remove_similar_points(
                    X, y, grad, Gauss(gamma=1.), 1.,
                    parameters(cond_threshold=3.), protected_mu=X[:, idx])
                np.testing.assert_array_equal(kept, X[:, idx:idx+1])
                np.testing.assert_array_equal(values, y[idx:idx+1])
                np.testing.assert_array_equal(gradients, grad[:, idx:idx+1])

    def test_distance_cleanup_keeps_protected_point_outside_nearest_set(self):
        X = np.array([[0., 1., 2.], [1., 1., 1.]])
        kept, values, gradients = hktr.remove_far_away_points(
            X, np.array([[10.], [20.], [30.]]), np.array([[11., 21., 31.]]),
            X[:, 2:3], parameters(max_amount_interpolation_points=1),
            protected_mu=X[:, 0:1])
        np.testing.assert_array_equal(kept, X[:, 0:1])
        np.testing.assert_array_equal(values, [[10.]])
        np.testing.assert_array_equal(gradients, [[11.]])

    def test_duplicate_recovery_preserves_original_data(self):
        mu = np.array([[1.], [1.]])
        with contextlib.redirect_stdout(io.StringIO()):
            kept, values, gradients = hktr.create_training_dataset(
                Gauss(gamma=1.), mu, np.zeros((2, 1)), Model(), mu,
                np.array([[1.5]]), np.array([[1.]]),
                parameters(cond_threshold=3.), protected_mu=mu)
            # Internal enrichment pruning must also protect the current data.
            self.assertEqual(kept.shape[1], 1)
            kept, values, gradients = hktr.remove_similar_points(
                kept, values, gradients, Gauss(gamma=1.), 1.,
                parameters(cond_threshold=3.), protected_mu=mu)
        np.testing.assert_array_equal(kept, mu)
        np.testing.assert_array_equal(values, [[1.5]])
        np.testing.assert_array_equal(gradients, [[1.]])

    def test_recovery_rejection_and_acceptance_preserve_active_iterate(self):
        attempts = []
        def solve(model, kernel, alpha, X, rhs, mu, params, *args, **kwargs):
            attempts.append(mu.copy())
            # The one-point budget must retain the current iterate, including
            # after a recovery point and after a rejected candidate are added.
            np.testing.assert_array_equal(X, mu)
            if len(attempts) == 1:
                return mu.copy(), None, None, 1.5, np.array([[1.], [0.]]), False
            candidate = np.array([[0.5], [1.]])
            threshold = 1. if len(attempts) == 2 else 1.2
            return candidate, threshold, candidate.copy(), 1.125, np.array([[0.5], [0.]]), True

        with patch.object(hktr, 'solve_subproblem_BFGS', side_effect=solve), \
             patch.object(hktr, 'remove_similar_points', wraps=hktr.remove_similar_points) as cleanup, \
             contextlib.redirect_stdout(io.StringIO()):
            result = hktr.tr_Kernel(Model(), Gauss(gamma=1.),
                                    parameters(max_amount_interpolation_points=1))
        self.assertEqual(len(attempts), 3)
        np.testing.assert_array_equal(result[0], [[0.5], [1.]])
        np.testing.assert_array_equal(cleanup.call_args.args[0], result[0])
        np.testing.assert_array_equal(cleanup.call_args.kwargs['protected_mu'], result[0])




class BallSubproblemTests(unittest.TestCase):
    def test_ball_is_centered_at_outer_iterate_and_never_uses_power(self):
        kernel = QuadraticKernel()
        model = Model()
        mu = np.array([[1.], [1.]])
        with patch.object(kernel, 'powerFuncSingle', side_effect=AssertionError), \
             patch.object(kernel, 'getRKHSNorm', side_effect=AssertionError):
            result = hktr.solve_subproblem_BFGS_balls(
                model, kernel, None, mu, None, mu, parameters())
        self.assertTrue(result[-1])
        self.assertAlmostEqual(result[0][0, 0], 0.75)
        for x in kernel.accepted:
            self.assertLessEqual(np.linalg.norm(x - mu[:-1, 0]), 0.25)
        self.assertEqual(model.calls, [])

    def test_distance_is_euclidean_and_not_a_per_component_bound(self):
        model = SimpleNamespace(dim=2, pyMOR=False, parameter_space=(-2., 2.))
        kernel = QuadraticKernel()
        mu = np.array([[1.], [1.], [1.]])
        params = parameters(max_iterations_subproblem=1)
        result = hktr.solve_subproblem_BFGS_balls(
            model, kernel, None, mu, None, mu, params)
        self.assertTrue(result[-1])
        np.testing.assert_allclose(result[0][:-1, 0], [0.875, 0.875])
        self.assertLessEqual(np.linalg.norm(result[0][:-1] - mu[:-1]), 0.25)

    def test_ball_mode_does_not_require_positive_surrogate(self):
        class NegativeQuadratic(QuadraticKernel):
            def evalFunc(self, mu, *args):
                return super().evalFunc(mu, *args) - 10.

        kernel = NegativeQuadratic()
        mu = np.array([[1.], [1.]])
        result = hktr.solve_subproblem_BFGS_balls(
            Model(), kernel, None, mu, None, mu, parameters())
        self.assertTrue(result[-1])
        self.assertLess(result[3], 0.)


if __name__ == '__main__':
    unittest.main()
