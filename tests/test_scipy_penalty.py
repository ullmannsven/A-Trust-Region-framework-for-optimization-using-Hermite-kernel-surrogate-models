import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from functions.HKTR import kernel_width_hermite_TR as hktr
from functions.HKTR.kernel import Gauss
from test_hktr_subproblem import Model, QuadraticKernel as BaseQuadraticKernel, parameters


class QuadraticKernel(BaseQuadraticKernel):
    def evalGrad(self, mu, *args, **kwargs):
        return super().evalGrad(mu, *args)


class ScipyPenaltyTests(unittest.TestCase):
    def solve(self, kernel, **overrides):
        mu = np.array([[1.], [1.]])
        return hktr.solve_subproblem_scipyBFGS(
            Model(), kernel, None, mu, None, mu, parameters(**overrides),
            RKHS_norm=1.)

    def test_two_scipy_stages_without_handwritten_solver(self):
        kernel = QuadraticKernel()
        calls = []
        def minimize(fun, x, **kwargs):
            calls.append(kwargs)
            first = len(calls) == 1
            np.testing.assert_array_equal(x, [1. if first else .75])
            self.assertEqual(kwargs['options']['maxiter'], 1 if first else 30)
            self.assertEqual(kwargs['options']['gtol'], 0. if first else 1e-8)
            outside = np.array([-1.])
            self.assertGreater(fun(outside), kernel.evalFunc(outside))
            np.testing.assert_array_equal(kwargs['jac'](outside), [-1.])
            return dict(x=np.array([.75 if first else .5]), success=False)
        with patch.object(hktr, 'minimize', side_effect=minimize), \
             patch.object(hktr, 'solve_subproblem_BFGS', side_effect=AssertionError):
            result = self.solve(kernel, radius=1.)
        self.assertEqual(len(calls), 2)
        self.assertTrue(result[-1])
        self.assertEqual(result[1], 1.28125)
        self.assertEqual(result[3], 1.125)
        np.testing.assert_array_equal(result[2], [[.75], [1.]])

    def test_invalid_or_worse_second_result_keeps_reference(self):
        for candidate in [0., .8, float('nan'), 3.]:
            with self.subTest(candidate=candidate), patch.object(hktr, 'minimize', side_effect=[
                    dict(x=np.array([.75]), success=False),
                    dict(x=np.array([candidate]), success=False)]):
                result = self.solve(QuadraticKernel(), radius=.3)
            self.assertTrue(result[-1])
            np.testing.assert_array_equal(result[0], [[.75], [1.]])

    def test_callback_improvement_survives_invalid_final_result(self):
        calls = []
        def minimize(fun, x, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                return dict(x=np.array([.75]), success=False)
            kwargs['callback'](np.array([.5]))
            return dict(x=np.array([np.nan]), success=False)
        with patch.object(hktr, 'minimize', side_effect=minimize):
            result = self.solve(QuadraticKernel(), radius=1.)
        self.assertTrue(result[-1])
        self.assertEqual(result[0][0, 0], .5)
        self.assertEqual(result[2][0, 0], .75)

    def test_boundary_reference_skips_second_solve(self):
        with patch.object(hktr, 'minimize', return_value=dict(x=np.array([.75]), success=False)) as solve:
            result = self.solve(QuadraticKernel(), radius=.2)
        solve.assert_called_once()
        self.assertTrue(result[-1])

    def test_unusable_first_step_does_not_start_second_solve(self):
        for candidate in [1., 1.1, 0.]:
            with self.subTest(candidate=candidate), patch.object(hktr, 'minimize',
                    return_value=dict(x=np.array([candidate]), success=True)) as solve:
                result = self.solve(QuadraticKernel(), radius=.3)
            solve.assert_called_once()
            self.assertFalse(result[-1])
            self.assertIsNone(result[1])

    def test_second_stage_numerical_failure_retains_reference(self):
        with patch.object(hktr, 'minimize', side_effect=[
                dict(x=np.array([.75]), success=False), np.linalg.LinAlgError()]):
            result = self.solve(QuadraticKernel(), radius=1.)
        self.assertTrue(result[-1])
        np.testing.assert_array_equal(result[0], result[2])

    def test_real_scipy_solver_with_inactive_penalty(self):
        result = self.solve(QuadraticKernel(), radius=100.)
        self.assertTrue(result[-1])
        self.assertAlmostEqual(result[0][0, 0], 0., places=6)

    def test_ball_mode_uses_fixed_outer_center_and_no_rkhs(self):
        kernel = QuadraticKernel()
        calls = []
        def minimize(fun, x, **kwargs):
            calls.append(1)
            self.assertAlmostEqual(fun(np.array([.5])), 1.125 + 1000 * .2)
            # Second point is near the reference .75 but outside the ball at 1.
            return dict(x=np.array([.75 if len(calls) == 1 else .5]), success=True)
        mu = np.array([[1.], [1.]])
        with patch.object(kernel, 'getRKHSNorm', side_effect=AssertionError), \
             patch.object(kernel, 'powerFuncSingle', side_effect=AssertionError), \
             patch.object(hktr, 'minimize', side_effect=minimize):
            result = hktr.solve_subproblem_scipyBFGS(
                Model(), kernel, None, mu, None, mu, parameters(balls=True, radius=.3))
        self.assertEqual(len(calls), 2)
        self.assertTrue(result[-1])
        np.testing.assert_array_equal(result[0], [[.75], [1.]])

    def test_real_scipy_ball_mode(self):
        kernel = QuadraticKernel()
        with patch.object(kernel, 'powerFuncSingle', side_effect=AssertionError):
            result = self.solve(kernel, balls=True, radius=2.)
        self.assertTrue(result[-1])
        self.assertAlmostEqual(result[0][0, 0], 0., places=6)

    def test_outer_dispatches_scipy_and_checks_fom(self):
        model = Model()
        candidate = np.array([[0.], [1.]])
        result_inner = (candidate, 1.1, candidate, 1., np.zeros((2, 1)), True)
        with patch.object(hktr, 'solve_subproblem_scipyBFGS', return_value=result_inner) as solve, \
             patch.object(hktr, 'solve_subproblem_BFGS', side_effect=AssertionError), \
             contextlib.redirect_stdout(io.StringIO()):
            result = hktr.tr_Kernel(model, Gauss(gamma=1.), parameters(inner_solver='scipy_penalty'))
        solve.assert_called_once()
        self.assertEqual(model.calls, [1., 0.])
        np.testing.assert_array_equal(result[0], candidate)

    def test_invalid_solver_fails_before_fom_evaluation(self):
        model = Model()
        with self.assertRaises(ValueError):
            hktr.tr_Kernel(model, Gauss(gamma=1.), parameters(inner_solver='typo'))
        self.assertEqual(model.calls, [])


if __name__ == '__main__':
    unittest.main()
