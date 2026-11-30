import ast
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from functions.HKTR.kernel import Gauss
from functions.HKTR.kernel_width_hermite_TR import FittedKernelSurrogate


class SurrogateDiagnosticsTests(unittest.TestCase):
    def test_snapshot_is_independent_and_interpolates_training_data(self):
        kernel = Gauss(1.)
        X = np.array([[0., .5], [1., 1.]])
        rhs = np.array([[1.], [1.125], [0.], [.5]])
        alpha = np.linalg.solve(kernel.getGramHermite(X[:-1], X[:-1]), rhs)
        surrogate = FittedKernelSurrogate(kernel, X, alpha)
        self.assertAlmostEqual(surrogate([0.]), 1.)
        self.assertAlmostEqual(surrogate([.5]), 1.125)
        kernel.gamma = 3.
        X[:] = 9.
        alpha[:] = 0.
        self.assertAlmostEqual(surrogate([.5]), 1.125)
        with self.assertRaises(ValueError):
            surrogate([.5, 1.])

    def test_diagonal_plot_reuses_fom_samples_and_saves_arrays(self):
        import matplotlib
        matplotlib.use('Agg')
        path = Path(__file__).resolve().parents[1] / 'examples/9D/run_9d_hktr.py'
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'plot_diagonal_surrogates')
        namespace = {'np': np, '__file__': str(path)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        calls = []
        def objective(mu):
            calls.append(mu.copy())
            return float(np.sum(mu))
        model = SimpleNamespace(dim=9, parameter_space=[0., 10.],
                                domain=SimpleNamespace(comm=SimpleNamespace(rank=0)),
                                compute_objective=objective)
        data = {'surrogates': [[lambda mu: np.sum(mu) + 1.], [lambda mu: np.sum(mu) - 2.]]}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            namespace['plot_diagonal_surrogates'](model, data, [.008, .009], 3, directory)
            self.assertEqual(len(calls), 3)
            np.testing.assert_array_equal(calls, np.repeat([[0.], [5.], [10.]], 9, axis=1))
            files = list(Path(directory).glob('*.npz'))
            self.assertEqual(len(files), 2)
            self.assertEqual(len(list(Path(directory).glob('*.png'))), 2)
            with np.load(Path(directory) / 'diagonal_gamma_0_0.008.npz') as saved:
                np.testing.assert_array_equal(saved['true_values'], [0., 45., 90.])
                np.testing.assert_array_equal(saved['surrogate_values'], [[1., 46., 91.]])


if __name__ == '__main__':
    unittest.main()
