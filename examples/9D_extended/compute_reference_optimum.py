"""Computes the reference optimal value J* of the extended 9D example for a
given tau (used as 'error in J' reference by all runners). The result has to be
entered in NonlinearModelExtended.J_OPT_BY_TAU in functions/models/model.py.

J has the scale 1e-6, so the L-BFGS-B ftol criterion (relative to max(|J|, 1))
is switched off and only the projected gradient tolerance is used.
"""
import functions.models.model as models
import numpy as np
from scipy.optimize import minimize

tau = 5.0
model = models.NonlinearModelExtended(tau=tau)
w_ref = models.NonlinearModelExtended.W_REF
model.compute_reference_from_weights(w_ref)
print(f'tau = {tau}, J(w_ref) = {model.compute_objective(w_ref):.10e}')

cache = {}
def fun_and_grad(w):
    key = tuple(np.round(w, 15))
    if key not in cache:
        J, g = model.getFuncAndGradient(w)
        cache[key] = (float(J), np.asarray(g).reshape(-1))
    return cache[key]

starts = [w_ref.astype(float)] + [np.random.default_rng(i).uniform(0, 10, 9) for i in range(3)]
best = None
for k, w0 in enumerate(starts):
    res = minimize(fun_and_grad, w0, jac=True, method='L-BFGS-B', bounds=[model.parameter_space] * model.dim,
                   options={'ftol': 0.0, 'gtol': 1e-13, 'maxiter': 500})
    print(f'start {k}: J* = {res.fun:.10e}, |w* - w_ref|_inf = {np.abs(res.x - w_ref).max():.3e}, '
          f'nit = {res.nit}, message = {res.message}')
    if best is None or res.fun < best.fun:
        best = res
print(f'\nbest J* = {best.fun:.10e}\nw* = {best.x}')
