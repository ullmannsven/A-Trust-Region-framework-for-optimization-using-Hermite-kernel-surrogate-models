"""HKTR on the extended semilinear example

    -Delta u - tau u + sigma(x; mu) u^3 = f  in Omega,  u = 0 on dOmega,

i.e. the 9D example with an additional destabilizing term -tau u (tau < 2 pi^2).
"""
import functions.models.model as models
import functions.analysis.results_analysis as result_analysis
import numpy as np

tau = 5.0
model = models.NonlinearModelExtended(tau=tau)

w_ref = models.NonlinearModelExtended.W_REF
u_ref = model.compute_reference_from_weights(w_ref)
J_test_ref = model.compute_objective(w_ref)

gamma_list = [0.008]
amount_of_iters = 5

TR_parameters={'radius': 100, 'inner_solver': 'scipy_penalty', 'penalty_factor': 1000., 'sub_tolerance': 7.5e-5, 
               'max_iterations': 100, 'max_iterations_subproblem': 30, 'FOC_tolerance': 7.5e-5, 'J_tolerance': 1e-12,
               'beta_1': 0.5, 'beta_2': 0.95, 'rho': 0.9, 'max_amount_interpolation_points': 20, 
               'cond_threshold': 1e20, 'gamma_adaptive': False, 'balls': False, 'RKHS_norm_samples': 0}

optim_data = result_analysis.optimize_all(model, gamma_list, TR_parameters, amount_of_iters)
result_analysis.report_kernel_TR(optim_data, gamma_list, amount_of_iters)
