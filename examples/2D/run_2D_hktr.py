import functions.models.model as models
import functions.anaylsis.results_analysis as result_analysis

gamma_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
amount_of_iters = 5
model  = models.twoDStuff()

TR_parameters={'radius': 1, 'sub_tolerance': 1e-4, 'max_iterations': 100, 'max_iterations_subproblem': 30, 'FOC_tolerance': 1e-4, 'J_tolerance': 1e-12,
               'beta_1': 0.5, 'beta_2': 0.95, 'rho': 0.9, 'max_amount_interpolation_points': 10, 'cond_threshold': 1e20, 'gamma_adaptive': False, 'balls': True, 'RKHS_norm_samples': 50}

optim_data = result_analysis.optimize_all(model, gamma_list, TR_parameters, amount_of_iters)
result_analysis.report_kernel_TR(optim_data, gamma_list, amount_of_iters)
