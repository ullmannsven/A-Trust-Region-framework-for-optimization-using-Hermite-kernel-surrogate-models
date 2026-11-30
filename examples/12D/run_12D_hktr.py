import functions.models.model as models
import functions.analysis.results_analysis as result_analysis

gamma_list = [0.001]
amount_of_iters = 5
model  = models.buildingFloor()

TR_parameters={'radius': 200, 'inner_solver': 'scipy_penalty', 'penalty_factor': 1000., 'sub_tolerance': 5e-4, 
               'max_iterations': 100, 'max_iterations_subproblem': 30, 'FOC_tolerance': 5e-4, 'J_tolerance': 1e-12,
               'beta_1': 0.5, 'beta_2': 0.95, 'rho': 0.9, 'max_amount_interpolation_points': 15, 
               'cond_threshold': 1e21, 'gamma_adaptive': False, 'balls': False, 'RKHS_norm_samples': 0}

optim_data = result_analysis.optimize_all(model, gamma_list, TR_parameters, amount_of_iters)
result_analysis.report_kernel_TR(optim_data, gamma_list, amount_of_iters)
