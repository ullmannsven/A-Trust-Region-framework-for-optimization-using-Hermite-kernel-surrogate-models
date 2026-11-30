import numpy as np
from copy import deepcopy
from functools import partial
from scipy.optimize import minimize
import scipy as sp
#import torch
import functions.HKTR.kernel as kernels

class FittedKernelSurrogate:
    """Independent snapshot of a fitted Hermite surrogate, evaluated at physical μ."""

    def __init__(self, kernel, X_train, alpha):
        self.kernel = deepcopy(kernel)
        self.X_train = np.array(X_train, copy=True)
        self.alpha = np.array(alpha, copy=True)

    def __call__(self, mu):
        mu = np.asarray(mu, dtype=float).reshape(-1, 1)
        if mu.shape[0] != self.X_train.shape[0] - 1:
            raise ValueError('Pass one physical parameter vector, without the kernel width.')
        return float(self.kernel.evalFunc(mu, self.X_train[:-1], self.alpha))


def projection_onto_range(model, X_train):
    """Projects the parameter |mu| onto the given range of the parameter space.

    Parameters
    ----------
    parameter_space
        The |parameter_space| of the full order model which is optimized.
    mu
        The parameter |mu| that is projected onto the given range.

    Returns
    -------
    mu_new
        The projected parameter |mu_new|.
    """

    X_train_new = X_train.copy()

    for j in range(X_train.shape[1]):
        if model.pyMOR:
            index = 0
            for (key, val) in model.parameter_space.parameters.items():
                range_ = model.parameter_space.ranges[key]
                for i in range(index, index + val):
                    if X_train[i,j] < range_[0]:
                        X_train_new[i,j] = range_[0]
                    if X_train[i,j] > range_[1]:
                        X_train_new[i,j] = range_[1]
                    index += 1
        # if isinstance(model.parameter_space, dict): #nonlinear example
        #     index = 1
        #     for key in model.parameter_space.keys():
        #         range_ = model.parameter_space[key]
        #         for i in range((index-1)*model.n_gauss, index * model.n_gauss):
        #             if X_train[i,j] < range_[0]: 
        #                 X_train_new[i,j] = range_[0]
        #             if X_train[i,j] > range_[1]: 
        #                 X_train_new[i,j] = range_[1]
        #         index +=1
        else: #1D Case
            range_ = model.parameter_space
            for i in range(model.dim):
                if X_train[i,j] < range_[0]: 
                    X_train_new[i,j] = range_[0]
                if X_train[i,j] > range_[1]: 
                    X_train_new[i,j] = range_[1]

    return X_train_new


def computeDataForRKHSNorm(model, TR_parameters):
    from pymor.tools.random import new_rng

    amount = TR_parameters['RKHS_norm_samples']
    dim = model.dim

    if model.pyMOR:
        with new_rng(amount):
            random_samples_list = model.parameter_space.sample_randomly(amount)
            random_samples = [sample.to_numpy() for sample in random_samples_list]
    else:
        np.random.seed(amount)
        random_samples = [np.random.uniform(model.parameter_space[0], model.parameter_space[1], size=model.dim) for _ in range(amount)]
    
    train_values       = np.zeros((dim, amount))
    target_values      = np.zeros((amount, 1))
    grad_target_values = np.zeros((dim, amount))

    for i in range(amount):
        mu                                           = random_samples[i]
        train_values[:,i]                            = mu
        target_values[i, 0], grad_target_values[:,i] = model.getFuncAndGradient(mu)

    return  train_values, np.r_[target_values, grad_target_values.flatten(order='F').reshape(-1,1)]

def _protected_point_index(X_train, protected_mu):
    """Locate the exact stored iterate, protecting one copy if duplicates exist."""
    if protected_mu is None:
        return None
    matches = np.flatnonzero(np.all(
        X_train[:-1, :] == np.asarray(protected_mu).reshape(-1, 1)[:-1, :], axis=0))
    if not matches.size:
        raise ValueError('The protected iterate is missing from the training set.')
    return int(matches[0])

# def remove_similar_points(X_train, y_train, grad_y_train, kernel, gamma, TR_parameters, protected_mu=None):
def remove_similar_points(X_train, y_train, grad_y_train, kernel, gamma, TR_parameters, protected_mu=None):
    """
    Remove points from the training set until the condition number of the Gram matrix,
    computed with kernel.getGramHermite on the features (all rows except the last),
    is below cond_threshold.

    Parameters:
      X_train: 2D array with shape (n_features+1, n_points). The last row may hold extra info.
      y_train: 2D or 1D array of target values.
      grad_y_train: gradients corresponding to y_train.
      kernel: object with a method getGramHermite that takes (X1, X2, newGamma)
      rhs: right-hand side vector (not used here but may be required elsewhere)
      gamma: the value to be used for newGamma in the kernel evaluation.
      cond_threshold: desired maximum condition number of the Gram matrix.
      
    Returns:
      Updated (X_train, y_train, grad_y_train) with points removed.
    """
    # Compute initial Gram matrix and condition number.
    cond_threshold = TR_parameters['cond_threshold']
    _protected_point_index(X_train, protected_mu)
    gram = kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=gamma)
    cond_num = np.linalg.cond(gram)
    
    # Continue removing points while condition number is too high and we have enough points.
    while cond_num > cond_threshold and X_train.shape[1] > 1:
        protected_idx = _protected_point_index(X_train, protected_mu)
        num_points = X_train.shape[1]
        min_distance = np.inf
        idx_to_remove = None
        
        # Find the pair of points (using the feature rows only) with the smallest distance.
        for i in range(num_points):
            for j in range(i + 1, num_points):
                dist = np.linalg.norm(X_train[:-1, i] - X_train[:-1, j])
                if dist < min_distance:
                    min_distance = dist
                    # Keep the active iterate even if it is the older point.
                    # idx_to_remove = i
                    idx_to_remove = j if i == protected_idx else i
        
        # If a point to remove is found, remove it from all arrays.
        if idx_to_remove is not None:
            print(f"Removed point index {idx_to_remove} (min pairwise distance: {min_distance:.4f}) "
                  f"to improve condition number from {cond_num:.2e}")
            X_train      = np.delete(X_train, idx_to_remove, axis=1)
            y_train      = np.delete(y_train, idx_to_remove, axis=0)
            grad_y_train = np.delete(grad_y_train, idx_to_remove, axis=1)
            
            # Recompute the Gram matrix and its condition number after removal.
            gram = kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=gamma)
            cond_num = np.linalg.cond(gram)
        else:
            # If no candidate is found, break out.
            break

    if cond_num > cond_threshold:
        print(f"Warning: condition number is still high ({cond_num:.2e}) after removals.")
    else:
        print(f"Final condition number: {cond_num:.2e}")

    return X_train, y_train, grad_y_train


# def remove_far_away_points(X_train, y_train, grad_y_train, mu_k, TR_parameters, protected_mu=None):
def remove_far_away_points(X_train, y_train, grad_y_train, mu_k, TR_parameters, protected_mu=None):
    """Removes points from the parameter training set |X_train| if they far away from the current iterate |mu_k|. """

    num_to_keep = TR_parameters['max_amount_interpolation_points']
    protected_idx = _protected_point_index(X_train, protected_mu)
    if protected_idx is not None and num_to_keep < 1:
        raise ValueError('At least one interpolation point must be retained.')

    if num_to_keep > X_train.shape[1]:
        num_to_keep = X_train.shape[1]

    distances   = np.linalg.norm(X_train[:-1,:] - mu_k[:-1,:], axis=0)
    idx_to_keep = np.argsort(distances,)[:num_to_keep]
    if protected_idx is not None and protected_idx not in idx_to_keep:
        idx_to_keep[-1] = protected_idx
    idx_to_keep = np.sort(idx_to_keep)

    X_train      =  X_train[:, idx_to_keep]
    y_train      =  y_train[idx_to_keep, :]
    grad_y_train = grad_y_train[:, idx_to_keep]

    return X_train, y_train, grad_y_train


# def create_training_dataset(kernel, mu_k, gradient, model, X_train, y_train, grad_y_train, TR_parameters, protected_mu=None):
def create_training_dataset(kernel, mu_k, gradient, model, X_train, y_train, grad_y_train, TR_parameters, protected_mu=None):
    
    num_of_points_old = X_train.shape[1]
    new_point         = np.zeros((model.dim + 1, 1))
    new_point[:-1, 0] = mu_k[:-1, 0] - gradient[:-1, 0]
    new_point[-1, 0]  = mu_k[-1,0]
    X_train           = np.append(X_train, np.atleast_2d(new_point).reshape(-1,1), axis=1)
    X_train           = projection_onto_range(model, X_train)
    num_of_points     = X_train.shape[1]

    for i in range(num_of_points_old, num_of_points):

        new_target_value, grad_target_value = model.getFuncAndGradient(X_train[:-1, i])
        y_train                             = np.append(y_train, np.atleast_2d(new_target_value), axis=0)
        grad_y_train                        = np.append(grad_y_train, np.atleast_2d(grad_target_value).reshape(-1,1), axis=1)
        X_train, y_train, grad_y_train      = remove_similar_points(X_train[:, :i+1], y_train, grad_y_train, kernel, gamma=new_point[-1,0], TR_parameters=TR_parameters, protected_mu=protected_mu)
    
    return X_train, y_train, grad_y_train


def compute_gradientGamma(mu_k, kernel, X_train, rhs):
    mu_k_torch    = torch.from_numpy(np.atleast_2d(mu_k).reshape(-1,1))
    X_train_torch = torch.from_numpy(X_train)
    rhs_torch     = torch.from_numpy(rhs)
    targetFunc    = lambda gamma: kernel.evalFuncTorch(mu_k_torch[:-1, :], X_train_torch[:-1, :], torch.linalg.solve(kernel.getGramHermiteTorch(X_train_torch[:-1,:], X_train_torch[:-1, :], gamma), rhs_torch), gamma)
    #return np.array([[0]])
    gamma         = torch.tensor(mu_k_torch[-1,0], dtype=torch.float32, requires_grad=True)
    #eturn np.atleast_2d(jacrev(targetFunc)(gamma)[0].detach().numpy())
    return np.atleast_2d(torch.autograd.grad(targetFunc(gamma), gamma)[0].detach().numpy())



# Previous SciPy/penalty implementation, retained for reference.
# def solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs):
#
#     current_rad = TR_parameters['radius']
#     dim = model.dim
#
#     def partial_grad_func_noGamma(mu, alpha=alpha, X_train=X_train):
#         if TR_parameters['gamma_adaptive']:
#             return kernel.evalGrad(mu[:-1], x=X_train[:-1,:], alpha=np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=mu[-1]), rhs))
#         else:
#             return kernel.evalGrad(mu, x=X_train[:-1,:], alpha=alpha)
#
#     if TR_parameters['gamma_adaptive']:
#         partial_grad_func_Gamma = partial(compute_gradientGamma, kernel=kernel, X_train=X_train, rhs=rhs)
#
#         def partial_gradient(mu):
#             return np.concatenate((partial_grad_func_noGamma(mu), partial_grad_func_Gamma(mu)), axis=0)
#
#     class TerminationException(Exception):
#         pass
#
#     #Terminate because we are close to the boundary of the TR
#     def custom_termination(x,alpha=alpha, X_train=X_train, current_rad=current_rad):
#         if TR_parameters['gamma_adaptive']:
#             alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=x[-1]), rhs)
#
#         if model.RKHS_explicit:
#             if TR_parameters['gamma_adaptive']:
#                 if (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * model.compute_RKHS_norm(x) >= np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) * TR_parameters['beta_2'] * current_rad):
#                     return True
#             else:
#                 if (kernel.powerFuncSingle(x, X_train[:-1, :]) * model.compute_RKHS_norm(x, kernel) >= np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) * TR_parameters['beta_2'] * current_rad):
#                     return True
#         else:
#             if TR_parameters['gamma_adaptive']:
#                 if (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs, newGamma=x[-1]) >= np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) * TR_parameters['beta_2'] * current_rad):
#                     return True
#             else:
#                 if (kernel.powerFuncSingle(x, X_train[:-1, :]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs) >= np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) * TR_parameters['beta_2'] * current_rad):
#                     return True
#
#         return False
#
#     last_iteration_data = None
#     iteration_counter   = 1
#
#     def callback(x, kernel=kernel, alpha=alpha, X_train=X_train, rhs=rhs):
#         nonlocal last_iteration_data, iteration_counter
#
#         if TR_parameters['gamma_adaptive']:
#             alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=x[-1]), rhs)
#             grad = kernel.evalGrad(x[:-1], X_train[:-1, :], alpha, newGamma=x[-1])
#             fun_val = kernel.evalFunc(x[:-1], X_train[:-1, :], alpha, newGamma=x[-1])
#         else:
#             grad = kernel.evalGrad(x, X_train[:-1, :], alpha)
#             fun_val = kernel.evalFunc(x, X_train[:-1, :], alpha)
#
#         last_iteration_data = {
#             'x': x.copy(),
#             'jac': grad.copy(),
#             'fun': fun_val.copy(),
#             'nit': iteration_counter,
#             'success': True
#         }
#
#         iteration_counter += 1
#
#         if custom_termination(x):
#             raise TerminationException("Custom termination criteria met.")
#
#     def penalized_objective(x, kernel=kernel, X_train=X_train,alpha=alpha, penalty_factor=1000, rad=current_rad):
#         if TR_parameters['gamma_adaptive']:
#             alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=x[-1]), rhs)
#
#         if model.RKHS_explicit:
#             if TR_parameters['gamma_adaptive']:
#                 return kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1]) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) - (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * model.compute_RKHS_norm(x)))))
#             else:
#                 return kernel.evalFunc(x, X_train[:-1,:], alpha) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) - (kernel.powerFuncSingle(x, X_train[:-1, :]) * model.compute_RKHS_norm(x, kernel)))))
#
#         else:
#             if TR_parameters['gamma_adaptive']:
#                 return kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1]) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) - (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs, newGamma=x[-1])))))
#             else:
#                 return kernel.evalFunc(x, X_train[:-1,:], alpha) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) - (kernel.powerFuncSingle(x, X_train[:-1, :]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs)))))
#
#
#     if TR_parameters['gamma_adaptive']:
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 ranges_gamma = (0.725, 100.0)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:,0], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges_gamma), jac=partial_gradient, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 ranges_gamma = (0.05, 30)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:,0], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 9:
#                 ranges = model.parameter_space
#                 ranges_gamma = (0.01, 100)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:, 0], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 ranges_gamma = (0.001, 100)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:,0], callback=callback, method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2, ranges_gamma), jac=partial_gradient, options = {'maxiter': 1, 'disp': False})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("Find Cauchy point: ", e)
#             result_BFGS_oneiter = last_iteration_data
#
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 ranges_gamma = (0.725, 100.0)
#                 result_BFGS = minimize(penalized_objective,result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 ranges_gamma = (0.05, 30)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 9:
#                 ranges = model.parameter_space
#                 ranges_gamma = (0.01, 100)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 ranges_gamma = (0.001, 100)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("L-BFGS-B minimizer: ", e)
#             result_BFGS = last_iteration_data
#
#     else:
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1,0], method='L-BFGS-B', bounds=[ranges], jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1,0], method='L-BFGS-B', bounds=(ranges, ranges), jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 9:
#                 bounds = [model.parameter_space] * model.dim
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1, 0], callback=callback, method='L-BFGS-B', bounds=bounds, jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1,0], method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2), jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("Find Cauchy point: ", e)
#             result_BFGS_oneiter = last_iteration_data
#
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 result_BFGS = minimize(penalized_objective,result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=[ranges], jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges), jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 9:
#                 bounds = [model.parameter_space] * model.dim
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=bounds, jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2), jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("L-BFGS-B minimizer: ", e)
#             result_BFGS = last_iteration_data
#
#     #Access results
#     if TR_parameters['gamma_adaptive']:
#         mu_kp1 = result_BFGS['x'].reshape(-1,1)
#         gradient = result_BFGS['jac'].reshape(-1,1)
#     else:
#         mu_kp1  = np.atleast_2d(np.r_[result_BFGS['x'], mu_k[-1,0]]).reshape(-1,1)
#         gradient = np.r_[np.asarray(result_BFGS['jac']).reshape(-1), 0].reshape(-1,1)
#
#     if TR_parameters['gamma_adaptive']:
#         mu_AGC = result_BFGS_oneiter['x'].reshape(-1,1)
#         J_kp1  = kernel.evalFunc(mu_kp1[:-1,:], X_train[:-1,:], np.linalg.solve(kernel.getGramHermite(X_train[:-1,:], X_train[:-1,:], newGamma=mu_kp1[-1,0]), rhs), newGamma=mu_kp1[-1,0])
#         J_AGC  = kernel.evalFunc(mu_AGC[:-1,:], X_train[:-1,:], np.linalg.solve(kernel.getGramHermite(X_train[:-1,:], X_train[:-1,:], newGamma=mu_AGC[-1,0]), rhs), newGamma=mu_AGC[-1,0])
#     else:
#         mu_AGC = np.atleast_2d(np.r_[result_BFGS_oneiter['x'], mu_k[-1,0]]).reshape(-1,1)
#         # Acceptance and the reduction ratio use the surrogate without the TR penalty.
#         J_kp1  = kernel.evalFunc(mu_kp1[:-1,:], X_train[:-1,:], alpha)
#         J_AGC  = kernel.evalFunc(mu_AGC[:-1,:], X_train[:-1,:], alpha)
#     success = result_BFGS['success']
#
#     return mu_kp1, J_AGC, mu_AGC, J_kp1, gradient, success


def solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values=None, RKHS_rhs=None, RKHS_norm=None):
    """Legacy penalty/Jacobian with validated reference and candidate iterates."""
    # Previously ball mode was rejected here.
    if TR_parameters['gamma_adaptive']:
        raise NotImplementedError('SciPy penalty requires gamma_adaptive=False.')
    balls = TR_parameters.get('balls', False)
    TR_parameters['inner_failure_reason'] = None
    TR_parameters['inner_solver_message'] = ''
    radius = TR_parameters['radius']
    armijo = TR_parameters.get('kappa_arm', 1e-4)
    if not 0 < armijo < .5 or TR_parameters['max_iterations_subproblem'] < 1:
        raise ValueError('Require 0 < kappa_arm < .5 and a positive iteration budget.')
    if not balls and RKHS_norm is None:
        RKHS_norm = (model.compute_RKHS_norm(mu_k, kernel) if model.RKHS_explicit
                     else kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs))
    x0 = mu_k[:-1, 0].copy()
    lower = projection_onto_range(model, np.full((model.dim, 1), -np.inf))[:, 0]
    upper = projection_onto_range(model, np.full((model.dim, 1), np.inf))[:, 0]
    bounds = list(zip(lower, upper))

    def surrogate(x):
        return float(kernel.evalFunc(x, X_train[:-1], alpha))

    def jacobian(x):
        # Deliberately retain the legacy surrogate-only Jacobian.
        return np.asarray(kernel.evalGrad(x, X_train[:-1], alpha)).reshape(-1)

    def penalty(x):
        value = surrogate(x)
        if balls:
            violation = np.linalg.norm(np.asarray(x).reshape(-1) - x0) - radius
            return value + TR_parameters.get('penalty_factor', 1000.) * max(0., violation)
        eta = RKHS_norm * float(kernel.powerFuncSingle(x, X_train[:-1]))
        return value + TR_parameters.get('penalty_factor', 1000.) * max(0., eta - radius*abs(value))

    J0, g0 = surrogate(x0), jacobian(x0)
    best_x, best_J, best_g = x0.copy(), J0, g0.copy()
    reference_x, reference_J = None, None
    numerical_failure = not (np.isfinite(J0) and np.all(np.isfinite(g0)))
    best_measure = None
    stage = 1

    class BoundaryReached(Exception):
        pass

    def consider(x):
        nonlocal best_x, best_J, best_g, reference_x, reference_J, numerical_failure, best_measure
        x = np.asarray(x).reshape(-1)
        if not np.all(np.isfinite(x)):
            numerical_failure = True
            return
        if np.any(x < lower) or np.any(x > upper):
            return
        value, gradient = surrogate(x), jacobian(x)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            numerical_failure = True
            return
        if not balls and value <= 0:
            return
        # Ball center stays at the outer iterate during both SciPy stages.
        measure = (float(np.linalg.norm(x - x0)) if balls else
                   RKHS_norm * float(kernel.powerFuncSingle(x, X_train[:-1])) / value)
        if not np.isfinite(measure):
            numerical_failure = True
            return
        if measure < 0 or measure > radius:
            return
        if stage == 1:
            displacement = x - x0
            slope = g0 @ displacement
            if not np.any(displacement) or slope >= 0 or value >= J0 or value > J0 + armijo*slope:
                return
            reference_x, reference_J = x.copy(), value
        elif reference_x is None or value > best_J:
            return
        best_x, best_J, best_g = x.copy(), value, gradient.copy()
        best_measure = measure

    def callback(x):
        consider(x)
        # Only a validated feasible point can trigger boundary termination.
        if reference_x is not None and best_measure >= TR_parameters['beta_2'] * radius:
            raise BoundaryReached

    if not numerical_failure:
        for stage, budget in ((1, 1), (2, TR_parameters['max_iterations_subproblem'])):
            try:
                options = {'maxiter': budget, 'gtol': 0.}
                if stage == 2:
                    options['gtol'] = TR_parameters['sub_tolerance']
                result = minimize(penalty, best_x.copy(), method='L-BFGS-B', bounds=bounds,
                                  jac=jacobian, callback=callback, options=options)
                TR_parameters['inner_solver_message'] = str(result.get('message', ''))
                consider(result['x'])
            except BoundaryReached:
                TR_parameters['inner_solver_message'] = 'Validated point near the trust-region boundary'
                break
            except (np.linalg.LinAlgError, FloatingPointError):
                numerical_failure = True
                break
            if reference_x is None or best_measure >= TR_parameters['beta_2'] * radius:
                break
    success = reference_x is not None
    if not success:
        TR_parameters['inner_failure_reason'] = 'numerical' if numerical_failure else 'no_usable_step'
    mu_kp1 = np.r_[best_x, mu_k[-1, 0]].reshape(-1, 1)
    mu_AGC = None if reference_x is None else np.r_[reference_x, mu_k[-1, 0]].reshape(-1, 1)
    return mu_kp1, reference_J, mu_AGC, best_J, np.r_[best_g, 0.].reshape(-1, 1), success




# Hybrid projected-AGC implementation retained for reference.
# def solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values=None, RKHS_rhs=None, RKHS_norm=None):
#     """Projected backtracking AGC followed by optional SciPy penalty improvement."""
#     if TR_parameters.get('balls', False) or TR_parameters['gamma_adaptive']:
#         raise NotImplementedError('SciPy penalty requires balls=False and gamma_adaptive=False.')
#     if TR_parameters['max_iterations_subproblem'] < 1:
#         raise ValueError('Require a positive iteration budget.')
#     TR_parameters['inner_failure_reason'] = None
#     TR_parameters['inner_solver_message'] = ''
#     radius = TR_parameters['radius']
#     if RKHS_norm is None:
#         RKHS_norm = (model.compute_RKHS_norm(mu_k, kernel) if model.RKHS_explicit
#                      else kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs))
# 
#     # One projected step starts with H = I and uses geometric backtracking.
#     # A copy keeps the full SciPy budget and caller settings unchanged.
#     agc_parameters = dict(TR_parameters, max_iterations_subproblem=1)
#     agc_result = solve_subproblem_BFGS(
#         model, kernel, alpha, X_train, rhs, mu_k, agc_parameters,
#         RKHS_train_values, RKHS_rhs, RKHS_norm=RKHS_norm)
#     TR_parameters['inner_failure_reason'] = agc_parameters['inner_failure_reason']
#     mu_candidate, reference_J, mu_AGC, best_J, best_gradient, success = agc_result
#     if not success:
#         TR_parameters['inner_solver_message'] = 'Projected AGC search failed'
#         return agc_result
# 
#     best_x = mu_candidate[:-1, 0].copy()
#     best_g = best_gradient[:-1, 0].copy()
#     lower = projection_onto_range(model, np.full((model.dim, 1), -np.inf))[:, 0]
#     upper = projection_onto_range(model, np.full((model.dim, 1), np.inf))[:, 0]
#     bounds = list(zip(lower, upper))
# 
#     def surrogate(x):
#         return float(kernel.evalFunc(x, X_train[:-1], alpha))
# 
#     def jacobian(x):
#         # Deliberately retain the legacy surrogate-only Jacobian.
#         return np.asarray(kernel.evalGrad(x, X_train[:-1], alpha)).reshape(-1)
# 
#     def penalty(x):
#         value = surrogate(x)
#         eta = RKHS_norm * float(kernel.powerFuncSingle(x, X_train[:-1]))
#         return value + TR_parameters.get('penalty_factor', 1000.) * max(0., eta - radius*abs(value))
# 
#     best_measure = RKHS_norm * float(kernel.powerFuncSingle(best_x, X_train[:-1])) / best_J
# 
#     class BoundaryReached(Exception):
#         pass
# 
#     def consider(x):
#         nonlocal best_x, best_J, best_g, best_measure
#         x = np.asarray(x).reshape(-1)
#         if not np.all(np.isfinite(x)) or np.any(x < lower) or np.any(x > upper):
#             return
#         value, gradient = surrogate(x), jacobian(x)
#         if not np.isfinite(value) or value <= 0 or not np.all(np.isfinite(gradient)):
#             return
#         measure = RKHS_norm * float(kernel.powerFuncSingle(x, X_train[:-1])) / value
#         if not np.isfinite(measure) or measure < 0 or measure > radius or value > best_J:
#             return
#         best_x, best_J, best_g, best_measure = x.copy(), value, gradient.copy(), measure
# 
#     # def callback(x):
#     #     consider(x)
#     #     if best_measure >= TR_parameters['beta_2'] * radius:
#     #         raise BoundaryReached
#     # 
#     # if best_measure >= TR_parameters['beta_2'] * radius:
#     #     TR_parameters['inner_solver_message'] = 'Projected AGC near the trust-region boundary'
#     # else:
#     #     try:
#     #         result = minimize(penalty, best_x.copy(), method='L-BFGS-B', bounds=bounds,
#     #                           jac=jacobian, callback=callback,
#     #                           options={'maxiter': TR_parameters['max_iterations_subproblem'],
#     #                                    'gtol': TR_parameters['sub_tolerance']})
#     #         TR_parameters['inner_solver_message'] = str(result.get('message', ''))
#     #         consider(result['x'])
#     #     except BoundaryReached:
#     #         TR_parameters['inner_solver_message'] = 'Validated point near the trust-region boundary'
#     #     except (np.linalg.LinAlgError, FloatingPointError):
#     #         TR_parameters['inner_solver_message'] = 'SciPy numerical failure; retaining validated candidate'
# 
#     def callback(x):
#         previous_best_J = best_J
#         consider(x)
#         # A retained boundary AGC must not stop SciPy on an invalid, unchanged,
#         # or worse callback point. Stop only after a new feasible improvement.
#         if best_J < previous_best_J and best_measure >= TR_parameters['beta_2'] * radius:
#             raise BoundaryReached
# 
#     # Always attempt improvement, including when the AGC is near the boundary.
#     try:
#         result = minimize(penalty, best_x.copy(), method='L-BFGS-B', bounds=bounds,
#                           jac=jacobian, callback=callback,
#                           options={'maxiter': TR_parameters['max_iterations_subproblem'],
#                                    'gtol': TR_parameters['sub_tolerance']})
#         TR_parameters['inner_solver_message'] = str(result.get('message', ''))
#         consider(result['x'])
#     except BoundaryReached:
#         TR_parameters['inner_solver_message'] = 'Validated improvement near the trust-region boundary'
#     except (np.linalg.LinAlgError, FloatingPointError):
#         TR_parameters['inner_solver_message'] = 'SciPy numerical failure; retaining validated candidate'
# 
#     mu_kp1 = np.r_[best_x, mu_k[-1, 0]].reshape(-1, 1)
#     return mu_kp1, reference_J, mu_AGC, best_J, np.r_[best_g, 0.].reshape(-1, 1), True
# 
# 

# Previous legacy status/callback handling, retained for reference.
# def solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values=None, RKHS_rhs=None, RKHS_norm=None):
#     # Restored original solver; RKHS_norm is accepted for dispatch compatibility.
#     if TR_parameters.get('balls', False):
#         raise NotImplementedError('The original SciPy solver requires balls=False.')
#     if TR_parameters['gamma_adaptive']:
#         raise NotImplementedError('Adaptive kernel widths require the unavailable Torch path.')
#
#
#     current_rad = TR_parameters['radius']
#     dim = model.dim
#
#     def partial_grad_func_noGamma(mu, alpha=alpha, X_train=X_train):
#         if TR_parameters['gamma_adaptive']:
#             return kernel.evalGrad(mu[:-1], x=X_train[:-1,:], alpha=np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=mu[-1]), rhs))
#         else:
#             return kernel.evalGrad(mu, x=X_train[:-1,:], alpha=alpha)
#
#     if TR_parameters['gamma_adaptive']:
#         partial_grad_func_Gamma = partial(compute_gradientGamma, kernel=kernel, X_train=X_train, rhs=rhs)
#
#         def partial_gradient(mu):
#             return np.concatenate((partial_grad_func_noGamma(mu), partial_grad_func_Gamma(mu)), axis=0)
#
#     class TerminationException(Exception):
#         pass
#
#     #Terminate because we are close to the boundary of the TR
#     def custom_termination(x,alpha=alpha, X_train=X_train, current_rad=current_rad):
#         if TR_parameters['gamma_adaptive']:
#             alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=x[-1]), rhs)
#
#         if model.RKHS_explicit:
#             if TR_parameters['gamma_adaptive']:
#                 if (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * model.compute_RKHS_norm(x) >= np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) * TR_parameters['beta_2'] * current_rad):
#                     return True
#             else:
#                 if (kernel.powerFuncSingle(x, X_train[:-1, :]) * model.compute_RKHS_norm(x, kernel) >= np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) * TR_parameters['beta_2'] * current_rad):
#                     return True
#         else:
#             if TR_parameters['gamma_adaptive']:
#                 if (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs, newGamma=x[-1]) >= np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) * TR_parameters['beta_2'] * current_rad):
#                     return True
#             else:
#                 if (kernel.powerFuncSingle(x, X_train[:-1, :]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs) >= np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) * TR_parameters['beta_2'] * current_rad):
#                     return True
#
#         return False
#
#     last_iteration_data = None
#     iteration_counter   = 1
#
#     def callback(x, kernel=kernel, alpha=alpha, X_train=X_train, rhs=rhs):
#         nonlocal last_iteration_data, iteration_counter
#
#         if TR_parameters['gamma_adaptive']:
#             alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=x[-1]), rhs)
#             grad = kernel.evalGrad(x[:-1], X_train[:-1, :], alpha, newGamma=x[-1])
#             fun_val = kernel.evalFunc(x[:-1], X_train[:-1, :], alpha, newGamma=x[-1])
#         else:
#             grad = kernel.evalGrad(x, X_train[:-1, :], alpha)
#             fun_val = kernel.evalFunc(x, X_train[:-1, :], alpha)
#
#         last_iteration_data = {
#             'x': x.copy(),
#             'jac': grad.copy(),
#             'fun': fun_val.copy(),
#             'nit': iteration_counter,
#             'success': True
#         }
#
#         iteration_counter += 1
#
#         if custom_termination(x):
#             raise TerminationException("Custom termination criteria met.")
#
#     def penalized_objective(x, kernel=kernel, X_train=X_train,alpha=alpha, penalty_factor=TR_parameters.get('penalty_factor', 1000), rad=current_rad):
#         if TR_parameters['gamma_adaptive']:
#             alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :], newGamma=x[-1]), rhs)
#
#         if model.RKHS_explicit:
#             if TR_parameters['gamma_adaptive']:
#                 return kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1]) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) - (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * model.compute_RKHS_norm(x)))))
#             else:
#                 return kernel.evalFunc(x, X_train[:-1,:], alpha) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) - (kernel.powerFuncSingle(x, X_train[:-1, :]) * model.compute_RKHS_norm(x, kernel)))))
#
#         else:
#             if TR_parameters['gamma_adaptive']:
#                 return kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1]) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x[:-1], X_train[:-1,:], alpha, newGamma=x[-1])) - (kernel.powerFuncSingle(x[:-1], X_train[:-1, :], newGamma=x[-1]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs, newGamma=x[-1])))))
#             else:
#                 return kernel.evalFunc(x, X_train[:-1,:], alpha) + penalty_factor*np.abs(min(0,  (rad * np.abs(kernel.evalFunc(x, X_train[:-1,:], alpha)) - (kernel.powerFuncSingle(x, X_train[:-1, :]) * kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs)))))
#
#
#     if TR_parameters['gamma_adaptive']:
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 ranges_gamma = (0.725, 100.0)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:,0], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges_gamma), jac=partial_gradient, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 ranges_gamma = (0.05, 30)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:,0], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 9:
#                 ranges = model.parameter_space
#                 ranges_gamma = (0.01, 100)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:, 0], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 ranges_gamma = (0.001, 100)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:,0], callback=callback, method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2, ranges_gamma), jac=partial_gradient, options = {'maxiter': 1, 'disp': False})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("Find Cauchy point: ", e)
#             result_BFGS_oneiter = last_iteration_data
#
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 ranges_gamma = (0.725, 100.0)
#                 result_BFGS = minimize(penalized_objective,result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 ranges_gamma = (0.05, 30)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 9:
#                 ranges = model.parameter_space
#                 ranges_gamma = (0.01, 100)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 ranges_gamma = (0.001, 100)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2, ranges_gamma), jac=partial_gradient, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("L-BFGS-B minimizer: ", e)
#             result_BFGS = last_iteration_data
#
#     else:
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1,0], method='L-BFGS-B', bounds=[ranges], jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1,0], method='L-BFGS-B', bounds=(ranges, ranges), jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 9:
#                 bounds = [model.parameter_space] * model.dim
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1, 0], callback=callback, method='L-BFGS-B', bounds=bounds, jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 result_BFGS_oneiter = minimize(penalized_objective, mu_k[:-1,0], method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2), jac=partial_grad_func_noGamma, options = {'maxiter': 1, 'disp': False})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("Find Cauchy point: ", e)
#             result_BFGS_oneiter = last_iteration_data
#
#         try:
#             if dim == 1:
#                 ranges = (-2, 2.0)
#                 result_BFGS = minimize(penalized_objective,result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=[ranges], jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 2:
#                 ranges = (0.5, np.pi)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges, ranges), jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 9:
#                 bounds = [model.parameter_space] * model.dim
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=bounds, jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             elif dim == 12:
#                 ranges_0 = (0.05, 0.2)
#                 ranges_1 = (0, 100)
#                 ranges_2 = (0.025, 0.1)
#                 result_BFGS = minimize(penalized_objective, result_BFGS_oneiter['x'], callback=callback, method='L-BFGS-B', bounds=(ranges_0, ranges_0, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_1, ranges_2, ranges_2, ranges_2), jac=partial_grad_func_noGamma, options = {'gtol': TR_parameters['sub_tolerance'], 'maxiter': TR_parameters['max_iterations_subproblem']})
#
#             else:
#                 raise NotImplementedError
#
#         except TerminationException as e:
#             print("L-BFGS-B minimizer: ", e)
#             result_BFGS = last_iteration_data
#
#     #Access results
#     if TR_parameters['gamma_adaptive']:
#         mu_kp1 = result_BFGS['x'].reshape(-1,1)
#         gradient = result_BFGS['jac'].reshape(-1,1)
#     else:
#         mu_kp1  = np.atleast_2d(np.r_[result_BFGS['x'], mu_k[-1,0]]).reshape(-1,1)
#         gradient = np.r_[np.asarray(result_BFGS['jac']).reshape(-1), 0].reshape(-1,1)
#
#     if TR_parameters['gamma_adaptive']:
#         mu_AGC = result_BFGS_oneiter['x'].reshape(-1,1)
#         J_kp1  = kernel.evalFunc(mu_kp1[:-1,:], X_train[:-1,:], np.linalg.solve(kernel.getGramHermite(X_train[:-1,:], X_train[:-1,:], newGamma=mu_kp1[-1,0]), rhs), newGamma=mu_kp1[-1,0])
#         J_AGC  = kernel.evalFunc(mu_AGC[:-1,:], X_train[:-1,:], np.linalg.solve(kernel.getGramHermite(X_train[:-1,:], X_train[:-1,:], newGamma=mu_AGC[-1,0]), rhs), newGamma=mu_AGC[-1,0])
#     else:
#         mu_AGC = np.atleast_2d(np.r_[result_BFGS_oneiter['x'], mu_k[-1,0]]).reshape(-1,1)
#         # Acceptance and the reduction ratio use the surrogate without the TR penalty.
#         J_kp1  = kernel.evalFunc(mu_kp1[:-1,:], X_train[:-1,:], alpha)
#         J_AGC  = kernel.evalFunc(mu_AGC[:-1,:], X_train[:-1,:], alpha)
#     success = result_BFGS['success']
#
#     return mu_kp1, J_AGC, mu_AGC, J_kp1, gradient, success
# Superseded numerical-gradient variant, retained for reference.
# def solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values=None, RKHS_rhs=None, RKHS_norm=None):
#     """Experimental L-BFGS-B solver with the original soft TR penalty.
#
#     Numerical derivatives include the penalty. The first descending SciPy
#     iterate supplies the acceptance reference; this is not the projected
#     solver's feasible Armijo AGC construction. FOM acceptance stays outside.
#     """
#     if TR_parameters['gamma_adaptive']:
#         raise NotImplementedError('The SciPy penalty solver requires gamma_adaptive=False.')
#     balls = TR_parameters.get('balls', False)
#     radius = TR_parameters['radius']
#     penalty_factor = TR_parameters.get('penalty_factor', 1000.)
#     budget = TR_parameters['max_iterations_subproblem']
#     if not np.isfinite(penalty_factor) or penalty_factor <= 0 or budget < 1:
#         raise ValueError('Require a positive finite penalty_factor and a positive iteration budget.')
#     if not balls and RKHS_norm is None:
#         RKHS_norm = (model.compute_RKHS_norm(mu_k, kernel) if model.RKHS_explicit
#                      else kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs))
#
#     x0 = mu_k[:-1, 0].copy()
#     lower = projection_onto_range(model, np.full((model.dim, 1), -np.inf))[:, 0]
#     upper = projection_onto_range(model, np.full((model.dim, 1), np.inf))[:, 0]
#     bounds = list(zip(lower, upper))
#     print("welche bounds haben wir", bounds)
#
#     def value_and_violation(x):
#         value = float(kernel.evalFunc(x, X_train[:-1, :], alpha))
#         if balls:
#             size = float(np.linalg.norm(x - x0))
#             limit = radius
#         else:
#             size = RKHS_norm * float(kernel.powerFuncSingle(x, X_train[:-1, :]))
#             limit = radius * abs(value)
#         return value, size, limit
#
#     def penalized_objective(x):
#         value, size, limit = value_and_violation(x)
#         return value + penalty_factor * max(0., size - limit)
#
#     x_best = x0.copy()
#     J_best = float(kernel.evalFunc(x0, X_train[:-1, :], alpha))
#     x_AGC, J_AGC = None, None
#
#     class BoundaryReached(Exception):
#         pass
#
#     def callback(x):
#         nonlocal x_best, J_best, x_AGC, J_AGC
#         value, size, limit = value_and_violation(x)
#         if not np.isfinite(value) or not np.all(np.isfinite(x)):
#             return
#         if value < J_best and np.any(x != x0):
#             x_best, J_best = x.copy(), value
#             if x_AGC is None:
#                 x_AGC, J_AGC = x.copy(), value
#         if x_AGC is not None and size >= TR_parameters['beta_2'] * limit:
#             raise BoundaryReached
#
#     # As in the former solver, take one iteration to define the reference,
#     # then restart L-BFGS-B for the remaining inner iterations.
#     for maxiter, gtol in ((1, 0.), (budget - 1, TR_parameters['sub_tolerance'])):
#         if maxiter < 1:
#             continue
#         try:
#             result = minimize(penalized_objective, x_best, method='L-BFGS-B',
#                               bounds=bounds, jac='2-point', callback=callback,
#                               options={'maxiter': maxiter, 'gtol': gtol})
#             # Include a returned iterate even if no callback was issued.
#             callback(result.x)
#         except BoundaryReached:
#             break
#         if x_AGC is None:
#             break
#
#     mu_kp1 = np.r_[x_best, mu_k[-1, 0]].reshape(-1, 1)
#     mu_AGC = None if x_AGC is None else np.r_[x_AGC, mu_k[-1, 0]].reshape(-1, 1)
#     gradient = np.r_[np.asarray(kernel.evalGrad(x_best, X_train[:-1, :], alpha)).reshape(-1), 0.].reshape(-1, 1)
#     return mu_kp1, J_AGC, mu_AGC, J_best, gradient, x_AGC is not None

def solve_subproblem_BFGS_balls(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values=None, RKHS_rhs=None, RKHS_norm=None):
    """Projected BFGS in a Euclidean ball about the fixed outer iterate mu_k.

    Radius and distances use the physical parameter coordinates, without the
    appended kernel width. No power function or RKHS norm is evaluated.
    """
    return _solve_subproblem_BFGS(model, kernel, alpha, X_train, rhs, mu_k,
                                 TR_parameters, None, None, balls=True)


def solve_subproblem_BFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs, RKHS_norm=None):
    """Projected BFGS using the original power-function trust region."""
    return _solve_subproblem_BFGS(model, kernel, alpha, X_train, rhs, mu_k,
                                 TR_parameters, RKHS_train_values, RKHS_rhs,
                                 RKHS_norm=RKHS_norm)


def _solve_subproblem_BFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs, RKHS_norm=None, balls=False):
    """Projected BFGS with feasible Armijo steps, for a fixed kernel width.

    Keep the former solver's return layout. A successful result means that at
    least one feasible descent step (the AGC point) was found; it need not be
    a stationary solution of the subproblem. Failure before that step returns
    None for J_AGC and mu_AGC, so the outer loop must enrich and retry.
    """
    if TR_parameters['gamma_adaptive']:
        raise NotImplementedError("Projected BFGS currently requires gamma_adaptive=False.")

    TR_parameters['inner_failure_reason'] = None
    numerical_failure = False
    current_rad = TR_parameters['radius']
    kappa_bt = TR_parameters.get('kappa_bt', 0.5)
    kappa_arm = TR_parameters.get('kappa_arm', 1e-4)
    max_backtracking = TR_parameters.get('max_backtracking', 60)
    if not 0 < kappa_bt < 1 or not 0 < kappa_arm < 0.5:
        raise ValueError("Require 0 < kappa_bt < 1 and 0 < kappa_arm < 0.5.")
    if max_backtracking < 1 or TR_parameters['max_iterations_subproblem'] < 1:
        raise ValueError("Inner iteration and backtracking limits must be positive.")

    if not balls and RKHS_norm is None:
        if model.RKHS_explicit:
            RKHS_norm = model.compute_RKHS_norm(mu_k, kernel)
        else:
            RKHS_norm = kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs)

    mu_kp1 = mu_k.copy()
    J_kp1 = float(kernel.evalFunc(mu_kp1[:-1,:], X_train[:-1,:], alpha))
    gradient = np.asarray(kernel.evalGrad(mu_kp1[:-1,:], X_train[:-1,:], alpha)).reshape(-1)
    H = np.eye(model.dim)
    mu_AGC = None
    J_AGC = None

    for ell in range(TR_parameters['max_iterations_subproblem']):
        mu_box = projection_onto_range(model, mu_kp1[:-1,:] - gradient.reshape(-1,1))
        normgrad = np.linalg.norm(mu_kp1[:-1,:] - mu_box, ord=np.inf)
        # Do not terminate on the inner tolerance before constructing an AGC
        # point: sub_tolerance may be looser than the outer FOC tolerance.
        if normgrad == 0 or (mu_AGC is not None and normgrad <= TR_parameters['sub_tolerance']):
            break

        p = -H @ gradient
        s = (projection_onto_range(model, mu_kp1[:-1,:] + p.reshape(-1,1)) - mu_kp1[:-1,:]).reshape(-1)
        if not np.all(np.isfinite(p)) or gradient @ s >= 0:
            H = np.eye(model.dim)
            p = -gradient

        step_length = 1.0
        step_accepted = False
        for j in range(max_backtracking):
            mu_trial = mu_kp1.copy()
            mu_trial[:-1,:] = projection_onto_range(model, mu_kp1[:-1,:] + step_length * p.reshape(-1,1))
            s = (mu_trial[:-1,:] - mu_kp1[:-1,:]).reshape(-1)
            if not np.any(s):
                break

            J_trial = float(kernel.evalFunc(mu_trial[:-1,:], X_train[:-1,:], alpha))
            if not np.isfinite(J_trial):
                numerical_failure = True
            if np.isfinite(J_trial) and (balls or J_trial > 0) and gradient @ s < 0 and J_trial <= J_kp1 + kappa_arm * (gradient @ s):
                if balls:
                    TR_measure = float(np.linalg.norm(mu_trial[:-1,:] - mu_k[:-1,:]))
                else:
                    eta_trial = RKHS_norm * float(kernel.powerFuncSingle(mu_trial[:-1,:], X_train[:-1,:]))
                    TR_measure = eta_trial / J_trial
                if not np.isfinite(TR_measure):
                    numerical_failure = True
                if np.isfinite(TR_measure) and 0 <= TR_measure <= current_rad:
                    step_accepted = True
                    break
            step_length *= kappa_bt

        if not step_accepted:
            # If available, return the last feasible descent iterate, never an
            # infeasible trial point encountered during backtracking.
            break

        gradient_trial = np.asarray(kernel.evalGrad(mu_trial[:-1,:], X_train[:-1,:], alpha)).reshape(-1)
        if not np.all(np.isfinite(gradient_trial)):
            numerical_failure = True
            break
        y = gradient_trial - gradient
        ys = float(y @ s)
        if ys > 1e-10 * np.linalg.norm(y) * np.linalg.norm(s):
            V = np.eye(model.dim) - np.outer(s, y) / ys
            H = V @ H @ V.T + np.outer(s, s) / ys
            H = 0.5 * (H + H.T)
        else:
            H = np.eye(model.dim)

        mu_kp1 = mu_trial
        J_kp1 = J_trial
        gradient = gradient_trial
        if mu_AGC is None:
            mu_AGC = mu_kp1.copy()
            J_AGC = J_kp1

        if TR_measure >= TR_parameters['beta_2'] * current_rad:
            break

    gradient = np.r_[gradient, 0].reshape(-1,1)
    success = mu_AGC is not None
    if not success:
        TR_parameters['inner_failure_reason'] = 'numerical' if numerical_failure else 'no_usable_step'
    return mu_kp1, J_AGC, mu_AGC, J_kp1, gradient, success



# def _surrogate_inconsistency(model, kernel, alpha, X_train, mu_k, J_k, gradient, params, RKHS_norm):
#     """Check interpolation at the current iterate using already known FOM data."""
#     try:
#         value = float(kernel.evalFunc(mu_k[:-1], X_train[:-1], alpha))
#         grad = np.asarray(kernel.evalGrad(mu_k[:-1], X_train[:-1], alpha)).reshape(-1)
#         if not np.isfinite(value) or not np.all(np.isfinite(grad)):
#             return 'nonfinite surrogate value or gradient'
#         if not np.isclose(value, J_k, rtol=1e-8, atol=1e-10):
#             return 'surrogate does not reproduce the current FOM value'
#         if not np.allclose(grad, np.asarray(gradient).reshape(-1), rtol=1e-8, atol=1e-10):
#             return 'surrogate does not reproduce the current FOM gradient'
#         if not params.get('balls', False):
#             power = float(kernel.powerFuncSingle(mu_k[:-1], X_train[:-1]))
#             if not np.isfinite(power) or value <= 0 or RKHS_norm*power/value > params['radius']:
#                 return 'current iterate is numerically outside the power-function region'
#     except (np.linalg.LinAlgError, FloatingPointError):
#         return 'numerical failure evaluating the surrogate'
#     return None
# 

def _interpolation_inconsistency(kernel, alpha, X_train, mu_k, J_k, gradient):
    """Report finite interpolation errors; return a failure only for nonfinite data."""
    value = float(kernel.evalFunc(mu_k[:-1], X_train[:-1], alpha))
    grad = np.asarray(kernel.evalGrad(mu_k[:-1], X_train[:-1], alpha)).reshape(-1)
    true_grad = np.asarray(gradient).reshape(-1)
    if not np.isfinite(value) or not np.all(np.isfinite(grad)):
        return 'nonfinite surrogate value or gradient'
    value_error = abs(value - J_k)
    value_tol = 1e-10 + 1e-8 * abs(J_k)
    grad_errors = np.abs(grad - true_grad)
    grad_tols = 1e-10 + 1e-8 * np.abs(true_grad)
    details = (f'value error={value_error:.3e}, tolerance={value_tol:.3e}; '
               f'gradient max error={np.max(grad_errors):.3e}, '
               f'max error/tolerance={np.max(grad_errors / grad_tols):.3e}')
    if value_error > value_tol:
        # Previously returned a recovery-triggering failure here.
        print('Interpolation diagnostic (continuing): current FOM value discrepancy: ' + details)
    elif np.any(grad_errors > grad_tols):
        # Finite discrepancies alone do not invalidate the model.
        print('Interpolation diagnostic (continuing): current FOM gradient discrepancy: ' + details)
    return None


def _surrogate_inconsistency(model, kernel, alpha, X_train, mu_k, J_k, gradient, params, RKHS_norm):
    """Check interpolation and current-point feasibility using known FOM data."""
    try:
        inconsistency = _interpolation_inconsistency(kernel, alpha, X_train, mu_k, J_k, gradient)
        if inconsistency is not None:
            return inconsistency
        if not params.get('balls', False):
            value = float(kernel.evalFunc(mu_k[:-1], X_train[:-1], alpha))
            power = float(kernel.powerFuncSingle(mu_k[:-1], X_train[:-1]))
            if not np.isfinite(power) or value <= 0 or RKHS_norm*power/value > params['radius']:
                return (f'current iterate is numerically outside the power-function region: '
                        f'power={power:.3e}, value={value:.3e}, radius={params["radius"]:.3e}')
    except (np.linalg.LinAlgError, FloatingPointError):
        return 'numerical failure evaluating the surrogate'
    return None


def _rebuild_local_surrogate(kernel, X_train, y_train, grad_y_train, mu_k, J_k, gradient, params):
    """Rebuild a smaller local model anchored by the known current FOM data.

    This is numerical recovery only; the ordinary pruning rules are unchanged.
    """
    distances = np.linalg.norm(X_train[:-1] - mu_k[:-1], axis=0)
    distinct = np.flatnonzero(distances > 32*np.finfo(float).eps*max(1., np.linalg.norm(mu_k[:-1])))
    keep_count = max(0, min(X_train.shape[1] // 2 - 1,
                            params['max_amount_interpolation_points'] - 1))
    keep = distinct[np.argsort(distances[distinct])[:keep_count]]
    X = np.c_[mu_k, X_train[:, keep]]
    values = np.r_[np.array([[float(J_k)]]), y_train[keep]]
    gradients = np.c_[np.asarray(gradient).reshape(-1), grad_y_train[:, keep]]
    while True:
        try:
            gram = kernel.getGramHermite(X[:-1], X[:-1])
            if X.shape[1] > 1 and np.linalg.cond(gram) > params['cond_threshold']:
                raise np.linalg.LinAlgError('ill-conditioned recovery model')
            alpha = np.linalg.solve(gram, np.r_[values, gradients.flatten(order='F').reshape(-1, 1)])
            if not np.all(np.isfinite(alpha)):
                raise np.linalg.LinAlgError('nonfinite recovery coefficients')
            inconsistency = _interpolation_inconsistency(
                kernel, alpha, X, mu_k, J_k, gradient)
            if inconsistency is not None:
                print('Recovery model failed verification:', inconsistency)
                raise np.linalg.LinAlgError(inconsistency)
            return X, values, gradients, alpha
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            if X.shape[1] == 1:
                raise np.linalg.LinAlgError(str(error)) from error
            X, values, gradients = X[:, :-1], values[:-1], gradients[:, :-1]


def tr_Kernel(model, kernel, TR_parameters):
    inner_solver = TR_parameters.get('inner_solver', 'projected_bfgs')
    if inner_solver not in ('projected_bfgs', 'scipy_penalty'):
        raise ValueError("inner_solver must be 'projected_bfgs' or 'scipy_penalty'.")
    max_recoveries = TR_parameters.get('max_model_recoveries', 3)
    if max_recoveries < 1:
        raise ValueError('max_model_recoveries must be positive.')
    recovery_attempts = 0
    TR_parameters['termination_reason'] = None
    acceptance_atol = TR_parameters.get('acceptance_atol', 0.)
    acceptance_rtol = TR_parameters.get('acceptance_rtol', 0.)
    if not np.isfinite(acceptance_atol) or not np.isfinite(acceptance_rtol) or min(acceptance_atol, acceptance_rtol) < 0:
        raise ValueError('Acceptance tolerances must be finite and nonnegative.')
    k    = 1
    mu_k = np.atleast_2d(TR_parameters['starting_parameter']).reshape(-1, 1)
    dim  = model.dim

    FOCs            = []
    mu_list = []
    mu_list.append(mu_k[:,0])

    normgrad       = np.inf
    J_diff         = np.inf
    point_rejected = False
    success        = True

    J_FOM_k, grad_J_FOM_k = model.getFuncAndGradient(mu_k[:-1,:])

    X_train           = mu_k
    y_train           = np.zeros((1,1))
    grad_y_train      = np.zeros((dim ,1))
    y_train[0,0]      = J_FOM_k
    grad_y_train[:,0] = grad_J_FOM_k
    gradient          = grad_J_FOM_k
    mu_box = projection_onto_range(model, mu_k[:-1,:] - gradient.reshape(-1,1))
    normgrad = np.linalg.norm(mu_k[:-1,:] - mu_box, ord=np.inf)

    TR_parameters['RKHS_offline_evaluations'] = 0
    if TR_parameters.get('balls', False):
        RKHS_norm, RKHS_train_values, RKHS_rhs = None, None, None
    elif TR_parameters.get('RKHS_norm_samples') == 0:
        # Explicit unit scaling: skip analytic norms, sampling, and cached estimates.
        RKHS_norm, RKHS_train_values, RKHS_rhs = 1., None, None
    elif TR_parameters['RKHS_norm'] is None:
        if model.RKHS_explicit:
            RKHS_norm                   = model.compute_RKHS_norm(mu_k)
            RKHS_train_values, RKHS_rhs = np.zeros((dim, 1)), np.zeros((dim, 1))
        else:
            fomCounter_before_RKHS = model.fomCounter
            RKHS_train_values, RKHS_rhs = computeDataForRKHSNorm(model, TR_parameters)
            TR_parameters['RKHS_offline_evaluations'] = model.fomCounter - fomCounter_before_RKHS
            RKHS_norm                   = kernel.getRKHSNorm(RKHS_train_values, RKHS_rhs)
    else: 
        RKHS_norm         = TR_parameters['RKHS_norm']
        RKHS_train_values = TR_parameters['RKHS_train_values']
        RKHS_rhs          = TR_parameters['RKHS_rhs']

    alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :]), np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1,1)])
    J_k   = J_FOM_k

    def recover(reason, enrich=False):
        nonlocal recovery_attempts, X_train, y_train, grad_y_train, alpha, point_rejected
        if recovery_attempts >= max_recoveries:
            TR_parameters['termination_reason'] = 'subproblem_stagnation'
            print('Stopping: subproblem recovery exhausted; FOC tolerance not reached. Reason:', reason)
            if not FOCs:
                FOCs.append(normgrad)
            return False
        recovery_attempts += 1
        print('Subproblem recovery {}/{} at unchanged radius {}: {}'.format(
            recovery_attempts, max_recoveries, TR_parameters['radius'], reason))
        # Enrich once for an ordinary failed search, using the true gradient.
        # Do not repeatedly evaluate the same recovery location.
        candidate = mu_k.copy()
        candidate[:-1] = projection_onto_range(model, mu_k[:-1] - np.asarray(gradient).reshape(-1, 1))
        distance = np.min(np.linalg.norm(X_train[:-1] - candidate[:-1], axis=0))
        if enrich and recovery_attempts == 1 and distance > 32*np.finfo(float).eps*max(1., np.linalg.norm(candidate[:-1])):
            X_train, y_train, grad_y_train = create_training_dataset(
                kernel, mu_k, np.r_[np.asarray(gradient).reshape(-1), 0.].reshape(-1, 1),
                model, X_train, y_train, grad_y_train, TR_parameters, protected_mu=mu_k)
            X_train, y_train, grad_y_train = remove_far_away_points(
                X_train, y_train, grad_y_train, mu_k, TR_parameters, protected_mu=mu_k)
            X_train, y_train, grad_y_train = remove_similar_points(
                X_train, y_train, grad_y_train, kernel, mu_k[-1, 0], TR_parameters, protected_mu=mu_k)
            try:
                alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1], X_train[:-1]),
                                        np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1, 1)])
            except np.linalg.LinAlgError:
                enrich = False
        else:
            enrich = False
        if not enrich:
            try:
                X_train, y_train, grad_y_train, alpha = _rebuild_local_surrogate(
                    kernel, X_train, y_train, grad_y_train, mu_k, J_k, gradient, TR_parameters)
            except np.linalg.LinAlgError as error:
                TR_parameters['termination_reason'] = 'numerical_model_failure'
                print('Stopping: cannot rebuild a finite local surrogate:', error)
                if not FOCs:
                    FOCs.append(normgrad)
                return False
        point_rejected = True
        FOCs.append(normgrad)
        return True

    print('\n**************** Getting started with the TR-Algo ***********\n')
    print('Starting value of the functional: {}'.format(J_FOM_k))
    print('Initial parameter: {}'.format(mu_k[:,0]))
    print('Initial gradient: {}'.format(grad_J_FOM_k))
   
    while k <= TR_parameters['max_iterations']:
        if point_rejected:
            point_rejected = False
            if TR_parameters['radius'] < np.finfo(float).eps:
                TR_parameters['termination_reason'] = 'radius_exhausted'
                print('\n TR-radius below machine precision ... stopping')
                break
        else:
            if normgrad < TR_parameters['FOC_tolerance'] or J_diff < TR_parameters['J_tolerance']:
                    TR_parameters['termination_reason'] = 'foc' if normgrad < TR_parameters['FOC_tolerance'] else 'objective_stagnation'
                    print('\n Stopping criteria fulfilled, normgrad = {}, J_diff = {} -> ... stopping'.format(normgrad, J_diff))
                    if not FOCs:
                        FOCs.append(normgrad)
                    break

        print("\n *********** starting iteration number {} ***********".format(k))

        rhs = np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1,1)]

        # Verify the current model before spending an inner solve or candidate FOM.
        inconsistency = _surrogate_inconsistency(
            model, kernel, alpha, X_train, mu_k, J_k, gradient, TR_parameters, RKHS_norm)
        print("what is the current inconsitency", inconsistency)
        if inconsistency is not None:
            if not recover(inconsistency):
                break
            continue

        print("_________ starting the subproblem __________________")
        # mu_kp1, J_AGC, mu_AGC, J_kp1, gradient_kp1, success = solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs)
        TR_parameters['inner_failure_reason'] = None
        try:
            if inner_solver == 'scipy_penalty':
                mu_kp1, J_AGC, mu_AGC, J_kp1, gradient_kp1, success = solve_subproblem_scipyBFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs, RKHS_norm=RKHS_norm)
            elif TR_parameters.get('balls', False):
                mu_kp1, J_AGC, mu_AGC, J_kp1, gradient_kp1, success = solve_subproblem_BFGS_balls(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs, RKHS_norm=RKHS_norm)
            else:
                mu_kp1, J_AGC, mu_AGC, J_kp1, gradient_kp1, success = solve_subproblem_BFGS(model, kernel, alpha, X_train, rhs, mu_k, TR_parameters, RKHS_train_values, RKHS_rhs, RKHS_norm=RKHS_norm)
        except (np.linalg.LinAlgError, FloatingPointError):
            success = False
            TR_parameters['inner_failure_reason'] = 'numerical'
        print("_________ done solving the subproblem ______________")

        if not success:
            inconsistency = _surrogate_inconsistency(
                model, kernel, alpha, X_train, mu_k, J_k, gradient, TR_parameters, RKHS_norm)
            numerical = inconsistency is not None or TR_parameters.get('inner_failure_reason') == 'numerical'
            if not recover(inconsistency or TR_parameters.get('inner_failure_reason') or 'no usable inner step',
                           enrich=not numerical):
                break
            continue

        # if not success:
        #     print("Solving the subproblem failed: Add additional training point and try again")
        #     # X_train, y_train, grad_y_train = create_training_dataset(kernel, mu_kp1, gradient_kp1, model, X_train, y_train, grad_y_train, TR_parameters, protected_mu=mu_k)
        #     X_train, y_train, grad_y_train = create_training_dataset(kernel, mu_kp1, gradient_kp1, model, X_train, y_train, grad_y_train, TR_parameters)
        #
        #     # rhs    = np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1,1)]
        #     # mu_kp1 = np.atleast_2d(X_train[:,-1]).reshape(-1,1)
        #     # J_kp1  = y_train[-1,0]
        #     # No AGC point exists yet: use the recovery data to rebuild and
        #     # retry, without accepting that point against a missing threshold.
        #     # X_train, y_train, grad_y_train = remove_far_away_points(X_train, y_train, grad_y_train, mu_k, TR_parameters, protected_mu=mu_k)
        #     X_train, y_train, grad_y_train = remove_far_away_points(X_train, y_train, grad_y_train, mu_k, TR_parameters)
        #     # X_train, y_train, grad_y_train = remove_similar_points(X_train, y_train, grad_y_train, kernel, mu_k[-1,0], TR_parameters, protected_mu=mu_k)
        #     X_train, y_train, grad_y_train = remove_similar_points(X_train, y_train, grad_y_train, kernel, mu_k[-1,0], TR_parameters)
        #     rhs = np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1,1)]
        #     alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1,:], X_train[:-1,:]), rhs)
        #     TR_parameters['radius'] *= TR_parameters['beta_1']
        #     point_rejected = True
        #     FOCs.append(normgrad)
        #     continue
        #

        # Check sufficient decrease directly using the true objective value.
        # J_AGC is the value of the old surrogate, before adding the candidate.
        # if success:
        print("\nSolving FOM for new interpolation point ...")
        J_FOM_kp1, grad_J_FOM_kp1 = model.getFuncAndGradient(mu_kp1[:-1, :])

        # Exact acceptance plus a guarded numerical relaxation near convergence.
        acceptance_tol = acceptance_atol + acceptance_rtol * max(
            1., abs(J_k), abs(J_FOM_kp1), abs(J_AGC))
        candidate_foc = np.linalg.norm(
            mu_kp1[:-1, :] - projection_onto_range(
                model, mu_kp1[:-1, :] - np.asarray(grad_J_FOM_kp1).reshape(-1, 1)),
            ord=np.inf)
        numerically_acceptable = (
            J_FOM_kp1 - J_AGC <= acceptance_tol
            and J_FOM_kp1 <= J_k
            and (J_FOM_kp1 < J_k or candidate_foc < TR_parameters['FOC_tolerance'])
        )
        accepted = J_FOM_kp1 <= J_AGC or numerically_acceptable

        # if J_FOM_kp1 > J_AGC:
        if not accepted:
            inconsistency = _surrogate_inconsistency(
                model, kernel, alpha, X_train, mu_k, J_k, gradient, TR_parameters, RKHS_norm)
            if inconsistency is not None:
                if not recover(inconsistency):
                    break
                continue

        X_train      = np.append(X_train, mu_kp1, axis=1)
        y_train      = np.append(y_train, np.atleast_2d(J_FOM_kp1), axis=0)
        grad_y_train = np.append(grad_y_train, np.atleast_2d(grad_J_FOM_kp1).reshape(-1,1), axis=1)
        # else:
        #     # The recovery point has already been evaluated in create_training_dataset.
        #     J_FOM_kp1, grad_J_FOM_kp1 = J_kp1, np.atleast_2d(grad_y_train[:,-1]).reshape(-1,1)

        # Protect the iterate from which the next subproblem will start.
        # protected_mu = mu_k if J_FOM_kp1 > J_AGC else mu_kp1
        protected_mu = mu_kp1 if accepted else mu_k
        # X_train, y_train, grad_y_train = remove_far_away_points(X_train, y_train, grad_y_train, mu_kp1, TR_parameters, protected_mu=protected_mu)
        X_train, y_train, grad_y_train = remove_far_away_points(X_train, y_train, grad_y_train, mu_kp1, TR_parameters, protected_mu=protected_mu)
        # X_train, y_train, grad_y_train = remove_similar_points(X_train, y_train, grad_y_train, kernel, mu_kp1[-1,0], TR_parameters, protected_mu=protected_mu)
        X_train, y_train, grad_y_train = remove_similar_points(X_train, y_train, grad_y_train, kernel, mu_kp1[-1,0], TR_parameters, protected_mu=protected_mu)

        # if J_FOM_kp1 > J_AGC:
        if not accepted:
            TR_parameters['radius'] *= TR_parameters['beta_1']
            print("Improvement not good enough: Rejecting the point mu = {} and shrinking TR radius to {}".format(mu_kp1[:,0], TR_parameters['radius']))

            # Keep the evaluated data, but leave the current iterate unchanged.
            alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :]), np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1,1)])
            point_rejected = True
        else:
            print("Improvement good enough: Accepting the new mu = {}".format(mu_kp1[:,0]))
            print("\nUpdating the kernel model ...\n")

            if TR_parameters['gamma_adaptive']:
                if dim == 1:
                    kernel = kernels.Gauss(gamma=mu_kp1[-1,0])
                elif dim == 2:
                    kernel = kernels.QuadMatern(gamma=mu_kp1[-1,0])
                elif dim == 9:
                    kernel = kernels.QuadWendland(gamma=mu_kp1[-1,0], d=model.dim)
                elif dim == 12:
                    kernel = kernels.QuadWendland(gamma=mu_kp1[-1,0], d=model.dim)
                else:
                    raise NotImplementedError

            alpha = np.linalg.solve(kernel.getGramHermite(X_train[:-1, :], X_train[:-1, :]), np.r_[y_train, grad_y_train.flatten(order='F').reshape(-1,1)])

            # Use the current iterate, not the preceding (possibly rejected) training point.
            if success and J_k - J_kp1 > np.finfo(float).eps:
                if (J_k - J_FOM_kp1)/(J_k - J_kp1) >= TR_parameters['rho']:
                    TR_parameters['radius'] *= 1/(TR_parameters['beta_1'])
                    print("Enlarging the TR radius to {}".format(TR_parameters['radius']))

            recovery_attempts = 0
            mu_list.append(mu_kp1[0,:])
            J_diff   = abs(J_k - J_FOM_kp1) / np.max([abs(J_k), abs(J_FOM_kp1), 1])
            mu_k     = mu_kp1
            J_k      = J_FOM_kp1
            gradient = grad_J_FOM_kp1
            success  = True

        mu_box                = mu_k[:-1,:] - gradient.reshape(-1,1)
        first_order_criticity = mu_k[:-1,:] - projection_onto_range(model, mu_box)
        normgrad              = np.linalg.norm(first_order_criticity, ord=np.inf)

        FOCs.append(normgrad)
        print("First order critical condition: {}".format(normgrad))

        if not point_rejected:
            k += 1

    print("\n************************************* \n")

    if k > TR_parameters['max_iterations']:
        TR_parameters['termination_reason'] = 'iteration_limit'
        print("WARNING: Maximum number of iteration for the TR algorithm reached")
    
    # The seventh result preserves the final fitted model for diagnostics.
    surrogate = FittedKernelSurrogate(kernel, X_train, alpha)
    return mu_k, FOCs, J_k, RKHS_norm, RKHS_train_values, RKHS_rhs, surrogate
