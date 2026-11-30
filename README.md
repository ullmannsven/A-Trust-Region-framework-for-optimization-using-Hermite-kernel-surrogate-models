# A Trust-Region Framework for Optimization using Hermite Kernel Surrogate Models

Implementation accompanying the paper

> **A trust-region framework for optimization using Hermite kernel surrogate models**
> S. Ullmann, T. Ehring, R. Herkert, B. Haasdonk

This repository contains the Python code that reproduces all numerical experiments reported in the paper. The core contribution is the **HKTR algorithm** (Hermite-Kernel Trust-Region, Algorithm 2 in the paper): a derivative-aware surrogate-based trust-region method for parameter optimization problems where each evaluation of the objective requires solving a (possibly expensive) full-order model (FOM), typically a PDE.

## What the method does

For a parameter-to-output map $J : \mu \to J(\mu)$ whose evaluation involves solving a PDE, classical optimizers call the FOM and its adjoint (to obtain the gradient) many times. HKTR replaces these calls with a *Hermite kernel surrogate* that interpolates both function values and gradients of $J$ at a small set of training parameters, and embeds the surrogate in a trust-region loop with a rigorous a-posteriori error estimator based on the kernel power function and the RKHS norm. The surrogate is updated on the fly: new FOM evaluations are added when needed, and points are removed when the Gram matrix becomes ill-conditioned or when they fall outside the current trust region. The numerical examples in the paper show that this leads to reductions in the number of FOM evaluations needed to reach a given optimization tolerance.


## The kernels (`functions/HKTR/kernel.py`)

Five radial kernels are implemented; each provides the value $\varphi(r)$, the rescaled first derivative $\varphi'(r)/r$, the rescaled second derivative $(\varphi^\prime r)^\prime / r$, and a NumPy assembly of the Hermite Gram matrix. The `Gauss`, `QuadMatern`, and `InvMulti` classes additionally provide PyTorch versions used when the kernel width is treated as an optimization variable (`gamma_adaptive=True`). Note that in the current version of the paper, results regarding an adaptive shape parameter are not reported. 

| Class | Kernel | Used in |
|---|---|---|
| `Gauss` | $\exp(- \varepsilon^2 r^2)$ | 1D example |
| `QuadMatern` | $\exp(- \varepsilon r) (3 + 3\varepsilon r + (\varepsilon r)^2)$ | 2D example |
| `QuadWendland` | Wendland-type compactly supported kernel | 9D and 12D example |
| `InvMulti` | Inverse multiquadric | available |
| `LinMatern` | Linear Matern | available |

The Hermite Gram matrix is a block matrix which makes the surrogate interpolate both $J$ and $\nabla J$ at every training point. Implementation is based on **VKOGA** (https://github.com/GabrieleSantin/VKOGA), with the Hermite extension specific to this work, following [Ehring et al.](https://link.springer.com/article/10.1007/s10444-024-10128-5). 

## The HKTR algorithm (`functions/HKTR/kernel_width_hermite_TR.py`)

The main entry point is `tr_Kernel(model, kernel, TR_parameters)`. One outer iteration does the following:

1. Build the Hermite kernel surrogate $J^{(i)}$ by interpolating $(J, \nabla J)$ at the current set of training points.
2. Solve the subproblem using projected BFGS and backtracking. With `balls=False`, `solve_subproblem_BFGS` uses the power-function trust-region constraint. With `balls=True`, the separate `solve_subproblem_BFGS_balls` function uses the Euclidean ball $\|\mu-\mu^{(i)}\|_2\leq\delta^{(i)}$ centered at the fixed outer iterate. Distances use the original physical parameter coordinates, without the appended kernel width; no coordinate rescaling is applied. Both functions share the descent loop. Each accepted inner step satisfies Armijo decrease and the selected constraint. The first accepted step defines the AGC point; termination near the trust-region boundary is checked only after accepting a feasible step.
3. Evaluate the candidate with the FOM and accept it only if its true objective is no greater than the old surrogate's value at the AGC point. For a rejected candidate, first check interpolation consistency at the current iterate. If the model has finite evaluations and the current point is feasible, retain the current iterate, shrink the radius by $\beta_1$, and retry. If no usable inner step exists or the model has a numerical failure, use the bounded recovery described below at the unchanged radius.
4. Update the training set: append the new point, remove points farther than `max_amount_interpolation_points` from the iterate (`remove_far_away_points`), and remove near-duplicates that would push the Gram matrix above `cond_threshold` (`remove_similar_points`).
5. Optionally enlarge the radius (factor $\frac{1}{\beta_1}$) when the actual-vs-predicted reduction ratio exceeds $\rho$.

The default `inner_solver='projected_bfgs'` requires `gamma_adaptive=False`, as used in the supplied experiments, where $\varepsilon$ is swept manually via `gamma_list`. The previous SciPy/penalty implementation, including its adaptive-width branches, is retained as commented code in the same file.

Set `inner_solver='scipy_penalty'` to use SciPy L-BFGS-B with the legacy penalty `m(x) + penalty_factor * max(0, C*P(x) - radius*abs(m(x)))` (default weight 1000). The supplied Jacobian remains the surrogate gradient only: the penalty-gradient mismatch is deliberately unchanged for this comparison. The solver uses the model's box bounds and the cached RKHS norm. It requires `gamma_adaptive=False`. With `balls=True`, the penalty is `m(x) + penalty_factor * max(0, ||x - mu_k|| - radius)` and feasibility uses the same Euclidean ball centered at the outer iterate throughout both stages. Ball mode does not evaluate the RKHS norm or power function. The supplied Jacobian remains surrogate-only in both modes.

The reference point is computed by a one-iteration SciPy L-BFGS-B penalty solve (`gtol=0`), validated for box and trust-region feasibility and Armijo decrease of the raw surrogate. No handwritten BFGS step is used. If a reference point is available and is not already near the boundary, a second SciPy solve starts there with the full `max_iterations_subproblem` budget and `sub_tolerance`. Feasible callback/final points are retained only when they do not increase the best raw surrogate value. A failed second solve retains the reference or a better validated candidate. The reference remains fixed during improvement; outer FOM acceptance still applies. The hybrid implementation is retained as comments.

Both solvers use bounded recovery when no usable step is found. The surrogate is checked against the already available current FOM value and gradient (`rtol=1e-8`, `atol=1e-10`); finite discrepancies above these tolerances are diagnostic only and do not trigger recovery or additional pruning. Nonfinite evaluations and power-function infeasibility at the current iterate still trigger recovery. Numerical failures rebuild a smaller local model containing the known current FOM data, without extra FOM evaluations or radius reduction. For an ordinary unsuccessful search, the first recovery may evaluate a new projected true-gradient point, provided it is not already in the training set; subsequent attempts rebuild smaller models. The default is three recovery attempts per accepted outer iterate, followed by an explicit stagnation stop. The current iterate is protected during ordinary pruning and numerical rebuilding. FOM rejection with a consistent model still shrinks the radius normally.

`TR_parameters['termination_reason']` records `foc`, `objective_stagnation`, `subproblem_stagnation`, `numerical_model_failure`, `radius_exhausted`, or `iteration_limit`. `inner_failure_reason` records whether an unsuccessful search was numerical or found no usable step. Set `inner_solver='projected_bfgs'` (or omit it) to use projected BFGS.

For the Gaussian kernel, `gamma` denotes the paper's $\varepsilon$: the exponent is `-gamma**2 * r**2`. The corrected analytic norm in `Gaussian1D` uses this same convention and requires $\varepsilon>1/\sqrt{2}$; invalid widths raise `ValueError` rather than silently substituting another kernel width.

With `balls=False`, the RKHS norm is either supplied analytically by the model (`compute_RKHS_norm`, available only for `Gaussian1D`) or estimated from `TR_parameters['RKHS_norm_samples']` random samples (`computeDataForRKHSNorm`). With `balls=True`, all norm estimation and power-function evaluations are skipped, and `RKHS_norm_samples` has no effect. The optimization examples expose the `balls` switch; set it to `True` for ball mode or `False` for the power-function formulation. Omitting `balls` also preserves the power-function formulation.

The results table's `avg. FOM evals.` column excludes offline sampling. `offline FOM evals. (total)` reports the measured offline count across all starts, without averaging it. The data returned by `optimize_all` also contains `counter_per_run` (online) and `offline_counter_per_run`, indexed by kernel width and starting point. Thus the total cost is the sum of both arrays. A counted FOM evaluation is a call to `getFuncAndGradient`, not a count of individual forward or adjoint PDE solves.

###  Hermite kernel TR parameters (passed via the `TR_parameters` dict)

| Parameter | Meaning |
|---|---|
| `radius` | initial trust-region radius |
| `inner_solver` | `projected_bfgs` (default) or experimental `scipy_penalty` |
| `acceptance_atol`, `acceptance_rtol` | Outer acceptance relaxation: defaults 0 and 1e-12; requires FOM decrease, or unchanged FOM value with FOC tolerance met. Set both to zero for exact acceptance. |
| `penalty_factor` | positive soft-penalty weight for `scipy_penalty`; default 1000 |
| `balls` | `True` for Euclidean balls with no norm estimation; `False` (default if omitted) for the power-function constraint |
| `sub_tolerance` | tolerance for the inner BFGS subproblem |
| `max_iterations`, `max_iterations_subproblem` | outer / inner iteration caps |
| `kappa_bt`, `kappa_arm` | optional backtracking factor and Armijo constant; defaults 0.5 and 1e-4 |
| `max_model_recoveries` | maximum recovery retries without accepting a new iterate; default 3; these do not shrink the radius |
| `max_backtracking` | optional maximum trial steps per inner line search; defaults to 60 |
| `FOC_tolerance`, `J_tolerance` | first-order criticality and objective stopping tolerances |
| `beta_1`, `beta_2` | radius shrink factor and TR boundary safety factor |
| `rho` | actual/predicted reduction threshold for radius enlargement |
| `max_amount_interpolation_points` | size cap on the kernel training set |
| `cond_threshold` | maximum tolerated condition number of the Gram matrix |
| `RKHS_norm_samples` | number of offline FOM evaluations for RKHS norm estimation; unused in ball mode or when the norm is analytic |
| `RKHS_offline_evaluations` | populated by `tr_Kernel` with the measured sampling cost of the current run; zero for ball mode, analytic norms, or reuse |
| `gamma_adaptive` | must be `False` for both selectable inner solvers |

## The test problems (`functions/models/model.py`)

| Class | dim | Type | Source / FOM |
|---|---|---|---|
| `Gaussian1D` | 1 | Closed-form, two Gaussians | analytic; analytic RKHS norm available |
| `twoDStuff` | 2 | 2D linear elliptic PDE-constrained problem | pyMOR, `discretize_stationary_cg` |
| `buildingFloor` | 12 | Stationary heat distribution on a building floor with parametric walls / doors / heaters | pyMOR + bitmap geometry from `functions/models/pyMORAuxData/EXC_data/`; reused from [Keil et al.](https://github.com/TiKeil/Proj-Newton-NCD-corrected-TR-RB-for-pde-opt) |
| `NonlinearModel` | 9 | Semilinear PDE parameter identification: recover the 9 weights ($\mu$) of a Gaussian basis for $\sigma$ in $-\Delta u(x;\mu) + \sigma(x;\mu) u(x;\mu)^3 = f(x)$ from a reference state | FEniCSx (`dolfinx`) |
| `NonlinearModelExtended` | 9 | Same identification problem with an additional destabilizing term: $-\Delta u(x;\mu) - \tau u(x;\mu) + \sigma(x;\mu) u(x;\mu)^3 = f(x)$, default $\tau = 5$ | FEniCSx (`dolfinx`) |

For `NonlinearModelExtended`, $\tau$ must satisfy $0 \le \tau < \lambda_1 = 2\pi^2 \approx 19.74$, the smallest Dirichlet eigenvalue of $-\Delta$ on the unit square. Since $\sigma \ge 0$ on the parameter box $[0, 10]^9$, the state operator is then strictly monotone: the state is unique and the adjoint operator $-\Delta - \tau + 3\sigma u^2$ is coercive. Larger $\tau$ is rejected with a `ValueError`. The reference optimum $J^\ast$ used for the `error in J` columns is stored per $\tau$ in `NonlinearModelExtended.J_OPT_BY_TAU`. Recompute it with `examples/9D_extended/compute_reference_optimum.py` when you change $\tau$.

All models expose the same `getFuncAndGradient(μ)` interface returning $(J(\mu), \nabla J(\mu))$ and a counter `fomCounter` that is incremented on every full-order solve — this is the metric the experiments report.

## Reproducing the paper

The following table maps scripts to paper artefacts (per the original `readme.md`).

| Script | Reproduces |
|---|---|
| `examples/1D/run_1D_hktr.py`  | Table 1 |
| `examples/9D/run_9D_hktr.py`  | Table 5 |
| `examples/12D/run_12D_hktr.py` | Table 3 |
| `examples/1D/run_1D_scipy_*.py` | L-BFGS-B / trust-constr rows of Table 2 |
| `examples/9D/run_9D_scipy_*.py` | L-BFGS-B / trust-constr rows of Table 6 |
| `examples/12D/run_12D_scipy_*.py` | L-BFGS-B / trust-constr rows of Table 4 |
| `examples/9D_extended/run_9d_extended_hktr.py` | HKTR on the extended example ($\tau$ set at the top of the script) |
| `examples/9D_extended/run_9d_extended_scipy_*.py`, `run_9d_extended_rol.py` | L-BFGS-B / trust-constr / ROL on the extended example |

Each `run_*_hktr.py` script declares
- a list `gamma_list` of kernel widths to sweep,
- `amount_of_iters = 5` random starting points (fixed seeds),
- a `TR_parameters` dictionary,

then calls `optimize_all` (which runs HKTR for every ($\varepsilon$, seed) pair) and prints a results table averaged over starting points.
The output is a pandas DataFrame with columns `gamma`, `avg. FOM evals.`, `avg. FOC condition`, `avg. error in J`.

## Dependencies

The code combines a numerical-analysis stack with two PDE frameworks:

- **Core numerics:** NumPy, SciPy, pandas, matplotlib, PyTorch (used for autograd over shape parameter, not part of the current version of the paper).
- **pyMOR** (https://github.com/pymor/pymor) — drives the 2D and 12D PDE-constrained problems and provides the parameter-space machinery. Note that to reproduce the 12D experiment the pyMOR version 2021.2 should be used. 
- **FEniCSx / DOLFINx** (`dolfinx`, `ufl`, `mpi4py`, `petsc4py`) — used by the 9-parameter semilinear identification problem (`NonlinearModel`).
- **pyROL** (Trilinos ROL Python bindings); only required for `examples/9D/run_4d_rol.py`.

The files in `functions/models/pyMORAuxData/twelve_dim_*.py` are reused from [Tim Keil's `Proj-Newton-NCD-corrected-TR-RB-for-pde-opt`](https://github.com/TiKeil/Proj-Newton-NCD-corrected-TR-RB-for-pde-opt) and contain more functionality than is exercised by the experiments here.

## Running an experiment

From the repository root:

```bash
python -m examples.1D.run_1D_hktr
```

The 1D example is light and finishes in seconds. The 2D and 9D examples run in minutes on a laptop. The 12D building-floor example is heavy — each FOM evaluation involves solving a parametric stationary diffusion problem on a fine mesh, and one full sweep over `gamma_list × amount_of_iters` can take a while.

`tr_Kernel` returns a seventh result, a callable `FittedKernelSurrogate` snapshot.
Evaluate it as `surrogate(mu)` using physical parameters only (no kernel width).
`optimize_all` stores snapshots in `data['surrogates'][gamma_index][run_index]`.
The 9D runner compares all final surrogates with the FOM along the box diagonal
at 51 points after optimization reporting. It saves PNG/PDF plots and NPZ data
under `examples/9D/diagonal_plots`. These additional objective-only PDE solves
are diagnostic costs, separate from the reported optimization evaluations;
they do not enrich or refit the saved surrogates.

With `balls=False`, setting `RKHS_norm_samples=0` uses the fixed norm value `1.0`, bypassing sampling, analytic norm computation, and any cached estimate. Offline RKHS evaluation cost is zero. Ball mode continues to ignore the RKHS norm.
