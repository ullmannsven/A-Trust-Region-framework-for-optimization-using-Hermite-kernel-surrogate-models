import functions.models.model as models
import functions.analysis.scipy_algos as scipy_algos
import numpy as np

tau = 5.0
amount_of_iters = 5
model = models.NonlinearModelExtended(tau=tau)

w_ref = models.NonlinearModelExtended.W_REF
u_ref = model.compute_reference_from_weights(w_ref)

optim_data = scipy_algos.optimize_all_iters(amount_of_iters=amount_of_iters, method='trust-constr', model=model)
scipy_algos.report(optim_data, amount_of_iters=amount_of_iters)
