import functions.models.model as models
import functions.analysis.rol_algos as rol_algos
import numpy as np

tau = 5.0
model = models.NonlinearModelExtended(tau=tau)

w_ref = models.NonlinearModelExtended.W_REF
u_ref = model.compute_reference_from_weights(w_ref)

amount_of_iters = 5
data = rol_algos.optimize_all_iters(amount_of_iters, model)
rol_algos.report(data, amount_of_iters)
