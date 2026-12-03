"""Your own losses. Load them with --plugin, then use their names in --variants:

    python -m loss_lab.run --synthetic --plugin examples/my_losses.py \
        --variants onestep/mse multi:8/first_two multi:8/late_drift:2

E is the error table y - yhat: one row per forecast origin, one column per horizon (H columns for multi:H models,
one column for onestep). Write only the value; the gradient is computed for you. Keep every loss bounded below.
"""
import numpy as np

from loss_lab.losses import Custom, register

# "minimise (y1 - yhat1) + (y2 - yhat2)", made bounded: the error of the first two quarters together, squared
register("first_two", lambda: Custom(lambda E: np.mean((E[:, 0] + E[:, 1]) ** 2), name="first_two"))

# balance error after H quarters, with under-prediction (row sum > 0) costing k times more
register("late_drift", lambda k=2.0: Custom(
    lambda E: np.mean(np.where(E.sum(axis=1) > 0, k, 1.0) * E.sum(axis=1) ** 2), name=f"late_drift({k:g})"))

# log-cosh: like MSE near 0, like absolute error far away; here with its gradient written out (faster)
register("logcosh", lambda: Custom(lambda E: np.mean(np.log(np.cosh(E))),
                                   grad_fn=lambda E: np.tanh(E) / E.size, name="logcosh"))

# The same idea for PyTorch models (torch-ardl, torch-tf): write the loss with torch operations; autograd does the
# gradient. Skipped if PyTorch is not installed.
try:
    import torch

    from loss_lab.torch_models import register_torch

    register_torch("first_two", lambda E: torch.mean((E[:, 0] + E[:, 1]) ** 2))
    register_torch("late_drift", lambda E, k=2.0: torch.mean(
        torch.where(E.sum(dim=1) > 0, k, 1.0) * E.sum(dim=1) ** 2))
except ImportError:
    pass
