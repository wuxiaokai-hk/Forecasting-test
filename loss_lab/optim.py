"""The optimiser: proximal gradient descent with a backtracking line search.

One iteration (Block 1 #2 of the AI curriculum, plus two practical additions):

    g        = J' dloss/dyhat + dpenalty_smooth/dtheta          gradient (chain rule; models.py, losses.py)
    theta'   = prox( theta - step * g )                          step, then the L1 proximal step (penalties.py)
    accept if objective(theta') <= objective(theta) - (1/(2*step)) ||theta' - theta||^2   (sufficient decrease)
    else halve the step and try again                            backtracking: no learning rate to tune

Why backtracking: the right step size is 1/L (L = curvature, the largest Hessian eigenvalue), and L depends on the
loss, the model and the units of the data. Halving until the objective falls finds a safe step automatically;
growing it a little after each success keeps it from staying too small.

Why relative tolerances: losses on quarterly growth in decimals are ~1e-5. An absolute tolerance like 1e-6 would
stop at the starting point. Stopping is judged relative to the starting objective and to the size of theta.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FitResult:
    theta: np.ndarray
    objective: float
    start_objective: float
    iterations: int
    converged: bool
    history: list = field(default_factory=list)


def objective(model, loss, penalty, theta, d, end, mask):
    yhat, y = model.training(theta, d, end)
    return loss.value(y - yhat) + penalty.value(theta, mask)


def fit(model, loss, penalty, d, end, theta0=None, max_iter=5000, tol=1e-10, bounds=None):
    """Minimise loss + penalty over theta using quarters up to `end`.

    Args:
        model, loss, penalty: from models.py, losses.py, penalties.py. d: Data. end: last training quarter (index).
        theta0: start (default: the model's OLS start). bounds: optional {index: (low, high)} clipped after each
        step, e.g. {1: (-0.99, 0.99)} keeps rho stationary.
    """
    mask = model.mask(d)
    theta = np.array(model.init(d, end) if theta0 is None else theta0, float)
    f = objective(model, loss, penalty, theta, d, end, mask)
    f0, step, hist = f, 1.0, [f]
    for it in range(1, max_iter + 1):
        yhat, y = model.training(theta, d, end)
        g = model.jacobian(theta, d, end).T @ loss.grad(y - yhat) + penalty.grad(theta, mask)
        smooth_f = loss.value(y - yhat) + penalty.value(theta, mask) * penalty.smooth
        while True:
            new = penalty.prox(theta - step * g, step, mask)
            if bounds:
                for i, (lo, hi) in bounds.items():
                    new[i] = np.clip(new[i], lo, hi)
            yh2, _ = model.training(new, d, end)
            smooth_new = loss.value(y - yh2) + penalty.value(new, mask) * penalty.smooth
            diff = new - theta
            if smooth_new <= smooth_f + g @ diff + diff @ diff / (2 * step) + 1e-18 or step < 1e-14:
                break
            step *= 0.5
        f_new = objective(model, loss, penalty, new, d, end, mask)
        moved = np.linalg.norm(diff) / (np.linalg.norm(theta) + 1e-12)
        theta, step = new, step * 1.5
        hist.append(f_new)
        if abs(f - f_new) <= tol * abs(f0) and moved < 1e-8:
            return FitResult(theta, f_new, f0, it, True, hist)
        f = f_new
    return FitResult(theta, f, f0, max_iter, False, hist)
