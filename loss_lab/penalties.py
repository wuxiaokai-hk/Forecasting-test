"""Penalties: a cost on the parameters themselves, added to the loss.

    objective(theta) = loss(y - yhat(theta)) + penalty(theta)

Only the driver coefficients are penalised (mask = True); the constant and the lag of y are not, because shrinking
them toward 0 would pull every forecast toward zero growth. Drivers are standardised by data.py, so one lambda
treats every driver the same whatever its units.

    Ridge (L2)  lam * sum b_j^2        smooth: its gradient joins the loss gradient. Shrinks all b_j a little.
    Lasso (L1)  lam * sum |b_j|        not smooth at 0: handled by its "proximal" step (soft-thresholding),
                                       which sets small coefficients exactly to 0, i.e. drops drivers.

The optimiser (optim.py) takes a gradient step on loss + smooth part, then applies the proximal step:
    prox_L1(v) = sign(v) * max(|v| - step*lam, 0)
"""
import numpy as np


class NoPenalty:
    name = "none"
    smooth = True

    def value(self, theta, mask):
        return 0.0

    def grad(self, theta, mask):
        return np.zeros_like(theta)

    def prox(self, theta, step, mask):
        return theta


class Ridge:
    smooth = True        # differentiable: its gradient joins the loss gradient

    def __init__(self, lam):
        self.lam = float(lam)
        self.name = f"ridge({lam:g})"

    def value(self, theta, mask):
        return self.lam * float(np.sum(theta[mask] ** 2))

    def grad(self, theta, mask):
        return np.where(mask, 2.0 * self.lam * theta, 0.0)

    def prox(self, theta, step, mask):
        return theta


class Lasso:
    smooth = False       # not differentiable at 0: handled by prox

    def __init__(self, lam):
        self.lam = float(lam)
        self.name = f"lasso({lam:g})"

    def value(self, theta, mask):
        return self.lam * float(np.sum(np.abs(theta[mask])))

    def grad(self, theta, mask):
        return np.zeros_like(theta)              # the non-smooth part is handled by prox, not by the gradient

    def prox(self, theta, step, mask):
        shrunk = np.sign(theta) * np.maximum(np.abs(theta) - step * self.lam, 0.0)
        return np.where(mask, shrunk, theta)


def parse(spec):
    """none | ridge:lam | lasso:lam"""
    if not spec or spec == "none":
        return NoPenalty()
    name, lam = spec.split(":")
    return {"ridge": Ridge, "lasso": Lasso}[name](float(lam))
