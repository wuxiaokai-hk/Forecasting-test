"""Losses: what counts as a mistake, and how bad each mistake is.

Every loss is written for the error e = y - yhat (e > 0: the forecast was too LOW, under-prediction).
A loss has two methods:

    value(e)  -> mean loss over all errors                         (a number)
    grad(e)   -> d value / d yhat, one entry per error             (an array)

The model never sees the loss directly: the optimiser chains d value / d yhat with the model's Jacobian
d yhat / d theta (models.py). That separation is why any loss works with any model.

What each loss makes the model predict (the minimiser of E[loss] over a constant forecast c):

    MSE          (y - c)^2                     -> the MEAN of y
    Huber        quadratic near 0, linear far  -> between mean and median; big errors count less
    Pinball(tau) tau*e if e>0 else (tau-1)*e   -> the tau-QUANTILE of y (tau = 0.5: the median)
    Asymmetric   w_under*e^2 if e>0 else e^2   -> above the mean: a deliberately conservative forecast

Note on grad: d/d yhat = -d/d e, because e = y - yhat.
"""
import numpy as np


class MSE:
    """Mean squared error. value = mean(e^2). Minimiser: the conditional mean. The OLS loss."""
    name = "mse"

    def value(self, e):
        return float(np.mean(e ** 2))

    def grad(self, e):
        return -2.0 * e / e.size


class Huber:
    """Huber (1964): e^2/2 if |e| <= delta, delta*(|e| - delta/2) beyond.

    Quadratic for small errors (like MSE), linear for large ones (like MAE), so one outlier quarter (a merger,
    a reclassification) cannot pull the whole fit. delta is in the units of y: errors beyond delta count linearly.
    Set delta around 1-1.5 standard deviations of the residuals; delta -> infinity gives MSE/2.
    """
    def __init__(self, delta):
        self.delta = float(delta)
        self.name = f"huber({delta:g})"

    def value(self, e):
        a, d = np.abs(e), self.delta
        return float(np.mean(np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d))))

    def grad(self, e):
        return -np.clip(e, -self.delta, self.delta) / e.size


class Pinball:
    """Pinball (quantile) loss, Koenker & Bassett (1978): tau*e if e >= 0 else (tau - 1)*e.

    Minimiser: the tau-quantile. tau = 0.9 -> about 90% of outcomes fall below the forecast.
    The kink at e = 0 has no gradient, so the kink is smoothed over a width `smooth` (in units of y):
    inside |e| < smooth the loss is quadratic, outside it is exactly the pinball loss. smooth -> 0 is exact.
    (Exact quantile regression is a linear programme; smoothing lets the same gradient descent fit it.)
    """
    def __init__(self, tau, smooth=1e-4):
        self.tau, self.s = float(tau), float(smooth)
        self.name = f"pinball({tau:g})"

    def _dlde(self, e):
        # derivative of the smoothed loss w.r.t. e: tau for e > s, tau - 1 for e < -s, linear in between
        t, s = self.tau, self.s
        return np.where(e > s, t, np.where(e < -s, t - 1.0, (t - 0.5) + 0.5 * e / s))

    def value(self, e):
        t, s = self.tau, self.s
        inside = (t - 0.5) * e + 0.25 * e ** 2 / s + 0.25 * s
        out = np.where(e >= 0, t * e, (t - 1.0) * e)
        return float(np.mean(np.where(np.abs(e) < s, inside, out)))

    def grad(self, e):
        return -self._dlde(e) / e.size


class Asymmetric:
    """Asymmetric squared loss: w_under * e^2 if e > 0 (forecast too low), w_over * e^2 if e < 0.

    With w_under = 3 an under-prediction costs three times an over-prediction of the same size, so the fit leans
    upward. For a supervisor forecasting losses or allowances, under-predicting is the costly mistake.
    Minimiser: an "expectile" (Newey & Powell 1987), above the mean when w_under > w_over.
    """
    def __init__(self, w_under=3.0, w_over=1.0):
        self.wu, self.wo = float(w_under), float(w_over)
        self.name = f"asym({w_under:g}:{w_over:g})"

    def value(self, e):
        return float(np.mean(np.where(e > 0, self.wu, self.wo) * e ** 2))

    def grad(self, e):
        return -2.0 * np.where(e > 0, self.wu, self.wo) * e / e.size


def parse(spec, scale=1.0):
    """Build a loss from text: mse | huber[:delta] | mae | pinball:tau | asym[:w_under[:w_over]].

    scale: a typical size of y (e.g. the std of the target); used for Huber's default delta and the pinball
    smoothing width, so the defaults make sense whatever the units.
    """
    name, *args = spec.split(":")
    a = [float(x) for x in args]
    if name == "mse":
        return MSE()
    if name == "huber":
        return Huber(a[0] if a else 1.345 * scale)       # 1.345 sd: 95% efficiency under normal errors
    if name == "mae":
        return Pinball(0.5, smooth=0.05 * scale)
    if name == "pinball":
        return Pinball(a[0] if a else 0.5, smooth=0.05 * scale)
    if name == "asym":
        return Asymmetric(*(a or [3.0]))
    raise ValueError(f"unknown loss '{spec}'")
