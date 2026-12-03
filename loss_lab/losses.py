"""Losses: what counts as a mistake, and how bad each mistake is.

Every loss is written for the error e = y - yhat (e > 0: the forecast was too LOW, under-prediction).
e is a TABLE: one row per forecast origin, one column per horizon h = 1..H (a single column for one-step models).
A loss has two methods:

    value(E)  -> the loss                                          (a number)
    grad(E)   -> d value / d yhat, same shape as E                 (a table)

Elementwise losses (MSE, Huber, pinball, asymmetric) ignore the table shape. Structured losses use it:
Cumulative sums each row (the balance error after H quarters); HorizonWeighted weights the columns.

Your own loss: Custom(value_fn) needs only the value; the gradient is computed numerically. Give it a name with
register() and it can be used anywhere a loss spec is accepted (see examples/my_losses.py).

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


class Cumulative:
    """Squared CUMULATIVE error: mean over origins of (e_1 + ... + e_H)^2.

    For growth targets the row sum is (about) the log error of the balance after H quarters, so this trains on what
    the backtest scores. Quarter-to-quarter errors that cancel out are not penalised; persistent drift is.
    Gradient: d/d yhat_{o,h} = -2 * (row sum of origin o) / n_origins, the same for every h in that row.
    With a one-step model (one column) it is the same as MSE.
    """
    name = "cum"

    def value(self, e):
        e = np.atleast_2d(e)
        return float(np.mean(e.sum(axis=1) ** 2))

    def grad(self, e):
        e2 = np.atleast_2d(e)
        g = -2.0 * np.repeat(e2.sum(axis=1, keepdims=True), e2.shape[1], axis=1) / e2.shape[0]
        return g.reshape(np.shape(e))


class HorizonWeighted:
    """Squared error with a weight per horizon: mean over origins of sum_h w_h * e_h^2, w_h = decay^(h-1).

    decay < 1: near quarters count more (short-term accuracy). decay > 1: far quarters count more.
    Weights are scaled to average 1, so the loss stays comparable with MSE.
    """
    def __init__(self, decay=0.8):
        self.decay = float(decay)
        self.name = f"hweight({decay:g})"

    def _w(self, H):
        w = self.decay ** np.arange(H)
        return w / w.mean()

    def value(self, e):
        e = np.atleast_2d(e)
        return float(np.mean(self._w(e.shape[1]) * e ** 2))

    def grad(self, e):
        e2 = np.atleast_2d(e)
        return (-2.0 * self._w(e2.shape[1]) * e2 / e2.size).reshape(np.shape(e))


class Custom:
    """Any loss you can write as a function of the error table E (rows: origins, columns: horizons).

        Custom(lambda E: np.mean(np.abs(E[:, 0] + E[:, 1]) ** 1.5), name="first-two")

    grad_fn is optional. Without it the gradient is computed by central finite differences, one error at a time:
    simple and always right for smooth losses, but it needs 2 * (number of errors) evaluations per step, so it is
    slower. Provide grad_fn(E) (d value / d E, same shape) to speed it up; check.py verifies either.
    Keep the loss bounded below: a plain sum of errors has no minimum (forecast +infinity and it falls forever).
    """
    def __init__(self, value_fn, grad_fn=None, name="custom", eps=1e-6):
        self.f, self.g, self.name, self.eps = value_fn, grad_fn, name, eps

    def value(self, e):
        return float(self.f(np.atleast_2d(e)))

    def grad(self, e):
        E = np.atleast_2d(np.asarray(e, float))
        if self.g is not None:
            dE = np.asarray(self.g(E), float)
        else:
            dE = np.empty_like(E)
            flat, out = E.ravel(), dE.ravel()
            for i in range(flat.size):
                old = flat[i]
                flat[i] = old + self.eps
                up = self.f(E)
                flat[i] = old - self.eps
                down = self.f(E)
                flat[i] = old
                out[i] = (up - down) / (2 * self.eps)
        return (-dE).reshape(np.shape(e))      # d/d yhat = - d/d e


REGISTRY = {}


def register(name, factory):
    """Make a loss usable by name in variant specs: register("weird", lambda *args: Custom(...)).
    The factory receives the numbers after the name in the spec, e.g. "weird:0.5" -> factory(0.5)."""
    REGISTRY[name] = factory


def parse(spec, scale=1.0):
    """Build a loss from text: mse | huber[:delta] | mae | pinball:tau | asym[:w_under[:w_over]] | cum
    | hweight[:decay] | any name added with register().

    scale: a typical size of y (e.g. the std of the target); used for Huber's default delta and the pinball
    smoothing width, so the defaults make sense whatever the units.
    """
    name, *args = spec.split(":")
    a = [float(x) for x in args]
    if name in REGISTRY:
        return REGISTRY[name](*a)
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
    if name == "cum":
        return Cumulative()
    if name == "hweight":
        return HorizonWeighted(*(a or [0.8]))
    raise ValueError(f"unknown loss '{spec}'")
