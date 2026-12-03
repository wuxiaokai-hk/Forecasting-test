"""Gradient boosting (LightGBM) trained on ANY loss_lab loss, as a custom objective.   Optional: pip install lightgbm

Boosting adds small trees one at a time. Each new tree fits the direction that lowers the loss fastest, so
LightGBM asks the objective for two numbers per training row i, at the current prediction yhat_i:

    grad_i = d loss_i / d yhat_i          (which way to move this prediction)
    hess_i = d^2 loss_i / d yhat_i^2      (how sure: big curvature -> small, careful step)

and each leaf moves its rows by  -sum(grad) / (sum(hess) + lambda)   (a Newton step).

Here grad comes from the loss_lab loss itself (loss.grad, rescaled from "mean over rows" to "per row"), and hess by a
central difference of grad, so every elementwise loss (mse, huber, mae, pinball, asym, logcosh, your own) works
with no extra code. Losses whose curvature is ~0 (pinball and MAE away from the kink, Huber far out) get a small
floor on hess, otherwise the Newton step divides by ~0.

The model is one-step, like OLS: y_t from [y_{t-1}, x_t]; forecasts are iterated (each forecast becomes the next
quarter's y_{t-1}). Structured losses that combine horizons (cum, first_two, ...) need a multi-horizon model; on a
one-step model each row is its own horizon, so cum reduces to MSE.
"""
import numpy as np


DEFAULTS = dict(num_leaves=4, min_data_in_leaf=8, learning_rate=0.05, lambda_l2=1.0, feature_fraction=1.0,
                bagging_fraction=1.0, verbose=-1, deterministic=True, num_threads=1, seed=0)
ROUNDS = 200
HESS_FLOOR = 1e-3


def objective(loss, eps=1e-4):
    """Turn a loss_lab loss into a LightGBM objective: f(preds, dataset) -> (grad, hess) per row."""
    def fobj(preds, ds):
        y = ds.get_label()
        n = len(y)
        e = (y - preds)[:, None]
        g = loss.grad(e).ravel() * n                               # per row, not the mean
        hp = loss.grad((y - preds - eps)[:, None]).ravel() * n     # grad at yhat + eps (e falls by eps)
        hm = loss.grad((y - preds + eps)[:, None]).ravel() * n     # grad at yhat - eps
        h = np.maximum((hp - hm) / (2 * eps), HESS_FLOOR)
        return g, h
    return fobj


class GBMFit:
    def __init__(self, booster, init, converged=True):
        self.booster, self.init, self.converged = booster, init, converged


class GBMVariant:
    """Same interface as backtest.Variant: fit(d, end) and forecast(fit, d, origin, H)."""
    tau = None

    def __init__(self, spec, loss, rounds=ROUNDS, params=None):
        self.spec, self.loss, self.rounds = spec, loss, rounds
        self.params = {**DEFAULTS, **(params or {})}
        self.tau = getattr(loss, "tau", None)

    @staticmethod
    def _features(d, rows, ylag):
        return np.column_stack([ylag, d.X[rows]])

    def fit(self, d, end):
        import lightgbm as lgb
        t = np.arange(1, end + 1)
        rows = t[d.ok[t] & d.ok[t - 1]]
        F, y = self._features(d, rows, d.y[rows - 1]), d.y[rows]
        init = float(np.median(y))                                  # start from a constant, then boost
        ds = lgb.Dataset(F, label=y, init_score=np.full(len(y), init), free_raw_data=False)
        b = lgb.train({**self.params, "objective": objective(self.loss)}, ds, num_boost_round=self.rounds)
        return GBMFit(b, init)

    def forecast(self, fit, d, origin, H):
        prev, out = d.y[origin], np.empty(H)
        for h in range(H):
            row = origin + 1 + h
            x = self._features(d, np.array([row]), np.array([prev]))
            prev = fit.init + float(fit.booster.predict(x, raw_score=True)[0])
            out[h] = prev
        return out
