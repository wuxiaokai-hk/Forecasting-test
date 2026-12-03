"""Model families: how parameters theta turn into forecasts yhat.

A model has to say three things; the loss and the optimiser do the rest:

    training(theta, d, end)  -> (yhat, y): every prediction the loss should judge, and what actually happened,
                                using only quarters up to `end`. Both are TABLES, one row per forecast origin and
                                one column per horizon (one column for one-step models), so a loss can combine
                                specific errors, e.g. sum each row to get the cumulative (balance) error
    jacobian(theta, d, end)  -> J with J[i, j] = d yhat_i / d theta_j   (rows follow yhat.ravel())
    forecast(theta, d, origin, H) -> the H-quarter path from `origin`, drivers from d (actual or scenario)

Gradient of the objective (chain rule):  d loss / d theta = J' (d loss / d yhat).

Two ARDL models share the same equation and the same forecast; they differ only in WHAT the loss judges:

    y_t = c + rho * y_{t-1} + x_t' b + e_t

    OneStep        judges 1-quarter-ahead fits: yhat_t = c + rho*y_{t-1} + x_t'b (actual y_{t-1}). With MSE: OLS.
    MultiHorizon   judges the iterated paths actually used for forecasting: from each origin o,
                   yhat_{o+h} = c + rho*yhat_{o+h-1} + x_{o+h}'b, with yhat_o = y_o, for h = 1..H.

`Numeric` is the template for any other model: write `predict` only; the Jacobian is done by finite differences.

theta = [c, rho, b_1..b_k]   (rho is absent when ar=False)
"""
import numpy as np


class ARDLBase:
    def __init__(self, ar=True):
        self.ar = ar

    def names(self, d):
        return ["const"] + (["rho (y lag)"] if self.ar else []) + list(d.drivers)

    def mask(self, d):
        """Which parameters a penalty may shrink: the drivers only."""
        return np.array([False] + ([False] if self.ar else []) + [True] * len(d.drivers))

    def _split(self, theta):
        if self.ar:
            return theta[0], theta[1], theta[2:]
        return theta[0], 0.0, theta[1:]

    def forecast(self, theta, d, origin, H):
        c, rho, b = self._split(theta)
        prev, out = d.y[origin], np.empty(H)
        for h in range(H):
            prev = c + rho * prev + d.X[origin + 1 + h] @ b
            out[h] = prev
        return out

    def init(self, d, end):
        """Start from OLS on the one-step rows (closed form), so every fit starts from the usual answer."""
        rows = OneStep(self.ar)._rows(d, end)
        Z = self._design(d, rows)
        return np.linalg.lstsq(Z, d.y[rows], rcond=None)[0]

    def _design(self, d, rows):
        cols = [np.ones(len(rows))] + ([d.y[rows - 1]] if self.ar else []) + [d.X[rows]]
        return np.column_stack(cols)


class OneStep(ARDLBase):
    name = "one-step ARDL"

    def _rows(self, d, end):
        t = np.arange(1, end + 1)
        return t[d.ok[t] & d.ok[t - 1]]

    def training(self, theta, d, end):
        rows = self._rows(d, end)
        return (self._design(d, rows) @ theta)[:, None], d.y[rows][:, None]

    def jacobian(self, theta, d, end):
        return self._design(d, self._rows(d, end))       # linear in theta: J is the regressor matrix


class MultiHorizon(ARDLBase):
    """Iterated paths from every origin whose whole path lies inside the window and avoids excluded quarters."""
    def __init__(self, H, ar=True):
        super().__init__(ar)
        self.H = H
        self.name = f"multi-horizon ARDL (H={H})"

    def _origins(self, d, end):
        o = np.arange(0, end - self.H + 1)
        ok = np.array([d.ok[i:i + self.H + 1].all() for i in o], dtype=bool)
        return o[ok]

    def _paths(self, theta, d, end, with_jac):
        """All paths at once: P[i, h] = forecast h+1 quarters after origin i. With the Jacobian by recurrence:

            d yhat_h / d c   = 1             + rho * d yhat_{h-1} / d c
            d yhat_h / d rho = yhat_{h-1}    + rho * d yhat_{h-1} / d rho
            d yhat_h / d b   = x_h           + rho * d yhat_{h-1} / d b
        """
        c, rho, b = self._split(theta)
        O, H, p = self._origins(d, end), self.H, len(theta)
        prev = d.y[O].astype(float)
        dprev = np.zeros((len(O), p))
        P, Y, J = np.empty((len(O), H)), np.empty((len(O), H)), np.empty((len(O), H, p))
        for h in range(H):
            x = d.X[O + 1 + h]
            new = c + rho * prev + x @ b
            if with_jac:
                g = rho * dprev
                g[:, 0] += 1.0
                if self.ar:
                    g[:, 1] += prev
                if len(b):
                    g[:, -len(b):] += x
                J[:, h], dprev = g, g
            P[:, h], Y[:, h], prev = new, d.y[O + 1 + h], new
        return P, Y, J.reshape(-1, p)          # J rows follow P.ravel(): origin by origin, h = 1..H

    def training(self, theta, d, end):
        P, Y, _ = self._paths(theta, d, end, False)
        return P, Y

    def jacobian(self, theta, d, end):
        return self._paths(theta, d, end, True)[2]


class Numeric(OneStep):
    """Template for a new model: override predict(theta, d, rows) (and names/mask/init/forecast if needed).
    The Jacobian comes from central finite differences, so nothing else has to be derived by hand.
    It is slower and less exact than an analytic Jacobian; check.py compares the two."""
    name = "numeric-Jacobian ARDL"

    def predict(self, theta, d, rows):
        return self._design(d, rows) @ theta

    def training(self, theta, d, end):
        rows = self._rows(d, end)
        return self.predict(theta, d, rows)[:, None], d.y[rows][:, None]

    def jacobian(self, theta, d, end, eps=1e-6):
        rows = self._rows(d, end)
        J = np.empty((len(rows), len(theta)))
        for j in range(len(theta)):
            step = np.zeros_like(theta)
            step[j] = eps * max(1.0, abs(theta[j]))
            J[:, j] = (self.predict(theta + step, d, rows) - self.predict(theta - step, d, rows)) / (2 * step[j])
        return J


def parse(spec, ar=True):
    """onestep | multi:H | numeric"""
    name, *a = spec.split(":")
    if name == "onestep":
        return OneStep(ar)
    if name == "multi":
        return MultiHorizon(int(a[0]) if a else 8, ar)
    if name == "numeric":
        return Numeric(ar)
    raise ValueError(f"unknown model '{spec}'")
