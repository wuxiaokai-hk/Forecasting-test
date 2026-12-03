"""Rolling-origin backtest: refit every variant at every origin with data up to the origin only, forecast H
quarters (iterated, actual drivers), and score.

A variant is "model/loss/penalty", e.g. onestep/mse/none (= OLS), multi:8/huber/ridge:0.1.

Scores, by horizon h (cumulated over quarters 1..h, as a balance or level error):
    MAE        mean |error|                                   accuracy
    bias       mean error (forecast - actual)                 < 0: under-predicts
    under      share of paths where the forecast is too low   0.5 for an unbiased forecast
Quantile variants are judged by what they promise, not by MAE:
    hit        share of quarters where actual growth <= forecast growth (should be close to tau)
"""
import numpy as np

from . import losses, models, optim, penalties


class Variant:
    """A numpy model/loss/penalty fitted by optim.fit. Every variant has fit(d, end) and forecast(fit, d, origin, H),
    so the backtest treats numpy, LightGBM and PyTorch variants the same way."""
    def __init__(self, spec, scale, bound_rho=True):
        m, l, p = (spec.split("/") + ["none", "none"])[:3]
        self.spec = spec
        self.model, self.loss, self.penalty = models.parse(m), losses.parse(l, scale), penalties.parse(p)
        self.bounds = {1: (-0.99, 0.99)} if bound_rho and self.model.ar else None
        self.tau = self.loss.tau if isinstance(self.loss, losses.Pinball) else None

    def fit(self, d, end):
        return optim.fit(self.model, self.loss, self.penalty, d, end, bounds=self.bounds)

    def forecast(self, fit, d, origin, H):
        return self.model.forecast(fit.theta, d, origin, H)


def make_variant(spec, scale, bound_rho=True):
    """gbm/<loss>  -> LightGBM with that loss as its objective (gbm.py, optional)
    torch-ardl/<loss>, torch-tf/<loss>  -> PyTorch models trained on that loss (torch_models.py, optional)
    anything else  -> numpy model/loss/penalty"""
    head = spec.split("/")[0].split(":")[0]
    if head == "gbm":
        from .gbm import GBMVariant
        return GBMVariant(spec, losses.parse(spec.split("/")[1] if "/" in spec else "mse", scale))
    if head.startswith("torch"):
        from .torch_models import TorchVariant
        return TorchVariant(spec, scale)
    return Variant(spec, scale, bound_rho)


def cumulative_error(fc, act, how):
    """Forecast minus actual after each h, in % of the balance (dlog) or in units of the level (diff)."""
    if how == "dlog":
        return (np.exp(np.cumsum(fc) / 100 - np.cumsum(act) / 100) - 1) * 100
    return (np.cumsum(fc) - np.cumsum(act)) / 100


def run(d, specs, H=8, first_origin=None, bound_rho=True):
    scale = float(np.std(d.y[d.ok]))
    V = [make_variant(s, scale, bound_rho) for s in specs]
    start = d.dates.index(first_origin) if first_origin else max(40, len(d.y) // 3)
    origins = [o for o in range(start, len(d.y) - H) if d.ok[o:o + H + 1].all()]
    E = {v.spec: np.zeros((len(origins), H)) for v in V}      # cumulative errors
    G = {v.spec: np.zeros((len(origins), H)) for v in V}      # quarterly growth: forecast - actual
    notes = {v.spec: [] for v in V}
    for i, o in enumerate(origins):
        act = d.y[o + 1:o + 1 + H]
        for v in V:
            r = v.fit(d, o)
            notes[v.spec].append(r.converged)
            fc = v.forecast(r, d, o, H)
            E[v.spec][i], G[v.spec][i] = cumulative_error(fc, act, d.transform), fc - act
    return V, origins, E, G, notes


def summary(V, E, G, H, horizons=(1, 4, 8)):
    horizons = [h for h in horizons if h <= H]
    base = V[0].spec
    rows = []
    for v in V:
        e = E[v.spec]
        row = {"variant": v.spec}
        for h in horizons:
            row[f"MAE {h}q"] = np.mean(np.abs(e[:, h - 1]))
        row[f"vs {base} ({H}q)"] = np.mean(np.abs(e[:, H - 1])) / np.mean(np.abs(E[base][:, H - 1])) - 1
        row[f"bias {H}q"] = np.mean(e[:, H - 1])
        row[f"under {H}q"] = np.mean(e[:, H - 1] < 0)
        row["hit (tau)"] = (f"{np.mean(G[v.spec] >= 0):.2f} ({v.tau:g})" if v.tau is not None else "")
        rows.append(row)
    return rows
