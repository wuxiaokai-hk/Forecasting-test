"""PyTorch models trained on ANY loss you can write with torch operations.   Optional: pip install torch

In numpy loss_lab you supply value AND gradient (or pay for finite differences). In PyTorch you write only the
value: autograd records every operation on the way forward and runs the chain rule backward, giving the exact
gradient of the loss with respect to every parameter. That is the whole trick behind training any neural network,
transformers included, on a custom objective:

    loss = my_loss(Y - model(inputs))     # any torch expression of the error table
    loss.backward()                       # autograd: d loss / d every parameter
    optimizer.step()                      # Adam: a gradient step with per-parameter step sizes

Losses take the error table E = y - yhat (rows: forecast origins, columns: horizons 1..H), like losses.py.
Add your own with register_torch(name, fn), e.g. in a --plugin file:

    register_torch("first_two", lambda E: ((E[:, 0] + E[:, 1]) ** 2).mean())

Models (variant spec "torch-ardl:H/<loss>" or "torch-tf:H/<loss>"):

    torch-ardl:H   the same ARDL equation as models.MultiHorizon, iterated H quarters, trained by autograd.
                   With mse it should match numpy multi:H/mse: a check that autograd = the hand-written Jacobian.
    torch-tf:H     a tiny transformer: the last L quarters (y and drivers) and the next H quarters' drivers are
                   tokens; self-attention mixes them; one output per future token = the H-quarter path, all at once
                   (direct, not iterated). ~3k parameters, trained on ~60 paths, 3 seeds averaged.
"""
import numpy as np

import torch
import torch.nn as nn

TORCH_LOSSES = {}


def register_torch(name, fn):
    """fn(E) -> scalar tensor, E = y - yhat (origins x horizons). Optional numbers after the name in a spec are
    passed on: "name:0.5" -> fn(E, 0.5)."""
    TORCH_LOSSES[name] = fn


def _pinball(E, tau=0.5):
    return torch.mean(torch.maximum(tau * E, (tau - 1) * E))


def _asym(E, wu=3.0, wo=1.0):
    return torch.mean(torch.where(E > 0, wu, wo) * E ** 2)


def _hweight(E, decay=0.8):
    w = decay ** torch.arange(E.shape[1], dtype=E.dtype)
    return torch.mean(w / w.mean() * E ** 2)


register_torch("mse", lambda E: torch.mean(E ** 2))
register_torch("mae", lambda E: torch.mean(torch.abs(E)))
register_torch("huber", lambda E, delta=0.5: torch.nn.functional.huber_loss(E, torch.zeros_like(E), delta=delta))
register_torch("pinball", _pinball)
register_torch("asym", _asym)
register_torch("cum", lambda E: torch.mean(E.sum(dim=1) ** 2))
register_torch("hweight", _hweight)
register_torch("logcosh", lambda E: torch.mean(torch.log(torch.cosh(E))))


def parse_loss(spec):
    name, *a = spec.split(":")
    if name not in TORCH_LOSSES:
        raise ValueError(f"unknown torch loss '{name}'; known: {', '.join(TORCH_LOSSES)} (add with register_torch)")
    fn, args = TORCH_LOSSES[name], [float(x) for x in a]
    return (lambda E: fn(E, *args)), (args[0] if name == "pinball" and args else (0.5 if name == "pinball" else None))


# ---------------------------------------------------------------------------------------------------------------
# Training data: one sample per origin o, with the past L quarters, the next H quarters' drivers and their target.
# ---------------------------------------------------------------------------------------------------------------
def windows(d, origins, L, H):
    k = d.X.shape[1]
    past = np.zeros((len(origins), L, 1 + k))
    fut = np.zeros((len(origins), H, k))
    tgt = np.zeros((len(origins), H))
    for i, o in enumerate(origins):
        past[i, :, 0] = d.y[o - L + 1:o + 1]
        past[i, :, 1:] = d.X[o - L + 1:o + 1]
        fut[i] = d.X[o + 1:o + 1 + H]
        tgt[i] = d.y[o + 1:o + 1 + H]
    f = lambda a: torch.tensor(a, dtype=torch.float64)
    return f(past), f(fut), f(tgt)


def train_origins(d, end, L, H):
    return [o for o in range(L - 1, end - H + 1) if d.ok[o - L + 1:o + H + 1].all()]


class ARDL(nn.Module):
    """y_{o+h} = c + rho*y_{o+h-1} + x_{o+h}'b, iterated from the actual y_o. Same equation as models.MultiHorizon."""
    def __init__(self, k, theta0=None):
        super().__init__()
        t = torch.tensor(theta0 if theta0 is not None else np.zeros(2 + k), dtype=torch.float64)
        self.c, self.rho, self.b = nn.Parameter(t[:1].clone()), nn.Parameter(t[1:2].clone()), nn.Parameter(t[2:].clone())

    def forward(self, past, fut):
        prev, out = past[:, -1, 0], []
        rho = torch.clamp(self.rho, -0.99, 0.99)          # keep |rho| < 1, as the numpy fits do
        for h in range(fut.shape[1]):
            prev = self.c + rho * prev + fut[:, h] @ self.b
            out.append(prev)
        return torch.stack(out, dim=1)


class TinyTransformer(nn.Module):
    """Tokens: L past quarters [y, x, 0] and H future quarters [0, x, 1] (the flag says "to be forecast").
    Each token -> d_model numbers (+ a learned position), one encoder layer of self-attention, then a linear head
    reads one forecast from each future token. Output is in the standardised units of y."""
    def __init__(self, k, L, H, d_model=16, heads=2, ff=32, dropout=0.1):
        super().__init__()
        self.L, self.H = L, H
        self.inp = nn.Linear(k + 2, d_model)
        self.pos = nn.Parameter(torch.randn(L + H, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, past, fut):
        n = past.shape[0]
        p = torch.cat([past, torch.zeros(n, self.L, 1, dtype=past.dtype)], dim=2)
        f = torch.cat([torch.zeros(n, self.H, 1, dtype=past.dtype), fut, torch.ones(n, self.H, 1, dtype=past.dtype)], dim=2)
        z = self.enc(self.inp(torch.cat([p, f], dim=1)) + self.pos)
        return self.head(z[:, self.L:]).squeeze(-1)


class TorchFit:
    def __init__(self, nets, mu, sd, converged=True):
        self.nets, self.mu, self.sd, self.converged = nets, mu, sd, converged


class TorchVariant:
    """Same interface as backtest.Variant. Spec: torch-ardl:H/<loss> or torch-tf:H/<loss>.
    Slow models are refitted every `refit_every` origins (default 4 for the transformer); in between, the last fit
    forecasts from each new origin's data. A fit only ever uses quarters up to its own origin."""
    def __init__(self, spec, scale, L=8, epochs=None, seeds=None, refit_every=None):
        m, l = (spec.split("/") + ["mse"])[:2]
        kind, *h = m.split(":")
        self.spec, self.kind, self.H = spec, kind, int(h[0]) if h else 8
        self.L = L if kind == "torch-tf" else 1            # the ARDL needs only y at the origin
        self.loss, self.tau = parse_loss(l)
        tf = kind == "torch-tf"
        self.epochs = epochs or (300 if tf else 400)
        self.seeds = seeds or (3 if tf else 1)
        self.refit_every = refit_every or (4 if tf else 1)
        self._last = None

    def fit(self, d, end):
        if self._last and end - self._last[0] < self.refit_every and self._last[0] <= end:
            return self._last[1]
        O = train_origins(d, end, self.L, self.H)
        past, fut, tgt = windows(d, O, self.L, self.H)
        if self.kind == "torch-tf":                 # standardise y for the network (drivers already are)
            mu, sd = float(tgt.mean()), float(tgt.std()) or 1.0
        else:
            mu, sd = 0.0, 1.0
        past = past.clone()
        past[:, :, 0] = (past[:, :, 0] - mu) / sd
        Y = (tgt - mu) / sd
        nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            if self.kind == "torch-ardl":
                from . import models
                net = ARDL(d.X.shape[1], models.OneStep().init(d, end))
                opt = torch.optim.LBFGS(net.parameters(), lr=0.5, max_iter=self.epochs, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    v = 1e2 * self.loss(Y - net(past, fut))   # x100: keep the loss well above LBFGS's tolerance
                    v.backward()
                    return v
                opt.step(closure)
            else:
                net = TinyTransformer(d.X.shape[1], self.L, self.H).double()
                opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
                net.train()
                for _ in range(self.epochs):
                    opt.zero_grad()
                    v = self.loss(Y - net(past, fut))
                    v.backward()
                    opt.step()
            net.eval()
            nets.append(net)
        fit = TorchFit(nets, mu, sd)
        self._last = (end, fit)
        return fit

    def forecast(self, fit, d, origin, H):
        past, fut, _ = windows(d, [origin], self.L, self.H)
        past[:, :, 0] = (past[:, :, 0] - fit.mu) / fit.sd
        with torch.no_grad():
            p = torch.stack([n(past, fut) for n in fit.nets]).mean(0)[0].numpy()
        return (p * fit.sd + fit.mu)[:H]
