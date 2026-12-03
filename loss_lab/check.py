"""Checks: every piece is verified against something independent of it.

    python -m loss_lab.check

1. Loss gradients        analytic grad vs finite differences of value
2. Model Jacobians       multi-horizon recurrence vs finite differences; Numeric template vs OneStep
3. Optimiser             gradient descent vs closed form (OLS; ridge)
4. Lasso                 a large lambda sets every driver to exactly 0; the constant and rho are not shrunk
5. What each loss MEANS  pinball(tau) puts ~tau of fitted points above y; asym leans up; Huber resists an outlier
6. Recovery              OLS on a long synthetic sample recovers the true parameters
"""
import numpy as np

from . import data, losses, models, optim, penalties

PASS = []


def ok(name, cond, detail=""):
    PASS.append(bool(cond))
    print(f"[{'ok' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def fd_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        s = np.zeros_like(x)
        s[i] = eps
        g[i] = (f(x + s) - f(x - s)) / (2 * eps)
    return g


def main():
    rng = np.random.default_rng(1)
    d = data.synthetic(104, seed=3)
    end = len(d.y) - 1

    # 1. loss gradients, w.r.t. yhat (e = y - yhat)
    y = rng.normal(size=40)
    yhat = rng.normal(size=40)
    for L in [losses.MSE(), losses.Huber(0.5), losses.Pinball(0.8, 0.05), losses.Asymmetric(3, 1)]:
        num = fd_grad(lambda yh: L.value(y - yh), yhat)
        err = np.max(np.abs(num - L.grad(y - yhat)))
        ok(f"gradient of {L.name}", err < 1e-6, f"max diff {err:.1e}")

    # 1b. structured and user-defined losses, on an error TABLE (origins x horizons)
    Y, Yh = rng.normal(size=(12, 5)), rng.normal(size=(12, 5))
    cus = losses.Custom(lambda E: np.mean((E[:, 0] + E[:, 1]) ** 2))
    for L in [losses.Cumulative(), losses.HorizonWeighted(0.7), cus,
              losses.Custom(lambda E: np.mean(np.log(np.cosh(E))), grad_fn=lambda E: np.tanh(E) / E.size)]:
        num = fd_grad(lambda v: L.value(Y - v.reshape(Y.shape)), Yh.ravel()).reshape(Y.shape)
        err = np.max(np.abs(num - L.grad(Y - Yh)))
        ok(f"gradient of {L.name} on a table", err < 1e-6, f"max diff {err:.1e}")
    cum_num = losses.Custom(lambda E: np.mean(E.sum(axis=1) ** 2))
    err = np.max(np.abs(cum_num.grad(Y - Yh) - losses.Cumulative().grad(Y - Yh)))
    ok("numerical gradient of Custom = analytic Cumulative", err < 1e-6, f"max diff {err:.1e}")

    # 2. Jacobians
    theta = np.array([0.3, 0.5, 0.2, -0.1, 0.05])
    for m in [models.MultiHorizon(6), models.OneStep()]:
        num = np.column_stack([fd_grad(lambda t: m.training(t, d, end)[0].ravel()[i], theta)
                               for i in range(m.training(theta, d, end)[0].size)]).T
        err = np.max(np.abs(num - m.jacobian(theta, d, end)))
        ok(f"Jacobian of {m.name}", err < 1e-6, f"max diff {err:.1e}")
    err = np.max(np.abs(models.Numeric().jacobian(theta, d, end) - models.OneStep().jacobian(theta, d, end)))
    ok("Numeric template matches OneStep", err < 1e-6, f"max diff {err:.1e}")

    # 3. optimiser vs closed form
    m = models.OneStep()
    rows = m._rows(d, end)
    Z, yv = m._design(d, rows), d.y[rows]
    ols = np.linalg.lstsq(Z, yv, rcond=None)[0]
    r = optim.fit(m, losses.MSE(), penalties.NoPenalty(), d, end, theta0=np.zeros(5))
    ok("GD from zero reaches OLS", np.max(np.abs(r.theta - ols)) < 1e-5,
       f"max diff {np.max(np.abs(r.theta - ols)):.1e}, {r.iterations} iterations")
    lam, n = 0.2, len(yv)
    P = np.diag(m.mask(d).astype(float))
    ridge = np.linalg.solve(Z.T @ Z / n + lam * P, Z.T @ yv / n)
    r = optim.fit(m, losses.MSE(), penalties.Ridge(lam), d, end)
    ok("GD ridge = closed form (Z'Z/n + lam*P)^-1 Z'y/n", np.max(np.abs(r.theta - ridge)) < 1e-5,
       f"max diff {np.max(np.abs(r.theta - ridge)):.1e}")

    # 4. lasso
    r = optim.fit(m, losses.MSE(), penalties.Lasso(10.0), d, end)
    ok("lasso(10) drops every driver", np.all(r.theta[2:] == 0.0), f"drivers {np.round(r.theta[2:], 4)}")
    r1 = optim.fit(m, losses.MSE(), penalties.Lasso(0.05), d, end)
    ok("lasso(0.05) shrinks but keeps drivers", 0 < np.sum(np.abs(r1.theta[2:])) < np.sum(np.abs(ols[2:])),
       f"|b| {np.sum(np.abs(r1.theta[2:])):.3f} vs OLS {np.sum(np.abs(ols[2:])):.3f}")

    # 5. what each loss means, in sample
    for tau in (0.1, 0.5, 0.9):
        r = optim.fit(m, losses.Pinball(tau, 0.01 * np.std(yv)), penalties.NoPenalty(), d, end)
        share = np.mean(yv <= Z @ r.theta)
        ok(f"pinball({tau}): share of y below the fit ~ {tau}", abs(share - tau) < 0.04, f"share {share:.3f}")
    r = optim.fit(m, losses.Asymmetric(3, 1), penalties.NoPenalty(), d, end)
    ok("asym(3:1) leans up: fitted values above y on average", np.mean(Z @ r.theta - yv) > 0,
       f"mean(yhat - y) {np.mean(Z @ r.theta - yv):+.3f}")
    d2 = data.synthetic(104, seed=3, outliers=0)
    d2.y[60] += 15.0                                     # one huge one-off quarter
    clean = optim.fit(m, losses.MSE(), penalties.NoPenalty(), data.synthetic(104, seed=3, outliers=0), end).theta
    mse_move, hub_move = (np.abs(optim.fit(m, L, penalties.NoPenalty(), d2, end).theta - clean).sum()
                          for L in (losses.MSE(), losses.Huber(1.345 * 0.35)))
    ok("Huber moves less than MSE after one outlier", hub_move < mse_move,
       f"total parameter change: MSE {mse_move:.3f}, Huber {hub_move:.3f}")

    r_cum = optim.fit(m, losses.Cumulative(), penalties.NoPenalty(), d, end)
    ok("cum on a one-step model = OLS (one column: same as MSE)", np.max(np.abs(r_cum.theta - ols)) < 1e-5,
       f"max diff {np.max(np.abs(r_cum.theta - ols)):.1e}")

    # 6. recovery
    big = data.synthetic(4000, seed=5, outliers=0)
    r = optim.fit(m, losses.MSE(), penalties.NoPenalty(), big, len(big.y) - 1)
    truth = np.array(list(big.truth.values()))
    ok("OLS recovers the truth on 4,000 quarters", np.max(np.abs(r.theta - truth)) < 0.05,
       f"max diff {np.max(np.abs(r.theta - truth)):.3f}")

    # 7. optional: LightGBM and PyTorch (skipped if not installed)
    try:
        from . import gbm
        import lightgbm as lgb
        p_, y_ = rng.normal(size=30), rng.normal(size=30)
        g, h = gbm.objective(losses.MSE())(p_, lgb.Dataset(np.zeros((30, 1)), label=y_))
        ok("LightGBM objective from MSE: grad 2(yhat - y), hess 2",
           np.allclose(g, 2 * (p_ - y_), atol=1e-8) and np.allclose(h, 2.0, atol=1e-4))
        v = gbm.GBMVariant("gbm/pinball:0.9", losses.Pinball(0.9, 0.05 * np.std(yv)), rounds=400)
        f = v.fit(d, end)
        fitted = f.init + f.booster.predict(np.column_stack([d.y[rows - 1], d.X[rows]]), raw_score=True)
        share = np.mean(yv <= fitted)
        ok("LightGBM with pinball(0.9): share of y below the fit ~ 0.9", abs(share - 0.9) < 0.06, f"share {share:.3f}")
    except ImportError:
        print("[skip] LightGBM not installed")
    try:
        import torch
        from . import torch_models as tm
        E = torch.tensor(Y - Yh, requires_grad=True)
        tm.TORCH_LOSSES["cum"](E).backward()
        err = np.max(np.abs(-E.grad.numpy() - losses.Cumulative().grad(Y - Yh)))
        ok("autograd gradient of cum = analytic Cumulative.grad", err < 1e-10, f"max diff {err:.1e}")
        mh = optim.fit(models.MultiHorizon(8), losses.MSE(), penalties.NoPenalty(), d, end - 20,
                       bounds={1: (-0.99, 0.99)}).theta
        net = tm.TorchVariant("torch-ardl:8/mse", 1.0).fit(d, end - 20).nets[0]
        at = np.r_[net.c.item(), net.rho.item(), net.b.detach().numpy()]
        ok("autograd ARDL = numpy multi-horizon fit (hand Jacobian)", np.max(np.abs(at - mh)) < 1e-3,
           f"max diff {np.max(np.abs(at - mh)):.1e}")
    except ImportError:
        print("[skip] PyTorch not installed")

    print(f"\n{sum(PASS)} of {len(PASS)} checks passed")
    return all(PASS)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
