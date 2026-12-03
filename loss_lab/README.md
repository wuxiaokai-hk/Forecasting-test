# loss_lab: model × loss × penalty

A forecasting model is four separate choices. loss_lab keeps them separate, so any loss can be tried with any model:

| Piece | Question it answers | File |
|---|---|---|
| Model | how do parameters θ become forecasts ŷ? | `models.py` |
| Loss | what counts as a mistake, and how bad is it? | `losses.py` |
| Penalty | what does a parameter itself cost? | `penalties.py` |
| Optimiser | how is θ found? | `optim.py` |
| Gradient boosting, any loss | LightGBM with a custom objective (optional) | `gbm.py` |
| Neural networks, any loss | PyTorch ARDL and a tiny transformer, autograd (optional) | `torch_models.py` |

OLS is one combination: `onestep/mse/none`. Everything is fitted by the same gradient descent, so the only thing
that changes between variants is the piece you swap. The core needs **numpy only**; `gbm.py` needs lightgbm and
`torch_models.py` needs torch, and are skipped if those are not installed.

```
python -m loss_lab.check                       # 17 checks: gradients, Jacobians, closed forms, what each loss means
python -m loss_lab.run --synthetic             # known-truth data, 8 variants
python -m loss_lab.run --synthetic --shift 0.4 # same, with a break in the constant
python -m loss_lab.run --csv my_data.csv --target mortgage_balance \
    --drivers "FHPI.ION|dlog|L1" "FYPD.ION|dlog|L1" "FRMORT5Y.IC|diff|L2" "FLBR.ION|diff|L1" \
    --exclude 2020Q1 2020Q2 2020Q3 2020Q4 2021Q1 2021Q2 --first-origin 2012Q4
python -m loss_lab.run --synthetic --variants onestep/mse multi:8/huber onestep/pinball:0.9/ridge:0.05
python -m loss_lab.run --synthetic --plugin examples/my_losses.py \
    --variants onestep/mse multi:8/first_two gbm/logcosh torch-tf:8/first_two
```

A variant is `model/loss/penalty`. The first one listed is the baseline the others are compared with.

## How the pieces connect

The optimiser only needs the chain rule:

$$\frac{\partial\,\text{objective}}{\partial\theta} = J^\top \frac{\partial\,\text{loss}}{\partial \hat y} + \frac{\partial\,\text{penalty}}{\partial\theta}, \qquad J_{ij} = \frac{\partial \hat y_i}{\partial \theta_j}$$

The loss supplies ∂loss/∂ŷ, the model supplies J, and neither needs to know about the other.
One step: θ ← prox(θ − step·gradient). The step is halved until the objective falls enough (backtracking), so
there is no learning rate to tune (`optim.py`).

## Losses (`losses.py`), with e = y − ŷ (e > 0: forecast too low)

| Spec | Loss | Predicts | Use it when |
|---|---|---|---|
| `mse` | e² | the **mean** | the default (OLS) |
| `huber[:δ]` | e²/2 if \|e\| ≤ δ, else δ(\|e\| − δ/2) | between mean and median | one-off quarters (mergers, reclassifications) |
| `mae` | \|e\| | the **median** | heavy tails |
| `pinball:τ` | τe if e ≥ 0, else (τ−1)e | the **τ-quantile** | bands: τ = 0.1 and 0.9 give an 80% band |
| `asym[:w_u[:w_o]]` | w_u·e² if e > 0, else w_o·e² | above the mean (an expectile) | under-predicting is the costly mistake (losses, allowances) |

Default δ = 1.345 × sd(y). Pinball's kink is smoothed over 0.05 × sd(y) so gradient descent can fit it. Exact
quantile regression is a linear programme, and the smoothing changes the answer very little.

## Your own loss

A loss receives the **error table** E = y − ŷ: one row per forecast origin, one column per horizon (H columns for
`multi:H` and the PyTorch models, one for `onestep`). So it can combine any errors it likes. Write only the value:

```python
# my_losses.py
import numpy as np
from loss_lab.losses import Custom, register

register("first_two", lambda: Custom(lambda E: np.mean((E[:, 0] + E[:, 1]) ** 2)))
```

```
python -m loss_lab.run --synthetic --plugin my_losses.py --variants onestep/mse multi:8/first_two
```

- **Gradient:** without `grad_fn`, the optimiser differentiates the loss numerically with respect to the parameters
  (2 × number of parameters evaluations per step). Pass `grad_fn(E)` to speed it up; `check.py` verifies it.
- **Bounded below:** a plain sum of errors, Σ(y − ŷ), has no minimum (forecast +∞ and it falls forever). Put
  combinations inside a square, an absolute value or similar.
- **Numbers in the spec** are passed to the factory: `late_drift:2` → `factory(2.0)`.
- Built in: `cum` (squared cumulative error, ≈ the balance error after H quarters) and `hweight:decay` (weight
  decay^(h−1) per horizon). `examples/my_losses.py` has `first_two`, `late_drift:k` and `logcosh`.

## Gradient boosting with any loss (`gbm.py`, spec `gbm/<loss>`)

LightGBM builds trees from two numbers per row: grad = ∂loss/∂ŷ and hess = ∂²loss/∂ŷ², and each leaf takes the
Newton step −Σgrad / (Σhess + λ). `gbm.objective(loss)` gets grad from the loss_lab loss and hess by differencing
grad, so **every elementwise loss** (mse, huber, mae, pinball, asym, logcosh, your own) becomes a LightGBM
objective with no extra code. Where curvature is ~0 (pinball and MAE away from the kink) hess gets a floor of 1e-3,
or the Newton step would divide by ~0. That makes quantile fits slightly loose: pinball(0.9) puts 94% of points
below the fit instead of 90% (`check.py`). The model is one-step on [y_{t−1}, x_t] with iterated forecasts, so
structured losses reduce to their one-column form (`cum` = MSE).

## Neural networks with any loss (`torch_models.py`)

In PyTorch you write only the loss value. Autograd records the forward computation and applies the chain rule
backward, giving the exact gradient for every parameter. That is the same J′·∂loss/∂ŷ that `models.py` writes by
hand, done automatically for any architecture.

```python
from loss_lab.torch_models import register_torch
register_torch("first_two", lambda E: torch.mean((E[:, 0] + E[:, 1]) ** 2))
```

| Spec | Model |
|---|---|
| `torch-ardl:H/<loss>` | the ARDL equation iterated H quarters, trained by autograd (LBFGS). With `mse` it reproduces numpy `multi:H/mse` (`check.py`): autograd = the hand-written Jacobian |
| `torch-tf:H/<loss>` | a tiny transformer: last 8 quarters [y, x] plus next H quarters' drivers as tokens, one self-attention layer, one output per future token (direct H-quarter path). ~3k parameters, Adam, 300 epochs, 3 seeds averaged, refitted every 4 origins |

Built-in torch losses: mse, mae, huber, pinball:τ, asym:w_u:w_o, cum, hweight:decay, logcosh.

## Models (`models.py`)

Both use the same equation and the same forecast, y_t = c + ρ·y_{t−1} + x_t′b. They differ in what the loss judges:

| Spec | Judges | Why |
|---|---|---|
| `onestep` | 1-quarter-ahead fits, with the actual y_{t−1} | standard; with `mse` it is OLS |
| `multi:H` | the iterated H-quarter paths actually used to forecast | training matches use |

For `multi:H` the Jacobian comes from a recurrence: ∂ŷ_h/∂ρ = ŷ_{h−1} + ρ·∂ŷ_{h−1}/∂ρ, and similarly for c and b.
ρ is kept in (−0.99, 0.99) (`--free-rho` removes the bound).

**Adding a model:** subclass `Numeric` and write `predict(theta, d, rows)`. The Jacobian is done by finite
differences, so nothing else has to be derived. For speed, write an analytic `jacobian` later, and `check.py`
will compare the two.

## Penalties (`penalties.py`)

Only driver coefficients are penalised, never the constant or ρ. Drivers are standardised, so each b reads as
*pp of quarterly growth per 1 sd of the driver*, and one λ treats every driver the same.

| Spec | Penalty | Effect |
|---|---|---|
| `ridge:λ` | λΣb² | shrinks all drivers a little (smooth, joins the gradient) |
| `lasso:λ` | λΣ\|b\| | shrinks and sets small ones exactly to 0 (proximal step: soft-thresholding) |

## Scores (`backtest.py`)

Rolling origin: at each origin, every variant is refitted on data up to the origin only and forecasts H quarters
with actual drivers. Errors are cumulated as a balance error (dlog targets).

- **MAE**: accuracy. **bias**: mean of forecast − actual (< 0 under-predicts). **under**: share of paths too low.
- **hit** (quantile variants only): the share of quarters where actual ≤ forecast, compared with τ. A quantile
  forecast should be judged by whether it keeps its promise, not by MAE.

## What the synthetic runs show

True model: c = 0.4, ρ = 0.3, b = (0.25, 0.10, −0.15), Student-t(4) shocks, two ±3 pp one-off quarters.
56 origins, H = 8; cumulative balance error, %.

| Variant | MAE 8q | vs OLS | bias 8q |
|---|---|---|---|
| `onestep/mse` (OLS) | 2.75 | — | −1.17 |
| `multi:8/mse` | 3.02 | +10% | −1.42 |
| `onestep/huber` | **2.50** | **−9%** | −1.28 |
| `onestep/mse/ridge:0.05` | 2.70 | −2% | −1.31 |
| `onestep/mse/lasso:0.05` | 2.72 | −1% | −1.60 |
| `onestep/asym:3` | 3.93 | +43% | **+1.47** |
| `multi:8/pinball:0.1` | hit 0.10 (target 0.10) | | |
| `multi:8/pinball:0.9` | hit 0.73 (target 0.90) | | |

- **Huber wins** because the data have fat tails and one-off quarters, which is exactly what it is for.
- **Ridge and lasso** help a little, since there are only 3 drivers and about 60 quarters per fit.
- **Multi-horizon loses** here because the true model is the one-step equation, so OLS is already efficient. It
  should help only when the one-step equation is misspecified for long horizons.
- **Asym** is worse on MAE by design. It trades accuracy for a forecast that is too high more often (under = 0.36).
- **The 0.9 band covers only 73% out of sample**, against 90% in sample (`check.py`). Estimated bands are too narrow
  in backtests because parameter uncertainty and fat tails aren't in the fit. Calibrate on backtest hits
  (e.g. conformal adjustment) before using them.
- **With a break** (`--shift 0.4`), every loss under-predicts at 8q (bias −2.8 to −3.0; 73% of paths too low).
  A different loss cannot add growth the drivers don't explain. This is the pattern found in the [macroforecast](https://github.com/wuxiaokai-hk/macroforecast)
  experiment, and it calls for a fix to the model (break, intercept correction), not to the loss.

## Results with your own losses, LightGBM and the transformer

Same synthetic data and backtest (MAE of the balance error after 8 quarters; OLS = 2.75):

| Variant | MAE 8q | vs OLS | Reading |
|---|---|---|---|
| `onestep/logcosh` (plugin) | 2.51 | −9% | robust, like Huber |
| `gbm/huber` | 2.46 | −11% | trees + robust loss: best here |
| `gbm/logcosh` (plugin) | 2.48 | −10% | |
| `gbm/mse` | 3.00 | +9% | trees alone don't help; the robust loss does |
| `multi:8/first_two` (plugin) | 3.00 | +9% | judges only quarters 1–2, then iterates |
| `multi:8/cum` | 3.41 | +24% | bias falls (−1.17 → −0.82), noise rises |
| `multi:8/late_drift:2` (plugin) | 3.57 | +30% | bias almost gone (−0.27), by design |
| `torch-ardl:8/mse` | 3.02 | +10% | **identical to numpy `multi:8/mse`** |
| `torch-ardl:8/late_drift:2` | 3.57 | +30% | identical to the numpy custom-loss fit |
| `torch-tf:8/mse` | 2.96 | +8% | transformer: close to OLS, not better |
| `torch-tf:8/cum` | 3.37 | +23% | |
| `torch-tf:8/pinball:0.9` | hit 0.69 | | band too narrow out of sample, as for the ARDL |

- **The loss matters more than the model here:** Huber and log-cosh help with OLS, trees, and (not shown) ARDL
  alike, because the data have fat tails. Swapping OLS for trees or a transformer under MSE does not.
- **A loss buys what it targets and pays elsewhere.** `cum` and `late_drift` cut the 8-quarter bias but raise MAE.
  Pick the loss for the decision (an unbiased balance path? a conservative one?), then judge it on that.
- **The transformer is not better** with ~60 training paths of a truly linear process. That is the expected result,
  and a useful one: it sets the bar a network must clear on real data.

## Checks (`check.py`)

Each piece is tested against something independent of it: analytic gradients vs finite differences, the
multi-horizon Jacobian vs finite differences, gradient descent vs the OLS and ridge closed forms, lasso zeroing,
pinball(τ) placing τ of the points below the fit, asym leaning up, Huber resisting an outlier, OLS recovering
the true parameters on 4,000 quarters; structured and custom losses against finite differences on a table;
the LightGBM objective's grad and hess; autograd against the analytic gradient and the hand-Jacobian fit.
27 checks; the LightGBM and PyTorch ones are skipped if those packages are missing. Run it after any change.
