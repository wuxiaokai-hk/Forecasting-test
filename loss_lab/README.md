# loss_lab: model × loss × penalty

A forecasting model is four separate choices. loss_lab keeps them separate, so any loss can be tried with any model:

| Piece | Question it answers | File |
|---|---|---|
| Model | how do parameters θ become forecasts ŷ? | `models.py` |
| Loss | what counts as a mistake, and how bad is it? | `losses.py` |
| Penalty | what does a parameter itself cost? | `penalties.py` |
| Optimiser | how is θ found? | `optim.py` |

OLS is one combination: `onestep/mse/none`. Everything is fitted by the same gradient descent, so the only thing
that changes between variants is the piece you swap. Needs **numpy only** (no scipy, pandas, sklearn).

```
python -m loss_lab.check                       # 17 checks: gradients, Jacobians, closed forms, what each loss means
python -m loss_lab.run --synthetic             # known-truth data, 8 variants
python -m loss_lab.run --synthetic --shift 0.4 # same, with a break in the constant
python -m loss_lab.run --csv my_data.csv --target mortgage_balance \
    --drivers "FHPI.ION|dlog|L1" "FYPD.ION|dlog|L1" "FRMORT5Y.IC|diff|L2" "FLBR.ION|diff|L1" \
    --exclude 2020Q1 2020Q2 2020Q3 2020Q4 2021Q1 2021Q2 --first-origin 2012Q4
python -m loss_lab.run --synthetic --variants onestep/mse multi:8/huber onestep/pinball:0.9/ridge:0.05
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

## Checks (`check.py`)

Each piece is tested against something independent of it: analytic gradients vs finite differences, the
multi-horizon Jacobian vs finite differences, gradient descent vs the OLS and ridge closed forms, lasso zeroing,
pinball(τ) placing τ of the points below the fit, asym leaning up, Huber resisting an outlier, and OLS recovering
the true parameters on 4,000 quarters. Run it after any change.
