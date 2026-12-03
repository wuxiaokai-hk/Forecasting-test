# Forecasting-test

Testing forecasting choices one piece at a time. A forecasting model is four separate choices: the **model**, the **loss** (what counts as a mistake), the **penalty** (what a parameter costs) and the **optimiser**. Here they are kept separate, so any loss can be tried with any model and compared in the same rolling backtest. OLS is just one combination.

## loss_lab

Any model × loss × penalty, fitted by the same gradient descent. Needs **numpy only**.

- Losses: MSE, Huber, MAE, pinball (quantiles), asymmetric
- Models: one-step ARDL, multi-horizon ARDL (fitted on the paths it forecasts), plus a template for new models
- Penalties: ridge, lasso
- 17 checks against finite differences and closed forms

```
pip install numpy
python -m loss_lab.check                 # verify every piece
python -m loss_lab.run --synthetic       # compare 8 variants on known-truth data
python -m loss_lab.run --csv my_data.csv --target balance --drivers "GDP|dlog|L1" "RATE|diff|L2"
```

Formulas, how to add a loss or a model, and results: [loss_lab/README.md](loss_lab/README.md).
