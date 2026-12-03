# Forecasting-test

Testing forecasting choices one piece at a time. A forecasting model is four separate choices: the **model**, the **loss** (what counts as a mistake), the **penalty** (what a parameter costs) and the **optimiser**. Here they are kept separate, so any loss can be tried with any model and compared in the same rolling backtest. OLS is just one combination.

## loss_lab

Any model × loss × penalty, fitted by the same gradient descent. The core needs **numpy only**.

- **Your own losses:** write the value of any function of the error table (origins × horizons); the gradient is
  computed for you. Load them with `--plugin`
- Losses: MSE, Huber, MAE, pinball (quantiles), asymmetric, cumulative (balance) error, horizon-weighted
- Models: one-step ARDL, multi-horizon ARDL (fitted on the paths it forecasts), plus a template for new models
- **Gradient boosting with any loss** (LightGBM custom objective, optional)
- **A tiny transformer and an autograd ARDL with any loss** (PyTorch, optional)
- Penalties: ridge, lasso
- 27 checks against finite differences, closed forms and between implementations

```
pip install numpy                        # optional: pip install lightgbm torch
python -m loss_lab.check                 # verify every piece
python -m loss_lab.run --synthetic       # compare 8 variants on known-truth data
python -m loss_lab.run --csv my_data.csv --target balance --drivers "GDP|dlog|L1" "RATE|diff|L2"
python -m loss_lab.run --synthetic --plugin examples/my_losses.py \
    --variants onestep/mse multi:8/first_two gbm/logcosh torch-tf:8/first_two
```

Formulas, how to add a loss or a model, and results: [loss_lab/README.md](loss_lab/README.md).
