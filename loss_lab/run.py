"""Compare model/loss/penalty combinations on one target. numpy only.

Examples (from the repository folder):

  python -m loss_lab.run --synthetic                               # known-truth data, default variants
  python -m loss_lab.run --synthetic --shift 0.4                    # with a break in the constant
  python -m loss_lab.run --csv my_data.csv --target mortgage_balance \\
      --drivers "FHPI.ION|dlog|L1" "FYPD.ION|dlog|L1" "FRMORT5Y.IC|diff|L2" "FLBR.ION|diff|L1" \\
      --exclude 2020Q1 2020Q2 2020Q3 2020Q4 2021Q1 2021Q2 --first-origin 2012Q4
  python -m loss_lab.run --synthetic --variants onestep/mse multi:8/mse onestep/huber onestep/pinball:0.9
  python -m loss_lab.run --synthetic --plugin examples/my_losses.py --variants onestep/mse multi:8/first_two

The FIRST variant is the baseline the others are compared with. Results go to --out (CSV).
"""
import argparse
import csv
import os
import runpy
import sys

import numpy as np

from . import backtest, data

DEFAULT = ["onestep/mse/none",          # OLS
           "multi:8/mse/none",          # same equation, judged on 8-quarter iterated paths
           "onestep/huber/none",        # outliers count linearly
           "onestep/mse/ridge:0.05",    # shrink drivers
           "onestep/mse/lasso:0.05",    # shrink and drop drivers
           "onestep/asym:3/none",       # under-prediction costs 3x
           "multi:8/pinball:0.1/none",  # lower edge of an 80% band
           "multi:8/pinball:0.9/none"]  # upper edge


def table(rows):
    keys = list(rows[0])
    fmt = [lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)] * len(keys)
    cells = [[f(r[k]) for f, k in zip(fmt, keys)] for r in rows]
    w = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    line = lambda xs: "  ".join(x.ljust(w[i]) if i == 0 else x.rjust(w[i]) for i, x in enumerate(xs))
    return "\n".join([line(keys)] + [line(c) for c in cells])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="known-truth data (data.synthetic)")
    src.add_argument("--csv", help="CSV with a date column, the target level and macro columns")
    ap.add_argument("--target"), ap.add_argument("--drivers", nargs="*", default=[])
    ap.add_argument("--target-transform", default="dlog", choices=["dlog", "diff"])
    ap.add_argument("--date-col", default="date"), ap.add_argument("--start")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--shift", type=float, default=0.0, help="synthetic: constant rises by this from 2/3 of sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="*", default=DEFAULT)
    ap.add_argument("--horizon", type=int, default=8), ap.add_argument("--first-origin")
    ap.add_argument("--free-rho", action="store_true", help="do not bound rho to (-0.99, 0.99)")
    ap.add_argument("--plugin", nargs="*", default=[], help="Python files that register() your own losses")
    ap.add_argument("--out", default="outputs/loss_lab")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.getcwd())
    for f in a.plugin:                       # each file calls losses.register(name, factory)
        runpy.run_path(f)

    if a.synthetic:
        T = 104
        d = data.synthetic(T, a.seed, shift_at=(2 * T // 3 if a.shift else None), shift=a.shift)
    else:
        d = data.from_csv(a.csv, a.target, a.drivers, a.date_col, a.target_transform, a.exclude, a.start)

    V, origins, E, G, notes = backtest.run(d, a.variants, a.horizon, a.first_origin, not a.free_rho)
    rows = backtest.summary(V, E, G, a.horizon)
    print(f"Target {d.target} ({d.transform}, percent): {len(d.y)} quarters {d.dates[0]}..{d.dates[-1]}; "
          f"drivers: {', '.join(d.drivers) or 'none'}")
    print(f"Backtest: {len(origins)} origins {d.dates[origins[0]]}..{d.dates[origins[-1]]}, horizon {a.horizon}\n")
    print("Cumulative error (% of the balance for dlog targets); lower MAE is better, bias < 0 = under-predicts")
    print(table(rows))
    bad = [v.spec for v in V if not all(notes[v.spec])]
    if bad:
        print(f"\nDid not fully converge at some origins: {', '.join(bad)} (see max_iter in optim.fit)")

    # parameters on the full sample: what each loss changes
    end = len(d.y) - 1
    ref = next((v for v in V if hasattr(v, "model") and hasattr(v.model, "names")), None)
    names = ref.model.names(d) if ref else []
    coef = []
    for v in V:                                    # trees and networks have no coefficients to list
        if hasattr(v, "model") and hasattr(v.model, "names") and v.model.names(d) == names:
            coef.append({"variant": v.spec, **dict(zip(names, v.fit(d, end).theta))})
        else:
            coef.append({"variant": v.spec, **{n: float("nan") for n in names}})
    if d.truth:
        coef.append({"variant": "TRUE (synthetic)", **d.truth})
    print("\nParameters on all history (drivers per 1 sd, in pp of quarterly growth):")
    print(table(coef))

    os.makedirs(a.out, exist_ok=True)
    for name, rs in (("summary.csv", rows), ("parameters.csv", coef)):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader(), w.writerows(rs)
    with open(os.path.join(a.out, "errors_by_origin.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "origin"] + [f"h{h}" for h in range(1, a.horizon + 1)])
        for v in V:
            for i, o in enumerate(origins):
                w.writerow([v.spec, d.dates[o]] + [f"{x:.5f}" for x in E[v.spec][i]])
    print(f"\nFiles in {a.out}/")


if __name__ == "__main__":
    main()
