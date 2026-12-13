"""
Adjusted random forest and gradient boosting to work with Varun's 
common.run_model.
"""
import argparse
import json
import time
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from common import (COMPOUND_COLORS, COMPOUND_LS, COMPOUNDS, FEATURES, GROUP,
                    PHASES, RESULTS_DIR, SERIES_COLORS, TARGET, TEST_SEASONS,
                    load_data, nonlinear_models,
                    permutation_importance_table, run_model, save_fig)

matplotlib.use("Agg")
plt.rcParams.update({
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "white", "grid.linewidth": 0.8,
})
PALETTE = SERIES_COLORS + ["red", "gray", "yellow", "cyan"]
LINEAR_REFERENCE = ["linear_baseline", "linear_ridge"]


def fig_feature_importance(name, search, test, color):
    # Creates a feature importance grid for the given model
    imp = permutation_importance_table(search, test)
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.head(10)[::-1].plot.barh(ax=ax, color=color)
    ax.set_xlabel("MAE increase when permuted (s)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{name}: permutation importance (TEST)")
    save_fig(fig, f"{name}_feature_importance")
    plt.close(fig)
    print("  permutation importance (test, MAE increase):")
    print(imp.head(10).round(4).to_string())


def fig_pred_vs_actual(name, res, test):
    # Plots the predicted lap time (normalized) against the actual lap time
    y, p = test[TARGET].to_numpy(), res["y_pred"]
    fig, ax = plt.subplots(figsize=(6, 4))
    hb = ax.hexbin(y, p, gridsize=60, cmap="Blues", mincnt=1, bins="log")
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax.plot(lim, lim, color="gray", lw=1.5, ls="--", label="perfect prediction")
    o = res["overall"]
    ax.set(xlabel="actual LapTimeNorm (s)", ylabel="predicted LapTimeNorm (s)",
           title=f"{name}: predicted vs actual, TEST {TEST_SEASONS[0]}\n"
                 f"MAE {o['mae']:.4f} s   RMSE {o['rmse']:.4f} s   R$^2$ {o['r2']:.4f}")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False)
    fig.colorbar(hb, ax=ax, label="laps per cell (log)")
    save_fig(fig, f"{name}_pred_vs_actual")
    plt.close(fig)


def fig_mae_by_group(results):
    # Plots the MAE grouped by the model type (baseline, ridge, rf, gb)
    series = {}
    for n in LINEAR_REFERENCE:
        p = RESULTS_DIR / f"{n}.json"
        if p.exists():
            series[n.replace("linear_", "")] = json.load(open(p))
    series.update(results)
    names = list(series)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, key, levels, title in [(axes[0], "by_compound", COMPOUNDS, "By compound"),
                                   (axes[1], "by_phase", PHASES, "By stint phase")]:
        x = np.arange(len(levels))
        w = 0.8 / len(names)
        for k, n in enumerate(names):
            vals = [series[n][key].get(lv, {}).get("mae", np.nan) for lv in levels]
            bars = ax.bar(x + (k - (len(names) - 1) / 2) * w, vals, w - 0.02,
                          color=PALETTE[k % len(PALETTE)], label=n)
            ax.bar_label(bars, fmt="%.2f", fontsize=6, color="#191919", padding=2)
        ax.set_xticks(x, levels)
        ax.set_title(f"{title} (TEST {TEST_SEASONS[0]})")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE (s)")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig(fig, "tree_mae_by_compound_phase")
    plt.close(fig)


def degradation_curves(search, train, n_sample=2000):
    # Creates degradation curves based on the training data (1-95th percentile).
    # for each compound and age (a):
    #   1. select a random training sample
    #   2. set compount (c) and age (a)
    #   3. average model's prediction across samples
    #   4. subtract prediction value when a = 1 from curve
    sample = train[FEATURES].sample(min(n_sample, len(train)), random_state=0)
    out = {}
    for c in COMPOUNDS:
        cap = int(train.loc[train.Compound == c, "TyreLife"].quantile(0.95))
        ages = np.arange(1, cap + 1)
        frames = []
        for a in ages:
            f = sample.copy()
            f["Compound"], f["TyreLife"] = c, a
            frames.append(f)
        pred = search.predict(pd.concat(frames, ignore_index=True))
        curve = pred.reshape(len(ages), len(sample)).mean(axis=1)
        out[c] = (ages, curve - curve[0])
    return out


def fig_degradation_curves(name, curves):
    # Adds degradation curves for the given nonlinear model(s)
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, (ages, y) in curves.items():
        ax.plot(ages, y, color=COMPOUND_COLORS[c], ls=COMPOUND_LS[c], lw=2, label=c)
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Predicted lap time vs fresh tyre (s)")
    ax.set_title(f"{name}: degradation curve (partial dependence, TRAIN sample)")
    ax.legend(frameon=False)
    save_fig(fig, f"{name}_degradation_curves")
    plt.close(fig)


def curve_slopes(curves):
    return {c: float(np.polyfit(*curves[c], 1)[0]) for c in COMPOUNDS}


def bootstrap_rates(search, train, n_boot, n_jobs=-1):
    # Computes the partial-dependence sloper for each compound by resampling
    # the training data with replacement and fitting a clone of the pipeline
    idx_by_race = {r: g.index.to_numpy() for r, g in train.groupby(GROUP)}
    races = np.array(list(idx_by_race))

    def one(seed):
        rng = np.random.default_rng(seed)
        draw = rng.choice(races, size=len(races), replace=True)
        rows = np.concatenate([idx_by_race[r] for r in draw])
        b = train.loc[rows]
        m = clone(search.best_estimator_).fit(b[FEATURES], b[TARGET])
        return curve_slopes(degradation_curves(m, train))

    draws = Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in range(n_boot))
    return {c: np.array([d[c] for d in draws]) for c in COMPOUNDS}


def fig_degradation_rates(curves, boot=None):
    # Plots the degradation curves for each model and compound with 95%
    # confidence interval
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(COMPOUNDS))
    n = len(curves)
    for k, (name, curves_) in enumerate(curves.items()):
        est = np.array(list(curve_slopes(curves_).values()))
        pos = x + (k - (n - 1) / 2) * 0.15
        color = PALETTE[k % len(PALETTE)]
        if boot and name in boot:
            lo = np.array([np.percentile(boot[name][c], 2.5) for c in COMPOUNDS])
            hi = np.array([np.percentile(boot[name][c], 97.5) for c in COMPOUNDS])
            ax.vlines(pos, lo, hi, color=color, lw=2)
            ax.hlines(lo, pos - 0.02, pos + 0.02, color=color, lw=2)
            ax.hlines(hi, pos - 0.02, pos + 0.02, color=color, lw=2)
            ax.plot(pos, est, "o", ms=8, color=color, label=name)
        else:
            ax.plot(pos, est, "o", ms=8, color=color, label=name)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xticks(x, COMPOUNDS)
    ax.grid(axis="x", visible=False)
    if boot:
        n_b = len(next(iter(next(iter(boot.values())).values())))
        sub = f"point = fit on all TRAIN, bar = 95% race-bootstrap CI ({n_b} draws)"
    else:
        sub = "slope of partial-dependence curve; no confidence interval"
    ax.set(ylabel="degradation (s per lap of tyre age)",
           title=f"Model-implied degradation rate by compound (TRAIN 2022-2024)\n{sub}")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "tree_degradation_rates")
    plt.close(fig)


class SavedModel:
    def __init__(self, estimator):
        self.best_estimator_ = estimator

    def predict(self, X):
        return self.best_estimator_.predict(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--variant", choices=["original", "tuned", "both"])
    ap.add_argument("--use-saved", action="store_true",
                    help="skip tuning: refit each model with best_params from "
                         "results/<name>.json (must already exist)")
    args = ap.parse_args()
    variants = ["original", "tuned"] if args.variant == "both" else [args.variant]

    train, test = load_data()
    print(f"Training laps: {len(train)}")
    print(f"Testing laps: {len(test)}")

    results, curves, boot = {}, {}, {}
    i = 0
    for variant in variants:
        for name, (pipe, space) in nonlinear_models(variant).items():
            t0 = time.time()
            if args.use_saved:
                path = RESULTS_DIR / f"{name}.json"
                if not path.exists():
                    print(f"Skipping {name} because {path} DNE")
                    continue
                saved = json.load(open(path))
                est = pipe.set_params(**saved["best_params"]).fit(
                    train[FEATURES], train[TARGET])
                search = SavedModel(est)
                y_pred = est.predict(test[FEATURES])
                res = {**saved, "y_pred": y_pred}
                mae = float(np.abs(test[TARGET].to_numpy() - y_pred).mean())
                print(f"\n{name} [{variant}, saved config]")
                print(f"refit test MAE {mae:.4f} (saved {saved['overall']['mae']:.4f})")
                print(f"{time.time() - t0:.0f}s")
                print(f"best params: {saved['best_params']}")
            else:
                search, res = run_model(name, pipe, space, train, test,
                                        n_iter=args.n_iter, cv_scheme="race")
                o = res["overall"]
                print(f"n{name} [{variant}]: ")
                print(f"CV MAE {res['cv_mae']:.4f} (+/- {res['cv_mae_std']:.4f}")
                print(f"test MAE {o['mae']:.4f}")
                print(f"RMSE {o['rmse']:.4f} ")
                print(f"R2 {o['r2']:.4f}")
                print(f"{time.time() - t0:.0f}s")
                print(f"best params: {res['best_params']}")

            fig_feature_importance(name, search, test, PALETTE[i % len(PALETTE)])
            fig_pred_vs_actual(name, res, test)
            curves_ = degradation_curves(search, train)
            fig_degradation_curves(name, curves_)
            results[name], curves[name] = res, curves_
            t1 = time.time()
            boot[name] = bootstrap_rates(search, train, 200, -1)
            i += 1

    fig_mae_by_group(results)
    fig_degradation_rates(curves, boot or None)
    RESULTS_DIR.mkdir(exist_ok=True)
    fn = RESULTS_DIR / "tree_degradation_boot.json"
    with open(fn, "w") as f:
        json.dump({n: {c: {"est": curve_slopes(curves[n])[c],
                           "ci_low": float(np.percentile(v[c], 2.5)),
                           "ci_high": float(np.percentile(v[c], 97.5))}
                       for c in COMPOUNDS} for n, v in boot.items()}, f, indent=2)


if __name__ == "__main__":
    main()
    print("done")
