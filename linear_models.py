"""
Linear models for F1 lap-time prediction (EECE5644 term project).

Uses the shared setup in common.py: TRAIN = 2022-2024 (grouped CV by RaceID
for tuning), TEST = 2025 (predicted once).

Models
  linear_baseline     mean TRAIN LapTimeNorm per compound
  linear_ridge        all features + Compound x TyreLife interaction
  linear_lasso        same features, L1 penalty
  linear_ridge_spline ridge with RaceProgress through a SplineTransformer
                      (fuel check: does a non-linear fuel curve change the
                      degradation rates?)

Degradation rate per compound = d LapTimeNorm / d TyreLife in s/lap, in
original units (scaling undone), with a bootstrap 95% CI from resampling
TRAIN races (alpha fixed at the tuned value).

Outputs: results/linear_*.json, figures/linear_*.png
Run from the project root:  python linear_models.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from common import (COMPOUNDS, FEATURES, GROUP, NUM_FEATURES, PHASES, RESULTS_DIR,
                    SERIES_COLORS, TARGET, load_data, make_preprocessor,
                    run_model, save_fig)

N_BOOT = 1000
SEED = 0
RIDGE_ALPHAS = np.logspace(-3, 4, 15)
LASSO_ALPHAS = np.logspace(-4, -1, 7)   # 1e-5 does not converge (~unpenalized)
SPLINE_KNOTS = [3, 4, 6, 8]


# ---------------------------------------------------------------- models

class CompoundMeanRegressor(RegressorMixin, BaseEstimator):
    """Baseline: predicts the mean training target of the lap's compound."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.global_mean_ = float(y.mean())
        self.means_ = {c: float(y[(X["Compound"] == c).to_numpy()].mean())
                       for c in X["Compound"].unique()}
        return self

    def predict(self, X):
        return X["Compound"].map(self.means_).fillna(self.global_mean_).to_numpy()


def compound_tyrelife(X):
    """TyreLife on each compound as its own column (0 on other compounds)."""
    return np.column_stack([(X["Compound"] == c).to_numpy() * X["TyreLife"].to_numpy()
                            for c in COMPOUNDS])


def _inter_names(transformer, input_features):
    return np.array([f"TyreLife_x_{c}" for c in COMPOUNDS], dtype=object)


def interaction_block():
    return ("inter", Pipeline([
        ("x", FunctionTransformer(compound_tyrelife, feature_names_out=_inter_names)),
        ("scale", StandardScaler()),
    ]), ["Compound", "TyreLife"])


def linear_pipeline(model, spline_fuel=False):
    if spline_fuel:
        num = [c for c in NUM_FEATURES if c != "RaceProgress"]
        extra = [interaction_block(),
                 ("spline", SplineTransformer(n_knots=6, degree=3), ["RaceProgress"])]
    else:
        num, extra = NUM_FEATURES, [interaction_block()]
    return Pipeline([("prep", make_preprocessor(num=num, extra=extra)),
                     ("model", model)])


# ---------------------------------------------------------------- degradation

def degradation_rates(pipe):
    """Per-compound TyreLife slope (s/lap) in original units from a fitted pipeline."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    coef = dict(zip(prep.get_feature_names_out(), model.coef_))
    num_scaler = prep.named_transformers_["num"]
    tl_sd = num_scaler.scale_[list(num_scaler.feature_names_in_).index("TyreLife")]
    inter_sd = prep.named_transformers_["inter"].named_steps["scale"].scale_
    return {c: coef["num__TyreLife"] / tl_sd + coef[f"inter__TyreLife_x_{c}"] / inter_sd[i]
            for i, c in enumerate(COMPOUNDS)}


def _boot_once(template, X, y, race_idx, rng_seed):
    rng = np.random.default_rng(rng_seed)
    races = rng.integers(0, len(race_idx), len(race_idx))
    idx = np.concatenate([race_idx[r] for r in races])
    pipe = clone(template).fit(X.iloc[idx], y.iloc[idx])
    return degradation_rates(pipe)


def bootstrap_rates(template, train, n_boot=N_BOOT, seed=SEED):
    """Resample TRAIN races with replacement, refit, return 95% CIs per compound."""
    race_idx = list(train.groupby(GROUP).indices.values())
    seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    draws = Parallel(n_jobs=-1)(
        delayed(_boot_once)(template, train[FEATURES], train[TARGET], race_idx, int(s))
        for s in seeds)
    out = {}
    for c in COMPOUNDS:
        v = np.array([d[c] for d in draws])
        out[c] = {"ci_low": float(np.percentile(v, 2.5)),
                  "ci_high": float(np.percentile(v, 97.5)),
                  "boot_sd": float(v.std(ddof=1))}
    return out


# ---------------------------------------------------------------- figures

def fig_pred_vs_actual(name, res, test):
    y, p = test[TARGET].to_numpy(), res["y_pred"]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    hb = ax.hexbin(y, p, gridsize=60, cmap="Blues", mincnt=1, bins="log")
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax.plot(lim, lim, color="#666666", lw=1.5, ls="--", label="perfect prediction")
    o = res["overall"]
    ax.set(xlabel="actual LapTimeNorm (s)", ylabel="predicted LapTimeNorm (s)",
           title=f"{name}: predicted vs actual, TEST 2025\n"
                 f"MAE {o['mae']:.3f} s   RMSE {o['rmse']:.3f} s   R$^2$ {o['r2']:.3f}")
    ax.set_aspect("equal"); ax.legend(loc="upper left", frameon=False)
    fig.colorbar(hb, ax=ax, label="laps per cell (log)")
    save_fig(fig, "linear_pred_vs_actual")
    plt.close(fig)


def fig_mae_by_group(results):
    names = ["linear_baseline", "linear_ridge", "linear_lasso"]
    labels = ["baseline", "ridge", "lasso"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, key, levels, title in [(axes[0], "by_compound", COMPOUNDS, "By compound"),
                                   (axes[1], "by_phase", PHASES, "By stint phase")]:
        x = np.arange(len(levels)); w = 0.26
        for k, (n, lab) in enumerate(zip(names, labels)):
            vals = [results[n][key][lv]["mae"] for lv in levels]
            bars = ax.bar(x + (k - 1) * w, vals, w - 0.02, color=SERIES_COLORS[k], label=lab)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, color="#191919", padding=2)
        ax.set_xticks(x, levels); ax.set_title(f"{title} (TEST 2025)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE (s)")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig(fig, "linear_mae_by_compound_phase")
    plt.close(fig)


def fig_degradation(rates):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(COMPOUNDS))
    for k, (variant, lab, mk) in enumerate([("linear_fuel", "ridge, linear fuel", "o"),
                                            ("spline_fuel", "ridge, spline fuel", "s")]):
        r = rates[variant]
        est = np.array([r[c]["rate"] for c in COMPOUNDS])
        lo = est - np.array([r[c]["ci_low"] for c in COMPOUNDS])
        hi = np.array([r[c]["ci_high"] for c in COMPOUNDS]) - est
        ax.errorbar(x + (k - 0.5) * 0.18, est, yerr=[lo, hi], fmt=mk, ms=8, lw=2,
                    capsize=4, color=SERIES_COLORS[k], label=lab)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xticks(x, COMPOUNDS)
    ax.set(ylabel="degradation (s per lap of tyre age)",
           title="Degradation rate by compound (TRAIN 2022-2024)\n"
                 f"point = fit on all TRAIN, bar = 95% race-bootstrap CI ({N_BOOT} draws)")
    ax.legend(frameon=False)
    save_fig(fig, "linear_degradation_rates")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
    train, test = load_data()
    print(f"TRAIN {len(train)} laps / {train[GROUP].nunique()} races, "
          f"TEST {len(test)} laps / {test[GROUP].nunique()} races\n")

    runs = {
        "linear_baseline": (CompoundMeanRegressor(), {}),
        "linear_ridge": (linear_pipeline(Ridge()), {"model__alpha": RIDGE_ALPHAS}),
        "linear_lasso": (linear_pipeline(Lasso(max_iter=20000)),
                         {"model__alpha": LASSO_ALPHAS}),
        "linear_ridge_spline": (linear_pipeline(Ridge(), spline_fuel=True),
                                {"model__alpha": RIDGE_ALPHAS,
                                 "prep__spline__n_knots": SPLINE_KNOTS}),
    }
    searches, results = {}, {}
    for name, (pipe, grid) in runs.items():
        searches[name], results[name] = run_model(name, pipe, grid, train, test)
        r = results[name]
        print(f"{name:22s} best={r['best_params']}  CV MAE={r['cv_mae']:.4f}  "
              f"test MAE={r['overall']['mae']:.4f}")
        for gname, grid_vals in grid.items():   # warn if the optimum is on the grid edge
            best = r["best_params"][gname]
            if best in (grid_vals[0], grid_vals[-1]):
                print(f"   note: {gname}={best} is at the edge of its grid")

    # Degradation rates, linear vs spline fuel
    rates = {}
    for variant, name in [("linear_fuel", "linear_ridge"), ("spline_fuel", "linear_ridge_spline")]:
        best = searches[name].best_estimator_
        point = degradation_rates(best)
        ci = bootstrap_rates(best, train)
        rates[variant] = {c: {"rate": float(point[c]), **ci[c]} for c in COMPOUNDS}
        rates[variant]["test_mae"] = results[name]["overall"]["mae"]
        order = sorted(COMPOUNDS, key=lambda c: -point[c])
        rates[variant]["order_fastest_to_slowest_degradation"] = order
    hs = {v: "hard > soft" if rates[v]["HARD"]["rate"] > rates[v]["SOFT"]["rate"]
          else "soft > hard" for v in rates}
    rates["hard_soft_ordering"] = hs
    rates["hard_soft_ordering_changes"] = hs["linear_fuel"] != hs["spline_fuel"]

    print("\nDegradation rates (s/lap, 95% race-bootstrap CI):")
    for v in ("linear_fuel", "spline_fuel"):
        print(f"  {v} (test MAE {rates[v]['test_mae']:.4f}):")
        for c in COMPOUNDS:
            r = rates[v][c]
            print(f"    {c:6s} {r['rate']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    print("  hard/soft ordering:", hs, "| changes:", rates["hard_soft_ordering_changes"])

    # Lasso: zeroed features
    lasso = searches["linear_lasso"].best_estimator_
    names = lasso.named_steps["prep"].get_feature_names_out()
    coef = lasso.named_steps["model"].coef_
    zeroed = [n for n, c in zip(names, coef) if c == 0]
    print(f"\nLasso (alpha={lasso.named_steps['model'].alpha:g}) zeroed "
          f"{len(zeroed)} of {len(names)} features:", zeroed)

    # Summary + figures
    table = [{"model": n, "cv_mae": r["cv_mae"], "test_mae": r["overall"]["mae"],
              "test_rmse": r["overall"]["rmse"], "test_r2": r["overall"]["r2"],
              "best_params": r["best_params"]} for n, r in results.items()]
    best_name = min(["linear_ridge", "linear_lasso", "linear_ridge_spline"],
                    key=lambda n: results[n]["cv_mae"])   # chosen on CV, not TEST
    summary = {"table": table, "best_linear_by_cv": best_name,
               "degradation_rates": rates,
               "lasso": {"alpha": float(lasso.named_steps["model"].alpha),
                         "zeroed_features": zeroed, "n_features": len(names)}}
    with open(RESULTS_DIR / "linear_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    fig_pred_vs_actual(best_name, results[best_name], test)
    fig_mae_by_group(results)
    fig_degradation(rates)

    print("\nmodel                  | CV MAE | test MAE | test RMSE | test R^2")
    for t in table:
        print(f"{t['model']:22s} | {t['cv_mae']:.4f} | {t['test_mae']:.4f}   | "
              f"{t['test_rmse']:.4f}    | {t['test_r2']:.4f}")
    print(f"best linear model by CV MAE: {best_name}")


if __name__ == "__main__":
    main()
