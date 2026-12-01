"""
(claude)
Tune random forest and gradient boosting to predict lap-time delta, and
save everything needed to report the results later.
 
Target: lap_delta_pct (lap time as % off the race's median green-flag lap).
Tuning: RandomizedSearchCV + GroupKFold, one group per race. The best models
are then scored once on a held-out later season.
 
Each run writes to  results/<run_id>/  :
    run.log                          full console output
    config.json                      args, versions, data hash, search spaces, timings
    summary.csv / summary.json       one row per model (CV + test metrics, baseline)
    cv_folds.csv                     which races were held out in each CV fold
    <model>_cv_results.csv           EVERY candidate: params, per-fold MAE, train MAE, fit time
    <model>_best_params.json
    <model>_model.joblib             fitted best pipeline (reload with joblib.load)
    <model>_test_predictions.csv     every test lap: truth, prediction, residual, error in s
    <model>_permutation_importance.csv
    <model>_test_by_{race,compound,tyre_age,team,track_state}.csv
    plots/*.png                      pred-vs-actual, importance, MAE by tyre age, param scatter
and appends the summary rows to  results/all_runs.csv  so runs can be compared.
 
Usage:
    python tune_lap_models.py --train-year 2022 --test-year 2023 --tag baseline
"""
 
import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
 
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
 
TARGET = "lap_delta_pct"
 
NUM_COLS = ["lap_number", "laps_remaining", "stint", "tyre_life", "fresh_tyre",
            "position", "yellow", "safety_car", "vsc", "red_flag",
            "air_temp", "track_temp", "humidity", "wind_speed", "rainfall",
            # pre-race context, joined from the race-level dataset
            "grid_position", "quali_gap_to_pole_pct", "pitlane_start"]
CAT_COLS = ["compound", "team", "circuit"]
FEATURES = NUM_COLS + CAT_COLS
 
 
def make_prep():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CAT_COLS),
    ])
 
 
RF_SPACE = {
    "model__n_estimators": randint(150, 400),
    "model__max_depth": [None, 10, 14, 20],
    "model__min_samples_leaf": randint(5, 60),
    "model__max_features": ["sqrt", 0.3, 0.5, 0.8],
}
HGB_SPACE = {
    "model__learning_rate": loguniform(0.01, 0.3),
    "model__max_iter": randint(100, 600),
    "model__max_depth": [None, 4, 6, 8],
    "model__max_leaf_nodes": randint(8, 64),
    "model__min_samples_leaf": randint(20, 200),
    "model__l2_regularization": loguniform(1e-3, 10),
}
 
 
# ----------------------------------------------------------------- helpers
class Tee:
    """Write console output to several streams (screen + run.log)."""
    def __init__(self, *streams):
        self.streams = streams
 
    def write(self, s):
        for st in self.streams:
            st.write(s)
 
    def flush(self):
        for st in self.streams:
            st.flush()
 
 
def _js(o):
    """JSON fallback for numpy types and anything else odd."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
 
 
def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_js)
 
 
def describe_space(space):
    out = {}
    for k, v in space.items():
        if hasattr(v, "dist"):  # frozen scipy distribution
            out[k] = f"{v.dist.name}{tuple(v.args)}"
        else:
            out[k] = repr(v)
    return out
 
 
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
 
 
def metrics(y, p):
    err = p - y
    return {
        "mae_pct": float(np.mean(np.abs(err))),
        "rmse_pct": float(np.sqrt(np.mean(err ** 2))),
        "median_ae_pct": float(np.median(np.abs(err))),
        "r2": float(r2_score(y, p)),
        "bias_pct": float(np.mean(err)),
    }
 
 
def breakdown(pred, by):
    return (pred.groupby(by, observed=True)
            .agg(n=("abs_err_pct", "size"),
                 mae_pct=("abs_err_pct", "mean"),
                 baseline_mae_pct=("abs_err_baseline_pct", "mean"),
                 mae_s=("abs_err_s", "mean"),
                 bias_pct=("residual_pct", "mean"))
            .reset_index())
 
 
def load(args):
    laps = pd.read_csv(args.laps)
    race = pd.read_csv(args.race)[["year", "round", "driver", "grid_position",
                                   "quali_gap_to_pole_pct", "pitlane_start"]]
    df = laps.merge(race, on=["year", "round", "driver"], how="left")
    n_raw = len(df)
 
    keep = (df["is_inlap"] == 0) & (df["is_outlap"] == 0) & df[TARGET].notna()
    if not args.include_inaccurate:
        keep &= df["is_accurate"] == 1
    df = df[keep].reset_index(drop=True)
    df["race_id"] = df["year"] * 100 + df["round"]
    return df, {"rows_raw": int(n_raw), "rows_after_filter": int(len(df))}
 
 
def make_plots(name, pred, imp, by_age, cvres, plot_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed; skipping plots")
        return
 
    # 1. predicted vs actual
    fig, ax = plt.subplots(figsize=(5.5, 5))
    lo, hi = np.percentile(pred["y_true"], [1, 99])
    hb = ax.hexbin(pred["y_true"], pred["y_pred"], gridsize=50,
                   extent=(lo, hi, lo, hi), mincnt=1)
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel("actual lap delta (%)")
    ax.set_ylabel("predicted lap delta (%)")
    ax.set_title(f"{name}: predicted vs actual (test)")
    fig.colorbar(hb, ax=ax, label="laps")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{name}_pred_vs_actual.png", dpi=150)
    plt.close(fig)
 
    # 2. permutation importance
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set_xlabel("MAE increase when shuffled (% points)")
    ax.set_title(f"{name}: permutation importance (test)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{name}_permutation_importance.png", dpi=150)
    plt.close(fig)
 
    # 3. MAE by tyre age, model vs baseline
    fig, ax = plt.subplots(figsize=(6, 4))
    x = by_age["tyre_age_bin"].astype(str)
    ax.plot(x, by_age["mae_pct"], marker="o", label=name)
    ax.plot(x, by_age["baseline_mae_pct"], marker="o", ls="--", label="baseline")
    ax.set_xlabel("tyre age (laps)")
    ax.set_ylabel("MAE (% of lap time)")
    ax.set_title(f"{name}: test MAE by tyre age")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / f"{name}_mae_by_tyre_age.png", dpi=150)
    plt.close(fig)
 
    # 4. each hyperparameter vs CV MAE
    pcols = [c for c in cvres.columns if c.startswith("param_model__")]
    num = {c: pd.to_numeric(cvres[c], errors="coerce") for c in pcols}
    num = {c: v for c, v in num.items() if v.notna().any()}
    if num:
        n = len(num)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows),
                                 squeeze=False)
        for ax, (c, v) in zip(axes.ravel(), num.items()):
            ax.scatter(v, cvres["cv_mae_mean"], s=18)
            ax.set_xlabel(c.replace("param_model__", ""))
            ax.set_ylabel("CV MAE (%)")
            if c.endswith("learning_rate") or c.endswith("l2_regularization"):
                ax.set_xscale("log")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.suptitle(f"{name}: hyperparameter vs CV MAE")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{name}_param_scatter.png", dpi=150)
        plt.close(fig)
 
 
# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", default="data/f1_laps.csv")
    ap.add_argument("--race", default="data/f1_dataset.csv")
    ap.add_argument("--train-year", type=int, default=2022)
    ap.add_argument("--test-year", type=int, default=2023)
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="label for this run")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--include-inaccurate", action="store_true",
                    help="keep laps FastF1 flags as not accurate (e.g. SC laps)")
    args = ap.parse_args()
 
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.tag:
        run_id += f"_{args.tag}"
    base_dir = Path(args.out_dir)
    run_dir = base_dir / run_id
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
 
    logfile = open(run_dir / "run.log", "w")
    sys.stdout = Tee(sys.__stdout__, logfile)
    print(f"Run {run_id} -> {run_dir}")
 
    df, counts = load(args)
    train = df[df['year'].isin([2022, 2023])]
    test = df[df.year == 2024]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    groups = train["race_id"]
    print(f"train laps: {len(train)} ({groups.nunique()} races), "
          f"test laps: {len(test)} ({test.race_id.nunique()} races)")
    disrupted_share = float(
        train[["yellow", "safety_car", "vsc"]].any(axis=1).mean())
    print(f"share of train laps under yellow/SC/VSC: {disrupted_share:.3f}")
 
    # Which races are held out in each CV fold
    cv = GroupKFold(n_splits=args.n_splits)
    fold_rows = []
    for i, (_, va) in enumerate(cv.split(X_train, y_train, groups)):
        for rid in sorted(groups.iloc[va].unique()):
            fold_rows.append({"fold": i, "race_id": int(rid)})
    pd.DataFrame(fold_rows).to_csv(run_dir / "cv_folds.csv", index=False)
 
    models = {
        "random_forest": (RandomForestRegressor(random_state=args.seed, n_jobs=1),
                          RF_SPACE),
        "grad_boosting": (HistGradientBoostingRegressor(random_state=args.seed),
                          HGB_SPACE),
    }
 
    config = {
        "run_id": run_id,
        "tag": args.tag,
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "args": vars(args),
        "target": TARGET,
        "features_numeric": NUM_COLS,
        "features_categorical": CAT_COLS,
        "search_spaces": {n: describe_space(s) for n, (_, s) in models.items()},
        "versions": {"python": platform.python_version(),
                     "sklearn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "data": {
            "laps_file": args.laps, "laps_sha256": file_sha256(args.laps),
            "race_file": args.race, "race_sha256": file_sha256(args.race),
            **counts,
            "train_laps": int(len(train)), "test_laps": int(len(test)),
            "train_races": int(groups.nunique()),
            "test_races": int(test.race_id.nunique()),
            "train_disrupted_lap_share": disrupted_share,
        },
    }
 
    # Baseline: always predict the training median
    base = DummyRegressor(strategy="median").fit(X_train, y_train)
    base_pred = base.predict(X_test)
    base_m = metrics(y_test.values, base_pred)
    config["baseline_test_metrics"] = base_m
    print(f"\nbaseline (train median) test MAE: {base_m['mae_pct']:.3f} %")
    save_json(config, run_dir / "config.json")
 
    t_all = time.time()
    summary = []
    for name, (est, space) in models.items():
        print(f"\n=== {name} ===")
        t0 = time.time()
        pipe = Pipeline([("prep", make_prep()), ("model", est)])
        search = RandomizedSearchCV(
            pipe, space, n_iter=args.n_iter,
            scoring="neg_mean_absolute_error", cv=cv,
            n_jobs=-1, random_state=args.seed, refit=True,
            return_train_score=True, error_score="raise")
        search.fit(X_train, y_train, groups=groups)
        search_s = time.time() - t0
 
        # ---- every candidate, in positive-MAE units
        res = pd.DataFrame(search.cv_results_)
        res["params_json"] = res["params"].apply(
            lambda d: json.dumps(d, default=_js))
        res = res.drop(columns="params")
        res["cv_mae_mean"] = -res["mean_test_score"]
        res["cv_mae_std"] = res["std_test_score"]
        res["train_mae_mean"] = -res["mean_train_score"]
        res["overfit_gap"] = res["cv_mae_mean"] - res["train_mae_mean"]
        for i in range(args.n_splits):
            res[f"fold{i}_mae"] = -res[f"split{i}_test_score"]
        res = res.sort_values("rank_test_score")
        res.to_csv(run_dir / f"{name}_cv_results.csv", index=False)
        save_json({"best_params": search.best_params_,
                   "best_cv_mae_pct": float(-search.best_score_)},
                  run_dir / f"{name}_best_params.json")
        joblib.dump(search.best_estimator_, run_dir / f"{name}_model.joblib")
 
        # ---- test predictions and metrics
        p = search.predict(X_test)
        m = metrics(y_test.values, p)
        pred = test[["race_id", "year", "round", "event", "circuit", "driver",
                     "team", "lap_number", "stint", "compound", "tyre_life",
                     "position"]].copy()
        pred["y_true"] = y_test.values
        pred["y_pred"] = p
        pred["residual_pct"] = p - y_test.values
        pred["abs_err_pct"] = np.abs(pred["residual_pct"])
        pred["abs_err_baseline_pct"] = np.abs(base_pred - y_test.values)
        if "race_median_green_s" in test.columns:
            pred["abs_err_s"] = (pred["abs_err_pct"] / 100
                                 * test["race_median_green_s"].values)
        else:
            pred["abs_err_s"] = np.nan
        pred["disrupted"] = (test[["yellow", "safety_car", "vsc", "red_flag"]]
                             .any(axis=1).astype(int).values)
        pred["track_state"] = np.where(pred["disrupted"] == 1,
                                       "yellow/SC/VSC/red", "green")
        pred["tyre_age_bin"] = pd.cut(
            pred["tyre_life"], bins=[0, 5, 10, 15, 20, 25, 30, 40, 100],
            include_lowest=True).astype(str)
        pred.to_csv(run_dir / f"{name}_test_predictions.csv", index=False)
 
        by_age = breakdown(pred, "tyre_age_bin")
        by_age["_order"] = by_age["tyre_age_bin"].str.extract(r"\(?\[?(-?[\d.]+)",
                                                              expand=False).astype(float)
        by_age = by_age.sort_values("_order").drop(columns="_order")
        breakdown(pred, ["race_id", "event"]).to_csv(
            run_dir / f"{name}_test_by_race.csv", index=False)
        breakdown(pred, "compound").to_csv(
            run_dir / f"{name}_test_by_compound.csv", index=False)
        by_age.to_csv(run_dir / f"{name}_test_by_tyre_age.csv", index=False)
        breakdown(pred, "team").to_csv(
            run_dir / f"{name}_test_by_team.csv", index=False)
        breakdown(pred, "track_state").to_csv(
            run_dir / f"{name}_test_by_track_state.csv", index=False)
 
        # ---- permutation importance on the test set
        pi = permutation_importance(
            search.best_estimator_, X_test, y_test, n_repeats=5,
            scoring="neg_mean_absolute_error", n_jobs=-1,
            random_state=args.seed)
        imp = (pd.DataFrame({"feature": FEATURES,
                             "importance_mean": pi.importances_mean,
                             "importance_std": pi.importances_std})
               .sort_values("importance_mean", ascending=False))
        imp.to_csv(run_dir / f"{name}_permutation_importance.csv", index=False)
 
        make_plots(name, pred, imp, by_age, res, plot_dir)
 
        best_i = search.best_index_
        row = {
            "run_id": run_id, "tag": args.tag, "model": name,
            "n_iter": args.n_iter, "n_splits": args.n_splits,
            "cv_mae_pct": float(-search.best_score_),
            "cv_mae_std": float(search.cv_results_["std_test_score"][best_i]),
            "train_mae_pct": float(-search.cv_results_["mean_train_score"][best_i]),
            "test_mae_pct": m["mae_pct"], "test_rmse_pct": m["rmse_pct"],
            "test_median_ae_pct": m["median_ae_pct"], "test_r2": m["r2"],
            "test_bias_pct": m["bias_pct"],
            "test_mae_s": float(pred["abs_err_s"].mean()),
            "baseline_test_mae_pct": base_m["mae_pct"],
            "improvement_vs_baseline_pct":
                100 * (1 - m["mae_pct"] / base_m["mae_pct"]),
            "search_time_s": round(search_s, 1),
            "mean_fit_time_s": float(search.cv_results_["mean_fit_time"][best_i]),
            "best_params": json.dumps(search.best_params_, default=_js),
            "run_dir": str(run_dir),
        }
        summary.append(row)
 
        print(f"cv MAE {row['cv_mae_pct']:.3f} +/- {row['cv_mae_std']:.3f} % | "
              f"train MAE {row['train_mae_pct']:.3f} % | "
              f"test MAE {m['mae_pct']:.3f} % ({row['test_mae_s']:.3f} s) | "
              f"R2 {m['r2']:.3f} | {search_s:.0f}s")
        print(f"best params: {search.best_params_}")
        print("top permutation importances:")
        print(imp.head(8).round(4).to_string(index=False))
 
    total_min = (time.time() - t_all) / 60
    print(f"\nTotal tuning time: {total_min:.1f} min")
 
    sdf = pd.DataFrame(summary)
    sdf.to_csv(run_dir / "summary.csv", index=False)
    save_json(summary, run_dir / "summary.json")
    print("\n" + sdf[["model", "cv_mae_pct", "cv_mae_std", "test_mae_pct",
                      "test_r2", "improvement_vs_baseline_pct"]]
          .round(3).to_string(index=False))
 
    # Append to the master log for cross-run comparison
    master = base_dir / "all_runs.csv"
    sdf.to_csv(master, mode="a", header=not master.exists(), index=False)
 
    config["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    config["total_tuning_minutes"] = round(total_min, 2)
    save_json(config, run_dir / "config.json")
    print(f"\nAll outputs saved in {run_dir}")
    print(f"Run appended to {master}")
 
    sys.stdout = sys.__stdout__
    logfile.close()
 
 
if __name__ == "__main__":
    main()
 