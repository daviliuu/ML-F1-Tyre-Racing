"""
Shared modelling code for the F1 lap-time project (EECE5644).

Everything a model script needs lives here: loading the data, the fixed
train/test split, the feature lists, the preprocessing, the grouped CV, the
evaluation and figure saving. Every model is tuned and scored the same way, so
results in results/*.json can be compared directly.

Data and split
--------------
laps_clean.csv (from prepare_dataset.py), target LapTimeNorm (seconds vs the
race median clean lap).
    TRAIN = 2022-2024 seasons   -> tuning (GroupKFold by RaceID) and refit
    TEST  = 2025 season         -> predicted ONCE, after tuning. Never tune on it.

Features
--------
    categorical: Compound, Team, Circuit, FreshTyre    (one-hot, unknown ignored)
    numeric:     TyreLife, RaceProgress, Stint, AirTemp, TrackTemp, Humidity,
                 WindSpeed                              (standardized)
Not used as features: LapTime, LapNumber, Driver, Season, Round, RaceID,
Rainfall. RaceID is kept in the DataFrame for grouping only.

Adding a new model (for David: random forest, gradient boosting, ...)
---------------------------------------------------------------------
Build a sklearn Pipeline whose input is the raw feature DataFrame, then make
ONE run_model call. It tunes on TRAIN with grouped CV (scoring = negative MAE),
refits on all of TRAIN, predicts TEST once, and writes results/<name>.json
(CV MAE, best params, test MAE/RMSE/R^2 overall, by compound and by stint phase).

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from common import make_preprocessor, run_model, save_fig

    pipe = Pipeline([
        ("prep", make_preprocessor(scale_numeric=False)),  # trees need no scaling
        ("model", RandomForestRegressor(n_jobs=-1, random_state=0)),
    ])
    grid = {"model__max_depth": [10, 20, None],
            "model__min_samples_leaf": [5, 20]}
    search, res = run_model("tree_rf", pipe, grid)
    print(res["cv_mae"], res["overall"]["mae"])

    # Figures: always via save_fig, with a "tree_" prefix -> figures/tree_*.png
    fig, ax = plt.subplots()
    ...
    save_fig(fig, "tree_rf_feature_importance")

Put model scripts at the project root and run them from there, under an
`if __name__ == "__main__":` guard (GridSearchCV uses n_jobs=-1, which needs
the guard on Windows).
"""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "laps_clean.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

TRAIN_SEASONS = (2022, 2023, 2024)
TEST_SEASONS = (2025,)

CAT_FEATURES = ["Compound", "Team", "Circuit", "FreshTyre"]
NUM_FEATURES = ["TyreLife", "RaceProgress", "Stint",
                "AirTemp", "TrackTemp", "Humidity", "WindSpeed"]
FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET = "LapTimeNorm"
GROUP = "RaceID"

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
PHASES = ["early", "mid", "late"]

# Shared plot colours (validated for colour-blind separation). Soft/medium keep
# the F1 red/yellow; hard is blue because a grey/white has no hue. The red-yellow
# pair is close for deuteranopes, so always pair colour with COMPOUND_LS or labels.
COMPOUND_COLORS = {"SOFT": "#ec4647", "MEDIUM": "#d28e05", "HARD": "#257de0"}
COMPOUND_LS = {"SOFT": "-", "MEDIUM": "--", "HARD": ":"}
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # models, in fixed order
N_SPLITS = 5
RANDOM_STATE = 0


# ---------------------------------------------------------------- data

def add_stint_phase(df):
    """Label each lap "early", "mid" or "late" by its position within its stint.

    A stint is RaceID + Driver + Stint. Its clean laps are ordered by LapNumber
    and split into thirds by rank (lap order, not TyreLife: safety-car laps
    leave gaps). Stints with one clean lap are "early"; with two, early + mid.
    """
    df = df.copy()
    key = [GROUP, "Driver", "Stint"]
    df = df.sort_values(key + ["LapNumber"])
    rank = df.groupby(key).cumcount()
    size = df.groupby(key)["LapNumber"].transform("size")
    idx = np.floor(3 * rank / size).astype(int).clip(0, 2)
    df["StintPhase"] = pd.Categorical(np.array(PHASES)[idx], categories=PHASES)
    return df.sort_index()


@lru_cache(maxsize=1)
def _load_all():
    df = pd.read_csv(DATA_PATH)
    return add_stint_phase(df)


def load_data():
    """Return (train, test) DataFrames: TRAIN = 2022-2024, TEST = 2025.

    Each holds all columns (features, target, RaceID, StintPhase, ...).
    Use train[FEATURES], train[TARGET], train[GROUP].
    """
    df = _load_all()
    train = df[df.Season.isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = df[df.Season.isin(TEST_SEASONS)].reset_index(drop=True)
    assert not set(train[GROUP]) & set(test[GROUP])
    return train.copy(), test.copy()


# ---------------------------------------------------------------- features

def make_preprocessor(cat=CAT_FEATURES, num=NUM_FEATURES, scale_numeric=True,
                      extra=()):
    """ColumnTransformer: one-hot categoricals (unknown categories ignored)
    and standardized numerics.

    scale_numeric=False passes numerics through unchanged (for tree models).
    extra: additional (name, transformer, columns) tuples, e.g. interaction
    terms or splines; the column lists may overlap with cat/num.
    """
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat)),
        ("num", StandardScaler() if scale_numeric else "passthrough", list(num)),
        *extra,
    ]
    return ColumnTransformer(transformers, verbose_feature_names_out=True)


def make_cv():
    """GroupKFold(5); always call .split / fit with groups=train[GROUP]."""
    return GroupKFold(n_splits=N_SPLITS)


# ---------------------------------------------------------------- evaluation

def _metrics(y, p):
    return {"n": int(len(y)),
            "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan")}


def evaluate(name, df_test, y_pred, extra=None):
    """MAE, RMSE and R^2 on TEST overall, by Compound and by stint phase.

    Writes results/<name>.json (plus anything in `extra`) and returns the dict.
    """
    y = df_test[TARGET].to_numpy()
    y_pred = np.asarray(y_pred)
    res = {"model": name, **(extra or {}),
           "overall": _metrics(y, y_pred), "by_compound": {}, "by_phase": {}}
    for col, key, levels in [("Compound", "by_compound", COMPOUNDS),
                             ("StintPhase", "by_phase", PHASES)]:
        for lv in levels:
            m = (df_test[col] == lv).to_numpy()
            if m.any():
                res[key][lv] = _metrics(y[m], y_pred[m])
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(res, f, indent=2, default=_json_default)
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def run_model(name, pipeline, param_grid, train=None, test=None, n_jobs=-1):
    """Tune on TRAIN with grouped CV, refit on all of TRAIN, predict TEST once.

    pipeline: sklearn estimator taking the raw feature DataFrame (FEATURES).
    param_grid: dict for GridSearchCV ({} = nothing to tune, still CV-scored).
    Saves best params, CV MAE (mean and std over folds) and test metrics to
    results/<name>.json. Returns (fitted GridSearchCV, results dict).
    """
    if train is None or test is None:
        train, test = load_data()
    search = GridSearchCV(pipeline, param_grid, cv=make_cv(),
                          scoring="neg_mean_absolute_error",
                          refit=True, n_jobs=n_jobs)
    search.fit(train[FEATURES], train[TARGET], groups=train[GROUP])
    i = search.best_index_
    extra = {"best_params": search.best_params_,
             "cv_mae": float(-search.cv_results_["mean_test_score"][i]),
             "cv_mae_std": float(search.cv_results_["std_test_score"][i]),
             "train_seasons": list(TRAIN_SEASONS),
             "test_seasons": list(TEST_SEASONS)}
    y_pred = search.predict(test[FEATURES])
    res = evaluate(name, test, y_pred, extra)
    res["y_pred"] = y_pred          # in memory only, not saved to JSON
    return search, res


# ---------------------------------------------------------------- figures

def save_fig(fig, name):
    """Save to figures/<name>.png (dpi=150, tight). Use a prefix: eda_,
    linear_, tree_. Returns the path."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
