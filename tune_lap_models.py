"""
Random forest tuning and gradient boosting for lap-time prediction
Tuning uses RandomizedSearchCV + GroupKFold with one group per race
"""
 
import argparse
import time
 
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
 
TARGET = "lap_delta_pct"
 
NUM_COLS = ["lap_number", "laps_remaining", "stint", "tyre_life", "fresh_tyre",
            "position", "yellow", "safety_car", "vsc", "red_flag",
            "air_temp", "track_temp", "humidity", "wind_speed", "rainfall",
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
 
MODELS = {
    "random_forest": (RandomForestRegressor(random_state=42, n_jobs=1), RF_SPACE),
    "grad_boosting": (HistGradientBoostingRegressor(random_state=42), HGB_SPACE),
}
 
 
def load(args):
    laps = pd.read_csv(args.laps)
    race = pd.read_csv(args.race)[["year", "round", "driver", "grid_position",
                                   "quali_gap_to_pole_pct", "pitlane_start"]]
    df = laps.merge(race, on=["year", "round", "driver"], how="left")
 
    keep = (df["is_inlap"] == 0) & (df["is_outlap"] == 0) & df[TARGET].notna()
    if not args.include_inaccurate:
        keep &= df["is_accurate"] == 1
    df = df[keep].reset_index(drop=True)
    df["race_id"] = df["year"] * 100 + df["round"]
    return df
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", default="data/f1_laps.csv")
    ap.add_argument("--race", default="data/f1_dataset.csv")
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--include-inaccurate", action="store_true",
                    help="keep laps FastF1 flags as not accurate (e.g. SC laps)")
    args = ap.parse_args()
 
    df = load(args)
    train, test = df[df['year'].isin([2022, 2023])], df[df.year == 2024]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"train laps: {len(train)} ({train.race_id.nunique()} races), "
          f"test laps: {len(test)}")
    print("share of laps under yellow/SC/VSC (train): "
          f"{train[['yellow', 'safety_car', 'vsc']].any(axis=1).mean():.3f}")
 
    base = DummyRegressor(strategy="median").fit(X_train, y_train)
    print(f"\nbaseline (predict train median) test MAE: "
          f"{mean_absolute_error(y_test, base.predict(X_test)):.3f} %")
 
    t_all = time.time()
    summary = []
    for name, (est, space) in MODELS.items():
        t0 = time.time()
        pipe = Pipeline([("prep", make_prep()), ("model", est)])
        search = RandomizedSearchCV(
            pipe, space, n_iter=args.n_iter,
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=args.n_splits),
            n_jobs=-1, random_state=42, refit=True, error_score="raise")
        search.fit(X_train, y_train, groups=train["race_id"])
 
        mae = mean_absolute_error(y_test, search.predict(X_test))
        print(f"\n{name}: cv MAE {-search.best_score_:.3f} % | "
              f"test MAE {mae:.3f} % | {time.time() - t0:.0f}s")
        print(f"  best params: {search.best_params_}")
        summary.append((name, -search.best_score_, mae))
 
        imp = permutation_importance(
            search.best_estimator_, X_test, y_test, n_repeats=5,
            scoring="neg_mean_absolute_error", n_jobs=-1, random_state=42)
        top = pd.Series(imp.importances_mean, index=FEATURES)
        print("  permutation importance (test, MAE increase):")
        print(top.sort_values(ascending=False).head(10).round(4).to_string())
 
    print(f"\nTotal tuning time: {(time.time() - t_all) / 60:.1f} min")
    print(pd.DataFrame(summary, columns=["model", "cv_MAE", "test_MAE"])
          .to_string(index=False))
 
 
if __name__ == "__main__":
    main()