# Review: data fixes, shared code and linear models (2026-12-05)

Status summary for review. Covers the Part 1-5 task list: data fixes in
`prepare_dataset.py`, EDA figures, shared `common.py`, `linear_models.py`.
All numbers below are **after** the 2022 Budapest rain exemption (see section 4).
Regenerate with `python prepare_dataset.py`, then re-run `eda.ipynb` and
`python linear_models.py`. Raw outputs are in `results/*.json`.

## 1. Dataset (`laps_clean.csv`)

| Season | Laps | Races |
|---|---|---|
| 2022 | 15,875 | 21 |
| 2023 | 18,873 | 22 |
| 2024 | 19,816 | 23 |
| 2025 | 19,962 | 23 |
| **Total** | **74,526** | **89** |

- Races with fewer than 100 clean laps are dropped; this removes only **2025 Melbourne** (28 laps).
- `LapTimeNorm` is recomputed per race **after all filtering**.
- Split: TRAIN = 2022-2024 (54,564 laps, 66 races), TEST = 2025 (19,962 laps, 23 races).
  No 2025 team or circuit is missing from training.
- Rain-flagged laps dropped: 6 in 2022, 136 in 2023, 100 in 2024, 14 in 2025 (256 in total).

**Missing and wet races**
- Missing (fully wet, no dry laps): 2022 Suzuka (R18), 2024 Sao Paulo (R21).
- Fewer than 300 laps: 2022 Marina Bay (203, partly wet), 2024 Montreal (176, partly wet),
  2025 Silverstone (120, wet; most laps were on intermediates).

## 2. Model results (TEST = 2025, errors in seconds)

| Model | CV MAE | Test MAE | Test RMSE | Test R^2 |
|---|---|---|---|---|
| Baseline (compound mean) | 0.896 | 0.886 | 1.094 | 0.034 |
| Ridge (alpha = 316) | 0.572 | **0.614** | 0.799 | **0.484** |
| Lasso (alpha = 0.0032) | **0.571** | 0.615 | 0.800 | 0.484 |
| Ridge, spline fuel (alpha = 31.6, 4 knots) | 0.572 | 0.621 | 0.807 | 0.475 |

- The best linear model by **CV** MAE is Lasso (chosen on CV, not on TEST). It is used in
  `figures/linear_pred_vs_actual.png`. Ridge and Lasso are practically tied.
- CV = GroupKFold(5) by RaceID on TRAIN, scored by MAE. TEST is predicted once.

## 3. Degradation rates (s per lap of tyre age; 95% CI from 1,000 race-bootstrap draws on TRAIN)

| Compound | Linear fuel | Spline fuel |
|---|---|---|
| Soft | 0.053 [0.042, 0.069] | 0.051 [0.039, 0.068] |
| Medium | 0.042 [0.035, 0.053] | 0.040 [0.032, 0.050] |
| Hard | 0.034 [0.028, 0.043] | 0.034 [0.028, 0.043] |

- The ordering is **soft > medium > hard** in both versions, so the hard/soft ordering does not change.
- With Budapest kept, the two fuel versions agree closely. The spline-fuel version's
  test MAE is slightly worse (0.621 vs 0.614).

**Lasso zeroed 18 of 50 encoded features:** `Compound_MEDIUM`, `Team_Aston Martin`,
`Humidity`, `TyreLife_x_HARD` (so hard's slope is the plain `TyreLife` term), and 14 circuits:
Baku, Budapest, Imola, Jeddah, Le Castellet, Lusail, Marina Bay, Melbourne, Mexico City,
Miami, Monza, Shanghai, Sao Paulo and Zandvoort. Some of these are just the reference
level of a category, which is expected with one-hot encoding.

## 4. Budapest 2022 rain flag: decision, exempted

284 of its 1,090 laps carried the `Rainfall` flag. Comparison before any laps were dropped:

| Laps | n | Mean | Median | Std |
|---|---|---|---|---|
| Rain-flagged | 284 | -0.72 | -0.73 | 1.21 |
| Other | 806 | +0.10 | +0.20 | 1.01 |

- Every lap after lap 55 was flagged, and those laps carry less fuel. Two checks control for that:
  - Same part of the race (laps 4-55): flagged median -0.30, versus +0.20 for the rest.
  - After removing the fuel trend: flagged laps are still about 0.15 s faster on average.
- Flagged laps in genuinely wet races were slower: Spa 2023 +2.2 s, Zandvoort 2023 +1.2 s,
  Barcelona 2024 +0.8 s.
- **Decision: keep them.** It was drizzle with no pace effect. Implemented as
  `RAIN_EXEMPT` in `prepare_dataset.py`. The `Rainfall` column is left as recorded.
- **Side effect:** before the exemption, the spline-fuel rates were about 25% lower than
  the linear-fuel rates (soft 0.038 vs 0.052). That gap was mostly caused by dropping
  Budapest's late-race laps, which distorted the fuel curve near the end of the race.

## 5. Figures (`figures/`)

- **EDA:** eda_category_balance, eda_correlation, eda_degradation_by_compound,
  eda_fuel_effect, eda_target_by_race, eda_target_hist, eda_tyrelife_hist, eda_weather,
  eda_within_stint, eda_within_stint_vs_tracktemp
- **Linear models:** linear_degradation_rates, linear_mae_by_compound_phase, linear_pred_vs_actual

## 6. Things to know / unexpected

1. **Test MAE is about 0.04 s worse than CV MAE.** Team pace drifts between seasons
   (e.g. Red Bull fades in 2025, McLaren is fastest in 2024-2025), and `Team` is learned from 2022-2024.
2. **The rates depend somewhat on the data cleaning.** The Budapest decision alone moved the
   spline-fuel soft rate from 0.038 to 0.051 s/lap. Treat the ordering as the robust result, not the exact values.
3. **The model rates differ from the simple EDA fit.** That fit (`TyreLife` + `RaceProgress` per
   compound) puts medium slowest (0.028) and hard in the middle (0.036). The full model gives
   soft > medium > hard.
4. **Compound colours changed.** The F1 yellow and grey failed the colour-blind check, so hard
   is now blue and each compound also has its own line style. They are defined in `common.py`
   (`COMPOUND_COLORS`, `COMPOUND_LS`).
5. **Grid choices.** The Lasso grid starts at 1e-4 because 1e-5 never converges (it is
   effectively unpenalized). The spline grid includes 3 knots; 4 wins.
6. **R^2 is about 0.48,** so lap-to-lap noise dominates. Driver is not a feature (by design).

## 7. Open items

- David: add the tree models via one `run_model` call (example in the `common.py`
  docstring). Figures use `save_fig` with a `tree_` prefix.
- GitHub: nothing is pushed. `daviliuu/ML-F1-Tyre-Racing` is read-only for you; you need
  either write access from David or a fork plus a pull request. That repo has its own
  files (e.g. `build_lap_dataset.py`), so plan to merge them, not overwrite.
