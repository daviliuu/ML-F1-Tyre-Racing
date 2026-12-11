"""
Test MAE (seconds, TEST = 2025) by compound and by stint phase for the linear
models, collected from results/<model>.json (written by common.evaluate).

Writes results/breakdown_table.csv and prints it.
    python breakdown_table.py
"""
import json

import pandas as pd

from common import COMPOUNDS, PHASES, RESULTS_DIR

MODELS = {"linear_baseline": "Baseline (compound mean)",
          "linear_ridge": "Ridge",
          "linear_lasso": "Lasso",
          "linear_ridge_spline": "Ridge, spline fuel"}


def main():
    rows, counts = [], {}
    for key, label in MODELS.items():
        with open(RESULTS_DIR / f"{key}.json") as f:
            r = json.load(f)
        row = {"model": label, "overall": r["overall"]["mae"]}
        for group, levels in [("by_compound", COMPOUNDS), ("by_phase", PHASES)]:
            for lv in levels:
                row[lv] = r[group][lv]["mae"]
                counts[lv] = r[group][lv]["n"]
        counts["overall"] = r["overall"]["n"]
        rows.append(row)

    table = pd.DataFrame(rows).set_index("model")
    table = table[["overall", *COMPOUNDS, *PHASES]].round(3)
    table.loc["n test laps"] = pd.Series(counts)
    out = RESULTS_DIR / "breakdown_table.csv"
    table.to_csv(out)

    print("Test MAE (s) on 2025, by compound and by stint phase\n")
    print(table.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
