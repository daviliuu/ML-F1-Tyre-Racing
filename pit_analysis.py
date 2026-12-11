"""
Pit-stop analysis: how long a stint can run before tyre degradation has cost
more time than a pit stop.

Uses the ridge model's per-compound degradation rates (seconds per lap of tyre
age, linear-fuel version) and their 95% race-bootstrap CIs from
results/linear_summary.json (written by linear_models.py).

ASSUMPTION: degradation is LINEAR in tyre age, as in the linear model. A lap on
a tyre that is a laps old is r * a seconds slower than the same lap on a fresh
tyre of the same compound (first lap of a stint: a = 0). The cumulative loss
after n laps is therefore

    L(n) = r * (0 + 1 + ... + (n - 1)) = r * n * (n - 1) / 2.

The "stint length" reported is the first n where L(n) exceeds the pit-stop
cost C. Main case C = 20 s, sensitivity range C = 18 s and 24 s. This is a
break-even point under the linear model, not a full strategy optimisation:
it ignores tyre cliffs, fuel, traffic, safety cars and the minimum-stops rule.

    python pit_analysis.py
"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (COMPOUND_COLORS, COMPOUND_LS, COMPOUNDS, RESULTS_DIR,
                    save_fig)

PIT_COST = 20.0
PIT_RANGE = (18.0, 24.0)
VARIANT = "linear_fuel"      # the ridge model (linear fuel term)
ASSUMPTION = ("Assumes linear degradation from the ridge model: "
              "lap with tyre age a loses r*a s vs a fresh tyre, so "
              "L(n) = r*n*(n-1)/2.")


def cumulative_loss(rate, n):
    n = np.asarray(n, dtype=float)
    return rate * n * (n - 1) / 2


def stint_length(rate, cost):
    """Smallest whole n with L(n) > cost."""
    n = (1 + math.sqrt(1 + 8 * cost / rate)) / 2   # L(n) = cost, solved for n
    n_int = math.floor(n) + 1
    assert cumulative_loss(rate, n_int) > cost >= cumulative_loss(rate, n_int - 1)
    return n_int


def load_rates():
    with open(RESULTS_DIR / "linear_summary.json") as f:
        s = json.load(f)
    rates = s["degradation_rates"][VARIANT]
    return {c: rates[c] for c in COMPOUNDS}


def build_table(rates):
    costs = sorted({PIT_RANGE[0], PIT_COST, PIT_RANGE[1]})
    rows = []
    for c in COMPOUNDS:
        r = rates[c]
        row = {"compound": c, "rate_s_per_lap": round(r["rate"], 4),
               "rate_ci": f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"}
        for cost in costs:
            # higher rate -> shorter stint, so the CI flips
            row[f"n @ {cost:g}s"] = stint_length(r["rate"], cost)
            row[f"CI @ {cost:g}s"] = (f"[{stint_length(r['ci_high'], cost)}, "
                                      f"{stint_length(r['ci_low'], cost)}]")
        rows.append(row)
    return pd.DataFrame(rows).set_index("compound")


def make_figure(rates):
    n_max = 45
    n = np.arange(0, n_max + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    lo, hi = PIT_RANGE
    ax.axhspan(lo, hi, color="0.88", zorder=0,
               label=f"pit cost range {lo:g}-{hi:g} s")
    ax.axhline(PIT_COST, color="0.25", lw=1, zorder=1,
               label=f"pit cost {PIT_COST:g} s")

    for c in COMPOUNDS:
        r = rates[c]
        col = COMPOUND_COLORS[c]
        ax.fill_between(n, cumulative_loss(r["ci_low"], n),
                        cumulative_loss(r["ci_high"], n),
                        color=col, alpha=0.15, lw=0)
        ax.plot(n, cumulative_loss(r["rate"], n), color=col,
                ls=COMPOUND_LS[c], lw=2,
                label=f"{c.title()} ({r['rate']:.3f} s/lap)")
        k = stint_length(r["rate"], PIT_COST)
        ax.plot(k, cumulative_loss(r["rate"], k), "o", color=col,
                mec="white", ms=7, zorder=5)
        ax.annotate(f"{k}", (k, cumulative_loss(r["rate"], k)),
                    textcoords="offset points", xytext=(-4, 7),
                    ha="right", color=col, fontweight="bold")

    ax.set(xlim=(0, n_max), ylim=(0, 40),
           xlabel="stint length n (laps on the same set)",
           ylabel="cumulative time lost vs fresh tyre (s)",
           title="When does tyre degradation cost more than a pit stop?")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(0.01, -0.04,
             "Ridge degradation rates (TRAIN 2022-2024); bands = 95% race-bootstrap CI. "
             "Dots = first lap where loss > 20 s.\n" + ASSUMPTION,
             fontsize=8, color="0.35", ha="left", va="top")
    fig.tight_layout()
    return save_fig(fig, "pit_stint_length")


def main():
    rates = load_rates()
    table = build_table(rates)

    out = {"assumption": ASSUMPTION, "variant": VARIANT,
           "pit_cost_s": PIT_COST, "pit_cost_range_s": list(PIT_RANGE),
           "table": table.reset_index().to_dict(orient="records")}
    with open(RESULTS_DIR / "pit_stint_length.json", "w") as f:
        json.dump(out, f, indent=2)
    path = make_figure(rates)

    print("Stint length (laps) at which cumulative degradation loss exceeds the pit cost")
    print(f"NOTE: {ASSUMPTION}\n")
    with pd.option_context("display.width", 140):
        print(table.to_string())
    print("\nCI columns use the rate's 95% bootstrap CI "
          "(fast end of the CI -> short stint, slow end -> long stint).")
    print(f"\nSaved {path} and {RESULTS_DIR / 'pit_stint_length.json'}")


if __name__ == "__main__":
    main()
