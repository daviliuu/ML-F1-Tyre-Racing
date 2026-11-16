"""Build a per-driver, per-race F1 dataset using FastF1.

Each row is one driver in one Grand Prix. It has pre-race features
(qualifying pace, grid slot, team, weather) and race-outcome targets
(finishing position, points, top-10 flag, DNF flag).

Examples:
    python build_dataset.py --years 2023 --rounds 1
    python build_dataset.py --years 2022 2023 --out data/f1_dataset.csv
"""

import argparse
import logging
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "fastf1_cache"

FINISHED_STATUSES = ("Finished", "Lapped")  # "Lapped" = classified but lapped


def best_quali_time(row):
    """Return a driver's best qualifying lap (Q1/Q2/Q3) in seconds, or NaN."""
    times = [row.get(q) for q in ("Q1", "Q2", "Q3")]
    secs = [t.total_seconds() for t in times if pd.notna(t)]
    return min(secs) if secs else np.nan


def weather_summary(session):
    """Return mean air/track temperature and whether it rained during the session."""
    try:
        w = session.weather_data
    except Exception:  # weather comes from F1 live timing, which may be unavailable
        w = None
    if w is None or w.empty:
        return {"air_temp": np.nan, "track_temp": np.nan, "rainfall": np.nan}
    return {
        "air_temp": w["AirTemp"].mean(),
        "track_temp": w["TrackTemp"].mean(),
        "rainfall": int(w["Rainfall"].any()),
    }


def build_race_rows(year, rnd):
    """Load qualifying and race for one event and return one DataFrame row per driver."""
    quali = fastf1.get_session(year, rnd, "Q")
    quali.load(laps=False, telemetry=False, weather=False, messages=False)
    race = fastf1.get_session(year, rnd, "R")
    race.load(laps=False, telemetry=False, weather=True, messages=False)

    q = quali.results.copy()
    q["quali_best_s"] = q.apply(best_quali_time, axis=1)
    pole = q["quali_best_s"].min()
    q["quali_gap_to_pole_s"] = q["quali_best_s"] - pole
    q["quali_gap_to_pole_pct"] = 100 * q["quali_gap_to_pole_s"] / pole
    q = q[["Abbreviation", "Position", "quali_best_s",
           "quali_gap_to_pole_s", "quali_gap_to_pole_pct"]]
    q = q.rename(columns={"Position": "quali_position"})

    r = race.results.copy()
    df = pd.DataFrame({
        "year": year,
        "round": rnd,
        "event": race.event["EventName"],
        "circuit": race.event["Location"],
        "driver": r["Abbreviation"].values,
        "driver_number": r["DriverNumber"].values,
        "team": r["TeamName"].values,
        "grid_position": r["GridPosition"].values,
        "finish_position": r["Position"].values,
        "classified_position": r["ClassifiedPosition"].values,
        "status": r["Status"].values,
        "points": r["Points"].values,
    })

    # Grid position 0 means a pit-lane start; record that and put the driver at the back.
    df["pitlane_start"] = (df["grid_position"] == 0).astype(int)
    df.loc[df["pitlane_start"] == 1, "grid_position"] = len(df)

    df = df.merge(q, left_on="driver", right_on="Abbreviation", how="left")
    df = df.drop(columns="Abbreviation")

    for k, v in weather_summary(race).items():
        df[k] = v

    df["top10"] = (df["finish_position"] <= 10).astype(int)
    df["dnf"] = (~df["status"].str.startswith(FINISHED_STATUSES)
                 & ~df["status"].str.startswith("+")).astype(int)
    return df


def race_rounds(year):
    """Return the round numbers of all non-testing events in a season."""
    sched = fastf1.get_event_schedule(year, include_testing=False)
    return sched["RoundNumber"].astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=[2023])
    parser.add_argument("--rounds", type=int, nargs="+",
                        help="Round numbers to include (default: every round of each year)")
    parser.add_argument("--out", type=Path, default=Path("data/f1_dataset.csv"))
    args = parser.parse_args()

    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    fastf1.set_log_level(logging.WARNING)

    frames = []
    for year in args.years:
        rounds = args.rounds or race_rounds(year)
        for rnd in rounds:
            print(f"Loading {year} round {rnd} ...")
            try:
                frames.append(build_race_rows(year, rnd))
            except Exception as e:  # keep going if one event's data is missing
                print(f"  skipped {year} round {rnd}: {e}")

    if not frames:
        raise SystemExit("No data collected.")

    data = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"\nSaved {len(data)} rows x {data.shape[1]} columns to {args.out}")


if __name__ == "__main__":
    main()

