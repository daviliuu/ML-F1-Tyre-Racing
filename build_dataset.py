"""
Build the lap-level dataset for F1 lap time prediction.

Output: one row per clean green-flag lap, weather attached, and a
per-race normalized target (LapTimeNorm).

Examples:
    python build_dataset.py                                  # 2022-2024 -> laps_2022_2024.csv
    python build_dataset.py --seasons 2025 --out laps_2025.csv

The first run downloads all races and can take a long time; later runs
read from the local cache. If you hit rate limits, rerun the script --
races already cached load instantly.
"""
import argparse
import logging
import time
from pathlib import Path

import fastf1
import pandas as pd
from fastf1.exceptions import DataNotLoadedError, RateLimitExceededError

CACHE_DIR = Path("fastf1_cache")
CACHE_DIR.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(CACHE_DIR))

DEFAULT_SEASONS = [2022, 2023, 2024]
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

LAP_COLS = ["Driver", "Team", "LapNumber", "Stint", "Compound",
            "TyreLife", "FreshTyre", "LapTime"]
WEATHER_COLS = ["AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall"]

# FastF1 allows 500 API calls/hour. When the limit is hit, wait and retry.
RETRY_WAIT_S = 10 * 60
MAX_ATTEMPTS = 8          # ~80 min of waiting per race before giving up


class RateLimited(Exception):
    pass


class _LoadFailureWatcher(logging.Handler):
    """Records FastF1 log messages showing a data load failed. FastF1
    sometimes logs a rate-limit failure and keeps going with partial data
    instead of raising, so the log is the only reliable signal."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.failures = []

    def emit(self, record):
        msg = record.getMessage()
        if "Failed to load" in msg or "calls/h" in msg:
            self.failures.append(msg)


_watcher = _LoadFailureWatcher()
logging.getLogger("fastf1").addHandler(_watcher)


def load_race(year, rnd):
    session = fastf1.get_session(year, rnd, "R")
    _watcher.failures.clear()
    session.load(laps=True, weather=True, telemetry=False, messages=False)
    if _watcher.failures:
        raise RateLimited("; ".join(_watcher.failures))

    laps = (session.laps
            .pick_wo_box()             # drop in-laps and out-laps
            .pick_track_status("1")    # green flag only
            .pick_accurate()           # FastF1's timing-accuracy flag
            .pick_quicklaps())         # drop laps slower than 107% of fastest
    laps = laps[laps["Compound"].isin(DRY_COMPOUNDS)]
    if laps.empty:
        return None

    weather = laps.get_weather_data().reset_index(drop=True)
    df = pd.concat([laps[LAP_COLS].reset_index(drop=True),
                    weather[WEATHER_COLS]], axis=1)

    df["LapTime"] = df["LapTime"].dt.total_seconds()
    df = df.dropna(subset=["LapTime", "TyreLife"])

    # Target: time relative to this race's median clean lap
    df["LapTimeNorm"] = df["LapTime"] - df["LapTime"].median()

    df["Season"] = year
    df["Round"] = rnd
    df["Circuit"] = session.event["Location"]
    df["RaceID"] = f"{year}_{rnd:02d}"
    return df


def load_race_with_retry(year, rnd):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return load_race(year, rnd)
        except (RateLimited, RateLimitExceededError, DataNotLoadedError) as e:
            if attempt == MAX_ATTEMPTS:
                print(f"{year} R{rnd:02d}: FAILED after {attempt} attempts ({e})",
                      flush=True)
                return None
            print(f"{year} R{rnd:02d}: load incomplete (likely rate limit), "
                  f"waiting {RETRY_WAIT_S // 60} min "
                  f"[attempt {attempt}/{MAX_ATTEMPTS}]", flush=True)
            time.sleep(RETRY_WAIT_S)
        except Exception as e:
            print(f"{year} R{rnd:02d}: FAILED ({e})", flush=True)
            return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seasons", type=int, nargs="+", default=DEFAULT_SEASONS,
                   help="seasons to build (default: 2022 2023 2024)")
    p.add_argument("--out", type=Path, default=None,
                   help="output CSV (default: laps_<first>_<last>.csv, "
                        "or laps_<year>.csv for one season)")
    args = p.parse_args()
    if args.out is None:
        s = sorted(args.seasons)
        name = f"laps_{s[0]}.csv" if len(s) == 1 else f"laps_{s[0]}_{s[-1]}.csv"
        args.out = Path(name)
    return args


def main():
    args = parse_args()
    frames = []
    for year in args.seasons:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for rnd in schedule["RoundNumber"]:
            df = load_race_with_retry(year, int(rnd))
            if df is not None:
                frames.append(df)
                print(f"{year} R{rnd:02d}: {len(df)} laps", flush=True)

    if not frames:
        raise SystemExit("No races loaded; nothing written.")
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(args.out, index=False)
    print(f"\nSaved {len(data)} laps from {data['RaceID'].nunique()} races "
          f"to {args.out}")


if __name__ == "__main__":
    main()
