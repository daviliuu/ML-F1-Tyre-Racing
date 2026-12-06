"""
Clean and merge the lap-level datasets into laps_clean.csv (no FastF1 calls).

Input:  laps_2022_2024.csv, laps_2025.csv   (from build_dataset.py)
Output: laps_clean.csv

Steps:
  a. Rename teams to their current (2025) names across all seasons, and
     give each circuit a single name across seasons.
  b. Drop laps with Rainfall == True, except in races listed in RAIN_EXEMPT.
  c. Add RaceProgress = LapNumber / max LapNumber in that race.
  d. Drop races with fewer than MIN_RACE_LAPS clean laps.
  e. Recompute LapTimeNorm = LapTime - median(LapTime) per RaceID, after all
     filtering, so each race is centred on the laps that remain.
  No extra outlier cut-off: pick_quicklaps already bounds LapTimeNorm.
"""
from pathlib import Path

import pandas as pd

INPUTS = [Path("laps_2022_2024.csv"), Path("laps_2025.csv")]
OUTPUT = Path("laps_clean.csv")

# Old name -> current (2025) name. The 2025 spellings are checked against
# laps_2025.csv below, so a FastF1 naming change fails loudly.
TEAM_RENAMES = {
    "AlphaTauri": "Racing Bulls",
    "RB": "Racing Bulls",
    "Alfa Romeo": "Kick Sauber",
}

# FastF1 names some venues differently across seasons; use one name per circuit.
CIRCUIT_RENAMES = {
    "Miami Gardens": "Miami",   # 2025 schedule; 2022-2024 use "Miami"
}

# Expected number of rounds per season, to find races with no laps at all.
EXPECTED_ROUNDS = {2022: 22, 2023: 22, 2024: 24, 2025: 24}

# Races known to be wet (from EDA review); used only to label the summary.
KNOWN_WET = {
    "2022_18": "Suzuka - fully wet",
    "2024_21": "Sao Paulo - fully wet",
    "2022_17": "Marina Bay - partly wet",
    "2024_09": "Montreal - partly wet",
}
FEW_LAPS = 300        # flagged in the summary
MIN_RACE_LAPS = 100   # races below this are dropped

# Races whose Rainfall-flagged laps are KEPT. 2022 Budapest: 284 of 1,090 laps
# flagged, but the flagged laps are not slower (median LapTimeNorm -0.30 vs +0.20
# over the same laps 4-55, and still ~0.15 s faster after removing the fuel
# trend), unlike genuinely wet races (Spa 2023 +2.2 s, Zandvoort 2023 +1.2 s).
# Light drizzle with no pace effect. The Rainfall column is left as recorded.
RAIN_EXEMPT = {"2022_13": "Budapest 2022 - drizzle, no pace effect"}


def load():
    frames = [pd.read_csv(p) for p in INPUTS]
    return pd.concat(frames, ignore_index=True)


def rename_teams(df):
    names_2025 = set(df.loc[df.Season == 2025, "Team"])
    missing = set(TEAM_RENAMES.values()) - names_2025
    assert not missing, f"2025 team names not found in laps_2025.csv: {missing}"

    print("Team x Season BEFORE renaming:")
    print(pd.crosstab(df.Team, df.Season), "\n")
    df["Team"] = df["Team"].replace(TEAM_RENAMES)
    print("Team x Season AFTER renaming:")
    print(pd.crosstab(df.Team, df.Season), "\n")

    teams = set(df.Team)
    assert len(teams) == 10, f"expected 10 teams, got {len(teams)}: {sorted(teams)}"
    assert not any("cadillac" in t.lower() for t in teams), "Cadillac found"
    return df


def drop_rain(df):
    exempt = df.RaceID.isin(RAIN_EXEMPT)
    for rid, why in RAIN_EXEMPT.items():
        n = (df.Rainfall.astype(bool) & (df.RaceID == rid)).sum()
        print(f"Rain rule exemption: {rid} ({why}) - {n} flagged laps kept")
    rain = df.Rainfall.astype(bool) & ~exempt
    print("Rain laps dropped per season:")
    print(rain.groupby(df.Season).sum().rename("dropped").to_string(), "\n")
    rain_races = df[rain].groupby("RaceID").size()
    return df[~rain].reset_index(drop=True), rain_races


def drop_small_races(df):
    n = df.groupby("RaceID").agg(Circuit=("Circuit", "first"), laps=("LapTime", "size"))
    small = n[n.laps < MIN_RACE_LAPS]
    print(f"Races dropped (< {MIN_RACE_LAPS} clean laps):")
    for rid, r in small.iterrows():
        print(f"  {rid}  {r.Circuit}: {r.laps} laps")
    if small.empty:
        print("  none")
    print()
    return df[~df.RaceID.isin(small.index)].reset_index(drop=True), small


def renormalize(df):
    df["LapTimeNorm"] = df.LapTime - df.groupby("RaceID").LapTime.transform("median")
    return df


def summarize(df, rain_races, small):
    per_season = df.groupby("Season").agg(laps=("LapTime", "size"),
                                          races=("RaceID", "nunique"))
    print("Laps and races per season:")
    print(per_season.to_string(), "\n")

    print(f"Missing races, or races with fewer than {FEW_LAPS} laps:")
    race_laps = df.groupby("RaceID").agg(Circuit=("Circuit", "first"),
                                         laps=("LapTime", "size"))
    for season, n_rounds in EXPECTED_ROUNDS.items():
        for rnd in range(1, n_rounds + 1):
            rid = f"{season}_{rnd:02d}"
            notes = []
            if rid in KNOWN_WET:
                notes.append(KNOWN_WET[rid])
            if rid in rain_races:
                notes.append(f"{rain_races[rid]} rain laps dropped")
            note = f"  [{'; '.join(notes)}]" if notes else ""
            if rid in small.index:
                print(f"  {rid}  {small.loc[rid, 'Circuit']}: DROPPED "
                      f"({small.loc[rid, 'laps']} laps < {MIN_RACE_LAPS}){note}")
            elif rid not in race_laps.index:
                print(f"  {rid}  MISSING (0 laps){note}")
            elif race_laps.loc[rid, "laps"] < FEW_LAPS:
                print(f"  {rid}  {race_laps.loc[rid, 'Circuit']}: "
                      f"{race_laps.loc[rid, 'laps']} laps{note}")

    other_rain = [r for r in rain_races.index
                  if r in race_laps.index and race_laps.loc[r, "laps"] >= FEW_LAPS]
    if other_rain:
        print("\nOther races with rain laps dropped (>= "
              f"{FEW_LAPS} laps kept):")
        for rid in other_rain:
            print(f"  {rid}  {race_laps.loc[rid, 'Circuit']}: "
                  f"{rain_races[rid]} rain laps dropped, "
                  f"{race_laps.loc[rid, 'laps']} kept")


def main():
    df = load()
    df = rename_teams(df)
    df["Circuit"] = df["Circuit"].replace(CIRCUIT_RENAMES)

    # RaceProgress uses the race's last clean lap, computed before rain laps
    # are dropped so a wet finish does not shorten the race.
    df["RaceProgress"] = df.LapNumber / df.groupby("RaceID").LapNumber.transform("max")

    df, rain_races = drop_rain(df)
    df, small = drop_small_races(df)
    df = renormalize(df)
    summarize(df, rain_races, small)

    df.to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(df)} laps from {df.RaceID.nunique()} races to {OUTPUT}")


if __name__ == "__main__":
    main()
