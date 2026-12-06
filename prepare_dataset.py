"""
Clean and merge the lap-level datasets into laps_clean.csv (no FastF1 calls).

Input:  laps_2022_2024.csv, laps_2025.csv   (from build_dataset.py)
Output: laps_clean.csv

Steps:
  a. Rename teams to their current (2025) names across all seasons, and
     give each circuit a single name across seasons.
  b. Drop laps with Rainfall == True.
  c. Add RaceProgress = LapNumber / max LapNumber in that race.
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
FEW_LAPS = 300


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
    rain = df.Rainfall.astype(bool)
    print("Rain laps dropped per season:")
    print(rain.groupby(df.Season).sum().rename("dropped").to_string(), "\n")
    rain_races = df[rain].groupby("RaceID").size()
    return df[~rain].reset_index(drop=True), rain_races


def summarize(df, rain_races):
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
            if rid not in race_laps.index:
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
    summarize(df, rain_races)

    df.to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(df)} laps from {df.RaceID.nunique()} races to {OUTPUT}")


if __name__ == "__main__":
    main()
