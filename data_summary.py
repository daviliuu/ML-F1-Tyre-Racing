"""
Print dataset size summary from laps_clean.csv
"""
import pandas as pd

from common import GROUP, TEST_SEASONS, TRAIN_SEASONS, load_data

def describe(label, df):
    per_race = df.groupby(GROUP).size()
    print(f"{label:<6} laps: {len(df):>7,} | races: {df[GROUP].nunique():>3} | "
          f"drivers: {df['Driver'].nunique():>3} | "
          f"laps/race: mean {per_race.mean():.0f}, median {per_race.median():.0f}, "
          f"min {per_race.min()}, max {per_race.max()}")


def main():
    train, test = load_data()
    both = pd.concat([train, test], ignore_index=True)

    print("Counts below are from laps_clean.csv, i.e. AFTER filtering.\n")
    describe("ALL", both)
    describe("TRAIN", train)
    describe("TEST", test)
    print(f"\nTRAIN seasons {TRAIN_SEASONS}, TEST seasons {TEST_SEASONS}")
    print(f"Unique drivers overall: {both['Driver'].nunique()}")
    print(f"Drivers in test but not in train: "
          f"{sorted(set(test['Driver']) - set(train['Driver'])) or 'none'}")
    print("\nLaps per season:")
    print(both.groupby("Season").size().to_string())


if __name__ == "__main__":
    main()
