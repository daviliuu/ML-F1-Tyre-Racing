"""
Builds a per-lap dataset using FastF1 for each driver for all races in YYYY.
Each row is one lap by one driver. Columns cover tyre state (compound, tyre
age, stint), race context (lap number, circuit, team, track status), weather,
and lap time.
"""
 
import os
import fastf1
import numpy as np
import pandas as pd
 
CACHE_DIR = "fastf1_cache"
WEATHER = {
    "AirTemp": "air_temp", 
    "TrackTemp": "track_temp",
    "Humidity": "humidity", 
    "WindSpeed": "wind_speed",
    "Rainfall": "rainfall",
}
 
def build_rows(year, round_):
    """
    Loads one race and return a DataFrame containing a row per lap per driver.
    """
    race = fastf1.get_session(year, round_, "R")
    race.load(laps=True, telemetry=False, weather=True, messages=False)
    laps = race.laps.reset_index(drop=True)
    try:
        weather_data = laps.get_weather_data().reset_index(drop=True)
    except Exception:
        weather_data = pd.DataFrame(index=laps.index)
 
    # TrackStatus is a string of codes: 1 clear, 2 yellow, 4 SC, 5 red,
    # 6 VSC deployed, 7 VSC ending. Several can appear in one lap.
    ts = laps["TrackStatus"].fillna("").astype(str)
    total_laps = int(laps["LapNumber"].max())
 
    df = pd.DataFrame({
        "year": year,
        "round": round_,
        "event": race.event["EventName"],
        "circuit": race.event["Location"],
        "driver": laps["Driver"],
        "team": laps["Team"],
        "lap_number": laps["LapNumber"],
        "total_laps": total_laps,
        "stint": laps["Stint"],
        "compound": laps["Compound"].fillna("UNKNOWN").astype(str).str.upper(),
        "tyre_life": laps["TyreLife"],
        "fresh_tyre": laps["FreshTyre"].astype(float),
        "position": laps["Position"],
        "lap_time_s": laps["LapTime"].dt.total_seconds(),
        "is_accurate": laps["IsAccurate"].astype(int),
        "is_inlap": laps["PitInTime"].notna().astype(int),
        "is_outlap": laps["PitOutTime"].notna().astype(int),
        "track_status": ts,
        "yellow": ts.str.contains("2").astype(int),
        "safety_car": ts.str.contains("4").astype(int),
        "red_flag": ts.str.contains("5").astype(int),
        "vsc": ts.str.contains("6|7").astype(int),
    })
    df["laps_remaining"] = df["total_laps"] - df["lap_number"]
 
    for src, dst in WEATHER.items():
        df[dst] = (weather_data[src].astype(float).values 
                   if src in weather_data else np.nan)
 
    # Target: lap time as % off the race's median green-flag lap
    ok = df[(df["is_accurate"] == 1) & (df["track_status"] == "1")
            & (df["is_inlap"] == 0) & (df["is_outlap"] == 0)]
    med = ok["lap_time_s"].median()
    if pd.isna(med):
        med = df["lap_time_s"].median()
    df["race_median_green_s"] = med
    df["lap_delta_pct"] = 100 * (df["lap_time_s"] - med) / med
    return df
 
 
def get_race_rounds(year):
    sched = fastf1.get_event_schedule(year, include_testing=False)
    return sched["RoundNumber"].astype(int).tolist()
 
 
def run():
    output = "data/f1_laps.csv"
    os.makedirs("data", exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    rows = []
    for year in [2022, 2023, 2024]:
        for round_ in get_race_rounds(year):
            print(f"Loading {year} round {round_} ...")
            try:
                rows.append(build_rows(year, round_))
            except Exception as e:
                print(f"  skipped {year} round {round_}: {e}")
 
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(output, index=False)
    print(f"Wrote {len(data)} rows, {data.shape[1]} columns to {output}")
