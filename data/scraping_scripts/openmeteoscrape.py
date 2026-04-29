"""
ingestion/openmeteo.py

For each target date D, fetches 4 forecast snapshots from the
Open-Meteo Single Runs API — one per 6-hourly model run on D-1:

    run D-1 00:00  →  available to traders from ~06:00 on D-1
    run D-1 06:00  →  available from ~12:00 on D-1
    run D-1 12:00  →  available from ~18:00 on D-1
    run D-1 18:00  →  available from ~22:00 on D-1

Each call returns hourly forecasts starting from the run time.
We extract only the 24 hours corresponding to target date D.

At join time, each 15-min Polymarket snapshot uses the most recently
available model run before that snapshot's timestamp.

Output schema (4 rows per target_date):
    target_date    : str   "2025-01-22"
    model_run_hour : int   0 / 6 / 12 / 18  (UTC hour of the D-1 run)
    hourly_temp    : list[float]  24 values for target_date, index = UTC hour
    hourly_apparent_temp : list[float]
    hourly_precip  : list[float]
    forecast_max_temp : float
    forecast_min_temp : float

Output: data/raw/openmeteo/london_forecasts.jsonl
Total rows: ~448 target dates × 4 runs = ~1,792 rows
"""

import time
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LATITUDE = 51.5048 # London City Airport (EGLC)
LONGITUDE = 0.0495
TIMEZONE  = "UTC" # Force UTC so hour indices are unambiguous

FIRST_TARGET_DATE = date(2025, 1, 22)
END_DATE = date.today()

# Single Runs API — takes an explicit run= timestamp
SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL_RUN_HOURS = [0, 6, 12, 18]

HOURLY_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
]

OUTPUT_PATH = Path("data/raw/openmeteo/london_forecasts.jsonl")
SLEEP_BETWEEN_CALLS = 0.5 # rate limiting, in seconds

# ---------------------------------------------------------------------------
# Single run fetch
# ---------------------------------------------------------------------------

def fetch_single_run(run_dt: str, target_date: date) -> dict | None:
    """
    Fetch the forecast from a specific model run for the 24 hours of
    target_date. Returns a dict ready for the output JSONL, or None on error.

    run_dt : ISO string like "2025-01-21T06:00"
    target_date : the date we want hourly forecasts for (= run date + 1 day)
    """
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(HOURLY_VARS),
        "run": run_dt,
        "forecast_days": 2, # run day + target day
        "timezone": TIMEZONE,
    }

    resp = requests.get(SINGLE_RUNS_URL, params=params, timeout=30)
    if not resp.ok:
        return None

    hourly = resp.json()["hourly"]

    # Parse flat hourly series
    flat = pl.DataFrame({
        "datetime":  pl.Series(hourly["time"]).cast(pl.Datetime),
        "temp":      pl.Series(hourly["temperature_2m"],    dtype=pl.Float32),
        "app_temp":  pl.Series(hourly["apparent_temperature"], dtype=pl.Float32),
        "precip":    pl.Series(hourly["precipitation"],     dtype=pl.Float32),
    }).with_columns(
        pl.col("datetime").dt.date().alias("day"),
        pl.col("datetime").dt.hour().alias("hour"),
    )

    # Extract only the 24 hours belonging to target_date
    target_rows = (
        flat
        .filter(pl.col("day") == target_date)
        .sort("hour")
    )

    if len(target_rows) != 24:
        return None

    # Skip if any nulls in temperature (archival gaps)
    if target_rows["temp"].null_count() > 0:
        return None

    return {
        "target_date":         str(target_date),
        "model_run_hour":      int(run_dt.split("T")[1].split(":")[0]),
        "hourly_temp":         target_rows["temp"].to_list(),
        "hourly_apparent_temp":target_rows["app_temp"].to_list(),
        "hourly_precip":       target_rows["precip"].to_list(),
        "forecast_max_temp":   float(target_rows["temp"].max()),
        "forecast_min_temp":   float(target_rows["temp"].min()),
    }


# ---------------------------------------------------------------------------
# Main Function
# ---------------------------------------------------------------------------

def fetch_all_forecasts(output_path: Path = OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build list of all (target_date, run_dt) pairs
    target_dates = []
    d = FIRST_TARGET_DATE
    while d <= END_DATE:
        target_dates.append(d)
        d += timedelta(days=1)

    total = len(target_dates) * len(MODEL_RUN_HOURS)

    records = 0
    errors  = 0

    import json
    out_f = open(output_path, "a")  # append: restart picks up where it left off

    for i, target_date in enumerate(target_dates):
        run_date = target_date - timedelta(days=1)   # D-1

        for run_hour in MODEL_RUN_HOURS:
            run_dt = f"{run_date}T{run_hour:02d}:00"

            result = fetch_single_run(run_dt, target_date)

            if result:
                out_f.write(json.dumps(result) + "\n")
                out_f.flush()  # persist after every record
                records += 1
            else:
                errors += 1

            time.sleep(SLEEP_BETWEEN_CALLS)

    out_f.close()

    size_kb = output_path.stat().st_size / 1024


if __name__ == "__main__":
    fetch_all_forecasts()