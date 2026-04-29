"""
processing/build_dataset.py

Builds three intermediate files and one final training file:
    data/processed/labels.jsonl
    data/processed/snapshots.jsonl
    data/processed/forecasts_aligned.jsonl
    data/processed/training_data.jsonl

Tools used:
  DuckDB / SQL : Step 1 (filter 7-bucket dates via GROUP BY/HAVING)
                 Step 5 (assemble training_data via 3-way JOIN)
  Polars       : Step 3 (explode histories, snap to grid, forward-fill, pivot)
                 Step 4 (as-of join snapshots → most recent forecast run)
  Python       : Step 2 (label building — requires regex label parsing)
"""

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import polars as pl

# ---------------------------------------------------------------------------
# Input Paths
# ---------------------------------------------------------------------------

RAW_PRICES = Path("data/raw/polymarket/london_prices.jsonl")
RAW_FORECASTS = Path("data/raw/openmeteo/london_forecasts.jsonl")
OUT_DIR = Path("data/processed")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CELSIUS_ERA_START = date(2025, 12, 11) # Because the Polymarket data transitions from Farenheit to Celsius
GRID_SECONDS = 900 # 15-minute grid
N_BUCKETS = 7 #Seven classification buckets for each temperature (often seven or more buckets, markets with too few datapoints were removed)
CENTER_IDX = 3 # 0-indexed center of 7 buckets
FORECAST_LAG_HOURS = 8 # ECMWF dissemination + Open-Meteo processing

# ---------------------------------------------------------------------------
# Helper methods
# ---------------------------------------------------------------------------

def to_c(val: float):
    return round((val - 32) * 5 / 9, 4) if is_f else float(val)

# ---------------------------------------------------------------------------
# Parses the Bucket Labels for the Market
# ---------------------------------------------------------------------------

def parse_bucket_label(label: str):
    is_f = "°F" in label

    # Range: "between 40-41°F" or "between 8–9°C" (en-dash or hyphen)
    m = re.search(r'between\s+(-?\d+)[–-](-?\d+)°[FC]', label)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        width  = hi - lo + 1   # 40-41°F covers both whole degrees → width=2
        return {
            "midpoint_c":    to_c((lo + hi) / 2),
            "width_c":       round(width * 5 / 9, 4) if is_f else width,
            "is_lower_tail": False,
            "is_upper_tail": False,
        }

    # Upper tail: "46°F or higher/above"
    m = re.search(r'(-?\d+)°[FC]\s+or\s+(higher|above)', label, re.I)
    if m:
        val = float(m.group(1))
        return {
            "midpoint_c":    to_c(val),
            "width_c":       round(2 * 5 / 9, 4) if is_f else 1.0,
            "is_lower_tail": False,
            "is_upper_tail": True,
        }

    # Lower tail: "35°F or lower/below"
    m = re.search(r'(-?\d+)°[FC]\s+or\s+(lower|below)', label, re.I)
    if m:
        val = float(m.group(1))
        return {
            "midpoint_c":    to_c(val),
            "width_c":       round(2 * 5 / 9, 4) if is_f else 1.0,
            "is_lower_tail": True,
            "is_upper_tail": False,
        }

    # Celsius single integer: "Will ... be 17°C on ..."
    m = re.search(r'be\s+(-?\d+)°C', label)
    if m:
        return {
            "midpoint_c":    float(m.group(1)),
            "width_c":       1.0,
            "is_lower_tail": False,
            "is_upper_tail": False,
        }

    raise ValueError(f"Could not parse bucket label: {label!r}")

# ---------------------------------------------------------------------------
# Calculates the start and end timestamps for a given window, so that we can
# match to weather data later
# ---------------------------------------------------------------------------

def compute_window(target_date: date):
    d1 = target_date - timedelta(days=1)
    start_ts = int(datetime(d1.year, d1.month, d1.day, 8, 0, 0,
                            tzinfo=timezone.utc).timestamp())
    end_ts   = int(datetime(target_date.year, target_date.month, target_date.day,
                            8, 0, 0, tzinfo=timezone.utc).timestamp())
    return start_ts, end_ts

# ---------------------------------------------------------------------------
# Gets the available date and time of the forecast
# ---------------------------------------------------------------------------

def forecast_availability_ts(target_date: date, model_run_hour: int):
    d1 = target_date - timedelta(days=1)
    avail_hour = model_run_hour + FORECAST_LAG_HOURS
    extra_days, hour = divmod(avail_hour, 24)
    avail_date = d1 + timedelta(days=extra_days)
    return int(datetime(avail_date.year, avail_date.month, avail_date.day,
                        hour, 0, 0, tzinfo=timezone.utc).timestamp())


# ---------------------------------------------------------------------------
# Ohe-hot encoding for the different seasons (spring, summer, fall, winter)
# ---------------------------------------------------------------------------

def season_onehot(target_date: date) -> dict:
    q = (target_date.month - 1) // 3 + 1
    return {"q1": int(q == 1), "q2": int(q == 2),
            "q3": int(q == 3), "q4": int(q == 4)}
    
    
# ---------------------------------------------------------------------------
# Writes data to JSON file after processing the records
# ---------------------------------------------------------------------------


def write_jsonl(records: list[dict] | pl.DataFrame, path: Path) -> None:
    
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if isinstance(records, pl.DataFrame):
        records.write_ndjson(path)
    else:
        with open(path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
                
    size_kb = path.stat().st_size / 1024
    n = len(records)


# ---------------------------------------------------------------------------
# Step 1 — Identify 7-bucket dates (DuckDB SQL)
# ---------------------------------------------------------------------------

def get_seven_bucket_dates(prices_df: pl.DataFrame):
    con = duckdb.connect()
    con.register("prices", prices_df)
    
    result = con.execute("""
        SELECT target_date
        FROM prices
        GROUP BY target_date
        HAVING COUNT(*) = 7
        ORDER BY target_date
    """).fetchall()
    
    con.close()
    
    return [str(row[0]) for row in result]


# ---------------------------------------------------------------------------
# Step 2 — Builds the bucket labels using Python and RegEX
# ---------------------------------------------------------------------------

def build_labels(prices_df: pl.DataFrame,
                 valid_dates: list[str]):
    """
    For each valid target_date:
      - Parse all 7 bucket labels, sort by midpoint_c
      - Assign deltas -3..+3, compute center midpoint
      - Find winning bucket (highest price at final timestamp)
      - Build one-hot label vector
    Returns (labels, n_skipped).
    """
    valid_set = set(valid_dates)
    labels    = []
    skipped   = 0

    for target_date_str in sorted(valid_set):
        day_rows = (
            prices_df
            .filter(pl.col("target_date") == target_date_str)
            .iter_rows(named=True)
        )

        buckets     = []
        parse_error = False

        for row in day_rows:
            try:
                parsed = parse_bucket_label(row["bucket_label"])
            except ValueError as e:
                parse_error = True
                break

            history = row["history"]
            if not history:
                parse_error = True
                break

            parsed["bucket_label"] = row["bucket_label"]
            parsed["last_price"]   = history[-1]["p"]
            buckets.append(parsed)

        if parse_error or len(buckets) != N_BUCKETS:
            skipped += 1
            continue

        # Sort by midpoint ascending → positions 0..6
        buckets.sort(key=lambda b: b["midpoint_c"])
        center_c  = buckets[CENTER_IDX]["midpoint_c"]
        width_c   = buckets[CENTER_IDX]["width_c"]

        # Winning bucket = highest last price
        winner_idx    = max(range(N_BUCKETS), key=lambda i: buckets[i]["last_price"])
        winning_delta = winner_idx - CENTER_IDX
        label_vec     = [0] * N_BUCKETS
        label_vec[winner_idx] = 1

        target_date   = date.fromisoformat(target_date_str)
        resolution_ts = int(datetime(target_date.year, target_date.month,
                                     target_date.day, 0, 0, 0,
                                     tzinfo=timezone.utc).timestamp()) + 86400

        labels.append({
            "target_date":       target_date_str,
            "winning_delta":     winning_delta,
            "label":             label_vec,
            "center_midpoint_c": center_c,
            "bucket_width_c":    width_c,
            "is_celsius":        int(target_date >= CELSIUS_ERA_START),
            "resolution_ts":     resolution_ts,
            # bucket_order[i] = bucket_label at sorted position i (delta i - CENTER_IDX)
            "bucket_order":      [b["bucket_label"] for b in buckets],
            **season_onehot(target_date),
        })

    print(f"  Labels built: {len(labels)} dates, {skipped} skipped")
    return labels, skipped


# ---------------------------------------------------------------------------
# Step 3 — Build snapshots of the data (Polars)
# ---------------------------------------------------------------------------

def build_snapshots(prices_df: pl.DataFrame,
                    labels: list[dict]) -> pl.DataFrame:
    """
    Full Polars pipeline:
      1. Explode history arrays → flat (target_date, bucket_label, raw_ts, price)
      2. Filter to 08:00 UTC D-1 → 08:00 UTC D-0 window
      3. Snap timestamps to 15-min grid
      4. Build full expected grid per (target_date, bucket_label)
      5. Left-join actual prices onto full grid → forward-fill
      6. Pivot: group by (target_date, snapshot_ts) → prices list [delta -3..+3]
      7. Add hours_to_resolution

    Returns a Polars DataFrame with columns:
        target_date, snapshot_ts, hours_to_resolution, prices (list[float])
    """
    labels_by_date = {r["target_date"]: r for r in labels}
    valid_dates    = list(labels_by_date.keys())

    window_rows = []
    for r in labels:
        td = date.fromisoformat(r["target_date"])
        start_ts, end_ts = compute_window(td)
        window_rows.append({
            "target_date": r["target_date"],
            "start_ts": start_ts,
            "end_ts": end_ts,
            "resolution_ts": r["resolution_ts"],
        })
    window_df = pl.DataFrame(window_rows)

    #Based on distance from center bucket
    delta_rows = [
        {"target_date": r["target_date"],
         "bucket_label": bl,
         "delta": i - CENTER_IDX}
        for r in labels
        for i, bl in enumerate(r["bucket_order"])
    ]
    delta_df = pl.DataFrame(delta_rows)

    flat = (
        prices_df
        .filter(pl.col("target_date").is_in(valid_dates))
        .select(["target_date", "bucket_label", "history"])
        .explode("history")
        .unnest("history") # creates time and price
        .rename({"t": "raw_ts", "p": "price"})
        .join(window_df.select(["target_date", "start_ts", "end_ts"]),
              on="target_date")
        .filter(
            (pl.col("raw_ts") >= pl.col("start_ts")) &
            (pl.col("raw_ts") <  pl.col("end_ts"))
        )
        .with_columns(
            ((pl.col("raw_ts") // GRID_SECONDS) * GRID_SECONDS).alias("grid_ts")
        )
        .group_by(["target_date", "bucket_label", "grid_ts"])
        .agg(pl.col("price").last())
    )

    full_grid = (
        window_df
        .select(["target_date", "resolution_ts"])
        .join(
            window_df.with_columns(
                pl.int_ranges(
                    pl.col("start_ts"),
                    pl.col("end_ts"),
                    GRID_SECONDS,
                    dtype=pl.Int64,
                ).alias("grid_ts")
            )
            .explode("grid_ts")
            .select(["target_date", "grid_ts"]),
            on="target_date",
        )
        .join(delta_df, on="target_date")   # adds bucket_label + delta
    )

    filled = (
        full_grid
        .join(flat, on=["target_date", "bucket_label", "grid_ts"], how="left")
        .sort(["target_date", "delta", "grid_ts"])
        .with_columns(
            pl.col("price")
            .forward_fill()
            .over(["target_date", "delta"])
        )
        .drop_nulls("price") # drop leading nulls before first trade on any bucket
    )

    pivoted = (
        filled
        .group_by(["target_date", "grid_ts", "resolution_ts"],
                  maintain_order=True)
        .agg(
            pl.col("price")
            .sort_by(pl.col("delta"))
            .alias("prices")
        )
        .filter(pl.col("prices").list.len() == N_BUCKETS)
        .with_columns(
            ((pl.col("resolution_ts") - pl.col("grid_ts")) / 3600.0)
            .round(4)
            .alias("hours_to_resolution")
        )
        .rename({"grid_ts": "snapshot_ts"})
        .select(["target_date", "snapshot_ts", "hours_to_resolution", "prices"])
        .sort(["target_date", "snapshot_ts"])
    )

    skipped_dates = len(valid_dates) - pivoted["target_date"].n_unique()
    print(f"  Snapshots built: {len(pivoted):,} rows across "
          f"{pivoted['target_date'].n_unique()} dates "
          f"({skipped_dates} dates dropped — empty bucket in window)")
    return pivoted


# ---------------------------------------------------------------------------
# Step 4 — Align forecasts with the Polymarket Data
# (Polars)
# ---------------------------------------------------------------------------

def build_forecasts_aligned(forecasts_df: pl.DataFrame,
                             labels_by_date: dict,
                             snapshots_df: pl.DataFrame) -> pl.DataFrame:
    fc_rows   = []
    skipped_f = 0

    for row in forecasts_df.iter_rows(named=True):
        td = row["target_date"]
        td_str = td.isoformat() if isinstance(td, date) else str(td)
        if td_str not in labels_by_date:
            continue

        hourly_temp = row["hourly_temp"]
        if hourly_temp is None or any(v is None for v in hourly_temp):
            skipped_f += 1
            continue

        center_c = labels_by_date[td_str]["center_midpoint_c"]
        run_hour = int(row["model_run_hour"])
        avail_ts = forecast_availability_ts(date.fromisoformat(td_str), run_hour)

        fc_rows.append({
            "target_date":        td_str,
            "avail_ts":           avail_ts,
            "model_run_hour":     run_hour,
            "hourly_temp":        [round(t - center_c, 4) for t in hourly_temp],
            "hourly_precip":      [round(p, 4) for p in row["hourly_precip"]],
            "forecast_max_temp_c": round(row["forecast_max_temp"] - center_c, 4),
            "forecast_min_temp_c": round(row["forecast_min_temp"] - center_c, 4),
        })

    fc_avail_df = pl.DataFrame(fc_rows).sort("avail_ts")

    snaps_sorted = (
        snapshots_df
        .select(["target_date", "snapshot_ts"])
        .sort("snapshot_ts")
    )

    aligned = (
        snaps_sorted
        .join_asof(
            fc_avail_df,
            left_on="snapshot_ts",
            right_on="avail_ts",
            by="target_date",
            strategy="backward",
        )
        .drop_nulls("model_run_hour") 
        .sort(["target_date", "snapshot_ts"])
    )

    n_dropped = len(snaps_sorted) - len(aligned)
    return aligned


# ---------------------------------------------------------------------------
# Step 5 — Assemble the training data (DuckDB SQL Query)
# ---------------------------------------------------------------------------

def build_training_data(snapshots_path:  Path,
                        forecasts_path:  Path,
                        labels_path:     Path) -> pl.DataFrame:
    """
    DuckDB 3-way JOIN across the three intermediate JSONL files.
    Uses read_ndjson() so DuckDB handles list/struct columns natively.
    """
    con = duckdb.connect()
    training_df = con.execute(f"""
        SELECT
            s.target_date,
            s.snapshot_ts,
            s.hours_to_resolution,
            s.prices,
            f.model_run_hour,
            f.hourly_temp,
            f.hourly_precip,
            f.forecast_max_temp_c,
            f.forecast_min_temp_c,
            l.bucket_width_c,
            l.is_celsius,
            l.q1,
            l.q2,
            l.q3,
            l.q4,
            l.label
        FROM read_ndjson('{snapshots_path}')  s
        JOIN read_ndjson('{forecasts_path}')  f
            ON  s.target_date = f.target_date
            AND s.snapshot_ts = f.snapshot_ts
        JOIN read_ndjson('{labels_path}')     l
            ON  s.target_date = l.target_date
        ORDER BY s.target_date, s.snapshot_ts
    """).pl()
    con.close()
    
    return training_df

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prices_df    = pl.read_ndjson(RAW_PRICES)
    forecasts_df = pl.read_ndjson(RAW_FORECASTS)

    valid_dates = get_seven_bucket_dates(prices_df)

    labels, n_label_skipped = build_labels(prices_df, valid_dates)
    labels_by_date = {r["target_date"]: r for r in labels}


    labels_out = [{k: v for k, v in r.items() if k != "bucket_order"}
                  for r in labels]
    write_jsonl(labels_out, OUT_DIR / "labels.jsonl")


    snapshots_df = build_snapshots(prices_df, labels)
    write_jsonl(snapshots_df, OUT_DIR / "snapshots.jsonl")

    forecasts_aligned_df = build_forecasts_aligned(
        forecasts_df, labels_by_date, snapshots_df
    )
    write_jsonl(forecasts_aligned_df, OUT_DIR / "forecasts_aligned.jsonl")

    training_df = build_training_data(
        OUT_DIR / "snapshots.jsonl",
        OUT_DIR / "forecasts_aligned.jsonl",
        OUT_DIR / "labels.jsonl",
    )
    write_jsonl(training_df, OUT_DIR / "training_data.jsonl")

if __name__ == "__main__":
    main()