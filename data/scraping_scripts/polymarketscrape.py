"""
ingestion/polymarket.py

For each London daily highest-temperature market (Jan 22 2025 – Apr 13 2026):
  1. Derive the event slug using documented naming rules
  2. Fetch event metadata from the Gamma API → get all bucket markets + token IDs
  3. For each bucket, fetch 15-min price history for the target date from the CLOB API

Output: data/raw/polymarket/london_prices.jsonl
One record per (target_date, bucket):
    target_date  : str   "2025-01-22"
    bucket_label : str   "8°C"
    token_id     : str   CLOB Yes-token ID
    condition_id : str   market condition ID
    history      : list[{t: int, p: float}]  15-min snapshots
"""

import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"

FIRST_DATE = date(2025, 1, 22)
LAST_DATE = date(2026, 4, 13)

OUTPUT_PATH = Path("data/raw/polymarket/london_prices.jsonl")

SLEEP_GAMMA = 0.04   # 40 ms
SLEEP_CLOB = 0.04  

# ---------------------------------------------------------------------------
# Slug generation
# ---------------------------------------------------------------------------

FULL_MONTHS = [
    "", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december"
]

# Special-case suffixes for Feb 1 and Feb 2 2026 (observed from live URLs)
SLUG_OVERRIDES = {
    date(2026, 2, 1): "highest-temperature-in-london-on-february-1-684",
    date(2026, 2, 2): "highest-temperature-in-london-on-february-2-587",
}

BASE = "highest-temperature-in-london-on-"

def make_slug(d: date) -> str:
    """
    Generate the Polymarket event slug for a given target date.
    """
    if d in SLUG_OVERRIDES:
        return SLUG_OVERRIDES[d]

    day   = d.day
    month = d.month
    year  = d.year

    if year == 2025:
        if month == 1:
            return f"{BASE}jan-{day}"
        else:
            return f"{BASE}{FULL_MONTHS[month]}-{day}"

    elif year == 2026:
        if month == 1:
            return f"{BASE}january-{day}"
        else:
            # Feb 3 onwards and all later months include year
            return f"{BASE}{FULL_MONTHS[month]}-{day}-2026"

    raise ValueError(f"No slug rule defined for {d}")


# ---------------------------------------------------------------------------
# Gamma API — fetch event by slug
# ---------------------------------------------------------------------------

def fetch_event(slug: str) -> dict | None:
    """
    GET /events/slug/{slug}
    Returns the event dict, or None if not found or on error.
    Prints a clear error message on 404 so missing slugs are obvious.
    """
    url  = f"{GAMMA_URL}/events/slug/{slug}"
    resp = requests.get(url, timeout=15)

    if resp.status_code == 404:
        print(f"SLUG NOT FOUND: {slug}")
        print(f"Full URL: {url}")
        return None

    if not resp.ok:
        print(f"Gamma error {resp.status_code} for {slug}: {resp.text[:120]}")
        return None

    data = resp.json()

    # The endpoint may return a list or a single object depending on version
    if isinstance(data, list):
        if len(data) == 0:
            print(f"SLUG NOT FOUND (empty list): {slug}")
            return None
        data = data[0]

    return data


def parse_markets(event: dict) -> list[dict]:
    """
    Extract bucket markets from an event response.
    Each returned dict has:
        question     : str   bucket label e.g. "8°C"
        condition_id : str
        token_id     : str   Yes-token (clobTokenIds[0])
    """
    markets = event.get("markets", [])
    result  = []

    for m in markets:
        # clobTokenIds is returned as a JSON-stringified string
        raw_ids = m.get("clobTokenIds", "[]")
        token_ids = json.loads(raw_ids) if isinstance(raw_ids, str) else raw_ids

        if not token_ids:
            continue

        result.append({
            "question":     m.get("question", ""),
            "condition_id": m.get("conditionId", ""),
            "token_id":     token_ids[0],   # index 0 = Yes outcome
        })

    return result


# ---------------------------------------------------------------------------
# CLOB API — fetch 15-min price history for one token
# ---------------------------------------------------------------------------

def fetch_price_history(token_id: str, target_date: date) -> list[dict]:
    """
    GET /prices-history
    Returns list of {t: unix_timestamp, p: price} at 15-min fidelity
    for the 48 hours ending at midnight after target_date:
        start: 00:00 UTC on (target_date - 1 day)
        end:   00:00 UTC on (target_date + 1 day)
    If the market opened less than 48 hours before resolution,
    the API returns whatever history exists within the window.
    """
    end_ts   = int(datetime(target_date.year, target_date.month, target_date.day,
                            tzinfo=timezone.utc).timestamp()) + 86400
    start_ts = end_ts - 86400 * 2   # 48 hours before end

    resp = requests.get(
        f"{CLOB_URL}/prices-history",
        params={
            "market":   token_id,
            "startTs":  start_ts,
            "endTs":    end_ts,
            "fidelity": 15,
        },
        timeout=15,
    )

    return resp.json().get("history", [])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def fetch_all(output_path: Path = OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    target_dates = []
    d = FIRST_DATE
    while d <= LAST_DATE:
        target_dates.append(d)
        d += timedelta(days=1)

    total_buckets  = 0
    total_errors   = 0
    skipped_dates  = 0

    out_f = open(output_path, "a", encoding="utf-8")

    for i, target_date in enumerate(target_dates):
        slug = make_slug(target_date)


        #Event data
        event = fetch_event(slug)

        time.sleep(SLEEP_GAMMA)

        if event is None:
            skipped_dates += 1
            continue

        markets = parse_markets(event)
        if not markets:
            skipped_dates += 1
            continue

        #Price history
        date_buckets = 0
        for mkt in markets:
            try:
                history = fetch_price_history(mkt["token_id"], target_date)
            except Exception as e:
                total_errors += 1
                time.sleep(SLEEP_CLOB)
                continue

            if not history:
                total_errors += 1
                time.sleep(SLEEP_CLOB)
                continue

            record = {
                "target_date":  str(target_date),
                "bucket_label": mkt["question"],
                "token_id":     mkt["token_id"],
                "condition_id": mkt["condition_id"],
                "history":      history,
            }
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()

            total_buckets += 1
            date_buckets  += 1
            time.sleep(SLEEP_CLOB)

    out_f.close()


if __name__ == "__main__":
    fetch_all()