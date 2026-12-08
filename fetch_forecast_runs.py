"""Export real Open-Meteo fixed-offset forecasts in the SIH India CSV format.

The API provides hourly lead offsets, not one uninterrupted initialization
per UTC day. Each daily row is therefore tagged with its lead-day offset and
the latest nominal availability time of its component forecasts. The legacy
issue_time_utc column carries that cutoff, not a model initialization time.
"""

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
from threading import Lock
from time import monotonic, sleep

import numpy as np
import pandas as pd

from train_sih_india import (
    ARCHIVE_API,
    FORECAST_KEYS,
    PRESSURE_ENDPOINTS,
    REFERENCE_KEYS,
    REGIONS,
    ROOT,
    WEATHER_FIELDS,
    get_json,
    load_reference,
    write_atomic,
)


API = "https://previous-runs-api.open-meteo.com/v1/forecast"
PROTOCOL = "open_meteo_previous_runs"
PRIMARY = "gfs_seamless"
PARTNERS = ("ecmwf_ifs025", "gem_seamless", "icon_seamless")
LEADS = tuple(range(1, 8))
HOURLY_FIELDS = {
    "temperature_2m": "temp_c",
    "precipitation": "rain_mm",
    "surface_pressure": "pressure_hpa",
    "wind_speed_10m": "wind_kmh",
    "relative_humidity_2m": "humidity_pct",
}
OUTPUT_FIELDS = FORECAST_KEYS + ["model"] + WEATHER_FIELDS + PRESSURE_ENDPOINTS + [
    "lead_day", "forecast_protocol",
]
SITE_PARAMS = {
    "latitude": ",".join(str(lat) for _, lat, _ in REGIONS.values()),
    "longitude": ",".join(str(lon) for _, _, lon in REGIONS.values()),
    "timezone": "GMT",
    "cell_selection": "nearest",
}
CACHE_DIR = Path(gettempdir()) / "sih26079_previous_runs_v1"
REQUEST_LOCK = Lock()
NEXT_REQUEST = 0.0


def fetch_locations(endpoint, params):
    global NEXT_REQUEST
    for attempt in range(4):
        # A multi-location and multi-variable request counts as multiple
        # calls on the free service. Stagger requests from all workers.
        with REQUEST_LOCK:
            sleep(max(0, NEXT_REQUEST - monotonic()))
            NEXT_REQUEST = monotonic() + 14
        try:
            response = get_json(endpoint, {**SITE_PARAMS, **params})
            break
        except ValueError as error:
            if "HTTP 429" not in str(error) or "Minutely" not in str(error) or attempt == 3:
                raise
            print("Open-Meteo minute quota reached. Waiting 65 seconds before retrying.", flush=True)
            with REQUEST_LOCK:
                NEXT_REQUEST = max(NEXT_REQUEST, monotonic() + 65)
    if not isinstance(response, list) or len(response) != len(REGIONS):
        raise ValueError("Open-Meteo did not return ten location responses.")
    for index, (region, payload) in enumerate(zip(REGIONS, response)):
        if payload.get("location_id", index) != index:
            raise ValueError(f"Unexpected location order at {region}.")
        yield region, payload


def daily_rows(region, model, response, days):
    hourly = pd.DataFrame(response["hourly"]).set_index("time")
    hourly.index = pd.to_datetime(hourly.index)
    # State variables describe the instant. Hourly precipitation covers the
    # preceding hour, so use hours 01 through next midnight for its UTC sum.
    hours = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq="h")
    hourly = hourly.reindex(hours)
    result = []
    for lead in LEADS:
        columns = [f"{name}_previous_day{lead}" for name in HOURLY_FIELDS]
        data = hourly.reindex(columns=columns).to_numpy(dtype=float)
        states = data[:-1].reshape(len(days), 24, len(columns))
        wet = data[1:, 1].reshape(len(days), 24)
        means = states.mean(axis=1)
        means[:, 1] = wet.sum(axis=1)
        daily = pd.DataFrame(means, columns=WEATHER_FIELDS)
        daily["pressure_start_hpa"] = data[0:-1:24, 2]
        daily["pressure_end_hpa"] = data[24::24, 2]
        daily["region"], daily["model"], daily["lead_day"] = region, model, lead
        daily["valid_date"] = days
        daily["issue_time_utc"] = (days + pd.Timedelta(days=1 - lead)).tz_localize("UTC")
        daily["forecast_protocol"] = PROTOCOL
        counts = daily[WEATHER_FIELDS + PRESSURE_ENDPOINTS]
        complete = np.isfinite(counts).all(axis=1)
        physical = daily["rain_mm"].ge(0) & daily["wind_kmh"].ge(0) & daily["humidity_pct"].between(0, 100)
        result.append(daily.loc[complete & physical, OUTPUT_FIELDS])
    return pd.concat(result, ignore_index=True)


def fetch_chunk(job):
    model, start, end = job
    days = pd.date_range(start, end)
    parameters = {
        "models": model,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "hourly": ",".join(f"{field}_previous_day{lead}" for lead in LEADS for field in HOURLY_FIELDS),
        "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
    }
    fingerprint = hashlib.sha256(repr((SITE_PARAMS, parameters)).encode()).hexdigest()[:18]
    cache = CACHE_DIR / f"{model}_{start:%Y%m%d}_{fingerprint}.csv"
    if cache.is_file():
        daily = pd.read_csv(cache, parse_dates=["valid_date", "issue_time_utc"])
        source = "cached"
    else:
        daily = pd.concat([
            daily_rows(region, model, response, days)
            for region, response in fetch_locations(API, parameters)
        ], ignore_index=True)
        write_atomic(daily, cache)
        source = "fetched"
    print(f"{model:<15} {start:%Y-%m-%d} to {end:%Y-%m-%d}: {len(daily):,} complete rows ({source})", flush=True)
    return daily


def choose_window(forecasts):
    for last_lead in reversed(LEADS):
        lead_rows = forecasts.loc[forecasts["lead_day"].le(last_lead)]
        daily_count = lead_rows.groupby(["model", "valid_date"]).size().unstack("model", fill_value=0)
        complete = daily_count.eq(len(REGIONS) * last_lead)
        candidates = []
        for order, partner in enumerate(PARTNERS):
            if PRIMARY not in complete or partner not in complete:
                continue
            days = complete.index[complete[PRIMARY] & complete[partner]]
            if days.empty:
                continue
            group = pd.Series(days, index=days).diff().ne(pd.Timedelta(days=1)).cumsum()
            for _, window in pd.Series(days, index=days).groupby(group):
                candidates.append((len(window), -order, partner, window.iloc[0], window.iloc[-1]))
        if candidates:
            _, _, partner, start, end = max(candidates)
            chosen = lead_rows.loc[
                lead_rows["model"].isin((PRIMARY, partner)) & lead_rows["valid_date"].between(start, end)
            ]
            return chosen.sort_values(["valid_date", "region", "lead_day", "model"]), partner, last_lead
    raise ValueError("No matched pair had a complete day across all ten regions.")


def fetch_precipitation_reference(start, end):
    frames = []
    for region, response in fetch_locations(ARCHIVE_API, {
        "models": "era5", "precipitation_unit": "mm", "hourly": "precipitation",
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    }):
        hourly = pd.DataFrame(response["hourly"]).set_index("time")
        hourly.index = pd.to_datetime(hourly.index)
        hours = pd.date_range(start + pd.Timedelta(hours=1), end + pd.Timedelta(days=1), freq="h")
        amounts = hourly["precipitation"].reindex(hours).to_numpy(dtype=float).reshape(-1, 24)
        daily = pd.DataFrame({
            "region": region, "valid_date": pd.date_range(start, end),
            "precipitation_mm": amounts.sum(axis=1),
        })
        if not np.isfinite(daily["precipitation_mm"]).all() or daily["precipitation_mm"].lt(0).any():
            raise ValueError(f"ERA5 total precipitation is incomplete for {region}.")
        frames.append(daily)
    return pd.concat(frames, ignore_index=True)[REFERENCE_KEYS + ["precipitation_mm"]]


def icon_supports_day_seven(days):
    counts = []
    for region, response in fetch_locations(API, {
        "models": "icon_seamless", "hourly": "temperature_2m_previous_day7",
        "start_date": days[0].strftime("%Y-%m-%d"), "end_date": days[-1].strftime("%Y-%m-%d"),
    }):
        hourly = pd.DataFrame(response["hourly"])
        hourly["day"] = pd.to_datetime(hourly["time"]).dt.normalize()
        counts.append(hourly.groupby("day")["temperature_2m_previous_day7"].count().rename(region))
    complete_days = pd.concat(counts, axis=1).eq(24).all(axis=1).sum()
    print(f"ICON Day 7 probe: {complete_days:,} days with all 24 temperature values at every location.")
    return bool(complete_days)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-csv", type=Path, default=ROOT / "data" / "sih_india_era5_daily.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "sih_india_forecast_runs.csv")
    parser.add_argument(
        "--icon-day7-unavailable", action="store_true",
        help="Reuse a full-year ICON coverage probe that found no complete Day 7 temperature data.",
    )
    args = parser.parse_args()
    if not args.reference_csv.is_file():
        parser.error(f"Missing ERA5 reference: {args.reference_csv}")
    reference = load_reference(args.reference_csv)
    print("Study coordinates are defined in train_sih_india.REGIONS. The ERA5 CSV stores region names and dates.")
    print("Previous Runs limits the requested models to offsets 1–7. Days 8–10 were unavailable in live probes.")
    print("Archive documentation and 2022–2023 probes show no paired all-variable history before 2024.")
    days = pd.DatetimeIndex(reference["valid_date"].unique()).sort_values()
    days = days[days.year == 2024]
    # Split requests to keep each response within the free API's size and time limits.
    include_icon = not args.icon_day7_unavailable and icon_supports_day_seven(days)
    if not include_icon:
        print("ICON is ineligible for a complete Day 1–7 window. It remains a fallback for shorter horizons.")
    chunks = [(days[offset], days[min(offset + 45, len(days)) - 1]) for offset in range(0, len(days), 45)]
    models = (PRIMARY, *PARTNERS) if include_icon else (PRIMARY, *PARTNERS[:2])
    jobs = [(model, start, end) for start, end in chunks for model in models]
    with ThreadPoolExecutor(max_workers=4) as pool:
        daily = pd.concat(pool.map(fetch_chunk, jobs), ignore_index=True)
        try:
            output, partner, highest_lead = choose_window(daily)
        except ValueError:
            if include_icon:
                raise
            highest_lead = 0
        if not include_icon and highest_lead < max(LEADS):
            fallback = list(pool.map(fetch_chunk, [("icon_seamless", start, end) for start, end in chunks]))
            daily = pd.concat([daily, *fallback], ignore_index=True)
            output, partner, highest_lead = choose_window(daily)
    first, last = output["valid_date"].min(), output["valid_date"].max()
    print(f"Selected {PRIMARY} + {partner}: {first:%Y-%m-%d} to {last:%Y-%m-%d}, Day 1–{highest_lead}.")
    for model in daily["model"].unique():
        subset = daily.loc[daily["model"].eq(model)]
        latest = int(subset["lead_day"].max()) if not subset.empty else 0
        print(f"{model}: {len(subset):,} complete rows, highest populated lead {latest}.")
    reference_path = args.output.with_suffix(".precipitation.csv")
    write_atomic(fetch_precipitation_reference(first, last), reference_path)
    write_atomic(output, args.output)
    print(f"Saved {len(output):,} rows to {args.output} and matching ERA5 precipitation to {reference_path}.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"Previous Runs download: {error}", file=sys.stderr)
        sys.exit(1)
