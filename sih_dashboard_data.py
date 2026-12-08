"""Forecast inputs, post-hoc probability calibration, and planning ranges."""

import json
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from train_sih_india import explain_predictions, plain_reasons


FORECAST_API = "https://api.open-meteo.com/v1/forecast"
GEOCODING_API = "https://geocoding-api.open-meteo.com/v1/search"
FIELDS = {
    "temperature_2m": "temp_c",
    "precipitation": "rain_mm",
    "surface_pressure": "pressure_hpa",
    "wind_speed_10m": "wind_kmh",
    "relative_humidity_2m": "humidity_pct",
}
LEADS = tuple(range(1, 8))
LOW_BOUNDARY, HIGH_BOUNDARY = 0.03, 0.08
RISK_MODEL = "XGBoost"
RISK_COLORS = {"High confidence": "#8ee3b6", "Moderate confidence": "#f3c577", "Low confidence": "#ffa09a"}


def get_json(endpoint, params):
    with urlopen(f"{endpoint}?{urlencode(params)}", timeout=12) as response:
        return json.load(response)


def search_india(query):
    result = get_json(GEOCODING_API, {"name": query, "countryCode": "IN", "count": 8, "language": "en"})
    return [item for item in result.get("results", []) if item.get("country_code") == "IN"]


def study_region(city, regions):
    state = city.get("admin1", "")
    if state in regions:
        return state
    latitude, longitude = city["latitude"], city["longitude"]
    def distance(location):
        _, lat, lon = location
        return (lat - latitude) ** 2 + ((lon - longitude) * np.cos(np.radians(latitude))) ** 2
    return min(regions, key=lambda region: distance(regions[region]))


def daily_live_features(sites, sources, fetched_at):
    """sites contains (region, place, latitude, longitude) tuples."""
    payload = get_json(FORECAST_API, {
        "latitude": ",".join(str(lat) for _, _, lat, _ in sites),
        "longitude": ",".join(str(lon) for _, _, _, lon in sites),
        "hourly": ",".join(FIELDS),
        "models": ",".join(sources), "timezone": "GMT", "forecast_days": 9,
        "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
        "cell_selection": "nearest",
    })
    responses = payload if isinstance(payload, list) else [payload]
    if len(responses) != len(sites):
        raise ValueError("Open-Meteo returned an unexpected number of locations.")
    first = fetched_at.tz_convert("UTC").normalize().tz_localize(None) + pd.Timedelta(days=1)
    dates = pd.date_range(first, periods=len(LEADS))
    hour_index = pd.date_range(first, dates[-1] + pd.Timedelta(days=1), freq="h")
    rows = []
    for index, ((region, place, lat, lon), response) in enumerate(zip(sites, responses)):
        if response.get("location_id", index) != index:
            raise ValueError("Open-Meteo returned locations in an unexpected order.")
        hourly = pd.DataFrame(response["hourly"]).set_index("time")
        hourly.index = pd.to_datetime(hourly.index)
        hourly = hourly.reindex(hour_index)
        model_values = []
        for source in sources:
            fields = [f"{key}_{source}" for key in FIELDS]
            data = hourly.reindex(columns=fields).to_numpy(dtype=float)
            states = data[:-1].reshape(len(LEADS), 24, len(fields))
            values = states.mean(axis=1)
            values[:, 1] = data[1:, 1].reshape(len(LEADS), 24).sum(axis=1)
            trend = data[24::24, 2] - data[:-1:24, 2]
            model_values.append((values, trend))
        left, right = model_values
        site = pd.DataFrame((left[0] + right[0]) / 2, columns=list(FIELDS.values()))
        disagreement = np.abs(left[0] - right[0])
        site["temp_disagreement_c"], site["rain_disagreement_mm"], site["pressure_disagreement_hpa"] = disagreement[:, :3].T
        site["pressure_trend_hpa"] = (left[1] + right[1]) / 2
        valid = np.isfinite(site).all(axis=1) & site["rain_mm"].ge(0)
        site["lead_day"], site["valid_date"], site["month"] = LEADS, dates, dates.month
        site["region"], site["place"], site["lat"], site["lon"] = region, place, lat, lon
        rows.append(site.loc[valid])
    return pd.concat(rows, ignore_index=True)


def calibration_input(probability):
    return logit(np.clip(np.asarray(probability), 1e-5, 1 - 1e-5)).reshape(-1, 1)


def fit_calibration(archive):
    dates = sorted(archive["valid_date"].unique())
    cutoff = pd.Timestamp(dates[int(len(dates) * 0.6)])
    earlier = archive.loc[archive["valid_date"].lt(cutoff)]
    later = archive.loc[
        archive["valid_date"].ge(cutoff) & archive["issue_time_utc"].ge(cutoff.tz_localize("UTC"))
    ]
    field = f"{RISK_MODEL}_risk"
    if earlier["is_bust"].nunique() != 2 or later.empty:
        raise ValueError("The saved archive does not have enough chronological calibration coverage.")
    calibrator = LogisticRegression().fit(calibration_input(earlier[field]), earlier["is_bust"])
    adjusted = calibrator.predict_proba(calibration_input(later[field]))[:, 1]
    diagnostics = {
        "fit_end": earlier["valid_date"].max(), "check_start": cutoff, "check_rows": len(later),
        "raw_brier": brier_score_loss(later["is_bust"], later[field]),
        "adjusted_brier": brier_score_loss(later["is_bust"], adjusted),
    }
    return calibrator, diagnostics


def risk_status(risk):
    if risk < LOW_BOUNDARY:
        return "High confidence"
    if risk < HIGH_BOUNDARY:
        return "Moderate confidence"
    return "Low confidence"


def add_confidence(rows, calibrator, raw):
    result = rows.copy()
    result["raw_risk"] = raw
    result["risk"] = calibrator.predict_proba(calibration_input(raw))[:, 1]
    result["confidence"] = 1 - result["risk"]
    result["status"] = result["risk"].map(risk_status)
    return result


def score_forecasts(rows, bundle, calibrator):
    if rows.empty:
        return rows
    model = bundle["models"][RISK_MODEL]
    features = rows[bundle["features"]]
    scores = add_confidence(rows, calibrator, model.predict_proba(features)[:, 1])
    contributions = explain_predictions(model, bundle["shap_explainers"][RISK_MODEL], features)
    scores["reason"] = contributions.apply(plain_reasons, axis=1)
    details = {
        "temp_disagreement_c": ("temperature disagreement", "°C"),
        "rain_disagreement_mm": ("precipitation disagreement", "mm"),
        "pressure_disagreement_hpa": ("pressure disagreement", "hPa"),
        "pressure_trend_hpa": ("pressure change over 24 hours", "hPa"),
    }
    for index, row in contributions.drop(columns="baseline").iterrows():
        relevant = row.abs().nlargest(2).index.intersection(details)
        scores.loc[index, "driver_detail"] = " · ".join(
            f"{details[key][0]}: {scores.at[index, key]:+.1f} {details[key][1]}"
            if key == "pressure_trend_hpa" else f"GFS–GEM {details[key][0]}: {scores.at[index, key]:.1f} {details[key][1]}"
            for key in relevant
        )
    return scores


def archive_snapshot(bundle, calibrator):
    archive = bundle["regional_test_archive"]
    sizes = archive.groupby("issue_time_utc").size()
    cutoff = sizes.loc[sizes.eq(len(bundle["regions"]) * len(LEADS))].index.max()
    if pd.isna(cutoff):
        raise ValueError("The archive contains no complete ten-region snapshot.")
    rows = archive.loc[archive["issue_time_utc"].eq(cutoff)].copy()
    rows[["place", "lat", "lon"]] = pd.DataFrame(
        [bundle["regions"][name] for name in rows["region"]], index=rows.index,
    )
    rows["reason"] = rows["xgb_reason"]
    return add_confidence(rows, calibrator, rows[f"{RISK_MODEL}_risk"]), cutoff


def matched_lead_window(rows):
    """Keep the same region and verification date pairs at each lead."""
    rows = rows.loc[rows["lead_day"].isin(LEADS)]
    counts = rows.groupby(["region", "valid_date"])["lead_day"].transform("nunique")
    return rows.loc[counts.eq(len(LEADS))]


def planning_ranges(archive, row):
    lead = archive.loc[archive["lead_day"].eq(row["lead_day"])]
    if row["risk"] >= LOW_BOUNDARY:
        busts = lead.loc[lead["is_bust"].eq(1)]
        lead = busts if len(busts) >= 20 else archive.loc[archive["is_bust"].eq(1)]
    ranges = []
    for field in ("temp_c", "rain_mm"):
        offsets = lead[f"actual_{field}"] - lead[field]
        low, high = offsets.quantile([0.1, 0.9])
        if field == "rain_mm":
            low, high = max(-row[field], low), max(-row[field], high)
        ranges.append((row[field] + min(0, low), row[field] + max(0, high)))
    return ranges
