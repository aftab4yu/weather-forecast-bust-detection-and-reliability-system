"""SIH26079 training and source audit for genuine paired Day 1–10 forecasts.

The forecast CSV must contain one row per region, UTC 00:00 issue, model and
UTC verification day. Day 1 is the UTC day after initialization (hours 24–48),
and Day 10 is hours 240–264. Use the study coordinates in REGIONS. Temperature,
wind, pressure and humidity are daily means. Rain is the daily total in mm,
excluding snowfall. Provide instantaneous surface pressure at both boundaries
of the verification day from the same forecast run.

Required columns are FORECAST_KEYS, model, WEATHER_FIELDS, pressure_start_hpa,
and pressure_end_hpa. Each row must come from the named model's original run.
Open-Meteo's stitched Historical Forecast API cannot supply that CSV.

Files tagged open_meteo_previous_runs follow a separate evaluation protocol.
For these files issue_time_utc is the latest nominal availability cutoff,
lead_day is the API offset, and rain_mm denotes total precipitation. Both
pressure boundaries use the same offset series. A matching ERA5 precipitation
sidecar is required. The split stays chronological within the available dates.
"""

import argparse
import json
import pickle
import sys
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MODEL_IDS = ("gfs_seamless", "ecmwf_ifs025")
PREVIOUS_RUNS_PROTOCOL = "open_meteo_previous_runs"
PREVIOUS_RUNS_PARTNERS = ("ecmwf_ifs025", "gem_seamless", "icon_seamless")
YEARS = (2022, 2023, 2024)
REGIONS = {
    "Punjab": ("Ludhiana", 30.90, 75.86),
    "Rajasthan": ("Jaipur", 26.91, 75.79),
    "Odisha": ("Bhubaneswar", 20.30, 85.82),
    "Kerala": ("Kochi", 9.97, 76.28),
    "Maharashtra": ("Mumbai", 19.08, 72.88),
    "Uttar Pradesh": ("Lucknow", 26.85, 80.95),
    "West Bengal": ("Kolkata", 22.57, 88.36),
    "Tamil Nadu": ("Chennai", 13.08, 80.27),
    "Gujarat": ("Ahmedabad", 23.02, 72.57),
    "Himachal Pradesh": ("Shimla", 31.10, 77.17),
}
DAILY_FIELDS = {
    "temperature_2m_mean": "temp_c",
    "rain_sum": "rain_mm",
    "surface_pressure_mean": "pressure_hpa",
    "wind_speed_10m_mean": "wind_kmh",
    "relative_humidity_2m_mean": "humidity_pct",
}
WEATHER_FIELDS = list(DAILY_FIELDS.values())
FORECAST_KEYS = ["region", "issue_time_utc", "valid_date"]
REFERENCE_KEYS = ["region", "valid_date"]
PRESSURE_ENDPOINTS = ["pressure_start_hpa", "pressure_end_hpa"]
TEMP_BUST_C = 4.0
RAIN_BUST_MM = 20.0
FEATURE_LABELS = {
    "lead_day": "the number of days ahead",
    "temp_c": "the predicted temperature",
    "rain_mm": "the predicted precipitation",
    "pressure_hpa": "the predicted surface pressure",
    "wind_kmh": "the predicted wind speed",
    "humidity_pct": "the predicted humidity",
    "temp_disagreement_c": "the difference between the two temperature forecasts",
    "rain_disagreement_mm": "the difference between the two precipitation forecasts",
    "pressure_disagreement_hpa": "the difference between the two pressure forecasts",
    "pressure_trend_hpa": "the expected pressure change over 24 hours",
    "region": "the location",
    "month": "the month",
}
FEATURES = list(FEATURE_LABELS)


def get_json(endpoint, params):
    url = f"{endpoint}?{urlencode(params)}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                detail = error.read(500).decode(errors="replace")
                raise ValueError(f"Open-Meteo returned HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        sleep(2 ** attempt)


def audit_forecasts():
    _, lat, lon = REGIONS["Punjab"]
    for year in YEARS:
        day = f"{year}-07-01"
        result = get_json(HISTORICAL_API, {
            "latitude": lat, "longitude": lon, "timezone": "GMT",
            "start_date": day, "end_date": day,
            "models": ",".join(MODEL_IDS), "hourly": "temperature_2m",
        })
        hourly = result["hourly"]
        counts = " | ".join(
            f"{model}: {sum(value is not None for value in hourly[f'temperature_2m_{model}'])}"
            for model in MODEL_IDS
        )
        print(f"Stitched forecast sample, Ludhiana, {day} (temperature hours): {counts}")


def write_atomic(obj, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        if isinstance(obj, pd.DataFrame):
            obj.to_csv(temporary, index=False)
        else:
            with temporary.open("wb") as file:
                pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_reference(path):
    if path.exists():
        reference = pd.read_csv(path)
    else:
        frames = []
        for year in YEARS:
            responses = get_json(ARCHIVE_API, {
                "latitude": ",".join(str(lat) for _, lat, _ in REGIONS.values()),
                "longitude": ",".join(str(lon) for _, _, lon in REGIONS.values()),
                "timezone": "GMT", "models": "era5", "cell_selection": "nearest",
                "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
                "daily": ",".join(DAILY_FIELDS),
                "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
            })
            if not isinstance(responses, list) or len(responses) != len(REGIONS):
                raise ValueError(f"ERA5 did not return all {len(REGIONS)} locations for {year}.")
            for index, (region, response) in enumerate(zip(REGIONS, responses)):
                if response.get("location_id", index) != index:
                    raise ValueError("Unexpected ERA5 location order.")
                daily = pd.DataFrame(response["daily"]).rename(columns={"time": "valid_date", **DAILY_FIELDS})
                frames.append(daily.assign(region=region)[REFERENCE_KEYS + WEATHER_FIELDS])
            print(f"Fetched ERA5 verification data for {year} across {len(REGIONS)} regions.", flush=True)
        reference = pd.concat(frames, ignore_index=True)

    reference = reference.loc[:, REFERENCE_KEYS + WEATHER_FIELDS].copy()
    reference["valid_date"] = pd.to_datetime(reference["valid_date"], errors="raise")
    reference[WEATHER_FIELDS] = reference[WEATHER_FIELDS].apply(pd.to_numeric, errors="raise")
    expected = pd.MultiIndex.from_product(
        [REGIONS, pd.date_range("2022-01-01", "2024-12-31")], names=REFERENCE_KEYS,
    )
    present = pd.MultiIndex.from_frame(reference[REFERENCE_KEYS])
    if not present.is_unique or len(present) != len(expected) or len(expected.difference(present)):
        raise ValueError("ERA5 reference must contain every region and UTC day in 2022–2024 exactly once.")
    if not np.isfinite(reference[WEATHER_FIELDS]).all().all():
        raise ValueError("ERA5 reference contains missing or non-finite values.")
    reference = reference.sort_values(REFERENCE_KEYS, ignore_index=True)
    if not path.exists():
        write_atomic(reference, path)
    print(f"ERA5 reference: {len(reference):,} region-days at one study point per region ({path}).")
    return reference


def make_examples(forecast_path, reference):
    fields = WEATHER_FIELDS + PRESSURE_ENDPOINTS
    required = FORECAST_KEYS + ["model"] + fields
    runs = pd.read_csv(forecast_path, usecols=lambda name: name in required + ["forecast_protocol", "lead_day"])
    if missing := set(required) - set(runs):
        raise ValueError(f"Missing forecast columns: {sorted(missing)}")
    if runs.empty:
        raise ValueError("The forecast file contains no rows.")
    fixed_offsets = "forecast_protocol" in runs
    if fixed_offsets:
        if not runs["forecast_protocol"].eq(PREVIOUS_RUNS_PROTOCOL).all() or "lead_day" not in runs:
            raise ValueError("Expected a single supported forecast protocol with an explicit lead_day.")
        models = set(runs["model"].dropna())
        partners = models.intersection(PREVIOUS_RUNS_PARTNERS)
        if len(models) != 2 or MODEL_IDS[0] not in models or len(partners) != 1:
            raise ValueError("Previous Runs data must contain GFS and one supported partner model.")
        model_ids = (MODEL_IDS[0], next(iter(partners)))
    else:
        model_ids = MODEL_IDS
    runs["issue_time_utc"] = pd.to_datetime(runs["issue_time_utc"], utc=True, errors="raise")
    runs["valid_date"] = pd.to_datetime(runs["valid_date"], utc=True, errors="raise").dt.tz_localize(None)
    issue_day = runs["issue_time_utc"].dt.tz_localize(None)
    if (
        runs[FORECAST_KEYS + ["model"]].isna().any().any()
        or not runs["region"].isin(REGIONS).all()
        or not runs["model"].isin(model_ids).all()
        or not issue_day.eq(issue_day.dt.normalize()).all()
        or not runs["valid_date"].eq(runs["valid_date"].dt.normalize()).all()
    ):
        raise ValueError("Expected known regions and models and UTC timestamps aligned to midnight.")
    lead_from_dates = (runs["valid_date"] - issue_day).dt.days
    if fixed_offsets:
        lead = pd.to_numeric(runs["lead_day"], errors="raise")
        if not lead.between(1, 7).all() or not lead.eq(lead_from_dates + 1).all():
            raise ValueError("Fixed offsets must be Days 1–7 with cutoff equal to verification end minus the lead offset.")
        runs["lead_day"] = lead.astype(int)
        reference = match_total_precipitation(forecast_path, runs, reference)
    else:
        runs["lead_day"] = lead_from_dates
        if not runs["lead_day"].between(1, 10).all():
            raise ValueError("The forecast file must contain genuine Day 1–10 verification days after issue.")
    if runs.duplicated(FORECAST_KEYS + ["model"]).any():
        raise ValueError("Duplicate region, issue, verification day and forecast model.")
    runs[fields] = runs[fields].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(runs[fields]).all().all():
        raise ValueError("Forecast values and both pressure boundaries must be finite.")
    if (runs[["rain_mm", "wind_kmh"]] < 0).any().any() or not runs["humidity_pct"].between(0, 100).all():
        raise ValueError("Rain and wind must be nonnegative and humidity must be a percentage from 0 to 100.")

    pair_keys = FORECAST_KEYS + ["lead_day"]
    primary = runs.loc[runs["model"].eq(model_ids[0]), pair_keys + fields]
    partner = runs.loc[runs["model"].eq(model_ids[1]), pair_keys + fields]
    pairs = primary.merge(partner, on=pair_keys, suffixes=("_gfs", "_partner"), validate="one_to_one")
    unmatched = len(runs) - 2 * len(pairs)
    if fixed_offsets and unmatched:
        raise ValueError(f"Previous Runs data contains {unmatched:,} unmatched forecast rows.")
    print(f"Paired {len(pairs):,} matching forecasts. Unmatched model rows: {unmatched:,}.")
    for field in WEATHER_FIELDS:
        pairs[field] = (pairs[f"{field}_gfs"] + pairs[f"{field}_partner"]) / 2
    for field, feature in (
        ("temp_c", "temp_disagreement_c"), ("rain_mm", "rain_disagreement_mm"),
        ("pressure_hpa", "pressure_disagreement_hpa"),
    ):
        pairs[feature] = (pairs[f"{field}_gfs"] - pairs[f"{field}_partner"]).abs()
    pairs["pressure_trend_hpa"] = (
        pairs["pressure_end_hpa_gfs"] - pairs["pressure_start_hpa_gfs"]
        + pairs["pressure_end_hpa_partner"] - pairs["pressure_start_hpa_partner"]
    ) / 2
    pairs["month"] = pairs["valid_date"].dt.month
    actual = reference.rename(columns={field: f"actual_{field}" for field in WEATHER_FIELDS})
    examples = pairs.merge(actual, on=REFERENCE_KEYS, validate="many_to_one")
    examples["is_bust"] = (
        (examples["temp_c"] - examples["actual_temp_c"]).abs().ge(TEMP_BUST_C)
        | (examples["rain_mm"] - examples["actual_rain_mm"]).abs().ge(RAIN_BUST_MM)
    ).astype(int)
    examples = examples.sort_values(FORECAST_KEYS[::-1], ignore_index=True)
    examples.attrs.update(
        forecast_protocol=PREVIOUS_RUNS_PROTOCOL if fixed_offsets else "original_run",
        forecast_models=model_ids,
        precipitation="total precipitation" if fixed_offsets else "rainfall excluding snowfall",
    )
    return examples


def match_total_precipitation(forecast_path, runs, reference):
    path = forecast_path.with_suffix(".precipitation.csv")
    total = pd.read_csv(path, usecols=REFERENCE_KEYS + ["precipitation_mm"], parse_dates=["valid_date"])
    if not np.isfinite(total["precipitation_mm"]).all() or total["precipitation_mm"].lt(0).any():
        raise ValueError("ERA5 total precipitation must be finite and nonnegative.")
    needed = runs[REFERENCE_KEYS].drop_duplicates()
    matched = needed.merge(total, on=REFERENCE_KEYS, how="left", validate="one_to_one")
    if matched["precipitation_mm"].isna().any():
        raise ValueError("Missing matching ERA5 total precipitation for forecast days.")
    return (
        reference.drop(columns="rain_mm")
        .merge(matched, on=REFERENCE_KEYS, validate="one_to_one")
        .rename(columns={"precipitation_mm": "rain_mm"})
    )


def split_periods(examples, fixed_offsets):
    if fixed_offsets:
        verified = examples["valid_date"]
        days = pd.DatetimeIndex(verified.unique()).sort_values()
        if len(days) < 2:
            raise ValueError("The fixed-offset archive has no separate chronological training and test periods.")
        cutoff = days[int(len(days) * 0.8)]
        # A date D's labels cover hours through D+1 00Z. Test features
        # must first be available at or after that training boundary.
        train_rows = verified.lt(cutoff)
        test_rows = verified.ge(cutoff) & examples["issue_time_utc"].ge(cutoff.tz_localize("UTC"))
        lead_days = range(1, int(examples["lead_day"].max()) + 1)
        expected = pd.MultiIndex.from_product([("train", "test"), REGIONS, lead_days])
        groups = pd.Series(np.where(train_rows, "train", "test"), index=examples.index)
    else:
        issued = examples["issue_time_utc"].dt.year
        verified = examples["valid_date"].dt.year
        train_rows = issued.isin((2022, 2023)) & verified.isin((2022, 2023))
        test_rows = issued.eq(2024) & verified.eq(2024)
        expected = pd.MultiIndex.from_product([YEARS, REGIONS, range(1, 11)])
        groups = issued
    kept = train_rows | test_rows
    coverage = examples.loc[kept, ["region", "lead_day"]].assign(period=groups.loc[kept])
    observed = pd.MultiIndex.from_frame(coverage[["period", "region", "lead_day"]]).unique()
    missing = expected.difference(observed)
    if len(missing):
        raise ValueError(f"Missing {len(missing)} of {len(expected)} period/region/lead combinations. Examples: {list(missing[:6])}")
    return train_rows, test_rows


def score_models(y, predicted_risk):
    flags = predicted_risk >= 0.5
    return {
        "accuracy": accuracy_score(y, flags),
        "precision": precision_score(y, flags, zero_division=0),
        "recall": recall_score(y, flags, zero_division=0),
        "f1": f1_score(y, flags, zero_division=0),
        "roc_auc": roc_auc_score(y, predicted_risk),
        "brier": brier_score_loss(y, predicted_risk),
        "probability_mae": mean_absolute_error(y, predicted_risk),
        "probability_rmse": root_mean_squared_error(y, predicted_risk),
    }


def forecast_errors(examples, fixed_offsets=False):
    return {
        f"{output_name}_{metric}": scorer(examples[f"actual_{field}"], examples[field])
        for field, output_name in (("temp_c", "temp_c"), ("rain_mm", "precipitation_mm" if fixed_offsets else "rain_mm"))
        for metric, scorer in (("mae", mean_absolute_error), ("rmse", root_mean_squared_error))
    }


def explain_predictions(pipeline, explainer, features):
    encoder = pipeline["features"]
    matrix = encoder.transform(features).astype(np.float32)
    if isinstance(pipeline["estimator"], RandomForestClassifier):
        contributions = explainer.shap_values(matrix, check_additivity=False)[:, :, 1]
        baseline = explainer.expected_value[1]
    else:
        from xgboost import DMatrix

        output = explainer(DMatrix(matrix))
        contributions, baseline = output[:, :-1], output[:, -1]
    names = encoder.get_feature_names_out()
    grouped = pd.DataFrame(index=features.index)
    for name in FEATURES:
        columns = [col == f"remainder__{name}" or col.startswith(f"category__{name}_") for col in names]
        grouped[name] = contributions[:, columns].sum(axis=1)
    grouped["baseline"] = baseline
    return grouped


def plain_reasons(row):
    top = row.drop("baseline")
    names = top.abs().nlargest(2).index
    messages = []
    for name in names:
        if abs(top[name]) > 1e-6:
            direction = "raised" if top[name] > 0 else "lowered"
            messages.append(f"In this forecast, {FEATURE_LABELS[name]} {direction} the risk rating.")
    return " ".join(messages) or "No single forecast detail moved the risk rating."


def train(examples, forecast_path, reference_path, output):
    from shap import TreeExplainer
    from xgboost import XGBClassifier

    fixed_offsets = examples.attrs.get("forecast_protocol") == PREVIOUS_RUNS_PROTOCOL
    train_rows, test_rows = split_periods(examples, fixed_offsets)
    # Keep actual values and forecast error columns out of the model matrix.
    features = examples.loc[:, FEATURES]
    target = examples["is_bust"]
    x_train, y_train = features.loc[train_rows], target.loc[train_rows]
    x_test, y_test = features.loc[test_rows], target.loc[test_rows]
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Training and test periods each need both bust and non-bust labels.")
    periods = {}
    for name, mask in (("train", train_rows), ("test", test_rows)):
        dates = examples.loc[mask, "valid_date"]
        periods[name] = (dates.min(), dates.max())
        print(f"{name.title()}: {len(dates):,} rows, {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d} (verification)")
    print(f"Excluded {len(examples) - len(x_train) - len(x_test):,} rows outside the defined periods.")
    print(f"Bust rate: train {y_train.mean():.2%} | test {y_test.mean():.2%}")
    estimators = {
        "Random Forest": RandomForestClassifier(
            n_estimators=160, max_depth=12, min_samples_leaf=8, n_jobs=4, random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=160, max_depth=4, learning_rate=0.06, subsample=0.85, colsample_bytree=0.9,
            tree_method="hist", eval_metric="logloss", n_jobs=4, random_state=42,
        ),
    }
    models, metrics = {}, {}
    archive_fields = list(dict.fromkeys(FORECAST_KEYS + FEATURES + ["is_bust"]))
    archive_fields += [f"actual_{field}" for field in WEATHER_FIELDS]
    test_archive = examples.loc[test_rows, archive_fields].copy()
    for name, estimator in estimators.items():
        encoder = ColumnTransformer(
            [("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region", "month"])],
            remainder="passthrough",
        )
        model = Pipeline([("features", encoder), ("estimator", estimator)]).fit(x_train, y_train)
        risk = model.predict_proba(x_test)[:, 1]
        models[name] = model
        metrics[name] = score_models(y_test, risk)
        test_archive[f"{name}_risk"] = risk
    print(pd.DataFrame(metrics).T.to_string(float_format="{:.4f}".format))
    baseline_errors = forecast_errors(test_archive, fixed_offsets)
    print(f"Two-model mean forecast errors in physical units: {baseline_errors}")

    xgb = models["XGBoost"]
    explainers = {
        "Random Forest": TreeExplainer(models["Random Forest"]["estimator"], feature_perturbation="tree_path_dependent"),
        "XGBoost": partial(xgb["estimator"].get_booster().predict, pred_contribs=True, approx_contribs=False),
    }
    for name, prefix in (("Random Forest", "rf"), ("XGBoost", "xgb")):
        print(f"Computing {name} SHAP contributions for {len(x_test):,} test rows.", flush=True)
        contributions = explain_predictions(models[name], explainers[name], x_test)
        test_archive[f"{prefix}_reason"] = contributions.apply(plain_reasons, axis=1)
        test_archive = test_archive.join(contributions.add_prefix(f"{prefix}_shap_"))
    regional_summary = test_archive.groupby(["region", "lead_day"]).agg(
        examples=("is_bust", "size"), observed_bust_rate=("is_bust", "mean"),
        mean_random_forest_risk=("Random Forest_risk", "mean"), mean_xgboost_risk=("XGBoost_risk", "mean"),
    )
    write_atomic({
        "models": models, "metrics": metrics, "mean_forecast_errors": baseline_errors,
        "features": FEATURES, "decision_cutoff": 0.5,
        "regional_test_archive": test_archive, "regional_lead_summary": regional_summary,
        "shap_explainers": explainers,
        "shap_units": {"Random Forest": "probability", "XGBoost": "log odds"},
        "regions": REGIONS, "forecast_sources": examples.attrs.get("forecast_models", MODEL_IDS),
        "forecast_protocol": examples.attrs.get("forecast_protocol", "original_run"),
        "precipitation_kind": examples.attrs.get("precipitation", "rainfall excluding snowfall"),
        "verification_periods": periods, "forecast_input": str(forecast_path),
        "verification_source": "Open-Meteo ERA5 reanalysis", "verification_input": str(reference_path),
        "precipitation_reference_input": str(forecast_path.with_suffix(".precipitation.csv")) if fixed_offsets else None,
        "bust_definition": {"temp_c": TEMP_BUST_C, "rain_mm": RAIN_BUST_MM},
    }, output)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecast-csv", type=Path, help="Paired original-run forecast records in the documented format.")
    parser.add_argument("--reference-csv", type=Path, default=ROOT / "data" / "sih_india_era5_daily.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "sih_india_bust_model.pkl")
    args = parser.parse_args()
    try:
        reference = load_reference(args.reference_csv)
        if args.forecast_csv is None:
            audit_forecasts()
            print(
                "Training requires original issue-time forecasts via --forecast-csv. Open-Meteo's "
                "Historical Forecast API stitches runs together, and its individual-run archive does not "
                "cover both requested models throughout 2022–2024. No model was trained or saved.",
                file=sys.stderr,
            )
            return 2
        train(make_examples(args.forecast_csv, reference), args.forecast_csv, args.reference_csv, args.output)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"SIH26079: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
