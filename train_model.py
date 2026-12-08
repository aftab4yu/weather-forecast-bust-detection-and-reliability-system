"""Train and evaluate a forecast bust detector on the Vigo weather archive."""

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parent
FORECAST_FIELDS = (
    "temp", "rh", "mod", "dir", "prec", "mslp", "cape", "cin",
    "cfh", "cfl", "cfm", "cft", "cloud_cover",
)
TEMP_THRESHOLD = 4.0
WIND_THRESHOLD = 15.0
SEED = 42


def load_data(csv_path):
    raw = pd.read_csv(csv_path, low_memory=False)
    print(f"Exact CSV columns ({len(raw.columns)}): {raw.columns.tolist()}")
    print(f"Total CSV rows: {len(raw):,}")

    # The archive has one timestamp per forecast, with two grid resolutions.
    suffix = "_4K" if "temp_4K" in raw else ""
    forecast_columns = [
        f"{field}{suffix}" for field in FORECAST_FIELDS if f"{field}{suffix}" in raw
    ]
    temp, pressure, wind = (f"{field}{suffix}" for field in ("temp", "mslp", "mod"))
    required = {"datetime", temp, pressure, "temp_o"}
    if required - set(raw):
        raise ValueError(f"Missing required columns: {sorted(required - set(raw))}")
    has_wind_error = wind in raw and "mod_o" in raw
    observed = ["temp_o", "mod_o"] if has_wind_error else ["temp_o"]
    weather = raw[forecast_columns + observed].apply(pd.to_numeric, errors="coerce")
    weather = weather.replace([np.inf, -np.inf], np.nan)
    for column in (temp, "temp_o"):
        kelvin = weather[column] > 200
        weather.loc[kelvin, column] -= 273.15
        print(f"Converted {kelvin.sum():,} Kelvin values in {column} to Celsius")
    for column in (wind, "mod_o"):
        if column in weather:
            weather[column] = weather[column].mask(weather[column] < 0)

    weather.index = pd.DatetimeIndex(
        pd.to_datetime(raw["datetime"], errors="coerce"), name="datetime"
    )
    invalid_times = weather.index.isna()
    weather = weather.loc[~invalid_times].sort_index()
    if weather.index.has_duplicates:
        raise ValueError("Expected one forecast per datetime. Duplicate timestamps are ambiguous.")

    # Build features before filtering labels so past forecasts with missing
    # observations can still provide a six-hour reference.
    features = weather[forecast_columns].copy()
    earlier = features[[temp, pressure]].reindex(features.index - pd.Timedelta(hours=6))
    features["temp_change_6h"] = features[temp] - earlier[temp].to_numpy()
    features["mslp_change_6h"] = features[pressure] - earlier[pressure].to_numpy()
    month_angle = 2 * np.pi * (features.index.month - 1) / 12
    hour_angle = 2 * np.pi * features.index.hour / 24
    features["month_sin"], features["month_cos"] = np.sin(month_angle), np.cos(month_angle)
    features["hour_sin"], features["hour_cos"] = np.sin(hour_angle), np.cos(hour_angle)

    errors = pd.DataFrame({"temperature": weather[temp] - weather["temp_o"]})
    is_bust = errors["temperature"].abs().ge(TEMP_THRESHOLD)
    if has_wind_error:
        errors["wind"] = weather[wind] - weather["mod_o"]
        is_bust |= errors["wind"].abs().ge(WIND_THRESHOLD)

    # An observed exceedance establishes a bust even if the other error is
    # missing. A non-bust requires every applicable comparison.
    known = is_bust | errors.notna().all(axis=1)
    features = features.loc[known]
    target = is_bust.loc[known].astype(int).rename("is_bust")
    print(
        f"Dropped {invalid_times.sum():,} invalid timestamps and "
        f"{(~known).sum():,} rows with indeterminate bust labels"
    )
    print(f"Forecast predictors: {features.columns.tolist()}")
    print(f"Missing predictor values before training-only imputation: {features.isna().sum().sum():,}")
    print(f"Bust percentage: {target.mean():.2%} ({target.sum():,} of {len(target):,})")
    return features, target, errors.loc[known]


def pr_auc(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    return auc(recall, precision)


def fit_model(template, features, target):
    model = clone(template)
    weights = compute_sample_weight("balanced", target)
    model.fit(features, target, clf__sample_weight=weights)
    return model


def reliability_stats(target, scores, predicted, period):
    outcomes = pd.DataFrame({
        "is_bust": target,
        "bust_score": scores,
        "bust_flag": predicted,
        "correct": target.to_numpy() == predicted,
    })
    if period == "month":
        groups = target.index.month
        bins = range(1, 13)
    else:
        groups = target.index.hour
        bins = range(24)
    summary = outcomes.groupby(groups).agg(
        count=("is_bust", "size"),
        bust_count=("is_bust", "sum"),
        observed_bust_rate=("is_bust", "mean"),
        mean_model_score=("bust_score", "mean"),
        predicted_bust_rate=("bust_flag", "mean"),
        accuracy=("correct", "mean"),
    ).reindex(bins)
    summary[["count", "bust_count"]] = summary[["count", "bust_count"]].fillna(0).astype(int)
    return summary.rename_axis(period)


def save_plots(models, scores, metrics, best_name, x_test, y_test, errors, plot_dir):
    plot_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#177A73", "#C36F25", "#5853A3"]

    fig, ax = plt.subplots(figsize=(5.8, 5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y_test, scores[best_name] >= 0.5, labels=[0, 1],
        display_labels=["No bust", "Bust"], cmap="Blues", colorbar=False, ax=ax,
        values_format=",d",
    )
    ax.set_title(f"{best_name} | Test confusion matrix")
    fig.savefig(plot_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, color in zip(models, palette):
        fpr, tpr, _ = roc_curve(y_test, scores[name])
        precision, recall, _ = precision_recall_curve(y_test, scores[name])
        roc_ax.plot(fpr, tpr, color=color, label=f"{name} ({metrics[name]['ROC-AUC']:.3f})")
        pr_ax.plot(recall, precision, color=color, label=f"{name} ({metrics[name]['PR-AUC']:.3f})")
    roc_ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    pr_ax.axhline(y_test.mean(), ls="--", color="gray", label="Test bust rate")
    roc_ax.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    pr_ax.set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision")
    for ax in (roc_ax, pr_ax):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.savefig(plot_dir / "roc_pr_curves.png", dpi=300)
    plt.close(fig)

    importance = permutation_importance(
        models[best_name], x_test, y_test, scoring="roc_auc", n_repeats=5, random_state=SEED
    )
    order = np.argsort(importance.importances_mean)
    fig, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
    ax.barh(
        x_test.columns[order], importance.importances_mean[order],
        xerr=importance.importances_std[order], color=palette[0], capsize=2,
    )
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set(
        title=f"{best_name} | Test feature importance",
        xlabel="Decrease in ROC-AUC after shuffling (mean ± SD)",
    )
    fig.savefig(plot_dir / "feature_importance.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, errors.shape[1], figsize=(5.6 * errors.shape[1], 4.5),
        squeeze=False, layout="constrained",
    )
    ax = axes[0, 0]
    ax.hist(errors["temperature"].dropna(), bins=50, color=palette[0])
    ax.set(title="Temperature error", xlabel="Forecast minus observation (°C)", ylabel="Test rows")
    ax.axvline(-TEMP_THRESHOLD, color="black", ls="--")
    ax.axvline(TEMP_THRESHOLD, color="black", ls="--", label="Bust thresholds")
    ax.legend()
    if "wind" in errors:
        ax = axes[0, 1]
        ax.hist(errors["wind"].dropna(), bins=50, color=palette[0])
        ax.set(title="Wind speed error", xlabel="Forecast minus observation (CSV units)", ylabel="Test rows")
        ax.axvline(-WIND_THRESHOLD, color="black", ls="--")
        ax.axvline(WIND_THRESHOLD, color="black", ls="--", label="Bust thresholds")
        ax.legend()
    fig.savefig(plot_dir / "error_distribution.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "data" / "vigo_model_vs_real.csv")
    args = parser.parse_args()
    features, target, errors = load_data(args.csv)

    split = int(len(target) * 0.8)
    validation_start = int(split * 0.8)
    x_train, x_test = features.iloc[:split], features.iloc[split:]
    y_train, y_test = target.iloc[:split], target.iloc[split:]
    y_fit, y_validation = y_train.iloc[:validation_start], y_train.iloc[validation_start:]
    for name, labels in (("fit", y_fit), ("validation", y_validation), ("test", y_test)):
        if labels.nunique() != 2:
            raise ValueError(f"The chronological {name} segment must contain both target classes.")
    print(f"Train: {len(y_train):,} rows, {y_train.index[0]} to {y_train.index[-1]}")
    print(f"Test:  {len(y_test):,} rows, {y_test.index[0]} to {y_test.index[-1]}")
    print(f"Test bust rate: {y_test.mean():.2%}")

    imputer = ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    classifiers = {
        "Logistic Regression": Pipeline([
            imputer, ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1_000)),
        ]),
        "Random Forest": Pipeline([
            imputer,
            ("clf", RandomForestClassifier(
                n_estimators=160, min_samples_leaf=8, n_jobs=4, random_state=SEED,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            imputer, ("clf", GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
        ]),
    }

    # Select on the last 20% of the training period before scoring the test set.
    validation_auc = {}
    for name, template in classifiers.items():
        model = fit_model(template, x_train.iloc[:validation_start], y_fit)
        validation_scores = model.predict_proba(x_train.iloc[validation_start:])[:, 1]
        validation_auc[name] = pr_auc(y_validation, validation_scores)
        print(f"{name} | validation PR-AUC: {validation_auc[name]:.4f}", flush=True)
    best_name = max(validation_auc, key=validation_auc.get)

    models, scores, metrics = {}, {}, {}
    for name, template in classifiers.items():
        models[name] = fit_model(template, x_train, y_train)
        probability = models[name].predict_proba(x_test)[:, 1]
        predicted = probability >= 0.5
        scores[name] = probability
        metrics[name] = {
            "Precision": precision_score(y_test, predicted, zero_division=0),
            "Recall": recall_score(y_test, predicted, zero_division=0),
            "F1-Score": f1_score(y_test, predicted, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probability),
            "PR-AUC": pr_auc(y_test, probability),
        }
    print("\nChronological test metrics (0.5 cutoff, trapezoidal PR-AUC):")
    print(pd.DataFrame.from_dict(metrics, orient="index").to_string(float_format="{:.4f}".format))
    print(f"Selected model by chronological validation PR-AUC: {best_name}", flush=True)

    save_plots(models, scores, metrics, best_name, x_test, y_test, errors.loc[y_test.index], ROOT / "plots")
    best_scores = scores[best_name]
    bundle = {
        "model": models[best_name],
        "model_name": best_name,
        "feature_names": features.columns.tolist(),
        "decision_threshold": 0.5,
        "bust_thresholds": {"temperature_c": TEMP_THRESHOLD, "wind_speed": WIND_THRESHOLD},
        "validation_pr_auc": validation_auc,
        "test_metrics": metrics,
        "test_period": (y_test.index[0], y_test.index[-1]),
        "monthly_reliability": reliability_stats(y_test, best_scores, best_scores >= 0.5, "month"),
        "hourly_reliability": reliability_stats(y_test, best_scores, best_scores >= 0.5, "hour"),
    }
    output = ROOT / "bust_detector_model.pkl"
    with output.open("wb") as file:
        pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {output} and four 300 DPI plots.")


if __name__ == "__main__":
    main()
