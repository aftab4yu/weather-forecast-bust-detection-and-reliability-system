# SIH26079 Weather Forecast Reliability

This project estimates the risk of large daily weather forecast errors across India. A forecast is labeled a **bust** when its absolute error against ERA5 reaches **4 °C for daily mean temperature** or **20 mm for daily precipitation**. The dashboard shows that risk alongside the underlying weather forecast.

## Run the dashboard

Use Python 3.14, the version used by this project. From the project directory, run the following in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. The included [India model bundle](sih_india_bust_model.pkl) lets you start the app immediately. Live forecasts and city search use Open-Meteo and require internet access. The map also offers a **2024 archive** view.

| Dashboard view | What you can do |
| --- | --- |
| **Map** | Compare forecast bust risk across the study locations and select a forecast lead day. |
| **City** | Search for an Indian city, inspect its live forecast, and test how changes to forecast inputs affect risk. |
| **Replay** | Revisit past forecast errors in the 2024 evaluation archive. |
| **Models** | Compare Random Forest and XGBoost performance, inspect calibration, and explore SHAP feature contributions. |

## Data and evaluation

The bundled India experiment pairs Open-Meteo Previous Runs data from **GFS and GEM** for ten Indian study locations at lead offsets **1–7**. The trainer uses weather variables, differences between the two forecasts, pressure change, location, and lead time to estimate bust risk. It evaluates the models on a chronological holdout from the available 2024 forecast data.

The [ERA5 daily reference](data/sih_india_era5_daily.csv) covers 2022–2024. The [paired forecast CSV](data/sih_india_forecast_runs.csv) contains the available 2024 forecast records, and the [ERA5 precipitation sidecar](data/sih_india_forecast_runs.precipitation.csv) supplies matching total precipitation for those records.

## Retrain the India models

Run this command with the included CSVs. It replaces the model bundle used by the dashboard. Pass `--output` with a different path to save a separate bundle.

```powershell
.\.venv\Scripts\python.exe train_sih_india.py --forecast-csv data/sih_india_forecast_runs.csv --reference-csv data/sih_india_era5_daily.csv
```

To refresh the forecast CSV and its precipitation sidecar from Open-Meteo, run the downloader before training. This requires internet access and replaces both files at their default paths.

```powershell
.\.venv\Scripts\python.exe fetch_forecast_runs.py
```

## Project files

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit dashboard entry point |
| [sih_dashboard_data.py](sih_dashboard_data.py) | Live forecast features, model scoring, and calibration |
| [train_sih_india.py](train_sih_india.py) | India data preparation, model training, and evaluation |
| [fetch_forecast_runs.py](fetch_forecast_runs.py) | Downloads paired forecast records and matching ERA5 precipitation |
| [train_model.py](train_model.py) | Separate Vigo, Spain experiment using [its own dataset](data/vigo_model_vs_real.csv), with outputs in [plots/](plots/) and [bust_detector_model.pkl](bust_detector_model.pkl) |
| [presentations/](presentations/) | Project presentations |
