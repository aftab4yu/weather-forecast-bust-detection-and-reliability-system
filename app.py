"""SIH26079 | India forecast bust detection and reliability dashboard."""

import pickle
from html import escape
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from sih_dashboard_data import (
    HIGH_BOUNDARY,
    LEADS,
    LOW_BOUNDARY,
    RISK_COLORS,
    RISK_MODEL,
    add_confidence,
    archive_snapshot,
    daily_live_features,
    fit_calibration,
    matched_lead_window,
    planning_ranges,
    score_forecasts,
    search_india,
    study_region,
)
from train_sih_india import FEATURE_LABELS


ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "sih_india_bust_model.pkl"
TITLE = "Weather Forecast Bust Detection & Reliability System"
FILLS = ("#c5b4dc", "#e6aa85")
MODEL_NAMES = ("Random Forest", "XGBoost")
METRIC_LABELS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-Score",
    "roc_auc": "ROC-AUC", "brier": "Brier Score",
    "probability_mae": "Probability MAE", "probability_rmse": "Probability RMSE",
}
ADVICE = {
    "High confidence": "Proceed with your plans and check for updates before heading out.",
    "Moderate confidence": "Keep a flexible start time and an indoor option for outdoor plans.",
    "Low confidence": "Prepare for a wider range of conditions and check local alerts before committing to travel.",
}

STYLES = """
<style>
    :root {
        color-scheme: dark;
        --ink: #f2f6fb;
        --muted: #bbc9d8;
        --accent: #afd8f3;
        --hairline: #c2d7eb29;
        --glass-edge: #d1e4f440;
        --glass: radial-gradient(ellipse at 8% 0%, #9ac7e626, transparent 56%),
                 linear-gradient(150deg, #b4cce118, #1524358f 78%);
        --glass-shadow: inset 0 1px #ffffff24, 0 15px 36px #0a111b66;
    }
    [data-testid="stAppViewContainer"] {
        isolation: isolate;
        background: #182431;
    }
    /* Keep the sky and contour lines behind the scrolling Streamlit content. */
    [data-testid="stAppViewContainer"]::before,
    [data-testid="stAppViewContainer"]::after {
        content: "";
        position: fixed; inset: 0; z-index: -1; pointer-events: none;
    }
    [data-testid="stAppViewContainer"]::before {
        background:
            radial-gradient(circle at 82% 22%, #bfdaef70 0 2.55rem, #bfdaef33 2.62rem, transparent 2.72rem),
            radial-gradient(circle at 82% 22%, #9fbfdc3d, transparent 9rem),
            radial-gradient(circle at 32% 18%, #dfeefbb3 0 1px, transparent 2px),
            radial-gradient(circle at 56% 13%, #dfeefb8c 0 1px, transparent 2px),
            radial-gradient(circle at 74% 36%, #dfeefb91 0 1px, transparent 2px),
            radial-gradient(circle at 91% 45%, #dfeefb85 0 1px, transparent 2px),
            repeating-radial-gradient(ellipse at 86% 6%, transparent 0 34px, #adcae248 35px, transparent 37px 51px)
                right top / 64% 66% no-repeat,
            repeating-radial-gradient(ellipse at 11% 98%, transparent 0 31px, #99bed449 32px, transparent 34px 47px)
                left bottom / 84% 76% no-repeat;
        mask-image: radial-gradient(ellipse at 88% 0%, #000 5%, transparent 60%),
                    radial-gradient(ellipse at 14% 90%, #000 8%, transparent 64%);
    }
    [data-testid="stAppViewContainer"]::after {
        background: linear-gradient(170deg, #9dbbd453, #203242cb 77%, #14212c 100%);
        clip-path: polygon(
            0 82%, 7% 74%, 13% 79%, 24% 60%, 31% 70%, 37% 65%, 47% 79%,
            55% 72%, 62% 80%, 69% 74%, 78% 82%, 90% 66%, 100% 76%, 100% 100%, 0 100%
        );
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] { display: none; }
    .block-container { max-width: 94rem; padding: 2.3rem 2rem 3rem; }
    .sih-header {
        display: flex; align-items: center; justify-content: space-between;
        gap: 1rem; padding: clamp(0.95rem, 2.3vw, 1.7rem) clamp(1rem, 3vw, 2.2rem);
        border: 1px solid var(--glass-edge); border-radius: 24px;
        background: radial-gradient(ellipse at 92% 90%, #7699b837, transparent 40%),
                    radial-gradient(ellipse at 12% 0%, #a6cbe835, transparent 60%),
                    linear-gradient(116deg, #a1bfd625, #1725378f);
        box-shadow: var(--glass-shadow);
        -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
    }
    .sih-header h1 {
        color: var(--ink); margin: 0; padding: 0;
        font-size: clamp(1.55rem, 2.9vw, 2.45rem); line-height: 1.13;
        letter-spacing: -0.043em; font-weight: 680; text-wrap: balance;
        text-shadow: 0 2px 17px #0c172380;
    }
    .animated-weather {
        position: relative; display: block; flex: none; isolation: isolate;
        width: clamp(3.8rem, 7vw, 5.25rem); aspect-ratio: 1.38;
    }
    .animated-weather::before {
        content: ""; position: absolute; inset: 0;
        background: radial-gradient(ellipse at 61% 44%, #f4ac5434, transparent 64%);
    }
    .weather-sun {
        position: absolute; top: 22%; left: 49%; width: 33%; aspect-ratio: 1;
        border-radius: 50%; background: linear-gradient(145deg, #fff2bf, #f7a959 80%);
        box-shadow: 0 0 0.65rem #ffc16a69;
    }
    .weather-sun::before {
        content: ""; position: absolute; inset: -31%; border-radius: 50%;
        background: repeating-conic-gradient(from 0deg, #ffd18b 0deg 5deg, transparent 5deg 45deg);
        mask-image: radial-gradient(transparent 59%, #000 63% 86%, transparent 92%);
        opacity: 0.8;
    }
    .weather-cloud {
        position: absolute; left: 15%; bottom: 14%; width: 62%; height: 43%;
        background:
            radial-gradient(circle closest-side at 46% 43%, #fff9f3 96%, transparent),
            radial-gradient(circle closest-side at 24% 59%, #f0ded6 96%, transparent),
            radial-gradient(circle closest-side at 68% 57%, #f8ece4 96%, transparent),
            radial-gradient(ellipse 48% 30% at 50% 72%, #dfc9c2 96%, transparent);
        filter: drop-shadow(0 0.2rem 0.32rem #150e1699);
        animation: weather-cloud-drift 4.8s ease-in-out infinite alternate;
    }
    .weather-cloud--back {
        left: 39%; bottom: 17%; width: 55%; height: 37%; opacity: 0.36;
        animation-direction: alternate-reverse;
        animation-duration: 6.4s;
    }
    @keyframes weather-cloud-drift {
        from { transform: translateX(-10%); }
        to { transform: translateX(18%); }
    }
    @media (prefers-reduced-motion: reduce) { .weather-cloud { animation: none; } }
    [data-testid="stSidebar"][data-collapsed="false"] { width: 6.5rem !important; min-width: 6.5rem !important; }
    [data-testid="stSidebar"] {
        background: linear-gradient(175deg, #203040e6, #14202ded); border-right: 1px solid var(--hairline);
    }
    [data-testid="stSidebarUserContent"] { padding: 2.3rem 0.55rem 1rem; }
    [data-testid="stSidebarResizeHandle"] { display: none; }
    @media (min-width: 900px) { [data-testid="stSidebarHeader"] { display: none; } }
    .st-key-sih_navigation {
        background: var(--glass); border: 1px solid var(--glass-edge); border-radius: 19px;
        padding: 0.45rem; gap: 0.4rem; box-shadow: var(--glass-shadow);
    }
    .st-key-sih_navigation .stButton button {
        min-height: 3.6rem; padding: 0.36rem 0.10rem; border-radius: 12px;
        color: var(--muted); border: 1px solid transparent;
    }
    .st-key-sih_navigation .stButton button p { font-size: 0.7rem; line-height: 1.15; white-space: nowrap; }
    .st-key-sih_navigation .stButton button [data-has-shortcut] {
        display: flex; flex-direction: column; align-items: center; gap: 0.27rem;
    }
    .st-key-sih_navigation .stButton button[kind="primary"] {
        color: #e7f5ff; background: linear-gradient(140deg, #89b9de43, #5c849f35);
        border-color: #a8d0eb73; box-shadow: inset 0 1px #e7f5ff24;
    }
    .glass-card, [class*="st-key-glass_"] {
        background: var(--glass);
        -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
        border: 1px solid var(--glass-edge);
        border-radius: 22px; padding: clamp(0.9rem, 1.6vw, 1.25rem); color: var(--ink);
        box-shadow: var(--glass-shadow);
    }
    .sih-section {
        display: flex; align-items: baseline; justify-content: space-between;
        gap: 0.45rem 1rem; flex-wrap: wrap;
    }
    .sih-section h2 {
        font-size: clamp(1.2rem,2vw,1.55rem); font-weight: 660; line-height: 1.2;
        letter-spacing: -0.02em; margin: 0; padding: 0;
    }
    .sih-section p { color: var(--muted); font-size: 0.78rem; margin: 0; }
    .sih-kpis {
        display: grid; grid-template-columns: repeat(6,minmax(0,1fr)); gap: 0.6rem;
    }
    .sih-kpis.sih-kpis-pair { grid-template-columns: repeat(2,minmax(0,1fr)); }
    .sih-kpi {
        min-height: 5.35rem; padding: 0.72rem 0.85rem;
        background: linear-gradient(155deg, #c0d8ec22, #18283b7a 82%);
        border: 1px solid var(--hairline); border-radius: 14px;
        box-shadow: inset 0 1px #ffffff13, 0 6px 15px #0a111b25;
    }
    .sih-kpi small, .sih-kpi span { display: block; color: var(--muted); font-size: 0.73rem; }
    .sih-kpi strong {
        display: block; margin: 0.25rem 0; font-size: clamp(1rem,1.55vw,1.42rem);
        letter-spacing: -0.027em; line-height: 1.1; overflow-wrap: anywhere;
        font-variant-numeric: tabular-nums;
    }
    .sih-kpis:not(.sih-kpis-pair) .sih-kpi:nth-child(3) {
        background: linear-gradient(155deg, #8fc3e638, #25465e9c);
        border-color: #9ecde669;
    }
    .sih-kpis:not(.sih-kpis-pair) .sih-kpi:nth-child(3) strong { color: var(--accent); }
    .st-key-glass_forecast_board .sih-section { border-bottom: 1px solid var(--hairline); padding-bottom: 0.65rem; }
    .st-key-india_map { border: 1px solid var(--hairline); border-radius: 16px; overflow: hidden; }
    .sih-map-legend { display: flex; flex-wrap: wrap; gap: 0.35rem; align-items: center; }
    .sih-day-strip {
        display: grid; grid-template-columns: repeat(7,minmax(8.5rem,1fr));
        gap: 0.55rem; overflow-x: auto; padding-bottom: 0.35rem;
    }
    .sih-day {
        border: 1px solid var(--hairline); border-top-color: var(--risk);
        border-radius: 14px; padding: 0.72rem;
        background: linear-gradient(155deg, color-mix(in srgb, var(--risk) 13%, #24394c80), #1828398a);
        box-shadow: inset 0 1px #ffffff14;
    }
    .sih-day h3 { color: var(--ink); margin: 0; padding: 0; font-size: 0.94rem; }
    .sih-day time { color: var(--muted); font-size: 0.73rem; }
    .sih-day .daily-temp { font-size: 1.36rem; font-weight: 730; margin: 0.45rem 0 0; }
    .sih-day p { margin: 0.38rem 0 0; font-size: 0.76rem; line-height: 1.35; }
    .sih-badge {
        display: inline-flex; align-items: center; gap: 0.35rem; white-space: nowrap;
        color: var(--risk); background: color-mix(in srgb, var(--risk) 9%, #1a2734);
        border: 1px solid color-mix(in srgb, var(--risk) 34%, transparent); border-radius: 99px;
        padding: 0.17rem 0.49rem; font-size: 0.72rem; font-weight: 650;
    }
    .sih-badge::before { content: ""; width: 0.38rem; height: 0.38rem; border-radius: 50%; background: currentColor; }
    .sih-table { width: 100%; border-collapse: collapse; color: var(--ink); font-size: 0.87rem; }
    .sih-table th, .sih-table td { text-align: left; padding: 0.55rem 0.65rem; border-bottom: 1px solid var(--hairline); }
    .sih-table thead th { color: var(--muted); background: #bbd3e616; font-size: 0.74rem; }
    .sih-table tbody tr:nth-child(even) { background: #18283955; }
    .sih-table tbody tr[aria-current="true"] { background: #8ebbd930; }
    .sih-table td { font-variant-numeric: tabular-nums; }
    .sih-table-scroll { overflow-x: auto; border: 1px solid var(--hairline); border-radius: 12px; }
    .sih-risk-detail {
        border-top: 2px solid var(--risk); padding: 1rem; border-radius: 17px;
        background: radial-gradient(ellipse at 5% 0%, color-mix(in srgb, var(--risk) 20%, transparent), transparent 61%),
                    linear-gradient(152deg, #bfd7eb16, #152638ae 72%);
    }
    .sih-risk-top { display: flex; justify-content: space-between; gap: 0.48rem; flex-wrap: wrap; align-items: center; }
    .sih-risk-context { color: var(--muted); font-size: 0.74rem; }
    .sih-scoreline { display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; margin: 0.75rem 0; }
    .sih-scoreline div + div { border-left: 1px solid var(--hairline); padding-left: 0.72rem; }
    .sih-scoreline strong { display: block; font-variant-numeric: tabular-nums; }
    .sih-scoreline span { color: var(--muted); font-size: 0.74rem; }
    .sih-big-value { font-size: clamp(1.35rem,2.6vw,2.02rem); font-weight: 750; color: var(--risk); line-height: 1.1; }
    .sih-scoreline .sih-confidence-value { color: var(--ink); }
    .sih-risk-block { border-top: 1px solid var(--hairline); padding-top: 0.62rem; margin-top: 0.6rem; }
    .sih-risk-block p { margin: 0.25rem 0 0; color: #e9f0f6; font-size: 0.83rem; line-height: 1.43; }
    .sih-risk-block small { display: block; color: var(--muted); margin-top: 0.3rem; font-size: 0.75rem; }
    .sih-range { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.5rem; }
    .sih-range span { background: #b1cce316; border: 1px solid var(--hairline); border-radius: 8px; padding: 0.26rem 0.47rem; font-size: 0.75rem; }
    .sih-outlook-title { display: block; color: var(--muted); margin: 0.65rem 0 0.32rem; font-size: 0.74rem; }
    .sih-outlook { display: grid; grid-template-columns: repeat(7,minmax(0,1fr)); gap: 0.18rem; }
    .sih-outlook div { color: var(--muted); text-align: center; font-size: 0.68rem; }
    .sih-outlook div[aria-current="true"] { color: var(--ink); font-weight: 740; }
    .sih-outlook i { display: block; height: 4px; background: var(--risk); border-radius: 4px; margin-bottom: 0.2rem; }
    .sih-outlook small { display: block; color: inherit; font-size: 0.62rem; }
    [class*="st-key-sih_slider_"] {
        min-width: 0; padding: 0.85rem 0.95rem 0.7rem; gap: 0.2rem;
        background: linear-gradient(145deg, #a6cde926, #172a3c8a 76%);
        border: 1px solid var(--glass-edge); border-radius: 18px;
        box-shadow: inset 0 1px #ffffff1f, 0 7px 16px #0a111b29;
    }
    .sih-slider-head {
        display: flex; align-items: center; justify-content: space-between;
        flex-wrap: wrap; gap: 0.35rem 0.7rem; min-height: 2.2rem;
    }
    .sih-slider-head span { color: var(--ink); font-size: 0.86rem; font-weight: 600; }
    .sih-slider-head strong {
        color: #eaf6ff; font-size: 1.08rem; line-height: 1.1;
        font-variant-numeric: tabular-nums; white-space: nowrap;
        padding: 0.38rem 0.6rem; border-radius: 9px;
        border: 1px solid #a9d5f34f; background: #2b465c;
    }
    .sih-slider-head small { color: var(--muted); font-size: 0.72rem; font-weight: 550; }
    .sih-slider-range {
        display: flex; justify-content: space-between; color: var(--muted);
        font-size: 0.72rem; font-variant-numeric: tabular-nums;
    }
    [class*="st-key-sih_slider_"] div:has(+ div > :is(div, span) > input[type="range"]) {
        height: 0.55rem; border-radius: 999px; box-shadow: inset 0 1px 2px #0d1a2680;
    }
    [class*="st-key-sih_slider_"] div:has(> :is(div, span) > input[type="range"]) {
        background: #fff0e5; border: 2px solid #466782;
        box-shadow: 0 0 0 4px #afd8f340;
    }
    [class*="st-key-sih_slider_"] div:has(> :is(div, span) > input[type="range"]:focus-visible) {
        outline: 2px solid #fff0e5; outline-offset: 4px;
    }
    .st-key-sih_threshold_presets button {
        min-height: 2.1rem; padding-inline: 0.8rem; border-radius: 999px;
    }
    [class*="st-key-sih_slider_"] [data-testid="stSliderThumbValue"] { visibility: hidden; }
    .sih-replay-score { border-top: 1px solid var(--hairline); padding-top: 0.62rem; margin-top: 0.7rem; }
    .sih-replay-score strong { color: var(--ink); font-variant-numeric: tabular-nums; }
    .sih-replay-score p { color: var(--muted); font-size: 0.81rem; margin: 0.35rem 0 0; }
    [data-testid="stCaptionContainer"] p { color: var(--muted); }
    [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 { padding-top: 0.1rem; }
    @media (max-width: 1100px) { .sih-kpis { grid-template-columns: repeat(3,minmax(0,1fr)); } }
    @media (max-width: 640px) {
        .block-container { padding: 3.35rem 0.85rem 2rem; }
        .sih-kpis { grid-template-columns: repeat(2,minmax(0,1fr)); }
        [data-testid="stAppViewContainer"]::before { opacity: 0.72; }
        [data-testid="stSidebarUserContent"] { padding-top: 0.55rem; }
    }
</style>
"""


@st.cache_resource
def load_bundle(modified_ns):
    with BUNDLE_PATH.open("rb") as file:
        bundle = pickle.load(file)
    calibrator, diagnostics = fit_calibration(bundle["regional_test_archive"])
    archived, archived_as_of = archive_snapshot(bundle, calibrator)
    return bundle, calibrator, diagnostics, archived, archived_as_of


@st.cache_data(ttl=900, show_spinner=False)
def cached_live_weather(sites, sources, utc_date, _fetched_at):
    # The cache key includes the UTC date because all forecast days shift at midnight.
    return daily_live_features(sites, sources, _fetched_at), _fetched_at


def live_weather(sites, sources):
    now = pd.Timestamp.now(tz="UTC")
    return cached_live_weather(sites, sources, now.date(), now)


@st.cache_data(ttl=86_400, show_spinner=False)
def city_matches(query):
    return search_india(query)


def navigation():
    selected = st.session_state.get("sih_page", "overview")
    with st.sidebar, st.container(key="sih_navigation"):
        for page, title, help_text, icon in (
            ("overview", "Map", "India forecast confidence overview", ":material/map:"),
            ("city", "City", "Live city forecast and scenario tester", ":material/tune:"),
            ("history", "Replay", "Historical errors and past event replay", ":material/history:"),
            ("technical", "Models", "Model evaluation and SHAP explanations", ":material/monitoring:"),
        ):
            st.button(
                title, key=f"sih_nav_{page}", icon=icon, help=help_text, width="stretch",
                type="primary" if selected == page else "tertiary",
                on_click=st.session_state.update, args=({"sih_page": page},),
            )
    return selected


def badge(status):
    color = RISK_COLORS.get(status, "#d8cbc5")
    return f'<span class="sih-badge" style="--risk:{color}">{escape(status)}</span>'


def figure_style(fig, height=310, *, axes=True):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e5eef7", margin=dict(l=12, r=12, t=22, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="#263646", font_color="#f2f6fb"),
        colorway=list(FILLS),
    )
    if axes:
        fig.update_xaxes(gridcolor="#ffffff22", automargin=True)
        fig.update_yaxes(gridcolor="#ffffff22", automargin=True)
    return fig


def display_chart(fig, key, title):
    st.plotly_chart(fig, key=key, theme=None, config={"displaylogo": False}, alt=title)


def show_kpis(entries):
    items = "".join(
        f'<div class="sih-kpi"><small>{escape(label)}</small>'
        f'<strong>{escape(value)}</strong><span>{escape(detail)}</span></div>'
        for label, value, detail in entries
    )
    grid = "sih-kpis sih-kpis-pair" if len(entries) == 2 else "sih-kpis"
    st.html(f'<section class="{grid}" aria-label="Forecast metrics">{items}</section>')


def section_heading(title, context=""):
    note = f"<p>{escape(context)}</p>" if context else ""
    st.html(f'<header class="sih-section"><h2>{escape(title)}</h2>{note}</header>')


def data_table(headings, rows):
    header = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    data = "".join(
        f'<tr aria-current="{str(current).lower()}"><th scope="row">{escape(label)}</th>'
        + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"
        for label, cells, current in rows
    )
    st.html(f'<div class="sih-table-scroll"><table class="sih-table"><thead><tr>{header}</tr>'
            f'</thead><tbody>{data}</tbody></table></div>')


def update_map_region():
    points = st.session_state["india_map"]["selection"]["points"]
    if points and points[-1].get("customdata"):
        st.session_state["overview_region"] = points[-1]["customdata"][0]


def india_map(rows, selected):
    fig = go.Figure(go.Scattermap(
        lat=rows["lat"].tolist(), lon=rows["lon"].tolist(), text=rows["region"].tolist(),
        customdata=rows[["region", "place", "risk"]].to_numpy().tolist(),
        mode="markers",
        marker=dict(size=np.where(rows["region"].eq(selected), 21, 14).tolist(),
                    color=rows["status"].map(RISK_COLORS).tolist(), opacity=0.95),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Bust risk %{customdata[2]:.1%}<extra></extra>",
    ))
    figure_style(fig, 363, axes=False)
    fig.update_layout(
        map=dict(style="carto-darkmatter-nolabels", center=dict(lat=21.4, lon=80.0), zoom=3.12),
        margin=dict(l=0, r=0, t=0, b=0), clickmode="event+select", dragmode="pan", uirevision="india",
    )
    st.plotly_chart(
        fig, key="india_map", theme=None, selection_mode="points", on_select=update_map_region,
        config={"displaylogo": False, "scrollZoom": True},
        alt="India forecast confidence map. Ten colored markers show regional bust risk.",
    )


def risk_panel(row, archive, context=""):
    risk, status = row["risk"], row["status"]
    (temp_low, temp_high), (rain_low, rain_high) = planning_ranges(archive, row)
    extra = row.get("driver_detail", "")
    extra_html = f"<small>{escape(extra)}</small>" if extra else ""
    st.html(f"""
        <section class="glass-card sih-risk-detail" style="--risk:{RISK_COLORS[status]}">
            <div class="sih-risk-top">{badge(status)}<span class="sih-risk-context">{escape(context)}</span></div>
            <div class="sih-scoreline">
                <div><strong class="sih-big-value">{risk:.2%}</strong><span>Bust probability</span></div>
                <div><strong class="sih-big-value sih-confidence-value">{row["confidence"]:.2%}</strong><span>Confidence</span></div>
            </div>
            <div class="sih-risk-block">
                <strong>Why this rating?</strong><p>{escape(row["reason"])}</p>{extra_html}
            </div>
            <div class="sih-risk-block">
                <strong>Backup plan</strong><p>{ADVICE[status]}</p>
                <div class="sih-range" aria-label="Backup weather ranges">
                    <span>{temp_low:.1f}–{temp_high:.1f} °C</span>
                    <span>{rain_low:.1f}–{rain_high:.1f} mm precipitation</span>
                </div>
            </div>
        </section>
    """)


def regional_outlook(rows, selected_lead):
    cells = "".join(
        f'<div aria-current="{str(row.lead_day == selected_lead).lower()}">'
        f'<i style="--risk:{RISK_COLORS[row.status]}"></i>Day {row.lead_day}<small>{row.risk:.1%}</small></div>'
        for row in rows.sort_values("lead_day").itertuples()
    )
    st.html(f'<strong class="sih-outlook-title">Bust risk across the week</strong>'
            f'<section class="sih-outlook" aria-label="Regional risk by forecast day">{cells}</section>')


def overview(bundle, calibrator, archived, archived_as_of):
    archive = bundle["regional_test_archive"]
    # Streamlit removes widget state when a sidebar page stops rendering it.
    preferences = st.session_state.get("overview_preferences", {})
    with st.container(key="glass_forecast_board"):
        section_heading("India Forecast Confidence Map")
        source, horizon = st.columns([1, 1.4], vertical_alignment="bottom")
        mode = source.segmented_control(
            "Forecast source", ["Live forecast", "2024 archive"], default=preferences.get("source", "Live forecast"),
            required=True, key="overview_source",
        )
        lead = horizon.segmented_control(
            "Forecast lead time", LEADS, format_func=lambda day: f"Day {day}",
            default=preferences.get("lead", 1), required=True, key="overview_lead",
        )
        scores, as_of = archived, archived_as_of
        live = False
        if mode == "Live forecast":
            sites = tuple((name, *values) for name, values in bundle["regions"].items())
            try:
                raw, fetched = live_weather(sites, bundle["forecast_sources"])
                if len(raw) != len(sites) * len(LEADS):
                    raise ValueError("The two forecasts are incomplete across the study points.")
                scores, as_of = score_forecasts(raw, bundle, calibrator), fetched
                live = True
            except (OSError, URLError, ValueError, KeyError, TypeError):
                st.warning("Live coverage is incomplete. Displaying the 2024 archive snapshot.")
        day = scores.loc[scores["lead_day"].eq(lead)].sort_values("risk", ascending=False)
        peak = day.iloc[0]
        matched = matched_lead_window(archive)
        worst_lead = int(matched.groupby("lead_day")["is_bust"].mean().idxmax())
        updated = as_of.tz_convert("Asia/Kolkata") if live else as_of
        show_kpis([
            ("Regions analyzed", str(len(day)), "Indian states"),
            ("High-risk regions today" if live else "High-risk regions", str(day["risk"].ge(HIGH_BOUNDARY).sum()), f"Day {lead} outlook"),
            ("Average confidence", f'{day["confidence"].mean():.1%}', f"Day {lead} across all regions"),
            ("Highest bust risk", peak["region"], f'{peak["risk"]:.2%} · Day {lead}'),
            ("Most error-prone day", f"Day {worst_lead}", "Matched archive dates"),
            ("Last data update", f"{updated:%d %b %Y}", f"{updated:%H:%M} IST · fetched" if live else "Archive snapshot · UTC"),
        ])
        st.session_state.setdefault("overview_region", preferences.get("region", peak["region"]))
        map_col, detail_col = st.columns([1.6, 1], gap="medium")
        with map_col:
            india_map(day, st.session_state["overview_region"])
            st.html('<div class="sih-map-legend">' + " ".join(badge(name) for name in RISK_COLORS) + "</div>")
            st.caption("[Open-Meteo](https://open-meteo.com/) · Select a marker or use the region menu.")
        with detail_col:
            region = st.selectbox("Inspect a region", list(bundle["regions"]), key="overview_region")
            st.session_state.overview_preferences = {"source": mode, "lead": lead, "region": region}
            row = day.loc[day["region"].eq(region)].iloc[0]
            risk_panel(row, archive, f'{row["place"]} · {row["valid_date"]:%d %b} UTC')
            regional_outlook(scores.loc[scores["region"].eq(region)], lead)
    with st.container(key="glass_regional_table"):
        section_heading("Regional Risk Summary", f'Day {lead} · {peak["valid_date"]:%d %b %Y} UTC · Highest risk first')
        data_table(
            ("Region", "Bust probability", "Confidence score", "Status"),
            ((entry.region, [f"{entry.risk:.2%}", f"{entry.confidence:.2%}", badge(entry.status)],
              entry.region == region) for entry in day.itertuples()),
        )
        st.caption("High confidence <3% risk · Moderate 3–<8% · Low ≥8%. Confidence is 100% minus calibrated risk.")


def city_label(city):
    return ", ".join(dict.fromkeys(city[key] for key in ("name", "admin1", "country") if city.get(key)))


def seven_day_strip(archive, weather):
    cards = []
    by_day = weather.set_index("lead_day", drop=False)
    for lead in LEADS:
        if lead not in by_day.index:
            cards.append(f'<article class="sih-day" style="--risk:#afbbc9"><h3>Day {lead}</h3>'
                         '<p>Paired forecast unavailable</p></article>')
            continue
        row = by_day.loc[lead]
        (low, high), (rain_min, rain_max) = planning_ranges(archive, row)
        status = row["status"]
        cards.append(f"""
            <article class="sih-day" style="--risk:{RISK_COLORS[status]}">
                <h3>Day {lead}</h3><time>{row["valid_date"]:%a %d %b}</time>
                <p class="daily-temp">{row["temp_c"]:.1f} °C</p>
                <p>{row["rain_mm"]:.1f} mm precipitation</p>
                <p>{badge(status)}</p><p><strong>{row["risk"]:.2%}</strong> bust risk</p>
                <p>Backup temperature<br>{low:.1f}–{high:.1f} °C</p>
                <p>Backup precipitation<br>{rain_min:.1f}–{rain_max:.1f} mm</p>
            </article>
        """)
    st.html('<section class="sih-day-strip" aria-label="Seven-day city forecast">' + "".join(cards) + "</section>")


def city_monitor(bundle, calibrator):
    with st.container(key="glass_city"):
        section_heading("Live 7-Day Indian City Monitor")
        query = st.session_state.get("sih_city_search", "New Delhi")
        form_col, matches_col = st.columns([1.3, 1], vertical_alignment="bottom")
        with form_col, st.form("sih_city_form", border=False):
            search, submit = st.columns([3, 1], vertical_alignment="bottom")
            typed = search.text_input("Indian city", value=query, key="sih_city_query")
            if submit.form_submit_button("Find city", width="stretch", type="primary"):
                query = typed.strip()
                st.session_state.sih_city_search = query
        if len(query) < 2:
            st.info("Enter an Indian city name with at least two letters.")
            return
        try:
            matches = city_matches(query)
        except (OSError, URLError, ValueError):
            st.warning("The city search is temporarily unavailable. The scenario tester is still available below.")
            return
        if not matches:
            st.info("No Indian city found. Try a different spelling or add the state.")
            return
        places = {place["id"]: place for place in matches}
        selected = matches_col.selectbox("Matching location", list(places),
                                         format_func=lambda key: city_label(places[key]), key=f"sih_match_{query}")
        city = places[selected]
        region = study_region(city, bundle["regions"])
        try:
            raw, fetched = live_weather(((region, city["name"], city["latitude"], city["longitude"]),),
                                        bundle["forecast_sources"])
            weather = score_forecasts(raw, bundle, calibrator)
        except (OSError, URLError, ValueError, KeyError, TypeError):
            st.warning("Live forecasts are temporarily unavailable for this city.")
            return
        if weather.empty:
            st.warning("No complete paired forecast is available for this city.")
            return
        st.caption(
            f'{city_label(city)} · Updated {fetched.tz_convert("Asia/Kolkata"):%d %b %H:%M} IST '
            f"· Location feature uses the {region} study region. [Open-Meteo](https://open-meteo.com/)"
        )
        archive = bundle["regional_test_archive"]
        seven_day_strip(archive, weather)
        control, panel = st.columns([1, 1.7], gap="medium")
        with control:
            section_heading("Daily forecast detail")
            detail = st.segmented_control(
                "Inspect a forecast day", weather["lead_day"].tolist(), format_func=lambda day: f"Day {day}",
                default=int(weather["lead_day"].iloc[0]), required=True, key=f"sih_city_detail_{city['id']}",
            )
            st.caption("Backup ranges use historical forecast errors. Precipitation includes rain and snow water equivalent.")
        with panel:
            day = weather.loc[weather["lead_day"].eq(detail)].iloc[0]
            risk_panel(day, archive, f'Day {detail} · {day["valid_date"]:%d %b}')


def glass_slider(label, unit, lower, upper, value, step, key, *, presets=()):
    accessible_label = f"{label} ({unit})" if unit else label
    with st.container(key=f"sih_slider_{key}"):
        reading = st.empty()
        default = value if key not in st.session_state else None
        current = st.slider(accessible_label, lower, upper, default, step, key=key, label_visibility="collapsed")
        reading.html(
            f'<div class="sih-slider-head" aria-hidden="true"><span>{escape(label)}</span>'
            f'<strong>{current:g} <small>{escape(unit)}</small></strong></div>'
        )
        st.html(
            f'<div class="sih-slider-range" aria-hidden="true">'
            f'<span>{lower:g} {escape(unit)}</span><span>{upper:g} {escape(unit)}</span></div>'
        )
        if presets:
            with st.container(horizontal=True, gap="small", key="sih_threshold_presets"):
                for preset in presets:
                    st.button(
                        f"{preset}{unit}", key=f"{key}_{preset}",
                        on_click=st.session_state.update, args=({key: preset},),
                    )
    return current


def scenario_tester(bundle, calibrator):
    archive = bundle["regional_test_archive"]
    previous = st.session_state.get("sih_scenario_values", {})
    with st.container(key="glass_scenario"):
        section_heading("Custom What-If Scenario", "GFS + GEM forecast inputs")
        controls, result = st.columns([1, 1.15], gap="medium")
        with controls:
            locations = list(bundle["regions"])
            region = st.selectbox("Study region", locations, index=locations.index(previous.get("region", locations[0])),
                                  key="scenario_region")
            day = st.segmented_control(
                "Forecast day", LEADS, format_func=lambda lead: f"Day {lead}",
                default=previous.get("lead_day", 3), required=True, key="scenario_lead",
            )
            left, right = st.columns(2)
            with left:
                temp = glass_slider("Temperature", "°C", -10.0, 55.0, previous.get("temp_c", 28.0), 0.5, "scenario_temp")
                precipitation = glass_slider("Precipitation", "mm", 0.0, 150.0, previous.get("rain_mm", 15.0),
                                             0.5, "scenario_rain")
                pressure = glass_slider("Surface pressure", "hPa", 650.0, 1050.0, previous.get("pressure_hpa", 1005.0),
                                        0.5, "scenario_pressure")
            with right:
                wind = glass_slider("Wind speed", "km/h", 0.0, 120.0, previous.get("wind_kmh", 20.0), 1.0, "scenario_wind")
                humidity = glass_slider("Humidity", "%", 0.0, 100.0, previous.get("humidity_pct", 65.0), 1.0,
                                        "scenario_humidity")
                disagreement = glass_slider("GFS–GEM temperature gap", "°C", 0.0, 15.0,
                                            previous.get("temp_disagreement_c", 3.0), 0.25, "scenario_disagreement")
            with st.expander("More weather settings"):
                # For two nonnegative forecasts, their absolute difference
                # cannot exceed twice their mean.
                max_gap = min(100.0, 2 * precipitation)
                gap_key = "scenario_rain_gap"
                if max_gap > 0:
                    stored_gap = st.session_state.get(gap_key, previous.get("rain_disagreement_mm", 6.0))
                    if gap_key not in st.session_state or stored_gap > max_gap:
                        st.session_state[gap_key] = min(stored_gap, max_gap)
                    rain_gap = glass_slider("GFS–GEM precipitation gap", "mm", 0.0, max_gap, None, 0.5, gap_key)
                else:
                    rain_gap = 0.0
                    st.caption("At 0 mm precipitation, both models must predict 0 mm.")
                pressure_gap = glass_slider("GFS–GEM pressure gap", "hPa", 0.0, 25.0,
                                            previous.get("pressure_disagreement_hpa", 2.0), 0.25, "scenario_pressure_gap")
                pressure_change = glass_slider("24-hour pressure change", "hPa", -25.0, 25.0,
                                               previous.get("pressure_trend_hpa", -2.0), 0.25,
                                               "scenario_pressure_change")
        values = {
            "region": region, "lead_day": day, "temp_c": temp, "rain_mm": precipitation,
            "wind_kmh": wind, "pressure_hpa": pressure, "humidity_pct": humidity,
            "temp_disagreement_c": disagreement, "rain_disagreement_mm": rain_gap,
            "pressure_disagreement_hpa": pressure_gap, "pressure_trend_hpa": pressure_change,
            "month": (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=day)).month,
        }
        st.session_state.sih_scenario_values = values
        with result:
            row = score_forecasts(pd.DataFrame([values]), bundle, calibrator).iloc[0]
            risk_panel(row, archive, f"{region} · Day {day}")
            amounts = sorted(set(np.linspace(rain_gap / 2, 150, 41)) | {precipitation})
            curve = pd.DataFrame([{**values, "rain_mm": amount} for amount in amounts])
            raw_risk = bundle["models"][RISK_MODEL].predict_proba(curve[bundle["features"]])[:, 1]
            curve = add_confidence(curve, calibrator, raw_risk)
            fig = go.Figure(go.Scatter(x=curve["rain_mm"], y=curve["risk"], mode="lines", showlegend=False,
                                       line_color=FILLS[0], hovertemplate="%{x:.1f} mm · %{y:.2%}<extra></extra>"))
            fig.add_scatter(x=[precipitation], y=[row["risk"]], mode="markers", marker=dict(size=11, color="#fff6ec"),
                            showlegend=False, hovertemplate="Current scenario: %{y:.2%}<extra></extra>")
            fig.update_xaxes(title="Scenario precipitation (mm)")
            fig.update_yaxes(title="Bust risk", tickformat=".0%", rangemode="tozero")
            display_chart(figure_style(fig, 280), "sih_scenario_curve", "Bust probability as precipitation changes")


def city_view(bundle, calibrator):
    workspace = st.segmented_control(
        "City workspace", ["7-day forecast", "What-if simulator"], default="7-day forecast",
        required=True, key="city_workspace", label_visibility="collapsed",
    )
    if workspace == "7-day forecast":
        city_monitor(bundle, calibrator)
    else:
        scenario_tester(bundle, calibrator)


WEATHER_OPTIONS = {"Temperature (°C)": "temp_c", "Precipitation (mm)": "rain_mm"}


def replay_events(archive, cutoff, thresholds):
    with st.container(key="glass_replay"):
        section_heading("Past Event Replay", "2024 India test archive")
        events = archive.loc[archive["is_bust"].eq(1)].copy()
        events["temp_error"] = (events["temp_c"] - events["actual_temp_c"]).abs()
        events["precip_error"] = (events["rain_mm"] - events["actual_rain_mm"]).abs()
        events["severity"] = np.maximum(
            events["temp_error"] / thresholds["temp_c"], events["precip_error"] / thresholds["rain_mm"],
        )
        left, right = st.columns([1, 2])
        region = left.selectbox("Bust events by region", ["All regions", *sorted(events["region"].unique())],
                               key="sih_replay_region")
        if region != "All regions":
            events = events.loc[events["region"].eq(region)]
        events = events.sort_values(["severity", "valid_date"], ascending=False)
        labels = {
            idx: f"{row['valid_date']:%d %b %Y} · {row['region']} · Day {row['lead_day']} · "
                 f"{row['temp_error']:.1f} °C / {row['precip_error']:.1f} mm off"
            for idx, row in events.iterrows()
        }
        selected = right.selectbox("2024 event", list(labels), format_func=labels.__getitem__,
                                   key=f"sih_replay_event_{region}")
        event = events.loc[selected]
        st.caption(
            f"Forecast inputs available by {event['issue_time_utc']:%d %b %Y %H:%M} UTC · "
            f"Verified against ERA5 for {event['valid_date']:%d %b %Y} UTC."
        )
        observed, models = st.columns([1, 1.12], gap="medium")
        with observed:
            st.markdown("**What happened**")
            data_table(
                ("Weather", "Forecast", "ERA5", "Error"),
                ((label, [f"{event[field]:.2f}", f"{event[f'actual_{field}']:.2f}",
                          f"{event[field] - event[f'actual_{field}']:+.2f}"], False)
                 for label, field in WEATHER_OPTIONS.items()),
            )
        with models:
            st.markdown(f"**Model signals · {cutoff:.0%} cutoff**")
            for model_name, prefix in zip(MODEL_NAMES, ("rf", "xgb")):
                risk = event[f"{model_name}_risk"]
                label = "Flagged" if risk >= cutoff else "Missed"
                st.html(f'<article class="sih-replay-score"><strong>{model_name} · {risk:.2%} · {label}</strong>'
                        f'<p>{escape(event[f"{prefix}_reason"])}</p></article>')


def historical_errors(archive):
    with st.container(key="glass_error_charts"):
        st.subheader("Historical Error Breakdown")
        controls = st.columns(2)
        label = controls[0].selectbox("Weather variable", list(WEATHER_OPTIONS), key="sih_error_variable")
        field = WEATHER_OPTIONS[label]
        region = controls[1].selectbox("Scatter and lead-time region", ["All regions", *sorted(archive["region"].unique())],
                                       key="sih_error_region")
        data = archive.assign(error=archive[field] - archive[f"actual_{field}"])
        data["absolute_error"] = data["error"].abs()
        data["squared_error"] = data["error"].pow(2)
        view = data if region == "All regions" else data.loc[data["region"].eq(region)]
        scatter = px.scatter(
            view, x=f"actual_{field}", y=field, color="lead_day",
            labels={f"actual_{field}": f"ERA5 {label.lower()}", field: f"Forecast {label.lower()}", "lead_day": "Day"},
            hover_data=["region", "valid_date"], color_continuous_scale="Peach", opacity=0.64,
        )
        bounds = [view[[field, f"actual_{field}"]].min().min(), view[[field, f"actual_{field}"]].max().max()]
        scatter.add_scatter(x=bounds, y=bounds, mode="lines", line=dict(color="#dfd9e4", dash="dot"),
                            name="Perfect match", hoverinfo="skip")
        regions = data.groupby("region").agg(MAE=("absolute_error", "mean"), RMSE=("squared_error", "mean"))
        regions["RMSE"] = regions["RMSE"].pow(0.5)
        regions = regions.sort_values("MAE").reset_index()
        bars = px.bar(regions, x=["MAE", "RMSE"], y="region", orientation="h", barmode="group",
                      color_discrete_sequence=FILLS,
                      labels={"value": f"Error · {label}", "region": "", "variable": "Measure"})
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown("**Forecast vs. ERA5**")
            display_chart(figure_style(scatter, 330), "sih_error_scatter", "Forecast versus ERA5 comparison")
        with right:
            st.markdown("**MAE and RMSE by region**")
            display_chart(figure_style(bars, 330), "sih_error_regions", "Mean absolute and root mean squared error by Indian region")
        matched = matched_lead_window(view)
        growth = matched.groupby("lead_day").agg(MAE=("absolute_error", "mean"), RMSE=("squared_error", "mean")).reset_index()
        growth["RMSE"] = growth["RMSE"].pow(0.5)
        curve = px.line(growth, x="lead_day", y=["MAE", "RMSE"], markers=True, color_discrete_sequence=FILLS,
                        labels={"lead_day": "Forecast day", "value": f"Error · {label}", "variable": "Measure"})
        curve.update_xaxes(tickmode="array", tickvals=list(LEADS))
        st.markdown("**Error from Day 1 to Day 7**")
        st.caption(f"Each lead uses the same {matched['valid_date'].nunique()} verification dates.")
        display_chart(figure_style(curve, 285), "sih_error_growth", "Error by forecast lead day")


def historical_view(bundle):
    archive = bundle["regional_test_archive"]
    replay_events(archive, bundle["decision_cutoff"], bundle["bust_definition"])
    historical_errors(archive)


def threshold_scores(archive, model, cutoffs):
    risks = archive[f"{model}_risk"].to_numpy()
    busts = archive["is_bust"].to_numpy(dtype=bool)
    flags = len(risks) - np.searchsorted(np.sort(risks), cutoffs)
    observed = int(busts.sum())
    caught = observed - np.searchsorted(np.sort(risks[busts]), cutoffs)
    precision = np.divide(caught, flags, out=np.zeros(len(cutoffs)), where=flags > 0)
    recall = caught / observed if observed else np.zeros(len(cutoffs))
    return pd.DataFrame({
        "Cutoff": cutoffs, "Precision": precision, "Recall": recall,
        "F1": np.divide(2 * caught, observed + flags, out=np.zeros(len(cutoffs)), where=observed + flags > 0),
    })


def technical_view(bundle, diagnostics):
    archive = bundle["regional_test_archive"]
    y = archive["is_bust"].to_numpy()
    observed_busts = int(y.sum())
    risks = {name: archive[f"{name}_risk"].to_numpy() for name in MODEL_NAMES}
    metrics = pd.DataFrame(bundle["metrics"]).rename(index=METRIC_LABELS)
    start, end = bundle["verification_periods"]["test"]
    with st.container(key="glass_model_scores"):
        st.subheader("Model comparison")
        st.caption(f"Saved 2024 holdout · {start:%d %b} to {end:%d %b} · {len(archive):,} forecasts · "
                   f"{observed_busts:,} observed busts. Both models score the same forecasts.")
        default = int(round(bundle["decision_cutoff"] * 100))
        cutoff = glass_slider("Raw bust probability cutoff", "%", 0, 100, default, 1,
                              "sih_threshold_cutoff", presets=(10, 25, 50)) / 100
        matrices = {name: confusion_matrix(y, risk >= cutoff, labels=[0, 1]) for name, risk in risks.items()}
        for name, matrix in matrices.items():
            tn, fp, fn, tp = map(int, matrix.ravel())
            metrics.loc[["Accuracy", "Precision", "Recall", "F1-Score"], name] = (
                (tn + tp) / len(y),
                tp / (tp + fp) if tp + fp else 0.0,
                tp / observed_busts if observed_busts else 0.0,
                2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            )
        show_kpis([
            (f"{name} recall", f"{metrics.at['Recall', name]:.1%}",
             f"{matrices[name][1, 1]:,} of {observed_busts:,} observed busts detected at {cutoff:.0%}")
            for name in MODEL_NAMES
        ])
        table_col, chart_col = st.columns([1, 1.15], gap="medium")
        with table_col:
            data_table(
                ("Test metric", *MODEL_NAMES),
                ((index, [f"{row[name]:.4f}" for name in MODEL_NAMES], False)
                 for index, row in metrics.iterrows()),
            )
        comparison = px.bar(
            metrics.loc[["Precision", "Recall", "F1-Score", "ROC-AUC"]].reset_index(names="Metric"),
            x="Metric", y=list(MODEL_NAMES), barmode="group", color_discrete_sequence=FILLS,
            labels={"value": "Score", "variable": "Model"},
        )
        comparison.update_yaxes(range=[0, 1])
        with chart_col:
            display_chart(figure_style(comparison, 318), "sih_metric_bars", "Model metrics at the selected cutoff")
        st.caption(
            "A lower cutoff generally catches more busts and flags more false alarms. "
            "ROC-AUC, Brier Score, Probability MAE, and Probability RMSE use the raw probabilities and stay fixed."
        )
        st.caption(
            f"Operational XGBoost probabilities use a post-hoc calibration fit through {diagnostics['fit_end']:%d %b %Y}. "
            f"On {diagnostics['check_rows']:,} later archive rows, Brier was {diagnostics['raw_brier']:.4f} before "
            f"and {diagnostics['adjusted_brier']:.4f} after calibration."
        )
    left, right = st.columns([1, 1.04], gap="medium")
    with left, st.container(key="glass_shap"):
        st.subheader("SHAP Feature Attribution")
        select_model = st.segmented_control("Model to explain", MODEL_NAMES, default=RISK_MODEL, required=True,
                                            key="sih_shap_model")
        population = st.segmented_control("Forecasts to explain", ["All test rows", "Observed busts"],
                                          default="All test rows", required=True, key="sih_shap_population")
        prefix = "xgb" if select_model == "XGBoost" else "rf"
        rows = archive if population == "All test rows" else archive.loc[archive["is_bust"].eq(1)]
        attribution = pd.Series({
            FEATURE_LABELS[field].removeprefix("the ").capitalize(): rows[f"{prefix}_shap_{field}"].abs().mean()
            for field in bundle["features"]
        }).nlargest(9).sort_values()
        units = bundle["shap_units"][select_model]
        fig = go.Figure(go.Bar(x=attribution.to_list(), y=attribution.index.to_list(),
                               orientation="h", marker_color=FILLS[0]))
        fig.update_xaxes(title=f"Mean absolute SHAP contribution · {units}")
        display_chart(figure_style(fig, 355), "sih_shap_drivers", "Largest average SHAP contributions by weather feature")
    with right, st.container(key="glass_threshold"):
        st.subheader(f"Confusion Matrix · {cutoff:.0%} cutoff")
        chosen = st.segmented_control("Model to inspect", MODEL_NAMES, default=RISK_MODEL, required=True,
                                      key="sih_threshold_model")
        matrix = matrices[chosen]
        fig = go.Figure(go.Heatmap(
            z=matrix.tolist(), x=["No bust", "Bust"], y=["No bust", "Bust"],
            colorscale=[[0, "#413341"], [1, "#e88e66"]], showscale=False, text=matrix.tolist(),
            texttemplate="%{text}", hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} forecasts<extra></extra>",
        ))
        fig.update_xaxes(title="Predicted", side="bottom")
        fig.update_yaxes(title="Observed", autorange="reversed")
        display_chart(figure_style(fig, 250), "sih_confusion_matrix", "Confusion matrix at the selected cutoff")
        scores = threshold_scores(archive, chosen, np.arange(101) / 100)
        sensitivity = px.line(
            scores,
            x="Cutoff", y=["Precision", "Recall", "F1"], color_discrete_sequence=[*FILLS, "#8ee3b6"],
            labels={"value": "Score", "variable": "Metric"},
        )
        sensitivity.update_xaxes(tickformat=".0%", title="Raw probability cutoff")
        sensitivity.update_yaxes(range=[0, 1])
        sensitivity.add_vline(x=cutoff, line_dash="dash", line_color="#fff0e5")
        display_chart(figure_style(sensitivity, 250), "sih_threshold_curve", "Precision, recall, and F1 by decision threshold")


def main():
    st.set_page_config(page_title=TITLE, page_icon="🌤️", layout="wide", initial_sidebar_state="locked")
    st.html(STYLES)
    selected = navigation()
    st.html(f"""
        <header class="sih-header">
            <h1>{escape(TITLE)}</h1>
            <span class="animated-weather" aria-hidden="true">
                <span class="weather-sun"></span>
                <span class="weather-cloud weather-cloud--back"></span>
                <span class="weather-cloud"></span>
            </span>
        </header>
    """)
    try:
        bundle, calibrator, diagnostics, archived, archived_as_of = load_bundle(BUNDLE_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, ImportError, EOFError, pickle.UnpicklingError):
        st.error("The India model bundle could not be loaded. Verify that sih_india_bust_model.pkl and the dependencies are installed.")
        return
    if selected == "overview":
        overview(bundle, calibrator, archived, archived_as_of)
    elif selected == "city":
        city_view(bundle, calibrator)
    elif selected == "history":
        historical_view(bundle)
    else:
        technical_view(bundle, diagnostics)


if __name__ == "__main__":
    main()
