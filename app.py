from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# =============================================================================
# Paths and application configuration
# =============================================================================

APP_TITLE = "Netflix Trend Forecasting Intelligence"

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "report"

HISTORY_PATH = REPORT_DIR / "historical_annual_release_counts.csv"
MODEL_CARD_PATH = REPORT_DIR / "forecast_model_card.json"
COMPARISON_PATH = REPORT_DIR / "forecast_model_comparison.csv"

REQUIRED_HISTORY_COLUMNS = {
    "Year",
    "Movie",
    "TV Show",
}

SERIES_COLUMNS = [
    "Movie",
    "TV Show",
    "Total",
]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Styling
# =============================================================================

st.markdown(
    """
    <style>
        :root {
            --primary: #7c3aed;
            --accent: #ec4899;
            --surface: rgba(255,255,255,0.045);
            --border: rgba(148,163,184,0.22);
            --text-soft: #aab4c5;
        }

        .stApp {
            background:
                radial-gradient(
                    circle at 8% 0%,
                    rgba(124,58,237,0.17),
                    transparent 31rem
                ),
                radial-gradient(
                    circle at 92% 4%,
                    rgba(236,72,153,0.12),
                    transparent 28rem
                );
        }

        .block-container {
            max-width: 1480px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 2.1rem 2.2rem;
            border: 1px solid var(--border);
            border-radius: 24px;
            background:
                linear-gradient(
                    135deg,
                    rgba(91,33,182,0.96),
                    rgba(124,58,237,0.82) 56%,
                    rgba(236,72,153,0.72)
                );
            box-shadow: 0 22px 55px rgba(15,23,42,0.22);
            margin-bottom: 1.4rem;
        }

        .hero-kicker {
            color: rgba(255,255,255,0.82);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }

        .hero-title {
            color: white;
            font-size: clamp(2rem, 5vw, 3.45rem);
            font-weight: 850;
            line-height: 1.05;
            letter-spacing: -0.04em;
            margin: 0;
            max-width: 980px;
        }

        .hero-subtitle {
            color: rgba(255,255,255,0.86);
            font-size: 1.02rem;
            margin: 0.85rem 0 0;
            max-width: 850px;
        }

        .info-card,
        .model-card {
            border: 1px solid var(--border);
            border-radius: 18px;
            background: var(--surface);
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }

        .card-label {
            color: var(--text-soft);
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        .card-title {
            font-size: 1.16rem;
            font-weight: 800;
            margin-bottom: 0.4rem;
        }

        .card-text {
            color: var(--text-soft);
            font-size: 0.88rem;
            line-height: 1.55;
        }

        .status-ok {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.34rem 0.65rem;
            border-radius: 999px;
            background: rgba(16,185,129,0.12);
            border: 1px solid rgba(16,185,129,0.30);
            font-size: 0.78rem;
            font-weight: 750;
        }

        .section-heading {
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0.45rem 0 0.8rem;
        }

        .footer {
            text-align: center;
            color: var(--text-soft);
            font-size: 0.78rem;
            padding-top: 2.5rem;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid var(--border);
        }

        [data-testid="stMetric"] {
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.8rem 1rem;
            background: var(--surface);
        }

        div[data-testid="stForm"] {
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 1.1rem 1.2rem 0.35rem;
            background: var(--surface);
        }

        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 12px;
            font-weight: 750;
            min-height: 2.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Portable assets
# =============================================================================

@dataclass(frozen=True)
class PortableAssets:
    history: pd.DataFrame
    model_card: dict[str, Any]
    comparison: pd.DataFrame
    selected_models: dict[str, str]
    metrics_by_series: dict[str, dict[str, float]]
    limitations: list[str]


def _safe_html(value: Any) -> str:
    return html.escape(
        str(value),
        quote=True,
    )


@st.cache_data(show_spinner=False)
def load_portable_assets() -> PortableAssets:
    """
    Load portable text-based project artefacts.

    No fitted statsmodels object is unpickled. This avoids deployment
    failures caused by internal library-version differences.
    """

    missing_files = [
        str(path.relative_to(BASE_DIR))
        for path in [
            HISTORY_PATH,
            MODEL_CARD_PATH,
            COMPARISON_PATH,
        ]
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required project files are missing: "
            f"{missing_files}"
        )

    history_raw = pd.read_csv(
        HISTORY_PATH
    )

    missing_history_columns = (
        REQUIRED_HISTORY_COLUMNS
        - set(history_raw.columns)
    )

    if missing_history_columns:
        raise ValueError(
            "Historical CSV is missing columns: "
            f"{sorted(missing_history_columns)}"
        )

    history_raw["Year"] = pd.to_numeric(
        history_raw["Year"],
        errors="coerce",
    )

    history_raw["Movie"] = pd.to_numeric(
        history_raw["Movie"],
        errors="coerce",
    )

    history_raw["TV Show"] = pd.to_numeric(
        history_raw["TV Show"],
        errors="coerce",
    )

    history_raw = history_raw.dropna(
        subset=[
            "Year",
            "Movie",
            "TV Show",
        ]
    ).copy()

    history_raw["Year"] = (
        history_raw["Year"]
        .astype(int)
    )

    history_raw = (
        history_raw
        .drop_duplicates(
            subset=["Year"],
            keep="last",
        )
        .sort_values("Year")
    )

    history_raw["Total"] = (
        history_raw["Movie"]
        + history_raw["TV Show"]
    )

    history = history_raw.set_index(
        "Year"
    )[SERIES_COLUMNS]

    with MODEL_CARD_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        model_card = json.load(file)

    comparison = pd.read_csv(
        COMPARISON_PATH
    )

    selected_models = {
        str(series_name): str(model_name)
        for series_name, model_name in model_card.get(
            "selected_models",
            {},
        ).items()
    }

    for series_name in SERIES_COLUMNS:
        if series_name not in selected_models:
            selected_models[series_name] = (
                "Holt Damped Trend"
            )

    metrics_by_series: dict[str, dict[str, float]] = {}

    for row in model_card.get(
        "best_model_metrics",
        [],
    ):
        series_name = str(
            row.get("Series", "")
        )

        if series_name:
            metrics_by_series[series_name] = {
                "MAE": float(
                    row.get(
                        "Holdout MAE",
                        0.0,
                    )
                ),
                "RMSE": float(
                    row.get(
                        "Holdout RMSE",
                        0.0,
                    )
                ),
                "MAPE (%)": float(
                    row.get(
                        "Holdout MAPE (%)",
                        0.0,
                    )
                ),
                "SMAPE (%)": float(
                    row.get(
                        "Holdout SMAPE (%)",
                        0.0,
                    )
                ),
            }

    return PortableAssets(
        history=history,
        model_card=model_card,
        comparison=comparison,
        selected_models=selected_models,
        metrics_by_series=metrics_by_series,
        limitations=[
            str(value)
            for value in model_card.get(
                "limitations",
                [],
            )
        ],
    )


# =============================================================================
# Historical input validation
# =============================================================================

def validate_custom_history(
    raw_history: pd.DataFrame,
) -> pd.DataFrame:
    """Validate custom Year, Movie and TV Show annual data."""

    data = raw_history.copy()
    data.columns = [
        str(column).strip()
        for column in data.columns
    ]

    missing_columns = (
        REQUIRED_HISTORY_COLUMNS
        - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            "Custom CSV is missing columns: "
            f"{sorted(missing_columns)}"
        )

    for column in [
        "Year",
        "Movie",
        "TV Show",
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.dropna(
        subset=[
            "Year",
            "Movie",
            "TV Show",
        ]
    ).copy()

    data["Year"] = data["Year"].astype(int)

    if data["Year"].duplicated().any():
        raise ValueError(
            "Custom CSV contains duplicate years."
        )

    data = data.sort_values("Year")

    expected_years = list(
        range(
            int(data["Year"].min()),
            int(data["Year"].max()) + 1,
        )
    )

    if data["Year"].tolist() != expected_years:
        raise ValueError(
            "Custom history must contain consecutive years."
        )

    if (
        data[
            [
                "Movie",
                "TV Show",
            ]
        ] < 0
    ).any().any():
        raise ValueError(
            "Release counts cannot be negative."
        )

    if len(data) < 10:
        raise ValueError(
            "Custom history must contain at least 10 annual rows."
        )

    data["Total"] = (
        data["Movie"]
        + data["TV Show"]
    )

    return data.set_index(
        "Year"
    )[SERIES_COLUMNS]


def update_latest_year(
    history: pd.DataFrame,
    movie_count: float,
    tv_count: float,
) -> pd.DataFrame:
    """Replace the latest year's Movie and TV Show counts."""

    updated = history.copy()
    latest_year = int(
        updated.index.max()
    )

    updated.loc[
        latest_year,
        "Movie",
    ] = float(movie_count)

    updated.loc[
        latest_year,
        "TV Show",
    ] = float(tv_count)

    updated.loc[
        latest_year,
        "Total",
    ] = float(
        movie_count
        + tv_count
    )

    return updated


# =============================================================================
# Forecasting
# =============================================================================

def fit_holt_and_forecast(
    history: pd.Series,
    future_years: pd.Index,
) -> pd.Series:
    """
    Fit Holt's additive damped-trend model on the active history.
    """

    values = (
        history
        .astype(float)
        .values
    )

    fitted_model = ExponentialSmoothing(
        values,
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    ).fit(
        optimized=True
    )

    predictions = np.maximum(
        0.0,
        fitted_model.forecast(
            len(future_years)
        ),
    )

    return pd.Series(
        predictions,
        index=future_years,
        dtype=float,
    )


def apply_scenario_adjustment(
    forecast: pd.Series,
    annual_adjustment: float,
) -> pd.Series:
    """Apply a cumulative annual scenario adjustment."""

    annual_rate = (
        float(annual_adjustment)
        / 100.0
    )

    factors = np.power(
        1.0 + annual_rate,
        np.arange(
            1,
            len(forecast) + 1,
        ),
    )

    return pd.Series(
        np.maximum(
            0.0,
            forecast.values
            * factors,
        ),
        index=forecast.index,
        dtype=float,
    )


def approximate_interval(
    forecast: pd.Series,
    rmse: float,
) -> pd.DataFrame:
    """
    Create approximate widening 95% forecast intervals from holdout RMSE.
    """

    step_scale = np.sqrt(
        np.arange(
            1,
            len(forecast) + 1,
        )
    )

    margin = (
        1.96
        * max(
            float(rmse),
            0.0,
        )
        * step_scale
    )

    return pd.DataFrame(
        {
            "Lower": np.maximum(
                0.0,
                forecast.values
                - margin,
            ),
            "Forecast": forecast.values,
            "Upper": forecast.values
            + margin,
        },
        index=forecast.index,
    )


@st.cache_data(show_spinner=False)
def generate_forecast(
    history: pd.DataFrame,
    horizon: int,
    movie_adjustment: float,
    tv_adjustment: float,
    metrics_by_series: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Fit portable Holt models and generate future forecasts."""

    latest_year = int(
        history.index.max()
    )

    future_years = pd.Index(
        range(
            latest_year + 1,
            latest_year + horizon + 1,
        ),
        name="Year",
    )

    raw_movie = fit_holt_and_forecast(
        history["Movie"],
        future_years,
    )

    raw_tv = fit_holt_and_forecast(
        history["TV Show"],
        future_years,
    )

    raw_total = fit_holt_and_forecast(
        history["Total"],
        future_years,
    )

    movie_forecast = apply_scenario_adjustment(
        raw_movie,
        movie_adjustment,
    )

    tv_forecast = apply_scenario_adjustment(
        raw_tv,
        tv_adjustment,
    )

    latest_total = max(
        float(
            history["Total"].iloc[-1]
        ),
        1.0,
    )

    movie_weight = float(
        history["Movie"].iloc[-1]
        / latest_total
    )

    tv_weight = float(
        history["TV Show"].iloc[-1]
        / latest_total
    )

    total_adjustment = (
        movie_adjustment
        * movie_weight
        + tv_adjustment
        * tv_weight
    )

    total_forecast = apply_scenario_adjustment(
        raw_total,
        total_adjustment,
    )

    movie_interval = approximate_interval(
        movie_forecast,
        metrics_by_series.get(
            "Movie",
            {},
        ).get(
            "RMSE",
            0.0,
        ),
    )

    tv_interval = approximate_interval(
        tv_forecast,
        metrics_by_series.get(
            "TV Show",
            {},
        ).get(
            "RMSE",
            0.0,
        ),
    )

    total_interval = approximate_interval(
        total_forecast,
        metrics_by_series.get(
            "Total",
            {},
        ).get(
            "RMSE",
            0.0,
        ),
    )

    table = pd.DataFrame(
        index=future_years
    )

    table["Movie Forecast"] = (
        movie_forecast
    )
    table["Movie Lower 95%"] = (
        movie_interval["Lower"]
    )
    table["Movie Upper 95%"] = (
        movie_interval["Upper"]
    )

    table["TV Show Forecast"] = (
        tv_forecast
    )
    table["TV Show Lower 95%"] = (
        tv_interval["Lower"]
    )
    table["TV Show Upper 95%"] = (
        tv_interval["Upper"]
    )

    table["Reconciled Total Forecast"] = (
        table["Movie Forecast"]
        + table["TV Show Forecast"]
    )

    table["Independent Total Forecast"] = (
        total_forecast
    )
    table["Total Lower 95%"] = (
        total_interval["Lower"]
    )
    table["Total Upper 95%"] = (
        total_interval["Upper"]
    )

    table["Forecast Movie Share (%)"] = np.where(
        table[
            "Reconciled Total Forecast"
        ] > 0,
        (
            table["Movie Forecast"]
            / table[
                "Reconciled Total Forecast"
            ]
            * 100
        ),
        np.nan,
    )

    table["Forecast TV Show Share (%)"] = np.where(
        table[
            "Reconciled Total Forecast"
        ] > 0,
        (
            table["TV Show Forecast"]
            / table[
                "Reconciled Total Forecast"
            ]
            * 100
        ),
        np.nan,
    )

    return table


def calculate_insights(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
) -> dict[str, float | str]:
    """Calculate executive dashboard insights."""

    latest_total = float(
        history["Total"].iloc[-1]
    )

    final_total = float(
        forecast[
            "Reconciled Total Forecast"
        ].iloc[-1]
    )

    percentage_change = (
        (
            final_total
            - latest_total
        )
        / max(
            latest_total,
            1.0,
        )
        * 100
    )

    cagr = (
        (
            final_total
            / max(
                latest_total,
                1.0,
            )
        )
        ** (
            1
            / max(
                len(forecast),
                1,
            )
        )
        - 1
    ) * 100

    if percentage_change > 5:
        direction = "Growth"
    elif percentage_change < -5:
        direction = "Decline"
    else:
        direction = "Stable"

    return {
        "direction": direction,
        "latest_total": latest_total,
        "final_total": final_total,
        "percentage_change": percentage_change,
        "cagr": cagr,
    }


# =============================================================================
# Main application
# =============================================================================

def main() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">
                Portable Time-Series Forecasting Platform
            </div>
            <h1 class="hero-title">
                {_safe_html(APP_TITLE)}
            </h1>
            <p class="hero-subtitle">
                Explore historical Netflix release trends, modify annual
                inputs, upload custom data, and generate interactive Movie,
                TV Show and Total forecasts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        assets = load_portable_assets()
    except Exception as exc:
        st.error(
            "Portable forecasting assets could not be loaded."
        )
        st.code(str(exc))
        st.markdown(
            """
            Confirm that these repository files exist:

            - `report/historical_annual_release_counts.csv`
            - `report/forecast_model_card.json`
            - `report/forecast_model_comparison.csv`
            """
        )
        st.stop()

    with st.sidebar:
        st.markdown("## Forecast Inputs")

        st.markdown(
            '<span class="status-ok">● Portable engine ready</span>',
            unsafe_allow_html=True,
        )

        st.caption(
            "No fitted statsmodels object is unpickled."
        )

        st.divider()

        history_source = st.radio(
            "Historical data source",
            options=[
                "Use project history",
                "Upload custom annual CSV",
            ],
        )

        custom_file = None

        if history_source == (
            "Upload custom annual CSV"
        ):
            custom_file = st.file_uploader(
                "Upload annual history CSV",
                type=["csv"],
            )

            template = (
                assets.history
                .reset_index()
            )

            st.download_button(
                "Download CSV template",
                data=template[
                    [
                        "Year",
                        "Movie",
                        "TV Show",
                    ]
                ].to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=(
                    "netflix_annual_history_template.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()

        horizon = st.slider(
            "Forecast horizon",
            min_value=1,
            max_value=10,
            value=int(
                assets.model_card.get(
                    "forecast_horizon",
                    5,
                )
            ),
            step=1,
        )

    history = assets.history.copy()
    data_source_label = "Project history"

    if (
        custom_file is not None
        and history_source
        == "Upload custom annual CSV"
    ):
        try:
            history = validate_custom_history(
                pd.read_csv(
                    custom_file
                )
            )

            data_source_label = (
                "Custom uploaded history"
            )

            st.success(
                "Custom historical data loaded."
            )
        except Exception as exc:
            st.error(
                f"Custom CSV could not be used: {exc}"
            )
            st.info(
                "Project history is being used instead."
            )

    latest_year = int(
        history.index.max()
    )

    input_tab, dashboard_tab, evaluation_tab, details_tab = st.tabs(
        [
            "Input Features",
            "Forecast Dashboard",
            "Model Evaluation",
            "Model Details",
        ]
    )

    with input_tab:
        st.markdown(
            '<div class="section-heading">Interactive inputs</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="info-card">
                <div class="card-label">Active history</div>
                <div class="card-title">
                    {_safe_html(data_source_label)}
                </div>
                <div class="card-text">
                    Historical period:
                    {history.index.min()}–{history.index.max()}
                    · {len(history)} yearly observations
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form(
            "forecast_input_form"
        ):
            left, right = st.columns(2)

            with left:
                override_latest = st.checkbox(
                    "Edit latest complete-year counts",
                    value=True,
                )

                movie_count = st.number_input(
                    f"Movie releases in {latest_year}",
                    min_value=0,
                    max_value=100000,
                    value=int(
                        round(
                            history.loc[
                                latest_year,
                                "Movie",
                            ]
                        )
                    ),
                    step=1,
                    disabled=not override_latest,
                )

                tv_count = st.number_input(
                    f"TV Show releases in {latest_year}",
                    min_value=0,
                    max_value=100000,
                    value=int(
                        round(
                            history.loc[
                                latest_year,
                                "TV Show",
                            ]
                        )
                    ),
                    step=1,
                    disabled=not override_latest,
                )

            with right:
                movie_adjustment = st.slider(
                    "Movie annual scenario adjustment",
                    min_value=-20.0,
                    max_value=20.0,
                    value=0.0,
                    step=0.5,
                    format="%.1f%%",
                )

                tv_adjustment = st.slider(
                    "TV Show annual scenario adjustment",
                    min_value=-20.0,
                    max_value=20.0,
                    value=0.0,
                    step=0.5,
                    format="%.1f%%",
                )

            submitted = st.form_submit_button(
                "Generate forecast",
                type="primary",
                use_container_width=True,
            )

        active_history = (
            update_latest_year(
                history,
                movie_count=float(
                    movie_count
                ),
                tv_count=float(
                    tv_count
                ),
            )
            if override_latest
            else history.copy()
        )

        if (
            submitted
            or "portable_forecast" not in st.session_state
        ):
            with st.spinner(
                "Fitting Holt trend models..."
            ):
                forecast = generate_forecast(
                    history=active_history,
                    horizon=horizon,
                    movie_adjustment=movie_adjustment,
                    tv_adjustment=tv_adjustment,
                    metrics_by_series=(
                        assets.metrics_by_series
                    ),
                )

            st.session_state[
                "portable_forecast"
            ] = forecast

            st.session_state[
                "portable_history"
            ] = active_history

            st.session_state[
                "portable_inputs"
            ] = {
                "data_source": data_source_label,
                "movie_adjustment": movie_adjustment,
                "tv_adjustment": tv_adjustment,
            }

            st.success(
                "Forecast generated successfully."
            )

        st.markdown("#### Active historical values")

        st.dataframe(
            active_history.tail(12),
            use_container_width=True,
        )

    forecast = st.session_state.get(
        "portable_forecast"
    )

    active_history = st.session_state.get(
        "portable_history",
        history,
    )

    active_inputs = st.session_state.get(
        "portable_inputs",
        {
            "data_source": data_source_label,
            "movie_adjustment": 0.0,
            "tv_adjustment": 0.0,
        },
    )

    with dashboard_tab:
        if not isinstance(
            forecast,
            pd.DataFrame,
        ):
            st.info(
                "Generate a forecast from Input Features."
            )
        else:
            insights = calculate_insights(
                active_history,
                forecast,
            )

            metric_1, metric_2, metric_3, metric_4 = st.columns(
                4
            )

            metric_1.metric(
                "Direction",
                insights["direction"],
            )

            metric_2.metric(
                "Final forecast total",
                f"{insights['final_total']:.0f}",
                delta=(
                    f"{insights['percentage_change']:.1f}% "
                    "vs latest history"
                ),
            )

            metric_3.metric(
                "Forecast CAGR",
                f"{insights['cagr']:.2f}%",
            )

            metric_4.metric(
                "Forecast period",
                (
                    f"{forecast.index.min()}–"
                    f"{forecast.index.max()}"
                ),
            )

            st.caption(
                f"Data source: {active_inputs['data_source']} · "
                f"Movie adjustment: "
                f"{active_inputs['movie_adjustment']:+.1f}% · "
                f"TV adjustment: "
                f"{active_inputs['tv_adjustment']:+.1f}%"
            )

            st.markdown(
                '<div class="section-heading">Historical and future total trend</div>',
                unsafe_allow_html=True,
            )

            st.line_chart(
                pd.concat(
                    [
                        active_history[
                            ["Total"]
                        ].rename(
                            columns={
                                "Total": "Historical Total"
                            }
                        ),
                        forecast[
                            [
                                "Independent Total Forecast",
                                "Reconciled Total Forecast",
                            ]
                        ],
                    ],
                    axis=1,
                ),
                use_container_width=True,
            )

            left, right = st.columns(2)

            with left:
                st.markdown("#### Movie forecast")

                st.line_chart(
                    pd.concat(
                        [
                            active_history[
                                ["Movie"]
                            ].rename(
                                columns={
                                    "Movie": "Historical Movies"
                                }
                            ),
                            forecast[
                                ["Movie Forecast"]
                            ],
                        ],
                        axis=1,
                    ),
                    use_container_width=True,
                )

            with right:
                st.markdown("#### TV Show forecast")

                st.line_chart(
                    pd.concat(
                        [
                            active_history[
                                ["TV Show"]
                            ].rename(
                                columns={
                                    "TV Show": "Historical TV Shows"
                                }
                            ),
                            forecast[
                                ["TV Show Forecast"]
                            ],
                        ],
                        axis=1,
                    ),
                    use_container_width=True,
                )

            st.markdown("#### Detailed forecast")

            st.dataframe(
                forecast.round(2),
                use_container_width=True,
            )

            st.download_button(
                "Download forecast CSV",
                data=(
                    forecast
                    .reset_index()
                    .round(4)
                    .to_csv(
                        index=False
                    )
                    .encode("utf-8")
                ),
                file_name=(
                    "netflix_portable_trend_forecast.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

    with evaluation_tab:
        st.markdown(
            '<div class="section-heading">Holdout model comparison</div>',
            unsafe_allow_html=True,
        )

        st.dataframe(
            assets.comparison.round(3),
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "Lower MAE and RMSE indicate better forecasting performance."
        )

    with details_tab:
        st.markdown(
            '<div class="section-heading">Portable model architecture</div>',
            unsafe_allow_html=True,
        )

        model_columns = st.columns(3)

        for column, series_name in zip(
            model_columns,
            SERIES_COLUMNS,
        ):
            with column:
                st.markdown(
                    f"""
                    <div class="model-card">
                        <div class="card-label">
                            {_safe_html(series_name)}
                        </div>
                        <div class="card-title">
                            {_safe_html(
                                assets.selected_models[
                                    series_name
                                ]
                            )}
                        </div>
                        <div class="card-text">
                            Fitted fresh on the active historical input.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown(
            """
            <div class="info-card">
                <div class="card-label">Why this deployment is portable</div>
                <div class="card-text">
                    The app loads CSV and JSON artefacts instead of
                    unpickling a fitted statsmodels results object.
                    Holt Damped Trend models are fitted at runtime using
                    the active historical data, avoiding internal
                    cross-version pickle compatibility failures.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for limitation in assets.limitations:
            st.warning(
                limitation
            )

    st.markdown(
        """
        <div class="footer">
            Netflix Trend Forecasting Intelligence · Portable Holt models,
            custom inputs and interactive trend scenarios
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
