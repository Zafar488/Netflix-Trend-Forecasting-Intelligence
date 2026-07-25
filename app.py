from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# =============================================================================
# App configuration
# =============================================================================

APP_TITLE = "Netflix Trend Forecasting Intelligence"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "netflix_trend_forecasting_model.joblib"
MODEL_PATH = Path(
    os.getenv("NETFLIX_TREND_MODEL_PATH", str(DEFAULT_MODEL_PATH))
).expanduser()

REQUIRED_BUNDLE_KEYS = {
    "project_name",
    "last_complete_year",
    "forecast_horizon",
    "n_lags",
    "series_columns",
    "historical_annual_counts",
    "selected_models",
    "evaluation_summary",
}

SERIES_COLUMNS = ["Movie", "TV Show", "Total"]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Professional styling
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
                radial-gradient(circle at 8% 0%, rgba(124,58,237,0.17), transparent 31rem),
                radial-gradient(circle at 92% 4%, rgba(236,72,153,0.12), transparent 28rem);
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

        .hero::after {
            content: "";
            position: absolute;
            width: 280px;
            height: 280px;
            border-radius: 999px;
            right: -90px;
            top: -125px;
            background: rgba(255,255,255,0.11);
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

        .input-card,
        .model-card,
        .info-card {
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

        .model-badge {
            display: inline-block;
            padding: 0.28rem 0.58rem;
            border-radius: 999px;
            background: linear-gradient(
                135deg,
                rgba(124,58,237,0.22),
                rgba(236,72,153,0.17)
            );
            border: 1px solid rgba(124,58,237,0.32);
            font-size: 0.78rem;
            font-weight: 800;
            margin-top: 0.35rem;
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
# Model bundle
# =============================================================================

@dataclass(frozen=True)
class ForecastAssets:
    project_name: str
    historical_counts: pd.DataFrame
    selected_models: dict[str, Any]
    evaluation_summary: dict[str, Any]
    last_complete_year: int
    default_horizon: int
    n_lags: int
    series_columns: list[str]
    limitations: list[str]


@st.cache_resource(show_spinner=False)
def load_forecast_assets(model_path: str) -> ForecastAssets:
    """Load and validate the local Joblib forecasting bundle."""

    path = Path(model_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Forecast model file was not found at: {path}"
        )

    bundle = joblib.load(path)

    if not isinstance(bundle, dict):
        raise TypeError(
            "The Joblib file must contain a dictionary bundle."
        )

    missing_keys = REQUIRED_BUNDLE_KEYS - set(bundle)

    if missing_keys:
        raise KeyError(
            "Forecast bundle is missing required keys: "
            f"{sorted(missing_keys)}"
        )

    history = bundle["historical_annual_counts"]

    if not isinstance(history, pd.DataFrame):
        raise TypeError(
            "historical_annual_counts must be a pandas DataFrame."
        )

    history = history.copy()
    history.index = pd.to_numeric(
        history.index,
        errors="raise",
    ).astype(int)
    history = history.sort_index()

    for column in SERIES_COLUMNS:
        if column not in history.columns:
            raise KeyError(
                f"Historical data is missing '{column}'."
            )

        history[column] = pd.to_numeric(
            history[column],
            errors="coerce",
        )

    if history[SERIES_COLUMNS].isnull().any().any():
        raise ValueError(
            "Historical series contains invalid numeric values."
        )

    selected_models = bundle["selected_models"]

    for series_name in SERIES_COLUMNS:
        if series_name not in selected_models:
            raise KeyError(
                f"No selected model exists for '{series_name}'."
            )

    return ForecastAssets(
        project_name=str(bundle["project_name"]),
        historical_counts=history[SERIES_COLUMNS],
        selected_models=selected_models,
        evaluation_summary=bundle["evaluation_summary"],
        last_complete_year=int(bundle["last_complete_year"]),
        default_horizon=int(bundle["forecast_horizon"]),
        n_lags=int(bundle["n_lags"]),
        series_columns=[
            str(value)
            for value in bundle["series_columns"]
        ],
        limitations=[
            str(value)
            for value in bundle.get("limitations", [])
        ],
    )


# =============================================================================
# Time-series feature engineering
# =============================================================================

def make_feature_vector(
    history: list[float],
    year: int,
    start_year: int,
    n_lags: int,
) -> dict[str, float]:
    """Create one lag-based feature row using historical values only."""

    history_array = np.asarray(
        history,
        dtype=float,
    )

    if len(history_array) < n_lags:
        raise ValueError(
            f"At least {n_lags} historical observations are required."
        )

    row: dict[str, float] = {
        "year": int(year),
        "time_index": int(year - start_year),
    }

    for lag in range(1, n_lags + 1):
        row[f"lag_{lag}"] = float(
            history_array[-lag]
        )

    for window in (3, 5):
        recent = history_array[
            -min(window, len(history_array)):
        ]

        row[f"rolling_mean_{window}"] = float(
            np.mean(recent)
        )

        row[f"rolling_std_{window}"] = float(
            np.std(
                recent,
                ddof=0,
            )
        )

    row["momentum_1"] = (
        float(
            history_array[-1]
            - history_array[-2]
        )
        if len(history_array) >= 2
        else 0.0
    )

    row["momentum_3"] = (
        float(
            history_array[-1]
            - history_array[-4]
        )
        if len(history_array) >= 4
        else 0.0
    )

    row["recent_growth"] = (
        float(
            (
                history_array[-1]
                - history_array[-2]
            )
            / max(
                abs(history_array[-2]),
                1.0,
            )
        )
        if len(history_array) >= 2
        else 0.0
    )

    return row


def build_supervised_dataset(
    series: pd.Series,
    n_lags: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Convert an annual time series into supervised ML data."""

    clean_series = (
        series
        .astype(float)
        .sort_index()
    )

    years = clean_series.index.astype(int).tolist()
    values = clean_series.tolist()
    start_year = int(years[0])

    rows: list[dict[str, float]] = []

    for position in range(n_lags, len(values)):
        row = make_feature_vector(
            history=values[:position],
            year=years[position],
            start_year=start_year,
            n_lags=n_lags,
        )

        row["target"] = float(
            values[position]
        )

        rows.append(row)

    frame = pd.DataFrame(rows).set_index("year")

    return (
        frame.drop(columns=["target"]),
        frame["target"],
    )


# =============================================================================
# Input handling
# =============================================================================

def validate_history_frame(
    raw_history: pd.DataFrame,
    n_lags: int,
) -> pd.DataFrame:
    """
    Validate a custom annual history file.

    Required columns:
    Year, Movie, TV Show
    """

    history = raw_history.copy()
    history.columns = [
        str(column).strip()
        for column in history.columns
    ]

    required = {
        "Year",
        "Movie",
        "TV Show",
    }

    missing = required - set(history.columns)

    if missing:
        raise ValueError(
            "Custom CSV is missing required columns: "
            f"{sorted(missing)}"
        )

    history["Year"] = pd.to_numeric(
        history["Year"],
        errors="coerce",
    )

    history["Movie"] = pd.to_numeric(
        history["Movie"],
        errors="coerce",
    )

    history["TV Show"] = pd.to_numeric(
        history["TV Show"],
        errors="coerce",
    )

    history = history.dropna(
        subset=[
            "Year",
            "Movie",
            "TV Show",
        ]
    ).copy()

    history["Year"] = history["Year"].astype(int)

    if history["Year"].duplicated().any():
        raise ValueError(
            "Custom CSV contains duplicate years."
        )

    history = history.sort_values("Year")

    expected_years = list(
        range(
            int(history["Year"].min()),
            int(history["Year"].max()) + 1,
        )
    )

    if history["Year"].tolist() != expected_years:
        raise ValueError(
            "Custom history must contain consecutive annual rows."
        )

    if (
        history[["Movie", "TV Show"]] < 0
    ).any().any():
        raise ValueError(
            "Release counts cannot be negative."
        )

    minimum_rows = n_lags + 6

    if len(history) < minimum_rows:
        raise ValueError(
            f"Custom history needs at least {minimum_rows} yearly rows."
        )

    history["Total"] = (
        history["Movie"]
        + history["TV Show"]
    )

    return history.set_index("Year")[
        SERIES_COLUMNS
    ]


def apply_latest_year_inputs(
    history: pd.DataFrame,
    movie_count: float,
    tv_count: float,
) -> pd.DataFrame:
    """Replace the final historical year's Movie and TV Show counts."""

    updated = history.copy()
    final_year = int(updated.index.max())

    updated.loc[
        final_year,
        "Movie",
    ] = float(movie_count)

    updated.loc[
        final_year,
        "TV Show",
    ] = float(tv_count)

    updated.loc[
        final_year,
        "Total",
    ] = float(movie_count + tv_count)

    return updated


# =============================================================================
# Model fitting and forecasting
# =============================================================================

def fit_selected_algorithm(
    model_information: dict[str, Any],
    history_series: pd.Series,
    n_lags: int,
) -> dict[str, Any]:
    """
    Refit the saved selected algorithm on the user-provided history.

    This makes manual and uploaded historical inputs genuine model inputs.
    """

    model_name = str(
        model_information["model_name"]
    )

    fitted_model = None

    if model_name in {
        "Naive",
        "Drift",
    }:
        return {
            "model_name": model_name,
            "fitted_model": None,
        }

    if model_name == "Holt Damped Trend":
        fitted_model = ExponentialSmoothing(
            history_series.astype(float).values,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        ).fit(
            optimized=True
        )

        return {
            "model_name": model_name,
            "fitted_model": fitted_model,
        }

    saved_model = model_information.get(
        "fitted_model"
    )

    if saved_model is None:
        raise ValueError(
            f"The saved fitted model for '{model_name}' is missing."
        )

    X_train, y_train = build_supervised_dataset(
        history_series,
        n_lags=n_lags,
    )

    fitted_model = clone(saved_model)
    fitted_model.fit(
        X_train,
        y_train,
    )

    return {
        "model_name": model_name,
        "fitted_model": fitted_model,
    }


def naive_forecast(
    history: pd.Series,
    future_years: pd.Index,
) -> pd.Series:
    """Repeat the final historical value."""

    return pd.Series(
        [float(history.iloc[-1])] * len(future_years),
        index=future_years,
        dtype=float,
    )


def drift_forecast(
    history: pd.Series,
    future_years: pd.Index,
) -> pd.Series:
    """Extend the long-term historical slope."""

    values = history.astype(float)

    slope = (
        values.iloc[-1]
        - values.iloc[0]
    ) / max(
        len(values) - 1,
        1,
    )

    return pd.Series(
        [
            max(
                0.0,
                values.iloc[-1]
                + slope * step,
            )
            for step in range(
                1,
                len(future_years) + 1,
            )
        ],
        index=future_years,
        dtype=float,
    )


def recursive_ml_forecast(
    model: Any,
    history: pd.Series,
    future_years: pd.Index,
    n_lags: int,
) -> pd.Series:
    """Generate recursive future predictions from an ML regressor."""

    ordered_history = (
        history
        .astype(float)
        .sort_index()
    )

    history_values = ordered_history.tolist()
    start_year = int(
        ordered_history.index.min()
    )

    predictions: list[float] = []

    for future_year in future_years:
        row = make_feature_vector(
            history=history_values,
            year=int(future_year),
            start_year=start_year,
            n_lags=n_lags,
        )

        feature_frame = (
            pd.DataFrame([row])
            .set_index("year")
        )

        prediction = float(
            model.predict(
                feature_frame
            )[0]
        )

        prediction = max(
            0.0,
            prediction,
        )

        predictions.append(prediction)
        history_values.append(prediction)

    return pd.Series(
        predictions,
        index=future_years,
        dtype=float,
    )


def forecast_refitted_model(
    fitted_bundle: dict[str, Any],
    history: pd.Series,
    future_years: pd.Index,
    n_lags: int,
) -> pd.Series:
    """Forecast using a refitted statistical or ML model."""

    model_name = fitted_bundle["model_name"]
    model = fitted_bundle["fitted_model"]

    if model_name == "Naive":
        return naive_forecast(
            history,
            future_years,
        )

    if model_name == "Drift":
        return drift_forecast(
            history,
            future_years,
        )

    if model_name == "Holt Damped Trend":
        predictions = np.maximum(
            0.0,
            model.forecast(
                len(future_years)
            ),
        )

        return pd.Series(
            predictions,
            index=future_years,
            dtype=float,
        )

    return recursive_ml_forecast(
        model=model,
        history=history,
        future_years=future_years,
        n_lags=n_lags,
    )


def apply_growth_scenario(
    point_forecast: pd.Series,
    annual_adjustment_percent: float,
) -> pd.Series:
    """
    Apply a transparent cumulative annual scenario overlay.

    0% keeps the model forecast unchanged.
    """

    annual_rate = (
        float(annual_adjustment_percent)
        / 100.0
    )

    factors = np.power(
        1.0 + annual_rate,
        np.arange(
            1,
            len(point_forecast) + 1,
        ),
    )

    adjusted_values = np.maximum(
        0.0,
        point_forecast.values * factors,
    )

    return pd.Series(
        adjusted_values,
        index=point_forecast.index,
        dtype=float,
    )


def bootstrap_intervals(
    point_forecast: pd.Series,
    residuals: list[float],
    samples: int,
    random_state: int,
) -> pd.DataFrame:
    """Create approximate 95% uncertainty intervals."""

    rng = np.random.default_rng(
        random_state
    )

    residual_array = np.asarray(
        residuals,
        dtype=float,
    )

    if len(residual_array) == 0:
        residual_array = np.array([0.0])

    simulations = np.zeros(
        (
            samples,
            len(point_forecast),
        )
    )

    for step in range(
        len(point_forecast)
    ):
        sampled_errors = rng.choice(
            residual_array,
            size=samples,
            replace=True,
        )

        simulations[:, step] = (
            point_forecast.iloc[step]
            + sampled_errors
            * np.sqrt(step + 1)
        )

    simulations = np.maximum(
        simulations,
        0.0,
    )

    return pd.DataFrame(
        {
            "Lower": np.quantile(
                simulations,
                0.025,
                axis=0,
            ),
            "Forecast": point_forecast.values,
            "Upper": np.quantile(
                simulations,
                0.975,
                axis=0,
            ),
        },
        index=point_forecast.index,
    )


def generate_forecast(
    assets: ForecastAssets,
    history: pd.DataFrame,
    horizon: int,
    interval_samples: int,
    movie_growth_adjustment: float,
    tv_growth_adjustment: float,
) -> pd.DataFrame:
    """Refit selected models and generate a scenario forecast."""

    last_year = int(
        history.index.max()
    )

    future_years = pd.Index(
        range(
            last_year + 1,
            last_year + horizon + 1,
        ),
        name="Year",
    )

    last_total = max(
        float(history["Total"].iloc[-1]),
        1.0,
    )

    movie_weight = float(
        history["Movie"].iloc[-1]
        / last_total
    )

    tv_weight = float(
        history["TV Show"].iloc[-1]
        / last_total
    )

    total_adjustment = (
        movie_growth_adjustment
        * movie_weight
        + tv_growth_adjustment
        * tv_weight
    )

    adjustments = {
        "Movie": movie_growth_adjustment,
        "TV Show": tv_growth_adjustment,
        "Total": total_adjustment,
    }

    point_forecasts: dict[str, pd.Series] = {}
    intervals: dict[str, pd.DataFrame] = {}

    for position, series_name in enumerate(
        SERIES_COLUMNS
    ):
        refitted_bundle = fit_selected_algorithm(
            model_information=assets.selected_models[
                series_name
            ],
            history_series=history[
                series_name
            ],
            n_lags=assets.n_lags,
        )

        raw_forecast = forecast_refitted_model(
            fitted_bundle=refitted_bundle,
            history=history[series_name],
            future_years=future_years,
            n_lags=assets.n_lags,
        )

        point_forecasts[series_name] = (
            apply_growth_scenario(
                point_forecast=raw_forecast,
                annual_adjustment_percent=(
                    adjustments[series_name]
                ),
            )
        )

        residuals = assets.evaluation_summary.get(
            series_name,
            {},
        ).get(
            "holdout_residuals",
            [],
        )

        intervals[series_name] = bootstrap_intervals(
            point_forecast=point_forecasts[
                series_name
            ],
            residuals=residuals,
            samples=interval_samples,
            random_state=42 + position,
        )

    table = pd.DataFrame(
        index=future_years
    )

    table["Movie Forecast"] = (
        point_forecasts["Movie"]
    )
    table["Movie Lower 95%"] = (
        intervals["Movie"]["Lower"]
    )
    table["Movie Upper 95%"] = (
        intervals["Movie"]["Upper"]
    )

    table["TV Show Forecast"] = (
        point_forecasts["TV Show"]
    )
    table["TV Show Lower 95%"] = (
        intervals["TV Show"]["Lower"]
    )
    table["TV Show Upper 95%"] = (
        intervals["TV Show"]["Upper"]
    )

    table["Reconciled Total Forecast"] = (
        table["Movie Forecast"]
        + table["TV Show Forecast"]
    )

    table["Independent Total Forecast"] = (
        point_forecasts["Total"]
    )
    table["Total Lower 95%"] = (
        intervals["Total"]["Lower"]
    )
    table["Total Upper 95%"] = (
        intervals["Total"]["Upper"]
    )

    table["Forecast Movie Share (%)"] = np.where(
        table["Reconciled Total Forecast"] > 0,
        (
            table["Movie Forecast"]
            / table["Reconciled Total Forecast"]
            * 100
        ),
        np.nan,
    )

    table["Forecast TV Show Share (%)"] = np.where(
        table["Reconciled Total Forecast"] > 0,
        (
            table["TV Show Forecast"]
            / table["Reconciled Total Forecast"]
            * 100
        ),
        np.nan,
    )

    return table


# =============================================================================
# Display helpers
# =============================================================================

def e(value: Any) -> str:
    """Escape HTML output."""

    return html.escape(
        str(value),
        quote=True,
    )


def calculate_insights(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
) -> dict[str, float | str]:
    """Calculate executive forecast insights."""

    last_total = float(
        history["Total"].iloc[-1]
    )

    final_total = float(
        forecast[
            "Reconciled Total Forecast"
        ].iloc[-1]
    )

    total_change = (
        (
            final_total
            - last_total
        )
        / max(last_total, 1.0)
        * 100
    )

    cagr = (
        (
            final_total
            / max(last_total, 1.0)
        )
        ** (
            1 / max(len(forecast), 1)
        )
        - 1
    ) * 100

    if total_change > 5:
        direction = "Growth"
    elif total_change < -5:
        direction = "Decline"
    else:
        direction = "Stable"

    return {
        "direction": direction,
        "last_total": last_total,
        "final_total": final_total,
        "total_change": total_change,
        "cagr": cagr,
        "movie_share": float(
            forecast[
                "Forecast Movie Share (%)"
            ].mean()
        ),
        "tv_share": float(
            forecast[
                "Forecast TV Show Share (%)"
            ].mean()
        ),
    }


def selected_model_name(
    assets: ForecastAssets,
    series_name: str,
) -> str:
    """Get the selected model name for a series."""

    return str(
        assets.selected_models[
            series_name
        ]["model_name"]
    )


# =============================================================================
# Main app
# =============================================================================

def main() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">
                Interactive Time-Series Forecasting Platform
            </div>
            <h1 class="hero-title">{e(APP_TITLE)}</h1>
            <p class="hero-subtitle">
                Enter or upload annual Movie and TV Show release counts,
                adjust future growth scenarios, and generate live forecasts
                with uncertainty intervals.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        with st.spinner(
            "Loading forecasting engine..."
        ):
            assets = load_forecast_assets(
                str(MODEL_PATH)
            )
    except Exception as exc:
        st.error(
            "The forecasting model could not be loaded."
        )
        st.code(str(exc))
        st.markdown(
            """
            Keep `netflix_trend_forecasting_model.joblib`
            in the same folder as `app.py`.
            """
        )
        st.stop()

    template = (
        assets.historical_counts
        .reset_index()
        .rename(
            columns={
                assets.historical_counts.index.name
                or "index": "Year"
            }
        )
    )

    if "Year" not in template.columns:
        template = template.rename(
            columns={
                template.columns[0]: "Year"
            }
        )

    with st.sidebar:
        st.markdown("## Forecast Inputs")

        st.markdown(
            '<span class="status-ok">● Forecast engine ready</span>',
            unsafe_allow_html=True,
        )

        st.caption(
            f"Model file: `{MODEL_PATH.name}`"
        )

        st.divider()

        history_source = st.radio(
            "Historical data source",
            options=[
                "Use trained historical data",
                "Upload custom annual CSV",
            ],
        )

        custom_file = None

        if history_source == "Upload custom annual CSV":
            custom_file = st.file_uploader(
                "Upload annual history",
                type=["csv"],
                help=(
                    "Required columns: Year, Movie, TV Show"
                ),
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

        forecast_horizon = st.slider(
            "Forecast horizon",
            min_value=1,
            max_value=10,
            value=min(
                max(
                    assets.default_horizon,
                    1,
                ),
                10,
            ),
            step=1,
        )

        interval_samples = st.select_slider(
            "Interval simulation quality",
            options=[
                250,
                500,
                1000,
                2000,
            ],
            value=500,
        )

    history = assets.historical_counts.copy()
    input_label = "Trained historical data"

    if (
        history_source
        == "Upload custom annual CSV"
        and custom_file is not None
    ):
        try:
            uploaded_history = pd.read_csv(
                custom_file
            )

            history = validate_history_frame(
                raw_history=uploaded_history,
                n_lags=assets.n_lags,
            )

            input_label = "Custom uploaded history"
            st.success(
                "Custom annual history loaded successfully."
            )
        except Exception as exc:
            st.error(
                f"Custom history could not be used: {exc}"
            )
            st.info(
                "The app is using the trained historical data instead."
            )

    latest_year = int(
        history.index.max()
    )

    default_movie = int(
        round(
            history.loc[
                latest_year,
                "Movie",
            ]
        )
    )

    default_tv = int(
        round(
            history.loc[
                latest_year,
                "TV Show",
            ]
        )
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
            '<div class="section-heading">Manual forecast inputs</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="input-card">
                <div class="card-label">Active data source</div>
                <div class="card-title">{e(input_label)}</div>
                <div class="card-text">
                    Historical period: {history.index.min()}–{history.index.max()}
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
                use_latest_override = st.checkbox(
                    "Edit latest complete-year counts",
                    value=True,
                    help=(
                        "These values become genuine inputs when "
                        "the selected forecasting algorithms are refitted."
                    ),
                )

                latest_movie_count = st.number_input(
                    f"Movie releases in {latest_year}",
                    min_value=0,
                    max_value=100000,
                    value=default_movie,
                    step=1,
                    disabled=not use_latest_override,
                )

                latest_tv_count = st.number_input(
                    f"TV Show releases in {latest_year}",
                    min_value=0,
                    max_value=100000,
                    value=default_tv,
                    step=1,
                    disabled=not use_latest_override,
                )

            with right:
                movie_growth_adjustment = st.slider(
                    "Movie annual scenario adjustment",
                    min_value=-20.0,
                    max_value=20.0,
                    value=0.0,
                    step=0.5,
                    format="%.1f%%",
                    help=(
                        "Applied cumulatively after the statistical "
                        "or ML model forecast."
                    ),
                )

                tv_growth_adjustment = st.slider(
                    "TV Show annual scenario adjustment",
                    min_value=-20.0,
                    max_value=20.0,
                    value=0.0,
                    step=0.5,
                    format="%.1f%%",
                )

            submitted = st.form_submit_button(
                "Generate interactive forecast",
                type="primary",
                use_container_width=True,
            )

        if use_latest_override:
            scenario_history = apply_latest_year_inputs(
                history=history,
                movie_count=float(
                    latest_movie_count
                ),
                tv_count=float(
                    latest_tv_count
                ),
            )
        else:
            scenario_history = history.copy()

        if submitted or (
            "forecast_result" not in st.session_state
        ):
            try:
                with st.spinner(
                    "Refitting selected models and forecasting..."
                ):
                    result = generate_forecast(
                        assets=assets,
                        history=scenario_history,
                        horizon=forecast_horizon,
                        interval_samples=interval_samples,
                        movie_growth_adjustment=(
                            movie_growth_adjustment
                        ),
                        tv_growth_adjustment=(
                            tv_growth_adjustment
                        ),
                    )

                st.session_state[
                    "forecast_result"
                ] = result

                st.session_state[
                    "forecast_history"
                ] = scenario_history

                st.session_state[
                    "forecast_inputs"
                ] = {
                    "movie_adjustment": (
                        movie_growth_adjustment
                    ),
                    "tv_adjustment": (
                        tv_growth_adjustment
                    ),
                    "data_source": input_label,
                }

                st.success(
                    "Interactive forecast generated successfully."
                )
            except Exception as exc:
                st.error(
                    f"Forecast could not be generated: {exc}"
                )

        st.markdown("#### Active historical input")

        st.dataframe(
            scenario_history.tail(12),
            use_container_width=True,
        )

    forecast = st.session_state.get(
        "forecast_result"
    )

    active_history = st.session_state.get(
        "forecast_history",
        history,
    )

    active_inputs = st.session_state.get(
        "forecast_inputs",
        {
            "movie_adjustment": 0.0,
            "tv_adjustment": 0.0,
            "data_source": input_label,
        },
    )

    with dashboard_tab:
        if not isinstance(
            forecast,
            pd.DataFrame,
        ):
            st.info(
                "Open Input Features and generate a forecast first."
            )
        else:
            insights = calculate_insights(
                history=active_history,
                forecast=forecast,
            )

            st.markdown(
                '<div class="section-heading">Executive forecast summary</div>',
                unsafe_allow_html=True,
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
                    f"{insights['total_change']:.1f}% "
                    "vs latest history"
                ),
            )

            metric_3.metric(
                "Forecast CAGR",
                f"{insights['cagr']:.2f}%",
            )

            metric_4.metric(
                "Future period",
                (
                    f"{forecast.index.min()}–"
                    f"{forecast.index.max()}"
                ),
            )

            st.caption(
                "Active inputs: "
                f"{active_inputs['data_source']} · "
                f"Movie adjustment {active_inputs['movie_adjustment']:+.1f}% · "
                f"TV adjustment {active_inputs['tv_adjustment']:+.1f}%"
            )

            st.markdown(
                '<div class="section-heading">Historical and forecast trend</div>',
                unsafe_allow_html=True,
            )

            historical_chart = pd.DataFrame(
                {
                    "Historical Total": (
                        active_history["Total"]
                    )
                }
            )

            future_chart = forecast[
                [
                    "Independent Total Forecast",
                    "Reconciled Total Forecast",
                ]
            ]

            st.line_chart(
                pd.concat(
                    [
                        historical_chart,
                        future_chart,
                    ],
                    axis=1,
                ),
                use_container_width=True,
            )

            chart_left, chart_right = st.columns(2)

            with chart_left:
                st.markdown("#### Movie forecast")

                movie_chart = pd.concat(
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
                )

                st.line_chart(
                    movie_chart,
                    use_container_width=True,
                )

            with chart_right:
                st.markdown("#### TV Show forecast")

                tv_chart = pd.concat(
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
                )

                st.line_chart(
                    tv_chart,
                    use_container_width=True,
                )

            st.markdown("#### Future content mix")

            st.line_chart(
                forecast[
                    [
                        "Forecast Movie Share (%)",
                        "Forecast TV Show Share (%)",
                    ]
                ],
                use_container_width=True,
            )

            st.markdown("#### Detailed forecast")

            st.dataframe(
                forecast.round(2),
                use_container_width=True,
            )

            export_frame = (
                forecast
                .reset_index()
                .round(4)
            )

            st.download_button(
                "Download interactive forecast CSV",
                data=export_frame.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=(
                    "netflix_interactive_trend_forecast.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

    with evaluation_tab:
        st.markdown(
            '<div class="section-heading">Holdout model evaluation</div>',
            unsafe_allow_html=True,
        )

        rows: list[dict[str, Any]] = []

        for series_name in SERIES_COLUMNS:
            evaluation = assets.evaluation_summary.get(
                series_name,
                {},
            )

            for metric_row in evaluation.get(
                "holdout_metrics",
                [],
            ):
                rows.append(
                    {
                        "Series": series_name,
                        **metric_row,
                    }
                )

        if rows:
            evaluation_table = pd.DataFrame(
                rows
            )

            preferred = [
                "Series",
                "Model",
                "MAE",
                "RMSE",
                "MAPE (%)",
                "SMAPE (%)",
                "R2",
            ]

            st.dataframe(
                evaluation_table[
                    [
                        column
                        for column in preferred
                        if column in evaluation_table.columns
                    ]
                ].round(3),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "No evaluation metrics were stored in the model bundle."
            )

        st.info(
            "Lower MAE and RMSE indicate better forecasts. "
            "Evaluation used future-like holdout years."
        )

    with details_tab:
        st.markdown(
            '<div class="section-heading">Model architecture</div>',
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
                        <div class="card-label">{e(series_name)}</div>
                        <div class="card-title">
                            {e(selected_model_name(assets, series_name))}
                        </div>
                        <div class="model-badge">Selected Best Model</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        metadata = pd.DataFrame(
            [
                {
                    "Property": "Project",
                    "Value": assets.project_name,
                },
                {
                    "Property": "Forecast frequency",
                    "Value": "Annual",
                },
                {
                    "Property": "Original history start",
                    "Value": int(
                        assets.historical_counts.index.min()
                    ),
                },
                {
                    "Property": "Original last complete year",
                    "Value": assets.last_complete_year,
                },
                {
                    "Property": "Lag years",
                    "Value": assets.n_lags,
                },
                {
                    "Property": "Model file",
                    "Value": MODEL_PATH.name,
                },
            ]
        )

        st.dataframe(
            metadata,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <div class="card-label">Input behaviour</div>
                <div class="card-text">
                    Custom CSV data and manually edited latest-year counts
                    are used to refit the selected forecasting algorithm.
                    Growth sliders are transparent scenario overlays applied
                    cumulatively to the model forecasts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for limitation in assets.limitations:
            st.warning(limitation)

    st.markdown(
        """
        <div class="footer">
            Netflix Trend Forecasting Intelligence · Interactive inputs,
            custom scenarios, time-series models and uncertainty analysis
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()