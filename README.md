Netflix Trend Forecasting Intelligence

A complete machine learning and time-series forecasting project that analyses historical Netflix content-release patterns and predicts future Movie, TV Show, and Total release trends.

The project includes:

A complete Google Colab forecasting notebook

Multiple statistical and machine-learning models

Time-series cross-validation

Automatic best-model selection

Future forecasts with approximate prediction intervals

An interactive Streamlit dashboard

Custom historical CSV input

Manual scenario controls

Downloadable forecast reports

Saved forecasting model bundle

Live Project

GitHub Repository:https://github.com/Zafar488/Netflix-Content-Intelligence

Add your Streamlit deployment link here after deployment.

Project Objective

The objective of this project is to forecast future Netflix content-release trends using historical release-year data.

The system models three annual time series:

Movie releases

TV Show releases

Total Netflix releases

The application allows users to analyse historical patterns, compare forecasting models, modify the latest historical values, upload custom annual data, apply scenario adjustments, and generate dynamic future forecasts.

Key Features

Historical Trend Analysis

Annual Movie release counts

Annual TV Show release counts

Total annual content releases

Year-over-year growth analysis

Three-year rolling averages

Movie and TV Show content-share analysis

Time-Based Feature Engineering

The machine-learning models use historical features such as:

Previous five annual release counts

Three-year rolling mean

Five-year rolling mean

Rolling standard deviation

One-year momentum

Three-year momentum

Recent annual growth rate

Linear time index

Forecasting Models

The project compares the following models:

Naive Forecast

Drift Forecast

Holt Damped Trend

Linear Regression

Random Forest Regressor

Gradient Boosting Regressor

Model Evaluation

Models are evaluated using:

Mean Absolute Error

Root Mean Squared Error

Mean Absolute Percentage Error

Symmetric Mean Absolute Percentage Error

R-squared score

The final model for each series is selected using future-like holdout performance.

Interactive Streamlit Inputs

The Streamlit application supports:

Custom annual CSV upload

Manual Movie count input

Manual TV Show count input

Latest complete-year value adjustment

Forecast horizon selection from 1 to 10 years

Movie growth scenario adjustment

TV Show growth scenario adjustment

Approximate 95% prediction intervals

Downloadable forecast CSV files

Selected Models

After holdout evaluation, Holt Damped Trend was selected as the best-performing model for:

Movies

TV Shows

Total releases

The model was selected based on the lowest holdout forecasting errors.

The selected model can be different when the project is retrained using updated or custom data.

Project Structure

Netflix_Trend_Forecasting_Model/
│
├── app.py
├── requirements.txt
├── README.md
├── Netflix_Trend_Forecasting_Model.ipynb
├── netflix_trend_forecasting_model.joblib
├── .gitignore
│
├── data/
│   └── netflix_titles.csv
│
└── reports/
    ├── historical_annual_release_counts.csv
    ├── forecast_model_comparison.csv
    ├── best_forecasting_models.csv
    ├── netflix_future_trend_forecast.csv
    ├── future_trend_insights.csv
    └── forecast_model_card.json

Dataset

The project uses Netflix catalogue metadata containing:

Show ID

Content type

Title

Director

Country

Date added

Release year

Audience rating

Duration

Genre

For trend forecasting, the primary fields are:

release_year

type

The annual forecasting series is created by counting Movies and TV Shows for each release year.

Forecasting Methodology

Data Preparation

Load the Netflix dataset

Validate required columns

Remove duplicate records

Convert release years to numeric values

Count Movies and TV Shows by year

Create a Total release series

Remove sparse early years

Exclude the latest potentially incomplete year

Time-Series Validation

The last five complete years are reserved as an untouched holdout period.

The training process uses TimeSeriesSplit, ensuring:

Training always occurs on past data

Validation occurs on later data

Future values never leak into earlier training periods

Hyperparameter Tuning

Random Forest and Gradient Boosting models are tuned using RandomizedSearchCV.

The main optimisation metric is negative Mean Absolute Error.

Future Forecasting

The best-performing model is refitted using the complete historical dataset and used to generate future predictions.

Machine-learning models use recursive forecasting, meaning each predicted year becomes part of the input for the following year.

Prediction Intervals

The application generates approximate 95% prediction intervals using bootstrap sampling of holdout residuals.

These intervals represent estimated forecast uncertainty.

They are not guaranteed statistical confidence bounds.

Installation

1. Clone the Repository

git clone https://github.com/Zafar488/Netflix-Content-Intelligence.git
cd Netflix-Content-Intelligence

2. Create a Virtual Environment

python -m venv .venv

3. Activate the Virtual Environment

Windows PowerShell

.\.venv\Scripts\Activate.ps1

Windows Command Prompt

.venv\Scripts\activate

macOS or Linux

source .venv/bin/activate

4. Install Dependencies

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Run the Streamlit Application

python -m streamlit run app.py

The application will usually open at:

http://localhost:8501

Required Streamlit Files

The following files must remain in the same project folder:

app.py
requirements.txt
netflix_trend_forecasting_model.joblib

The default model path is:

netflix_trend_forecasting_model.joblib

A custom model path can be provided through the environment variable:

NETFLIX_TREND_MODEL_PATH

Windows PowerShell Example

$env:NETFLIX_TREND_MODEL_PATH="G:\Internship\Netflix_Trend_Forecasting_Model\netflix_trend_forecasting_model.joblib"
python -m streamlit run app.py

Custom CSV Input

The Streamlit application accepts custom annual historical data.

The CSV file must contain:

Year,Movie,TV Show
2010,120,30
2011,145,35
2012,160,42

Custom CSV Requirements

Year, Movie, and TV Show columns are required

Years must be consecutive

Years cannot be duplicated

Release counts cannot be negative

At least eleven annual records are recommended

Total releases are calculated automatically

Generated Output Files

The notebook generates:

historical_annual_release_counts.csv
forecast_model_comparison.csv
best_forecasting_models.csv
netflix_future_trend_forecast.csv
future_trend_insights.csv
netflix_trend_forecasting_model.joblib
forecast_model_card.json
Netflix_Trend_Forecasting_Model.zip

Streamlit Dashboard Sections

Input Features

Historical data-source selection

Custom CSV upload

Latest-year Movie count

Latest-year TV Show count

Movie annual growth scenario

TV Show annual growth scenario

Forecast-horizon selection

Forecast Dashboard

Overall forecast direction

Final forecast total

Forecast CAGR

Historical and future trends

Movie forecast

TV Show forecast

Future content mix

Detailed forecast table

CSV download

Model Evaluation

Model comparison

Holdout MAE

Holdout RMSE

MAPE

SMAPE

R-squared

Model Details

Selected model for each series

Forecast configuration

Model metadata

Project limitations

Technologies Used

Python

Pandas

NumPy

Scikit-learn

Statsmodels

Matplotlib

Joblib

Streamlit

Google Colab

Git and GitHub

Limitations

The dataset represents titles included in the provided Netflix catalogue.

It does not represent Netflix's complete internal production data.

The latest dataset year may be incomplete and is excluded by default.

Forecast performance depends on the historical period and catalogue quality.

Scenario-growth controls are user-defined assumptions.

Prediction intervals are approximate bootstrap intervals.

The forecasts are educational estimates and not official Netflix business projections.

Future Improvements

Possible future enhancements include:

Updated Netflix data through 2025 or 2026

Monthly and quarterly forecasting

Genre-level trend forecasting

Country-level forecasting

Seasonal ARIMA models

Prophet forecasting

XGBoost and LightGBM models

Model monitoring

Automated data refresh

Cloud database integration

REST API deployment

Docker containerisation

Internship Task

Task 5 — Netflix Trend Forecasting Model

This project was developed as part of a practical Machine Learning internship task focused on:

Time-series forecasting

Predictive analytics

Model evaluation

Trend analysis

Future insights

Streamlit deployment

Author

Zafar Ullah

Machine Learning and Artificial Intelligence Developer

Disclaimer

This project is developed for educational and portfolio purposes.

Netflix is a trademark of Netflix, Inc. This project is not affiliated with, endorsed by, or sponsored by Netflix.

The generated forecasts should not be treated as official Netflix release plans, investment advice, or business projections.