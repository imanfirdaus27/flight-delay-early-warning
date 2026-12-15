"""
flight_model.py
===============
Shared data preparation and modelling code for the
"Flight Departure Delay Early-Warning" project
(MAXD 5213 Special Topics in Applied Data Science - Individual Project).

The same functions are used by:
  * analysis.py      -> offline analysis, model comparison, Power BI exports
  * streamlit_app.py -> the deployed web application

Data: nycflights13 (all 336,776 domestic departures from New York City
airports JFK, LGA and EWR in 2013, with hourly weather at each airport).
Source: U.S. Bureau of Transportation Statistics and NOAA, packaged as the
`nycflights13` Python library.

Author: Muhammad Iman Firdaus bin Md Rostan (M152510008)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

DELAY_THRESHOLD_MIN = 15          # industry on-time standard: late if >= 15 min
RANDOM_STATE = 42

CATEGORICAL = ["carrier", "origin", "dest"]
NUMERIC = [
    "month", "day_of_week", "sched_hour", "distance",
    "flights_same_hour",            # congestion: scheduled departures at that airport-hour
    "temp", "humid", "wind_speed", "precip", "visib", "pressure",
]
FEATURES = CATEGORICAL + NUMERIC

FEATURE_LABELS = {
    "carrier": "Airline (carrier)",
    "origin": "Origin airport",
    "dest": "Destination airport",
    "month": "Month",
    "day_of_week": "Day of week",
    "sched_hour": "Scheduled departure hour",
    "distance": "Distance (miles)",
    "flights_same_hour": "Departures in same hour (congestion)",
    "temp": "Temperature (F)",
    "humid": "Humidity (%)",
    "wind_speed": "Wind speed (mph)",
    "precip": "Precipitation (inches)",
    "visib": "Visibility (miles)",
    "pressure": "Air pressure (mb)",
}


def load_raw():
    """Load the flights, weather and airlines tables shipped with the nycflights13 package.

    The CSV files are read directly from the package folder (instead of
    `import nycflights13`), because the package's own loader needs
    `pkg_resources`, which newer Python versions no longer include.
    """
    import importlib.util
    import os
    pkg_dir = list(importlib.util.find_spec("nycflights13").submodule_search_locations)[0]
    data = os.path.join(pkg_dir, "data")
    flights = pd.read_csv(os.path.join(data, "flights.csv.zip"))
    weather = pd.read_csv(os.path.join(data, "weather.csv"))
    airlines = pd.read_csv(os.path.join(data, "airlines.csv"))
    return flights, weather, airlines


def build_dataset(flights: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Join flights with weather and create the modelling features and target.

    Only information that is known BEFORE departure is used (schedule, route,
    airline, weather at the scheduled hour), so the model can give an early
    warning. Actual departure/arrival times are never used as inputs.
    """
    df = flights.copy()

    # Cancelled flights have no departure delay -> removed (see Model Card caveats)
    df = df[df["dep_delay"].notna()].copy()

    # Target: 1 = departure delayed by 15 minutes or more
    df["delayed"] = (df["dep_delay"] >= DELAY_THRESHOLD_MIN).astype(int)

    # Calendar / schedule features
    date = pd.to_datetime(df[["year", "month", "day"]])
    df["day_of_week"] = date.dt.dayofweek                 # 0 = Monday
    df["sched_hour"] = df["sched_dep_time"] // 100

    # Congestion: how many departures are scheduled at the same airport in that hour
    slot = flights.assign(sched_hour=flights["sched_dep_time"] // 100)
    counts = (slot.groupby(["origin", "year", "month", "day", "sched_hour"])
                  .size().rename("flights_same_hour").reset_index())
    df = df.merge(counts, on=["origin", "year", "month", "day", "sched_hour"], how="left")

    # Hourly weather at the origin airport for the scheduled hour
    w = weather[["origin", "year", "month", "day", "hour",
                 "temp", "humid", "wind_speed", "precip", "visib", "pressure"]]
    w = w.groupby(["origin", "year", "month", "day", "hour"], as_index=False).mean()
    df = df.merge(w, left_on=["origin", "year", "month", "day", "sched_hour"],
                  right_on=["origin", "year", "month", "day", "hour"],
                  how="left", suffixes=("", "_w"))

    # Keep the 30 busiest destinations, group the rest as "Other"
    top_dest = df["dest"].value_counts().index[:30]
    df["dest"] = np.where(df["dest"].isin(top_dest), df["dest"], "Other")

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def make_model() -> HistGradientBoostingClassifier:
    """The final (deployed) model: Histogram-based Gradient Boosting trees."""
    return HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        categorical_features="from_dtype",   # native handling of carrier/origin/dest
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )


def risk_band(p: float, threshold: float) -> str:
    """Translate a probability into an operational risk band."""
    if p >= max(threshold + 0.20, 0.6):
        return "High"
    if p >= threshold:
        return "Medium"
    return "Low"
