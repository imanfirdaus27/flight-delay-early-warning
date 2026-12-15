"""
Flight Departure Delay Early-Warning  -  Streamlit web application
==================================================================
MAXD 5213 Special Topics in Applied Data Science - Individual Project
Author: Muhammad Iman Firdaus bin Md Rostan (M152510008)

What the app does
-----------------
* Predicts the probability that a flight departs 15+ minutes late, using only
  information known before departure (schedule, airline, route, weather).
* Daily Risk Board: scores every flight of a chosen day and airport and
  compares the prediction with what really happened.
* Shows model performance and a simplified Model Card (Mitchell et al., 2019).

The model is trained when the app starts (cached), from the public
nycflights13 dataset, so no model file needs to be stored in the repository.
"""

import datetime as dt

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

import flight_model as fm

st.set_page_config(page_title="Flight Delay Early-Warning", page_icon="✈️", layout="wide")


# --------------------------------------------------------------------------- data + model
@st.cache_resource(show_spinner="Loading 336,776 flights and training the model (about 20 seconds)...")
def load_and_train():
    flights, weather, airlines = fm.load_raw()
    df = fm.build_dataset(flights, weather)
    X, y = df[fm.FEATURES], df["delayed"]
    # Same split as analysis.py so the numbers match the slides
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=fm.RANDOM_STATE)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=fm.RANDOM_STATE)
    model = fm.make_model().fit(X_tr, y_tr)

    # Decision threshold that maximises F1 on the validation set
    p, r, t = precision_recall_curve(y_val, model.predict_proba(X_val)[:, 1])
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    threshold = float(t[int(np.nanargmax(f1[:-1]))])

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    metrics = {
        "ROC-AUC": roc_auc_score(y_test, proba),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1-score": f1_score(y_test, pred),
    }
    roc = pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}).iloc[::max(1, len(fpr) // 300)]
    names = dict(zip(airlines["carrier"], airlines["name"]))
    return df, model, threshold, metrics, roc, names, len(X_tr), len(X_test)


df, model, THRESHOLD, METRICS, ROC, CARRIER_NAMES, N_TRAIN, N_TEST = load_and_train()
CARRIERS = sorted(df["carrier"].cat.categories, key=lambda c: CARRIER_NAMES.get(c, c))
DESTS = sorted(df["dest"].cat.categories)
ORIGIN_NAMES = {"EWR": "EWR - Newark Liberty", "JFK": "JFK - John F. Kennedy", "LGA": "LGA - LaGuardia"}
BAND_COLOUR = {"Low": "green", "Medium": "orange", "High": "red"}


def make_row(carrier, origin, dest, date, hour, distance, congestion, w):
    return pd.DataFrame([{
        "carrier": carrier, "origin": origin, "dest": dest,
        "month": date.month, "day_of_week": date.weekday(), "sched_hour": hour,
        "distance": distance, "flights_same_hour": congestion, **w,
    }])


def prepare(X):
    X = X[fm.FEATURES].copy()
    for c in fm.CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=df[c].cat.categories)
    return X


def predict(X):
    return model.predict_proba(prepare(X))[:, 1]


# --------------------------------------------------------------------------- header
st.title("✈️ Flight Departure Delay Early-Warning")
st.caption("Predicts the chance that a flight departs **15 minutes or more late**, using only "
           "information known before departure. Data: all 2013 departures from New York City "
           "(JFK, LGA, EWR) with hourly weather (nycflights13).")

with st.sidebar:
    st.header("About this app")
    st.markdown(
        "**Business question:** Which departures are likely to be delayed, early enough for "
        "operations teams to act (crew, gates, passenger messages)?\n\n"
        f"**Model:** Gradient Boosting (HistGB), trained on {N_TRAIN:,} flights.\n\n"
        f"**Test ROC-AUC:** {METRICS['ROC-AUC']:.3f} on {N_TEST:,} unseen flights.\n\n"
        f"**Alert threshold:** {THRESHOLD:.2f} (chosen to maximise F1).")
    st.divider()
    st.markdown("Muhammad Iman Firdaus bin Md Rostan  \nM152510008 · MAXD 5213 · UTeM")

tab_pred, tab_board, tab_perf, tab_card = st.tabs(
    ["🔮 Predict a flight", "📋 Daily risk board", "📊 Model performance", "🗂️ Model card"])

# --------------------------------------------------------------------------- tab 1: single prediction
with tab_pred:
    st.subheader("Check the delay risk of one flight")
    c1, c2, c3 = st.columns(3)
    with c1:
        carrier = st.selectbox("Airline", CARRIERS, index=CARRIERS.index("UA") if "UA" in CARRIERS else 0,
                               format_func=lambda c: f"{CARRIER_NAMES.get(c, c)} ({c})")
        origin = st.selectbox("Origin airport", ["EWR", "JFK", "LGA"], format_func=ORIGIN_NAMES.get)
        dest = st.selectbox("Destination", DESTS, index=DESTS.index("ORD") if "ORD" in DESTS else 0)
    with c2:
        date = st.date_input("Flight date", dt.date(2013, 7, 12),
                             help="Only the month and the day of the week are used by the model.")
        hour = st.slider("Scheduled departure hour", 5, 23, 17)
        route = df[(df["origin"] == origin) & (df["dest"] == dest)]
        default_dist = int(route["distance"].median()) if len(route) else 1000
        distance = st.number_input("Distance (miles)", 50, 5000, default_dist, step=10)
    with c3:
        slot = df[(df["origin"] == origin) & (df["sched_hour"] == hour)]["flights_same_hour"]
        congestion = st.slider("Departures scheduled in that hour at the airport", 1, 70,
                               int(slot.median()) if len(slot) else 20,
                               help="A measure of airport congestion.")
        preset = st.radio("Weather at departure", ["Clear", "Rain", "Thunderstorm / low visibility", "Custom"],
                          horizontal=True)

    presets = {
        "Clear": dict(temp=75.0, humid=50.0, wind_speed=8.0, precip=0.0, visib=10.0, pressure=1017.0),
        "Rain": dict(temp=65.0, humid=90.0, wind_speed=14.0, precip=0.10, visib=4.0, pressure=1008.0),
        "Thunderstorm / low visibility": dict(temp=80.0, humid=97.0, wind_speed=22.0, precip=0.40,
                                              visib=1.0, pressure=1003.0),
    }
    w = presets.get(preset, presets["Clear"]).copy()
    if preset == "Custom":
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        w["temp"] = k1.number_input("Temp (°F)", -10.0, 105.0, 70.0)
        w["humid"] = k2.number_input("Humidity (%)", 10.0, 100.0, 60.0)
        w["wind_speed"] = k3.number_input("Wind (mph)", 0.0, 45.0, 10.0)
        w["precip"] = k4.number_input("Rain (inch/h)", 0.0, 1.2, 0.0, step=0.01)
        w["visib"] = k5.number_input("Visibility (mi)", 0.0, 10.0, 10.0)
        w["pressure"] = k6.number_input("Pressure (mb)", 980.0, 1045.0, 1015.0)

    row = make_row(carrier, origin, dest, date, hour, distance, congestion, w)
    p = float(predict(row)[0])
    band = fm.risk_band(p, THRESHOLD)

    st.divider()
    m1, m2, m3 = st.columns([1, 1, 2])
    m1.metric("Probability of a 15+ min delay", f"{p:.0%}")
    m2.markdown(f"**Risk band**  \n### :{BAND_COLOUR[band]}[{band}]")
    with m3:
        st.progress(min(p, 1.0))
        if band == "High":
            st.error("High risk: plan a spare crew or aircraft, review the gate plan and warn "
                     "passengers early.")
        elif band == "Medium":
            st.warning("Medium risk: monitor this flight and prepare a recovery plan.")
        else:
            st.success("Low risk: no action needed.")
        st.caption(f"Base delay rate in the data: {df['delayed'].mean():.0%}. "
                   f"Alert threshold: {THRESHOLD:.2f}.")

    # What-if: same flight at every departure hour
    hours = list(range(5, 24))
    what_if = pd.concat([make_row(carrier, origin, dest, date, h, distance, congestion, w) for h in hours])
    curve = pd.DataFrame({"Scheduled hour": hours, "Probability of delay": predict(what_if)})
    st.markdown("**What-if:** the same flight scheduled at a different hour")
    base = alt.Chart(curve).encode(x=alt.X("Scheduled hour:O"),
                                   y=alt.Y("Probability of delay:Q", axis=alt.Axis(format="%")))
    line = base.mark_line(point=True, color="#1F4E79")
    rule = alt.Chart(pd.DataFrame({"t": [THRESHOLD]})).mark_rule(strokeDash=[5, 4], color="#E8833A").encode(y="t:Q")
    st.altair_chart(line + rule, width="stretch")

# --------------------------------------------------------------------------- tab 2: daily risk board
with tab_board:
    st.subheader("Daily risk board: score every departure of a day")
    b1, b2, b3 = st.columns([1, 1, 2])
    day = b1.date_input("Day (2013)", dt.date(2013, 12, 17), min_value=dt.date(2013, 1, 1),
                        max_value=dt.date(2013, 12, 31))
    airport = b2.selectbox("Airport", ["EWR", "JFK", "LGA"], format_func=ORIGIN_NAMES.get, key="board_airport")
    sel = df[(df["year"] == day.year) & (df["month"] == day.month) & (df["day"] == day.day)
             & (df["origin"] == airport)].copy()
    if sel.empty:
        st.info("No flights for that day.")
    else:
        sel["Probability"] = predict(sel)
        sel["Predicted"] = np.where(sel["Probability"] >= THRESHOLD, "Delayed", "On time")
        sel["Actual"] = np.where(sel["delayed"] == 1, "Delayed", "On time")
        sel["Risk"] = [fm.risk_band(v, THRESHOLD) for v in sel["Probability"]]
        hit = (sel["Predicted"] == sel["Actual"]).mean()
        caught = ((sel["Predicted"] == "Delayed") & (sel["Actual"] == "Delayed")).sum()
        k = st.columns(4)
        k[0].metric("Departures", f"{len(sel):,}")
        k[1].metric("Flagged high/medium risk", f"{(sel['Risk'] != 'Low').sum():,}")
        k[2].metric("Actually delayed", f"{(sel['Actual'] == 'Delayed').sum():,}")
        k[3].metric("Delayed flights caught", f"{caught:,}", help=f"Overall agreement {hit:.0%}")
        show = sel.sort_values("Probability", ascending=False)
        show["Sched. time"] = show["sched_dep_time"].map(lambda t: f"{int(t)//100:02d}:{int(t)%100:02d}")
        show["Airline"] = show["carrier"].astype(str).map(CARRIER_NAMES)
        show["Flight"] = show["carrier"].astype(str) + show["flight"].astype(str)
        show["Dep. delay (min)"] = show["dep_delay"].astype(int)
        st.dataframe(
            show[["Sched. time", "Flight", "Airline", "dest", "Probability", "Risk", "Predicted",
                  "Actual", "Dep. delay (min)"]].rename(columns={"dest": "To"}),
            hide_index=True, width="stretch", height=420,
            column_config={"Probability": st.column_config.ProgressColumn(
                "Probability", format="percent", min_value=0.0, max_value=1.0)})
        st.download_button("Download this board (CSV)", show.drop(columns=["time_hour"], errors="ignore")
                           .to_csv(index=False).encode(), f"risk_board_{airport}_{day}.csv", "text/csv")

# --------------------------------------------------------------------------- tab 3: performance
with tab_perf:
    st.subheader("How good is the model? (hold-out test set)")
    cols = st.columns(len(METRICS))
    for c, (k, v) in zip(cols, METRICS.items()):
        c.metric(k, f"{v:.3f}")
    left, right = st.columns(2)
    with left:
        roc_chart = alt.Chart(ROC).mark_line(color="#2E9E6B").encode(
            x="False positive rate:Q", y="True positive rate:Q")
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="grey").encode(x="x", y="y")
        st.markdown(f"**ROC curve** (AUC {METRICS['ROC-AUC']:.3f})")
        st.altair_chart(roc_chart + diag, width="stretch")
    with right:
        try:
            comp = pd.read_csv("results/model_comparison.csv")
            st.markdown("**Model comparison** (from analysis.py)")
            st.dataframe(comp[["model", "roc_auc", "pr_auc", "precision", "recall", "f1", "train_seconds"]]
                         .round(3), hide_index=True, width="stretch")
            imp = pd.read_csv("results/feature_importance.csv")
            st.markdown("**Top drivers** (permutation importance)")
            st.altair_chart(alt.Chart(imp).mark_bar(color="#1F4E79").encode(
                x=alt.X("importance:Q", title="Drop in ROC-AUC"),
                y=alt.Y("label:N", sort="-x", title=None)), width="stretch")
        except FileNotFoundError:
            st.info("Run analysis.py to create the comparison files.")

# --------------------------------------------------------------------------- tab 4: model card
with tab_card:
    st.subheader("Model card (simplified, after Mitchell et al., 2019)")
    st.markdown(f"""
| Section | Details |
|---|---|
| **Model details** | Histogram-based Gradient Boosting classifier (scikit-learn `HistGradientBoostingClassifier`), 300 trees max with early stopping, native categorical handling. Developed by Muhammad Iman Firdaus, Dec 2026, for MAXD 5213. |
| **Intended use** | Early warning for airline/airport operations staff to prioritise flights at risk of a 15+ min departure delay. Decision support only, **not** for automatic cancellations or passenger compensation decisions. |
| **Factors** | Airline, origin airport, destination, scheduled hour, day of week, month, congestion and weather. Performance is checked per airport and per airline. |
| **Metrics** | ROC-AUC (ranking quality), precision, recall and F1 at threshold {THRESHOLD:.2f}. Recall matters most: missing a real delay is costlier than an extra check. |
| **Training data** | nycflights13: {N_TRAIN:,} flights (2013, JFK/LGA/EWR) joined with hourly NOAA weather. Cancelled flights removed. |
| **Evaluation data** | Stratified hold-out of {N_TEST:,} flights never seen in training. |
| **Quantitative analyses** | Test ROC-AUC {METRICS['ROC-AUC']:.3f}, precision {METRICS['Precision']:.2f}, recall {METRICS['Recall']:.2f}. AUC by airport: EWR 0.77, JFK 0.75, LGA 0.79. |
| **Ethical considerations** | No personal passenger data is used. Risk of unfair scrutiny of airlines with higher base delay rates; predictions must not be used to blame crews. |
| **Caveats & recommendations** | Data is from one city and one year (2013); weather is the observed value, so in production a forecast feed is needed. Retrain regularly and monitor drift before use elsewhere (e.g. Malaysian airports). |
""")
