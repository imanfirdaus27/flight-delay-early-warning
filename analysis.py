"""
analysis.py
===========
Offline analysis for the Flight Departure Delay Early-Warning project.

Steps (Analytic Plan):
  1. Discovery  - frame the business question
  2. Data prep  - join flights + weather, create features (flight_model.build_dataset)
  3. Model plan - compare Logistic Regression, Random Forest and Gradient Boosting
  4. Model build- train, tune the decision threshold, evaluate on a hold-out test set
  5. Results    - export tables for Power BI and charts for the slides

Run:  python analysis.py
Outputs go to ./outputs (CSV files for Power BI, PNG charts, metrics JSON).
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import flight_model as fm

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1-2. data
flights, weather, airlines = fm.load_raw()
df = fm.build_dataset(flights, weather)
carrier_names = dict(zip(airlines["carrier"], airlines["name"]))
print("Rows after removing cancelled flights:", len(df))
print("Delay rate (>= 15 min):", round(df["delayed"].mean(), 4))

X, y = df[fm.FEATURES], df["delayed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=fm.RANDOM_STATE)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, stratify=y_train, random_state=fm.RANDOM_STATE)

# ---------------------------------------------------------------- 3. models
num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
lr = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), fm.CATEGORICAL),
        ("num", num_pipe, fm.NUMERIC)])),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
])
rf = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), fm.CATEGORICAL),
        ("num", SimpleImputer(strategy="median"), fm.NUMERIC)])),
    ("clf", RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=20,
                                   n_jobs=-1, class_weight="balanced_subsample",
                                   random_state=fm.RANDOM_STATE)),
])
models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "Gradient Boosting (HistGB)": fm.make_model(),
}


def best_f1_threshold(y_true, proba):
    """Pick the probability cut-off that gives the best F1 on validation data."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i])


rows, roc_rows, pr_rows, fitted, thresholds = [], [], [], {}, {}
for name, model in models.items():
    t0 = time.time()
    model.fit(X_tr, y_tr)
    secs = time.time() - t0
    thr = best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1])
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= thr).astype(int)
    rows.append({
        "model": name,
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "threshold": thr,
        "train_seconds": secs,
    })
    fpr, tpr, _ = roc_curve(y_test, proba)
    idx = np.linspace(0, len(fpr) - 1, 200).astype(int)
    roc_rows += [{"model": name, "fpr": fpr[i], "tpr": tpr[i]} for i in idx]
    pp, rr, _ = precision_recall_curve(y_test, proba)
    idx = np.linspace(0, len(pp) - 1, 200).astype(int)
    pr_rows += [{"model": name, "recall": rr[i], "precision": pp[i]} for i in idx]
    fitted[name], thresholds[name] = model, thr
    print(f"{name}: AUC={rows[-1]['roc_auc']:.3f} F1={rows[-1]['f1']:.3f} ({secs:.1f}s)")

metrics = pd.DataFrame(rows)
metrics.to_csv(f"{OUT}/model_comparison.csv", index=False)
pd.DataFrame(roc_rows).to_csv(f"{OUT}/roc_curve_points.csv", index=False)
pd.DataFrame(pr_rows).to_csv(f"{OUT}/pr_curve_points.csv", index=False)

# ---------------------------------------------------------------- 4. final model details
best = "Gradient Boosting (HistGB)"
final, thr = fitted[best], thresholds[best]
proba = final.predict_proba(X_test)[:, 1]
pred = (proba >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
pd.DataFrame([
    {"actual": "On time", "predicted": "On time", "count": tn},
    {"actual": "On time", "predicted": "Delayed", "count": fp},
    {"actual": "Delayed", "predicted": "On time", "count": fn},
    {"actual": "Delayed", "predicted": "Delayed", "count": tp},
]).to_csv(f"{OUT}/confusion_matrix.csv", index=False)

# Permutation importance on a sample of the test set (drop in ROC-AUC)
samp = X_test.sample(15000, random_state=fm.RANDOM_STATE)
pi = permutation_importance(final, samp, y_test.loc[samp.index], scoring="roc_auc",
                            n_repeats=5, random_state=fm.RANDOM_STATE, n_jobs=-1)
imp = (pd.DataFrame({"feature": fm.FEATURES, "importance": pi.importances_mean})
         .assign(label=lambda d: d["feature"].map(fm.FEATURE_LABELS))
         .sort_values("importance", ascending=False))
imp.to_csv(f"{OUT}/feature_importance.csv", index=False)

# Test-set predictions for Power BI (histogram of probabilities, slicers)
test = df.loc[X_test.index, ["month", "day", "sched_hour", "carrier", "origin", "dest",
                             "distance", "precip", "visib", "dep_delay", "delayed"]].copy()
test["carrier_name"] = test["carrier"].astype(str).map(carrier_names)
test["pred_probability"] = proba.round(4)
test["predicted_delayed"] = pred
test["prob_bin"] = (np.floor(proba * 20) / 20).round(2)
test.to_csv(f"{OUT}/test_predictions.csv", index=False)

# Quantitative analysis by factor (Model Card): performance per carrier / origin
fac_rows = []
for factor in ["origin", "carrier"]:
    for level, g in test.groupby(factor, observed=True):
        if len(g) < 500 or g["delayed"].nunique() < 2:
            continue
        fac_rows.append({
            "factor": factor, "level": str(level),
            "level_name": carrier_names.get(str(level), str(level)) if factor == "carrier" else str(level),
            "n_flights": len(g), "delay_rate": g["delayed"].mean(),
            "roc_auc": roc_auc_score(g["delayed"], g["pred_probability"]),
            "recall": recall_score(g["delayed"], g["predicted_delayed"]),
            "precision": precision_score(g["delayed"], g["predicted_delayed"], zero_division=0),
        })
pd.DataFrame(fac_rows).to_csv(f"{OUT}/performance_by_factor.csv", index=False)

# ---------------------------------------------------------------- 5. EDA tables for Power BI
eda = df.assign(carrier=df["carrier"].astype(str), origin=df["origin"].astype(str))
eda["carrier_name"] = eda["carrier"].map(carrier_names)
for col, fname in [("sched_hour", "delay_by_hour"), ("month", "delay_by_month"),
                   ("day_of_week", "delay_by_weekday"), ("carrier_name", "delay_by_carrier"),
                   ("origin", "delay_by_origin")]:
    (eda.groupby(col).agg(flights=("delayed", "size"), delay_rate=("delayed", "mean"),
                          avg_dep_delay_min=("dep_delay", "mean"))
        .reset_index().to_csv(f"{OUT}/{fname}.csv", index=False))
eda["visibility_band"] = pd.cut(eda["visib"], [-0.1, 1, 3, 5, 9.99, 10],
                                labels=["<1 mi", "1-3 mi", "3-5 mi", "5-10 mi", "10 mi (clear)"])
eda["rain"] = np.where(eda["precip"] > 0, "Rain", "No rain")
for col, fname in [("visibility_band", "delay_by_visibility"), ("rain", "delay_by_rain")]:
    (eda.groupby(col, observed=True).agg(flights=("delayed", "size"), delay_rate=("delayed", "mean"))
        .reset_index().to_csv(f"{OUT}/{fname}.csv", index=False))
(eda["dep_delay"].clip(-30, 180).pipe(lambda s: pd.cut(s, range(-30, 190, 10)))
    .value_counts().sort_index().rename_axis("delay_bin_min").reset_index(name="flights")
    .assign(delay_bin_min=lambda d: d["delay_bin_min"].astype(str))
    .to_csv(f"{OUT}/dep_delay_histogram.csv", index=False))

summary = {
    "n_flights_total": int(len(flights)),
    "n_cancelled_removed": int(flights["dep_delay"].isna().sum()),
    "n_model_rows": int(len(df)),
    "delay_rate": float(df["delayed"].mean()),
    "n_train": int(len(X_tr)), "n_val": int(len(X_val)), "n_test": int(len(X_test)),
    "threshold": thr,
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "metrics": metrics.set_index("model").round(4).to_dict(orient="index"),
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(imp.head(14).to_string(index=False))
