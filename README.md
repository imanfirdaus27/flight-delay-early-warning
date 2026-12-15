# ✈️ Flight Departure Delay Early-Warning

**MAXD 5213 Special Topics in Applied Data Science - Individual Project (UTeM)**
Muhammad Iman Firdaus bin Md Rostan (M152510008)

## Business question
Which flights are likely to **depart 15 minutes or more late**, early enough for airline and airport
operations teams to act (spare crew, gate changes, early passenger messages)?

## Data
[`nycflights13`](https://pypi.org/project/nycflights13/): all 336,776 domestic departures from New York City
(JFK, LGA, EWR) in 2013 from the U.S. Bureau of Transportation Statistics, joined with hourly NOAA weather
at each airport. Cancelled flights (8,255) are removed, leaving 328,521 flights; 22.2% were delayed 15+ min.

## Approach
1. Join flights with weather at the scheduled departure hour; build features known **before** departure
   (airline, origin, destination, month, day of week, scheduled hour, distance, congestion, weather).
2. Stratified split: 68% train, 12% validation (threshold tuning), 20% test.
3. Compare Logistic Regression, Random Forest and Histogram-based Gradient Boosting.
4. Deploy the best trade-off (Gradient Boosting) in a Streamlit app.

## Results (hold-out test set, 65,705 flights)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.719 | 0.431 | 0.367 | 0.634 | 0.465 |
| Random Forest | 0.772 | 0.541 | 0.452 | 0.610 | 0.519 |
| **Gradient Boosting (HistGB)** | **0.772** | 0.540 | 0.473 | 0.577 | **0.520** |

Top driver: the scheduled departure hour (delay rate grows from 6% at 5 am to 38% at 9 pm), followed by
humidity, airline and month. Rain doubles the delay rate (21% → 40%).

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | Web app (prediction, daily risk board, performance, model card) |
| `flight_model.py` | Shared data preparation and model definition |
| `analysis.py` | Full analysis, model comparison and Power BI exports |
| `charts.py` | Charts used in the presentation |
| `results/` | Small result tables shown in the app |

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The model is trained (about 10-20 s) and cached when the app starts, so no model file is stored in the repo.
