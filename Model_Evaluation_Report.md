# Flight Delay Prediction Using Machine Learning — Model Evaluation Report

## Project Title and Objective
Predict whether a flight will be **Delayed** or **On Time** using airline, route and schedule data, and compare two classification models: **Logistic Regression** and **Random Forest**.

## Dataset Information
- **Source:** Airline Delay Dataset (Kaggle) — [Flight Status Prediction / Airline Delay Dataset](https://www.kaggle.com/datasets/robikscube/flight-delay-dataset-20182022), sourced from the U.S. DOT Bureau of Transportation Statistics On-Time Performance data.
- **Files used:** `Flights_2022_1.csv` through `Flights_2022_7.csv` (January–July 2022), kept unmodified.
- **Combined raw shape:** 4,078,318 rows × 120 columns; 0 duplicate rows.
- **Target column:** `DepDel15` (renamed `Delayed`): `1` = departure delay ≥ 15 minutes (Delayed), `0` = On Time. Rows with a missing target (120,495 cancelled/diverted flights) were removed, leaving 3,957,823 labelled flights (21.85% delayed).
- **Modelling sample:** a reproducible random sample of 500,000 labelled flights (`random_state=42`) was used to keep training within standard laptop resources. Both models use the same stratified 80/20 split: 400,000 training rows and 100,000 test rows (21.91% delayed in each).

## Preprocessing Summary
- Renamed `Marketing_Airline_Network` to `Airline` for consistency with the curated file of the same Kaggle dataset.
- Dropped **58 columns** with more than 50% missing values (mostly diversion and unused code-share/delay-cause fields); 62 columns remained.
- Converted `FlightDate` to datetime and extracted **Weekday** (Monday = 0 … Sunday = 6) and **Month**; dropped the original date column.
- Selected only pre-departure features to avoid data leakage: `Airline`, `Origin`, `Dest`, `Weekday`, `Month`, `CRSDepTime`, `Distance`, `CRSElapsedTime`. Actual times, delay durations, weather/cause delay minutes, cancellation/diversion flags and tail number were excluded.
- Encoded `Airline` (10 categories), `Origin` (374) and `Dest` (373) with `OneHotEncoder(handle_unknown="ignore")`, fitted on training data only inside each model pipeline.
- Numeric features were imputed with the training-set median; Logistic Regression additionally standardised numeric features. `class_weight="balanced"` was used in both classifiers to handle the 22% / 78% class imbalance.

## Logistic Regression Evaluation (Test Set, n = 100,000)

| Metric | Value |
| --- | --- |
| Accuracy | 0.6292 |
| Precision (Delayed) | 0.3201 |
| Recall (Delayed) | 0.6160 |
| F1-Score (Delayed) | 0.4213 |
| ROC AUC | 0.6703 |

**Confusion Matrix** (rows = actual, columns = predicted):

| | Predicted On Time | Predicted Delayed |
| --- | ---: | ---: |
| **Actual On Time** | 49,426 | 28,666 |
| **Actual Delayed** | 8,412 | 13,496 |

**Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| On Time | 0.8546 | 0.6329 | 0.7272 | 78,092 |
| Delayed | 0.3201 | 0.6160 | 0.4213 | 21,908 |
| Accuracy | | | 0.6292 | 100,000 |
| Macro avg | 0.5873 | 0.6245 | 0.5743 | 100,000 |
| Weighted avg | 0.7375 | 0.6292 | 0.6602 | 100,000 |

## Random Forest Evaluation (Test Set, n = 100,000)

| Metric | Value |
| --- | --- |
| Accuracy | 0.6665 |
| Precision (Delayed) | 0.3432 |
| Recall (Delayed) | 0.5720 |
| F1-Score (Delayed) | 0.4290 |
| ROC AUC | 0.6824 |

**Confusion Matrix** (rows = actual, columns = predicted):

| | Predicted On Time | Predicted Delayed |
| --- | ---: | ---: |
| **Actual On Time** | 54,116 | 23,976 |
| **Actual Delayed** | 9,377 | 12,531 |

**Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| On Time | 0.8523 | 0.6930 | 0.7644 | 78,092 |
| Delayed | 0.3432 | 0.5720 | 0.4290 | 21,908 |
| Accuracy | | | 0.6665 | 100,000 |
| Macro avg | 0.5978 | 0.6325 | 0.5967 | 100,000 |
| Weighted avg | 0.7408 | 0.6665 | 0.6910 | 100,000 |

Model configuration: `RandomForestClassifier(n_estimators=100, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1)`.

## ROC Curve Comparison
ROC curves were plotted from the predicted probabilities of the `Delayed` class for both models:

- Logistic Regression: **AUC = 0.6703**
- Random Forest: **AUC = 0.6824**

Random Forest's curve lies slightly above Logistic Regression's across the threshold range, indicating a modestly better ranking of delayed vs. on-time flights. Both curves are well above the random-chance diagonal.

## Model Comparison and Conclusion

| Metric | Logistic Regression | Random Forest | Better |
| --- | ---: | ---: | --- |
| Accuracy | 0.6292 | **0.6665** | Random Forest |
| Precision | 0.3201 | **0.3432** | Random Forest |
| Recall | **0.6160** | 0.5720 | Logistic Regression |
| F1-Score | 0.4213 | **0.4290** | Random Forest |
| ROC AUC | 0.6703 | **0.6824** | Random Forest |

**Random Forest is selected as the better overall model**: it leads on Accuracy, Precision, F1-Score and ROC AUC, while Logistic Regression has higher Recall (it flags more delayed flights but with more false alarms). The moderate ROC AUC (~0.68) reflects the genuine difficulty of predicting delays from pre-departure schedule, airline and route data alone; post-departure and weather-cause delay fields were deliberately excluded to prevent data leakage.

The selected Random Forest pipeline (including its one-hot encoder and imputer) is saved as `flight_delay_model.pkl`. Reloading the file and predicting on held-out samples reproduced the original model's predictions exactly.

## Deliverables
- `Flight_Delay_Prediction.ipynb` — executed notebook with all steps, metrics, visualizations and outputs.
- `flight_delay_model.pkl` — trained Random Forest pipeline with preprocessing.
- `Model_Evaluation_Report.md` — this report.
