# Decoding Weather Patterns

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m21classic2105-cyber/3rd-semester-ml-capstone/blob/main/decoding_weather_patterns.ipynb)

An end-to-end machine learning capstone project that cleans noisy NOAA daily weather station data, uncovers latent weather regimes and sensor anomalies, forecasts next-day temperature (regression), and detects rain/drizzle events under class imbalance (classification).

> **Note:** All evaluation metrics reported below are drawn from the executed notebook outputs recorded in commit [`ca30e1e`](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb) (the latest commit `79b6e9b` keeps the same code with cell outputs cleared).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Key Limitations & Recommended Next Steps](#key-limitations--recommended-next-steps)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)

---

## Problem Statement

Energy grid operators, utility providers, and meteorological agencies rely on accurate daily weather forecasts to anticipate heating/cooling demand, balance power supply, and identify malfunctioning sensors before corrupt data disrupts operations. Real-world weather station feeds frequently contain missing fields and sentinel error codes (e.g., `999.9`, `9999.9`, `99.99`).

This project addresses three core objectives:

1. **Next-Day Temperature Forecasting (Supervised Regression):** Predict tomorrow's mean daily temperature (`temp_target`, shifted +1 day per weather station) from today's atmospheric observations.
2. **Precipitation Event Detection (Imbalanced Binary Classification):** Predict `rain_drizzle` events while avoiding the pitfall of raw accuracy on skewed weather classes.
3. **Structure & Anomaly Discovery (Unsupervised Learning):** Identify distinct weather regimes with K-Means, inspect atmospheric covariance via PCA, and flag potential extreme events or sensor errors using Isolation Forest.

---

## Dataset

- **Source:** NOAA daily weather station summary (`gs://my_ml_decoding_weather_patterns/Dataset/noaa - 5000.csv`)
- **Size:** 5,000 observations × 33 raw columns (31 columns retained after dropping high-missingness flag columns)
- **Coverage:** 205 weather monitoring stations, January–August 2025 *(as summarized in the notebook)*
- **Core Modeling Features (9):**
  - **Temperature:** `temp` (mean daily), `max` (daily max), `min` (daily min)
  - **Pressure:** `slp` (sea-level pressure), `stp` (station pressure)
  - **Moisture & Visibility:** `dewp` (dew point), `visib` (visibility)
  - **Wind:** `wdsp` (mean wind speed), `mxpsd` (max sustained wind speed)
- **Targets:**
  - `temp_target` — next-day station mean temperature (°F), 3,802 valid rows after station-grouped shift and missing-value removal
  - `rain_drizzle` — binary indicator (`1` = rain/drizzle, `0` = none), 15.6% positive rate in the stratified test set (156 / 1,000)

### Data Quality Profile

Explicit missing values (`NaN`) were concentrated in metadata flag columns, while numeric measurements used sentinel placeholder codes:

| Column | Type of Issue | Count | % of 5,000 Rows | Handling |
| :--- | :--- | ---: | ---: | :--- |
| `flag_min` | Explicit `NaN` | 3,628 | 72.56% | Dropped (>50% missing) |
| `flag_max` | Explicit `NaN` | 3,128 | 62.56% | Dropped (>50% missing) |
| `flag_prcp` | Explicit `NaN` | 177 | 3.54% | Retained |
| `gust` | Sentinel (`99.9` / `999.9` / `9999.9` / `-99.9`) | 4,709 | 94.18% | Unreplaced (5,000 non-null after `9999.9` filter) |
| `sndp` | Sentinel | 4,606 | 92.12% | Unreplaced (5,000 non-null after `9999.9` filter) |
| `slp` | Sentinel | 1,557 | 31.14% | `9999.9` → `NaN` (3,450 non-null; 7 remaining) |
| `stp` | Sentinel | 1,533 | 30.66% | Unreplaced (5,000 non-null after `9999.9` filter) |
| `visib` | Sentinel | 1,177 | 23.54% | Unreplaced (5,000 non-null after `9999.9` filter) |
| `mxpsd` | Sentinel | 538 | 10.76% | Unreplaced (5,000 non-null after `9999.9` filter) |
| `wdsp` | Sentinel | 291 | 5.82% | Unreplaced (5,000 non-null after `9999.9` filter) |
| `dewp` | Sentinel | 235 | 4.70% | `9999.9` → `NaN` (4,765 non-null) |
| `max` / `min` / `temp` | Sentinel | 11 / 5 / 1 | 0.22% / 0.10% / 0.02% | Not in `sentinel_cols` list |

---

## Methodology

1. **Data Hygiene & Imputation**
   - Dropped columns with >50% explicit `NaN` values (`flag_max`, `flag_min`).
   - Replaced sentinel code `9999.9` with `NaN` across meteorological columns.
   - Applied multivariate imputation via `IterativeImputer(max_iter=10, random_state=42)` across available spatial and core weather columns.

2. **Unsupervised Learning**
   - **Weather Regime Clustering:** Standardized `['temp', 'dewp', 'slp', 'wdsp', 'visib']` with `StandardScaler`, inspected `k = 1..9` using the elbow method, and fit `KMeans(n_clusters=3, n_init=10, random_state=42)`.
   - **Dimensionality Reduction:** Applied 2-component `PCA` on standardized `['temp', 'dewp', 'max', 'min', 'wdsp']` to visualize variance structure.
   - **Anomaly Detection:** Fit `IsolationForest(contamination=0.01, random_state=42)` on `['temp', 'wdsp', 'gust', 'prcp']` and compared summary statistics of flagged outliers vs. normal rows.

3. **Supervised Regression (Next-Day Temperature)**
   - Constructed `temp_target` with `groupby('stn')['temp'].shift(-1)` (3,802 samples × 9 features).
   - Built leak-resistant `Pipeline([StandardScaler(), regressor])` workflows and tuned three model families using 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) and `GridSearchCV` optimizing negative MSE:
     - **Ridge:** `alpha ∈ [0.1, 1.0, 10.0]`
     - **Random Forest:** `n_estimators ∈ [50, 100]`, `max_depth ∈ [5, 10]`
     - **Gradient Boosting:** `n_estimators ∈ [50, 100]`, `learning_rate ∈ [0.05, 0.1]`
   - Re-trained the winning Random Forest pipeline on an 80/20 train/test split (`random_state=42`) and inspected Actual vs. Predicted and residual distribution plots.

4. **Imbalanced Binary Classification (`rain_drizzle`)**
   - Used a stratified 80/20 split (`random_state=42`) on the 9 core features.
   - Trained `Pipeline([StandardScaler(), RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)])`.
   - Evaluated with confusion matrix, precision, recall, F1-score, and ROC AUC rather than relying on raw accuracy.

5. **Additional Temperature Feature Engineering**
   - Computed Daily Temperature Range (`temp_range = max - min`), station-sorted 3-day rolling mean temperature (`temp_3day_rolling`), and an extreme swing indicator (`extreme_swing = temp_range > 25.0 °F`).

---

## Results

### 1. Unsupervised Learning

- **PCA (2D Projection):** Preserved **77.92%** of total variance across 5 correlated atmospheric variables (`PC1`: **42.07%**, `PC2`: **35.85%**).
- **K-Means Clustering (`k = 3`, Mean Values per Cluster):**

| Cluster | `temp` (°F) | `dewp` (°F) | `slp` | `wdsp` | `visib` | Interpretation |
| :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 27.57 | 18.15 | 1012.04 | 178.89 | 713.83 | Cool / mixed records with partial sentinel values |
| 1 | 73.68 | 60.69 | 1009.14 | 13.35 | 43.08 | Warm, humid conditions |
| 2 | 24.40 | 22.70 | 3608.51 | 999.90 | 999.90 | Sentinel-dominated cluster (`999.9` artifacts) |

- **Isolation Forest Anomaly Detection:** Flagged **50 anomalies out of 5,000 records (1.0%)**. Flagged rows differed sharply on `prcp` (mean **94.01** vs. **2.73** for normal rows), `wdsp` (mean **128.24** vs. **62.05**), `gust` (mean **491.53** vs. **947.44**), and `temp` (mean **29.17** vs. **60.29 °F**)—largely driven by unreplaced precipitation sentinel codes (`99.99`).

### 2. Next-Day Temperature Forecasting (Regression)

**5-Fold Cross-Validation Model Comparison:**

| Model Family | Best Hyperparameters | Best CV RMSE (°F) |
| :--- | :--- | ---: |
| **Random Forest** | `max_depth=10`, `n_estimators=100` | **16.841** |
| Gradient Boosting | `learning_rate=0.05`, `n_estimators=100` | 17.067 |
| Ridge | `alpha=0.1` | 17.761 |

**Held-Out 80/20 Evaluation (Optimal Random Forest Pipeline):**

| Split | RMSE (°F) | R² |
| :--- | ---: | ---: |
| Train | 10.275 | 0.881 |
| **Test** | **15.707** | **0.703** |

The model explains **70.3%** of variance in held-out next-day temperature observations with an RMSE of **15.71 °F**. The train–test gap (`10.275` vs. `15.707 °F` RMSE; `0.881` vs. `0.703` R²) indicates moderate overfitting.

### 3. Rain/Drizzle Detection (Imbalanced Classification)

Evaluated on the stratified held-out test set (**1,000 samples:** 844 negative, 156 positive / **15.6%** positive class):

| Class / Average | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `0` — No Rain/Drizzle | 0.90 | 0.97 | 0.93 | 844 |
| `1` — Rain/Drizzle | **0.73** | **0.39** | **0.51** | 156 |
| Macro Avg | 0.82 | 0.68 | 0.72 | 1,000 |
| Weighted Avg | 0.87 | 0.88 | 0.87 | 1,000 |

- **Overall Accuracy:** `0.88` *(inflated by the 84.4% majority class)*
- **ROC AUC:** **`0.867`**

The classifier achieves strong ranking discrimination (`ROC AUC = 0.867`) and good precision on rain/drizzle events (`0.73`), though recall (`0.39`) shows that over half of true rain/drizzle events are missed at the default probability threshold.

---

## Key Limitations & Recommended Next Steps

1. **Complete Sentinel Value Cleaning:** Replace column-specific NOAA sentinel codes (`999.9`, `99.99`, `99.9`, `-99.9`) in addition to `9999.9` *before* imputation. Residual `999.9` and `99.99` codes skewed K-Means Cluster 2, Isolation Forest outliers, and imputed `slp` values.
2. **Prevent Imputation Data Leakage:** Move `IterativeImputer` inside each `sklearn.pipeline.Pipeline` so it is fit strictly on training folds during cross-validation and train/test evaluation.
3. **Chronological Sorting Before Lag Creation:** Sort by `['stn', 'date']` *prior* to creating `temp_target` with `.shift(-1)` (currently sorting occurs only at the end of the notebook for rolling features). Verify that adjacent rows are strictly 1 calendar day apart rather than separated by missing-day gaps.
4. **Tune Classification Threshold & Imbalance Handling:** Optimize the decision threshold using precision–recall curves to improve `rain_drizzle` recall (`0.39`) based on operational false-negative vs. false-alarm costs.
5. **Expand Features & Model Tuning:** Incorporate engineered lag/rolling features (`temp_range`, `temp_3day_rolling`, yesterday's temperature, station metadata, and seasonality), expand Gradient Boosting iterations/depth, and regularize Random Forest to close the train–test gap.

---

## Repository Structure

```text
3rd-semester-ml-capstone/
├── README.md                         # Project summary and results
└── decoding_weather_patterns.ipynb   # Full EDA, preprocessing, unsupervised & supervised ML notebook
```

---

## How to Run

1. Open the notebook directly in Google Colab using the **Open In Colab** badge at the top of this README.
2. Authenticate with Google Cloud (`google.colab.auth.authenticate_user()`) and ensure access to the dataset path (`gs://my_ml_decoding_weather_patterns/Dataset/noaa - 5000.csv`), or update `data_path` to point to a local copy of the CSV.
3. Run all cells sequentially.

### Key Dependencies

- Python 3.x
- `pandas`, `numpy`
- `scikit-learn` (`IterativeImputer`, `StandardScaler`, `KMeans`, `PCA`, `IsolationForest`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `RandomForestClassifier`, `GridSearchCV`, `KFold`, `Pipeline`)
- `matplotlib`, `seaborn`
- `google-cloud-storage` (for reading directly from GCS in Colab)
