<div align="center">

![Decoding Weather Patterns Banner](assets/banner.svg)

<br/>

[![Open In Colab](https://img.shields.io/badge/Open_In_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/m21classic2105-cyber/3rd-semester-ml-capstone/blob/main/decoding_weather_patterns.ipynb)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![NOAA Data](https://img.shields.io/badge/Data-NOAA_Daily_Summaries-0284C7?style=for-the-badge&logo=googlecloud&logoColor=white)](#-dataset)

<br/>

[![Test R²](https://img.shields.io/badge/Regression_Test_R²-0.703-10B981?style=flat-square)](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb)
[![Test RMSE](https://img.shields.io/badge/Regression_Test_RMSE-15.707_°F-F59E0B?style=flat-square)](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb)
[![ROC AUC](https://img.shields.io/badge/Classification_ROC_AUC-0.867-8B5CF6?style=flat-square)](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb)
[![PCA Variance](https://img.shields.io/badge/PCA_2D_Variance-77.92%25-0EA5E9?style=flat-square)](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb)
[![Anomalies Flagged](https://img.shields.io/badge/Isolation_Forest_Outliers-50_/_5,000-F43F5E?style=flat-square)](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb)

*An end-to-end machine learning capstone that cleans noisy NOAA daily weather station data, uncovers latent weather regimes and sensor anomalies, forecasts next-day temperatures, and detects rain/drizzle events under class imbalance.*

</div>

> [!NOTE]
> All evaluation metrics below come from the executed notebook outputs recorded in commit [`ca30e1e`](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/ca30e1e/decoding_weather_patterns.ipynb) (the latest commit `79b6e9b` preserves the same code with cell outputs cleared).

---

## 🧭 Table of Contents

- [🎯 Project Objective & Problem Statement](#-project-objective--problem-statement)
- [🌦️ Dataset](#%EF%B8%8F-dataset)
- [🧪 Methodology](#-methodology)
- [📊 Results: Baseline vs. Tuned Models](#-results-baseline-vs-tuned-models)
  - [🔍 Unsupervised Learning](#-unsupervised-learning)
  - [🌡️ Next-Day Temperature Forecasting (Regression)](#%EF%B8%8F-next-day-temperature-forecasting-regression)
  - [🌧️ Rain/Drizzle Detection (Classification)](#%EF%B8%8F-raindrizzle-detection-classification)
- [⚠️ Key Limitations & Next Steps](#%EF%B8%8F-key-limitations--next-steps)
- [📝 Published Blog Post](#-published-blog-post)
- [📁 Repository Structure](#-repository-structure)
- [▶️ Installation & How to Run](#%EF%B8%8F-installation--how-to-run)

---

## 🎯 Project Objective & Problem Statement

Energy grid operators, utility providers, and meteorological agencies depend on reliable daily weather forecasts to anticipate heating/cooling loads, balance power supply, and catch malfunctioning sensors before bad data disrupts operations. Real-world weather station feeds frequently contain missing values and sentinel error codes (e.g., `999.9`, `9999.9`, `99.99`).

This project tackles **three complementary ML objectives**:

| Track | Task Type | Goal | Primary Metric |
| :--- | :--- | :--- | :--- |
| 🌡️ **Temperature Forecasting** | Supervised Regression | Predict tomorrow's mean station temperature (`temp_target`, +1 day shift per station) | `RMSE`, `R²` |
| 🌧️ **Precipitation Detection** | Imbalanced Binary Classification | Predict `rain_drizzle` events without relying on misleading raw accuracy | `ROC AUC`, `Precision`, `Recall`, `F1` |
| 🔍 **Pattern & Anomaly Discovery** | Unsupervised Learning | Cluster weather regimes, compress correlated features, and flag outliers | Inertia, Explained Variance, Outlier Stats |

---

## 🌦️ Dataset

- **Source:** NOAA daily weather station summary (`gs://my_ml_decoding_weather_patterns/Dataset/noaa - 5000.csv`)
- **Shape:** `5,000` rows × `33` raw columns (`31` retained after dropping high-missingness flag columns)
- **Coverage:** `205` weather monitoring stations, **January–August 2025** *(as summarized in the notebook)*

### 🧩 Feature Groups (9 Core Predictors)

| Category | Features | Description |
| :--- | :--- | :--- |
| 🌡️ **Temperature** | `temp`, `max`, `min` | Mean, maximum, and minimum daily temperature (°F) |
| 🎈 **Pressure** | `slp`, `stp` | Sea-level pressure and station pressure |
| 💧 **Moisture & Visibility** | `dewp`, `visib` | Dew point (°F) and visibility |
| 💨 **Wind** | `wdsp`, `mxpsd` | Mean wind speed and max sustained wind speed |

**Targets:**
- 🟢 **`temp_target`** — Next-day station mean temperature (°F); `3,802` valid rows after station-grouped shift and missing-value removal.
- 🟣 **`rain_drizzle`** — Binary event indicator (`1` = rain/drizzle, `0` = none); `15.6%` positive rate in the stratified test set (`156 / 1,000`).

<details>
<summary><b>🔎 Click to expand: Data Quality Profile (Missing Values & Sentinel Codes)</b></summary>

<br/>

Explicit missing values (`NaN`) were concentrated in metadata flag columns, while numeric measurements used sentinel placeholder codes:

| Column | Issue Type | Count | % of 5,000 Rows | Handling in Notebook |
| :--- | :--- | ---: | ---: | :--- |
| `flag_min` | Explicit `NaN` | 3,628 | 72.56% | 🗑️ Dropped (>50% missing) |
| `flag_max` | Explicit `NaN` | 3,128 | 62.56% | 🗑️ Dropped (>50% missing) |
| `flag_prcp` | Explicit `NaN` | 177 | 3.54% | ✅ Retained |
| `gust` | Sentinel (`99.9`/`999.9`/`9999.9`/`-99.9`) | 4,709 | 94.18% | ⚠️ Unreplaced (5,000 non-null after `9999.9` filter) |
| `sndp` | Sentinel | 4,606 | 92.12% | ⚠️ Unreplaced (5,000 non-null after `9999.9` filter) |
| `slp` | Sentinel | 1,557 | 31.14% | 🟡 `9999.9` → `NaN` (3,450 non-null; 7 remaining) |
| `stp` | Sentinel | 1,533 | 30.66% | ⚠️ Unreplaced (5,000 non-null after `9999.9` filter) |
| `visib` | Sentinel | 1,177 | 23.54% | ⚠️ Unreplaced (5,000 non-null after `9999.9` filter) |
| `mxpsd` | Sentinel | 538 | 10.76% | ⚠️ Unreplaced (5,000 non-null after `9999.9` filter) |
| `wdsp` | Sentinel | 291 | 5.82% | ⚠️ Unreplaced (5,000 non-null after `9999.9` filter) |
| `dewp` | Sentinel | 235 | 4.70% | 🟢 `9999.9` → `NaN` (4,765 non-null) |
| `max` / `min` / `temp` | Sentinel | 11 / 5 / 1 | 0.22% / 0.10% / 0.02% | Not in `sentinel_cols` list |

</details>

---

## 🧪 Methodology

```mermaid
flowchart LR
    A["☁️ NOAA CSV\n5,000 × 33"] --> B["🧹 Data Hygiene\nDrop >50% NaN\n9999.9 → NaN\nIterativeImputer"]
    B --> C["🔍 Unsupervised\nK-Means (k=3)\nPCA (2D)\nIsolation Forest"]
    B --> D["🌡️ Regression\n5-Fold GridSearchCV\nRidge · RF · GB"]
    B --> E["🌧️ Classification\nStratified 80/20\nBalanced RF"]
    D --> F["📈 Eval\nTest R² = 0.703\nRMSE = 15.707 °F"]
    E --> G["🎯 Eval\nROC AUC = 0.867\nRecall = 0.39"]
    C --> H["💡 Insights\n77.92% PCA Var\n50 Outliers (1%)"]

    classDef data fill:#0284c7,stroke:#38bdf8,stroke-width:2px,color:#ffffff
    classDef prep fill:#0d9488,stroke:#2dd4bf,stroke-width:2px,color:#ffffff
    classDef unsup fill:#e11d48,stroke:#fda4af,stroke-width:2px,color:#ffffff
    classDef reg fill:#d97706,stroke:#fcd34d,stroke-width:2px,color:#ffffff
    classDef cls fill:#7c3aed,stroke:#c4b5fd,stroke-width:2px,color:#ffffff
    classDef out fill:#0f172a,stroke:#34d399,stroke-width:2px,color:#ecfdf5

    class A data
    class B prep
    class C unsup
    class D reg
    class E cls
    class F,G,H out
```

1. **🧹 Data Hygiene & Imputation**
   - Dropped columns exceeding 50% explicit `NaN` (`flag_max`, `flag_min`).
   - Replaced sentinel code `9999.9` with `NaN` across meteorological columns.
   - Applied multivariate imputation with `IterativeImputer(max_iter=10, random_state=42)` across spatial and core meteorological features.
2. **🔍 Unsupervised Learning**
   - **K-Means (`k=3`, `n_init=10`, `random_state=42`):** Standardized `['temp', 'dewp', 'slp', 'wdsp', 'visib']` and evaluated `k = 1..9` with the elbow method.
   - **PCA (2 components):** Projected standardized `['temp', 'dewp', 'max', 'min', 'wdsp']` into 2D space.
   - **Isolation Forest (`contamination=0.01`, `random_state=42`):** Scored `['temp', 'wdsp', 'gust', 'prcp']` to flag anomalous observations.
3. **🌡️ Supervised Regression (`temp_target`)**
   - Built `temp_target` using `groupby('stn')['temp'].shift(-1)` (`3,802` samples × `9` features).
   - Tuned `Pipeline([StandardScaler(), regressor])` via 5-fold `KFold(shuffle=True, random_state=42)` + `GridSearchCV` (scoring: negative MSE):
     - **Ridge:** `alpha ∈ [0.1, 1.0, 10.0]`
     - **Random Forest:** `n_estimators ∈ [50, 100]`, `max_depth ∈ [5, 10]`
     - **Gradient Boosting:** `n_estimators ∈ [50, 100]`, `learning_rate ∈ [0.05, 0.1]`
   - Evaluated the best Random Forest pipeline on an 80/20 split (`random_state=42`) with residual diagnostics.
4. **🌧️ Imbalanced Binary Classification (`rain_drizzle`)**
   - Stratified 80/20 split (`random_state=42`) on the 9 core features.
   - `Pipeline([StandardScaler(), RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)])`.
   - Evaluated using confusion matrix, precision, recall, F1-score, and ROC AUC.
5. **🛠️ Additional Temperature Feature Engineering**
   - Computed Daily Temperature Range (`temp_range = max - min`), station-sorted 3-day rolling mean (`temp_3day_rolling`), and extreme swing flags (`extreme_swing = temp_range > 25.0 °F`).

---

## 📊 Results: Baseline vs. Tuned Models

### 🔍 Unsupervised Learning

- **PCA 2D Projection — `77.92%` Total Variance Preserved:**
  - `PC1`: **42.07%** `████████░░`
  - `PC2`: **35.85%** `███████░░░`

- **K-Means Weather Regimes (`k = 3`, Cluster Means):**

| Cluster | `temp` (°F) | `dewp` (°F) | `slp` | `wdsp` | `visib` | Regime Profile |
| :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 🔵 **0** | 27.57 | 18.15 | 1012.04 | 178.89 | 713.83 | Cool / mixed records with partial sentinel values |
| 🟠 **1** | 73.68 | 60.69 | 1009.14 | 13.35 | 43.08 | Warm, humid weather regime |
| 🔴 **2** | 24.40 | 22.70 | 3608.51 | 999.90 | 999.90 | Sentinel-dominated cluster (`999.9` artifacts) |

- **Isolation Forest Outlier Detection:** Flagged **`50` anomalies out of `5,000` records (`1.0%`)**.
  - Flagged vs. normal means: `prcp` **`94.01`** vs. **`2.73`**, `wdsp` **`128.24`** vs. **`62.05`**, `gust` **`491.53`** vs. **`947.44`**, `temp` **`29.17`** vs. **`60.29 °F`** — heavily influenced by unreplaced `prcp = 99.99` sentinels.

---

### 🌡️ Next-Day Temperature Forecasting (Regression)

**Baseline vs. Tuned Models — 5-Fold Cross-Validation (`3,802` samples × `9` features):**

| Role | Model Family | Best Hyperparameters | 5-Fold CV RMSE (°F) | Change vs. Baseline | Held-Out Test (80/20) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 🥉 **Linear Baseline** | Ridge | `alpha=0.1` | `17.761` | — | — |
| 🥈 **Tuned Ensemble** | Gradient Boosting | `learning_rate=0.05`, `n_estimators=100` | `17.067` | **`-0.694 °F` (`-3.9%`)** | — |
| 🥇 **Tuned Winner** | **Random Forest** | `max_depth=10`, `n_estimators=100` | **`16.841`** | **`-0.920 °F` (`-5.2%`)** | **`15.707 °F` RMSE · `0.703` R²** |

*Note: Separate untuned default runs of Random Forest or Gradient Boosting were not logged in the notebook; **Ridge** serves as the linear baseline against the `GridSearchCV`-tuned tree ensembles.*

**Held-Out 80/20 Evaluation (Tuned Random Forest Pipeline):**

| Split | RMSE (°F) | R² | Variance Explained |
| :--- | ---: | ---: | :--- |
| 🔵 **Train** | `10.275` | `0.881` | `█████████░` 88.1% |
| 🟢 **Test** | **`15.707`** | **`0.703`** | `███████░░░` 70.3% |

> [!TIP]
> The tuned Random Forest outperforms the Ridge linear baseline by **`0.920 °F` (`5.2%`)** in CV RMSE and captures **70.3%** of variance on unseen test data (`RMSE = 15.707 °F`). The train–test gap (`10.275` vs. `15.707 °F` RMSE; `0.881` vs. `0.703` R²) signals moderate overfitting and clear headroom for regularization and lag features.

---

### 🌧️ Rain/Drizzle Detection (Classification)

**Baseline vs. Tuned/Weighted Model — Stratified Test Set (`1,000` samples: `844` negative, `156` positive / `15.6%` positive rate):**

| Model | Accuracy | Rain Precision | Rain Recall | Rain F1 | ROC AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ⚪ **Naive Majority Baseline** *(always predicts "No Rain")* | `84.4%` | `0.00` | `0.00` | `0.00` | `0.500` |
| 🟣 **Class-Weighted Random Forest** *(`n_estimators=100`, `balanced`)* | **`88.0%`** | **`0.73`** | **`0.39`** | **`0.51`** | **`0.867`** |

**Full Classification Report (`Class-Weighted Random Forest`):**

| Class / Average | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| ⚪ `0` — No Rain/Drizzle | 0.90 | 0.97 | 0.93 | 844 |
| 🟣 **`1` — Rain/Drizzle** | **`0.73`** | **`0.39`** | **`0.51`** | 156 |
| Macro Avg | 0.82 | 0.68 | 0.72 | 1,000 |
| Weighted Avg | 0.87 | 0.88 | 0.87 | 1,000 |

- **ROC AUC:** **`0.867`** `█████████░` — **`+0.367`** over random ranking (`0.500`).

> [!IMPORTANT]
> **Why raw accuracy is misleading here:** With only `15.6%` positive cases, the naive baseline predicting *"No Rain"* every day still scores **84.4% accuracy** while catching zero rain events. Despite a strong `ROC AUC` (`0.867`) and solid precision (`0.73`), the default probability threshold misses `61%` of actual rain/drizzle days (`recall = 0.39`).

---

## ⚠️ Key Limitations & Next Steps

> [!WARNING]
> Addressing the data-cleaning and validation items below will substantially improve both metric reliability and real-world forecasting accuracy.

1. **🧹 Complete Sentinel Filtering:** Replace column-specific NOAA sentinel codes (`999.9`, `99.99`, `99.9`, `-99.9`) in addition to `9999.9` *before* imputation — residual `999.9` and `99.99` codes skewed K-Means Cluster 2, Isolation Forest outliers, and imputed `slp` values.
2. **🔒 Prevent Imputation Leakage:** Place `IterativeImputer` inside each `sklearn.pipeline.Pipeline` so imputation parameters are fit strictly on training folds.
3. **📅 Sort Chronologically Before Lag Creation:** Sort by `['stn', 'date']` *prior* to `.shift(-1)` (currently sorting happens only at the end for rolling features) and verify adjacent rows are strictly 1 calendar day apart.
4. **🎚️ Tune Classification Thresholds:** Use precision–recall curves to raise `rain_drizzle` recall (`0.39`) according to operational false-negative vs. false-alarm cost.
5. **🚀 Feature & Model Upgrades:** Feed engineered features (`temp_range`, `temp_3day_rolling`, yesterday's temperature, station metadata, seasonality), tune Gradient Boosting with more trees, and regularize Random Forest to narrow the train–test gap.

---

## 📝 Published Blog Post

[![Read Blog Post](https://img.shields.io/badge/Read_Full_Blog_Post-Decoding_Weather_Patterns-0284C7?style=for-the-badge&logo=markdown&logoColor=white)](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/main/blog.md)
[![View LinkedIn Post](https://img.shields.io/badge/View_on_LinkedIn-Read_Post-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/feed/update/urn:li:activity:7544367000563818497/)

- **GitHub Blog Post:** https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone/blob/main/blog.md
- **LinkedIn Post:** https://www.linkedin.com/feed/update/urn:li:activity:7544367000563818497/

An accessible, story-driven walkthrough covering real-world motivation, data hygiene discoveries, 5 annotated charts exported from the notebook, everyday analogies, and honest limitations.

---

## 📁 Repository Structure

```text
3rd-semester-ml-capstone/
├── assets/
│   ├── banner.svg                     # Custom header banner
│   └── charts/                        # 5 annotated figures exported from the notebook
│       ├── 01_weather_regimes.png
│       ├── 02_pca_projection.png
│       ├── 03_anomaly_detection.png
│       ├── 04_temperature_forecast_errors.png
│       └── 05_rain_confusion_roc.png
├── blog.md                            # Story-driven, beginner-friendly project blog post
├── README.md                          # Project summary, architecture, results & setup
└── decoding_weather_patterns.ipynb    # Full EDA, cleaning, unsupervised & supervised ML
```

---

## ▶️ Installation & How to Run

### Option A: Google Colab *(Recommended — Zero Local Setup)*

1. Click the **Open In Colab** badge at the top of this README.
2. Run the authentication and setup cells (`google.colab.auth.authenticate_user()` and `!pip install google-cloud-storage`).
3. Ensure access to `gs://my_ml_decoding_weather_patterns/Dataset/noaa - 5000.csv` — or upload a local copy of the CSV and update `data_path` in the notebook.
4. Select **Runtime → Run all** to execute the full pipeline.

### Option B: Local Python / Jupyter Environment

> **Prerequisite:** Python 3.9+ and `git` installed on your machine.

1. **Clone the repository**
   ```bash
   git clone https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone.git
   cd 3rd-semester-ml-capstone
   ```

2. **Create and activate a virtual environment**
   ```bash
   python3 -m venv .venv
   # macOS / Linux:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   *(There is no `requirements.txt` in this repo yet — install the required packages directly:)*
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn google-cloud-storage jupyter
   ```

4. **Configure the dataset path**
   - In `decoding_weather_patterns.ipynb`, skip/remove the Colab-only cells (`from google.colab import auth` and `!pip install google-cloud-storage`).
   - Either authenticate locally with Google Cloud (`gcloud auth application-default login`) or update `data_path` to point to a local copy of `noaa - 5000.csv`:
     ```python
     data_path = "./data/noaa - 5000.csv"
     ```

5. **Launch Jupyter and run the notebook**
   ```bash
   jupyter notebook decoding_weather_patterns.ipynb
   ```
   Then run cells sequentially (`Kernel → Restart & Run All`).

**Core Libraries:** `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `google-cloud-storage` · `jupyter`

---

<div align="center">

[![Back to Top](https://img.shields.io/badge/⬆_Back_to_Top-0F172A?style=flat-square)](#-table-of-contents)
[![Explore Notebook](https://img.shields.io/badge/Explore_Notebook-decoding__weather__patterns.ipynb-0284C7?style=flat-square)](decoding_weather_patterns.ipynb)
[![Connect on LinkedIn](https://img.shields.io/badge/Connect_on_LinkedIn-Michael_Oronsaye-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/michael-oronsaye-370593381/)

</div>
