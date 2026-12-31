# Decoding Weather Patterns: What 5,000 Messy Weather Station Records Taught Me About Real-World Machine Learning

*By [Michael Oronsaye](https://www.linkedin.com/in/michael-oronsaye-370593381/) · 3rd-Semester ML Capstone · [View Notebook on GitHub](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone) · [LinkedIn Post](https://www.linkedin.com/feed/update/urn:li:activity:7544367000563818497/)*

---

## 1. Why Does Predicting Weather Regimes and Anomalies Matter?

Imagine running a regional power grid on a hot summer afternoon. If tomorrow turns out to be 15°F hotter than expected, millions of air conditioners kick on at once—straining power supply, spiking electricity costs, and risking brownouts. Now imagine the opposite problem: a single broken thermometer starts reporting `-99°F` in July, quietly corrupting automated forecasts and triggering false alerts.

That is why **weather regime discovery, anomaly detection, and next-day forecasting** matter so much in the real world:

- **Balancing energy supply and demand:** Knowing tomorrow's temperature band helps utilities plan power generation ahead of peak heating or cooling loads.
- **Catching bad data early:** Real weather stations go offline, drift, or glitch. Spotting unusual readings separates genuine storms from faulty sensors before bad numbers pollute downstream decisions.
- **Preparing for rare events:** Light drizzle or sudden storms happen far less often than dry days, yet missing them carries real operational cost—from flight delays to road safety.

With that motivation, I set out on my 3rd-semester capstone project with a practical question: **How well can we turn messy, real-world NOAA weather station feeds into reliable insights—without hiding the warts?**

---

## 2. Meeting the Data — and Discovering Its Hidden Traps

The dataset contains **5,000 daily weather summaries** collected across **205 monitoring stations** over **8 months (January–August 2025)**, covering temperature, dew point, air pressure, visibility, wind speed, gusts, precipitation, and weather event flags.

At first glance, the dataset looked surprisingly clean—only two metadata columns (`flag_max` at **62.6%** missing and `flag_min` at **72.6%** missing) had obvious blanks (`NaN`). I dropped those two columns right away.

Then came the first real-world surprise: **sentinel placeholder codes**.

> **Everyday analogy:** Think of a grocery cashier who types **`$9,999.99`** whenever a barcode won't scan. Nothing looks "blank" in the spreadsheet—but your average grocery bill suddenly looks ridiculous!

NOAA stations do the same thing using numbers like `999.9`, `9999.9`, and `99.99` to mean *"sensor didn't report."* Auditing the dataset revealed how widespread those hidden placeholders were:

- **Wind gusts (`gust`):** `4,709` of `5,000` rows (**94.2%**) contained placeholder codes.
- **Snow depth (`sndp`):** `4,606` rows (**92.1%**) contained placeholder codes.
- **Sea-level pressure (`slp`) & station pressure (`stp`):** roughly **31%** each (`1,557` and `1,533` rows).
- **Visibility (`visib`):** `1,177` rows (**23.5%**).

In the initial cleaning pass, I replaced `9999.9` with true missing values (`NaN`)—which cleaned `dewp` (`4,765` non-null) and most of `slp` (`3,450` non-null)—and used multivariate imputation (`IterativeImputer`) to fill those gaps using correlated weather and location features. As we're about to see in the charts, though, **the unreplaced `999.9` and `99.99` codes left unmistakable fingerprints behind.**

---

## 3. Exploring Structure Without Labels (Unsupervised Learning)

Before training any model to predict tomorrow's weather, I asked a simpler question: **What natural groups and weird outliers already exist in this data?**

### Grouping Similar Weather Days (K-Means Clustering)

> **Everyday analogy:** Clustering is like dumping a pile of unmarked laundry onto a bed and sorting it into neat stacks by color and fabric—without ever reading a tag. You aren't told what the categories are; you just let similar items naturally land together.

Using five core atmospheric variables (temperature, dew point, pressure, wind speed, and visibility), I grouped the 5,000 observations into **3 weather regimes** using K-Means (`k = 3`, guided by an elbow check across `k = 1..9`).

![Figure 1: Discovered Weather Regimes (Temperature vs Dew Point)](assets/charts/01_weather_regimes.png)

Look how cleanly temperature and dew point march upward together from bottom-left to top-right—warmer air holds more moisture:

- **Regime 0 (Purple):** Cold-to-mild conditions (average `27.6 °F`, dew point `18.2 °F`).
- **Regime 1 (Teal):** Warm, humid days (average `73.7 °F`, dew point `60.7 °F`).
- **Regime 2 (Yellow — barely visible!):** A tiny cluster distorted by placeholder codes (average `wdsp = 999.9`, `visib = 999.9`, and imputed `slp = 3,608.5`).

### Seeing Five Dimensions on One Flat Screen (PCA)

> **Everyday analogy:** Principal Component Analysis (PCA) is like shining a flashlight on a 3D sculpture from the best possible angle so its 2D shadow still preserves nearly all of its recognizable shape.

Compressing five correlated weather features (`temp`, `dewp`, `max`, `min`, `wdsp`) into just **2 principal components** kept **77.92%** of the total information (`PC1: 42.07%`, `PC2: 35.85%`).

![Figure 2: 2D PCA Projection of Correlated Atmospheric Measurements](assets/charts/02_pca_projection.png)

Instead of a broad cloud of weather patterns, nearly all 5,000 days are squished into a tight ribbon in the bottom-left corner—because a handful of extreme placeholder-influenced points shot way out into the upper-right and stretched the entire coordinate frame. **In real-world ML, one distorted axis can hide the subtle story happening inside the other 99% of your data.**

### Catching What Summary Tables Miss (Isolation Forest)

> **Everyday analogy:** Anomaly detection works like spotting someone wearing a heavy winter parka at a sunny beach. You don't need to interview everyone on the sand—an unusual combination stands out in just a couple of yes/no questions.

Using Isolation Forest (set to flag the most unusual ~1%), the algorithm singled out **50 anomalies out of 5,000 records**.

![Figure 3: Anomaly Detection Analysis (Temperature vs Wind Gusts)](assets/charts/03_anomaly_detection.png)

This chart is my favorite reality check in the entire project. Look at that **flat horizontal ceiling straight across `999.9 knots`** at the top—nearly **94.2%** of wind-gust entries sit on that fake ceiling, while actual wind gusts live quietly along the bottom (`~10–60 knots`). Meanwhile, the 50 flagged outliers had an average precipitation (`prcp`) of **`94.01`** compared to **`2.73`** for normal rows—heavily pulled by unreplaced `99.99` precipitation placeholder codes.

**Lesson learned:** Always plot your data. A clean-looking `.info()` table won't shout at you the way a fake ceiling at 999.9 knots does.

---

## 4. Predicting Tomorrow's Temperature (Regression)

Next, I shifted the dataset forward by one row per weather station to predict **tomorrow's mean temperature** (`temp_target`) using nine features from today (`temp`, `max`, `min`, `dewp`, `slp`, `stp`, `visib`, `wdsp`, `mxpsd`). That left **3,802 modeling rows**.

I compared three model families inside leak-resistant scaling pipelines using 5-fold cross-validation (`GridSearchCV`):

| Model Role | Model Family | Best 5-Fold CV RMSE (°F) | vs. Baseline |
| :--- | :--- | ---: | ---: |
| **Linear Baseline** | Ridge (`alpha=0.1`) | `17.761 °F` | — |
| **Tuned Ensemble** | Gradient Boosting (`lr=0.05`, `100 trees`) | `17.067 °F` | `-3.9%` |
| **Tuned Winner** | **Random Forest** (`max_depth=10`, `100 trees`) | **`16.841 °F`** | **`-5.2%`** |

On a separate **80/20 held-out test split**, the winning Random Forest model achieved:

- **Training score:** RMSE = **`10.275 °F`** · R² = **`0.881`** (88.1%)
- **Test score:** RMSE = **`15.707 °F`** · R² = **`0.703`** (70.3%)

> **Everyday analogy (Overfitting):** Think of a student who memorizes last year's practice-test answer key instead of mastering the concepts. They ace the practice run (`Train R² = 0.881`), then dip a bit on the real exam when questions look slightly new (`Test R² = 0.703`). That gap tells us the model has **moderate overfitting**—it learned real weather patterns, but it also memorized some noise.

![Figure 4: Actual vs Predicted Temperature and Residuals Distribution](assets/charts/04_temperature_forecast_errors.png)

Across everyday temperatures (`25–90 °F`), the predictions hug the diagonal line closely, and the residual histogram (right) peaks sharply right around **`0 °F`**—meaning most forecasts are reasonably close. The largest misses happen on rare extreme-cold readings (`-100 °F` to `-25 °F`), where the model predicts warmer than reality because there simply aren't many polar examples to learn from.

---

## 5. Catching Rain & Drizzle When Dry Days Dominate (Classification)

Temperature swings are continuous; **rain and drizzle** (`rain_drizzle`) are yes/no events—and in this stratified test set of **1,000 days**, only **156 days (15.6%)** had rain or drizzle.

That creates a classic trap: **raw accuracy lies on rare events.**

> **Everyday analogy:** Imagine an app that shouts *"No earthquake today!"* every single morning. It would be right **99%+ of the time**—and completely useless. A naive *"No Rain"* baseline on our test set gets **84.4% accuracy** while missing every single rainy day.

To handle that imbalance honestly, I trained a **class-weighted Random Forest Classifier** (`class_weight='balanced'`) and evaluated it with metrics that actually care about catching rain:

- **Precision (`0.73`):** *"When the model says bring an umbrella, how often does it actually rain?"* — **73% of the time.**
- **Recall (`0.39`):** *"Out of all days that actually rained, how many did the model catch?"* — **39% of the time (61 caught, 95 missed).**
- **ROC AUC (`0.867`):** How well the model ranks rainy days ahead of dry days—much better than a `0.500` coin flip.

![Figure 5: Confusion Matrix and ROC Curve for Rain/Drizzle](assets/charts/05_rain_confusion_roc.png)

Out of **1,000 test days**:
- **822** dry days were correctly called dry (True Negatives).
- **22** dry days triggered false rain alarms (False Positives).
- **61** rainy days were caught (True Positives).
- **95** rainy days slipped past undetected (False Negatives).

Even though the model missed 95 rainy days at the default probability cutoff, the strong orange ROC curve (`AUC = 0.867`) tells an encouraging story: **the model knows how to rank rainy risk well.** Simply lowering the alert threshold would let an operator trade a few extra false alarms to catch many more wet days.

---

## 6. Honest Limitations & What Could Be Better

A good data science project doesn't pretend its numbers are spotless—it explains *where* the boundaries are so readers know what to trust:

1. **Dataset scope:** **5,000 daily records** across **205 stations** spanning **8 months (January–August 2025)**—not a full seasonal year (late autumn/early winter is absent). After station-grouped shifting and dropping missing targets, regression trained/tested on **3,802 rows**; the classification evaluation covered **1,000 held-out rows**.
2. **Incomplete sentinel cleaning:** Filtering only `9999.9` missed column-specific placeholders (`999.9`, `99.99`, `99.9`, `-99.9`). Residual sentinels noticeably affected `gust`, `sndp`, `stp`, `visib`, `prcp`, K-Means Cluster 2, PCA scaling, and Isolation Forest flags.
3. **Imputation assumptions & leakage risk:** `IterativeImputer` assumes missing values can be linearly predicted from other columns, and it was fit on the **full dataset before splitting/cross-validation**. In production, imputation belongs strictly *inside* each training fold so test information never leaks backward.
4. **Row ordering for time-shifted targets:** The notebook created `temp_target` using `.shift(-1)` *before* sorting by `['stn', 'date']` (chronological sorting happened later for rolling averages). Multi-day gaps between observations also mean a "shifted" row isn't always strictly 24 hours later.
5. **Class imbalance & overfitting:** Default classification thresholds left `rain_drizzle` recall at **`0.39`**, and Random Forest regression showed a **`0.178` R² gap** between train (`0.881`) and test (`0.703`).

---

## 7. Actionable Conclusions & Next Steps

If I were handing this prototype to a real operations team tomorrow, here is the exact roadmap I would prioritize:

1. **Build a strict sentinel gate before modeling:** Replace every NOAA error code (`99.9`, `999.9`, `9999.9`, `99.99`, `-99.9`) per column before imputing or clustering—and log missing-sensor rates as an automatic equipment-health alert.
2. **Tighten the validation pipeline:** Sort chronologically by `['stn', 'date']`, verify 1-day spacing before shifting targets, and move `IterativeImputer` inside each `Pipeline` / CV fold.
3. **Feed short-term momentum features:** Bring the notebook's engineered metrics—daily temperature range (`max - min`), 3-day rolling averages, and extreme swing flags—plus lagged *yesterday's* temperature directly into the forecasting models.
4. **Tune for the real-world cost of mistakes:** For precipitation warnings, pick a decision threshold using precision–recall curves rather than sticking to `0.50`—and regularize Random Forest / expand Gradient Boosting iterations to shrink the train–test gap.

Real-world machine learning is rarely about discovering a magical algorithm. More often, it's about **respecting messy data, checking your plots honestly, and knowing exactly what to fix next.**

---

*Want to explore the full notebook, baseline-vs-tuned tables, and setup instructions? Check out the repository on GitHub: [m21classic2105-cyber/3rd-semester-ml-capstone](https://github.com/m21classic2105-cyber/3rd-semester-ml-capstone).*
