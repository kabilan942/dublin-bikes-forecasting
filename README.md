# Multi-Horizon Bicycle Availability Forecasting and Shortage Risk Prediction

### A Comparative Study of the Dublin Bikes Network

**Advanced Machine Learning Course Project**

ESSEC Business School & CentraleSupélec  
Master in Data Science and Business Analytics

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006600?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square)
![Optuna](https://img.shields.io/badge/Optuna-0057B8?style=flat-square)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-222222?style=flat-square&logo=github&logoColor=white)

---

## 1. Project overview

**How far ahead can a customer reliably predict bicycle availability, and when should they expect a shortage?**

This project investigates the application of supervised and unsupervised machine learning, deep learning and pretrained forecasting models to bicycle availability prediction across the Dublin Bikes network.

Using a historical dataset of approximately **7.77 million observations across 115 bicycle stations**, I developed a reproducible experimental pipeline covering data acquisition, preprocessing, exploratory analysis, feature engineering, model optimisation and evaluation.

The study investigates three complementary problems.

* **Multi-horizon forecasting** — Comparing conventional machine learning, deep learning and pretrained forecasting models across five prediction horizons.
* **Network-wide forecasting** — Investigating whether stations benefit from sharing information through global and behavioural cluster-specific models.
* **Shortage risk prediction** — Evaluating whether dedicated classification models can identify bicycle shortages more effectively than regression-based forecasts.

The experiments were conducted sequentially, with observations from earlier experiments motivating subsequent modelling decisions.

### Quick access

| Resource | Link |
|---|---|
| 🗺️ Interactive forecasting map | [Explore Dublin Bikes Map](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html) |
| 📊 Consolidated experimental results | [View Results](results/analysis/) |
| 📁 Historical and processed datasets | [Explore Data](data/) |
| 📓 Implementation notebooks | [Browse Notebooks](notebooks/) |
| 🚀 Reproduce results without retraining | [Open Results Analysis in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb) |
| 📈 All experimental outputs | [Browse Experimental Outputs](results/) |
| 🌐 Original data source | [Smart Dublin](https://data.smartdublin.ie/dataset/dublinbikes-api/resource/6b2e97bd-3221-40a0-bb76-54c473a91b11) |

---

## 2. Project at a glance

| Attribute | Details |
|---|---|
| Historical observations | **7,772,611** |
| Bicycle stations | **115** |
| Historical coverage | 13 months |
| Observation period | 1 October 2025 – 31 October 2026 |
| Original granularity | 5 minutes |
| Modelling granularity | 30 minutes |
| Forecast horizons | 30 min, 1 h, 3 h, 6 h, 24 h |
| Primary case study | Station 5 — Charlemont Place |
| Station 5 forecasting configurations | 16 |
| Station 5 model–horizon comparisons | 80 |
| Conventional ML forecasting features | 32 |
| Additional classification features | 8 |
| Station clustering features | 15 |
| Conventional ML Optuna trials | 500 |
| Conventional ML tuning fits | 2,000 |
| Clustering algorithms | 2 |
| Network forecasting strategies | 4 |
| Validation strategy | Four expanding windows |
| Final test period | October 2026 |
| Stations evaluated during testing | 113 |
| Implementation notebooks | 9 |
| Interactive visualisation | GitHub Pages |

### Machine learning techniques

| Learning paradigm | Application |
|---|---|
| Supervised regression | Bicycle availability forecasting |
| Unsupervised learning | Behavioural station clustering |
| Binary classification | Bicycle shortage prediction |
| Deep learning | Multi-horizon sequence forecasting |
| Pretrained forecasting | Zero-shot and retrieval-augmented forecasting |
| Hyperparameter optimisation | Optuna-based model selection |
| Explainable machine learning | Permutation feature importance |

---

## 3. Interactive forecasting map

[![Explore Interactive Map](https://img.shields.io/badge/Explore_Interactive_Dublin_Map-Open_Map-148F77?style=for-the-badge&logo=googlemaps&logoColor=white)](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html)

The interactive map visualises forecasting performance across all 113 Dublin Bikes stations with observed October 2026 targets.

Readers can explore how the best-performing forecasting strategy varies geographically and across prediction horizons.

### How to use the map

1. Select a forecasting horizon from the control panel.
2. Explore the geographical distribution of model performance.
3. Hover over a station to identify its best-performing strategy.
4. Click a station to compare the MAE of all four approaches.
5. Switch horizons to investigate how model rankings change.

### Map legend

| Marker colour | Best-performing approach |
|---|---|
| 🟣 Purple | Persistence |
| 🔵 Blue | Global LightGBM |
| 🟠 Orange | Cluster-specific LightGBM |
| 🟢 Green | Local LightGBM |
| ⚪ Grey | Tie |

Each station popup displays its individual model performance and the reduction in MAE relative to persistence.

> The map illustrates historical out-of-sample forecasting performance during October 2026. Station colours represent the lowest observed test MAE at each horizon. The map does not display live bicycle availability.

[Explore the interactive map](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html) · [View station-level results](results/analysis/station_scores.csv)

---

## 4. Table of contents

- [1. Project overview](#1-project-overview)
- [2. Project at a glance](#2-project-at-a-glance)
- [3. Interactive forecasting map](#3-interactive-forecasting-map)
- [5. Problem statement and motivation](#5-problem-statement-and-motivation)
- [6. Research questions](#6-research-questions)
- [7. Key findings](#7-key-findings)
- [8. Experimental workflow](#8-experimental-workflow)
- [9. Dataset construction and data quality](#9-dataset-construction-and-data-quality)
- [10. Data preprocessing](#10-data-preprocessing)
- [11. Exploratory data analysis](#11-exploratory-data-analysis)
- [12. Feature engineering](#12-feature-engineering)
- [13. Experimental design and evaluation](#13-experimental-design-and-evaluation)
- [14. Experiment 1 — Multi-horizon forecasting](#14-experiment-1--multi-horizon-forecasting)
- [15. Experiment 2 — Network-wide forecasting](#15-experiment-2--network-wide-forecasting)
- [16. Experiment 3 — Shortage risk classification](#16-experiment-3--shortage-risk-classification)
- [17. Overall conclusions](#17-overall-conclusions)
- [18. Limitations](#18-limitations)
- [19. Technology stack](#19-technology-stack)
- [20. Repository structure](#20-repository-structure)
- [21. Running the project and reproducibility](#21-running-the-project-and-reproducibility)
- [22. Experimental results directory](#22-experimental-results-directory)
- [23. Author and acknowledgements](#23-author-and-acknowledgements)

---

## 5. Problem statement and motivation

Bicycle-sharing systems provide an accessible and sustainable means of urban transportation. However, uncertainty regarding bicycle availability can discourage customers from relying on these systems, particularly when planning journeys in advance.

Although real-time availability information helps customers identify nearby bicycles, it provides limited information about future availability.

A customer observing five available bicycles at a station may still encounter an empty station upon arrival.

This motivates several practical questions.

* Can a customer reliably plan a journey 30 minutes in advance?
* How accurate are predictions for an evening return journey?
* Is it possible to forecast bicycle availability for the following day?
* Should customers receive a warning when a station is likely to experience a shortage?

### Why conventional forecasting accuracy may be insufficient

Consider the following two predictions.

| Scenario | Actual bicycles | Predicted bicycles | Absolute error |
|---|---:|---:|---:|
| A | 20 | 21 | 1 |
| B | 2 | 3 | 1 |

Both predictions produce an identical absolute error.

However, if customers are warned whenever availability falls to two bicycles or fewer, the second prediction fails to issue a potentially important warning.

This distinction motivates the investigation of shortage prediction as a separate classification problem.

The project therefore evaluates both numerical forecasting accuracy and the practical usefulness of predictions for customer journey planning.

---

## 6. Research questions

### RQ1 — Multi-horizon forecasting

**How accurately can machine learning models forecast station-level bicycle availability across multiple time horizons, and do more complex architectures provide additional predictive benefits?**

The first experiment investigates:

* How forecasting accuracy deteriorates as the prediction horizon increases.
* When machine learning models improve upon persistence.
* Whether hyperparameter optimisation consistently improves performance.
* Whether deep learning architectures outperform conventional machine learning.
* Whether pretrained forecasting models can generalise to bicycle inventory forecasting.

**Relevant notebooks**

[02 — ML Forecasting](notebooks/02_ml_forecasting.ipynb) · [03 — Deep Learning and Kumo](notebooks/03_deep_learning_kumo.ipynb)

### RQ2 — Information sharing

**How does the degree of information sharing between bicycle stations influence forecasting performance and computational efficiency?**

The second experiment investigates:

* Whether stations exhibit distinct behavioural patterns.
* Whether unsupervised clustering identifies meaningful station groups.
* Whether a single global model can capture station-specific behaviour.
* Whether cluster-specific models improve forecasting.
* Whether independently trained local models justify their additional computational and operational requirements.

**Relevant notebooks**

[04 — Station Clustering](notebooks/04_station_clustering.ipynb) · [05 — Network Forecasting](notebooks/05_network_forecasting.ipynb) · [05b — Local Forecasting](notebooks/05b_local_forecasting.ipynb)

### RQ3 — Shortage detection

**Can dedicated classification models improve shortage detection compared with thresholding regression forecasts, and what trade-offs arise from additional false alarms?**

The final experiment investigates:

* Whether accurate regression models detect low-availability situations.
* How class imbalance affects shortage prediction.
* Whether class weighting and threshold optimisation improve recall.
* How the trade-off between missed shortages and false alarms changes across horizons.

**Relevant notebook**

[06 — Shortage Classification](notebooks/06_shortage_classification.ipynb)

---

## 7. Key findings

### 7.1 Forecasting accuracy depended on the prediction horizon

Among the models selected through validation, XGBoost achieved the lowest October MAE at 30 minutes and one hour.

At 30 minutes, XGBoost reduced MAE from **2.053 to 1.693 bicycles**, representing an improvement of approximately **17.5%** over persistence.

Neural networks provided small additional improvements at longer horizons.

| Forecast horizon | Best among validation-selected models | Test MAE |
|---|---|---:|
| 30 minutes | XGBoost | **1.693** |
| 1 hour | XGBoost | **2.452** |
| 3 hours | TCN | **3.714** |
| 6 hours | TCN | **4.766** |
| 24 hours | LSTM | **6.045** |

Both Kumo forecasting variants produced higher MAE than the selected conventional machine learning model at every horizon.

### 7.2 Local models achieved the lowest network-wide error

K-Means identified two behavioural clusters containing 64 and 51 stations.

Cluster-specific LightGBM improved upon global LightGBM across all five horizons.

Local models achieved the lowest October macro MAE at every horizon.

* At one hour, local models achieved the lowest error at **101 of 113 stations**.
* Local models reduced one-hour MAE by approximately **9.5%** relative to the global model.
* At 24 hours, the advantage of local modelling over clustering narrowed to **0.006 bicycles**.

Cluster-specific forecasting therefore offered a competitive day-ahead alternative with substantially fewer models to maintain.

### 7.3 Classification substantially improved shortage detection

Despite achieving an R² of 0.961 at 30 minutes, XGBoost missed more than half of the observed shortage intervals.

Dedicated classification substantially improved detection.

| Metric at 30 minutes | Regression | Classification |
|---|---:|---:|
| Actual shortage intervals | 195 | 195 |
| Correctly detected shortages | 89 | **170** |
| Missed shortages | 106 | **25** |
| Recall | 45.6% | **87.2%** |
| Miss rate | 54.4% | **12.8%** |
| F₂ score | 0.505 | **0.814** |
| False alarms | **12** | 94 |

Classification detected 81 additional shortage intervals at the cost of 82 additional false alarms.

This trade-off became less favourable as the forecasting horizon increased.

---

## 8. Experimental workflow

The project follows a sequential experimental design. Findings from each stage informed the subsequent research direction.

```mermaid
flowchart TD
    A["Historical Dublin Bikes observations"] --> B["Data validation and consolidation"]
    B --> C["30-minute aggregation and EDA"]
    C --> D["Feature engineering"]

    D --> E["RQ1: Station 5 forecasting"]
    E --> F["Conventional ML"]
    E --> G["LSTM and TCN"]
    E --> H["Kumo Zero-Shot and DARR"]

    F --> I["Multi-horizon evaluation"]
    G --> I
    H --> I

    I --> J["Competitive untuned LightGBM"]
    I --> K["Poor shortage detection"]

    C --> L["Behavioural station profiles"]
    L --> M["K-Means and hierarchical clustering"]

    J --> N["RQ2: Network forecasting"]
    M --> N

    N --> O["Global, cluster and local models"]

    K --> P["RQ3: Shortage classification"]
    P --> Q["Class weighting and threshold optimisation"]

    O --> R["Consolidated results"]
    Q --> R
    I --> R

    R --> S["Performance analysis and interactive map"]
```

### How the experiments evolved

| Observation | Subsequent decision |
|---|---|
| Recurring daily and weekly patterns | Introduce calendar and historical features |
| Competitive performance from untuned LightGBM | Use fixed LightGBM configurations for network forecasting |
| Different occupancy patterns across stations | Investigate behavioural clustering |
| Cluster models improved on global forecasting | Evaluate independent local models |
| Strong regression accuracy but frequent missed shortages | Reformulate shortage detection as binary classification |
| Large differences in precision and recall | Investigate class weighting and decision thresholds |

---

## 9. Dataset construction and data quality

### 9.1 Data source

The historical observations originate from the Dublin Bikes dataset made available through Smart Dublin.

[Original dataset and licence information](https://data.smartdublin.ie/dataset/dublinbikes-api/resource/6b2e97bd-3221-40a0-bb76-54c473a91b11)

The observations describe station-level bicycle inventory at approximately five-minute granularity.

### 9.2 Dataset construction

I independently identified the historical data source and designed a reproducible data acquisition and preprocessing pipeline to construct the dataset used throughout this project.

The process involved:

* Retrieving historical station observations through an API.
* Consolidating observations across multiple dates.
* Validating station identifiers and timestamps.
* Checking inventory values against station capacity.
* Identifying duplicate observations and missing intervals.
* Constructing regular station-level time series.
* Generating modelling-ready datasets.
* Publishing the prepared datasets for reproducibility.

The resulting dataset contains **7,772,611 historical observations across 115 stations**.

### 9.3 Dataset inventory

| File | Description |
|---|---|
| [network_5min.parquet](data/network_5min.parquet) | Consolidated historical five-minute station observations |
| [network_30min.parquet](data/network_30min.parquet) | Processed half-hour network dataset |
| [station5_30min.csv](data/station5_30min.csv) | Station 5 dataset for regression, deep learning and classification |
| [station_locations.csv](data/metadata/station_locations.csv) | Station names and geographical coordinates |
| [Historical retrieval notebook](notebooks/00_historical_data_retrieval.ipynb) | Original data retrieval, validation and raw archive construction |

[Browse all available datasets](data/)

<details>
<summary><strong>9.4 Data dictionary</strong></summary>

| Variable | Description |
|---|---|
| `station_id` | Unique bicycle station identifier |
| `last_reported` | Observation or aggregated interval timestamp |
| `num_bikes_available` | Number of bicycles available |
| `num_docks_available` | Number of available docking spaces |
| `capacity` | Reported station capacity |
| `readings` | Number of retained observations contributing to a half-hour interval |
| `data_presence` | Indicator identifying whether an interval contains genuine observations |
| `name` | Station name |
| `lat` | Station latitude |
| `lon` | Station longitude |

The processed datasets preserve observation coverage and missingness information so that downstream experiments can distinguish observed inventory from estimated inputs.

</details>

### 9.5 Data quality and coverage

The original five-minute dataset contained no null values in its five input fields. However, missing observations were identifiable only after constructing a regular time grid.

| Scope | Scheduled half-hours | Observed | Missing | Coverage |
|---|---:|---:|---:|---:|
| Entire network | 2,185,805 | 2,106,284 | 79,521 | 96.36% |
| Station 5 | 19,007 | 18,405 | 602 | 96.83% |

Station 5 contained ten separate gaps.

The longest gap accounted for 562 missing half-hour observations, representing approximately 93.4% of all missing Station 5 intervals.

Simply carrying forward the last available observation would have repeated a single inventory value for nearly 12 days.

This motivated the use of historical weekday and time-specific imputation.

### 9.6 Why this dataset is suitable for machine learning

The dataset presents several useful characteristics for applied machine learning research.

* **High temporal resolution** provides detailed historical information.
* **Network-wide coverage** supports comparisons of shared and independent models.
* **Recurring temporal patterns** support time-series feature engineering.
* **Behavioural differences between stations** motivate unsupervised learning.
* **Infrequent shortage situations** introduce a realistic class imbalance problem.
* **Missing observations and irregular reporting** introduce practical data quality challenges.

The same dataset supports multiple learning paradigms within a single customer-oriented application.

---

## 10. Data preprocessing

### 10.1 Temporal aggregation

Historical observations were aggregated into 30-minute intervals.

Only 5.1% of observed half-hours contained six readings, while 52.4% contained three readings.

Requiring six complete observations would therefore discard a substantial proportion of the available history.

The preprocessing pipeline uses the mean of valid readings within each half-hour interval, rounded down to a whole bicycle count.

<details>
<summary><strong>Illustrative aggregation example</strong></summary>

Consider the following observations for a single station.

| Timestamp | Available bicycles |
|---|---:|
| 08:05 | 10 |
| 08:10 | 9 |
| 08:15 | 8 |
| 08:20 | 8 |
| 08:25 | 7 |
| 08:30 | 7 |

The interval ending at 08:30 contains the observations after 08:00 through 08:30.

$$
\bar{x} = \frac{10+9+8+8+7+7}{6} = 8.167
$$

$$
y = \lfloor 8.167 \rfloor = 8
$$

The resulting half-hour record contains:

| Interval ending | Available bicycles | Readings | Data present |
|---|---:|---:|---|
| 08:30 | 8 | 6 | True |

Bike and dock counts are averaged and rounded down independently. The last reported capacity within the interval is retained.

</details>

Aggregation reduces computational requirements and smooths short-lived inventory fluctuations. The resulting target describes availability across a half-hour interval.

### 10.2 Missing value handling

The preprocessing pipeline distinguishes genuine zero availability from missing observations.

| Situation | Interpretation |
|---|---|
| Observed count of zero | The station reported no bicycles |
| Missing observation | Actual inventory is unknown |
| Imputed input | Estimated historical inventory used to construct predictors |
| Missing target | Excluded from supervised training and evaluation |

Missing historical inputs are estimated using a hierarchical strategy.

1. Historical mean for the same station, weekday and half-hour.
2. Historical mean for the same station and half-hour across weekdays.
3. Overall historical station mean.

<details>
<summary><strong>Why use historical weekday and time-specific imputation?</strong></summary>

Consider a missing observation at 08:30 on a Tuesday.

The historical availability of a station at 08:30 on previous Tuesdays may provide a more representative estimate than its overall mean, particularly when commuter-related patterns are strong.

This strategy preserves recurring temporal structure and avoids extending a single observation across long reporting gaps.

Imputation statistics are calculated using eligible historical information within the corresponding experimental split.

</details>

### 10.3 Preventing temporal leakage

The experiments follow several safeguards.

* Chronological training, validation and test partitions.
* Historical features constructed using information available at the forecast origin.
* Training labels restricted to those available by the prediction cutoff.
* Imputation statistics estimated from eligible historical observations.
* Behavioural station profiles constructed before network validation.
* Hyperparameters and classification thresholds selected using validation data.
* Evaluation restricted to genuinely observed target values.

Forecasts are generated throughout the test period, including situations where historical inputs require imputation.

---

## 11. Exploratory data analysis

The exploratory analysis investigates how bicycle availability changes over time and whether stations exhibit predictable behavioural patterns.

[Explore Notebook 01 in Google Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/01_preprocessing_and_eda.ipynb)

### 11.1 Why Station 5?

Station 5, located at Charlemont Place, contained 81,442 historical observations and demonstrated clear recurring availability patterns.

Its relatively extensive reporting coverage made it suitable for detailed experimentation.

All 1,488 October 2026 test intervals at Station 5 contained observed availability values, allowing consistent evaluation across forecast horizons.

### 11.2 Intraday and weekly patterns

The exploratory analysis identified several recurring characteristics.

* Pronounced weekday morning declines in bicycle availability.
* Recovery during evening hours.
* Particularly strong morning declines from Tuesday to Thursday.
* Different availability patterns on Mondays.
* More gradual Saturday changes.
* Relatively stable average Sunday availability.

On 1 October 2025, Station 5 reached zero availability during several half-hour intervals before recovering to 40 bicycles at 22:00.

This illustrates how quickly an initially well-stocked station can experience shortages.

### 11.3 Implications for modelling

| Exploratory observation | Modelling decision |
|---|---|
| Strong short-term inventory dependence | Lag features and persistence baseline |
| Recurring daily patterns | Cyclical time-of-day encoding |
| Differences between weekdays | One-hot weekday encoding |
| Weekend-specific behaviour | Weekend indicator |
| Morning and evening commuting patterns | Peak-hour interaction features |
| Recent availability fluctuations | Rolling statistics |
| Differences across stations | Behavioural clustering |
| Infrequent shortage situations | Class weighting and threshold optimisation |

<details>
<summary><strong>Available exploratory visualisations</strong></summary>

Notebook 01 contains the following visual analyses:

* Geographical distribution of Dublin Bikes stations.
* Daily bicycle availability.
* Monthly average availability profiles.
* Average availability by weekday.
* One-week availability time series.
* Missing-data coverage.
* Historical weekday and half-hour imputation profiles.

[View preprocessing and EDA notebook](notebooks/01_preprocessing_and_eda.ipynb)

The observed patterns are consistent with recurring travel behaviour. Inventory measurements alone cannot establish the exact causes of changes in bicycle availability.

</details>

---

## 12. Feature engineering

The conventional Station 5 forecasting models use 32 predictors.

| Feature group | Number of features |
|---|---:|
| Current availability | 1 |
| Historical lags | 6 |
| Rolling statistics | 6 |
| Observation coverage | 2 |
| Calendar features | 17 |
| **Total** | **32** |

Eight additional features are introduced for shortage classification.

<details>
<summary><strong>12.1 Current availability and lag features</strong></summary>

| Feature | Interpretation |
|---|---|
| `current_availability` | Latest available inventory estimate |
| `lag_30min` | Availability 30 minutes earlier |
| `lag_1hr` | Availability one hour earlier |
| `lag_2hr` | Availability two hours earlier |
| `lag_6hr` | Availability six hours earlier |
| `lag_24hr` | Availability at the same time one day earlier |
| `lag_1week` | Availability at the same time one week earlier |

Short-term lags capture recent inventory dynamics. Daily and weekly lags provide information about recurring availability patterns.

</details>

<details>
<summary><strong>12.2 Rolling statistics</strong></summary>

| Feature | Information captured |
|---|---|
| `rolling_mean_1hr` | Recent average availability |
| `rolling_mean_3hr` | Medium-term availability |
| `rolling_mean_24hr` | Recent daily inventory level |
| `rolling_std_2hr` | Short-term volatility |
| `rolling_min_3hr` | Recent minimum inventory |
| `rolling_max_3hr` | Recent maximum inventory |

Two stations with identical current inventory may have experienced very different recent movements. Rolling statistics provide information about these differences.

</details>

<details>
<summary><strong>12.3 Calendar features</strong></summary>

Calendar features describe the forecast target timestamp in Dublin local time.

| Feature | Representation | Count |
|---|---|---:|
| Hour sine and cosine | Cyclical time of day | 2 |
| Day of week | Monday–Sunday one-hot encoding | 7 |
| Weekend | Saturday or Sunday | 1 |
| Morning peak | 07:00–09:00 | 1 |
| Evening peak | 16:00–19:00 | 1 |
| Midday | 09:00–15:00 | 1 |
| Weekday morning peak | Weekday × morning peak | 1 |
| Weekday evening peak | Weekday × evening peak | 1 |
| Week sine and cosine | Cyclical position within the week | 2 |
| **Total** | | **17** |

Cyclical encoding preserves the relationship between nearby times across midnight.

$$
hour_{sin} = \sin\left(\frac{2\pi h}{24}\right)
$$

$$
hour_{cos} = \cos\left(\frac{2\pi h}{24}\right)
$$

Here, $h$ represents the fractional hour of the forecast target.

Weekly cyclical features use the corresponding position within a 168-hour week.

</details>

<details>
<summary><strong>12.4 Observation quality features</strong></summary>

| Feature | Interpretation |
|---|---|
| `observed_fraction_3hr` | Proportion of genuine observations in the previous three hours |
| `observed_fraction_24hr` | Proportion of genuine observations in the previous 24 hours |

These features allow models to account for the difference between complete recent inventory histories and histories containing substantial imputation.

</details>

<details>
<summary><strong>12.5 Behavioural clustering features</strong></summary>

Fifteen station-level features describe inventory behaviour relative to station capacity.

| Feature | Interpretation |
|---|---|
| `mean_occupancy` | Average proportion of capacity occupied |
| `weekend_weekday_gap` | Difference between weekend and weekday occupancy |
| `weekday_overnight` | Typical weekday overnight occupancy |
| `weekday_morning` | Typical weekday morning occupancy |
| `weekday_midday` | Typical weekday midday occupancy |
| `weekday_evening` | Typical weekday evening occupancy |
| `weekend_midday` | Typical weekend midday occupancy |
| `weekend_evening` | Typical weekend evening occupancy |
| `morning_change` | Typical morning occupancy movement |
| `evening_change` | Typical evening occupancy movement |
| `mean_daily_range` | Average within-day occupancy range |
| `mean_abs_change_30min` | Typical magnitude of half-hour changes |
| `same_slot_variability` | Variability at recurring time slots |
| `low_frequency` | Frequency of occupancy at or below 10% |
| `high_frequency` | Frequency of occupancy at or above 90% |

The features are standardised before clustering.

Capacity-normalised occupancy allows stations of different sizes to be compared on a common scale.

</details>

<details>
<summary><strong>12.6 Additional shortage classification features</strong></summary>

| Feature | Interpretation |
|---|---|
| `low_now` | Whether the current inventory estimate is at or below the shortage threshold |
| `margin` | Current availability minus the shortage threshold |
| `low_run_slots` | Consecutive observed low-availability intervals |
| `low_fraction_3h` | Recent three-hour shortage frequency |
| `low_fraction_24h` | Recent 24-hour shortage frequency |
| `hours_since_low` | Time elapsed since the last observed shortage |
| `depletion_1h` | Reduction in bicycle availability over the previous hour |
| `origin_observed` | Whether the forecast-origin inventory was genuinely observed |

The classification models therefore use 40 predictors, combining 32 forecasting features with eight shortage-specific features.

</details>

---

## 13. Experimental design and evaluation

### 13.1 Forecasting horizons

Five forecasting horizons represent different customer planning requirements.

| Horizon | Half-hour steps | Illustrative customer use case |
|---|---:|---|
| 30 minutes | 1 | Immediate journey planning |
| 1 hour | 2 | Upcoming departure |
| 3 hours | 6 | Planning a later journey |
| 6 hours | 12 | Planning a return commute |
| 24 hours | 48 | Next-day travel planning |

A forecast is generated every 30 minutes.

### 13.2 Expanding-window validation

Random train-test splitting would allow future observations to influence historical predictions.

The project therefore uses four expanding validation windows followed by a fixed October 2026 evaluation period.

| Window | Development history before label cutoff | Validation period |
|---|---|---|
| 1 | October 2025 – May 2026 | June 2026 |
| 2 | October 2025 – June 2026 | July 2026 |
| 3 | October 2025 – July 2026 | August 2026 |
| 4 | October 2025 – August 2026 | September 2026 |
| Final evaluation | October 2025 – September 2026 | October 2026 |

The available training history expands after each validation month.

<details>
<summary><strong>Forecast-origin and label cutoff explanation</strong></summary>

For a forecast made at time $t$ with horizon $h$, the target is:

$$
y_{t+h}
$$

The model may only use information available at time $t$.

For example, predicting availability at 00:00 on 1 October with a 24-hour horizon requires issuing the forecast at 00:00 on 30 September.

Training labels occurring after that forecast origin cannot contribute to that fit.

The expanding-window implementation applies the appropriate forecast-origin cutoffs. Historical inputs continue to update as new observations become available.

</details>

### 13.3 Persistence baseline

Persistence assumes that future availability remains equal to current availability.

$$
\hat{y}_{t+h}=y_t
$$

If a station currently contains ten bicycles, persistence predicts ten bicycles for every subsequent forecast horizon.

This is a particularly useful benchmark because bicycle inventory frequently changes gradually over short intervals.

### 13.4 Evaluation metrics

| Task | Primary metrics |
|---|---|
| Station-level regression | MAE, RMSE, R² |
| Network forecasting | Macro MAE, Micro MAE, normalised MAE |
| Clustering | Silhouette, Davies–Bouldin, Calinski–Harabasz |
| Cluster stability | Adjusted Rand Index |
| Shortage classification | Average precision, F₂, precision, recall and miss rate |

<details>
<summary><strong>Evaluation metric definitions and mathematical formulations</strong></summary>

#### Mean Absolute Error

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE measures the average absolute forecasting error in bicycles.

It is the primary regression metric because a result such as 1.7 bicycles of error has a direct practical interpretation.

#### Root Mean Squared Error

$$
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

RMSE places greater emphasis on large forecasting errors.

#### Coefficient of determination

$$
R^2=1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}
$$

R² measures predictive performance relative to a constant prediction based on the evaluation sample mean.

#### Macro MAE

$$
Macro\ MAE=\frac{1}{S}\sum_{s=1}^{S}MAE_s
$$

Every evaluated station receives equal weight.

#### Micro MAE

Micro MAE combines all observed station–time prediction errors before calculating the average.

Stations with more observed targets contribute more heavily.

#### Silhouette score

$$
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
$$

Where:

* $a(i)$ is the average distance to observations within the same cluster.
* $b(i)$ is the smallest average distance to another cluster.

Higher scores indicate stronger separation and cohesion.

#### Precision

$$
Precision=\frac{TP}{TP+FP}
$$

The proportion of issued shortage warnings that correspond to genuine shortages.

#### Recall

$$
Recall=\frac{TP}{TP+FN}
$$

The proportion of genuine shortages successfully identified.

#### F₂ score

$$
F_2=\frac{5 \times Precision \times Recall}{4 \times Precision+Recall}
$$

F₂ assigns greater importance to recall, reflecting the priority of detecting genuine shortages.

#### Average precision

Average precision summarises the precision–recall relationship across decision thresholds.

It evaluates how effectively a model ranks shortage situations.

#### Miss rate

$$
Miss\ Rate=\frac{FN}{TP+FN}
$$

The proportion of genuine shortages that the warning system fails to identify.

</details>

### 13.5 Hyperparameter optimisation

Optuna's Tree-structured Parzen Estimator (TPE) was used to explore model-specific hyperparameter configurations.

For the conventional Station 5 regression experiment:

| Configuration | Value |
|---|---:|
| Tunable model families | 5 |
| Forecast horizons | 5 |
| Independent Optuna studies | 25 |
| Trials per study | 20 |
| Total trials | 500 |
| Validation folds per trial | 4 |
| Total tuning fits | 2,000 |

These counts exclude default-model evaluation, final refitting, deep learning and classification optimisation.

<details>
<summary><strong>Hyperparameter search spaces</strong></summary>

| Model | Parameters explored |
|---|---|
| Ridge | Regularisation strength |
| Lasso | Regularisation strength |
| Random Forest | Number of trees, maximum depth, minimum leaf size, feature fraction |
| XGBoost | Number of trees, depth, learning rate, feature sampling, row sampling and regularisation |
| LightGBM | Number of trees, depth, learning rate, leaf count, minimum child samples and regularisation |
| LSTM | Lookback length, hidden width, dropout, learning rate and epochs |
| TCN | Lookback length, network width, dropout, learning rate and epochs |
| Kumo DARR | Direct forecast weight, neighbour count and retrieval temperature |

The conventional regression objective minimises equally weighted mean validation MAE.

The classification objective maximises mean validation average precision.

The network-wide LightGBM experiments use a fixed configuration to allow a controlled comparison of information-sharing strategies.

</details>

---

## 14. Experiment 1 — Multi-horizon forecasting

### 14.1 Objective

The first experiment evaluates how predictive performance changes with forecast horizon and whether more complex model architectures provide additional benefits.

Station 5 was used for extensive benchmarking before extending the project to the entire network.

### 14.2 Models evaluated

| Model family | Models | Motivation |
|---|---|---|
| Baseline | Persistence | Measure the value of historical modelling |
| Linear regression | Ordinary Least Squares | Establish a linear benchmark |
| Regularised regression | Ridge, Lasso | Investigate regularisation and feature dependence |
| Ensemble learning | Random Forest | Capture nonlinear relationships and interactions |
| Gradient boosting | XGBoost, LightGBM | Learn complex relationships from engineered features |
| Recurrent neural network | LSTM | Learn sequential dependencies |
| Temporal convolution | TCN | Learn temporal patterns using convolutional filters |
| Pretrained forecasting | NVIDIA Kumo Zero-Shot | Evaluate pretrained forecasting without task-specific training |
| Retrieval-augmented forecasting | NVIDIA Kumo DARR | Incorporate similar historical sequences |

The experiment compares 16 configurations across five horizons, yielding 80 model–horizon combinations.

<details>
<summary><strong>Deep learning and pretrained forecasting methodology</strong></summary>

#### LSTM

Long Short-Term Memory networks use recurrent connections and gating mechanisms to retain information across sequential observations.

#### TCN

Temporal Convolutional Networks use causal temporal convolutions to capture dependencies across multiple time scales.

#### NVIDIA Kumo Zero-Shot

The pretrained model generates forecasts directly from historical sequences without task-specific gradient updates.

#### NVIDIA Kumo DARR

The retrieval-augmented configuration combines direct pretrained forecasts with outcomes from similar historical sequences.

Historical neighbours must have observable outcomes available before the relevant forecasting cutoff.

#### Optimisation

* LSTM — 10 Optuna trials.
* TCN — 10 Optuna trials.
* Kumo DARR — 20 Optuna trials.
* Kumo Zero-Shot — Frozen pretrained inference.

The sequence models jointly predict all five horizons.

Their common 24-hour training cutoff means conventional horizon-specific regressors can access slightly more recent training labels at shorter horizons. October evaluation target times remain identical.

</details>

### 14.3 Forecasting performance

![Station 5 forecasting accuracy across five prediction horizons](results/analysis/01_station5.png)

The following table compares persistence against the conventional and neural models selected using validation performance.

| Horizon | Persistence | Selected ML model | ML MAE | Selected neural model | Neural MAE |
|---|---:|---|---:|---|---:|
| 30 min | 2.053 | XGBoost | **1.693** | LSTM | 1.952 |
| 1 h | 3.357 | XGBoost | **2.452** | LSTM | 2.602 |
| 3 h | 6.962 | XGBoost | 3.788 | TCN | **3.714** |
| 6 h | 11.256 | XGBoost | 4.792 | TCN | **4.766** |
| 24 h | 9.370 | Random Forest | 6.177 | LSTM | **6.045** |

All values represent October 2026 MAE in bicycles. Lower values indicate better performance.

<details>
<summary><strong>Complete comparison of all 16 forecasting configurations</strong></summary>

| Model | 30 min | 1 h | 3 h | 6 h | 24 h |
|---|---:|---:|---:|---:|---:|
| Persistence | 2.053 | 3.357 | 6.962 | 11.256 | 9.370 |
| Linear Regression | 2.053 | 3.315 | 6.006 | 7.343 | 7.320 |
| Ridge | 2.053 | 3.315 | 6.006 | 7.343 | 7.320 |
| Lasso | 2.738 | 4.006 | 6.734 | 8.341 | 7.995 |
| Random Forest | 1.877 | 2.602 | 3.865 | 5.026 | 6.814 |
| XGBoost | 1.814 | 2.564 | 3.983 | 5.112 | 6.880 |
| LightGBM | **1.692** | 2.456 | 3.811 | 4.877 | 6.554 |
| Ridge (Optuna) | 2.053 | 3.315 | 6.006 | 7.343 | 7.320 |
| Lasso (Optuna) | 2.052 | 3.315 | 6.006 | 7.343 | 7.320 |
| Random Forest (Optuna) | 1.735 | 2.476 | 3.843 | 4.796 | 6.177 |
| XGBoost (Optuna) | 1.693 | **2.452** | 3.788 | 4.792 | 6.415 |
| LightGBM (Optuna) | 1.713 | 2.464 | 3.901 | 4.797 | 6.252 |
| LSTM | 1.952 | 2.602 | 3.889 | 4.777 | 6.045 |
| TCN | 1.926 | 2.536 | **3.714** | **4.766** | **5.954** |
| Kumo Zero-Shot | 3.803 | 4.691 | 7.081 | 9.745 | 10.354 |
| Kumo DARR | 4.170 | 4.867 | 6.954 | 9.180 | 9.733 |

Bold values identify the lowest observed October error across all configurations.

**Why do these results differ slightly from the selected-model table?**

Model selection was performed using expanding-window validation before examining October performance.

For example, untuned LightGBM produced a marginally lower October MAE than tuned XGBoost at 30 minutes. Similarly, TCN outperformed LSTM at 24 hours during testing.

Selecting these models retrospectively based on October results would introduce test-set selection bias.

[Download complete performance metrics](results/analysis/station5_all_models.csv)

</details>

### 14.4 Impact of hyperparameter optimisation

![Impact of Optuna hyperparameter optimisation](results/analysis/02_tuning.png)

Hyperparameter optimisation produced different outcomes across model families.

| Model | Main observation |
|---|---|
| Ridge | Negligible improvement |
| Lasso | Substantial improvement across horizons |
| Random Forest | Consistent improvement |
| XGBoost | Consistent improvement |
| LightGBM | Mixed results depending on horizon |

At three hours, tuning increased LightGBM's October MAE by approximately 0.090 bicycles. At 24 hours, it reduced MAE by approximately 0.301 bicycles.

Hyperparameter optimisation therefore did not guarantee improved generalisation.

### 14.5 Interpretation

#### Forecast accuracy generally deteriorates with lead time

The selected models produced increasingly large errors as the forecast horizon increased.

Future inventory becomes more difficult to predict as additional bicycle arrivals and departures accumulate.

#### Persistence performs better at 24 hours than at six hours

Persistence produced an MAE of 11.256 bicycles at six hours and 9.370 bicycles at 24 hours.

A possible explanation is the recurring daily availability cycle. A six-hour shift may cross substantially different commuting periods, while a 24-hour shift returns to approximately the same time of day.

#### Deep learning provides relatively small improvements

Neural models first outperformed the selected conventional regressors at three hours.

At six hours, TCN improved upon XGBoost by only 0.026 bicycles.

The engineered lag, rolling and calendar features appear to capture much of the predictable temporal structure available to the sequence models.

#### Pretrained forecasting models underperformed

Kumo DARR improved upon zero-shot forecasting at three, six and 24 hours.

Nevertheless, both Kumo configurations produced higher errors than the selected conventional ML models.

At six hours, retrieval reduced MAE from 9.745 to 9.180 bicycles, while TCN achieved 4.766.

Similar historical inventory sequences may lead to different future outcomes. This experiment cannot isolate the factors responsible for the observed performance gap.

#### Why LightGBM was selected for network-wide forecasting

Although tuned XGBoost performed strongly at Station 5, untuned LightGBM remained competitive across multiple horizons.

This motivated the use of LightGBM with fixed hyperparameters for network-wide experiments, reducing the computational cost of repeatedly optimising models across 115 stations.

### Supplementary results

[Complete model comparison](results/analysis/station5_all_models.csv) · [Selected models](results/analysis/station5_selected.csv) · [Optuna impact](results/analysis/tuning_effect.csv) · [Forecast horizon impact](results/analysis/horizon_effect.csv) · [Monthly validation](results/regression/monthly_validation.csv)

---

## 15. Experiment 2 — Network-wide forecasting

### 15.1 Objective

The second experiment investigates whether forecasting performance improves when information is shared across bicycle stations.

Three alternative machine learning strategies were considered alongside persistence.

* A single global model trained across all stations.
* Separate models trained for behaviourally similar station clusters.
* Independent local models trained for individual stations.

### 15.2 Unsupervised behavioural clustering

Station-level availability was normalised by the reported station capacity.

$$
Occupancy_{s,t} =
\frac{AvailableBikes_{s,t}}{Capacity_{s,t}}
$$

Fifteen behavioural features were constructed for each station.

The resulting feature matrix was standardised before clustering to prevent variables with larger scales from disproportionately influencing distance calculations.

Station profiles were frozen before the first validation forecast origin to prevent future observations from influencing cluster membership.

Two clustering algorithms were evaluated.

| Algorithm | Candidate clusters | Approach |
|---|---|---|
| K-Means | 2–8 | Centroid-based clustering |
| Hierarchical clustering | 2–10 | Agglomerative Ward linkage |

The number of clusters was selected using the highest mean silhouette score.

Additional evaluation included Davies–Bouldin scores, Calinski–Harabasz scores, cluster sizes and membership stability.

### 15.3 Clustering results

![Behavioural clustering and weekly occupancy patterns](results/analysis/03_clusters.png)

| Algorithm | Selected K | Silhouette score | Temporal stability ARI |
|---|---:|---:|---:|
| K-Means | 2 | **0.350** | **0.680** |
| Ward hierarchical | 2 | 0.297 | 0.314 |

Both methods favoured two clusters.

K-Means achieved stronger separation and greater membership stability across the temporal comparison.

#### Cluster characteristics

| Characteristic | Cluster 1 | Cluster 2 |
|---|---:|---:|
| Stations | 64 | 51 |
| Mean occupancy | 24.6% | 51.1% |
| Weekday morning occupancy | 23.9% | 46.5% |
| Weekday midday occupancy | 29.9% | 40.0% |
| Weekday evening occupancy | 24.0% | 47.2% |
| Mean daily occupancy range | 41.4 pp | 61.7 pp |
| Low occupancy frequency | 40.1% | 12.9% |
| High occupancy frequency | 2.0% | 14.9% |

*pp = percentage points.*

Cluster 1 generally exhibited lower inventory relative to station capacity and more frequent low-occupancy conditions.

Cluster 2 exhibited higher average occupancy, greater intraday variation and stronger morning declines followed by evening recoveries.

The moderate silhouette score indicates some overlap between groups. The forecasting experiment therefore tests whether these behavioural differences provide measurable predictive benefits.

<details>
<summary><strong>Why clustering was evaluated through downstream forecasting</strong></summary>

A clustering algorithm can produce internally coherent groups without improving the accuracy of a downstream supervised model.

Silhouette scores evaluate the structure of the feature space. They do not directly establish forecasting usefulness.

The project therefore evaluates clustering at two levels.

1. **Unsupervised evaluation:** Assess separation, cohesion and stability.
2. **Supervised evaluation:** Determine whether cluster-specific models improve out-of-sample forecasting.

This allows the practical value of behavioural clustering to be assessed directly.

</details>

### 15.4 Network modelling strategies

```mermaid
flowchart TD
    A["115 Dublin Bikes stations"] --> B["Persistence"]
    A --> C["Global LightGBM"]
    A --> D["Cluster-specific LightGBM"]
    A --> E["Local LightGBM"]

    B --> F["No trained models"]
    C --> G["1 model per horizon"]
    D --> H["2 models per horizon"]
    E --> I["115 models per horizon"]

    F --> J["October 2026 evaluation"]
    G --> J
    H --> J
    I --> J
```

| Approach | Models per horizon | Information sharing |
|---|---:|---|
| Persistence | 0 | Current station inventory |
| Global LightGBM | 1 | Entire network |
| Cluster-specific LightGBM | 2 | Behaviourally similar stations |
| Local LightGBM | 115 | Individual station history |

All three LightGBM approaches use the same fixed 150-tree configuration without Optuna.

The global model includes station identity, cluster membership and recent occupancy information.

Separate cluster-specific models allow each group to learn its own relationships between predictors and future availability.

### 15.5 Network forecasting results

Forecasts were generated for all 115 stations.

Stations 30 and 92 had no observed October targets, leaving **113 evaluated stations and 168,093 scored station–time combinations per horizon**.

![Network forecasting performance and station-level model wins](results/analysis/04_network.png)

#### October macro MAE

| Approach | 30 min | 1 h | 3 h | 6 h | 24 h |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.887 | 1.518 | 3.325 | 5.367 | 6.070 |
| Global LightGBM | 0.886 | 1.422 | 2.545 | 3.460 | 4.926 |
| Cluster LightGBM | 0.866 | 1.400 | 2.533 | 3.371 | 4.866 |
| **Local LightGBM** | **0.817** | **1.287** | **2.334** | **3.208** | **4.860** |

Macro MAE gives equal importance to every evaluated station.

#### Number of stations achieving the lowest MAE

| Horizon | Persistence | Global | Cluster | Local |
|---|---:|---:|---:|---:|
| 30 min | 33 | 0 | 2 | **78** |
| 1 h | 9 | 0 | 3 | **101** |
| 3 h | 2 | 7 | 7 | **97** |
| 6 h | 0 | 9 | 20 | **84** |
| 24 h | 3 | 23 | 37 | **50** |

Local forecasting achieved the lowest average error at every horizon, although its advantage varied considerably across individual stations.

### 15.6 Computational efficiency

![Computational cost of global, cluster-specific and local forecasting](results/analysis/05_cost.png)

| Approach | Models per horizon | Total fits | Training time | Prediction time |
|---|---:|---:|---:|---:|
| Global | 1 | 25 | 22.9 min | 26.9 s |
| Cluster-specific | 2 | 50 | 23.8 min | 26.3 s |
| Local | 115 | 2,875 | 27.7 min | 33.5 s |

Total fits account for five forecasting horizons, four validation windows and one final refit.

Local modelling required 115 times as many fits as global modelling, while recorded training time increased by approximately 21%.

Each individual local model processes a considerably smaller dataset.

These timings are indicative because Colab hardware availability can vary between experimental runs.

### 15.7 Interpretation

#### Behavioural clustering improves global forecasting

Cluster-specific models reduced macro MAE relative to global models at all five horizons.

The largest relative improvement occurred at six hours, where macro MAE decreased from 3.460 to 3.371 bicycles.

This suggests that separate models can benefit from behavioural similarities between stations.

#### Local models capture station-specific behaviour

At one hour, local models achieved the lowest MAE at 101 of 113 stations.

Independent training allows individual models to learn station-specific inventory movements and temporal relationships.

#### Information sharing becomes more competitive at longer horizons

At 24 hours, local models achieved an October MAE of 4.860 compared with 4.866 for cluster-specific forecasting.

However, the validation results favoured clustering.

| Approach | 24-hour validation MAE | 24-hour test MAE |
|---|---:|---:|
| Cluster-specific | **4.715** | 4.866 |
| Local | 4.762 | **4.860** |

The small October difference and reversal of the validation ranking make it difficult to establish a clear day-ahead advantage for local modelling.

Across five horizons, the operational model counts are:

* Global forecasting — 5 models.
* Cluster-specific forecasting — 10 models.
* Local forecasting — 575 models.

Cluster-specific forecasting offers a practical compromise between predictive performance and model maintenance for day-ahead prediction.

### Supplementary results

[Clustering evaluation](results/clustering/cluster_scores.csv) · [Cluster profiles](results/analysis/cluster_profiles.csv) · [Station assignments](results/clustering/station_assignments.csv)

[Network performance](results/analysis/network_scores.csv) · [Station-level scores](results/analysis/station_scores.csv) · [Station wins](results/analysis/station_wins.csv) · [Training costs](results/analysis/training_cost.csv)

**[Explore the interactive Dublin forecasting map](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html)**

---

## 16. Experiment 3 — Shortage risk classification

### 16.1 Motivation

The regression experiments demonstrated strong overall forecasting performance at short horizons.

However, further analysis revealed that accurate availability forecasts could still miss a substantial proportion of bicycle shortages.

The 30-minute XGBoost model achieved:

* **MAE:** 1.693 bicycles.
* **R²:** 0.961.
* **Missed shortage intervals:** 106 out of 195.
* **Shortage miss rate:** 54.4%.

This observation motivated a separate classification experiment focused directly on detecting low-availability situations.

### 16.2 Problem formulation

A shortage is defined as a half-hour interval containing two or fewer bicycles after aggregation.

$$
Y_{t+h} =
\begin{cases}
1 & \text{if availability}_{t+h} \leq 2 \\
0 & \text{otherwise}
\end{cases}
$$

| Class | Interpretation |
|---|---|
| 0 | More than two bicycles available |
| 1 | Two or fewer bicycles available |

The classification models estimate a shortage score for each of the five forecasting horizons.

### 16.3 Class imbalance

Station 5 recorded the following class distribution during October 2026.

| Class | Observations | Percentage |
|---|---:|---:|
| Normal availability | 1,293 | 86.9% |
| Shortage | 195 | 13.1% |
| **Total** | **1,488** | **100%** |

A classifier predicting normal availability for every observation would achieve 86.9% accuracy while failing to detect a single shortage.

This makes accuracy an inadequate primary evaluation metric for this application.

### 16.4 Classification models

Four classification algorithms were evaluated.

| Model | Motivation |
|---|---|
| Logistic Regression | Interpretable linear classification benchmark |
| Random Forest | Nonlinear relationships and feature interactions |
| XGBoost | Gradient-boosted shortage prediction |
| LightGBM | Computationally efficient gradient boosting |

The experiments compare:

* Default unweighted configurations.
* Default class-weighted configurations.
* Optuna-tuned configurations.
* Default decision thresholds.
* Validation-optimised decision thresholds.

### 16.5 Handling class imbalance and threshold selection

Class weighting increases the contribution of minority-class observations during training.

Decision threshold optimisation controls the balance between correctly identifying shortages and generating false alarms.

<details>
<summary><strong>Classification model selection procedure</strong></summary>

For every forecast horizon:

1. Construct the binary shortage target.
2. Generate historical, calendar and shortage-specific features.
3. Evaluate default weighted and unweighted classifiers.
4. Conduct Optuna optimisation using the expanding validation windows.
5. Calculate average precision for each validation month.
6. Select the model with the highest mean validation average precision.
7. Pool out-of-fold classification scores.
8. Select the decision threshold maximising F₂.
9. Refit the selected configuration using eligible development data.
10. Evaluate the frozen model and threshold on October 2026.

F₂ prioritises recall because failing to identify a genuine shortage may disrupt a customer's journey.

Class weighting can affect probability calibration. The resulting model outputs are interpreted as decision scores, and the warning threshold is selected separately.

</details>

### 16.6 Regression versus classification

![Shortage detection performance and additional false alarms](results/analysis/06_shortages.png)

#### Shortage miss rate

| Horizon | Persistence | Regression | Classification |
|---|---:|---:|---:|
| 30 min | 26.7% | 54.4% | **12.8%** |
| 1 h | 40.5% | 81.5% | **15.4%** |
| 3 h | 61.5% | 89.2% | **20.5%** |
| 6 h | 70.8% | 93.3% | **26.2%** |
| 24 h | 81.5% | 100.0% | **24.1%** |

Dedicated classification reduced missed shortages across all five horizons.

#### Selected classifiers

| Horizon | Selected classifier | Precision | Recall | F₂ | AP |
|---|---|---:|---:|---:|---:|
| 30 min | XGBoost | 0.644 | 0.872 | 0.814 | 0.836 |
| 1 h | LightGBM | 0.539 | 0.846 | 0.760 | 0.723 |
| 3 h | Random Forest | 0.375 | 0.795 | 0.650 | 0.519 |
| 6 h | LightGBM | 0.274 | 0.738 | 0.552 | 0.399 |
| 24 h | Random Forest | 0.218 | 0.759 | 0.508 | 0.245 |

#### Additional detections and false alarms relative to regression

| Horizon | Additional shortages detected | Additional false alarms |
|---|---:|---:|
| 30 min | 81 | 82 |
| 1 h | 129 | 138 |
| 3 h | 134 | 258 |
| 6 h | 131 | 381 |
| 24 h | 148 | 530 |

<details>
<summary><strong>Detailed 30-minute comparison</strong></summary>

| Metric | Persistence | Regression | Classification |
|---|---:|---:|---:|
| True positives | 143 | 89 | **170** |
| False positives | 52 | **12** | 94 |
| False negatives | 52 | 106 | **25** |
| Precision | 0.733 | **0.881** | 0.644 |
| Recall | 0.733 | 0.456 | **0.872** |
| F₂ score | 0.733 | 0.505 | **0.814** |
| Miss rate | 26.7% | 54.4% | **12.8%** |

The classifier identified 27 additional shortage intervals relative to persistence while generating 42 additional false alarms.

Compared with regression, it identified 81 additional shortage intervals and generated 82 additional false alarms.

</details>

### 16.7 Permutation feature importance

Permutation importance was used to investigate how classification models depend on different predictors across forecast horizons.

At 30 minutes, shuffling current availability reduced average precision by approximately 0.439.

At 24 hours, cyclical time-of-day and weekly features produced the largest reductions, approximately 0.029 each.

This suggests a transition in predictive importance:

* Short-horizon classification depends strongly on current inventory.
* Longer-horizon classification relies more heavily on recurring temporal structure.

These measurements describe predictive dependence and do not establish causal relationships.

### 16.8 Interpretation

#### Classification improves shortage detection

At 30 minutes, classification increased recall from 45.6% to 87.2%.

The model captured substantially more shortage situations that could affect customers.

#### False alarms increase with prediction horizon

At 24 hours, the classifier identified 148 additional shortages but generated 530 additional false alarms relative to regression.

Only 21.8% of its warnings corresponded to genuine shortage intervals.

This limits the practical usefulness of issuing customer-facing day-ahead alerts at the selected threshold.

#### Higher F₂ does not necessarily mean better risk ranking

At 24 hours:

| Metric | Regression | Classification |
|---|---:|---:|
| F₂ | 0.000 | **0.508** |
| Average precision | **0.268** | 0.245 |

The classification decision rule detected more shortages despite having lower average precision.

This distinction highlights the difference between ranking performance and threshold-dependent decision performance.

#### Interpreting the comparison

The classification experiment combines several changes:

* A different learning objective.
* Eight additional predictors.
* Class weighting.
* Hyperparameter optimisation.
* Decision threshold optimisation.

The observed improvement reflects their combined contribution. The regression warning threshold remained fixed at two bicycles, while classification thresholds were optimised through validation.

### Supplementary results

[Regression vs classification](results/analysis/warning_metrics.csv) · [All classifier configurations](results/classification/october_all_metrics.csv) · [Warning trade-offs](results/analysis/warning_tradeoff.csv) · [Feature importance](results/analysis/top_warning_features.csv)

---

## 17. Overall conclusions

The three experiments demonstrate that forecasting performance depends on the forecasting horizon, the degree of information sharing and the operational objective.

| Scenario | Evidence-based recommendation | Main finding |
|---|---|---|
| Short-term Station 5 forecasting | XGBoost | Strong validation-selected short-term performance |
| Longer-term Station 5 forecasting | TCN or LSTM | Small improvements at longer horizons |
| Short-term network forecasting | Local LightGBM | Lowest network-wide October MAE |
| Day-ahead network forecasting | Cluster-specific LightGBM | Competitive accuracy with substantially fewer models |
| Short-term shortage detection | Dedicated classification | Substantial improvement in recall |
| Day-ahead shortage warnings | Interpret with caution | Low precision and frequent false alarms |

### Main lessons

1. **Model complexity does not guarantee better forecasting.** Conventional machine learning remained competitive with deep learning, particularly at short horizons.

2. **Hyperparameter optimisation has model-dependent benefits.** Some models improved consistently, while others performed competitively using default settings.

3. **Station-specific behaviour matters.** Local training generally improved forecasting accuracy, although its advantage decreased at longer horizons.

4. **Unsupervised learning can contribute to supervised forecasting.** Behavioural clustering improved upon a single global model across all evaluated horizons.

5. **The evaluation metric should reflect the operational objective.** Strong overall regression performance can coexist with poor shortage detection.

6. **Improved recall comes with a cost.** Classification identified more genuine shortages while generating additional false alarms.

---

## 18. Limitations

### Temporal aggregation

Averaging five-minute readings into 30-minute intervals can conceal brief shortages. A station may temporarily run out of bicycles despite having sufficient average availability throughout the interval.

Rounding down the resulting mean also classifies any average below three bicycles as a shortage.

Intervals containing fewer observations may be less representative of actual inventory conditions.

### Inventory observations

Station-level inventory records describe the number of bicycles available at particular times.

They cannot directly establish individual customer journeys, unfulfilled demand or the exact number of bicycle rentals and returns.

### Experimental scope

The detailed architecture comparison and shortage classification experiments were restricted to Station 5.

Differences in occupancy patterns, station capacity and shortage frequencies may limit the generalisability of these findings across the network.

### Temporal generalisation

The final evaluation covers October 2026.

Although the expanding validation windows provide evidence across four preceding months, a single test month cannot establish consistent performance across all seasonal conditions.

### Classification evaluation

The October regression results motivated the classification follow-up. Consequently, the comparison should be interpreted as exploratory.

Consecutive shortage intervals may also belong to a single underlying shortage episode.

### Computational comparisons

Training times were recorded in Google Colab environments. Differences in available hardware and runtime conditions limit the precision of direct timing comparisons.

---

## 19. Technology stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data acquisition | Requests, REST APIs |
| Data manipulation | Pandas, NumPy |
| Data storage | Apache Parquet, CSV |
| Machine learning | scikit-learn |
| Gradient boosting | XGBoost, LightGBM |
| Deep learning | PyTorch |
| Sequential architectures | LSTM, TCN |
| Pretrained forecasting | NVIDIA Kumo Forecast |
| Unsupervised learning | K-Means, Ward hierarchical clustering |
| Hyperparameter optimisation | Optuna |
| Feature importance | Permutation importance |
| Data visualisation | Matplotlib, Seaborn, Plotly |
| Geospatial visualisation | Folium, Leaflet |
| Experimentation environment | Google Colab |
| Version control | Git, GitHub |
| Interactive map hosting | GitHub Pages |

---

## 20. Repository structure

```text
dublin-bikes-forecasting/
│
├── data/
│   ├── network_5min.parquet
│   ├── network_30min.parquet
│   ├── station5_30min.csv
│   └── metadata/
│       └── station_locations.csv
│
├── notebooks/
│   ├── 00_historical_data_retrieval.ipynb
│   ├── 01_preprocessing_and_eda.ipynb
│   ├── 02_ml_forecasting.ipynb
│   ├── 03_deep_learning_kumo.ipynb
│   ├── 04_station_clustering.ipynb
│   ├── 05_network_forecasting.ipynb
│   ├── 05b_local_forecasting.ipynb
│   ├── 06_shortage_classification.ipynb
│   └── 07_results_analysis.ipynb
│
├── results/
│   ├── regression/
│   ├── deep_learning/
│   ├── clustering/
│   ├── network/
│   ├── network_local/
│   ├── classification/
│   └── analysis/
│
├── docs/
│   └── index.html
│
└── README.md
```

<details>
<summary><strong>Directory descriptions</strong></summary>

| Directory | Contents |
|---|---|
| [`data/`](data/) | Historical and processed modelling datasets |
| [`data/metadata/`](data/metadata/) | Station geographical information |
| [`notebooks/`](notebooks/) | Complete experimental implementation |
| [`results/regression/`](results/regression/) | Conventional forecasting results and predictions |
| [`results/deep_learning/`](results/deep_learning/) | LSTM, TCN and Kumo experimental outputs |
| [`results/clustering/`](results/clustering/) | Behavioural profiles, cluster assignments and evaluation |
| [`results/network/`](results/network/) | Persistence, global and cluster-specific forecasting |
| [`results/network_local/`](results/network_local/) | Station-specific LightGBM forecasting |
| [`results/classification/`](results/classification/) | Shortage classification experiments and metrics |
| [`results/analysis/`](results/analysis/) | Consolidated figures and comparison tables |
| [`docs/`](docs/) | Interactive GitHub Pages map |

</details>

---

## 21. Running the project and reproducibility

All experiments were developed using Google Colab.

The prepared datasets and intermediate experimental results are available through this repository.

### Option A — Reproduce the results without retraining

This is the recommended starting point for readers who want to inspect the results and regenerate the figures.

[![Open Results Analysis in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb)

1. Open Notebook 07.
2. Select a CPU runtime.
3. Select **Runtime → Run all**.
4. Allow the notebook to retrieve the published experimental outputs.
5. Inspect the consolidated figures and performance tables.
6. Download the generated analysis archive.

This option does not require model retraining.

### Option B — Reproduce individual experiments

Each notebook can be opened independently using the links below.

The notebooks retrieve their required published datasets or intermediate experimental outputs directly from GitHub.

### Notebook navigation

| Notebook | Objective | Main output | Runtime | Google Colab |
|---|---|---|---|---|
| [00 — Historical retrieval](notebooks/00_historical_data_retrieval.ipynb) | Retrieve and validate historical observations | Five-minute dataset | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/00_historical_data_retrieval.ipynb) |
| [01 — Preprocessing and EDA](notebooks/01_preprocessing_and_eda.ipynb) | Clean, aggregate and explore station data | Half-hour datasets | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/01_preprocessing_and_eda.ipynb) |
| [02 — ML forecasting](notebooks/02_ml_forecasting.ipynb) | Benchmark conventional regression models | Regression predictions | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/02_ml_forecasting.ipynb) |
| [03 — Deep learning and Kumo](notebooks/03_deep_learning_kumo.ipynb) | Evaluate sequential and pretrained forecasting models | Neural and pretrained forecasts | GPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/03_deep_learning_kumo.ipynb) |
| [04 — Station clustering](notebooks/04_station_clustering.ipynb) | Construct behavioural profiles and identify station clusters | Cluster assignments | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/04_station_clustering.ipynb) |
| [05 — Network forecasting](notebooks/05_network_forecasting.ipynb) | Evaluate global and cluster-specific LightGBM | Network forecasts | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/05_network_forecasting.ipynb) |
| [05b — Local forecasting](notebooks/05b_local_forecasting.ipynb) | Train independent station-level models | Local model predictions | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/05b_local_forecasting.ipynb) |
| [06 — Shortage classification](notebooks/06_shortage_classification.ipynb) | Evaluate shortage warnings and class imbalance strategies | Classification predictions | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/06_shortage_classification.ipynb) |
| [07 — Results analysis](notebooks/07_results_analysis.ipynb) | Consolidate experimental results | Figures and comparison tables | CPU | [Open](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb) |

### Option C — Reproduce the complete experimental pipeline

<details>
<summary><strong>Step-by-step reproduction instructions</strong></summary>

#### Step 1 — Historical data retrieval

Run Notebook 00 to retrieve the historical observations and generate the data quality audit.

Historical retrieval is optional when using the prepared datasets.

The historical retrieval notebook includes optional publication functionality. Leave publication disabled when reproducing the project without modifying a repository.

#### Step 2 — Data preprocessing

Run Notebook 01 to generate:

* `network_30min.parquet`
* `station5_30min.csv`

Review the data coverage and exploratory visualisations.

#### Step 3 — Station 5 regression

Run Notebook 02 to reproduce the persistence baseline, default machine learning models and Optuna-tuned alternatives.

#### Step 4 — Deep learning and pretrained forecasting

Run Notebook 03 using a GPU runtime.

The Kumo checkpoint is downloaded during execution. The notebook supports a reduced configuration for testing the implementation.

Use the full experimental configuration when comparing results with the published metrics.

#### Step 5 — Station clustering

Run Notebook 04 to reconstruct behavioural profiles and cluster assignments.

#### Step 6 — Network forecasting

Run Notebook 05 to compare persistence, global and cluster-specific LightGBM.

Subsequently, run Notebook 05b to reproduce the independent local models.

#### Step 7 — Shortage classification

Run Notebook 06 to reproduce class weighting, classification optimisation, threshold selection and regression comparisons.

#### Step 8 — Consolidated analysis

Run Notebook 07 to consolidate the experimental results and regenerate the figures.

Notebook 07 reads a fixed snapshot of the published experimental outputs and performs integrity checks.

To analyse newly generated results, update the relevant input locations, snapshot reference and integrity manifest to match the regenerated artifacts.

#### Step 9 — Interactive map

The published interactive map uses station-level forecasting results and geographical metadata.

The generated HTML is hosted through GitHub Pages in the `docs` directory.

[Open interactive map](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html)

</details>

<details>
<summary><strong>Reproducibility and computational considerations</strong></summary>

* A random seed of 42 is used across the main experiments.
* Validation and test partitions are defined chronologically.
* Published data are accessible without personal Google Drive paths.
* A GitHub token is unnecessary for reading public datasets and results.
* Repository write credentials are only relevant for optional publication operations.
* Notebook 03 benefits from GPU acceleration.
* Hyperparameter optimisation and network-wide experiments are considerably more computationally expensive than consolidated results analysis.
* Reduced trial configurations are intended for implementation checks.
* Hardware, numerical precision and package versions can introduce small differences across runs.
* All newly generated outputs should be retained separately when comparing them with the published results.

Running the notebooks sequentially does not automatically replace published GitHub artifacts. Downstream notebooks must be directed to newly generated files when reproducing the entire pipeline from scratch.

</details>

---

## 22. Experimental results directory

The following tables provide direct access to the detailed experimental outputs underlying the reported findings.

### 22.1 Station 5 forecasting

| Result | Description |
|---|---|
| [All forecasting models](results/analysis/station5_all_models.csv) | Complete comparison of 16 configurations across five horizons |
| [Selected models](results/analysis/station5_selected.csv) | Validation-selected forecasting models |
| [Hyperparameter tuning impact](results/analysis/tuning_effect.csv) | Validation and October MAE improvements |
| [Forecast horizon analysis](results/analysis/horizon_effect.csv) | Error deterioration and relative improvement |
| [Monthly ML validation](results/regression/monthly_validation.csv) | Expanding-window validation results |
| [Deep learning evaluation](results/deep_learning/october_new_models.csv) | Neural and pretrained forecasting performance |
| [Deep learning validation](results/deep_learning/cv_monthly.csv) | Monthly validation performance |

### 22.2 Behavioural clustering

| Result | Description |
|---|---|
| [Clustering evaluation](results/clustering/cluster_scores.csv) | Evaluation across candidate cluster counts |
| [Selected clustering configurations](results/analysis/cluster_selection.csv) | Selected partitions and evaluation metrics |
| [Behavioural profiles](results/analysis/cluster_profiles.csv) | Mean behavioural characteristics by cluster |
| [Station-level features](results/clustering/station_profiles.csv) | Individual station behavioural profiles |
| [Station assignments](results/clustering/station_assignments.csv) | Cluster membership and station metadata |
| [Cluster stability](results/clustering/stability.csv) | Temporal and initialisation stability |
| [Weekly occupancy](results/clustering/weekly_occupancy.csv) | Weekly occupancy profiles |

### 22.3 Network-wide forecasting

| Result | Description |
|---|---|
| [Network performance](results/analysis/network_scores.csv) | Global, cluster, local and persistence comparison |
| [Station-level performance](results/analysis/station_scores.csv) | Individual station MAE across horizons |
| [Station wins](results/analysis/station_wins.csv) | Number of stations won by each approach |
| [Computational cost](results/analysis/training_cost.csv) | Training and prediction costs |
| [Network coverage](results/analysis/network_coverage.csv) | Evaluated stations and target availability |
| [Interactive forecasting map](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html) | Geographical model performance |

### 22.4 Shortage classification

| Result | Description |
|---|---|
| [Regression vs classification](results/analysis/warning_metrics.csv) | Precision, recall, F₂, AP and miss rates |
| [All classifier configurations](results/classification/october_all_metrics.csv) | Complete classifier performance comparison |
| [Classification validation ranking](results/classification/validation_ranking.csv) | Validation-based model selection |
| [Warning trade-offs](results/analysis/warning_tradeoff.csv) | Additional detections and false alarms |
| [Shortage research summary](results/classification/shortage_research_summary.csv) | Regression and classification comparison |
| [Top warning features](results/analysis/top_warning_features.csv) | Most influential classification predictors |
| [Permutation importance](results/classification/permutation_importance.csv) | Detailed feature importance results |

### 22.5 Publication-quality figures

| Figure | PNG | PDF |
|---|---|---|
| Station 5 model comparison | [View](results/analysis/01_station5.png) | [PDF](results/analysis/01_station5.pdf) |
| Hyperparameter tuning impact | [View](results/analysis/02_tuning.png) | [PDF](results/analysis/02_tuning.pdf) |
| Behavioural clustering | [View](results/analysis/03_clusters.png) | [PDF](results/analysis/03_clusters.pdf) |
| Network-wide forecasting | [View](results/analysis/04_network.png) | [PDF](results/analysis/04_network.pdf) |
| Computational efficiency | [View](results/analysis/05_cost.png) | [PDF](results/analysis/05_cost.pdf) |
| Shortage detection | [View](results/analysis/06_shortages.png) | [PDF](results/analysis/06_shortages.pdf) |

[Browse the complete results directory](results/)

---

## 23. Author and acknowledgements

### Author

**Kabilan Periaswami**

MSc in Data Science and Business Analytics  
ESSEC Business School & CentraleSupélec

[GitHub Profile](https://github.com/kabilan942) · [Project Repository](https://github.com/kabilan942/dublin-bikes-forecasting) · [Interactive Map](https://kabilan942.github.io/dublin-bikes-forecasting/docs/index.html)

### Data acknowledgement

This project uses publicly accessible Dublin Bikes station-level observations obtained through Smart Dublin.

The original data providers retain the applicable rights to their datasets.

[Original data source and licensing information](https://data.smartdublin.ie/dataset/dublinbikes-api/resource/6b2e97bd-3221-40a0-bb76-54c473a91b11)

### AI usage declaration

I independently identified the research problem, formulated the research questions, sourced the dataset and designed the experimental methodology, including preprocessing, model selection and evaluation strategies.

ChatGPT was primarily used for code generation, debugging, visualisations and report writing. I reviewed and debugged the generated code, executed all experiments sequentially and independently interpreted the results before consulting ChatGPT for additional insights.

Subsequent experimental decisions and conclusions were guided by my own observations and critical reasoning.

---

**Advanced Machine Learning Course Project**  
ESSEC Business School & CentraleSupélec
