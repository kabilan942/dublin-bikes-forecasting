# Dublin Bikes Forecasting and Shortage Risk Prediction

Multi-horizon bicycle availability forecasting and shortage risk prediction using machine learning, deep learning, foundation models and unsupervised station clustering across the Dublin Bikes network.

**Advanced Machine Learning Course Project**

ESSEC Business School & CentraleSupélec  
MSc in Data Science and Business Analytics

[Explore the Dataset](data/) | [View Results](results/analysis/) | [Run Results Analysis in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb)

---

## 1. Project Overview

Bicycle-sharing systems provide an accessible and sustainable mode of urban transportation. However, uncertainty regarding bicycle availability can make journey planning difficult for customers.

This project investigates how machine learning can support customer journey planning by forecasting future bicycle availability and identifying potential shortage conditions.

The study consists of three interconnected experiments.

* **Multi-horizon forecasting** — Comparing traditional machine learning, deep learning and pretrained foundation models at Station 5 (Charlemont Place).
* **Network-wide forecasting** — Investigating how information sharing between stations influences predictive performance through global, cluster-specific and local models.
* **Shortage risk prediction** — Evaluating whether dedicated classification models can improve the detection of low bicycle availability.

The project combines supervised and unsupervised learning with time-series validation, hyperparameter optimisation and model explainability.

---

## 2. Research Questions

### RQ1 — Multi-horizon availability forecasting

> How accurately can machine learning models forecast station-level bicycle availability across multiple time horizons to support customer journey planning?

* How does prediction accuracy deteriorate as the forecast horizon increases?
* When do machine learning models outperform the persistence baseline?
* Does the best-performing model change across forecast horizons?
* Do deep learning and foundation models provide additional predictive benefits?
* How much improvement does hyperparameter optimisation provide?

### RQ2 — Local versus shared learning

> How does the degree of information sharing between bicycle stations influence forecasting performance?

* Can unsupervised learning identify meaningful behavioural station clusters?
* Do cluster-specific models outperform a single global model?
* Does training individual station models improve predictive accuracy?
* What are the trade-offs between forecasting accuracy and computational efficiency?

### RQ3 — Shortage risk prediction

> Can dedicated classification models improve bicycle shortage detection compared with thresholding regression forecasts?

* How effectively do regression models identify shortage conditions?
* Can class weighting and threshold optimisation improve shortage detection?
* What is the trade-off between missed shortages and false alarms?

---

## 3. Dataset

The project uses historical station-level inventory observations from the Dublin Bikes bicycle-sharing network.

| Attribute | Description |
|---|---|
| Geographical coverage | Dublin, Ireland |
| Historical period | 1 October 2025 – 31 October 2026 |
| Number of stations | 115 |
| Original granularity | 5 minutes |
| Modelling granularity | 30 minutes |
| Primary station | Station 5 – Charlemont Place |
| Regression target | Number of available bicycles |
| Classification target | Two or fewer available bicycles |
| Forecast horizons | 30 minutes, 1 hour, 3 hours, 6 hours and 24 hours |
| Test period | October 2026 |

### Data preprocessing

* Five-minute observations are aggregated into non-overlapping, right-inclusive 30-minute intervals.
* Available readings within each interval are averaged and rounded down to integer bicycle counts.
* Partially observed intervals are retained to minimise information loss.
* Missing observations are identified using a `data_presence` indicator.
* Missing input features are handled using historical information available at the forecast origin.
* Missing target observations are excluded from model training and evaluation.

The prepared datasets are available directly in the [data directory](data/).

---

## 4. Methodology

### 4.1 Feature engineering

The forecasting models incorporate the following feature groups.

* **Lag features** — Historical availability across short-term, daily and weekly intervals.
* **Rolling statistics** — Moving averages, standard deviation, minimum and maximum availability.
* **Calendar features** — Cyclical time encodings, weekdays, weekends and commuting periods.
* **Station features** — Capacity, occupancy, geographical coordinates and station identifiers.
* **Shortage features** — Recent shortage frequency, consecutive shortage duration, depletion rate and time since the last shortage.

Feature availability is restricted to information known at the forecast origin.

### 4.2 Models implemented

| Category | Models |
|---|---|
| Baseline | Persistence |
| Linear regression | Linear Regression, Ridge, Lasso |
| Tree-based regression | Random Forest, XGBoost, LightGBM |
| Deep learning | LSTM, Temporal Convolutional Network (TCN) |
| Foundation models | Kumo Zero-Shot, Kumo DARR |
| Unsupervised learning | K-Means, Agglomerative Hierarchical Clustering |
| Binary classification | Logistic Regression, Random Forest, XGBoost, LightGBM |

### 4.3 Expanding-window validation

Four expanding validation windows preserve the chronological ordering of observations.

| Training history | Validation period |
|---|---|
| October 2025 – May 2026 | June 2026 |
| October 2025 – June 2026 | July 2026 |
| October 2025 – July 2026 | August 2026 |
| October 2025 – August 2026 | September 2026 |
| October 2025 – September 2026 | **October 2026 — Test** |

Horizon-specific training cutoffs ensure that training labels are available before the first forecast of each evaluation period.

Hyperparameter optimisation is performed using **Optuna** for the relevant Station 5 experiments.

### 4.4 Network-wide modelling strategies

LightGBM remained competitive without hyperparameter optimisation during the Station 5 experiments. Consequently, fixed LightGBM hyperparameters were used across the network-wide experiments to reduce computational requirements.

| Approach | Description | Models per horizon |
|---|---|---:|
| Persistence | Current availability carried forward | 0 |
| Global | One model trained across all stations | 1 |
| Cluster-specific | One model per behavioural cluster | 2 |
| Local | Independent model for each station | 115 |

### 4.5 Evaluation metrics

| Task | Evaluation metrics |
|---|---|
| Regression | MAE, RMSE, R² |
| Network forecasting | Macro MAE, Micro MAE, Normalised MAE, Station-level wins |
| Clustering | Silhouette Score, Davies–Bouldin Index, Calinski–Harabasz Index, Adjusted Rand Index |
| Classification | Average Precision, Precision, Recall, F1-score, F2-score, ROC-AUC, Miss Rate |
| Computational efficiency | Training time, Prediction time, Number of model fits |

---

## 5. Key Findings

### 5.1 Traditional machine learning remains competitive

Traditional tree-based models perform particularly well at shorter forecasting horizons, while deep learning provides modest improvements at longer horizons.

The following results compare models selected using validation performance and subsequently evaluated on October 2026.

| Horizon | Persistence MAE | Selected ML | ML MAE | Selected DL | DL MAE |
|---|---:|---|---:|---|---:|
| 30 min | 2.053 | XGBoost | **1.693** | LSTM | 1.952 |
| 1 hour | 3.357 | XGBoost | **2.452** | LSTM | 2.602 |
| 3 hours | 6.962 | XGBoost | 3.788 | TCN | **3.714** |
| 6 hours | 11.256 | XGBoost | 4.792 | TCN | **4.766** |
| 24 hours | 9.370 | Random Forest | 6.177 | LSTM | **6.045** |

* XGBoost outperforms the validation-selected neural networks at 30 minutes and one hour.
* TCN and LSTM provide modest improvements at longer horizons.
* Both Kumo variants underperform the selected traditional ML models across all five horizons.
* Hyperparameter optimisation improves several models, although its benefits vary across architectures and horizons.
* Increasing architectural complexity does not consistently improve predictive accuracy.

![Station 5 Forecasting Performance](results/analysis/01_station5.png)

[View detailed ML results](results/regression/) | [View deep learning results](results/deep_learning/) | [Hyperparameter tuning comparison](results/analysis/02_tuning.png)

### 5.2 Station clustering identifies distinct behavioural groups

Fifteen behavioural features were engineered to capture station occupancy, availability fluctuations, commuting patterns and extreme inventory conditions.

| Method | Optimal clusters | Silhouette score | Temporal stability (ARI) |
|---|---:|---:|---:|
| K-Means | 2 | **0.3496** | **0.680** |
| Hierarchical clustering | 2 | 0.2966 | 0.314 |

K-Means was selected based on its higher silhouette score.

* **Cluster 1** — 64 stations with approximately 24.6% average occupancy and more frequent low-availability conditions.
* **Cluster 2** — 51 stations with approximately 51.1% average occupancy and greater intraday fluctuations.

The moderate silhouette score indicates behavioural differences alongside some overlap between clusters.

![Station Clustering](results/analysis/03_clusters.png)

[View clustering results](results/clustering/)

### 5.3 Local models achieve the lowest network-wide forecasting error

The following table presents October 2026 macro MAE, measured in bicycles, with equal weighting across evaluated stations.

| Approach | 30 min | 1 hour | 3 hours | 6 hours | 24 hours |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.887 | 1.518 | 3.325 | 5.367 | 6.070 |
| Global | 0.886 | 1.422 | 2.545 | 3.460 | 4.926 |
| Cluster-specific | 0.866 | 1.400 | 2.533 | 3.371 | 4.866 |
| **Local** | **0.817** | **1.287** | **2.334** | **3.208** | **4.860** |

* Cluster-specific models outperform global models across all five forecasting horizons.
* Local models achieve the lowest October macro MAE across all horizons.
* Local models achieve the lowest error at 101 of the 113 evaluated stations at the one-hour horizon.
* The advantage of local forecasting over clustering decreases to approximately 0.006 bicycles at 24 hours.
* Cluster-specific forecasting offers a practical compromise between predictive accuracy and model maintenance for longer horizons.

All 115 stations receive forecasts. Stations 30 and 92 have no observed October targets, leaving 113 stations for evaluation.

![Network Forecasting Comparison](results/analysis/04_network.png)

#### Computational efficiency

| Approach | Total model fits | Total fitting time |
|---|---:|---:|
| Global | 25 | 22.9 minutes |
| Cluster-specific | 50 | 23.8 minutes |
| Local | 2,875 | 27.7 minutes |

Despite requiring considerably more model fits, local forecasting remains computationally feasible because each individual model trains on a substantially smaller dataset.

Training times are indicative because the experiments were executed in separate Colab environments.

[View network results](results/network/) | [View local forecasting results](results/network_local/) | [Computational cost comparison](results/analysis/05_cost.png)

### 5.4 Accurate regression forecasts do not guarantee reliable shortage detection

The selected regression model achieves an R² of approximately 0.961 at the 30-minute horizon but misses 54.4% of actual shortage intervals.

This motivates a dedicated binary classification experiment.

Shortages represent 195 of the 1,488 October observations at Station 5, corresponding to a prevalence of 13.1%.

| Horizon | Regression miss rate | Classification miss rate | Additional shortages detected | Additional false alarms |
|---|---:|---:|---:|---:|
| 30 min | 54.4% | **12.8%** | 81 | 82 |
| 1 hour | 81.5% | **15.4%** | 129 | 138 |
| 3 hours | 89.2% | **20.5%** | 134 | 258 |
| 6 hours | 93.3% | **26.2%** | 131 | 381 |
| 24 hours | 100.0% | **24.1%** | 148 | 530 |

* Dedicated classification improves F2-score across all five horizons.
* Classification substantially reduces missed shortage intervals.
* Improved recall comes at the expense of additional false alarms, particularly at longer horizons.
* At 24 hours, classification achieves higher recall despite lower Average Precision, highlighting the importance of decision threshold selection.

The classification approach incorporates additional shortage-specific features, class weighting experiments and validation-based threshold optimisation. These differences contribute to the observed performance comparison.

![Shortage Classification Results](results/analysis/06_shortages.png)

[View classification results](results/classification/)

---

## 6. Notebooks and Reproducibility

All notebooks are designed for execution using Google Colab.

The prepared datasets and intermediate experimental results are available directly within this repository.

| Notebook | Description | Execute |
|---|---|---|
| [00 — Historical Data Retrieval](notebooks/00_historical_data_retrieval.ipynb) | Historical data collection and coverage validation | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/00_historical_data_retrieval.ipynb) |
| [01 — Preprocessing and EDA](notebooks/01_preprocessing_and_eda.ipynb) | Data cleaning, aggregation, missing data analysis and visualisation | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/01_preprocessing_and_eda.ipynb) |
| [02 — ML Forecasting](notebooks/02_ml_forecasting.ipynb) | Traditional ML models, feature engineering and Optuna optimisation | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/02_ml_forecasting.ipynb) |
| [03 — Deep Learning and Kumo](notebooks/03_deep_learning_kumo.ipynb) | LSTM, TCN, Kumo Zero-Shot and Kumo DARR | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/03_deep_learning_kumo.ipynb) |
| [04 — Station Clustering](notebooks/04_station_clustering.ipynb) | Behavioural feature engineering and unsupervised learning | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/04_station_clustering.ipynb) |
| [05 — Network Forecasting](notebooks/05_network_forecasting.ipynb) | Global and cluster-specific LightGBM forecasting | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/05_network_forecasting.ipynb) |
| [05b — Local Forecasting](notebooks/05b_local_forecasting.ipynb) | Individual station models and network-wide comparisons | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/05b_local_forecasting.ipynb) |
| [06 — Shortage Classification](notebooks/06_shortage_classification.ipynb) | Binary classification, class imbalance, threshold optimisation and SHAP | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/06_shortage_classification.ipynb) |
| [07 — Results Analysis](notebooks/07_results_analysis.ipynb) | Consolidated experimental results and publication-ready figures | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb) |

### Recommended execution

1. Open the desired notebook using the Colab link.
2. Select the appropriate runtime.
3. Select **Runtime → Run all**.
4. Generated results can be downloaded from the Colab runtime.

| Notebook | Recommended runtime |
|---|---|
| 00–02 | CPU |
| 03 | GPU |
| 04–07, including 05b | CPU |

**To reproduce the consolidated analysis without retraining models, run Notebook 07 directly.**

Notebook 00 is optional when using the prepared datasets. Individual modelling notebooks retrieve their required inputs from GitHub.

Notebook 07 uses a fixed snapshot of the published experimental results to preserve reproducibility.

---

## 7. Repository Structure

| Directory | Contents |
|---|---|
| [data/](data/) | Historical and processed datasets |
| [data/metadata/](data/metadata/) | Station metadata and geographical coordinates |
| [notebooks/](notebooks/) | Experiment notebooks and implementation |
| [results/regression/](results/regression/) | Traditional ML predictions and evaluation metrics |
| [results/deep_learning/](results/deep_learning/) | Deep learning and foundation model results |
| [results/clustering/](results/clustering/) | Cluster assignments, behavioural profiles and evaluation metrics |
| [results/network/](results/network/) | Global and cluster-specific forecasting results |
| [results/network_local/](results/network_local/) | Local forecasting and network comparisons |
| [results/classification/](results/classification/) | Classification predictions, evaluation and explainability |
| [results/analysis/](results/analysis/) | Consolidated tables and publication-ready figures |

---

## 8. Technology Stack

| Category | Tools and libraries |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy, PyArrow |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Deep learning | PyTorch |
| Foundation models | NVIDIA Kumo |
| Hyperparameter optimisation | Optuna |
| Explainability | SHAP, Permutation Importance |
| Visualisation | Matplotlib, Seaborn, Folium |
| Experiment environment | Google Colab |
| Version control | GitHub |

---

## 9. Limitations

* Detailed model architecture and shortage classification experiments are restricted to Station 5.
* Final evaluation covers only October 2026, limiting conclusions about seasonal generalisation.
* Thirty-minute aggregation may obscure short-lived shortages and cannot guarantee bicycle availability at an exact arrival time.
* Flooring average availability introduces a downward bias.
* Partially observed intervals have varying levels of reliability.
* Weather, public events and bicycle redistribution activities are not explicitly modelled.
* Consecutive shortage intervals may represent the same underlying shortage episode.
* Station inventory observations cannot directly establish individual trips or unfulfilled customer demand.

---

## 10. Future Work

* Extend evaluation across multiple years and seasons.
* Incorporate weather, public holidays and major events.
* Extend shortage classification across the entire network.
* Investigate spatial dependencies between neighbouring stations.
* Develop probabilistic forecasts and prediction intervals.
* Integrate live data ingestion, automated retraining and model monitoring.
* Develop a customer-facing application for availability forecasts and shortage warnings.

---

## 11. Author

**Kabilan Periaswami**

MSc in Data Science and Business Analytics  
ESSEC Business School & CentraleSupélec

Advanced Machine Learning Course Project

[GitHub Profile](https://github.com/kabilan942)
