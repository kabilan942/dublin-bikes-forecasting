# Dublin Bikes forecasting and shortage prediction

**Advanced Machine Learning Course Project**

ESSEC Business School & CentraleSupélec  
Master in Data Science and Business Analytics

**How far ahead can a rider plan a journey, and when should they expect a shortage?** This Advanced Machine Learning project forecasts bicycle availability at 115 Dublin Bikes stations and evaluates shortage warnings at Station 5 (Charlemont Place).

[Run the results analysis in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb) · [Browse figures and tables](results/analysis/) · [Explore the data](data/)

## Project overview

The study starts with a detailed comparison of forecasting models at Station 5. It then uses unsupervised learning to group stations with similar availability patterns and tests whether sharing data improves forecasts across the network. The final experiment asks whether a dedicated classifier can warn riders about shortages that a bike-count forecast misses.

## Research questions

1. **Forecast accuracy.** How do traditional machine learning, neural networks and Kumo compare as the forecast horizon increases from 30 minutes to 24 hours?
2. **Information sharing.** Is it better to train one model for the entire network, one per behavioural cluster or one per station?
3. **Shortage detection.** How many additional shortages can a classifier detect compared with applying a two-bike threshold to a regression forecast, and how many extra false alarms does it generate?

## Key findings

### 1. Station 5 accuracy depended on the forecast horizon

Among the models selected during validation, XGBoost had the lowest October mean absolute error (MAE) at 30 minutes and one hour. At 30 minutes, it averaged **1.69 bikes of error**, compared with 1.95 for LSTM and 2.05 for persistence. Persistence assumes the current bike count stays unchanged.

At three and six hours, TCN improved on XGBoost by 0.075 and 0.026 bikes respectively. At 24 hours, LSTM improved on Random Forest by 0.132 bikes. Both Kumo variants had higher MAE than the selected traditional ML model at every horizon.

[Station 5 model comparison](results/analysis/01_station5.png) · [Effect of Optuna tuning](results/analysis/02_tuning.png)

### 2. Local models led overall, with little advantage at 24 hours

K-Means grouped the 115 stations into two clusters of 64 and 51 stations. Their mean occupancy levels were 24.6% and 51.1%. Cluster-specific LightGBM improved on the global model at all five horizons.

Local models achieved the lowest October **macro MAE**, which gives each scored station equal weight. At one hour, they won at 101 of 113 evaluated stations. At 24 hours, their advantage over cluster models narrowed to 0.006 bikes. Cluster models led validation at that horizon and required only two models per refit instead of 115.

| October macro MAE in bikes ↓ | 30 min | 1 h | 3 h | 6 h | 24 h |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.887 | 1.518 | 3.325 | 5.367 | 6.070 |
| Global LightGBM | 0.886 | 1.422 | 2.545 | 3.460 | 4.926 |
| Cluster-specific LightGBM | 0.866 | 1.400 | 2.533 | 3.371 | 4.866 |
| **Local LightGBM** | **0.817** | **1.287** | **2.334** | **3.208** | **4.860** |

[Cluster profiles](results/analysis/03_clusters.png) · [Station-level wins](results/analysis/04_network.png) · [Training costs](results/analysis/05_cost.png)

### 3. Classification caught more shortages at the cost of more false alarms

Station 5 recorded **195 shortage intervals out of 1,488** in October. At 30 minutes, classification reduced the miss rate from **54.4% to 12.8%**, detecting 81 additional shortage intervals and generating 82 extra false alarms. At 24 hours, the classifier detected 148 additional shortage intervals but generated 530 extra false alarms.

The classifier used eight additional features and an alert threshold selected to maximise validation F₂, which gives recall more weight than precision. The comparison measures the combined effect of these choices. At 24 hours, F₂ improved while average precision fell from 0.268 to 0.245. The warning rule caught more shortages even though its risk ranking was less accurate.

![October shortage miss rates and additional false alarms across five forecast horizons](results/analysis/06_shortages.png)

## Data and evaluation

### Dataset creation

I independently constructed the dataset using historical Dublin Bikes station-level observations collected through an API at five-minute granularity. The dataset covers 115 stations over 13 months and contains approximately 7.77 million records. I developed a reproducible data collection and preprocessing pipeline to consolidate historical observations, validate data quality, identify missing intervals and generate modelling-ready datasets.

The dataset is particularly suitable for machine learning research due to its **high temporal resolution, network-wide coverage, recurring seasonal patterns and real-world data quality challenges**. It supports multiple learning paradigms, including supervised regression, unsupervised clustering and binary classification, within a single practical application. The processed datasets and retrieval notebooks are publicly available to facilitate reproducibility.

### Forecasting and evaluation

* **Period and resolution.** The data cover 1 October 2025 through 31 October 2026. Each half-hour uses the mean of available five-minute readings, rounded down. The interval ending at 08:30 includes readings after 08:00 through 08:30.
* **Targets.** Forecasts estimate half-hour availability at 30 minutes, 1 hour, 3 hours, 6 hours and 24 hours ahead. A shortage means the rounded-down count is two bikes or fewer.
* **Validation.** Four expanding windows use June, July, August and September 2026 for validation. Training labels must be available by the first forecast origin of each window. October 2026 is the common test month.
* **Coverage.** Only observed targets contribute to evaluation. All 115 stations received forecasts. Stations 30 and 92 had no observed October targets, leaving 113 stations for scoring.
* **Model choice.** Untuned LightGBM was competitive at Station 5. All network experiments therefore use the same fixed LightGBM settings to keep training costs manageable. The classifiers were selected using mean validation average precision.

## Run the notebooks in Google Colab

**Start with Notebook 07** to reproduce the figures and tables on CPU without retraining. It reads a fixed snapshot of the published results. To explore an individual experiment, open its notebook and select **Runtime → Run all**. The prepared data and intermediate results are available in this repository.

| Notebook | Purpose | Google Colab |
|---|---|---|
| [00 · Historical data retrieval](notebooks/00_historical_data_retrieval.ipynb) | Retrieve historical station observations and check coverage. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/00_historical_data_retrieval.ipynb) |
| [01 · Preprocessing and EDA](notebooks/01_preprocessing_and_eda.ipynb) | Aggregate five-minute readings and explore temporal patterns. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/01_preprocessing_and_eda.ipynb) |
| [02 · Station 5 ML forecasting](notebooks/02_ml_forecasting.ipynb) | Compare persistence with default and tuned regressors. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/02_ml_forecasting.ipynb) |
| [03 · Deep learning and Kumo](notebooks/03_deep_learning_kumo.ipynb) | Evaluate LSTM, TCN, Kumo Zero-Shot and Kumo DARR. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/03_deep_learning_kumo.ipynb) |
| [04 · Station clustering](notebooks/04_station_clustering.ipynb) | Compare K-Means and Ward clustering using 15 station features. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/04_station_clustering.ipynb) |
| [05 · Network forecasting](notebooks/05_network_forecasting.ipynb) | Compare global and cluster-specific LightGBM with persistence. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/05_network_forecasting.ipynb) |
| [05b · Local forecasting](notebooks/05b_local_forecasting.ipynb) | Fit one model per station and compare all four strategies. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/05b_local_forecasting.ipynb) |
| [06 · Shortage classification](notebooks/06_shortage_classification.ipynb) | Evaluate class weighting, alert thresholds and feature importance. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/06_shortage_classification.ipynb) |
| [07 · Results analysis](notebooks/07_results_analysis.ipynb) | Reproduce the consolidated tables and figures from saved predictions. | [Open in Colab](https://colab.research.google.com/github/kabilan942/dublin-bikes-forecasting/blob/main/notebooks/07_results_analysis.ipynb) |

Use a GPU for Notebook 03. The remaining analysis notebooks can run on CPU. Notebook 00 is optional when using the [prepared datasets](data/). If you regenerate intermediate results, downstream notebooks continue to read the published files until you update their input paths or snapshot.

## Limitations

* Half-hour averages can hide brief shortages. Rounding down lowers fractional counts, and intervals with fewer readings may be less reliable. A forecast cannot guarantee availability at a rider’s exact arrival time.
* Consecutive shortage intervals may describe one episode. Station inventory alone cannot reveal unfulfilled demand or individual trips.
* The architecture and shortage comparisons cover Station 5 only. One October test month provides limited evidence about performance in other seasons.

## Author

**Kabilan Periaswami**
