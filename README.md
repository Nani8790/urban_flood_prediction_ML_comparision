# Flood Prediction — ML/DL Comparative Study

Comparative evaluation of **Random Forest**, **SVM**, and **LSTM** for 6-hour-ahead urban flood forecasting at the Ryewater/Leixlip gauge, Ireland.

## Research Question

> How do RF, SVM, and LSTM compare in F1-score and ROC-AUC when forecasting floods 6 hours in advance using hourly river and weather sensor data?

## Dataset

| Source | Details |
|---|---|
| Met Éireann | Dublin Airport hourly weather, 1992–2022 |
| OPW Station 09001 | Leixlip 15-min water level, 1956–2026 |
| Final dataset | 252,839 hourly records |
| Features | 32 meteorological + temporal (water-level features excluded to prevent leakage) |
| Target | `flood_in_6h` — binary, P95 threshold = 28.05 m |
| Class balance | 95% no-flood / 5% flood (1:19 imbalance) |

Time-based split: 70% train / 15% validation / 15% test (2017–2022).

## Results

| Model | F1 (default) | F1 (tuned threshold) | ROC-AUC |
|---|---|---|---|
| Random Forest | 0.539 | 0.544 | 0.932 |
| SVM | 0.381 | — | 0.887 |
| LSTM | 0.355 | **0.555** (τ = 0.95) | **0.942** |

Key findings:
- **LSTM** achieves the highest recall (86.6%) — preferred for safety-critical early warning where missed floods are costlier than false alarms.
- **RF** achieves the best out-of-the-box F1 but shows notable overfitting (train–test gap ≈ 0.30).
- **SVM** is dominated by both alternatives; limited by O(n²) scaling to a 30K subsample.
- Strongest predictors: 48-hour cumulative rainfall, 24-hour rainfall patterns, sea-level pressure.

## Project Structure

```
flood_prediction_project/
├── notebooks/
│   └── flood_prediction_analysis.ipynb   # full 19-cell analysis pipeline
├── data/
│   ├── 532_dublin_airport.csv            # raw Met Éireann weather data
│   ├── tsvalues.csv                      # raw OPW water-level data
│   ├── merged_with_label.csv             # merged + labelled dataset
│   ├── processed_dataset.csv             # feature-engineered dataset
│   └── split_data.npz                    # train/val/test arrays
├── models/
│   ├── random_forest.pickle
│   ├── svm.pickle
│   ├── lstm_state.pt
│   └── *.pickle / *.csv / *.json         # configs, metrics, CV results
└── figures/                              # 18 output plots
```

## Notebook Pipeline

1. Environment setup & imports
2. Met Éireann weather load
3. OPW water-level load
4. Hourly aggregation & merge
5. Flood labelling (P95 threshold)
6. Feature engineering (32 features)
7. EDA
8. Time-based 70/15/15 split + leakage audit
9. RF training
10. SVM training
11. LSTM training
12. Metrics & evaluation plots
13. Error analysis
14. Time-series plots
15. Deployment simulation

## Requirements

- Python 3.8+
- `pandas`, `numpy`, `scikit-learn`, `torch`, `matplotlib`, `seaborn`

Install dependencies:

```bash
pip install pandas numpy scikit-learn torch matplotlib seaborn
```

Then open `notebooks/flood_prediction_analysis.ipynb` and run all cells.
