# Yahoo Stock Price Forecasting — LSTM & XGBoost

A comprehensive time-series forecasting project that predicts Yahoo stock prices using two distinct approaches: **LSTM (Long Short-Term Memory)** neural networks and **XGBoost** gradient boosting. The project includes extensive exploratory data analysis, statistical testing, seasonal decomposition, and multi-step future forecasting.

---

## Project Architecture

```mermaid
flowchart TB
    subgraph DATA["📂 Data Ingestion"]
        A[Yahoo Stock CSV] --> B[Load & Parse Dates]
        B --> C[Set Date Index]
    end

    subgraph EDA["📊 Exploratory Data Analysis"]
        C --> D[Missing Values Check]
        C --> E[Descriptive Statistics]
        C --> F[Closing Price Trend]
        C --> G[Feature Distributions]
        C --> H[Scatter Matrix]
        C --> I[Correlation Heatmap]
    end

    subgraph STATS["🧪 Statistical Testing"]
        C --> J[T-Test: High vs Low]
        C --> K[ANOVA: Open / High / Low / Close]
    end

    subgraph DECOMP["📈 Seasonal Decomposition"]
        C --> L[Additive Decomposition]
        L --> L1[Trend]
        L --> L2[Seasonality]
        L --> L3[Residuals]
    end

    subgraph XGBOOST["🌲 XGBoost Pipeline"]
        C --> M[Feature Engineering]
        M --> N[Weekly Aggregation]
        N --> O[Lag & Rolling Features]
        O --> P[Label Encode Week Blocks]
        P --> Q[Train / Val Split]
        Q --> R[XGBoost Training]
        R --> S[XGBoost Predictions]
    end

    subgraph LSTM["🧠 LSTM Pipeline"]
        C --> T[MinMax Scaling]
        T --> U[Sliding Window Sequences]
        U --> V[80/20 Train-Test Split]
        V --> W[3-Layer Stacked LSTM]
        W --> X[LSTM Training]
        X --> Y[LSTM Predictions]
        Y --> Z[Future Forecasting]
    end

    subgraph OUTPUT["💾 Outputs"]
        S --> OUT1[XGBoost Forecast Plot]
        Y --> OUT2[LSTM Prediction Plot]
        Z --> OUT3[Future Forecast Plot]
        C --> OUT4[Processed CSV]
        W --> OUT5[Saved LSTM Model .h5]
    end
```

---

## LSTM Model Architecture

```mermaid
flowchart LR
    INPUT["Input\n(60 × 1)"] --> LSTM1["LSTM Layer 1\n50 units\nreturn_sequences=True"]
    LSTM1 --> DROP1["Dropout\n0.2"]
    DROP1 --> LSTM2["LSTM Layer 2\n50 units\nreturn_sequences=True"]
    LSTM2 --> DROP2["Dropout\n0.2"]
    DROP2 --> LSTM3["LSTM Layer 3\n50 units"]
    LSTM3 --> DROP3["Dropout\n0.2"]
    DROP3 --> DENSE1["Dense\n25 units"]
    DENSE1 --> DENSE2["Dense\n1 unit\n(Output)"]

    style INPUT fill:#1E90FF,color:#fff
    style LSTM1 fill:#00CED1,color:#000
    style LSTM2 fill:#00CED1,color:#000
    style LSTM3 fill:#00CED1,color:#000
    style DROP1 fill:#FF6347,color:#fff
    style DROP2 fill:#FF6347,color:#fff
    style DROP3 fill:#FF6347,color:#fff
    style DENSE1 fill:#32CD32,color:#000
    style DENSE2 fill:#FFD700,color:#000
```

---

## XGBoost Feature Engineering Pipeline

```mermaid
flowchart TD
    RAW[Raw Stock Data] --> DATE_FEATS[Extract Date Features\nYear / Month / Day / Week / Quarter]
    DATE_FEATS --> WEEK_BLOCK[Create Week Block IDs]
    WEEK_BLOCK --> AGG[Weekly Aggregation\nMean Close per Week]
    AGG --> LAG[Lag Features\nlag_1, lag_2, lag_3, lag_5]
    AGG --> ROLL[Rolling Window Stats\nmin / mean / max / std\nwindows: 1, 2, 3, 5]
    LAG --> FEAT_MAT[Feature Matrix]
    ROLL --> FEAT_MAT
    FEAT_MAT --> ENCODE[Label Encode Week Blocks]
    ENCODE --> SPLIT[Train: week_block < 300\nVal: week_block ≥ 300]
    SPLIT --> XGB_TRAIN[XGBoost Training\n2000 rounds, early stopping]
    XGB_TRAIN --> PRED[Validation Predictions]

    style RAW fill:#1E90FF,color:#fff
    style FEAT_MAT fill:#FFD700,color:#000
    style XGB_TRAIN fill:#32CD32,color:#000
    style PRED fill:#FF1493,color:#fff
```

---

## Data Flow Overview

```mermaid
flowchart LR
    subgraph Input
        CSV[yahoo_stock.csv]
    end

    subgraph Processing
        CSV --> DF[stock_df\nDatetime Indexed]
        DF --> |Close prices| SCALER[MinMaxScaler\n0-1 Range]
        DF --> |Close + Volume| FE[Feature\nEngineering]
    end

    subgraph Models
        SCALER --> LSTM_M[LSTM\n3 Layers × 50 units]
        FE --> XGB_M[XGBoost\nGradient Boosted Trees]
    end

    subgraph Results
        LSTM_M --> LSTM_P[Train & Test\nPredictions]
        LSTM_M --> FUTURE[30-Day\nFuture Forecast]
        XGB_M --> XGB_P[Validation\nPredictions]
    end

    style CSV fill:#1E90FF,color:#fff
    style LSTM_M fill:#00CED1,color:#000
    style XGB_M fill:#32CD32,color:#000
    style FUTURE fill:#FFD700,color:#000
```

---

## Project Structure

```
Yahoo_stocks/
├── yahoo_stock_combined_analysis.ipynb   # Main notebook (LSTM + XGBoost)
├── yahoo_stock.csv                       # Input dataset
├── README.md                             # This file
├── lstm-sequence-modeling-xgboost.ipynb   # Reference: sequence modeling notebook
└── yahoo-stock-price-forecasting-with-lstm.ipynb  # Reference: LSTM notebook
```

---

## Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | **Imports & Setup** | Libraries, seed fixing, warnings suppression |
| 2 | **Data Loading** | Read CSV, parse dates, set index |
| 3 | **EDA** | Missing values, statistics, line charts, histograms, scatter matrix, correlation |
| 4 | **Statistical Tests** | T-test (High vs Low), ANOVA (Open, High, Low, Close) |
| 5 | **Seasonal Decomposition** | Additive decomposition — trend, seasonality, residuals |
| 6 | **XGBoost** | Weekly aggregation, lag/rolling features, training, predictions |
| 7 | **LSTM** | MinMax scaling, sequence creation, 3-layer LSTM, training, evaluation |
| 8 | **Future Forecasting** | Recursive 30-day ahead prediction using LSTM |
| 9 | **Save Outputs** | Export processed CSV and trained model (.h5) |

---

## Key Hyperparameters

### LSTM
| Parameter | Value |
|-----------|-------|
| Lookback Window | 60 |
| LSTM Units (per layer) | 50 |
| Number of LSTM Layers | 3 |
| Dropout Rate | 0.2 |
| Dense Hidden Units | 25 |
| Optimizer | Adam |
| Loss | MSE |
| Epochs | 10 |
| Batch Size | 1 |

### XGBoost
| Parameter | Value |
|-----------|-------|
| Objective | reg:squarederror |
| Booster | gbtree |
| Max Depth | 5 |
| Learning Rate (eta) | 0.01 |
| Subsample | 0.7 |
| Colsample by Tree | 0.7 |
| Alpha (L1 reg) | 2 |
| Gamma | 1 |
| Max Rounds | 2000 |
| Early Stopping | 150 rounds |

---

## Evaluation Metrics

| Metric | Used For |
|--------|----------|
| **RMSE** (Root Mean Squared Error) | Both LSTM & XGBoost |
| **MAE** (Mean Absolute Error) | LSTM |

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Statistics | SciPy (T-test, ANOVA), Statsmodels (seasonal decompose) |
| ML / DL | XGBoost, TensorFlow / Keras (LSTM) |
| Preprocessing | Scikit-learn (MinMaxScaler, LabelEncoder) |

---

## How to Run

1. Place `yahoo_stock.csv` in the project directory (or update `data_path` in the notebook).
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn plotly scipy scikit-learn xgboost tensorflow statsmodels
   ```
3. Open `yahoo_stock_combined_analysis.ipynb` and run all cells sequentially.

---

## Dataset

- **Source**: [Kaggle — Time Series Forecasting with Yahoo Stock Price](https://www.kaggle.com/datasets)
- **File**: `yahoo_stock.csv`
- **Columns**: Date, Open, High, Low, Close, Adj Close, Volume

---

## License

This project is for educational and research purposes.
