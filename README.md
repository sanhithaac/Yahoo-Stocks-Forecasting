# Yahoo Stocks Forecasting

## Overview
Stock price prediction is the task of forecasting the future value of a given stock. This project utilizes historical daily close prices for the S&P 500 Index (ticker: `^GSPC`) from Yahoo Finance to prepare and compare forecasting solutions.

We explore various approaches ranging from traditional time series forecasting to modern deep learning models like LSTM (Long Short-Term Memory) networks and Transformers, with a specific interest in understanding and modeling unpredictable market turbulence ("Black Swan" events).

## Key Concepts
- **Time Series Forecasting**: Analyzing time-ordered data points to extract meaningful statistics and characteristics.
- **Deep Learning**: Implementing LSTM and Transformer models for sequence prediction.
- **Black Swan Events**: Exploring the impact of rare, unpredictable, and high-consequence events on market models.

## Dataset
The dataset contains historical stock price information including:
- **Date**: Trading date
- **High/Low**: Maximum and minimum prices during the day
- **Open/Close**: Opening and closing prices
- **Volume**: Total trading activity
- **Adj Close**: Corporate action-adjusted closing price

## Structure
- `data/`: Contains the dataset (e.g., `yahoo_stock.csv`).
- `notebooks/`: Jupyter notebooks for exploratory data analysis (EDA) and modeling.
- `src/`: Source code for data processing and model definitions.

## Getting Started
1. Clone the repository.
2. Install dependencies (coming soon).
3. Run the notebooks to explore the data and train models.

## License
Public Domain (CC0)
