# 📈 Amazon Stock Price Prediction using LSTM Neural Network

A complete end-to-end Deep Learning project that predicts **Amazon (AMZN) stock closing prices** using a stacked **LSTM neural network** built with **PyTorch**.

---

## 🎯 Project Overview

This project implements the full ML pipeline:

**Data Loading → Preprocessing → Model Design → Training → Evaluation → Future Forecasting**

| Detail | Value |
|--------|-------|
| Stock | Amazon (AMZN) |
| Data Range | Jan 2015 – Jan 2024 (~9 years) |
| Trading Days | 2,266 |
| Target | Next-day Closing Price |
| Framework | PyTorch |

---

## 📊 Dataset

**File:** `AMZN.csv` — sourced from Yahoo Finance  
**Features:** Open, High, Low, **Close** (target), Volume  
**Price range:** ~$15 – $188 (post 20:1 stock split adjusted)

---

## 🧠 Model Architecture

```
Input: [batch, 60 timesteps, 1 feature]
    ↓
Stacked LSTM  (2 layers, hidden=128, dropout=0.2)
    ↓
BatchNorm1d
    ↓
Fully Connected: 128 → 64 → 1
    ↓
Output: Predicted closing price
```

**Total trainable parameters:** ~200K

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Look-back window | 60 days |
| Train / Test split | 80% / 20% |
| Batch size | 32 |
| Hidden size | 128 |
| LSTM layers | 2 |
| Dropout | 0.2 |
| Optimizer | Adam (lr=0.001) |
| Loss | MSE |
| Epochs (max) | 60 |
| Early stopping patience | 12 |

---

## 📉 Results

| Metric | Value |
|--------|-------|
| RMSE | $19.77 |
| MAE | $17.03 |
| MAPE | 14.54% |
| R² | -0.006 |

### Baseline Comparison

| Model | RMSE |
|-------|------|
| Naive (yesterday's price) | $3.07 |
| Linear Regression | $3.27 |
| **LSTM (ours)** | **$19.77** |

---

## 📁 Project Structure

```
├── AMZN_LSTM_Stock_Prediction.ipynb   # Main notebook
├── AMZN.csv                           # Dataset
├── best_amzn_lstm.pth                 # Saved model weights
├── amzn_lstm_config.json              # Training config & metrics
├── amzn_raw_price.png                 # Historical price chart
├── amzn_training_loss.png             # Loss curve
├── amzn_predictions.png               # Actual vs Predicted
├── amzn_residuals.png                 # Residual analysis
├── amzn_forecast.png                  # 30-day forecast
├── amzn_comparison.png                # Model comparison bar chart
└── README.md
```

---

## 🚀 How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/iamarjunsrivastava-collab/Amazon-Stock-Price-Prediction-using-LSTM-Neural-Network.git
   cd Amazon-Stock-Price-Prediction-using-LSTM-Neural-Network
   ```

2. Install dependencies:
   ```bash
   pip install torch numpy pandas matplotlib scikit-learn
   ```

3. Open the notebook:
   ```bash
   jupyter notebook AMZN_LSTM_Stock_Prediction.ipynb
   ```

4. Run all cells top to bottom — no internet required, uses the included `AMZN.csv`.

---

## 🔧 Tech Stack

- **Python 3.x**
- **PyTorch** — LSTM model
- **pandas** — data handling
- **scikit-learn** — scaling & metrics
- **matplotlib** — visualizations

---

## 👤 Author

**Arjun Srivastava**  
B.Tech CSE (Data Science) | Semester VI
