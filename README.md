# Market Regime Detection System

A probabilistic market regime detection system using Hidden Markov Models (HMM) to classify S&P 500 market conditions into Bull, Bear, Ranging, and Crisis states. Includes a full backtesting engine that validates regime-aware strategy outperforms buy-and-hold across 19 years of data.

---

## Results

| Metric | Buy and Hold | Regime Filtered |
|---|---|---|
| Total Return | 392.7% | 504.8% |
| Annualized Return | 9.0% | 10.2% |
| Sharpe Ratio | 0.33 | 0.96 |
| Max Drawdown | -56.3% | -8.0% |
| Days in Market | 100% | 57% |

Sharpe ratio improved 3x and maximum drawdown reduced by 86%, while being invested only 57% of the time.

---

## How It Works

### The Four Regimes

| Regime | VIX | Volatility | Returns | Description |
|---|---|---|---|---|
| Bull | ~13 | ~8% | Positive | Calm uptrend, low fear |
| Ranging | ~17 | ~12% | Near zero | Sideways, indecision |
| Bear | ~23 | ~20% | Negative | Elevated fear, downtrend |
| Crisis | ~40 | ~43% | Sharply negative | Panic, extreme volatility |

### Signal Pipeline

Seven features computed from daily price and VIX data:

- `return_1d` — daily log return
- `return_21d` — 1-month rolling return
- `return_63d` — 3-month rolling return
- `volatility_21d` — 21-day realized volatility, annualized
- `VIX` — CBOE VIX level
- `vix_change_5d` — VIX 5-day change (direction of fear)
- `price_vs_200ma` — price distance from 200-day moving average

### Model

A `GaussianHMM` with 4 hidden states trained via Baum-Welch on 19 years of S&P 500 data (2007-2026). Multiple random restarts (n=50) used to avoid local optima. States are labeled post-training by sorting on VIX emission means.

The Forward Algorithm runs daily on new data to output a probability distribution over the four regimes.

### Strategy Adapter

| Regime | Momentum | Mean Reversion | Hedges |
|---|---|---|---|
| Bull | Full size | Pause | Off |
| Ranging | 50% size | Run | Off |
| Bear | Pause | 50% size | On |
| Crisis | Off | Off | Maximum |

---

## Validation

Known historical dates correctly labeled:

| Date | Event | Label | VIX | Vol |
|---|---|---|---|---|
| 2008-10-24 | GFC peak | Crisis | 79.1 | 80.3% |
| 2009-03-09 | S&P bottom | Crisis | 49.7 | 39.0% |
| 2017-06-01 | Mid bull | Bull | 9.9 | 8.3% |
| 2020-03-23 | COVID bottom | Crisis | 61.6 | 84.7% |
| 2022-06-17 | Bear market | Bear | 31.1 | 28.8% |

---

## Setup

```bash
git clone https://github.com/PranavKurundodi/market-regime-detection.git
cd market-regime-detection
pip install -r requirements.txt
```

---

## Usage

Run each step in order:

```bash
# Step 1: Download S&P 500 and VIX data
python data_fetch_yfinance.py

# Step 2: Compute 7 features
python calculate_features.py

# Step 3: Scale features
python scale_features.py

# Step 4: Train HMM (50 random restarts, ~20 seconds)
python train_model.py

# Step 5: Label history and validate
python historical_validation.py

# Step 6: Backtest regime-filtered vs buy-and-hold
python backtest_strategy.py

# Step 7: Run live signal (today's regime)
python live_signal.py
```

### Live Signal Output

```
── Market Regime Signal ─────────────────────────────────────────────────
  Date:    2026-10-06
  Close:   7818.93
  VIX:     15.0

  Current Regime:  RANGING  (confidence: 98.8%)

  Probabilities:
    Bull          1.2%
    Crisis        0.0%
    Bear          0.0%
    Ranging      98.8%  █████████████████████████████

  Previous regime: Ranging  (no change — 58 consecutive days)

  Strategy posture:
    Momentum      REDUCE (50% size)
    Mean Rev      RUN
    Hedges        OFF
─────────────────────────────────────────────────────────────────────────
```

---

## Stack

Python, hmmlearn, pandas, NumPy, yfinance, scikit-learn

---

## Author

[Pranav Kurundodi](https://github.com/PranavKurundodi)
