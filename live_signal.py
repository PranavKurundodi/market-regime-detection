import numpy as np
import pandas as pd
import pickle
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────

TICKER  = "^GSPC"
VIX     = "^VIX"
LOOKBACK = 300      # days to download — enough for all rolling windows

# ── LOAD MODEL ARTIFACTS ──────────────────────────────────────────────────────

with open("data/hmm_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("data/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("data/state_labels.pkl", "rb") as f:
    state_labels = pickle.load(f)

# reverse map: regime name → state index
label_to_state = {v: k for k, v in state_labels.items()}

# ── DOWNLOAD LATEST DATA ──────────────────────────────────────────────────────

price = yf.download(TICKER, period=f"{LOOKBACK}d", auto_adjust=True, progress=False)
vix   = yf.download(VIX,   period=f"{LOOKBACK}d", auto_adjust=True, progress=False)

if isinstance(price.columns, pd.MultiIndex):
    price.columns = price.columns.get_level_values(0)
if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(0)

price = price[["Close"]]
vix   = vix[["Close"]].rename(columns={"Close": "VIX"})
df    = price.join(vix, how="inner").dropna()

# ── COMPUTE FEATURES ──────────────────────────────────────────────────────────

df["return_1d"]      = np.log(df["Close"] / df["Close"].shift(1))
df["return_21d"]     = np.log(df["Close"] / df["Close"].shift(21))
df["return_63d"]     = np.log(df["Close"] / df["Close"].shift(63))
df["volatility_21d"] = df["return_1d"].rolling(21).std() * np.sqrt(252)
df["vix_change_5d"]  = df["VIX"] - df["VIX"].shift(5)
df["price_vs_200ma"] = (df["Close"] / df["Close"].rolling(200).mean()) - 1

feature_cols = ["VIX", "return_1d", "return_21d", "return_63d",
                "volatility_21d", "vix_change_5d", "price_vs_200ma"]

df.dropna(inplace=True)
features = df[feature_cols]

# ── SCALE AND RUN FORWARD ALGORITHM ──────────────────────────────────────────

scaled = scaler.transform(features)

# predict_proba runs the forward algorithm
# returns shape (n_days, n_states) — probability of each state per day
proba  = model.predict_proba(scaled)

# today = last row
today_proba  = proba[-1]
yesterday_proba = proba[-2]

today_state     = int(np.argmax(today_proba))
yesterday_state = int(np.argmax(yesterday_proba))

today_regime     = state_labels[today_state]
yesterday_regime = state_labels[yesterday_state]
today_confidence = today_proba[today_state] * 100

# ── COUNT CONSECUTIVE DAYS IN CURRENT REGIME ─────────────────────────────────

all_states  = model.predict(scaled)
streak      = 1
for s in reversed(all_states[:-1]):
    if s == today_state:
        streak += 1
    else:
        break

# ── STRATEGY POSTURE ──────────────────────────────────────────────────────────

posture = {
    "Bull":    {"Momentum": "RUN  (full size)",   "Mean Rev": "PAUSE",          "Hedges": "OFF"},
    "Ranging": {"Momentum": "REDUCE (50% size)",  "Mean Rev": "RUN",            "Hedges": "OFF"},
    "Bear":    {"Momentum": "PAUSE",              "Mean Rev": "REDUCE (50%)",   "Hedges": "ON"},
    "Crisis":  {"Momentum": "OFF",               "Mean Rev": "OFF",            "Hedges": "MAXIMUM"},
}[today_regime]

# ── PRINT SIGNAL ──────────────────────────────────────────────────────────────

today_date  = df.index[-1].date()
today_close = df["Close"].iloc[-1]
today_vix   = df["VIX"].iloc[-1]

print("\n── Market Regime Signal ─────────────────────────────────────────────────")
print(f"  Date:    {today_date}")
print(f"  Close:   {today_close:.2f}")
print(f"  VIX:     {today_vix:.1f}")
print()
print(f"  Current Regime:  {today_regime.upper()}  (confidence: {today_confidence:.1f}%)")
print()
print("  Probabilities:")
for state_idx, prob in enumerate(today_proba):
    name  = state_labels[state_idx]
    bar   = "█" * int(prob * 30)
    print(f"    {name:<10}  {prob*100:>5.1f}%  {bar}")
print()

if today_regime == yesterday_regime:
    print(f"  Previous regime: {yesterday_regime}  (no change — {streak} consecutive days)")
else:
    print(f"  Previous regime: {yesterday_regime}  *** TRANSITION DETECTED ***")

print()
print("  Strategy posture:")
for action, value in posture.items():
    print(f"    {action:<12}  {value}")
print("─" * 75)
