import numpy as np
import pandas as pd
import pickle

# ── LOAD ──────────────────────────────────────────────────────────────────────

scaled   = np.load("data/scaled_features.npy")
features = pd.read_csv("data/features.csv", index_col="Date", parse_dates=True)

with open("data/hmm_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("data/state_labels.pkl", "rb") as f:
    state_labels = pickle.load(f)

print(f"Loaded {len(features)} days")
print(f"State labels: {state_labels}\n")

# ── RUN VITERBI ───────────────────────────────────────────────────────────────

# model.predict() runs the Viterbi algorithm
# returns an array of state indices, one per day
state_seq = model.predict(scaled)

# Map state indices to regime names
regime_seq = [state_labels[s] for s in state_seq]

# Attach to dataframe
features["state"]  = state_seq
features["regime"] = regime_seq

# ── REGIME DISTRIBUTION ───────────────────────────────────────────────────────

print("── Regime distribution ──────────────────────────────────────────────────")
total = len(features)
for regime in ["Bull", "Ranging", "Bear", "Crisis"]:
    count = (features["regime"] == regime).sum()
    pct   = count / total * 100
    print(f"  {regime:<10}  {count:>5} days  ({pct:.1f}%)")

# ── KNOWN DATE CHECK ──────────────────────────────────────────────────────────

print("\n── Known date validation ────────────────────────────────────────────────")
check_dates = {
    "GFC peak        2008-10-24": "2008-10-24",
    "S&P bottom      2009-03-09": "2009-03-09",
    "Mid bull        2017-06-01": "2017-06-01",
    "COVID bottom    2020-03-23": "2020-03-23",
    "Post-COVID rally 2020-11-01": "2020-11-01",
    "Bear market     2022-06-17": "2022-06-17",
}

print(f"  {'Date':<30} {'Regime':<10} {'VIX':>6} {'ret_21d':>8} {'vol_21d':>8}")
print("  " + "─" * 68)

for label, date in check_dates.items():
    try:
        row = features.loc[date]
    except KeyError:
        idx = features.index.searchsorted(date)
        row = features.iloc[idx]
    print(
        f"  {label:<30}"
        f"  {row['regime']:<10}"
        f"  {row['VIX']:>5.1f}"
        f"  {row['return_21d']*100:>7.2f}%"
        f"  {row['volatility_21d']*100:>7.1f}%"
    )

print("\nExpected:")
print("  GFC peak, COVID bottom        → Crisis")
print("  S&P bottom, post-COVID rally  → Bear or Ranging (recovering)")
print("  Mid bull 2017                 → Bull")
print("  Bear market 2022              → Bear")

# ── CONSECUTIVE DAYS IN REGIME ────────────────────────────────────────────────

print("\n── Average consecutive days per regime ──────────────────────────────────")
streaks = {"Bull": [], "Ranging": [], "Bear": [], "Crisis": []}
current_regime = regime_seq[0]
streak = 1
for r in regime_seq[1:]:
    if r == current_regime:
        streak += 1
    else:
        streaks[current_regime].append(streak)
        current_regime = r
        streak = 1
streaks[current_regime].append(streak)

for regime in ["Bull", "Ranging", "Bear", "Crisis"]:
    s = streaks[regime]
    if s:
        print(f"  {regime:<10}  avg: {np.mean(s):>5.1f} days   max: {max(s):>5} days")

# ── SAVE ──────────────────────────────────────────────────────────────────────

features[["regime", "state", "VIX", "return_1d", "return_21d",
          "volatility_21d", "price_vs_200ma"]].to_csv("data/regime_labels.csv")

print("\nSaved to data/regime_labels.csv")
