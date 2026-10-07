import pandas as pd
import numpy as np
import os

# ── LOAD ──────────────────────────────────────────────────────────────────────

df = pd.read_csv("data/raw_data.csv", index_col="Date", parse_dates=True)
print(f"Loaded {len(df)} rows from raw_data.csv")

# ── COMPUTE FEATURES ──────────────────────────────────────────────────────────

df["return_1d"]      = np.log(df["Close"] / df["Close"].shift(1))
df["return_21d"]     = np.log(df["Close"] / df["Close"].shift(21))
df["return_63d"]     = np.log(df["Close"] / df["Close"].shift(63))
df["volatility_21d"] = df["return_1d"].rolling(21).std() * np.sqrt(252)
df["vix_change_5d"]  = df["VIX"] - df["VIX"].shift(5)
df["price_vs_200ma"] = (df["Close"] / df["Close"].rolling(200).mean()) - 1

# ── DROP RAWS AND NaNs ────────────────────────────────────────────────────────

features = df.drop(columns=["Close"])
before   = len(features)
features.dropna(inplace=True)
print(f"After dropna: {len(features)} rows  (dropped {before - len(features)})")

# ── SANITY CHECK ──────────────────────────────────────────────────────────────

periods = {
    "Bull    2017":      ("2017-01-01", "2017-12-31"),
    "Bear    2022":      ("2022-01-01", "2022-12-31"),
    "Crisis  Mar-2020":  ("2020-03-01", "2020-03-31"),
    "Ranging 2015-2016": ("2015-01-01", "2016-12-31"),
}

cols = ["return_1d", "return_21d", "volatility_21d", "VIX", "price_vs_200ma"]

print("\n── Sanity check (period averages) ───────────────────────────────────────")
print(f"{'Period':<22} {'ret_1d':>8} {'ret_21d':>8} {'vol_21d':>8} {'VIX':>6} {'vs200MA':>8}")
print("─" * 68)

for label, (start, end) in periods.items():
    p = features.loc[start:end]
    if len(p) < 5:
        print(f"{label:<22}  not enough data")
        continue
    print(
        f"{label:<22}"
        f"  {p['return_1d'].mean()*100:>6.3f}%"
        f"  {p['return_21d'].mean()*100:>6.2f}%"
        f"  {p['volatility_21d'].mean()*100:>6.1f}%"
        f"  {p['VIX'].mean():>6.1f}"
        f"  {p['price_vs_200ma'].mean()*100:>6.1f}%"
    )

print("\nExpected:")
print("  Bull:    positive returns, vol <15%, VIX <20, price above 200MA")
print("  Bear:    negative returns, vol >20%, VIX >25, price below 200MA")
print("  Crisis:  very negative returns, vol >50%, VIX >50")
print("  Ranging: near-zero returns, moderate vol and VIX")

# ── SAVE ──────────────────────────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)
features.to_csv("data/features.csv")
print(f"\nSaved to data/features.csv  —  shape: {features.shape}")
print(f"Columns: {list(features.columns)}")
 