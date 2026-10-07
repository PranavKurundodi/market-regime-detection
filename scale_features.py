import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler

# ── LOAD ──────────────────────────────────────────────────────────────────────

features = pd.read_csv("data/features.csv", index_col="Date", parse_dates=True)
print(f"Loaded {len(features)} rows, {features.shape[1]} features")

# ── BEFORE SCALING ────────────────────────────────────────────────────────────

print("\n── Before scaling ───────────────────────────────────────────────────────")
print(f"{'Feature':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
print("─" * 55)
for col in features.columns:
    print(
        f"{col:<20}"
        f"  {features[col].mean():>8.4f}"
        f"  {features[col].std():>8.4f}"
        f"  {features[col].min():>8.4f}"
        f"  {features[col].max():>8.4f}"
    )

# ── SCALE ─────────────────────────────────────────────────────────────────────

scaler = StandardScaler()
scaled = scaler.fit_transform(features)

# ── AFTER SCALING ─────────────────────────────────────────────────────────────

print("\n── After scaling ────────────────────────────────────────────────────────")
print(f"{'Feature':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
print("─" * 55)
for i, col in enumerate(features.columns):
    print(
        f"{col:<20}"
        f"  {scaled[:, i].mean():>8.4f}"
        f"  {scaled[:, i].std():>8.4f}"
        f"  {scaled[:, i].min():>8.4f}"
        f"  {scaled[:, i].max():>8.4f}"
    )

print("\nEvery feature should now have mean ≈ 0.0 and std ≈ 1.0")

# ── SAVE ──────────────────────────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)

np.save("data/scaled_features.npy", scaled)
print(f"\nScaled features saved to data/scaled_features.npy  —  shape: {scaled.shape}")

with open("data/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("Scaler saved to data/scaler.pkl")