import numpy as np
import pandas as pd
import pickle
import os
from hmmlearn.hmm import GaussianHMM

# ── LOAD ──────────────────────────────────────────────────────────────────────

scaled   = np.load("data/scaled_features.npy")
features = pd.read_csv("data/features.csv", index_col="Date", parse_dates=True)
cols     = list(features.columns)

print(f"Training on {scaled.shape[0]} days, {scaled.shape[1]} features")

# ── TRAIN — MULTIPLE RESTARTS ─────────────────────────────────────────────────

N_STATES   = 4
N_RESTARTS = 50
best_model = None
best_score = -np.inf

print(f"\nRunning {N_RESTARTS} random restarts...")

for seed in range(N_RESTARTS):
    model = GaussianHMM(
        n_components    = N_STATES,
        covariance_type = "full",
        n_iter          = 100,
        random_state    = seed,
        tol             = 1e-4,
    )
    try:
        model.fit(scaled)
        score = model.score(scaled)
        if score > best_score:
            best_score = score
            best_model = model
    except Exception:
        continue

print(f"Best log-likelihood: {best_score:.2f}")

# ── UNSCALE EMISSION MEANS ────────────────────────────────────────────────────

with open("data/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

unscaled_means = scaler.inverse_transform(best_model.means_)

ret_idx = cols.index("return_21d")
vix_idx = cols.index("VIX")
vol_idx = cols.index("volatility_21d")

ret_means = unscaled_means[:, ret_idx]
vix_means = unscaled_means[:, vix_idx]
vol_means = unscaled_means[:, vol_idx]

# ── LABEL THE STATES ──────────────────────────────────────────────────────────

# Normalize each signal to 0-1 range for scoring
ret_norm = (ret_means - ret_means.min()) / (ret_means.max() - ret_means.min())
vix_norm = (vix_means - vix_means.min()) / (vix_means.max() - vix_means.min())
vol_norm = (vol_means - vol_means.min()) / (vol_means.max() - vol_means.min())

# Bull:    high return, low VIX, low vol
# Crisis:  low return,  high VIX, high vol
vix_order = np.argsort(vix_means)   # lowest to highest VIX

state_labels = {
    int(vix_order[0]): "Bull",
    int(vix_order[1]): "Ranging",
    int(vix_order[2]): "Bear",
    int(vix_order[3]): "Crisis",
}

# ── PRINT EMISSION MEANS ──────────────────────────────────────────────────────

print("\n── Learned emission means (original scale) ──────────────────────────────")
print(f"{'State':<10} {'Label':<10} {'ret_1d':>8} {'ret_21d':>8} {'vol_21d':>8} {'VIX':>6} {'vs200MA':>8}")
print("─" * 65)

for s in range(N_STATES):
    m = unscaled_means[s]
    print(
        f"State {s:<4}"
        f"  {state_labels[s]:<10}"
        f"  {m[cols.index('return_1d')]*100:>6.3f}%"
        f"  {m[ret_idx]*100:>6.2f}%"
        f"  {m[vol_idx]*100:>6.1f}%"
        f"  {m[vix_idx]:>6.1f}"
        f"  {m[cols.index('price_vs_200ma')]*100:>6.1f}%"
    )

print("\nExpected:")
print("  Bull:    highest return, lowest VIX, lowest vol, positive vs200MA")
print("  Crisis:  lowest return,  highest VIX, highest vol, negative vs200MA")
print("  Bear:    negative return, elevated VIX")
print("  Ranging: near-zero return, moderate VIX")

# ── PRINT TRANSITION MATRIX ───────────────────────────────────────────────────

print("\n── Transition matrix ────────────────────────────────────────────────────")
header = f"{'':>12}" + "".join(f"  {state_labels[s]:<10}" for s in range(N_STATES))
print(header)
for r in range(N_STATES):
    row = f"{state_labels[r]:<12}"
    for c in range(N_STATES):
        row += f"  {best_model.transmat_[r, c]:.3f}     "
    print(row)

# ── SAVE ──────────────────────────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)

with open("data/hmm_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("data/state_labels.pkl", "wb") as f:
    pickle.dump(state_labels, f)

print("\nModel saved to data/hmm_model.pkl")
print("Labels saved to data/state_labels.pkl")
