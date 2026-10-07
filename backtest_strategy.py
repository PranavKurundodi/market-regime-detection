import numpy as np
import pandas as pd

# ── LOAD ──────────────────────────────────────────────────────────────────────

features = pd.read_csv("data/features.csv",      index_col="Date", parse_dates=True)
labels   = pd.read_csv("data/regime_labels.csv", index_col="Date", parse_dates=True)

df = features[["return_1d"]].join(labels[["regime"]], how="inner")
df.dropna(inplace=True)
print(f"Backtest period: {df.index[0].date()} to {df.index[-1].date()}  ({len(df)} days)\n")

# ── STRATEGY RETURNS ──────────────────────────────────────────────────────────

# Strategy A: buy and hold — invested every day
df["ret_bnh"] = df["return_1d"]

# Strategy B: regime filtered — only invest in Bull or Ranging
df["invested"] = df["regime"].isin(["Bull", "Ranging"]).astype(int)
df["ret_reg"]  = df["return_1d"] * df["invested"]

# ── PERFORMANCE METRICS ───────────────────────────────────────────────────────

RISK_FREE_RATE = 0.02   # 2% annual
TRADING_DAYS   = 252

def metrics(returns, label):
    cum      = np.exp(returns.cumsum())           # cumulative wealth
    total_r  = cum.iloc[-1] - 1                   # total return
    n_years  = len(returns) / TRADING_DAYS
    ann_r    = (1 + total_r) ** (1 / n_years) - 1

    excess   = returns - RISK_FREE_RATE / TRADING_DAYS
    sharpe   = excess.mean() / returns.std() * np.sqrt(TRADING_DAYS)

    # max drawdown
    roll_max = cum.cummax()
    drawdown = (cum - roll_max) / roll_max
    max_dd   = drawdown.min()

    # days in market
    days_in  = (returns != 0).sum()
    pct_in   = days_in / len(returns) * 100

    return {
        "Strategy":        label,
        "Total Return":    f"{total_r*100:.1f}%",
        "Ann. Return":     f"{ann_r*100:.1f}%",
        "Sharpe Ratio":    f"{sharpe:.2f}",
        "Max Drawdown":    f"{max_dd*100:.1f}%",
        "Days in Market":  f"{days_in} ({pct_in:.0f}%)",
    }

bnh = metrics(df["ret_bnh"], "Buy and Hold")
reg = metrics(df["ret_reg"], "Regime Filtered")

# ── PRINT COMPARISON ──────────────────────────────────────────────────────────

print("── Strategy comparison ──────────────────────────────────────────────────")
keys = ["Total Return", "Ann. Return", "Sharpe Ratio", "Max Drawdown", "Days in Market"]
print(f"  {'Metric':<20} {'Buy and Hold':>15} {'Regime Filtered':>17}")
print("  " + "─" * 55)
for k in keys:
    print(f"  {k:<20} {bnh[k]:>15} {reg[k]:>17}")

# ── YEAR BY YEAR ──────────────────────────────────────────────────────────────

print("\n── Year by year returns ─────────────────────────────────────────────────")
print(f"  {'Year':<6} {'Buy&Hold':>10} {'Reg.Filter':>12} {'Regime days':>20}")
print("  " + "─" * 52)

for year, grp in df.groupby(df.index.year):
    r_bnh = (np.exp(grp["ret_bnh"].sum()) - 1) * 100
    r_reg = (np.exp(grp["ret_reg"].sum()) - 1) * 100
    dist  = grp["regime"].value_counts().to_dict()
    dist_str = "  ".join(f"{k}:{v}" for k, v in sorted(dist.items()))
    print(f"  {year:<6} {r_bnh:>+9.1f}%  {r_reg:>+10.1f}%    {dist_str}")

# ── SAVE ──────────────────────────────────────────────────────────────────────

df["cum_bnh"] = np.exp(df["ret_bnh"].cumsum())
df["cum_reg"] = np.exp(df["ret_reg"].cumsum())
df[["cum_bnh", "cum_reg", "regime"]].to_csv("data/backtest_results.csv")
print("\nSaved to data/backtest_results.csv")
