import yfinance as yf
import pandas as pd
import os

# ── CONFIG ────────────────────────────────────────────────────────────────────

NIFTY_TICKER = "^GSPC"
VIX_TICKER   = "^VIX"
START        = "2007-01-01"
END          = "2026-05-31"
OUTPUT_PATH  = "data/raw_data.csv"

# ── DOWNLOAD ──────────────────────────────────────────────────────────────────

def download(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Close"]].copy()


# ── MAIN ──────────────────────────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)

# Nifty
nifty = download(NIFTY_TICKER, START, END)
nifty.columns = ["Close"]
print(f"Nifty:  {len(nifty)} rows,  {nifty.index[0].date()} to {nifty.index[-1].date()}")

# India VIX — fall back to CBOE VIX if unavailable
vix = download(VIX_TICKER, START, END)
if len(vix) < 100:
    print("India VIX unavailable, falling back to CBOE VIX (^VIX)")
    vix = download("^VIX", START, END)
vix.columns = ["VIX"]
print(f"VIX:    {len(vix)} rows,  {vix.index[0].date()} to {vix.index[-1].date()}")

# ── JOIN AND CLEAN ────────────────────────────────────────────────────────────

df = nifty.join(vix, how="inner")
print(f"\nAfter join:   {len(df)} rows")

before = len(df)
df.dropna(inplace=True)
print(f"After dropna: {len(df)} rows  (dropped {before - len(df)})")

# ── SAVE ──────────────────────────────────────────────────────────────────────

df.to_csv(OUTPUT_PATH)
print(f"\nSaved to {OUTPUT_PATH}")

# ── SANITY CHECK ──────────────────────────────────────────────────────────────

print("\n── Sanity check ─────────────────────────────────────────")
check_dates = {
    "Pre-COVID calm  (2020-01-02)": "2020-01-02",
    "COVID crash     (2020-03-23)": "2020-03-23",
    "Mid bear market (2022-06-17)": "2022-06-17",
    "Recent          (2024-01-02)": "2024-01-02",
}

for label, date in check_dates.items():
    try:
        row = df.loc[date]
        print(f"{label}  →  Close: {row['Close']:.1f}   VIX: {row['VIX']:.1f}")
    except KeyError:
        # market holiday — grab nearest available date
        nearest = df.index[df.index.searchsorted(date)]
        row = df.loc[nearest]
        print(f"{label}  →  Close: {row['Close']:.1f}   VIX: {row['VIX']:.1f}  (nearest: {nearest.date()})")

print("\nExpected:")
print("  Pre-COVID:  high Close (~12000+),  low VIX  (<20)")
print("  COVID crash: low Close (~7500),   high VIX (>50)")
print("  Bear 2022:  mid Close (~15500),   mid VIX  (20-30)")
