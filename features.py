"""Data cleaning and feature engineering shared by the notebook and predict.py."""
import numpy as np
import pandas as pd

TICKERS = ["CL=F", "ES=F", "GC=F", "NQ=F"]

BASE_FEATURES = [
    "Parkinson_vol", "Log_ret", "Abs_ret", "Overnight_gap",
    "Vol_lag1", "Vol_ma5", "Vol_ma21", "Vol_std5", "Vol_ratio_5_21",
    "LogVol", "LogVol_ma5", "LogVol_ma21",
    "Rel_volume", "VIX", "VIX_chg", "TNX", "TNX_chg", "DayOfWeek",
]
TICKER_COLS = [f"Ticker_{t}" for t in TICKERS]
FEATURE_COLS = BASE_FEATURES + TICKER_COLS

# Columns that go through StandardScaler for linear models / MLP (everything but the ticker dummies)
NUMERIC_COLS = BASE_FEATURES

MAX_GAP_DAYS = 7  # longest legitimate gap between two consecutive sessions (long holiday weekends)


GC_VALID_FROM = "2008-01-01"  # before this, 44% of GC=F bars have zero range, in multi-week blocks (stale quotes)


def clean_bars(df):
    """Drop invalid daily bars.

    Invalid = any non-positive price (e.g. WTI on 2020-04-20/21), High <= Low
    (zero-range bars = stale quotes in the yfinance feed), or GC=F before 2008
    (zero-range bars come in multi-week blocks there, so dropping them would leave holes of up to 36 days).
    Returns the cleaned frame and the number of removed bars per ticker.
    """
    bad = (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1) | (df["High"] <= df["Low"])
    bad |= (df["Ticker"] == "GC=F") & (df["Date"] < GC_VALID_FROM)
    removed = bad.groupby(df["Ticker"]).sum().rename("bars_removed")
    return df.loc[~bad].reset_index(drop=True), removed

def build_features(df_in, with_target=True):
    """Build per-ticker features at day t; the target is the Parkinson vol (%) at the next session.

    with_target=False is used at inference time: the last row of each ticker is kept
    (it has no t+1 yet) and no target is computed.
    """
    df = df_in.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    g = df.groupby("Ticker")

    # Calendar sanity: consecutive sessions of a ticker must not be far apart
    # (holes left by removed bars would make lags / rolling windows / target span weeks)
    gap_prev = g["Date"].diff().dt.days
    hole = gap_prev > MAX_GAP_DAYS
    if with_target:
        hole |= g["Date"].diff(-1).dt.days.abs() > MAX_GAP_DAYS
    # 1. Parkinson daily volatility (%). Bars with High <= Low were removed by clean_bars,
    #    so no artificial clipping is needed.
    hl = np.log(df["High"] / df["Low"])
    df["Parkinson_vol"] = hl / (2.0 * np.sqrt(np.log(2.0))) * 100

    g = df.groupby("Ticker")
    df["Log_ret"] = g["Close"].transform(lambda x: np.log(x / x.shift(1))) * 100
    df["Abs_ret"] = df["Log_ret"].abs()
    df["Overnight_gap"] = ((df["Open"] - g["Close"].shift(1)) / g["Close"].shift(1)).abs() * 100

    # Volatility clustering (HAR-style: daily, weekly, monthly components)
    df["Vol_lag1"] = g["Parkinson_vol"].shift(1)
    df["Vol_ma5"] = g["Parkinson_vol"].transform(lambda x: x.rolling(5).mean())
    df["Vol_ma21"] = g["Parkinson_vol"].transform(lambda x: x.rolling(21).mean())
    df["Vol_std5"] = g["Parkinson_vol"].transform(lambda x: x.rolling(5).std())
    df["Vol_ratio_5_21"] = df["Vol_ma5"] / (df["Vol_ma21"] + 1e-6)

    # Log versions (log-HAR)
    df["LogVol"] = np.log(df["Parkinson_vol"])
    df["LogVol_ma5"] = np.log(df["Vol_ma5"])
    df["LogVol_ma21"] = np.log(df["Vol_ma21"])

    vol_ma20 = g["Volume"].transform(lambda x: x.rolling(20).mean())
    df["Rel_volume"] = df["Volume"] / (vol_ma20 + 1.0)

    df["VIX_chg"] = g["VIX"].pct_change() * 100
    df["TNX_chg"] = g["TNX"].pct_change() * 100
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    needed = list(BASE_FEATURES)
    if with_target:
        df["Target_vol_next"] = g["Parkinson_vol"].shift(-1)
        df["Target_date"] = g["Date"].shift(-1)
        needed += ["Target_vol_next", "Target_date"]

    n_hole = int(hole.sum())
    out = df.loc[~hole].dropna(subset=needed).reset_index(drop=True)
    if with_target:
        assert ((out["Target_date"] - out["Date"]).dt.days <= MAX_GAP_DAYS).all(), "Target is not the next session"
    out.attrs["rows_dropped_for_gaps"] = n_hole
    return out


def add_ticker_dummies(df):
    """One-hot Ticker with a fixed column set (keeps the original Ticker column)."""
    dummies = pd.DataFrame(
        {f"Ticker_{t}": (df["Ticker"] == t).astype(int) for t in TICKERS}, index=df.index
    )
    return pd.concat([df, dummies], axis=1)
