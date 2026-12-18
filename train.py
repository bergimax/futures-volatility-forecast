"""Train the final model and save it to model.joblib.

Reproduces the final choice of Capstone2.ipynb (best CV QLIKE): Ridge(alpha=10) on the raw
next-day Parkinson volatility, with the numeric features standardised.

1. fits on the temporal train split and prints the test metrics (vs the naive baseline);
2. refits on all the data and saves the bundle used by predict.py.

Usage:
    python train.py [--data data/multi_futures_volatility.csv] [--out model.joblib] [--alpha 10]
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLS, NUMERIC_COLS, add_ticker_dummies, build_features, clean_bars


def qlike(y, p, floor=1e-4):
    r = np.maximum(y, floor) ** 2 / np.maximum(p, floor) ** 2
    return float(np.mean(r - np.log(r) - 1))


def make_model(alpha):
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC_COLS)], remainder="passthrough")
    return Pipeline([("pre", pre), ("model", Ridge(alpha=alpha))])


def report(name, y, p):
    p = np.maximum(p, 1e-4)
    print(f"{name:22s} RMSE={root_mean_squared_error(y, p):.4f}  MAE={mean_absolute_error(y, p):.4f}  "
          f"R2={r2_score(y, p):.4f}  QLIKE={qlike(y.values, p):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/multi_futures_volatility.csv")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--alpha", type=float, default=10.0)
    args = ap.parse_args()

    df = pd.read_csv(args.data, parse_dates=["Date"])
    df, removed = clean_bars(df)
    print("Invalid bars removed:", removed.to_dict())
    df = add_ticker_dummies(build_features(df)).sort_values(["Date", "Ticker"]).reset_index(drop=True)

    # Same temporal split + purging as the notebook
    split_date = df["Date"].quantile(0.80)
    train = df[df["Target_date"] < split_date]
    test = df[df["Date"] >= split_date]
    print(f"Split date {split_date.date()} | train {len(train)} rows | test {len(test)} rows")

    model = make_model(args.alpha).fit(train[FEATURE_COLS], train["Target_vol_next"])
    report("Naive (today's vol)", test["Target_vol_next"], test["Parkinson_vol"].values)
    report(f"Ridge(alpha={args.alpha:g})", test["Target_vol_next"], model.predict(test[FEATURE_COLS]))

    final = make_model(args.alpha).fit(df[FEATURE_COLS], df["Target_vol_next"])
    bundle = {"model": final, "feature_cols": FEATURE_COLS, "name": f"Ridge (raw, alpha={args.alpha:g})",
              "trained_until": str(df["Date"].max().date())}
    joblib.dump(bundle, args.out)
    print(f"Model saved to {args.out} (trained until {bundle['trained_until']})")


if __name__ == "__main__":
    main()
