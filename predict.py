"""Web service: forecast the next-session Parkinson volatility (%) for ES=F, NQ=F, CL=F, GC=F.

Run locally:   python predict.py                      (Flask dev server on :9696)
Production:    gunicorn --bind 0.0.0.0:9696 predict:app

POST /predict   body: {"bars": [{"Date": "2026-12-16", "Ticker": "ES=F", "Open": ..., "High": ...,
                                 "Low": ..., "Close": ..., "Volume": ..., "VIX": ..., "TNX": ...}, ...]}
                Send at least ~30 recent sessions per ticker (rolling windows of up to 21 days).
GET  /health    liveness check
"""
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from features import add_ticker_dummies, build_features, clean_bars

REQUIRED = ["Date", "Open", "High", "Low", "Close", "Volume", "VIX", "TNX", "Ticker"]
MODEL_PATH = os.environ.get("MODEL_PATH", "model.joblib")

app = Flask(__name__)
_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict(df, bundle):
    """Raw OHLCV+VIX+TNX bars -> one forecast per ticker (for the session after its last bar)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[REQUIRED].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    for c in REQUIRED[1:8]:
        df[c] = pd.to_numeric(df[c])
    df, _ = clean_bars(df)
    feats = add_ticker_dummies(build_features(df, with_target=False))
    last = feats.sort_values("Date").groupby("Ticker").tail(1).copy()
    last["Forecast_vol_next_pct"] = bundle["model"].predict(last[bundle["feature_cols"]])  # in %
    return last[["Ticker", "Date", "Parkinson_vol", "Forecast_vol_next_pct"]].reset_index(drop=True)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict_route():
    payload = request.get_json(silent=True)
    if not payload or not payload.get("bars"):
        return jsonify(error='Body must be JSON like {"bars": [{...}, ...]}'), 400
    try:
        bundle = get_bundle()
        out = predict(pd.DataFrame(payload["bars"]), bundle)
    except (ValueError, KeyError, AssertionError) as e:
        return jsonify(error=str(e)), 400
    requested = set(pd.DataFrame(payload["bars"]).get("Ticker", []))
    return jsonify(
        model=bundle["name"],
        trained_until=bundle["trained_until"],
        forecasts=[{"ticker": r.Ticker, "last_session": r.Date.strftime("%Y-%m-%d"),
                    "vol_today_pct": round(float(r.Parkinson_vol), 4),
                    "forecast_vol_next_session_pct": round(float(r.Forecast_vol_next_pct), 4)} for r in out.itertuples()],
        skipped_tickers=sorted(requested - set(out["Ticker"])),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 9696)))
