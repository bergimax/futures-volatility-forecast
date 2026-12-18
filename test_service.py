"""Send the last 60 sessions of each ticker from the dataset to a running service.

Usage: python test_service.py [url]   (default http://localhost:9696)
"""
import json
import sys
import urllib.request

import pandas as pd

url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696").rstrip("/")
df = pd.read_csv("data/multi_futures_volatility.csv", parse_dates=["Date"])
bars = df.sort_values("Date").groupby("Ticker").tail(60)
bars = bars.assign(Date=bars["Date"].dt.strftime("%Y-%m-%d")).to_dict("records")

req = urllib.request.Request(f"{url}/predict", data=json.dumps({"bars": bars}).encode(),
                             headers={"Content-Type": "application/json"})
print(json.dumps(json.load(urllib.request.urlopen(req)), indent=2))
