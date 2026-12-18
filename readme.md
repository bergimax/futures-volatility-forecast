# Next-day volatility forecasting for futures (ES, NQ, CL, GC)

Capstone 2 of [ML Zoomcamp 2026](https://datatalks.club/courses/ml-zoomcamp/2026/project/capstone2).
A regression model, served as a web service (Flask + Docker, Kubernetes manifests included), that forecasts the **Parkinson volatility of the next trading session** for four futures: S&P 500 (`ES=F`), Nasdaq 100 (`NQ=F`), WTI crude oil (`CL=F`) and gold (`GC=F`).

## Table of contents
1. [Problem description](#1-problem-description)
2. [Data](#2-data)
3. [Exploratory data analysis](#3-exploratory-data-analysis)
4. [Modelling approach](#4-modelling-approach)
5. [Results](#5-results)
6. [Repository layout](#6-repository-layout)
7. [Setup (virtual environment)](#7-setup-virtual-environment)
8. [Reproducing the analysis and the model](#8-reproducing-the-analysis-and-the-model)
9. [Running the web service](#9-running-the-web-service)
10. [Docker](#10-docker)
11. [Kubernetes (local cluster with kind)](#11-kubernetes-local-cluster-with-kind)
12. [Deploying to the cloud](#12-deploying-to-the-cloud)
13. [Limitations and next steps](#13-limitations-and-next-steps)

---

## 1. Problem description

**Context.** Volatility (how much a price moves in a day) is the main input of risk management: position sizing, stop distances, margin planning and option pricing all depend on how large tomorrow's moves are expected to be. Unlike returns, volatility is *predictable*: it clusters (calm days follow calm days, turbulent days follow turbulent days) and reacts to market-wide stress (VIX) and rates.

**Task.** Given the daily bars of a futures contract up to day *t* (Open, High, Low, Close, Volume) plus the VIX and the US 10-year yield, predict the volatility of day *t+1*:

```
target = Parkinson volatility of day t+1 (%) = 100 * ln(High / Low) / (2 * sqrt(ln 2))
```

The Parkinson estimator uses the intraday range, so it is a much less noisy proxy of daily volatility than the absolute close-to-close return.

**How the solution is used.** After the close, a risk system (or a trader) sends the last ~30+ daily bars of each contract to the `/predict` endpoint and gets the expected volatility, in %, for the next session. Example: a forecast of 1.2% for ES means that a "typical" High-Low range of tomorrow is about 1.2% of the price, which can be used to size the position so that a normal day costs a fixed amount of risk, or to widen stops on high-volatility days.

**One global model.** A single model is trained on the four contracts together (with the ticker as a feature), which gives ~4x more data than per-asset models and lets the model share what is common to all markets (volatility clustering, VIX effect).

## 2. Data

* **Source:** [Yahoo Finance](https://finance.yahoo.com/) through `yfinance`: daily OHLCV of `ES=F`, `NQ=F`, `CL=F`, `GC=F` and the macro series `^VIX` (implied volatility) and `^TNX` (10Y yield), from 2005-01-03 to 2026-12-16.
* **File:** [`data/multi_futures_volatility.csv`](data/multi_futures_volatility.csv) is committed (22,107 rows, panel format, columns `Date, Open, High, Low, Close, Volume, VIX, TNX, Ticker`). The notebook re-downloads it with `yfinance` if the file is missing (needs the `yfinance` package, see `requirements-notebook.txt`).
* **Data cleaning** (`clean_bars` in `features.py`, 923 bars removed in total):
  * **Non-positive prices**: WTI traded at negative prices on 2020-04-20/21 (2 bars). Log-returns are undefined there.
  * **Bars with `High <= Low`**: zero-range bars are stale quotes of the feed, not real sessions.
  * **`GC=F` before 2008** (750 bars): 44% of the gold bars of 2005-2007 have zero range, in blocks of several weeks. Dropping only those would leave holes of up to 36 days, so gold starts in 2008. The remaining 171 removed gold bars are zero-range bars after 2008.
  * Rows that would span a calendar gap > 7 days (lags, rolling windows or target crossing a hole) are dropped (4 rows).
* **Leakage control:** the target is always the *next available session* of the same ticker (checked with an assertion); VIX/TNX are forward-filled only from the past.

## 3. Exploratory data analysis

Done in [`Capstone2.ipynb`](Capstone2.ipynb) (section *EDA*):

* Descriptive statistics of the target per ticker (mean daily Parkinson vol: CL 2.07%, NQ 1.11%, ES 0.90%, GC 0.83%) and distribution plots: the target is strongly right-skewed (CL up to 27%), so the log is also analysed.
* Volatility over time (21-day moving average) per asset: clustering of calm and turbulent periods, with the 2020 and 2026 (oil shock of March 2026) peaks clearly visible for oil.
* Cross-asset correlation matrix of returns.
* Pearson correlation of every feature with the target, and the **leverage effect** (volatility after down days vs up days).
* Day-of-week effect and the list of the most volatile days (outlier check).
* Missing values / invalid bars (section *Data quality*) and the random-forest **feature importance** at the end.

## 4. Modelling approach

**Features** (`build_features` in `features.py`, all computed per ticker using only information up to day *t*):

| Group | Features |
|---|---|
| Volatility clustering (HAR-style) | `Parkinson_vol` (day t), `Vol_lag1`, `Vol_ma5`, `Vol_ma21`, `Vol_std5`, `Vol_ratio_5_21`, and log versions `LogVol`, `LogVol_ma5`, `LogVol_ma21` |
| Price action | `Log_ret`, `Abs_ret`, `Overnight_gap` |
| Volume | `Rel_volume` (volume / 20-day average) |
| Macro | `VIX`, `VIX_chg`, `TNX`, `TNX_chg` |
| Calendar / asset | `DayOfWeek`, one-hot `Ticker_*` |

**Validation.** Strictly temporal: the last ~20% of the dates (from 2022-10-05) are the test set; training rows whose target falls in the test period are purged. Hyper-parameters are tuned with a 5-fold `TimeSeriesSplit` with a 84-row gap (≈21 sessions x 4 tickers) on data sorted by date, optimising **QLIKE** (the standard loss for volatility forecasts) on the original scale, so raw-target and log-target models are comparable.

**Baselines:** naive (today's volatility), moving averages (MA5, MA21), and **HAR** (Corsi, 2009): linear regression of tomorrow's vol on daily, weekly and monthly averages, fitted per ticker.

**Models, each with raw and log target and hyper-parameter search:** Ridge (grid on `alpha`), Random Forest (15 random draws over trees/depth/leaf/features), HistGradientBoosting (15 draws over learning rate/depth/leaves/regularisation) and an MLP neural network (15 draws over layer sizes, activation, L2, learning rate, batch size; early stopping).

**Final model.** Selected by the best *cross-validation* QLIKE (not the test score): **Ridge, alpha = 10, raw target**, refit on all the data and saved to `model.joblib`.

## 5. Results

Test set (4,223 rows, 2022-10 → 2026-12), sorted by QLIKE (lower is better):

| Model | RMSE | MAE | R² | QLIKE |
|---|---|---|---|---|
| Random Forest (raw) | 0.697 | 0.406 | 0.533 | 0.339 |
| MLP (raw) | 0.698 | 0.403 | 0.531 | 0.346 |
| HistGB (raw) | 0.697 | 0.395 | 0.533 | 0.353 |
| HAR per ticker (raw) | 0.707 | 0.411 | 0.520 | 0.363 |
| **Ridge (raw) – final model** | 0.698 | 0.398 | 0.532 | 0.373 |
| MA5 | 0.742 | 0.428 | 0.471 | 0.392 |
| Random Forest (log target) | 0.709 | 0.397 | 0.517 | 0.401 |
| MLP (log target) | 0.709 | 0.390 | 0.516 | 0.413 |
| HAR per ticker (log) | 0.728 | 0.401 | 0.490 | 0.440 |
| MA21 | 0.776 | 0.441 | 0.421 | 0.446 |
| Naive (today's vol) | 0.845 | 0.520 | 0.313 | 0.656 |

(The notebook has the full table, including HistGB/Ridge with log target, plus per-ticker tables and the error per test year.)

Take-aways:
* All the models are close to each other and **clearly beat the naive baseline** (RMSE -17%, QLIKE -43% to -48%): almost all the signal is volatility clustering.
* The HAR baseline is already strong; the best ML models improve its QLIKE by only 2-7%.
* **Log target does not help** on the original scale (exp of the log forecast is a median, hence biased low); it only improves MAE a little. A bias correction would be needed to exploit it.
* Errors are dominated by oil (RMSE ≈ 1.10 for CL vs 0.40-0.54 for the others); the worst year for all models is 2026 (oil shock).
* The final model was chosen on CV, where Ridge has the best QLIKE; on the single test window the Random Forest is slightly better, but the differences between the top models are small.

## 6. Repository layout

| Path | Content |
|---|---|
| `Capstone2.ipynb` | Data download, cleaning, EDA, feature engineering, model selection and tuning, conclusions. The code of `features.py` is written by two `%%writefile` cells. |
| `features.py` | Data cleaning and feature engineering (generated by the notebook, imported by `train.py` and `predict.py`). |
| `train.py` | Trains the final model and saves `model.joblib` (script version of the notebook's final choice). |
| `predict.py` | Flask web service (`/predict`, `/health`). |
| `test_service.py` | Sends real data to a running service. |
| `model.joblib` | Trained model bundle (committed so the Docker image can be built directly). |
| `Dockerfile`, `.dockerignore` | Container of the service. |
| `k8s/` | Kubernetes `Deployment` + `Service`, and `k8s/kind/cluster.yaml` for a local cluster. |
| `requirements.txt` | Runtime dependencies (training + service), pinned. |
| `requirements-notebook.txt` | Adds what the notebook needs (matplotlib, seaborn, yfinance, Jupyter). |
| `data/multi_futures_volatility.csv` | Dataset. |
| `docs/example_response.json` | Real response of the service (also from inside Kubernetes). |

## 7. Setup (virtual environment)

Requires Python 3.13 (developed with 3.13.9) and, for the later sections, Docker (and `kind` + `kubectl` for Kubernetes).

```bash
git clone <this-repo> && cd <this-repo>            # then cd into the project folder if needed
python3 -m venv .venv
source .venv/bin/activate                          # Windows: .venv\Scripts\activate
pip install -r requirements-notebook.txt           # everything; use requirements.txt for training + service only
python -m ipykernel install --user --name capstone2 --display-name "Python (Capstone2 venv)"
```

The last command registers the Jupyter kernel `capstone2`, which is the one stored in the notebook metadata. Versions are pinned (pandas 3.1.2, scikit-learn 1.10.0, ...): `model.joblib` must be loaded with the same scikit-learn version it was trained with.

## 8. Reproducing the analysis and the model

```bash
# (a) whole notebook, headless (~2-4 min). Regenerates features.py and model.joblib
jupyter nbconvert --to notebook --execute --inplace Capstone2.ipynb
#     or interactively:  jupyter lab Capstone2.ipynb   (kernel: "Python (Capstone2 venv)")

# (b) only the final model (seconds): reproduces the Ridge test metrics and saves model.joblib
python train.py
# Naive (today's vol)    RMSE=0.8448  MAE=0.5203  R2=0.3134  QLIKE=0.6557
# Ridge(alpha=10)        RMSE=0.6976  MAE=0.3983  R2=0.5317  QLIKE=0.3728
```

`python train.py --help` lists the options (`--data`, `--out`, `--alpha`). The hyper-parameter search of all models lives in the notebook; `train.py` trains the selected configuration.

## 9. Running the web service

```bash
python predict.py                                  # Flask dev server on http://localhost:9696
# or, as in the container:
gunicorn --bind 0.0.0.0:9696 predict:app
```

Try it with real data (last 60 sessions of every ticker from the CSV):

```bash
python test_service.py                             # default http://localhost:9696
```

### API

`GET /health` → `{"status": "ok"}`

`POST /predict` with a JSON body of daily bars (at least ~30 recent sessions per ticker, since features use rolling windows of up to 21 days; several tickers can be mixed):

```bash
curl -s -X POST http://localhost:9696/predict -H 'Content-Type: application/json' -d '{
  "bars": [
    {"Date": "2026-12-16", "Ticker": "ES=F", "Open": 6900.0, "High": 6930.5, "Low": 6874.0,
     "Close": 6911.25, "Volume": 1200000, "VIX": 16.2, "TNX": 4.21},
    ... (previous sessions) ...
  ]
}'
```

Response (real output, see `docs/example_response.json`):

```json
{
  "model": "Ridge (raw, alpha=10)",
  "trained_until": "2026-12-15",
  "forecasts": [
    {"ticker": "ES=F", "last_session": "2026-12-16", "vol_today_pct": 0.8229, "forecast_vol_next_session_pct": 1.1944},
    {"ticker": "CL=F", "last_session": "2026-12-16", "vol_today_pct": 1.9562, "forecast_vol_next_session_pct": 1.9605}
  ],
  "skipped_tickers": []
}
```

Tickers without enough valid history are listed in `skipped_tickers`; malformed requests get HTTP 400 with an `error` message. The model path can be changed with the `MODEL_PATH` environment variable.

## 10. Docker

```bash
docker build -t vol-forecast:latest .
docker run --rm -p 9696:9696 vol-forecast:latest
# in another terminal
curl localhost:9696/health
python test_service.py
```

The image (`python:3.13-slim`) installs only `requirements.txt`, copies `features.py`, `predict.py` and `model.joblib`, and runs the service with gunicorn (2 workers) on port 9696 (override with `-e PORT=...`). It has a `HEALTHCHECK` on `/health`.

## 11. Kubernetes (local cluster with kind)

Manifests in `k8s/`: a `Deployment` (2 replicas, readiness/liveness probes on `/health`, CPU/memory requests and limits) and a `ClusterIP` `Service` (80 → 9696). Tested with `kind` v0.30.0 + `kubectl`:

```bash
docker build -t vol-forecast:latest .
kind create cluster --name vol-forecast --config k8s/kind/cluster.yaml
kind load docker-image vol-forecast:latest --name vol-forecast     # make the local image available to the cluster
kubectl --context kind-vol-forecast apply -f k8s/
kubectl --context kind-vol-forecast rollout status deployment/vol-forecast

kubectl --context kind-vol-forecast port-forward service/vol-forecast 8080:80 &
curl localhost:8080/health
python test_service.py http://localhost:8080

kind delete cluster --name vol-forecast                             # cleanup
```

Both pods reach `Running 2/2` and answer `/predict` with the same forecasts as the plain container (`docs/example_response.json` was produced this way as well).

## 12. Deploying to the cloud

The container is stateless and listens on `$PORT`, so it runs unchanged on any managed container platform. **These cloud steps are documented but I did not run them (no cloud account used for this project).** Example with Google Cloud Run:

```bash
PROJECT=<your-gcp-project>; REGION=europe-west1
gcloud builds submit --tag $REGION-docker.pkg.dev/$PROJECT/containers/vol-forecast:latest .
gcloud run deploy vol-forecast --image $REGION-docker.pkg.dev/$PROJECT/containers/vol-forecast:latest \
  --region $REGION --port 9696 --allow-unauthenticated
curl https://<service-url>/health && python test_service.py https://<service-url>
```

For a managed Kubernetes cluster (GKE/EKS/AKS): push the image to the provider's registry, set `image:` in `k8s/deployment.yaml` accordingly (and `imagePullPolicy: Always`), `kubectl apply -f k8s/`, and expose the service with `type: LoadBalancer` or an Ingress.

## 13. Limitations and next steps

* One test window (2022-10 → 2026-12) with an anomalous regime (oil shock of 2026); no confidence intervals on the differences between models, which are small.
* Forecasts are of daily *range-based* volatility, not of returns; they say nothing about direction.
* The log-target models need a bias correction (smearing) to be competitive on the original scale.
* `GC=F` only from 2008 and `yfinance` continuous futures are an approximation (back-adjustment at rolls is not done): a professional data source would be better.
* Next steps: bias-corrected log models, LightGBM/XGBoost, HAR with realised volatility from intraday data, periodic re-training and monitoring of the forecast error.
