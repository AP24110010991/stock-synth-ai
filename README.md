---
title: StockSynth AI
emoji: 📦
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# StockSynth AI — Synthetic Retail Inventory Generator

StockSynth AI is a Generative AI and Machine Learning system that **learns from real retail transactions** (UCI Online Retail II) to:

1. **Predict future product demand** with trained regression models (Linear Regression, Random Forest, XGBoost).
2. **Generate new synthetic sales time series** with a trained **conditional TimeGAN** (PyTorch).
3. **Stress-test** the forecasting model on AI-generated scenarios (spikes, launches, promotions, supply disruptions…).
4. **Simulate inventory** with an (s, S) replenishment policy driven by the model's predicted demand.
5. **Validate** both forecasting accuracy and synthetic data quality.

Everything is exposed through a FastAPI backend and a React + Tailwind + Recharts dashboard.

> **Honesty labels used throughout the app**
> `REAL` = from the dataset · `PREDICTED` = forecasting-model output · `SYNTHETIC` = TimeGAN output · `SIMULATED` = inventory engine.
> Online Retail II has **no stock levels**, so every inventory value (stock on hand, reorder point, safety stock, lead time, stockouts, disruptions) is **simulated**, never presented as historical.

---

## 1. Problem statement

Retailers need diverse sales and inventory data to test demand-forecasting models across products, seasonal patterns, product launches and supply disruptions. Historical data rarely contains enough examples of unusual, high-impact events. StockSynth AI learns the temporal patterns of real retail sales, predicts future demand, generates realistic synthetic sequences, and simulates inventory behaviour, so that forecasting models can be stress-tested under a wider range of conditions.

## 2. Objectives

- Build a clean, leakage-free preprocessing pipeline for Online Retail II.
- Train and evaluate demand-forecasting models on a chronological train/test split.
- Implement TimeGAN (embedder, recovery, generator, supervisor, discriminator) and train it on real sequences.
- Generate scenario-based synthetic data and use it to stress-test the forecaster.
- Simulate inventory with safety stock and reorder-point formulas driven by forecasts.
- Validate synthetic data statistically and temporally, using the TimeGAN paper's protocol.
- Integrate everything into an interactive web application.

## 3. Dataset

| | |
|---|---|
| Name | Online Retail II (UCI Machine Learning Repository, dataset 502), CC BY 4.0 |
| Source | https://archive.ics.uci.edu/dataset/502/online+retail+ii |
| Fields | `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country` |
| Bundled file | `data/raw/online_retail.csv.gz`: 541,909 real transactions, 01-Dec-2010 → 09-Dec-2011 |

**About the bundled file.** The build environment could not reach the UCI server, so the project ships the public UCI *Online Retail* CSV (mirrored in the Databricks *Spark: The Definitive Guide* repository). It contains the same transactions as the **"Year 2010-2011" sheet of Online Retail II**, with older column names (`InvoiceNo`, `UnitPrice`, `CustomerID`). The loader normalises both schemas automatically.

**To use the full Online Retail II (2009–2011, about 1.07M rows):** download `online_retail_II.xlsx` from the UCI link above, put it in `data/raw/`, then run `python cli.py prepare` and retrain. Both sheets are read and concatenated, and the `.xlsx` takes priority over the bundled CSV.

### Preprocessing pipeline (`backend/stocksynth/data.py`)

| Step | Rows removed (bundled data) |
|---|---|
| Drop rows missing Invoice / StockCode / Quantity / InvoiceDate / Price | 0 |
| Parse dates, drop unparseable | 0 |
| Remove exact duplicates | 5,268 |
| Exclude cancelled invoices (`C…` = returns; summarised separately: 275,560 units) | 9,251 |
| Remove non-positive quantities (adjustments / damages) | 1,336 |
| Remove zero / negative prices | 1,176 |
| Remove non-product codes (POST, DOT, M, BANK CHARGES, gift vouchers…) | 2,374 |
| **Clean transactions** | **522,504** |

Then:

- Transactions are aggregated to **daily product series**: `quantity`, `n_orders`, `revenue`, `avg_price`.
- The calendar is completed, so days without sales are 0. The shop never trades on Saturdays.
- The 40 highest-volume products that sold on at least 60% of trading days are modelled (40 × 374 = 14,960 rows).
- Extreme one-off orders (e.g. a single 80,995-unit invoice) are capped at each product's 99th percentile, **computed on the training period only**, so there is no leakage.

## 4. System architecture

```mermaid
flowchart LR
  subgraph Data["Data layer (REAL)"]
    A[Online Retail II<br/>raw transactions] --> B[Cleaning & validation<br/>dupes, returns, invalid]
    B --> C[Daily product panel<br/>40 products x 374 days]
  end
  subgraph AI["AI / ML layer"]
    C --> D[Feature engineering<br/>lags 1/7/14/28, rolling, calendar, product]
    D --> E[Forecaster<br/>Linear / Random Forest / XGBoost]
    C --> F[Sliding windows<br/>28-day sequences]
    F --> G[Conditional TimeGAN<br/>Embedder, Recovery, Generator,<br/>Supervisor, Discriminator]
    G --> H[Scenario engine<br/>spike, drop, launch, promo,<br/>seasonal, disruption]
    H --> I[Stress testing<br/>forecast vs known synthetic truth]
    E --> I
    E --> J[Inventory simulation<br/>s,S policy, safety stock - SIMULATED]
    H --> J
    G --> K[Validation<br/>discriminative / predictive score,<br/>KS, ACF, correlation, memorisation]
  end
  subgraph App["Application layer"]
    L[FastAPI backend<br/>/api/*] --> M[React + Vite + Tailwind + Recharts<br/>8-page dashboard]
  end
  E --> L
  G --> L
  I --> L
  J --> L
  K --> L
```

```
StockSynth-AI/
├── backend/
│   ├── stocksynth/            # AI/ML package
│   │   ├── config.py          # paths & hyper-parameters
│   │   ├── data.py            # loading, cleaning, aggregation
│   │   ├── forecasting.py     # AI Model 1 – demand forecaster
│   │   ├── timegan.py         # AI Model 2 – conditional TimeGAN (PyTorch)
│   │   ├── scenarios.py       # demand scenario profiles
│   │   ├── generator.py       # TimeGAN + scenario → synthetic records
│   │   ├── stress.py          # AI Model 3 – stress testing
│   │   ├── inventory.py       # (s, S) inventory simulation
│   │   ├── validation.py      # data quality & synthetic quality
│   │   ├── explain.py         # model transparency for the AI Models page
│   │   └── metrics.py         # MAE, RMSE, WAPE, sMAPE, MAPE(non-zero), bias
│   ├── app/                   # FastAPI: main.py, schemas.py, state.py
│   ├── tests/                 # pytest suite
│   ├── cli.py                 # command-line interface
│   └── requirements.txt
├── frontend/                  # React + Vite + Tailwind + Recharts
├── data/raw/                  # dataset (bundled CSV / put online_retail_II.xlsx here)
├── data/processed/            # generated by `cli.py prepare`
├── models/                    # trained forecaster.joblib, timegan.pt
├── outputs/                   # latest CSV outputs, validation report
└── *.bat                      # Windows helper scripts
```

## 5. AI Model 1 — Demand forecasting

- **Global model** trained across all 40 products, with the product identity as a feature.
- **Features (25):**
  - lags 1, 7, 14, 28 (weekly mode: 1, 2, 4, 8)
  - rolling mean and std over 7 and 28 days, computed on values strictly before *t*
  - short-vs-long trend
  - day-of-week one-hot, month, ISO week, season, days-to-Christmas, time index
  - product index, product mean and std (training period only)
- **Target:** raw daily quantity, trained with squared-error loss, which gives an unbiased *mean* demand. That is what inventory planning needs. A log target was tested: it improved MAE but under-forecast by about 60%.
- **Algorithms:** `LinearRegression` (baseline, standardised), `RandomForestRegressor` (200 trees), `XGBRegressor` (500 rounds).
- **Chronological split:** the final **56 days (15-Oct → 09-Dec-2011)** are held out. Evaluation models are fitted only on earlier data. A second, "final" set of models is refitted on all data to forecast the genuinely unseen future (after 09-Dec-2011).
- **Multi-step strategy: recursive.** Each prediction is appended to the history and becomes a lag for the next day. No actual future value is ever used.
- **Metrics:**
  - MAE, RMSE
  - **WAPE** = Σ|e| / Σy, used instead of MAPE because demand has many zero days
  - sMAPE, MAPE on non-zero days, and bias %
  - All reported for *one-step* (rolling origin) and *multi-step* (recursive over the 56-day window)
  - Compared against an untrained **seasonal-naive** reference (repeat last week)
- **Prediction interval:** an approximate 80% band from the per-product test residuals (log scale).

## 6. AI Model 2 — Conditional TimeGAN

TimeGAN (Yoon, Jarrett & van der Schaar, NeurIPS 2019) combines an autoencoder, a supervised next-step loss, and adversarial training, all operating in a learned latent space. Implementation: `backend/stocksynth/timegan.py`.

| Network | Input → Output | Role |
|---|---|---|
| Embedder (GRU) | real sequence X + condition → latent H | maps data to latent space |
| Recovery (GRU) | H → X̃ | maps latent back to data |
| Generator (GRU) | noise Z (16-dim) + condition → Ê | produces synthetic latent sequences |
| Supervisor (GRU) | H + condition → H(t+1) | learns step-wise temporal dynamics |
| Discriminator (bi-GRU) | H + condition → real/fake per step | adversary |

**Data.**
- 28-day sliding windows of `[log1p(quantity), log1p(n_orders), avg_price]`, min-max scaled per product (13,880 real windows).
- **Condition** per time step: learned 8-dim product embedding + day-of-week (sin/cos) + month (sin/cos). This lets the user pick a product and calendar window.

**Training phases.**
1. Embedding (reconstruction).
2. Supervised (next-step latent prediction).
3. Joint adversarial:
   - the generator updates twice per discriminator step
   - the discriminator only updates when its loss > 0.15
   - generator loss = adversarial + 100·√supervised + 100·moment matching

**Extensions, added after validation exposed problems:**
- **Mode-seeking loss (MSGAN, Mao et al., CVPR 2019).** The first trained model suffered *mode collapse*: different noise gave almost identical sequences. The loss penalises the generator when two noise draws with the same condition produce similar outputs. The noise dimension was also raised from 3 to 16.
- **Conditional weekday moment matching.** Real and generated windows in a batch share conditions, so their per-weekday means must match. This fixed a distorted weekly profile.

**Generation:** latent noise Z → Generator → Supervisor → Recovery → inverse scaling → integer units. Post-processing rules: n_orders ≤ quantity, and no orders without sales. The random noise is only the *input* of the trained generator; the output values come from the learned networks.

**Scenarios** (`scenarios.py`) are transparent multipliers applied on top of the TimeGAN base sequence:

| Scenario | Profile |
|---|---|
| normal | TimeGAN base, unchanged |
| seasonal | real monthly seasonal index ^ intensity |
| spike | Gaussian bump (×(1+3) at peak, ~5 days) |
| drop | logistic level drop (−60%) |
| launch | logistic adoption ramp from ~0 |
| promotion | +150% for 7 days at 20% lower price, then a 7-day post-promo dip (×0.7) |
| supply_disruption | demand unchanged; recorded sales capped at 20% of demand during the window |

Each output row stores `timegan_base_quantity`, `demand_multiplier`, `supply_availability`, `demand` and `quantity`, so every value can be traced back to its source.

## 7. AI Model 3 — Stress testing

For each product × scenario × sample:

1. TimeGAN generates the 28 days of the **held-out test window** (from 15-Oct-2011), and the scenario is applied. This window is used because (a) the evaluation models never saw it, and (b) the 28 days after the data ends fall in the shop's Christmas closure, which TimeGAN correctly learned as near-zero demand and which makes percentage errors meaningless.
2. The forecaster (evaluation model, trained only on data before the window) predicts it in two ways:
   - **multi-step**: from real history only, so the scenario is invisible to the model
   - **one-step**: rolling, seeing the synthetic actuals up to *t−1*, which measures how fast the model adapts
3. Errors are computed against the **known synthetic ground truth**, alongside the seasonal-naive reference. A **real-data reference row** scores the same model on the actual sales of that window.
4. Reported as MAE / RMSE / WAPE / bias, plus the WAPE change vs the normal scenario.

The project does **not** claim that synthetic data improves real-world accuracy. It uses synthetic data only to measure how the trained model behaves under conditions that are rare in the history.

## 8. Inventory simulation (SIMULATED)

A daily periodic-review **(s, S)** policy:

```
Safety stock          SS  = z(service level) · σ_d · √L
                      (σ_d = model's test-residual std for the product)
Reorder point         s_t = Σ forecast[t+1 … t+L] + SS
Order-up-to level     S_t = s_t + mean_forecast · order_cycle_days
Actual sales          = min(Demand_t, Opening_t + Received_t)
Lost sales            = Demand_t − Actual sales
Closing inventory     = Opening + Received − Actual sales
Inventory position    = Closing + On order
Order rule            if position ≤ s_t → order S_t − position, arriving after lead time L
Supply disruption     deliveries due in the window are cut to a fraction;
                      the remainder arrives after the window (+ optional delay)
```

**Demand source:**
- the real held-out test period, with one-step model forecasts, or
- TimeGAN synthetic demand for the same window under any scenario, with the evaluation model's recursive forecast.

**KPIs:** fill rate, stockout days, cycle service level, lost sales, average inventory, orders placed.

## 9. Validation

- **Real data quality:** missing values, duplicates, invalid rows removed per rule, returns, processed-panel checks (no NaN, no negatives, complete keys), and capped outliers.
- **Forecasting evaluation:** the held-out test metrics above, per model and per product.
- **Synthetic data quality**: 2,000 real windows vs 2,000 TimeGAN windows generated with identical conditions, post-processed exactly as delivered to users:
  - mean / std per feature and **KS statistic** (distribution)
  - **correlation matrix** difference between features
  - **autocorrelation** lags 1–7 and **weekday profile** (temporal patterns)
  - **Discriminative score** = |accuracy − 0.5| of a post-hoc Random Forest classifier (0 = indistinguishable)
  - **Predictive score (TSTR)**: train on synthetic, test on real next-step prediction, compared with train-on-real (TRTR)
  - **Memorisation**: nearest-neighbour distance to real windows and exact-copy count
  - **Validity**: NaN, negative quantities, non-positive prices, duplicate windows
  - An **independent-noise baseline** (each step drawn independently from the real marginal) is scored on every metric, to show what non-temporal random data looks like.

## 10. Results (measured in the build environment)

All numbers below were produced by the code in this repository on the bundled real data (also visible live in the app). Re-running training reproduces them up to library-version differences.

### 10.1 Forecasting (held-out real test window 15-Oct → 09-Dec-2011, 40 products × 56 days = 2,240 points)

| Model | One-step MAE | One-step RMSE | One-step WAPE | One-step Bias | 56-day recursive MAE | Recursive RMSE | Recursive Bias |
|---|---|---|---|---|---|---|---|
| Seasonal naive (untrained reference) | 64.57 | 145.20 | 96.4% | −2.7% | 55.65 | 121.56 | −37.4% |
| Linear Regression | 56.18 | 115.75 | 83.9% | −11.1% | 59.58 | 117.91 | −6.9% |
| Random Forest | 56.38 | **112.07** | 84.2% | **+0.9%** | 66.91 | **117.34** | +23.0% |
| XGBoost | **53.02** | 115.05 | **79.2%** | −22.7% | 66.14 | 125.61 | +7.4% |

**Interpretation:**
- One step ahead, all trained models beat the naive reference: MAE −13 to −18%, RMSE −20 to −23%. Random Forest feature importance is led by the 28-day rolling mean/std and the 1/7/14/28-day lags, i.e. the learned temporal structure.
- Over a 56-day recursive horizon, "repeat last week" has the lowest MAE. However, it under-forecasts by 37%, while the trained models have lower RMSE and much smaller bias.
- Point forecasts of daily wholesale SKU demand are inherently noisy (see Limitations).

### 10.2 Conditional TimeGAN synthetic-data quality (2,000 real vs 2,000 synthetic 28-day windows)

| Check | First model (3-dim noise, no extensions) | Final model (16-dim noise + mode-seeking + weekday moments) |
|---|---|---|
| KS statistic, quantity | 0.30 | **0.03** |
| Correlation-matrix mean abs. difference | 0.24 | **0.064** |
| ACF lag-7 (real = 0.31) | 0.63 | **0.35** |
| Weekday profile | Mon/Fri distorted | matches within ≈0.03 |
| Discriminative score (0 = ideal; independent-noise baseline 0.45) | 0.50 | **0.42** |
| Predictive score TSTR / TRTR (lower = better; baseline 0.263) | – | **0.199 / 0.191** |
| Diversity (different noise → different sequences) | collapsed | diverse |
| Exact copies of real windows / invalid values | 0 / 0 | 0 / 0 |
| Validation status | FAIL 3/6 | **WARN 5/6** |

**Interpretation:**
- A next-day predictor trained only on synthetic data performs within 4% of one trained on real data (TSTR vs TRTR). Temporal structure, weekday pattern, feature correlations and distribution shape are reproduced, and nothing is memorised.
- **Still not met:** a post-hoc classifier can still partly separate synthetic from real (score 0.42 > 0.2 target).
- Synthetic quantity has a lower mean (−19%) and std (70 vs 112): the generator under-reproduces rare very large orders and the Q4 surge.

**Training budget of the shipped model:** 1,200 embedding + 1,200 supervised + 1,200 adversarial iterations (first model), then the generator was rebuilt with 16-dim noise and the mode-seeking / weekday losses and trained for a further 2,400 adversarial iterations. That is 27 minutes on a 2-core CPU. `python cli.py train-timegan` runs the same final configuration in one pass (1,000 / 1,000 / 2,000 iterations by default).

### 10.3 Stress test (Random Forest, top-5 products × 5 TimeGAN samples, window 15-Oct → 11-Nov-2011)

| Scenario | Multi-step WAPE | One-step WAPE | Naive WAPE | Multi-step bias |
|---|---|---|---|---|
| Real data (reference) | 77.0% | 77.8% | 82.0% | −13.8% |
| Normal (synthetic) | 115.7% | 102.2% | 104.5% | +51.6% |
| Seasonal | 91.3% | 87.4% | 91.9% | +10.0% |
| Spike | 93.6% | 89.9% | 92.0% | −12.8% |
| Promotion | 96.6% | 91.7% | 95.2% | +8.6% |
| Drop | 158.3% | 132.2% | 138.0% | +94.8% |
| Product launch | 164.5% | 138.0% | 146.8% | +97.0% |
| Supply disruption | 154.1% | 132.5% | 138.7% | +79.1% |

**Interpretation:**
- **Demand drops, launches and supply disruptions** are the forecaster's weak spot: it keeps predicting historical levels, giving large over-forecast bias. **Spikes and promotions** cause under-forecasting.
- Rolling one-step updating always reduces the damage.
- The synthetic "normal" scenario has a positive bias because TimeGAN's Q4 demand is lower than the real Q4 (see 10.2). Compare scenarios against each other, not as absolute accuracy.

## 11. Installation & running on Windows (VS Code)

**Prerequisites:**
- Python 3.10–3.13 ("Add python.exe to PATH" ticked during install)
- Node.js 18+ (LTS)
- VS Code

Unzip the project, then in VS Code use **File → Open Folder → StockSynth-AI** and open a terminal with **Terminal → New Terminal**. The commands below are for the default **PowerShell** terminal.

**1. Create a virtual environment** (project root):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**2. Install dependencies:**

```powershell
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
cd frontend
npm install
cd ..
```

**3. Start the backend** (terminal 1, venv active):

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

**4. Start the frontend** (terminal 2, opened with the **+** button):

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173

**5. Train the forecasting model** (terminal 3, venv active, inside `backend`), about 1–2 minutes:

```powershell
cd backend
python cli.py prepare
python cli.py train-forecast
```

Weekly variant: `python cli.py train-forecast --freq W`.

**6. Train TimeGAN** — about 10–20 minutes on a laptop CPU:

```powershell
python cli.py train-timegan --iterations 1000
```

Quick demo run (about 3 min, lower quality):

```powershell
python cli.py train-timegan --iterations 300
```

**7. Generate synthetic data:**

```powershell
python cli.py generate --product 85123A --scenario spike --n 5 --length 28
```

**8. Predict future demand:**

```powershell
python cli.py predict --product 85123A --model random_forest --horizon 28
```

**9. Run stress testing:**

```powershell
python cli.py stress-test --products 5 --samples 5
python cli.py simulate --product 85123A --scenario supply_disruption
python cli.py validate
```

**10. Run the tests:**

```powershell
python -m pytest
```

The helper scripts `setup_windows.bat`, `run_backend.bat` and `run_frontend.bat` do steps 1–4 from a Command Prompt.

**Notes:**
- Trained models ship in `models/`, so the app works immediately after step 4.
- If `forecaster.joblib` was pickled with a different scikit-learn/NumPy version than yours, the backend detects it and **retrains automatically** on start-up (about 1–2 minutes; watch the Dashboard).
- TimeGAN weights are a portable PyTorch state dict.
- You can also retrain both models from the **Dashboard** buttons. Training runs in a background thread with live progress.

## 12. Deployment

**Memory:** with PyTorch loaded the backend needs about 700 MB of RAM, which is more than Render's free plan (512 MB). PyTorch is only needed to *train* TimeGAN, so the server uses `stocksynth/timegan_np.py`, a NumPy implementation of the trained Generator, Supervisor and Recovery GRUs. It reproduces the PyTorch outputs (difference < 1e-6, tested). Without PyTorch the whole app peaks at about 370 MB. FastAPI also serves the built React site (`frontend/dist`), so the app has one URL.

**Render (free):** `render.yaml` defines the web service (`pip install -r backend/requirements-render.txt`, then `uvicorn app.main:app --port $PORT`). Library versions are pinned to the versions the models were saved with. Push the project to GitHub, then in Render choose New → Blueprint (or Web Service) and select the repository.

**Hugging Face Spaces (free, 16 GB):** the `Dockerfile` and the README front matter (`sdk: docker`, `app_port: 7860`) run the full app, including PyTorch.

**Notes:**
- Training TimeGAN is disabled on servers without PyTorch. Train locally (`python cli.py train-timegan` also exports `models/timegan_inference.npz`), then redeploy.
- On free plans the user list and outputs reset on restart.
- Free services sleep when idle, and the first visit wakes them (about a minute).

## 13. Login

**How it works:**
- The website opens on a **Sign in** page. Every data endpoint (`/api/*` except health, login and register) returns **401** without a valid session.
- **Open login:** any non-empty username and password are accepted. A new username is registered automatically; an existing one signs in with any password.
- A demo account `admin` is also created on the first backend start.

**Security:**
- Passwords are never stored. Only a PBKDF2-HMAC-SHA256 hash is kept (200,000 iterations, random salt), in SQLite at `data/users.db`.
- Login returns a signed token (HMAC-SHA256) valid for 12 hours. The signing key is generated once in `data/.secret_key`.
- The frontend sends the token with every request and adds it to CSV download links. When a session expires, you are returned to the login page.
- The log-out button is at the bottom of the sidebar.
- The implementation uses only Python's standard library (`backend/app/auth.py`), so no extra packages are needed.

## 14. Using the app

| Page | What it does |
|---|---|
| **AI Models** | proof of the AI: feature importance learned by RF/XGBoost, hyper-parameters, a step-by-step explanation of one prediction on a held-out day (input vector → each model → prediction vs actual, including how the 200 Random Forest trees voted and the Linear model's contributions), the TimeGAN architecture with real parameter counts per network, loss curves for all 3 training phases, and a live demo where only the noise vector changes and the generator produces different sequences |
| Dashboard | live counts, model status, latest prediction, validation status, model-error chart, TimeGAN loss curves, retrain buttons |
| Dataset Explorer | dataset info, cleaning steps, field provenance, per-product real history (raw vs capped), quality metrics, catalog |
| AI Demand Forecasting | choose product / model / horizon → history, one-step and multi-step test predictions, future forecast with 80% band, metrics vs baseline |
| Generative AI Data Lab | choose product / length / count / scenario / start date / seed → TimeGAN sequences vs real reference, statistics, table, CSV |
| Inventory Simulation | (s, S) policy with lead time, service level, disruptions → inventory, reorder point, safety stock, stockouts, ledger |
| AI Stress Testing | scenarios × products × samples → WAPE per scenario for multi-step, one-step and naive, plus an example chart |
| Data Validation | real data quality, forecasting metrics, synthetic quality (distribution, ACF, weekday, correlation, scores) |
| Dataset Export | CSV downloads: processed history, catalog, synthetic, forecast, inventory, stress test, validation |

## 15. API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/login` | `{"username","password"}` → `{token, user}` (public) |
| POST | `/api/auth/register` | `{"username","password","full_name"}` → `{token, user}` (public) |
| GET | `/api/auth/me` | current user (all endpoints below need `Authorization: Bearer <token>`) |
| GET | `/api/health` | service + model readiness (public) |
| GET | `/api/dataset/info` | dataset report, cleaning steps, provenance, counters |
| GET | `/api/catalog` | modelled products |
| GET | `/api/dataset/product/{code}` | real daily history + quality for one product |
| POST | `/api/model/train` | `{"model":"forecaster"\|"timegan"\|"all","freq":"D","iterations":1000}` → 202, runs in background |
| GET | `/api/model/status` | trained flags, metrics, losses, live job progress |
| POST | `/api/predict` | `{"stock_code","model","horizon"}` → forecast, backtest, metrics |
| POST | `/api/generate` | `{"stock_code","seq_len","n_sequences","scenario","intensity","position","start_date","seed"}` |
| POST | `/api/stress-test` | `{"stock_codes"\|"n_products","scenarios","model","horizon","n_samples"}` |
| POST | `/api/inventory/simulate` | `{"stock_code","model","demand_source","scenario","horizon","lead_time","service_level","order_cycle_days","disruption"}` |
| GET | `/api/ai/overview` | trained-model details: hyper-parameters, feature importance, TimeGAN networks & loss history |
| GET | `/api/ai/explain/{code}?date=` | input vector + each model's prediction vs actual for a held-out day |
| GET | `/api/ai/diversity/{code}?seed=` | 4 TimeGAN sequences from 4 different noise vectors (same product & dates) |
| GET | `/api/validation?refresh=false` | full validation report |
| GET | `/api/download?kind=` | `processed`, `catalog`, `synthetic`, `forecast`, `inventory`, `stress`, `validation` → CSV |

**Error codes:**
- 401: not logged in / session expired
- 404: unknown product / missing file
- 409: model not trained, or training already running
- 422: invalid input (e.g. horizon > 90)
- 503: dataset not prepared

## 16. Limitations

- **One year of history.** The bundled data covers one year, so yearly seasonality is seen only once and Q4 2011 (the test window) has higher demand than the training period. Using the full Online Retail II (2 years) helps.
- **Noisy daily SKU-level demand.** Wholesale demand at daily SKU level is extremely spiky: one customer order can be 10× a normal day. Errors are therefore high in absolute terms (WAPE ~80–100%). The models beat the naive reference on one-step MAE and RMSE, but daily point forecasts remain inherently uncertain.
- **TimeGAN training budget.** TimeGAN is trained on CPU with a small configuration (2-layer GRUs, hidden 24). The paper trains much longer. Synthetic sequences match the distribution shape, correlations and weekly structure, but a post-hoc classifier can still partly tell them apart. The generator also under-produces very large orders and the Q4 surge (see Results). More iterations, larger networks or a GPU would improve this.
- **Scenario profiles are hand-specified.** They are transparent multipliers on TimeGAN output, not learned from labelled events (the dataset has no event labels).
- **Inventory is simulated.** Lead times, initial stock and disruptions are user assumptions. Because synthetic Q4 demand runs below the forecast, the default synthetic disruption demo often shows no stockouts. Use the "Real held-out test period" demand source or a longer custom disruption to see stockouts.
- **Sequence length.** TimeGAN was trained on 28-day windows; longer generated sequences are unrolled recurrently and are less validated.

## 17. Future improvements

- Train on the full 2009–2011 Online Retail II and with GPU / longer TimeGAN schedules.
- Learn scenario-conditional generation (e.g. a condition label for promotions) from annotated events.
- Add probabilistic forecasters (quantile gradient boosting, DeepAR, TFT) and direct multi-horizon strategies.
- Train-on-synthetic augmentation experiments with a proper real hold-out.
- Multi-echelon inventory, costs (holding / ordering / stockout) and policy optimisation.
- Docker packaging and user authentication.

## References

- Yoon, J., Jarrett, D., van der Schaar, M. (2019). *Time-series Generative Adversarial Networks.* NeurIPS.
- Mao, Q. et al. (2019). *Mode Seeking Generative Adversarial Networks for Diverse Image Synthesis.* CVPR.
- Chen, D. (2019). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
