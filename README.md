# 🛡️ Market Risk Dashboard

Institutional-grade market risk analytics for small financial firms, wealth managers, and retail traders — at zero infrastructure cost.

## Features

| Module | What it does |
|---|---|
| **VaR (Historical Simulation)** | 10yr lookback, 95%/99% confidence, real yfinance data |
| **Expected Shortfall (CVaR)** | Tail-average beyond VaR cutoff |
| **Stress Tests** | 8 named scenarios (Covid, GFC, demonetisation, rate hike…) |
| **Concentration Risk** | Auto-flags positions >25% (high) or >15% (watch) |
| **Options Greeks** | Black-Scholes-Merton: Delta, Gamma, Vega, Theta, Rho |
| **Rolling VaR** | 1-year rolling VaR chart across full history |
| **Report Export** | Text report + CSV downloads |

## Input Modes

- **CSV Upload** — `ticker, weight` columns. Download sample CSV from app.
- **Manual Picker** — Type tickers and weights directly in the UI.
- **Options Tab** — Add any number of options positions.

## Ticker Format

- **NSE (India):** `RELIANCE.NS`, `INFY.NS`, `HDFCBANK.NS`
- **BSE (India):** `RELIANCE.BO`
- **US Stocks:** `AAPL`, `MSFT`, `GOOGL`
- **Indices:** `^NSEI` (NIFTY 50), `^BSESN` (SENSEX)

---

## 🚀 Deploy on Streamlit Community Cloud (Free)

### Step 1 — Push to GitHub
```bash
# Create a new repo on github.com, then:
git init
git add .
git commit -m "Initial commit: Market Risk Dashboard"
git remote add origin https://github.com/YOUR_USERNAME/market-risk-dashboard.git
git push -u origin main
```

### Step 2 — Deploy
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repo → branch `main` → main file `app.py`
5. Click **"Deploy"** — live in ~2 minutes

Your app will be live at:
`https://YOUR_USERNAME-market-risk-dashboard-app-XXXXX.streamlit.app`

---

## 💻 Run Locally

```bash
# 1. Clone / navigate to folder
cd market_risk_dashboard

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Folder Structure

```
market_risk_dashboard/
├── app.py                  # Main Streamlit app
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml        # Dark theme config
├── README.md
└── sample_portfolio.csv   # (optional) download from app
```

---

## Customisation Notes

- **Risk-free rate** — adjust the sidebar slider (default 6.5% for Indian markets)
- **Concentration thresholds** — edit `HIGH_THRESHOLD = 0.25` and `WATCH_THRESHOLD = 0.15` in `app.py`
- **Stress scenarios** — add/edit the `scenarios` dict in `stress_tests()` function
- **Branding** — update the page title and sidebar header in `st.set_page_config()`

---

## Monetisation Ideas

- **Freemium:** Free for up to 5 positions, paid tier for full features
- **Whitelabel:** Sell to wealth managers as a branded tool
- **Bundle:** Pair with EquityLens for a full research + risk suite
- **Razorpay integration:** Add `streamlit-authenticator` + Razorpay for subscription gating

---

## Disclaimer

This tool is for informational and educational purposes only. VaR is a statistical measure and does not guarantee or predict actual losses. Not financial advice.
