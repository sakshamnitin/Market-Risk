import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.stats import norm
from datetime import datetime, timedelta
import io
import time
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Market Risk Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Global font & bg */
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Hide Streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #0f1117; border-right: 1px solid #1e2130; }
  [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stSlider label,
  [data-testid="stSidebar"] .stNumberInput label { color: #9ca3af !important; font-size: 12px !important; text-transform: uppercase; letter-spacing: 0.5px; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #1a1f2e;
    border: 1px solid #2a3040;
    border-radius: 10px;
    padding: 16px 20px;
  }
  [data-testid="metric-container"] label { color: #6b7280 !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.4px; }
  [data-testid="metric-container"] [data-testid="stMetricValue"] { font-size: 26px !important; font-family: 'JetBrains Mono', monospace; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: transparent; gap: 4px; border-bottom: 1px solid #2a3040; }
  .stTabs [data-baseweb="tab"] { background: transparent; color: #6b7280; border-radius: 6px 6px 0 0; padding: 8px 20px; font-size: 13px; }
  .stTabs [aria-selected="true"] { background: #1a1f2e !important; color: #e0e0e0 !important; border-bottom: 2px solid #3b82f6; }

  /* Buttons */
  .stButton > button {
    background: #3b82f6; color: white; border: none;
    border-radius: 8px; padding: 10px 24px; font-size: 14px; font-weight: 500;
    width: 100%; transition: all 0.15s;
  }
  .stButton > button:hover { background: #2563eb; transform: translateY(-1px); }

  /* DataFrames */
  [data-testid="stDataFrame"] { border: 1px solid #2a3040; border-radius: 8px; }

  /* Alert boxes */
  .risk-alert-high {
    background: #2d1515; border: 1px solid #ef4444; border-radius: 8px;
    padding: 12px 16px; color: #fca5a5; font-size: 13px; margin: 4px 0;
  }
  .risk-alert-medium {
    background: #2d2315; border: 1px solid #f59e0b; border-radius: 8px;
    padding: 12px 16px; color: #fcd34d; font-size: 13px; margin: 4px 0;
  }
  .risk-alert-ok {
    background: #152d1a; border: 1px solid #22c55e; border-radius: 8px;
    padding: 12px 16px; color: #86efac; font-size: 13px; margin: 4px 0;
  }

  /* Section headers */
  .section-header {
    font-size: 11px; font-weight: 600; color: #6b7280;
    text-transform: uppercase; letter-spacing: 0.6px;
    border-bottom: 1px solid #1e2130; padding-bottom: 8px;
    margin: 24px 0 12px 0;
  }

  /* Progress */
  .stProgress > div > div { background: #3b82f6; }

  /* Download button */
  .stDownloadButton > button {
    background: #1a1f2e; color: #9ca3af; border: 1px solid #2a3040;
    border-radius: 8px; padding: 8px 16px; font-size: 13px;
  }
  .stDownloadButton > button:hover { background: #2a3040; color: #e0e0e0; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: FETCH PRICE DATA
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_data(tickers: list[str], lookback_years: int) -> pd.DataFrame:
    """Download adjusted close prices from yfinance."""
    end = datetime.today()
    start = end - timedelta(days=lookback_years * 365 + 30)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers
    prices = prices.dropna(how="all")
    return prices


# ══════════════════════════════════════════════════════════════════════════════
# RISK CALCULATIONS
# ══════════════════════════════════════════════════════════════════════════════

def compute_portfolio_returns(prices: pd.DataFrame, weights: dict) -> pd.Series:
    """Weighted daily portfolio returns."""
    common = [t for t in weights if t in prices.columns]
    w_arr = np.array([weights[t] for t in common])
    w_arr = w_arr / w_arr.sum()
    rets = prices[common].pct_change().dropna()
    port_rets = rets.dot(w_arr)
    return port_rets


def historical_var(port_rets: pd.Series, conf: float, port_value: float):
    """Historical Simulation VaR and Expected Shortfall."""
    sorted_rets = np.sort(port_rets.values)
    idx = int((1 - conf) * len(sorted_rets))
    var_ret = sorted_rets[idx]
    es_ret = sorted_rets[:idx].mean() if idx > 0 else var_ret
    return {
        "var_pct": abs(var_ret),
        "var_inr": abs(var_ret * port_value),
        "es_pct": abs(es_ret),
        "es_inr": abs(es_ret * port_value),
        "sorted_rets": sorted_rets,
        "cutoff_idx": idx,
    }


def stress_tests(port_rets: pd.Series, port_value: float) -> pd.DataFrame:
    """Apply named stress scenarios."""
    scenarios = {
        "2020 Covid crash (Mar)": -0.35,
        "2008 Global Financial Crisis": -0.45,
        "2016 Demonetisation shock": -0.12,
        "2015 China meltdown spill": -0.10,
        "Rate hike +200bps": -0.08,
        "USD/INR depreciation +10%": -0.06,
        "Oil price surge +40%": -0.05,
        "IT sector selloff -25%": -0.08,
    }
    rows = []
    for name, shock in scenarios.items():
        loss = shock * port_value
        rows.append({
            "Scenario": name,
            "Shock": f"{shock*100:.0f}%",
            "P&L Impact (₹)": loss,
            "P&L Impact": f"−₹{abs(loss):,.0f}",
            "Severity": "🔴 High" if abs(shock) > 0.20 else "🟡 Medium" if abs(shock) > 0.08 else "🟢 Low",
        })
    return pd.DataFrame(rows)


def concentration_risk(weights: dict, port_value: float) -> pd.DataFrame:
    """Flag concentration above thresholds."""
    rows = []
    for ticker, w in sorted(weights.items(), key=lambda x: -x[1]):
        flag = "🔴 High" if w > 0.25 else "🟡 Watch" if w > 0.15 else "🟢 OK"
        rows.append({
            "Ticker": ticker,
            "Weight": w,
            "Weight %": f"{w*100:.1f}%",
            "Exposure (₹)": w * port_value,
            "Exposure": f"₹{w*port_value:,.0f}",
            "Flag": flag,
        })
    return pd.DataFrame(rows)


# ── Black-Scholes Greeks ───────────────────────────────────────────────────────

def bs_greeks(S, K, T_days, r, sigma, opt_type):
    """Black-Scholes Greeks for a single option."""
    T = T_days / 365
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return dict(delta=0, gamma=0, vega=0, theta=0, rho=0, price=0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    Nd1, Nd2 = norm.cdf(d1), norm.cdf(d2)
    nd1 = norm.pdf(d1)
    if opt_type == "Call":
        price = S * Nd1 - K * np.exp(-r * T) * Nd2
        delta = Nd1
        rho = K * T * np.exp(-r * T) * Nd2 / 100
        theta = (-(S * nd1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * Nd2) / 365
    else:
        price = K * np.exp(-r * T) * (1 - Nd2) - S * (1 - Nd1)
        delta = Nd1 - 1
        rho = -K * T * np.exp(-r * T) * (1 - Nd2) / 100
        theta = (-(S * nd1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * (1 - Nd2)) / 365
    gamma = nd1 / (S * sigma * np.sqrt(T))
    vega = S * nd1 * np.sqrt(T) / 100
    return dict(delta=round(delta, 4), gamma=round(gamma, 6),
                vega=round(vega, 4), theta=round(theta, 4),
                rho=round(rho, 4), price=round(price, 2))


# ══════════════════════════════════════════════════════════════════════════════
# PLOTLY CHARTS
# ══════════════════════════════════════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0f1117",
    font=dict(color="#9ca3af", size=12),
    margin=dict(l=10, r=10, t=30, b=10),
    showlegend=False,
)


def chart_return_distribution(var_data: dict, conf: float):
    sorted_rets = var_data["sorted_rets"]
    idx = var_data["cutoff_idx"]
    counts, bin_edges = np.histogram(sorted_rets, bins=60)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    colors = ["#ef4444" if bc < sorted_rets[idx] else "#3b82f6" for bc in bin_centers]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bin_centers * 100, y=counts, marker_color=colors, hovertemplate="%{x:.2f}%<extra></extra>"))
    fig.add_vline(x=sorted_rets[idx] * 100, line=dict(color="#f59e0b", width=1.5, dash="dash"),
                  annotation_text=f"VaR {conf*100:.0f}%", annotation_font_color="#f59e0b", annotation_font_size=11)
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text="Historical Return Distribution (10yr)", font_size=13, font_color="#9ca3af"),
                      xaxis=dict(title="Daily Return (%)", gridcolor="#1e2130"),
                      yaxis=dict(title="Frequency", gridcolor="#1e2130"))
    return fig


def chart_cumulative_returns(prices: pd.DataFrame, weights: dict):
    port_rets = compute_portfolio_returns(prices, weights)
    cum = (1 + port_rets).cumprod()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum.index, y=cum.values, mode="lines", line=dict(color="#3b82f6", width=1.5),
                             fill="tozeroy", fillcolor="rgba(59,130,246,0.07)", hovertemplate="%{x|%d %b %Y}: %{y:.3f}x<extra></extra>"))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text="Portfolio Cumulative Return", font_size=13, font_color="#9ca3af"),
                      xaxis=dict(gridcolor="#1e2130"), yaxis=dict(gridcolor="#1e2130", tickformat=".2f"))
    return fig


def chart_concentration(conc_df: pd.DataFrame):
    df = conc_df.sort_values("Weight", ascending=True)
    colors = ["#ef4444" if f.startswith("🔴") else "#f59e0b" if f.startswith("🟡") else "#22c55e" for f in df["Flag"]]
    fig = go.Figure(go.Bar(
        x=df["Weight"] * 100, y=df["Ticker"], orientation="h",
        marker_color=colors, text=[f"{w*100:.1f}%" for w in df["Weight"]],
        textposition="outside", textfont_color="#9ca3af",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.add_vline(x=25, line=dict(color="#ef4444", width=1, dash="dot"), annotation_text="25% limit", annotation_font_color="#ef4444", annotation_font_size=10)
    fig.add_vline(x=15, line=dict(color="#f59e0b", width=1, dash="dot"), annotation_text="15% watch", annotation_font_color="#f59e0b", annotation_font_size=10)
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text="Position Concentration", font_size=13, font_color="#9ca3af"),
                      xaxis=dict(title="Portfolio Weight (%)", gridcolor="#1e2130"),
                      yaxis=dict(gridcolor="#1e2130"), height=max(250, len(df) * 36 + 80))
    return fig


def chart_stress_tests(stress_df: pd.DataFrame):
    df = stress_df.sort_values("P&L Impact (₹)")
    colors = ["#ef4444" if s.startswith("🔴") else "#f59e0b" if s.startswith("🟡") else "#22c55e" for s in df["Severity"]]
    fig = go.Figure(go.Bar(
        x=df["P&L Impact (₹)"] / 1e5, y=df["Scenario"], orientation="h",
        marker_color=colors, hovertemplate="%{y}<br>₹%{x:.1f}L<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text="Stress Test P&L Impact (₹ Lakhs)", font_size=13, font_color="#9ca3af"),
                      xaxis=dict(gridcolor="#1e2130"), yaxis=dict(gridcolor="#1e2130"),
                      height=350)
    return fig


def chart_rolling_var(prices: pd.DataFrame, weights: dict, conf: float, port_value: float, window: int = 252):
    port_rets = compute_portfolio_returns(prices, weights)
    rolling_var = port_rets.rolling(window).quantile(1 - conf).abs() * port_value / 1e5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rolling_var.index, y=rolling_var.values, mode="lines",
                             line=dict(color="#f59e0b", width=1.5),
                             fill="tozeroy", fillcolor="rgba(245,158,11,0.07)",
                             hovertemplate="%{x|%d %b %Y}: ₹%{y:.1f}L<extra></extra>"))
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=f"Rolling 1yr VaR ({conf*100:.0f}%) — ₹ Lakhs", font_size=13, font_color="#9ca3af"),
                      xaxis=dict(gridcolor="#1e2130"), yaxis=dict(gridcolor="#1e2130"))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# REPORT EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def generate_text_report(portfolio: dict, port_value: float, conf: float, var_data: dict, stress_df: pd.DataFrame, conc_df: pd.DataFrame) -> str:
    lines = [
        "=" * 70,
        "           DAILY MARKET RISK REPORT",
        f"           Generated: {datetime.now().strftime('%d %b %Y, %H:%M IST')}",
        "=" * 70,
        "",
        f"Portfolio Value : ₹{port_value:,.0f}",
        f"Positions       : {len(portfolio)}",
        f"Confidence Level: {conf*100:.0f}%",
        "",
        "── VALUE AT RISK ────────────────────────────────────────────────────",
        f"  1-Day VaR ({conf*100:.0f}%)   : ₹{var_data['var_inr']:,.0f}  ({var_data['var_pct']*100:.2f}%)",
        f"  Expected Shortfall : ₹{var_data['es_inr']:,.0f}  ({var_data['es_pct']*100:.2f}%)",
        "",
        "── STRESS TESTS ─────────────────────────────────────────────────────",
    ]
    for _, row in stress_df.iterrows():
        lines.append(f"  {row['Scenario']:<40} {row['P&L Impact']}")
    lines += [
        "",
        "── CONCENTRATION RISK ───────────────────────────────────────────────",
    ]
    for _, row in conc_df.iterrows():
        lines.append(f"  {row['Ticker']:<15} {row['Weight %']:>6}   {row['Exposure']}   {row['Flag']}")
    lines += [
        "",
        "── DISCLAIMER ───────────────────────────────────────────────────────",
        "  This report is for informational purposes only. VaR is a",
        "  statistical measure and does not guarantee future losses.",
        "  Past performance is not indicative of future results.",
        "=" * 70,
    ]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🛡️ Market Risk Dashboard")
    st.markdown("<div style='color:#6b7280;font-size:12px;margin-bottom:20px'>Institutional-grade risk for lean teams</div>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### ⚙️ Parameters")
    port_value = st.number_input("Portfolio Value (₹)", min_value=10000, max_value=100_000_000_000,
                                  value=10_000_000, step=100000, format="%d")
    conf_level = st.selectbox("VaR Confidence Level", [0.95, 0.99], format_func=lambda x: f"{x*100:.0f}%")
    lookback = st.selectbox("Lookback Period", [10, 5, 3], format_func=lambda x: f"{x} years")
    risk_free = st.slider("Risk-free Rate (% p.a.)", 4.0, 10.0, 6.5, 0.1) / 100

    st.markdown("---")
    st.markdown("""
    <div style='font-size:11px;color:#4b5563;line-height:1.8'>
    📡 Data: Yahoo Finance (yfinance)<br>
    📊 Method: Historical Simulation<br>
    🔢 Greeks: Black-Scholes-Merton<br>
    🕐 Updated: Real-time on run
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("# 🛡️ Market Risk Dashboard")
st.markdown(f"<div style='color:#6b7280;font-size:13px;margin-bottom:8px'>VaR · Stress Tests · Greeks · Concentration Risk &nbsp;|&nbsp; {datetime.now().strftime('%d %b %Y, %H:%M IST')}</div>", unsafe_allow_html=True)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# INPUT: PORTFOLIO
# ══════════════════════════════════════════════════════════════════════════════

tab_upload, tab_manual, tab_options = st.tabs(["📁 Upload Portfolio CSV", "✏️ Pick Stocks Manually", "📈 Options Positions"])


# ── TAB 1: CSV Upload ─────────────────────────────────────────────────────────
with tab_upload:
    st.markdown("#### Upload your portfolio file")
    st.markdown("<div style='color:#6b7280;font-size:13px'>Accepted columns: <code>ticker</code> and <code>weight</code> (0–1 or 0–100). NSE tickers need the <code>.NS</code> suffix (e.g. <code>RELIANCE.NS</code>).</div>", unsafe_allow_html=True)
    st.markdown("")

    # Sample CSV download
    sample_csv = "ticker,weight\nRELIANCE.NS,0.25\nINFY.NS,0.20\nHDFCBANK.NS,0.20\nTCS.NS,0.15\nITC.NS,0.10\nSBI.NS,0.10"
    st.download_button("⬇️ Download sample CSV", sample_csv, "sample_portfolio.csv", "text/csv")

    uploaded_file = st.file_uploader("", type=["csv", "xlsx"], label_visibility="collapsed")
    portfolio_from_upload = {}

    if uploaded_file:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_up = pd.read_csv(uploaded_file)
            else:
                df_up = pd.read_excel(uploaded_file)

            # Normalise column names
            df_up.columns = df_up.columns.str.lower().str.strip()
            ticker_col = next((c for c in df_up.columns if "ticker" in c or "symbol" in c or "stock" in c), df_up.columns[0])
            weight_col = next((c for c in df_up.columns if "weight" in c or "wt" in c or "allocation" in c), df_up.columns[1])
            df_up = df_up[[ticker_col, weight_col]].dropna()
            df_up.columns = ["ticker", "weight"]
            df_up["ticker"] = df_up["ticker"].str.strip().str.upper()
            df_up["weight"] = pd.to_numeric(df_up["weight"], errors="coerce")
            df_up = df_up.dropna()

            # Normalise weights: accept 0-1 or 0-100
            if df_up["weight"].max() > 1.5:
                df_up["weight"] = df_up["weight"] / 100
            df_up["weight"] = df_up["weight"] / df_up["weight"].sum()
            portfolio_from_upload = dict(zip(df_up["ticker"], df_up["weight"]))

            st.success(f"✅ Loaded {len(portfolio_from_upload)} positions")
            st.dataframe(df_up.assign(**{"Weight %": (df_up["weight"]*100).round(2)})[["ticker","Weight %"]], hide_index=True, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Parse error: {e}")


# ── TAB 2: Manual Picker ──────────────────────────────────────────────────────
with tab_manual:
    st.markdown("#### Build your portfolio")
    st.markdown("<div style='color:#6b7280;font-size:13px'>Use NSE tickers with <code>.NS</code> suffix for Indian equities (e.g. <code>RELIANCE.NS</code>). US stocks use plain tickers (e.g. <code>AAPL</code>).</div><br>", unsafe_allow_html=True)

    if "manual_rows" not in st.session_state:
        st.session_state.manual_rows = [
            {"ticker": "RELIANCE.NS", "weight": 25.0},
            {"ticker": "INFY.NS",     "weight": 20.0},
            {"ticker": "HDFCBANK.NS", "weight": 20.0},
            {"ticker": "TCS.NS",      "weight": 15.0},
            {"ticker": "ITC.NS",      "weight": 20.0},
        ]

    col_add, col_clear = st.columns([1, 5])
    with col_add:
        if st.button("➕ Add row") and len(st.session_state.manual_rows) < 20:
            st.session_state.manual_rows.append({"ticker": "", "weight": 0.0})

    headers = st.columns([3, 2, 1])
    headers[0].markdown("<div style='font-size:11px;color:#6b7280;font-weight:600;text-transform:uppercase;letter-spacing:0.4px'>Ticker</div>", unsafe_allow_html=True)
    headers[1].markdown("<div style='font-size:11px;color:#6b7280;font-weight:600;text-transform:uppercase;letter-spacing:0.4px'>Weight (%)</div>", unsafe_allow_html=True)

    to_delete = []
    for i, row in enumerate(st.session_state.manual_rows):
        c1, c2, c3 = st.columns([3, 2, 1])
        st.session_state.manual_rows[i]["ticker"] = c1.text_input(f"T{i}", value=row["ticker"], label_visibility="collapsed", key=f"mt_{i}").strip().upper()
        st.session_state.manual_rows[i]["weight"] = c2.number_input(f"W{i}", value=row["weight"], min_value=0.0, max_value=100.0, step=0.5, label_visibility="collapsed", key=f"mw_{i}")
        if c3.button("✕", key=f"del_{i}"):
            to_delete.append(i)

    for i in reversed(to_delete):
        st.session_state.manual_rows.pop(i)

    total_w = sum(r["weight"] for r in st.session_state.manual_rows)
    if abs(total_w - 100) < 0.1:
        st.success(f"✅ Weights sum to {total_w:.1f}%")
    elif total_w > 100:
        st.error(f"⚠️ Over-allocated: {total_w:.1f}% (reduce by {total_w-100:.1f}%)")
    else:
        st.warning(f"⚠️ Under-allocated: {total_w:.1f}% (add {100-total_w:.1f}% more)")

    portfolio_from_manual = {
        r["ticker"]: r["weight"] / 100
        for r in st.session_state.manual_rows
        if r["ticker"] and r["weight"] > 0
    }
    if portfolio_from_manual:
        total = sum(portfolio_from_manual.values())
        portfolio_from_manual = {k: v/total for k, v in portfolio_from_manual.items()}


# ── TAB 3: Options ─────────────────────────────────────────────────────────────
with tab_options:
    st.markdown("#### Options positions (Greeks calculator)")
    st.markdown("<div style='color:#6b7280;font-size:13px'>Enter your options positions to compute Black-Scholes Greeks. All fields required.</div><br>", unsafe_allow_html=True)

    if "option_rows" not in st.session_state:
        st.session_state.option_rows = [
            {"underlying": "NIFTY", "type": "Call", "strike": 22000.0, "spot": 21850.0, "expiry_days": 30, "iv_pct": 18.0, "qty": 1},
        ]

    if st.button("➕ Add option"):
        st.session_state.option_rows.append(
            {"underlying": "", "type": "Call", "strike": 0.0, "spot": 0.0, "expiry_days": 30, "iv_pct": 20.0, "qty": 1}
        )

    opt_to_del = []
    for i, opt in enumerate(st.session_state.option_rows):
        with st.expander(f"Option {i+1}: {opt.get('underlying','—')} {opt.get('type','—')} {opt.get('strike','')}", expanded=True):
            c1, c2, c3, c4, c5, c6, c7 = st.columns([2, 1.5, 1.5, 1.5, 1.5, 1.5, 1])
            st.session_state.option_rows[i]["underlying"] = c1.text_input("Underlying", value=opt["underlying"], key=f"ouk_{i}").upper()
            st.session_state.option_rows[i]["type"] = c2.selectbox("Type", ["Call", "Put"], index=0 if opt["type"]=="Call" else 1, key=f"otyp_{i}")
            st.session_state.option_rows[i]["strike"] = c3.number_input("Strike", value=float(opt["strike"]), step=50.0, key=f"ostk_{i}")
            st.session_state.option_rows[i]["spot"] = c4.number_input("Spot", value=float(opt["spot"]), step=50.0, key=f"osp_{i}")
            st.session_state.option_rows[i]["expiry_days"] = c5.number_input("Expiry (days)", value=int(opt["expiry_days"]), min_value=1, step=1, key=f"oexp_{i}")
            st.session_state.option_rows[i]["iv_pct"] = c6.number_input("IV (%)", value=float(opt["iv_pct"]), step=0.5, key=f"oiv_{i}")
            st.session_state.option_rows[i]["qty"] = c7.number_input("Qty", value=int(opt["qty"]), min_value=1, step=1, key=f"oqty_{i}")
            if st.button(f"Remove option {i+1}", key=f"odel_{i}"):
                opt_to_del.append(i)

    for i in reversed(opt_to_del):
        st.session_state.option_rows.pop(i)


# ══════════════════════════════════════════════════════════════════════════════
# RUN BUTTON
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("---")

# Decide which portfolio to use
active_portfolio = {}
if uploaded_file and portfolio_from_upload:
    active_portfolio = portfolio_from_upload
    st.info(f"📁 Using uploaded portfolio ({len(active_portfolio)} positions)")
elif portfolio_from_manual:
    active_portfolio = portfolio_from_manual
    st.info(f"✏️ Using manual portfolio ({len(active_portfolio)} positions)")
else:
    st.warning("⚠️ Add a portfolio in the Upload or Pick Stocks tab before running.")

run_col, _ = st.columns([2, 5])
with run_col:
    run_clicked = st.button("⚡ Run Risk Analysis", disabled=not active_portfolio)


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

if run_clicked and active_portfolio:
    tickers = list(active_portfolio.keys())
    t_start = time.time()

    st.markdown("---")
    st.markdown("### ⏱️ Running analysis…")

    progress = st.progress(0)
    status_txt = st.empty()

    STEPS = [
        ("📡 Fetching 10yr price history from Yahoo Finance…", 0.12),
        ("📊 Computing daily portfolio returns…", 0.25),
        ("🎲 Running Historical Simulation VaR…", 0.45),
        ("💥 Applying stress test scenarios…", 0.60),
        ("🔍 Checking concentration risk flags…", 0.75),
        ("🔢 Computing Black-Scholes Greeks…", 0.88),
        ("📄 Compiling daily risk report…", 1.00),
    ]

    for msg, pct in STEPS:
        status_txt.markdown(f"<div style='color:#6b7280;font-size:13px'>{msg}</div>", unsafe_allow_html=True)
        progress.progress(pct)
        time.sleep(0.2)

    # ── Fetch data ─────────────────────────────────────────────────────────
    try:
        prices = fetch_price_data(tickers, lookback)
        missing = [t for t in tickers if t not in prices.columns]
        if missing:
            st.warning(f"⚠️ Tickers not found or delisted: {', '.join(missing)}. Proceeding without them.")
        found_tickers = [t for t in tickers if t in prices.columns]
        if not found_tickers:
            st.error("❌ No valid tickers found. Check your ticker symbols.")
            st.stop()
        active_portfolio_clean = {t: active_portfolio[t] for t in found_tickers}
        total = sum(active_portfolio_clean.values())
        active_portfolio_clean = {k: v/total for k, v in active_portfolio_clean.items()}
    except Exception as e:
        st.error(f"❌ Data fetch failed: {e}")
        st.stop()

    # ── Core calculations ──────────────────────────────────────────────────
    port_rets = compute_portfolio_returns(prices, active_portfolio_clean)
    var_data = historical_var(port_rets, conf_level, port_value)
    stress_df = stress_tests(port_rets, port_value)
    conc_df = concentration_risk(active_portfolio_clean, port_value)

    # Greeks
    greeks_rows = []
    for opt in st.session_state.option_rows:
        if opt["underlying"] and opt["strike"] > 0 and opt["spot"] > 0:
            g = bs_greeks(opt["spot"], opt["strike"], opt["expiry_days"], risk_free, opt["iv_pct"]/100, opt["type"])
            greeks_rows.append({
                "Contract": f"{opt['underlying']} {opt['type']} {opt['strike']:.0f}",
                "Spot": opt["spot"],
                "Strike": opt["strike"],
                "Expiry": f"{opt['expiry_days']}d",
                "IV": f"{opt['iv_pct']:.1f}%",
                "Qty": opt["qty"],
                "Price": g["price"],
                "Delta": g["delta"],
                "Gamma": g["gamma"],
                "Vega": g["vega"],
                "Theta": g["theta"],
                "Rho": g["rho"],
            })

    elapsed = time.time() - t_start
    status_txt.empty()
    progress.empty()

    # ══════════════════════════════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════════════════════════════

    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:12px;margin:12px 0 4px 0'>
      <h2 style='margin:0'>📋 Daily Risk Report</h2>
      <span style='background:#152d1a;color:#86efac;border:1px solid #22c55e;border-radius:20px;padding:4px 12px;font-size:12px'>
        ✅ Generated in {elapsed:.1f}s
      </span>
    </div>
    <div style='color:#6b7280;font-size:12px;margin-bottom:20px'>
      {datetime.now().strftime('%d %b %Y, %H:%M IST')} &nbsp;·&nbsp; {len(active_portfolio_clean)} positions &nbsp;·&nbsp;
      {conf_level*100:.0f}% confidence &nbsp;·&nbsp; {lookback}yr lookback
    </div>
    """, unsafe_allow_html=True)

    # ── KEY METRICS ────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Portfolio Value", f"₹{port_value/1e5:.1f}L")
    m2.metric(f"1-Day VaR ({conf_level*100:.0f}%)", f"₹{var_data['var_inr']/1e5:.2f}L", f"{var_data['var_pct']*100:.2f}% of NAV", delta_color="inverse")
    m3.metric("Expected Shortfall", f"₹{var_data['es_inr']/1e5:.2f}L", f"{var_data['es_pct']*100:.2f}% of NAV", delta_color="inverse")
    m4.metric("Worst Stress Loss", f"₹{abs(stress_df['P&L Impact (₹)'].min())/1e5:.1f}L", "2008 GFC scenario", delta_color="inverse")
    high_conc = conc_df[conc_df["Flag"].str.startswith("🔴")]
    m5.metric("Concentration Flags", f"{len(high_conc)} HIGH", f"{len(conc_df[conc_df['Flag'].str.startswith('🟡')])} watch")

    st.markdown("")

    # ── CHARTS ROW 1 ──────────────────────────────────────────────────────
    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(chart_return_distribution(var_data, conf_level), use_container_width=True)
    with ch2:
        st.plotly_chart(chart_cumulative_returns(prices, active_portfolio_clean), use_container_width=True)

    # ── CHARTS ROW 2 ──────────────────────────────────────────────────────
    ch3, ch4 = st.columns(2)
    with ch3:
        st.plotly_chart(chart_concentration(conc_df), use_container_width=True)
    with ch4:
        st.plotly_chart(chart_stress_tests(stress_df), use_container_width=True)

    # Rolling VaR
    if len(port_rets) >= 252:
        st.plotly_chart(chart_rolling_var(prices, active_portfolio_clean, conf_level, port_value), use_container_width=True)

    # ── CONCENTRATION ALERTS ───────────────────────────────────────────────
    st.markdown("<div class='section-header'>Concentration Risk Flags</div>", unsafe_allow_html=True)
    any_flags = False
    for _, row in conc_df.iterrows():
        if row["Flag"].startswith("🔴"):
            st.markdown(f"<div class='risk-alert-high'>🔴 <strong>{row['Ticker']}</strong> — {row['Weight %']} of portfolio (₹{row['Weight']*port_value:,.0f}) exceeds the 25% single-stock limit. Consider rebalancing.</div>", unsafe_allow_html=True)
            any_flags = True
        elif row["Flag"].startswith("🟡"):
            st.markdown(f"<div class='risk-alert-medium'>🟡 <strong>{row['Ticker']}</strong> — {row['Weight %']} of portfolio exceeds the 15% watch threshold.</div>", unsafe_allow_html=True)
            any_flags = True
    if not any_flags:
        st.markdown("<div class='risk-alert-ok'>🟢 All positions within concentration limits. Portfolio is well-diversified.</div>", unsafe_allow_html=True)

    # ── STRESS TESTS TABLE ─────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Stress Test Results</div>", unsafe_allow_html=True)
    st.dataframe(
        stress_df[["Scenario", "Shock", "P&L Impact", "Severity"]],
        hide_index=True, use_container_width=True
    )

    # ── GREEKS TABLE ───────────────────────────────────────────────────────
    if greeks_rows:
        st.markdown("<div class='section-header'>Options Greeks (Black-Scholes-Merton)</div>", unsafe_allow_html=True)
        greeks_df = pd.DataFrame(greeks_rows)
        st.dataframe(greeks_df, hide_index=True, use_container_width=True)
    else:
        st.markdown("<div class='section-header'>Options Greeks</div>", unsafe_allow_html=True)
        st.markdown("<div style='color:#4b5563;font-size:13px;padding:12px 0'>No options positions added. Go to the Options tab to add positions.</div>", unsafe_allow_html=True)

    # ── EXPORT ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📥 Export Report")
    exp1, exp2, exp3 = st.columns(3)

    report_txt = generate_text_report(active_portfolio_clean, port_value, conf_level, var_data, stress_df, conc_df)
    with exp1:
        st.download_button(
            "📄 Download Text Report",
            report_txt,
            f"risk_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            "text/plain",
            use_container_width=True,
        )

    # Concentration CSV
    with exp2:
        conc_csv = conc_df[["Ticker","Weight %","Exposure","Flag"]].to_csv(index=False)
        st.download_button(
            "📊 Download Concentration CSV",
            conc_csv,
            f"concentration_{datetime.now().strftime('%Y%m%d')}.csv",
            "text/csv",
            use_container_width=True,
        )

    # Stress CSV
    with exp3:
        stress_csv = stress_df[["Scenario","Shock","P&L Impact","Severity"]].to_csv(index=False)
        st.download_button(
            "💥 Download Stress Test CSV",
            stress_csv,
            f"stress_tests_{datetime.now().strftime('%Y%m%d')}.csv",
            "text/csv",
            use_container_width=True,
        )

    st.markdown("""
    <div style='margin-top:24px;padding:12px 16px;background:#0f1117;border:1px solid #1e2130;border-radius:8px;font-size:11px;color:#4b5563;line-height:1.7'>
    ⚠️ <strong>Disclaimer:</strong> This dashboard is for informational and educational purposes only. VaR is a statistical measure
    and does not guarantee or predict actual losses. Past performance is not indicative of future results.
    This tool does not constitute financial advice. Always consult a qualified risk professional.
    </div>
    """, unsafe_allow_html=True)
