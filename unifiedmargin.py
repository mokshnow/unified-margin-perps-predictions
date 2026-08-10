"""Unified Margin Engine — dark, main-column UI (compute-hedging style)."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

# ==========================================
# User Inputs
# ==========================================
ASSET_CONFIG = {
    "BTC": {
        "spot_min": 50000.0,
        "spot_max": 130000.0,
        "spot_default": 60000.0,
        "step": 1000.0,
        "daily_vol_assumption": 0.03,
        "perp_haircut": 0.05,
        "brackets": [
            ("< $49,999.99", 0.001, 50000.0),
            ("$50,000 to $59,999.99", 50000.0, 60000.0),
            ("$60,000 to $69,999.99", 60000.0, 70000.0),
            ("$70,000 to $79,999.99", 70000.0, 80000.0),
            ("$80,000 to $89,999.99", 80000.0, 90000.0),
            ("$90,000 to $99,999.99", 90000.0, 100000.0),
            ("> $100,000", 100000.0, float("inf")),
        ],
    },
    "ETH": {
        "spot_min": 1000.0,
        "spot_max": 8000.0,
        "spot_default": 1500.0,
        "step": 50.0,
        "daily_vol_assumption": 0.04,
        "perp_haircut": 0.06,
        "brackets": [
            ("999.99 or below", 0.001, 1000.0),
            ("1,000 to 1,249.99", 1000.0, 1250.0),
            ("1,250 to 1,499.99", 1250.0, 1500.0),
            ("1,500 to 1,749.99", 1500.0, 1750.0),
            ("1,750 to 1,999.99", 1750.0, 2000.0),
            ("2,000 to 2,249.99", 2000.0, 2250.0),
            ("2,250 to 2,499.99", 2250.0, 2500.0),
            ("2,500 to 2,749.99", 2500.0, 2750.0),
            ("2,750 to 2,999.99", 2750.0, 3000.0),
            ("3,000 to 3,249.99", 3000.0, 3250.0),
            ("3,250 to 3,499.99", 3250.0, 3500.0),
            ("3,500 to 3,749.99", 3500.0, 3750.0),
            ("3,750 to 3,999.99", 3750.0, 4000.0),
            ("4,000 to 4,249.99", 4000.0, 4250.0),
            ("4,250 to 4,499.99", 4250.0, 4500.0),
            ("4,500 to 4,749.99", 4500.0, 4750.0),
            ("4,750 to 4,999.99", 4750.0, 5000.0),
            ("5,000 or above", 5000.0, float("inf")),
        ],
    },
    "SOL": {
        "spot_min": 30.0,
        "spot_max": 400.0,
        "spot_default": 75.0,
        "step": 5.0,
        "daily_vol_assumption": 0.05,
        "perp_haircut": 0.08,
        "brackets": [
            ("100 or above", 100.0, float("inf")),
            ("150 or above", 150.0, float("inf")),
            ("200 or above", 200.0, float("inf")),
            ("250 or above", 250.0, float("inf")),
            ("300 or above", 300.0, float("inf")),
            ("350 or above", 350.0, float("inf")),
            ("400 or above", 400.0, float("inf")),
            ("450 or above", 450.0, float("inf")),
        ],
    },
    "HYPE": {
        "spot_min": 10.0,
        "spot_max": 100.0,
        "spot_default": 65.0,
        "step": 1.0,
        "daily_vol_assumption": 0.08,
        "perp_haircut": 0.12,
    },
    "ZEC": {
        "spot_min": 100.0,
        "spot_max": 1000.0,
        "spot_default": 385.0,
        "step": 5.0,
        "daily_vol_assumption": 0.06,
        "perp_haircut": 0.08,
    },
}

BASE_CORRELATION_MATRIX = {
    "BTC": {"BTC": 1.0, "ETH": 0.85, "SOL": 0.70, "HYPE": 0.40, "ZEC": 0.60},
    "ETH": {"BTC": 0.85, "ETH": 1.0, "SOL": 0.75, "HYPE": 0.45, "ZEC": 0.65},
    "SOL": {"BTC": 0.70, "ETH": 0.75, "SOL": 1.0, "HYPE": 0.50, "ZEC": 0.55},
    "HYPE": {"BTC": 0.40, "ETH": 0.45, "SOL": 0.50, "HYPE": 1.0, "ZEC": 0.30},
    "ZEC": {"BTC": 0.60, "ETH": 0.65, "SOL": 0.55, "HYPE": 0.30, "ZEC": 1.0},
}

PERP_ASSETS = ["BTC", "ETH", "SOL", "HYPE", "ZEC"]
PRED_ASSETS = ["BTC", "ETH", "SOL"]


# ==========================================
# Formulas
# ==========================================
class RiskMath:
    @staticmethod
    def calculate_binary_price(S, K, T, sigma, r=0.0325):
        if K == float("inf") or K <= 0:
            return 0.0
        T = max(T, 0.0001)
        d2 = (np.log(S / K) + (r - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def calculate_range_price(S, K_lower, K_upper, T, sigma, r=0.0325):
        return max(
            0.0,
            RiskMath.calculate_binary_price(S, K_lower, T, sigma, r)
            - RiskMath.calculate_binary_price(S, K_upper, T, sigma, r),
        )

    @staticmethod
    def calculate_binary_call_greeks(S, K, T, sigma, r=0.0325):
        if K == float("inf") or K <= 0:
            return 0.0, 0.0
        T = max(T, 0.0001)
        d2 = (np.log(S / K) + (r - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        delta = (np.exp(-r * T) * norm.pdf(d2)) / (sigma * S * np.sqrt(T))
        gamma = -(delta / S) * (1 + (d2 / (sigma * np.sqrt(T))))
        return delta, gamma

    @staticmethod
    def calculate_range_greeks(S, K_lower, K_upper, T, sigma, r=0.0325):
        d_lower, g_lower = RiskMath.calculate_binary_call_greeks(S, K_lower, T, sigma, r)
        d_upper, g_upper = RiskMath.calculate_binary_call_greeks(S, K_upper, T, sigma, r)
        return d_lower - d_upper, g_lower - g_upper

    @staticmethod
    def calculate_cross_asset_rho(
        S_perp,
        S_pred,
        K_lower,
        K_upper,
        T_current,
        sigma,
        vol_perp,
        vol_pred,
        base_corr,
        days_history=90,
    ):
        np.random.seed(42)

        Z1 = np.random.normal(0, 1, days_history)
        Z2 = base_corr * Z1 + np.sqrt(1 - base_corr**2) * np.random.normal(0, 1, days_history)

        r_perp = Z1 * vol_perp
        r_pred = Z2 * vol_pred

        spot_path_perp = [S_perp]
        spot_path_pred = [S_pred]

        for rp, rq in zip(reversed(r_perp), reversed(r_pred)):
            spot_path_perp.insert(0, spot_path_perp[0] / np.exp(rp))
            spot_path_pred.insert(0, spot_path_pred[0] / np.exp(rq))

        spot_path_perp = np.array(spot_path_perp)
        spot_path_pred = np.array(spot_path_pred)

        event_prices = []
        for i, S in enumerate(spot_path_pred):
            T_historical = T_current + ((days_history - i) / 365.0)
            p = RiskMath.calculate_range_price(S, K_lower, K_upper, T_historical, sigma)
            event_prices.append(p)

        event_prices = np.array(event_prices) + 1e-6

        spot_returns_perp = np.diff(np.log(spot_path_perp))
        event_returns = np.diff(np.log(event_prices))

        rho = np.corrcoef(spot_returns_perp, event_returns)[0, 1]
        return 0.0 if np.isnan(rho) else float(rho)

    @staticmethod
    def calc_isolated_var(exposure, vol, z_score):
        return abs(exposure * vol * z_score)

    @staticmethod
    def calc_unified_margin(
        var_perp, var_event, rho, is_offsetting, gamma, S_pred, contracts, shock_pct=0.05
    ):
        surcharge = 0.5 * abs(gamma) * ((S_pred * shock_pct) ** 2) * abs(contracts)

        effective_rho = -abs(rho) if is_offsetting else abs(rho)
        unified_var_sq = (var_perp**2) + (var_event**2) + (2 * effective_rho * var_perp * var_event)
        base_unified = np.sqrt(max(0, unified_var_sq))

        total_unified = base_unified + surcharge
        isolated_total = var_perp + var_event + surcharge
        return isolated_total, total_unified, surcharge


# ==========================================
# Dashboard
# ==========================================
st.set_page_config(
    page_title="Unified Margin Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg0: #0b1014;
  --bg1: #121a21;
  --ink: #e6eef4;
  --muted: #8aa0b0;
  --line: rgba(230, 238, 244, 0.1);
  --accent: #00DD94;
  --accent-dim: #00CE8E;
  --risk: #e06a5c;
  --warn: #d4a24c;
}

html, body, [class*="css"] {
  font-family: 'IBM Plex Sans', sans-serif;
  color: var(--ink);
  color-scheme: dark;
}

[data-testid="stSidebar"],
[data-testid="collapsedControl"],
header[data-testid="stHeader"],
#MainMenu, footer { display: none !important; visibility: hidden !important; }

[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
.main .block-container {
  background: transparent !important;
}

.stApp {
  background:
    radial-gradient(ellipse 80% 55% at 0% 0%, rgba(0, 221, 148, 0.12), transparent 50%),
    radial-gradient(ellipse 60% 45% at 100% 20%, rgba(70, 120, 180, 0.14), transparent 48%),
    radial-gradient(ellipse 50% 35% at 60% 100%, rgba(180, 90, 50, 0.06), transparent 50%),
    linear-gradient(180deg, #0b1014 0%, #101820 45%, #0d141a 100%) !important;
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  opacity: 0.4;
  background-image:
    linear-gradient(rgba(230,238,244,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(230,238,244,0.03) 1px, transparent 1px);
  background-size: 56px 56px;
  mask-image: radial-gradient(ellipse at 50% 30%, black 10%, transparent 70%);
}

.block-container {
  position: relative;
  z-index: 1;
  max-width: 1040px !important;
  padding: 2.5rem 1.75rem 4rem !important;
}

.top {
  padding-bottom: 1.75rem;
  border-bottom: 1px solid var(--line);
  margin-bottom: 0;
  animation: in 0.55s ease both;
}
.top h1 {
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 600;
  font-size: clamp(1.35rem, 2.8vw, 1.75rem);
  letter-spacing: -0.02em;
  margin: 0 0 0.45rem;
  color: var(--ink);
}
.top p {
  margin: 0;
  color: var(--muted);
  font-size: 0.98rem;
  max-width: 42rem;
  line-height: 1.5;
}

.kicker {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 1.05rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  margin: 0 0 0.55rem;
  font-weight: 600;
}
.block {
  padding: 1.75rem 0 0.5rem;
  animation: in 0.55s ease both;
}
.block.after-nav {
  padding-top: 1.75rem;
  margin-top: -1rem;
}
.block h2 {
  font-family: 'IBM Plex Sans', sans-serif;
  font-weight: 600;
  font-size: 1.15rem;
  margin: 0 0 0.35rem;
  color: var(--ink);
}
.block .hint {
  color: var(--muted);
  font-size: 0.9rem;
  margin: 0 0 1rem;
}

.strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  border: 1px solid rgba(230, 238, 244, 0.14);
  border-radius: 12px;
  background: rgba(18, 26, 33, 0.72);
  backdrop-filter: blur(8px);
  box-shadow:
    0 0 0 1px rgba(0, 221, 148, 0.04),
    0 12px 40px rgba(0, 0, 0, 0.28);
  overflow: visible;
}
.strip > div {
  padding: 1.15rem 1.1rem;
  border-right: 1px solid rgba(230, 238, 244, 0.1);
  overflow: visible;
  position: relative;
  z-index: 1;
}
.strip > div:hover { z-index: 5; }
.strip > div:last-child { border-right: none; }
.strip .lbl {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.4rem;
  display: inline-block;
  border-bottom: 1px solid transparent;
  line-height: 1.2;
}
.strip .lbl.tip {
  position: relative;
  display: inline-block;
  cursor: help;
  border-bottom: 1px dotted rgba(138, 160, 176, 0.55);
}
.strip .lbl.tip .tiptext {
  visibility: hidden;
  opacity: 0;
  position: absolute;
  left: 0;
  top: calc(100% + 8px);
  z-index: 60;
  width: min(260px, 70vw);
  padding: 0.65rem 0.75rem;
  border-radius: 8px;
  border: 1px solid rgba(230, 238, 244, 0.14);
  background: #162028;
  color: var(--ink);
  font-family: 'IBM Plex Sans', sans-serif;
  font-size: 0.8rem;
  font-weight: 400;
  letter-spacing: 0;
  text-transform: none;
  line-height: 1.4;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  pointer-events: none;
  transition: opacity 0.12s ease;
}
.strip .lbl.tip:hover .tiptext,
.strip .lbl.tip:focus-within .tiptext {
  visibility: visible;
  opacity: 1;
}
.strip .val {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 1.35rem;
  font-weight: 600;
  color: var(--ink);
  letter-spacing: -0.02em;
}
.strip .val.ok { color: var(--accent); }
.strip .val.bad { color: var(--risk); }
.strip .sub {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  color: var(--muted);
  margin-top: 0.25rem;
}
.strip .sub.ok { color: var(--accent); }

.compare {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 0.92rem;
}
.table-wrap {
  border: 1px solid rgba(230, 238, 244, 0.14);
  border-radius: 12px;
  background: rgba(18, 26, 33, 0.72);
  backdrop-filter: blur(8px);
  box-shadow:
    0 0 0 1px rgba(0, 221, 148, 0.04),
    0 12px 40px rgba(0, 0, 0, 0.28);
  overflow: hidden;
  margin-top: 0.15rem;
}
.compare.compact { width: 100%; font-size: 0.86rem; }
.compare.compact th { font-size: 0.58rem; padding: 0.7rem 1rem; }
.compare.compact td {
  padding: 0.62rem 1rem;
  font-variant-numeric: tabular-nums;
}
.compare th {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  text-align: right;
  padding: 0.75rem 1rem;
  border-bottom: 1px solid rgba(230, 238, 244, 0.12);
  background: rgba(0, 221, 148, 0.06);
  font-weight: 500;
}
.compare th:first-child { text-align: left; }
.compare td {
  padding: 0.7rem 1rem;
  border-bottom: 1px solid rgba(230, 238, 244, 0.07);
  text-align: right;
  color: var(--ink);
}
.compare tbody tr:last-child td { border-bottom: none; }
.compare tbody tr:hover td { background: rgba(230, 238, 244, 0.035); }
.compare td:first-child { text-align: left; color: var(--muted); }
.compare td.hi {
  font-family: 'IBM Plex Mono', monospace;
  color: var(--accent);
}
.compare td.diff {
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 500;
}
.compare td.diff.ok { color: var(--accent); }
.compare td.diff.bad { color: var(--risk); }

.row-line {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  padding: 0.45rem 0;
  border-bottom: 1px solid var(--line);
  color: var(--muted);
}
.row-line .tag { color: var(--accent); }
.row-line .WARN { color: var(--warn); }
.row-line .CRIT { color: var(--risk); }

[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p {
  color: var(--muted) !important;
}
.stSelectbox label, .stSlider label, .stNumberInput label, .stRadio label {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.68rem !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
}
.stSelectbox > div > div,
.stNumberInput input {
  background: rgba(18, 26, 33, 0.9) !important;
  border: 1px solid var(--line) !important;
  border-radius: 4px !important;
  color: var(--ink) !important;
}
div[data-baseweb="slider"] div[role="slider"] {
  background: var(--accent) !important;
}
.stRadio > div {
  gap: 0.5rem !important;
}
.stRadio [data-testid="stMarkdownContainer"] p {
  color: var(--ink) !important;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.82rem !important;
  letter-spacing: 0.04em !important;
  text-transform: none !important;
}

@keyframes in {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 900px) {
  .strip { grid-template-columns: 1fr 1fr; }
  .strip > div:nth-child(2n) { border-right: none; }
  .strip > div:nth-child(1),
  .strip > div:nth-child(2) {
    border-bottom: 1px solid rgba(230, 238, 244, 0.1);
  }
}
@media (max-width: 520px) {
  .strip { grid-template-columns: 1fr; }
  .strip > div { border-right: none !important; border-bottom: 1px solid rgba(230, 238, 244, 0.1); }
  .strip > div:last-child { border-bottom: none; }
}

.st-key-main_nav {
  margin: 0 !important;
  padding: 0 !important;
  border-bottom: 1px solid var(--line) !important;
}
.st-key-main_nav [data-testid="stVerticalBlock"] {
  gap: 0 !important;
  row-gap: 0 !important;
}
.st-key-main_nav [data-testid="stVerticalBlockBorderWrapper"],
.st-key-main_nav [data-testid="stElementContainer"],
.st-key-main_nav [data-testid="element-container"] {
  margin: 0 !important;
  padding: 0 !important;
  min-height: 0 !important;
}
.nav-pad {
  height: 1.35rem;
  width: 1px;
  max-width: 1px;
  overflow: hidden;
  opacity: 0;
  pointer-events: none;
}
.st-key-main_nav [data-testid="stSegmentedControl"] {
  width: fit-content !important;
  margin: 0 !important;
}
.st-key-main_nav [data-testid="stSegmentedControl"] > div {
  width: fit-content !important;
  justify-content: flex-start !important;
  background: transparent !important;
  border: none !important;
  gap: 0.65rem !important;
}
.st-key-main_nav [data-testid="stSegmentedControl"] * {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 1.56rem !important;
  line-height: 1.35 !important;
  font-weight: 500 !important;
  letter-spacing: 0.04em !important;
}
.st-key-main_nav [data-testid="stSegmentedControl"] label {
  padding: 0.7rem 1.15rem !important;
  color: var(--muted) !important;
  background: transparent !important;
  border: none !important;
  border-radius: 0 !important;
  margin: 0 !important;
}
.st-key-main_nav [data-testid="stSegmentedControl"] label[data-checked="true"],
.st-key-main_nav [data-testid="stSegmentedControl"] [aria-checked="true"] {
  color: var(--accent) !important;
  box-shadow: inset 0 -2px 0 var(--accent) !important;
  background: transparent !important;
}
.st-key-main_nav [data-testid="stWidgetLabel"] {
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}

.guide h3 {
  font-family: 'IBM Plex Sans', sans-serif;
  font-weight: 600;
  font-size: 1.1rem;
  color: var(--ink);
  margin: 1.75rem 0 0.55rem;
}
.guide h3:first-child { margin-top: 0.5rem; }
.guide p, .guide li {
  color: var(--muted) !important;
  line-height: 1.6;
  font-size: 0.95rem;
}
.guide strong { color: var(--ink); font-weight: 600; }
.guide code {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  color: var(--accent);
  background: rgba(0, 221, 148, 0.08);
  padding: 0.1rem 0.35rem;
  border-radius: 3px;
}
.guide .eq {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  color: var(--ink);
  background: rgba(18, 26, 33, 0.85);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 0.85rem 1rem;
  margin: 0.75rem 0 1rem;
  overflow-x: auto;
  white-space: pre-wrap;
}
.guide .flow {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  line-height: 1.55;
  color: var(--muted);
  background: rgba(18, 26, 33, 0.85);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 1rem 1.1rem;
  margin: 0.75rem 0 1rem;
  white-space: pre-wrap;
}
.guide ul { padding-left: 1.15rem; margin: 0.4rem 0 0.9rem; }
.guide li { margin-bottom: 0.35rem; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="top">
      <h1>Unified Margin Engine</h1>
      <p>
        Margin efficiency for perps hedged with prediction markets —
        unlock collateral when positions offset.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

NAV_SIMULATOR = "Simulator"
NAV_GUIDE = "README"

with st.container(key="main_nav"):
    st.markdown('<div class="nav-pad"></div>', unsafe_allow_html=True)
    page = st.segmented_control(
        "Navigate",
        options=[NAV_SIMULATOR, NAV_GUIDE],
        default=NAV_SIMULATOR,
        label_visibility="collapsed",
        key="main_nav_control",
        width="content",
    )
    st.markdown('<div class="nav-pad"></div>', unsafe_allow_html=True)
if page is None:
    page = NAV_SIMULATOR

if page == NAV_GUIDE:
    st.markdown(
        """
        <div class="block after-nav guide">
          <div class="kicker">How it works</div>
          <p>
            Unified Margin Engine calculates margin requirements for perpetuals hedged with
            predictions (or vice versa). When bets are inversely correlated, it shows how much
            collateral can be unlocked.
          </p>
          <p>
            Perps: <strong>BTC, ETH, SOL, HYPE, ZEC</strong>.
            Predictions: <strong>BTC / ETH / SOL</strong> price at end of 2026.
          </p>

          <h3>Inputs</h3>
          <p>
            Spot, IV, long/short perp, cost &amp; leverage, prediction outcome bracket,
            Yes/No shares, and contract count.
          </p>

          <h3>Pricing the outcome</h3>
          <p>
            End-of-2026 range markets are cash-or-nothing binaries. A price band is a bull call
            spread of binaries: <code>price(K_lower) − price(K_upper)</code> via Black–Scholes.
          </p>

          <h3>Correlation</h3>
          <p>
            Joint returns are modeled with a bivariate normal via Cholesky. We back out 90 days
            of synthetic spots, reprice the event each day, then correlate <em>returns</em>
            (perp spot vs event price).
          </p>

          <h3>Exposures &amp; hedge flag</h3>
          <p>
            Prediction delta/gamma from the range; Yes → +δ, No → −δ. Opposite-sign exposures
            mark an offsetting (hedged) book.
          </p>

          <h3>VaR &amp; unified margin</h3>
          <p>
            99% VaR (z = 2.576) with perp haircut and 12% event haircut. A gamma surcharge covers
            tail delta blow-ups near bracket edges. Unified margin uses a Gaussian-copula style
            combination of the two VaRs.
          </p>

          <div class="eq">Isolated = VaR_perp + VaR_event + γ surcharge

Unified = √(VaR_perp² + VaR_event² + 2·ρ·VaR_perp·VaR_event) + γ surcharge

Unlocked = Isolated − Unified</div>

          <div class="flow">spot / IV / size
    → binary / range price + greeks
    → synthetic ρ (90d Cholesky paths)
    → exposures → offsetting?
    → isolated vs unified margin
    → capital unlocked</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ---------- Simulator ----------
st.markdown(
    """
    <div class="block after-nav">
      <div class="kicker">Book</div>
      <p class="hint">Pair a perpetual with an end-of-2026 prediction outcome.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
with c1:
    perp_asset = st.selectbox("Perp", PERP_ASSETS, index=0)
with c2:
    pred_asset = st.selectbox("Prediction", PRED_ASSETS, index=1)

perp_cfg = ASSET_CONFIG[perp_asset]
pred_cfg = ASSET_CONFIG[pred_asset]

st.markdown(
    f"""
    <div class="block">
      <div class="kicker">{perp_asset} Perpetual</div>
    </div>
    """,
    unsafe_allow_html=True,
)

p1, p2 = st.columns(2)
with p1:
    perp_spot = st.slider(
        f"{perp_asset} Spot ($)",
        min_value=float(perp_cfg["spot_min"]),
        max_value=float(perp_cfg["spot_max"]),
        value=float(perp_cfg["spot_default"]),
        step=float(perp_cfg["step"]),
        key="perp_spot",
    )
with p2:
    perp_dir = st.radio("Position", ["LONG", "SHORT"], horizontal=True, key="perp_dir")

p3, p4 = st.columns(2)
with p3:
    perp_cost = st.number_input("Cost ($)", value=100000.0, step=1000.0, key="perp_cost")
with p4:
    perp_leverage = st.slider("Leverage", 1.0, 6.0, 3.0, 0.1, key="perp_lev")

total_perp_size = perp_cost * perp_leverage
st.markdown(
    f"""
    <div class="row-line" style="margin:0.15rem 0 0.5rem">
      <span class="tag">SIZE</span>
      &nbsp;{perp_leverage:.1f}× notional
      <strong style="color:#e6eef4">${total_perp_size:,.2f}</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="block">
      <div class="kicker">{pred_asset} · End of 2026</div>
    </div>
    """,
    unsafe_allow_html=True,
)

q1, q2 = st.columns(2)
with q1:
    pred_spot = st.slider(
        f"{pred_asset} Spot ($)",
        min_value=float(pred_cfg["spot_min"]),
        max_value=float(pred_cfg["spot_max"]),
        value=float(pred_cfg["spot_default"]),
        step=float(pred_cfg["step"]),
        key="pred_spot",
    )
with q2:
    bracket_labels = [b[0] for b in pred_cfg["brackets"]]
    selected_bracket_label = st.selectbox("Outcome", bracket_labels, key="bracket")

k_lower, k_upper = next(
    (b[1], b[2]) for b in pred_cfg["brackets"] if b[0] == selected_bracket_label
)

q3, q4 = st.columns(2)
with q3:
    vol = st.slider("Prediction IV", 0.1, 1.5, 0.5, 0.1, key="pred_iv")
with q4:
    event_dir = st.radio("Shares", ["Yes (Long)", "No (Short)"], horizontal=True, key="event_dir")

contracts = st.number_input("Total Contracts", value=100000, step=1000, key="contracts")

# ==========================================
# Calculations
# ==========================================
expiration_date = datetime(2026, 12, 31, 23, 59, 59)
time_remaining = expiration_date - datetime.now()
T_years = max(time_remaining.total_seconds() / (365.0 * 24 * 3600), 0.0001)

z_score = 2.576
base_corr = BASE_CORRELATION_MATRIX[perp_asset][pred_asset]

calculated_rho = RiskMath.calculate_cross_asset_rho(
    perp_spot,
    pred_spot,
    k_lower,
    k_upper,
    T_years,
    vol,
    perp_cfg["daily_vol_assumption"],
    pred_cfg["daily_vol_assumption"],
    base_corr,
)

raw_delta, gamma = RiskMath.calculate_range_greeks(pred_spot, k_lower, k_upper, T_years, vol)
active_delta = raw_delta if event_dir == "Yes (Long)" else -raw_delta

event_exposure = contracts * active_delta * pred_spot
perp_multiplier = 1 if perp_dir == "LONG" else -1
perp_exposure = total_perp_size * perp_multiplier

is_offsetting = np.sign(event_exposure) != np.sign(perp_exposure)
display_rho = -abs(calculated_rho) if is_offsetting else abs(calculated_rho)

var_perp = RiskMath.calc_isolated_var(perp_exposure, perp_cfg["perp_haircut"], z_score)
var_event = RiskMath.calc_isolated_var(event_exposure, 0.12, z_score)

isolated, unified, surcharge = RiskMath.calc_unified_margin(
    var_perp, var_event, calculated_rho, is_offsetting, gamma, pred_spot, contracts
)

capital_unlocked = isolated - unified
efficiency_gain = (capital_unlocked / isolated) * 100 if isolated > 0 else 0

if is_offsetting and abs(calculated_rho) > 0.1:
    status_cls, status_label, status_note = "tag", "HEDGED", "Offsetting exposures with meaningful ρ"
elif is_offsetting and abs(calculated_rho) <= 0.1:
    status_cls, status_label, status_note = "WARN", "WEAK ρ", "Offsetting but correlation is thin"
else:
    status_cls, status_label, status_note = "CRIT", "DIRECTIONAL", "Same-sign book — no margin relief"

days_left = max(int(time_remaining.total_seconds() // 86400), 0)

st.markdown(
    f"""
    <div class="row-line" style="margin:0.75rem 0 0.25rem">
      <span class="{status_cls}">{status_label}</span>
      &nbsp;{status_note}
      &nbsp;·&nbsp; ρ <strong style="color:#e6eef4">{display_rho:.4f}</strong>
      &nbsp;·&nbsp; T−{days_left}d
    </div>
    """,
    unsafe_allow_html=True,
)

unlock_cls = "ok" if capital_unlocked > 0 and is_offsetting else ("bad" if not is_offsetting else "")
margin_cls = "ok" if is_offsetting else "bad"

st.markdown(
    f"""
    <div class="block">
      <div class="kicker">Results</div>
      <div class="strip">
        <div>
          <div class="lbl tip">Prediction δ
            <span class="tiptext">Cash-or-nothing range delta × Yes/No sign.</span>
          </div>
          <div class="val">{active_delta:.5f}</div>
        </div>
        <div>
          <div class="lbl tip">Gamma surcharge
            <span class="tiptext">½ |γ| (S·5%)² · |contracts| — tail delta near bracket edges.</span>
          </div>
          <div class="val">${surcharge:,.0f}</div>
        </div>
        <div>
          <div class="lbl tip">Capital unlocked
            <span class="tiptext">Isolated − unified. Efficiency = unlocked / isolated.</span>
          </div>
          <div class="val {unlock_cls}">${capital_unlocked:,.0f}</div>
          <div class="sub {unlock_cls}">+{efficiency_gain:.1f}% efficiency</div>
        </div>
        <div>
          <div class="lbl tip">Unified margin
            <span class="tiptext">Copula-combined VaR + gamma surcharge.</span>
          </div>
          <div class="val {margin_cls}">${unified:,.0f}</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="block">
      <div class="kicker">Margin stack</div>
      <p class="hint">{perp_asset} perp vs {pred_asset} · {selected_bracket_label}</p>
      <div class="table-wrap">
        <table class="compare compact">
          <thead>
            <tr>
              <th>Component</th>
              <th>Amount</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>VaR perp</td>
              <td>${var_perp:,.2f}</td>
            </tr>
            <tr>
              <td>VaR event</td>
              <td>${var_event:,.2f}</td>
            </tr>
            <tr>
              <td>Gamma surcharge</td>
              <td>${surcharge:,.2f}</td>
            </tr>
            <tr>
              <td>Isolated total</td>
              <td>${isolated:,.2f}</td>
            </tr>
            <tr>
              <td>Unified total</td>
              <td class="hi">${unified:,.2f}</td>
            </tr>
            <tr>
              <td>Unlocked</td>
              <td class="diff {'ok' if capital_unlocked > 0 else 'bad'}">${capital_unlocked:,.2f}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

bar_color = "#00DD94" if is_offsetting else "#e06a5c"
fig = go.Figure(
    data=[
        go.Bar(
            name="Isolated",
            x=["Collateral"],
            y=[isolated],
            marker_color="rgba(138, 160, 176, 0.45)",
            hovertemplate="$%{y:,.2f}<extra>Isolated</extra>",
        ),
        go.Bar(
            name="Unified",
            x=["Collateral"],
            y=[unified],
            marker_color=bar_color,
            hovertemplate="$%{y:,.2f}<extra>Unified</extra>",
        ),
    ]
)
fig.update_layout(
    height=360,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(18, 26, 33, 0.55)",
    font=dict(family="IBM Plex Sans", color="#8aa0b0", size=12),
    barmode="group",
    bargap=0.35,
    margin=dict(l=16, r=16, t=28, b=16),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0,
        font=dict(color="#8aa0b0"),
    ),
    yaxis=dict(
        title="Capital ($)",
        showgrid=True,
        gridcolor="rgba(230,238,244,0.06)",
        color="#8aa0b0",
        tickprefix="$",
        tickformat=",.0f",
    ),
    xaxis=dict(showgrid=False, color="#8aa0b0"),
)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
