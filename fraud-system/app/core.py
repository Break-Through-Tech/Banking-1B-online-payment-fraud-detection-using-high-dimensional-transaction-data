"""Shared helpers for the Streamlit demo: brand styling, cached loaders, scoring and plain-English reasons."""
from __future__ import annotations

import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DEMO_DIR = APP_DIR / "demo"
ASSET_DIR = APP_DIR / "assets"
MODEL_FILE = APP_DIR.parent / "model" / "artifacts" / "lightgbm_final.txt"

# Break Through Tech brand colours (breakthroughtech.org theme)
LIME, BLUE, NAVY, GREEN, GREY = "#C1F400", "#064D73", "#002D45", "#70B77E", "#8A99A6"
RISK_COLORS = {"High": "#B3261E", "Review": "#C77700", "Low": GREEN}

MODEL_LABELS = {
    "lgbm_final": "LightGBM (final)",
    "xgb_codes": "XGBoost",
    "net": "Neural net + embeddings",
    "logreg": "Logistic regression",
    "lgbm_no_history": "LightGBM, no account history",
    "lgbm_raw": "LightGBM, raw columns only",
}


def page_setup(title: str):
    st.set_page_config(page_title=f"{title} | Fraud Risk Demo", page_icon=str(ASSET_DIR / "btt_logo.svg"),
                       layout="wide")
    st.logo(str(ASSET_DIR / "btt_logo_white.svg"), size="large")
    st.markdown(
        f"""
        <style>
        h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
        .btt-band {{ background:{NAVY}; color:white; padding:1.1rem 1.4rem; border-radius:6px;
                    border-left:10px solid {LIME}; margin-bottom:1rem; }}
        .btt-band h1 {{ color:white; margin:0; font-size:2rem; }}
        .btt-band p {{ color:#D9E3EA; margin:0.25rem 0 0 0; }}
        .btt-eyebrow {{ color:{LIME}; font-weight:700; font-size:0.78rem; letter-spacing:0.12em; text-transform:uppercase; }}
        .pill {{ display:inline-block; padding:0.15rem 0.7rem; border-radius:999px; color:white; font-weight:700; }}
        div[data-testid="stMetric"] {{ background:#F3F6F8; border-radius:6px; padding:0.6rem 0.9rem;
                                       border-top:4px solid {LIME}; }}
        section[data-testid="stSidebar"] button[kind="primary"] p {{ color:{NAVY} !important; font-weight:700; }}
        </style>
        """, unsafe_allow_html=True)


def header(title: str, subtitle: str, eyebrow: str = "Banking 1B · Break Through Tech AI Studio"):
    st.markdown(f'<div class="btt-band"><div class="btt-eyebrow">{eyebrow}</div><h1>{title}</h1>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)


@st.cache_resource
def load_model() -> lgb.Booster:
    return lgb.Booster(model_file=str(MODEL_FILE))


@st.cache_data
def load_results() -> dict:
    return json.loads((DEMO_DIR / "results.json").read_text())


@st.cache_data
def load_transactions() -> pd.DataFrame:
    return pd.read_parquet(DEMO_DIR / "transactions.parquet")


@st.cache_data
def load_holdout_scores() -> pd.DataFrame:
    return pd.read_parquet(DEMO_DIR / "holdout_scores.parquet")


def risk_band(score: float, results: dict) -> str:
    t = results["thresholds"]
    if score >= t["high"]:
        return "High"
    if score >= t["review"]:
        return "Review"
    return "Low"


def pill(text: str) -> str:
    return f'<span class="pill" style="background:{RISK_COLORS.get(text, BLUE)}">{text}</span>'


# ----------------------------------------------------------------------------- plain-English feature names
_FIXED = {
    "TransactionAmt": "Transaction amount", "ProductCD": "Product code", "card1": "Card number group (card1)",
    "card2": "Card issuer group (card2)", "card3": "Card country group (card3)", "card4": "Card network",
    "card5": "Card category (card5)", "card6": "Debit or credit", "addr1": "Billing region (addr1)",
    "addr2": "Billing country (addr2)", "dist1": "Distance between addresses (dist1)",
    "dist2": "Distance between addresses (dist2)", "P_emaildomain": "Purchaser email domain",
    "R_emaildomain": "Recipient email domain", "DeviceType": "Device type (mobile/desktop)",
    "id_30": "Operating system", "id_31": "Browser", "id_33": "Screen resolution", "id_14": "Time zone (id_14)",
    "P_provider": "Email provider", "device_family": "Device family",
    "email_domain_relationship": "Purchaser vs recipient email match", "has_identity": "Identity data present",
    "amount_log1p": "Transaction amount (log)", "hour_sin": "Hour of day", "hour_cos": "Hour of day",
    "weekday_sin": "Day of week", "weekday_cos": "Day of week",
    "amount_to_product_median": "Amount vs typical amount for this product",
    "amount_train_frequency": "How common this exact amount is",
    "amount_fractional_unit": "Cents part of the amount",
    "amount_has_subcent_precision": "Amount has sub-cent precision (currency conversion)",
    "raw_missing_count": "Number of empty fields", "identity_missing_count": "Empty identity fields",
    "card_address_missing_count": "Empty card/address fields", "v_missing_count": "Empty V fields",
    "na_cluster": "Missing-data profile",
}
_KEY = {"k1": "card + address account", "k2": "card + email account"}


def describe(feature: str) -> str:
    """Turn a model column name into a short plain-English label."""
    if feature in _FIXED:
        return _FIXED[feature]
    if m := re.fullmatch(r"C(\d+)", feature):
        return f"Linked-count field C{m[1]} (e.g. addresses tied to the card)"
    if m := re.fullmatch(r"D(\d+)", feature):
        return f"Days-since field D{m[1]} (time since an earlier event)"
    if m := re.fullmatch(r"M(\d+)", feature):
        return f"Match check M{m[1]} (e.g. name vs address)"
    if m := re.fullmatch(r"V(\d+)", feature):
        return f"Vesta risk signal V{m[1]}"
    if m := re.fullmatch(r"id_(\d+)", feature):
        return f"Identity/device field id_{m[1]}"
    if feature.startswith("te_"):
        return f"Past fraud rate of {describe(feature[3:]).lower()}"
    if feature.startswith("freq_"):
        return f"How common the {describe(feature[5:]).lower()} is"
    if feature.startswith("na_block_"):
        return f"Missing-data block {feature[-2:]}"
    if m := re.fullmatch(r"vel_(k[12])_(txn|amt)_(\w+)", feature):
        what = "Transactions" if m[2] == "txn" else "Amount spent"
        return f"{what} on this {_KEY[m[1]]} in the last {m[3]}"
    if m := re.fullmatch(r"(?:beh_)?(k[12])_(.+)", feature):
        key, rest = _KEY[m[1]], m[2].replace("_", " ")
        rest = (rest.replace("amt", "amount").replace("secs since prev", "time since previous transaction")
                .replace("secs since same amount", "time since same amount").replace("prior", "earlier"))
        return f"{rest.capitalize()} ({key})"
    return feature


def explain(model: lgb.Booster, row: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """SHAP contributions (log-odds) for one transaction, largest first."""
    contrib = model.predict(row, pred_contrib=True)[0]
    names = model.feature_name()
    df = pd.DataFrame({"feature": names, "contribution": contrib[:-1],
                       "value": [row.iloc[0][n] for n in names]})
    df = df.reindex(df.contribution.abs().sort_values(ascending=False).index).head(top)
    df["what it means"] = df.feature.map(describe)
    return df


def fmt_value(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.2f}" if abs(v) < 1e6 else f"{v:,.0f}"
    return str(v)
