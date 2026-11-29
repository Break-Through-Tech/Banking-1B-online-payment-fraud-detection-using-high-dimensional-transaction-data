import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import (GREEN, NAVY, RISK_COLORS, explain, fmt_value, header, load_holdout_scores, load_model,
                  load_results, load_transactions, page_setup, pill, risk_band)

page_setup("Score a transaction")
header("Score a transaction", "The frozen model scores a real holdout payment live and explains the score.")

R, model, tx, hs = load_results(), load_model(), load_transactions(), load_holdout_scores()
features = model.feature_name()

with st.sidebar:
    st.markdown("**Pick a transaction**")
    kind = st.radio("Draw from", ["Fraud cases", "Legitimate payments", "Any"], index=0)
    if st.button("Draw another", type="primary", use_container_width=True) or "tx_pos" not in st.session_state \
            or st.session_state.get("tx_kind") != kind:
        pool = {"Fraud cases": np.flatnonzero(tx.is_fraud == 1), "Legitimate payments": np.flatnonzero(tx.is_fraud == 0),
                "Any": np.arange(len(tx))}[kind]
        st.session_state.tx_pos = int(np.random.default_rng().choice(pool))
        st.session_state.tx_kind = kind
    tid = st.selectbox("…or choose by TransactionID", tx.TransactionID.tolist(),
                       index=st.session_state.tx_pos, key=f"sel_{st.session_state.tx_pos}")
    pos = int(np.flatnonzero(tx.TransactionID.to_numpy() == tid)[0])
    reveal = st.toggle("Reveal true label", value=False)

row = tx.iloc[[pos]][features]
score = float(model.predict(row)[0])
band = risk_band(score, R)
# Scores are a ranking (they under-estimate the later period's fraud rate), so the gauge shows the
# score's percentile among all holdout payments, with the frozen thresholds marked at their percentiles.
all_scores = hs.score.to_numpy()
pct = float((all_scores < score).mean()) * 100
p_review = float((all_scores < R["thresholds"]["review"]).mean()) * 100
p_high = float((all_scores < R["thresholds"]["high"]).mean()) * 100

left, right = st.columns([1, 1.35], gap="large")
with left:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=pct, number={"suffix": "th pct", "valueformat": ".1f", "font": {"color": NAVY}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": RISK_COLORS[band]},
               "steps": [{"range": [0, p_review], "color": "#EAF4EC"},
                         {"range": [p_review, p_high], "color": "#FFE7B8"},
                         {"range": [p_high, 100], "color": "#F9DEDC"}]},
        title={"text": "Risk percentile among holdout payments", "font": {"color": NAVY, "size": 15}}))
    gauge.update_layout(height=260, margin=dict(t=50, b=10, l=30, r=30), font_family="Montserrat")
    st.plotly_chart(gauge, use_container_width=True)
    st.markdown(f"Decision: {pill(band)} &nbsp; model score **{score:.4f}**", unsafe_allow_html=True)
    st.caption(f"Review if score ≥ {R['thresholds']['review']:.4f} (riskiest 5% of validation), high risk if "
               f"≥ {R['thresholds']['high']:.3f} (riskiest 1%). Both thresholds were frozen on validation.")
    if reveal:
        truth = tx.is_fraud.iloc[pos] == 1
        color = "#B3261E" if truth else GREEN
        st.markdown(f'True label: <span class="pill" style="background:{color}">'
                    f'{"Fraud" if truth else "Legitimate"}</span>', unsafe_allow_html=True)

    r = tx.iloc[pos]
    st.markdown("**Transaction**")
    facts = {"TransactionID": r.TransactionID, "Amount": f"${r.TransactionAmt:,.2f}", "Product": r.ProductCD,
             "Card network / type": f"{fmt_value(r.card4)} / {fmt_value(r.card6)}",
             "Purchaser email": fmt_value(r.P_emaildomain), "Device": fmt_value(r.DeviceType),
             "Operating system / browser": f"{fmt_value(r.id_30)} / {fmt_value(r.id_31)}",
             "Earlier transactions on this account": fmt_value(r.get("k1_prior_count"))}
    st.dataframe({"field": list(facts), "value": [str(v) for v in facts.values()]},
                 hide_index=True, use_container_width=True)

with right:
    st.markdown("**Why this score? Top reasons (SHAP)**")
    ex = explain(model, row, top=8).iloc[::-1]
    colors = ["#B3261E" if c > 0 else GREEN for c in ex.contribution]
    fig = go.Figure(go.Bar(x=ex.contribution, y=[f"{w}  [{fmt_value(v)}]" for w, v in zip(ex["what it means"], ex.value)],
                           orientation="h", marker_color=colors,
                           hovertext=ex.feature, hovertemplate="%{hovertext}: %{x:+.2f}<extra></extra>"))
    fig.update_layout(height=420, margin=dict(t=10, b=40, l=10, r=10), font_family="Montserrat",
                      xaxis_title="log-odds",
                      plot_bgcolor="white", xaxis=dict(zeroline=True, zerolinecolor=NAVY, gridcolor="#E6EBEF"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red bars raise the fraud score, green bars lower it. Values in brackets are this payment's inputs. "
               "Many inputs are anonymized by the data provider (C, D, M, V fields), so their exact meaning is unknown.")
