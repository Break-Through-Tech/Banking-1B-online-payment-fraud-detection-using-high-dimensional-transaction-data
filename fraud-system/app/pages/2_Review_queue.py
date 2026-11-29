import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import BLUE, GREY, LIME, NAVY, header, load_holdout_scores, load_results, page_setup

page_setup("Review queue")
header("Review queue", "How many alerts can your analysts handle? Choose a review budget and see the trade-off "
                       "on the 59,054 holdout payments.")

R, hs = load_results(), load_holdout_scores()
s, y, amt = hs.score.to_numpy(), hs.is_fraud.to_numpy(), hs.amount.to_numpy()
order = np.argsort(-s, kind="stable")
cum_tp, n, n_fraud = np.cumsum(y[order]), len(y), int(y.sum())
n_days = hs.day.nunique()

budget = st.slider("Review budget: share of all payments sent to an analyst", 0.5, 20.0, 5.0, 0.5, format="%.1f%%") / 100
k = max(1, int(round(n * budget)))
tp = int(cum_tp[k - 1]); fp = k - tp
fraud_dollars = float((amt[order][:k] * y[order][:k]).sum() / (amt * y).sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Alerts per day", f"{k / n_days:,.0f}", help=f"{k:,} alerts over {n_days} days of holdout traffic")
c2.metric("Fraud caught", f"{tp / n_fraud:.1%}", help=f"{tp:,} of {n_fraud:,} fraud cases")
c3.metric("Precision", f"{tp / k:.1%}", help="Share of alerts that are really fraud")
c4.metric("Legit alerts per fraud", f"{fp / max(tp, 1):.2f}", help="Good customers flagged for each fraud caught")
c5.metric("Fraud dollars caught", f"{fraud_dollars:.1%}")

rates = np.arange(1, n + 1) / n
step = max(1, n // 600)
fig = go.Figure()
fig.add_trace(go.Scatter(x=rates[::step] * 100, y=cum_tp[::step] / n_fraud * 100, name="Final model",
                         line=dict(color=BLUE, width=3)))
fig.add_trace(go.Scatter(x=rates[::step] * 100, y=rates[::step] * 100, name="Random review",
                         line=dict(color=GREY, dash="dot")))
fig.add_trace(go.Scatter(x=[budget * 100], y=[tp / n_fraud * 100], mode="markers", name="Your budget",
                         marker=dict(size=14, color=LIME, line=dict(color=NAVY, width=2))))
fig.update_layout(height=380, margin=dict(t=20, b=40, l=10, r=10), font_family="Montserrat", plot_bgcolor="white",
                  xaxis=dict(title="% of payments reviewed", range=[0, 25], gridcolor="#E6EBEF"),
                  yaxis=dict(title="% of fraud caught", range=[0, 100], gridcolor="#E6EBEF"),
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)

at = R["holdout_at_threshold"]
st.info(f"**Frozen threshold check.** The review threshold was set on validation to flag 5% of payments. "
        f"On the later holdout period it flagged {at['review_rate']:.1%} and caught {at['recall']:.1%} of fraud "
        f"with {at['precision']:.1%} precision, so the threshold carried over to new data.")

st.subheader("Riskiest payments in the queue")
top = hs.iloc[order[:k]].head(25).copy()
top["result"] = np.where(top.is_fraud == 1, "fraud", "legitimate")
st.dataframe(top[["TransactionID", "day", "product", "amount", "score", "result"]],
             column_config={"amount": st.column_config.NumberColumn(format="$%.2f"),
                            "score": st.column_config.ProgressColumn("fraud score", min_value=0, max_value=1,
                                                                     format="%.3f")},
             hide_index=True, use_container_width=True)
