import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import BLUE, GREEN, GREY, LIME, MODEL_LABELS, NAVY, describe, header, load_results, page_setup

page_setup("Model performance")
header("Model performance", "Every model trained on the same older transactions and judged on the same later ones.")

R = load_results()
COLORS = {"lgbm_final": BLUE, "xgb_codes": GREEN, "net": "#C77700", "logreg": GREY}

st.subheader("Model comparison")
cmp = pd.DataFrame(R["comparison"])
table = pd.DataFrame({
    "model": cmp.model.map(MODEL_LABELS),
    "AP (validation)": cmp.val_pr_auc, "AP (holdout)": cmp.holdout_pr_auc, "ROC-AUC (holdout)": cmp.holdout_roc_auc,
    "Recall @1% FPR": cmp.holdout_recall_at_1pct_fpr, "Fraud in top 5%": cmp.holdout_fraud_cases_top5pct,
    "Legit/fraud @80%": cmp.holdout_tfpr_at_80pct_detection})
st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns[1:4]} |
                                {"Recall @1% FPR": "{:.1%}", "Fraud in top 5%": "{:.1%}",
                                 "Legit/fraud @80%": "{:.2f}"}),
             hide_index=True, use_container_width=True)
fr = cmp.holdout_fraud_rate.iloc[0]
st.caption(f"AP = average precision (area under the precision-recall curve); random ranking scores {fr:.3f}. "
           "The last two rows use the final LightGBM settings with fewer columns: they answer whether account "
           "history and engineered features help.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Precision vs recall (holdout)")
    fig = go.Figure()
    for k, c in R["pr_curves"].items():
        fig.add_trace(go.Scatter(x=c["recall"], y=c["precision"], name=MODEL_LABELS[k],
                                 line=dict(color=COLORS[k], width=3 if k == "lgbm_final" else 2)))
    fig.update_layout(height=380, margin=dict(t=10, b=40, l=10, r=10), font_family="Montserrat", plot_bgcolor="white",
                      xaxis=dict(title="recall (share of fraud caught)", gridcolor="#E6EBEF"),
                      yaxis=dict(title="precision", gridcolor="#E6EBEF", range=[0, 1.02]),
                      legend=dict(orientation="h", y=-0.22, x=0))
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Stable over time?")
    wk = pd.DataFrame(R["weekly"])
    fig = go.Figure()
    for split, color in (("validation", GREY), ("holdout", BLUE)):
        d = wk[wk.split == split]
        fig.add_trace(go.Bar(x=d.week, y=d.ap, name=split, marker_color=color))
    fig.update_layout(height=380, margin=dict(t=10, b=40, l=10, r=10), font_family="Montserrat", plot_bgcolor="white",
                      xaxis=dict(title="week of data (time offset from dataset start)"),
                      yaxis=dict(title="average precision", range=[0, 1], gridcolor="#E6EBEF"),
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Where it works and where it struggles (holdout AP by segment)")
seg = pd.DataFrame(R["segments"])
seg = seg.rename(columns={"lgbm_final": "LightGBM", "net": "Neural net", "logreg": "Logistic reg."})
st.dataframe(seg.style.format({"fraud_rate": "{:.1%}", "LightGBM": "{:.3f}", "Neural net": "{:.3f}",
                               "Logistic reg.": "{:.3f}", "rows": "{:,}"}),
             hide_index=True, use_container_width=True)
st.caption("Compare models within a row. Rows with more fraud get higher AP even at random, so don't compare across rows.")

st.subheader("What drives the score (mean |SHAP| on the holdout)")
a, b = st.columns([1.3, 1], gap="large")
with a:
    top = pd.DataFrame(R["shap_top"]).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.mean_abs, y=[f"{describe(f)}  ({f})" for f in top.feature], orientation="h",
                           marker_color=BLUE))
    fig.update_layout(height=460, margin=dict(t=10, b=40, l=10, r=10), font_family="Montserrat", plot_bgcolor="white",
                      xaxis=dict(title="mean |SHAP| (log-odds)", gridcolor="#E6EBEF"))
    st.plotly_chart(fig, use_container_width=True)
with b:
    fam = pd.DataFrame(R["shap_family"])
    fig = go.Figure(go.Bar(x=fam.mean_abs[::-1], y=fam.family[::-1], orientation="h", marker_color=LIME,
                           marker_line=dict(color=NAVY, width=1)))
    fig.update_layout(height=460, margin=dict(t=10, b=40, l=10, r=10), font_family="Montserrat", plot_bgcolor="white",
                      xaxis=dict(title="summed mean |SHAP| by feature family", gridcolor="#E6EBEF"))
    st.plotly_chart(fig, use_container_width=True)
