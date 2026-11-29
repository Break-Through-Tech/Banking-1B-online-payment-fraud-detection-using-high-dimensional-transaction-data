import streamlit as st

from core import BLUE, LIME, NAVY, header, load_results, page_setup

page_setup("Home")
header("Online Payment Fraud Detection",
       "A fraud-risk score with reasons for every card-not-present transaction, "
       "trained on 590,540 labeled IEEE-CIS payments.")

R = load_results()
final = next(r for r in R["comparison"] if r["model"] == "lgbm_final")
at = R["holdout_at_threshold"]

st.subheader("Final results on the untouched holdout")
st.caption("The last 10% of transactions (59,054 payments), kept unseen until the model and threshold were "
           "frozen on validation, then scored once.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Average precision", f"{final['holdout_pr_auc']:.3f}",
          help=f"Random ranking scores {final['holdout_fraud_rate']:.3f}, the fraud rate.")
c2.metric("Fraud caught when reviewing 5%", f"{at['recall']:.0%}",
          help="Share of fraud cases above the review threshold set on validation.")
c3.metric("Fraud dollars caught", f"{at['fraud_dollars']:.0%}", help="At the same review threshold.")
c4.metric("Legit alerts per fraud caught", f"{at['legit_per_fraud']:.2f}",
          help="At the same review threshold. Lower means less wasted analyst time.")

st.subheader("What you can do here")
a, b, c = st.columns(3)
with a:
    st.markdown("**1 · Score a transaction**  \nPick a real holdout payment. The model scores it live and "
                "shows the reasons behind the score (SHAP).")
    st.page_link("pages/1_Score_a_transaction.py", label="Open scorer", icon=":material/search:")
with b:
    st.markdown("**2 · Review queue**  \nChoose how many alerts your team can review. See how much fraud "
                "that catches and how many good customers get flagged.")
    st.page_link("pages/2_Review_queue.py", label="Open review queue", icon=":material/tune:")
with c:
    st.markdown("**3 · Model performance**  \nCompare the final model with logistic regression, XGBoost and "
                "a neural network, by segment and over time.")
    st.page_link("pages/3_Model_performance.py", label="Open performance", icon=":material/insights:")

st.subheader("How it works")
steps = [("Data", "Transactions joined with identity data; split by time: 80% train, 10% validation, 10% holdout."),
         ("Features", "537 columns: raw fields plus account history, velocity, encodings and missing-data signals, "
                      "all from earlier transactions only."),
         ("Model", "LightGBM gradient-boosted trees; settings and threshold chosen on validation."),
         ("Explain", "SHAP splits each score into per-feature contributions, shown as plain-English reasons."),
         ("Decide", "Scores above the threshold go to an analyst; the top 1% are marked high risk.")]
cols = st.columns(len(steps))
for col, (title, text) in zip(cols, steps):
    col.markdown(f'<div style="border-top:5px solid {LIME};background:#F3F6F8;padding:0.7rem;border-radius:4px;'
                 f'min-height:170px"><b style="color:{NAVY}">{title}</b><br><span style="font-size:0.9rem">{text}'
                 f'</span></div>', unsafe_allow_html=True)

st.divider()
st.markdown(f"<span style='color:{BLUE}'><b>Team Banking 1B</b></span> · Kyaw Thi (Eric) Ha · Salamot Fakoya · "
            "Jean Cho · Jennifer Perez-Juarez · Salvador Frias · Susie Marrero · Bianca Blevins  \n"
            "Challenge Advisor **Debasmita Das** · AI Studio Coach **Harshini Donepudi** · "
            "Break Through Tech AI Studio, Fall 2026", unsafe_allow_html=True)
st.caption("Data: public IEEE-CIS Fraud Detection dataset (Vesta / Kaggle). Features are anonymized; "
           "this is a research prototype, not a production system.")
