"""Editable PowerPoint version of the final presentation (mirrors Banking1B_Final_Presentation.tex).

Run from the repo root:  .venv/bin/python markdowns/latex/make_pptx.py
Writes markdowns/Banking1B_Final_Presentation.pptx. Uses Montserrat (install it from Google Fonts for the
intended look; PowerPoint falls back to a default sans-serif otherwise).
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG, BRAND = HERE / "slide_figs", HERE / "brand"
OUT = HERE.parent / "Banking1B_Final_Presentation.pptx"
FONT = "Montserrat"
LIME, BLUE, NAVY, GREEN = RGBColor(0xC1, 0xF4, 0x00), RGBColor(0x06, 0x4D, 0x73), RGBColor(0x00, 0x2D, 0x45), RGBColor(0x70, 0xB7, 0x7E)
BODY, MUTED, PANEL, AMBER, RED, WHITE = (RGBColor(0x1F, 0x3A, 0x4D), RGBColor(0x5F, 0x73, 0x83), RGBColor(0xF1, 0xF4, 0xF6),
                                         RGBColor(0xC7, 0x77, 0x00), RGBColor(0xB3, 0x26, 0x1E), RGBColor(0xFF, 0xFF, 0xFF))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N = [0]


def rect(s, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background(); r.shadow.inherit = False
    return r


def text(s, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP):
    """paras: list of paragraphs; each is a list of runs (text, size, bold, color) or a single run tuple."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        for t, size, bold, color in ([para] if isinstance(para, tuple) else para):
            r = p.add_run(); r.text = t
            r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), bold, color
    return tb


def bullets(s, x, y, w, h, items, size=14):
    tb = text(s, x, y, w, h, [[("■  ", size - 6, True, LIME), (it, size, False, BODY)] for it in items])
    for p in tb.text_frame.paragraphs:
        p.space_after = Pt(8)
    return tb


def slide(eyebrow, title):
    s = prs.slides.add_slide(BLANK); N[0] += 1
    rect(s, 0, 0.45, 0.12, 0.85, LIME)
    text(s, 0.55, 0.45, 12, 0.3, [(eyebrow.upper(), 10, True, BLUE)])
    text(s, 0.55, 0.72, 12.3, 0.6, [(title, 26, True, NAVY)])
    s.shapes.add_picture(str(BRAND / "btt_logo.png"), Inches(0.55), Inches(6.95), height=Inches(0.32))
    text(s, 7.5, 7.05, 5.3, 0.25, [[("Banking 1B · Online Payment Fraud Detection    ", 9, False, MUTED), (str(N[0]), 9, True, MUTED)]]
         ).text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    return s


def stat(s, x, y, big, small, color=BLUE, w=3.6):
    text(s, x, y, w, 0.7, [(big, 38, True, color)])
    text(s, x, y + 0.75, w, 0.8, [(small, 13, False, BODY)])


def card(s, x, y, w, h, title, body, size=13):
    rect(s, x, y, w, h, PANEL); rect(s, x, y, w, 0.06, LIME)
    paras = ([[(title, size + 1, True, NAVY)]] if title else []) + [[(b, size, False, BODY)] for b in body]
    text(s, x + 0.18, y + 0.2, w - 0.36, h - 0.3, paras)


def table(s, x, y, w, rows, widths, size=12, highlight=None, header=True, align_right=()):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.36 * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = str(val)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if (header and i == 0) else (PANEL if i == highlight else WHITE)
            c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.03)
            for p in c.text_frame.paragraphs:
                if j in align_right:
                    p.alignment = PP_ALIGN.RIGHT
                for r in p.runs:
                    r.font.name, r.font.size = FONT, Pt(size)
                    r.font.bold = (header and i == 0) or i == highlight
                    r.font.color.rgb = WHITE if (header and i == 0) else BODY
    return t


def pic(s, name, x, y, w=None, h=None):
    kw = {k: Inches(v) for k, v in (("width", w), ("height", h)) if v}
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kw)


def navy_slide():
    s = prs.slides.add_slide(BLANK); N[0] += 1
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    s.shapes.add_picture(str(BRAND / "btt_logo_white.png"), Inches(10.9), Inches(0.5), height=Inches(1.25))
    return s


# ------------------------------------------------------------------ 1 Title
s = navy_slide()
rect(s, 0, 1.55, 0.18, 2.3, LIME)
text(s, 0.8, 0.6, 9.5, 0.4, [("BREAK THROUGH TECH AI STUDIO · BANKING 1B · FINAL PRESENTATION", 12, True, LIME)])
text(s, 0.8, 1.5, 10, 2.0, [("Online Payment", 52, True, WHITE), ("Fraud Detection", 52, True, WHITE)])
text(s, 0.8, 3.65, 10, 0.5, [("A fraud-risk score with reasons, tested on payments it had never seen", 20, False, RGBColor(0xCC, 0xD5, 0xDA))])
text(s, 0.8, 4.6, 11.5, 0.9, [("TEAM", 10, True, LIME),
                              ("Kyaw Thi (Eric) Ha · Salamot Fakoya · Jean Cho · Jennifer Perez-Juarez · Salvador Frias · Susie Marrero · Bianca Blevins", 15, False, WHITE)])
text(s, 0.8, 5.65, 11.5, 0.4, [[("CHALLENGE ADVISOR  ", 10, True, LIME), ("Debasmita Das", 15, False, WHITE),
                                 ("        AI STUDIO COACH  ", 10, True, LIME), ("Harshini Donepudi", 15, False, WHITE)]])
text(s, 0.8, 6.6, 10, 0.3, [("December 2026 · IEEE-CIS Fraud Detection dataset (Vesta / Kaggle)", 11, False, RGBColor(0x9F, 0xB0, 0xBC))])

# ------------------------------------------------------------------ 2 Problem
s = slide("The problem", "Catch fraud without flooding analysts")
stat(s, 0.55, 1.7, "3.5%", "of payments are fraud: “always legitimate” is 96.5% accurate and useless")
stat(s, 4.75, 1.7, "ms", "to decide during authorization, with no human in the loop", AMBER)
stat(s, 8.95, 1.7, "5%", "of payments is a realistic share for analysts to review", GREEN)
card(s, 0.55, 3.9, 12.2, 1.5, "Our question", ["Can transaction history and behavioral context improve fraud detection on future payments, "
                                               "and what does it cost in false alerts and review workload?"], size=16)

# ------------------------------------------------------------------ 3 Journey
s = slide("What we did", "Four months, one pipeline")
steps = [("Sep", "Explore", "Join tables, time split, 4 EDA branches"), ("Oct", "Features", "537-column tree table, 515-column net table"),
         ("Oct–Nov", "Baselines & nets", "Logistic, XGBoost, LightGBM, MLP + embeddings"),
         ("Nov–Dec", "Final model", "Tuning, one holdout test, SHAP, error analysis"), ("Dec", "Prototype", "Streamlit demo, report, this deck")]
rect(s, 1.3, 3.0, 10.6, 0.06, RGBColor(0xD5, 0xDD, 0xE3))
for i, (m, t, d) in enumerate(steps):
    cx = 1.3 + i * 2.65
    rect(s, cx - 0.17, 2.86, 0.34, 0.34, LIME, MSO_SHAPE.OVAL); rect(s, cx - 0.07, 2.96, 0.14, 0.14, NAVY, MSO_SHAPE.OVAL)
    for yy, txt, size, bold, col in ((2.3, m, 15, True, BLUE), (3.35, t, 15, True, NAVY), (3.8, d, 12, False, BODY)):
        tb = text(s, cx - 1.2, yy, 2.4, 0.9, [(txt, size, bold, col)]); tb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text(s, 0.55, 5.4, 12.2, 0.8, [("Every step lives in a notebook: EDA → feature engineering → combined baselines (with neural nets) → final evaluation. "
                               "One shared evaluate() function scores every model on the same rows.", 15, False, BODY)])

# ------------------------------------------------------------------ 4 Data
s = slide("Data & setup", "Train on the past, judge on the future, test once")
stat(s, 0.55, 1.6, "590,540", "labeled card-not-present payments, 434 columns after joining identity data", w=4)
stat(s, 4.75, 1.6, "182", "days of data; time is an offset, no calendar dates", AMBER)
stat(s, 8.95, 1.6, "1×", "the holdout was scored exactly once, after everything was frozen", GREEN)
for x, w, col, label, tc in ((0.55, 9.75, BLUE, "Train: 472,432 payments (days 1–141)", WHITE), (10.35, 1.2, GREEN, "Valid.", WHITE),
                             (11.6, 1.2, LIME, "Holdout", NAVY)):
    r = rect(s, x, 3.75, w, 0.6, col); tf = r.text_frame; tf.text = label
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    for run in tf.paragraphs[0].runs:
        run.font.name, run.font.size, run.font.bold, run.font.color.rgb = FONT, Pt(13), True, tc
text(s, 0.55, 4.45, 12.2, 0.3, [("earlier payments → later payments                                                                       "
                                 "59,054 each · days 141–161 and 161–182", 10, False, MUTED)])
text(s, 0.55, 5.1, 12.2, 1.2, [("Validation chose everything: stopping points, settings, the model and the alert threshold. Fitted encoders and history "
                                "features use only earlier data; a shuffled-label test found no leakage (AP 0.033 vs 0.031 random).", 15, False, BODY)])

# ------------------------------------------------------------------ 5 EDA
s = slide("Exploratory analysis · training period only", "What the data told us")
pic(s, "fig_product.png", 0.45, 1.65, w=6.3)
table(s, 6.95, 1.7, 5.9, [["Finding", "What we saw"],
                          ["Product mix", "Product C is 11% fraud; low-rate product W is 73% of payments and holds the most fraud"],
                          ["Missingness", "414 of 434 columns have gaps, in 24 blocks whose presence changes fraud rates"],
                          ["No address", "11% of rows but 37% of fraud: we built a second account key"],
                          ["Accounts", "Fraud clusters by approximate account (card + address + start day)"]], [1.6, 4.3], size=12)

# ------------------------------------------------------------------ 6 Features
s = slide("Feature engineering", "107 engineered features, all known at payment time")
table(s, 0.55, 1.7, 7.1, [["Family", "Columns"],
                          ["Account history: counts, velocity (1 h–30 d), amount deviation, new device/email/address", "48"],
                          ["Missingness: block flags, counts, profile cluster", "29"],
                          ["Frequency encoding of cards, addresses, emails, devices", "14"],
                          ["Amount, time, email provider, device family", "13"],
                          ["Out-of-time target encoding (card2, email domains)", "3"]], [6.0, 1.1], size=12, align_right=(1,))
card(s, 8.1, 1.7, 4.7, 1.9, "Tree table · 537 columns", ["Raw + engineered; categories and gaps kept. LightGBM, XGBoost."])
card(s, 8.1, 3.9, 4.7, 1.9, "Neural-net table · 515 columns", ["Log-scaled, clipped, standardized, one-hot; reduced V set. Logistic regression, MLPs."])

# ------------------------------------------------------------------ 7 Metrics
s = slide("How we judge", "One ranking score, plus workload numbers")
table(s, 0.55, 1.7, 12.2, [["Metric", "Plain meaning", "Better"],
                           ["Average precision (AP)", "Main score: precision averaged over every catch rate. Random = the fraud rate (0.031 validation, 0.0375 holdout)", "higher"],
                           ["Fraud caught at a 5% review budget", "Share of fraud cases (and dollars) among the riskiest 5% of payments", "higher"],
                           ["Legitimate alerts per fraud (TFPR)", "Good customers flagged for each fraud caught, at a detection target", "lower"],
                           ["Recall at 1% false-positive rate", "Fraud caught if only 1% of good customers may be flagged", "higher"]],
      [3.4, 7.6, 1.2], size=13)
text(s, 0.55, 5.4, 12.2, 0.5, [("Differences are checked over 3 random seeds, or with a time-block bootstrap (95% interval must exclude 0).", 14, False, BODY)])

# ------------------------------------------------------------------ 8 Development
s = slide("Model development · validation", "From a straight line to tuned trees")
table(s, 0.55, 1.6, 12.2, [["Model (validation AP, mean of 3 seeds)", "AP", "What changed"],
                           ["Logistic regression", "0.427", "Two independent pipelines, same ceiling"],
                           ["Neural net, 256–128", "0.515", "Hidden layers learn feature combinations"],
                           ["   + category embeddings", "0.562", "Each card/address/email ID gets its own vector"],
                           ["   + fraud weighting (final net)", "0.564", "Within seed noise: no extra gain"],
                           ["XGBoost", "0.613", "Boosted trees"],
                           ["LightGBM, team settings", "0.638", "Leaf-wise trees, native categories"],
                           ["LightGBM, tuned (final)", "0.655", "Optuna: beat team settings on 3 of 3 seeds"]],
      [5.2, 1.1, 5.9], size=13, highlight=7, align_right=(1,))
text(s, 0.55, 5.9, 12.2, 0.5, [[("Blends never helped. ", 14, False, BODY), ("Frozen: ", 14, True, NAVY),
                                 ("tuned LightGBM, 537 features, alert threshold = riskiest 5% of validation.", 14, False, BODY)]])

# ------------------------------------------------------------------ 9 Holdout
s = slide("Final results · holdout, scored once", "On unseen later payments, the ranking holds")
pic(s, "fig_ap_val_holdout.png", 0.45, 1.6, w=6.6)
text(s, 0.55, 5.2, 6.4, 1.0, [("Tuned models drop from validation to holdout: validation chose their settings, and the holdout is later. "
                               "The holdout number is the honest one.", 11, False, MUTED)])
table(s, 7.5, 1.7, 5.3, [["Holdout", "AP", "ROC-AUC"], ["LightGBM (final)", "0.589", "0.918"], ["XGBoost", "0.568", "0.915"],
                         ["Neural net (3 seeds)", "0.518", "0.897"], ["Logistic regression", "0.472", "0.883"], ["Random", "0.038", "0.500"]],
      [2.9, 1.1, 1.3], size=13, highlight=1, align_right=(1, 2))
text(s, 7.5, 4.25, 5.3, 0.8, [("Tuning carried over: the team-settings LightGBM scores 0.576 on the same holdout.", 13, False, BODY)])

# ------------------------------------------------------------------ 10 Workload
s = slide("Final results · what the fraud team would feel", "Two thirds of fraud caught at the frozen threshold")
pic(s, "fig_capture.png", 0.45, 1.5, w=7.4)
stat(s, 8.4, 1.55, "65%", "of fraud cases caught (1,447 of 2,213)", w=4.3)
stat(s, 8.4, 3.05, "60%", "of fraud dollars caught", GREEN, w=4.3)
stat(s, 8.4, 4.4, "1.5", "legitimate alerts per fraud (40% precision)", AMBER, w=4.3)
text(s, 8.4, 5.9, 4.4, 0.6, [("Flags 6.1% of payments, about 170 alerts a day.", 13, False, BODY)])

# ------------------------------------------------------------------ 11 History
s = slide("Does temporal context help?", "Account history adds no measurable lift")
pic(s, "fig_history_ablation.png", 0.45, 1.55, w=6.9)
text(s, 7.7, 1.65, 5.1, 0.6, [("Same frozen LightGBM, three column sets, time-block bootstrap on the holdout:", 13, False, BODY)])
table(s, 7.7, 2.35, 5.1, [["Comparison", "ΔAP [95% CI]"], ["+ account history", "−0.000 [−0.007, 0.007]"],
                          ["+ other engineered", "+0.010 [0.002, 0.018]"]], [2.4, 2.7], size=12, align_right=(1,))
text(s, 7.7, 3.75, 5.1, 2.2, [[("Why? ", 13, True, NAVY), ("The anonymized C (counts) and D (time-delta) columns already summarize each card's past. "
                                "The model uses our history features (10% of SHAP), but as substitutes, not new information.", 13, False, BODY)]])

# ------------------------------------------------------------------ 12 Robustness
s = slide("Robustness", "Strong on known accounts, weak on new product-W ones")
table(s, 0.55, 1.6, 6.3, [["Holdout segment", "Fraud", "LGBM", "LogReg"], ["Product C", "14.7%", "0.75", "0.70"], ["Product R", "4.7%", "0.84", "0.72"],
                          ["Product W (77% of rows)", "2.0%", "0.35", "0.11"], ["Identity data missing", "2.0%", "0.36", "0.13"],
                          ["Account seen in training", "1.4%", "0.75", "0.09"], ["New account", "3.1%", "0.39", "0.34"]],
      [3.1, 1.0, 1.0, 1.2], size=12, align_right=(1, 2, 3))
text(s, 0.55, 4.35, 6.3, 0.4, [("AP within each segment; compare across a row, not down a column.", 10, False, MUTED)])
pic(s, "fig_weekly.png", 7.1, 1.55, w=5.8)
text(s, 7.2, 4.85, 5.6, 1.4, [[("No decay ", 13, True, NAVY), ("over the holdout weeks. Scores rank well but under-estimate the later fraud rate "
                                                             "(0.019 vs 0.038): use them as a ranking.", 13, False, BODY)]])

# ------------------------------------------------------------------ 13 Misses
s = slide("Error analysis", "Which frauds slip through?")
stat(s, 0.55, 1.6, "766", "frauds missed at the 5% threshold (35%), worth $135k of $341k", RED)
stat(s, 4.75, 1.6, "65%", "of misses are product W, with no identity data", AMBER)
stat(s, 8.95, 1.6, "30%", "of fraud is missed by both LightGBM and the neural net")
card(s, 0.55, 3.75, 5.9, 2.3, "The largest misses", ["All $1.3k–$3.1k, product W, no device data, first-time accounts, scored below 0.002. "
                                                     "The model sees little more than card, amount and anonymized fields."])
card(s, 6.85, 3.75, 5.9, 2.3, "So the next gain is information", ["Device and network signals, merchant or item data, shared-email or shared-device "
                                                                 "links across accounts; a separate model or threshold for product W."])

# ------------------------------------------------------------------ 14 SHAP
s = slide("Explainability", "Every score comes with its reasons (SHAP)")
pic(s, "fig_shap_family.png", 0.45, 1.55, w=6.3)
text(s, 0.55, 5.85, 6.2, 0.3, [("Share of total mean |SHAP| over 20,000 holdout payments.", 10, False, MUTED)])
text(s, 7.2, 1.7, 5.6, 4.5, [[("Top single features: ", 14, True, NAVY), ("C13 and C14 (linked counts), past fraud rate of card2, amount vs. the "
                                                                          "product's typical amount, how common the card group is.", 14, False, BODY)],
                             [("Per payment: ", 14, True, NAVY), ("TreeSHAP splits the score into exact per-feature pushes toward fraud or legitimate. "
                                                                  "The demo shows the top 8 in plain English.", 14, False, BODY)],
                             [("Caution: ", 14, True, NAVY), ("SHAP shows what the model uses, not what causes fraud, and most strong features "
                                                              "are anonymized by the provider.", 14, False, BODY)]])

# ------------------------------------------------------------------ 15 Demo
s = slide("Prototype", "Live demo: score, explain, set the budget")
pic(s, "app_score.png", 0.55, 1.55, w=5.95)
pic(s, "app_queue.png", 6.8, 1.55, w=5.95)
text(s, 0.55, 5.35, 5.95, 0.3, [("Live score, risk band and top SHAP reasons.", 11, False, MUTED)])
text(s, 6.8, 5.35, 5.95, 0.3, [("Alerts per day, fraud caught and precision at any budget.", 11, False, MUTED)])
text(s, 0.55, 5.9, 12.2, 0.5, [[("Streamlit app; the frozen model scores real holdout payments. Run: ", 13, False, BODY),
                                 ("streamlit run fraud-system/app/Home.py", 13, True, NAVY)]])

# ------------------------------------------------------------------ 16 Limits
s = slide("Limitations & deployment", "What to keep in mind")
text(s, 0.55, 1.7, 5.9, 0.4, [("Limitations", 16, True, NAVY)])
bullets(s, 0.55, 2.2, 5.9, 4, ["One 21-day holdout; validation numbers are optimistic",
                               "Labels mark later payments of a fraud account as fraud; seen-account scores benefit",
                               "Account keys are approximate; most features anonymized", "No demographic data, so fairness cannot be measured"])
text(s, 6.85, 1.7, 5.9, 0.4, [("To deploy for real", 16, True, NAVY)])
bullets(s, 6.85, 2.2, 5.9, 4, ["Compute account features from a streaming store in milliseconds",
                               "Recalibrate scores; monitor alert volume, precision and drift", "Retrain on analyst-confirmed labels",
                               "Set the threshold with the operations team's real capacity"])

# ------------------------------------------------------------------ 17 Takeaways
s = slide("Takeaways", "What we can say")
for x, big, col, head, body in ((0.55, "0.589", BLUE, "holdout AP, 15× random", "Tuned LightGBM beats XGBoost, a neural net with embeddings and logistic regression on unseen later payments."),
                                (4.75, "65%", GREEN, "of fraud at a 5% budget", "With 1.5 good-customer alerts per fraud and a threshold that carried over from validation."),
                                (8.95, "±0.000", AMBER, "from account history", "Raw C/D columns already hold it. Remaining misses need new information, not a new algorithm.")):
    rect(s, x, 1.7, 3.8, 3.3, PANEL); rect(s, x, 1.7, 3.8, 0.06, LIME)
    text(s, x + 0.2, 1.9, 3.4, 3.0, [(big, 34, True, col), (head, 15, True, NAVY), (body, 13, False, BODY)])
text(s, 0.55, 5.4, 12.2, 0.8, [("All seven success criteria are met: reproducible pipeline, strong baseline, deep-learning model, temporal-context evidence, "
                                "SHAP explanations, a working prototype and documented limits.", 14, False, BODY)])

# ------------------------------------------------------------------ 18 Thanks
s = navy_slide()
text(s, 0.8, 0.7, 9, 1.0, [("Thank you", 48, True, WHITE)])
text(s, 0.8, 1.65, 9, 0.5, [("Questions?", 22, False, LIME)])
text(s, 0.8, 3.0, 11.5, 0.4, [("TEAM BANKING 1B", 12, True, LIME)])
text(s, 0.8, 3.45, 11.5, 1.2, [("Kyaw Thi (Eric) Ha · Salamot Fakoya · Jean Cho · Jennifer Perez-Juarez", 20, False, WHITE),
                               ("Salvador Frias · Susie Marrero · Bianca Blevins", 20, False, WHITE)])
text(s, 0.8, 6.6, 11, 0.4, [("With thanks to Challenge Advisor Debasmita Das and AI Studio Coach Harshini Donepudi.", 12, False, RGBColor(0xAF, 0xBE, 0xC8))])

prs.save(OUT)
print(f"{N[0]} slides -> {OUT}")
