"""Editable PowerPoint version of the final presentation (mirrors Banking1B_Final_Presentation.tex; template order + coach feedback).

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


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


def person(s, cx, y, name, l2, l3, initials, photo=None, d=1.35):
    """Team member: photo cropped to a circle if the file exists, otherwise a navy circle with lime initials."""
    if photo and (FIG / photo).exists():
        from PIL import Image
        w, h = Image.open(FIG / photo).size
        p = s.shapes.add_picture(str(FIG / photo), Inches(cx - d / 2), Inches(y), Inches(d), Inches(d))
        if w > h:
            p.crop_left = p.crop_right = (1 - h / w) / 2
        elif h > w:
            p.crop_top, p.crop_bottom = 0.0, 1 - w / h
        p.auto_shape_type = MSO_SHAPE.OVAL
    else:
        o = rect(s, cx - d / 2, y, d, d, NAVY, MSO_SHAPE.OVAL)
        tf = o.text_frame; tf.text = initials; tf.paragraphs[0].alignment = PP_ALIGN.CENTER; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for r in tf.paragraphs[0].runs:
            r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(26), True, LIME
    ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2 - 0.04), Inches(y - 0.04), Inches(d + 0.08), Inches(d + 0.08))
    ring.fill.background(); ring.line.color.rgb = LIME; ring.line.width = Pt(3); ring.shadow.inherit = False
    tb = text(s, cx - 1.5, y + d + 0.12, 3.0, 0.9, [(name, 14, True, NAVY), (l2, 11, False, MUTED), (l3, 11, False, MUTED)])
    for p in tb.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER; p.space_after = Pt(0)


def section(title, sub):
    s = prs.slides.add_slide(BLANK); N[0] += 1
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    rect(s, 0, 7.0, 10.6, 0.05, LIME)
    text(s, 10.8, 6.92, 2.3, 0.25, [("BREAK THROUGH TECH", 9, True, WHITE)])
    text(s, 0.8, 2.3, 11.5, 0.4, [(sub, 13, True, LIME)])
    text(s, 0.8, 2.75, 11.5, 1.6, [(title, 44, True, WHITE)])
    return s


def numbered(s, x, y, w, items, gap=1.15, head=17, body=14):
    for i, (h, b) in enumerate(items):
        text(s, x, y + i * gap, 0.6, 0.6, [(str(i + 1), 28, True, RGBColor(0x8F, 0xB8, 0x1A))])
        text(s, x + 0.75, y + i * gap + 0.05, w - 0.75, gap, [(h, head, True, NAVY), (b, body, False, BODY)])


TEAM = ["Kyaw Thi (Eric) Ha", "Salamot Fakoya", "Jean Cho", "Jennifer Perez-Juarez", "Salvador Frias", "Susie Marrero", "Bianca Blevins"]

# ================================================================== INTRO
s = navy_slide()
rect(s, 0, 1.55, 0.18, 2.3, LIME)
text(s, 0.8, 0.6, 9.5, 0.4, [("BREAK THROUGH TECH AI STUDIO · BANKING 1B · FINAL PROJECT", 12, True, LIME)])
text(s, 0.8, 1.5, 10, 2.0, [("Online Payment", 52, True, WHITE), ("Fraud Detection", 52, True, WHITE)])
text(s, 0.8, 3.65, 10, 0.5, [("A fraud-risk score with reasons, tested on payments it had never seen", 20, False, RGBColor(0xCC, 0xD5, 0xDA))])
text(s, 0.8, 4.6, 11.5, 0.9, [("TEAM BANKING 1B", 10, True, LIME), (" · ".join(TEAM), 15, False, WHITE)])
text(s, 0.8, 6.6, 10, 0.3, [("December 2026 · IEEE-CIS Fraud Detection dataset (Vesta / Kaggle)", 11, False, RGBColor(0x9F, 0xB0, 0xBC))])

s = slide("Meet our team", "Seven students, one fraud model")
MEMBERS = [("Kyaw Thi (Eric) Ha", "UC Davis", "Computer Science", "EH", "team/eric_ha.jpg"),
           ("Salamot Fakoya", "[College]", "[Major]", "SF", None),
           ("Jean Cho", "CSU Long Beach", "Business Administration", "JC", "team/jean_cho.jpg"),
           ("Jennifer Perez-Juarez", "CUNY Brooklyn College", "Computer Science", "JP", None),
           ("Salvador Frias", "[College]", "[Major]", "SF", None),
           ("Susie Marrero", "CUNY City College", "Computer Science", "SM", None),
           ("Bianca Blevins", "Florida State University", "Computer Science", "BB", "team/bianca_blevins.jpg")]
for i, m in enumerate(MEMBERS):
    person(s, (1.95 + i * 3.15) if i < 4 else (3.5 + (i - 4) * 3.15), 1.55 if i < 4 else 4.15, *m)
notes(s, "Headshots: replace an initials circle with a photo (Insert image, then Crop to shape: oval). Fill in the [College] / [Major] gaps.")

s = slide("With thanks", "Our AI Studio Coach & Challenge Advisor")
person(s, 3.6, 1.6, "Harshini Donepudi", "AI Studio Coach", "Break Through Tech", "HD", d=1.6)
person(s, 8.6, 1.6, "Debasmita Das", "Challenge Advisor", "[Organization]", "DD", d=1.6)
card(s, 0.55, 4.75, 12.2, 1.45, "Thank you", ["To Break Through Tech and the AI Studio program, our coach and challenge advisor for their guidance every week, "
                                              "and to Vesta and Kaggle for making the IEEE-CIS data public."], size=14)
notes(s, "Rubric: thank the audience and supporters. Say it in your own words.")

s = slide("Roadmap", "Presentation agenda")
for i, (a, b, m) in enumerate([("Project overview", "Problem, goal, business impact, approach", "3 min"),
                               ("Data understanding & preparation", "Time split, what the data told us, features", "2.5 min"),
                               ("Modeling & evaluation", "Metrics, model comparison, errors, explanations", "6 min"),
                               ("Live demo", "banking1b.streamlit.app", "1 min"),
                               ("Final thoughts", "Key findings, next steps, what we learned", "2.5 min")]):
    y = 1.75 + i * 0.8
    rect(s, 0.55, y, 12.2, 0.04, LIME)
    text(s, 0.75, y + 0.25, 4.6, 0.4, [(a, 15, True, NAVY)])
    text(s, 5.5, y + 0.25, 5.6, 0.4, [(b, 14, False, BODY)])
    text(s, 11.2, y + 0.25, 1.4, 0.4, [(m, 15, True, BLUE)]).text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
rect(s, 0.55, 5.75, 12.2, 0.04, LIME)
text(s, 8.0, 5.9, 4.6, 0.3, [("about 15 minutes, then Q&A", 11, False, MUTED)]).text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT

# ================================================================== PROJECT OVERVIEW
section("AI Studio Project Overview", "SECTION 1")

s = prs.slides.add_slide(BLANK); N[0] += 1
for x in (0.55, 1.6):
    q = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(0.45), Inches(0.85), Inches(0.85))
    q.fill.solid(); q.fill.fore_color.rgb = LIME; q.line.fill.background()
    text(s, x + 0.05, 0.35, 0.8, 0.9, [("”", 66, True, NAVY)])
s.shapes.add_picture(str(BRAND / "btt_logo.png"), Inches(0.55), Inches(6.95), height=Inches(0.32))
text(s, 0.8, 1.9, 11.5, 2.0, [[("A model that calls every payment “legitimate” is ", 34, False, NAVY), ("96.5% accurate", 34, True, NAVY),
                               (", and catches ", 34, False, NAVY), ("zero", 34, True, NAVY), (" fraud.", 34, False, NAVY)]])
text(s, 0.8, 4.4, 11.5, 1.2, [("We built a fraud-risk score for online card payments that ranks the riskiest payments first, explains every score, "
                               "and was tested once on 59,054 later payments it had never seen.", 20, False, BODY)])
notes(s, "HOOK. Optional audience question first: 'Would you trust a fraud model that is 96.5% accurate?' Then reveal: "
         "that model just says 'legitimate' every time, because only 3.5% of payments are fraud. That is why we never use accuracy.")

s = slide("Project overview", "Our goal")
numbered(s, 0.55, 1.75, 12.2, [("Rank fraud above legitimate payments, on the future",
                                "Train on the past, choose on validation, score the final three weeks exactly once."),
                               ("Test whether temporal context helps",
                                "Does an account's history (velocity, new device or email, amount deviation) improve detection over single-payment features?"),
                               ("Make it usable by a fraud team",
                                "Put a price on every alert (false alarms, missed fraud, review workload) and explain each score.")], gap=1.5)

s = slide("Project overview", "Business impact")
stat(s, 0.55, 1.7, "65%", "of fraud cases caught while reviewing about 6% of payments")
stat(s, 4.75, 1.7, "$206k", "of $341k fraud dollars stopped in a three-week holdout", GREEN)
stat(s, 8.95, 1.7, "1.5", "good customers flagged per fraud caught, against about 26 for random review", AMBER)
card(s, 0.55, 3.95, 12.2, 1.75, "Why it matters", ["Every missed fraud is a loss and a chargeback; every false alarm is a good customer whose payment is delayed "
                                                   "or declined. A ranked, explained score lets analysts spend a fixed review budget where the risk is highest."], size=15)
notes(s, "Random review: only 3.75% of reviewed payments would be fraud, so about 26 good customers per fraud caught.")

s = slide("What we did", "Our approach: four months, one pipeline")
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

s = slide("What we used", "Resources we leveraged")
for x, h, b in ((0.55, "Data", "IEEE-CIS Fraud Detection (Vesta, via Kaggle): 590,540 labeled card-not-present payments, transaction + identity tables, 434 columns."),
                (4.75, "Modeling stack", "Python, pandas, scikit-learn, LightGBM, XGBoost, PyTorch (MLPs + embeddings), Optuna tuning, SHAP explanations."),
                (8.95, "Delivery & support", "Jupyter notebooks and GitHub, Streamlit Community Cloud for the demo, Kaggle discussion research, weekly coach and advisor check-ins.")):
    card(s, x, 1.8, 3.8, 3.0, h, [b], size=14)

# ================================================================== DATA
section("Data Understanding and Data Preparation", "SECTION 2")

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
text(s, 0.55, 4.45, 6, 0.3, [("earlier payments → later payments", 10, False, MUTED)])
text(s, 6.8, 4.45, 6, 0.3, [("59,054 each · days 141–161 and 161–182", 10, False, MUTED)]).text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
text(s, 0.55, 5.1, 12.2, 1.2, [("Validation chose everything: stopping points, settings, the model and the alert threshold. Fitted encoders and history "
                                "features use only earlier data; a shuffled-label test found no leakage (AP 0.033 vs 0.031 random).", 15, False, BODY)])

s = slide("Exploratory analysis · training period only", "What the data told us")
pic(s, "fig_product.png", 0.45, 1.65, w=6.3)
table(s, 6.95, 1.7, 5.9, [["Finding", "What we saw"],
                          ["Product mix", "Product C is 11% fraud; low-rate product W is 73% of payments and holds the most fraud"],
                          ["Missingness", "414 of 434 columns have gaps, in 24 blocks whose presence changes fraud rates"],
                          ["No address", "11% of rows but 37% of fraud: we built a second account key"],
                          ["Accounts", "Fraud clusters by approximate account (card + address + start day)"]], [1.6, 4.3], size=12)

s = slide("Feature engineering", "107 engineered features, all known at payment time")
table(s, 0.55, 1.7, 7.1, [["Family", "Columns"],
                          ["Account history: counts, velocity (1 h–30 d), amount deviation, new device/email/address", "48"],
                          ["Missingness: block flags, counts, profile cluster", "29"],
                          ["Frequency encoding of cards, addresses, emails, devices", "14"],
                          ["Amount, time, email provider, device family", "13"],
                          ["Out-of-time target encoding (card2, email domains)", "3"]], [6.0, 1.1], size=12, align_right=(1,))
card(s, 8.1, 1.7, 4.7, 1.9, "Tree table · 537 columns", ["Raw + engineered; categories and gaps kept. LightGBM, XGBoost."])
card(s, 8.1, 3.9, 4.7, 1.9, "Neural-net table · 515 columns", ["Log-scaled, clipped, standardized, one-hot; reduced V set. Logistic regression, MLPs."])

# ================================================================== MODELING
section("Modeling and Evaluation", "SECTION 3")

s = slide("How we judge", "Accuracy is useless here, so we use five lenses")
table(s, 0.55, 1.6, 12.2, [["Metric", "Plain meaning", "Better"],
                           ["Average precision (AP)", "Main score: how well fraud is ranked above legitimate payments. Random = the fraud rate (0.0375 on holdout)", "higher"],
                           ["ROC-AUC", "Chance a random fraud scores above a random legitimate payment (0.5 = coin flip)", "higher"],
                           ["F1, precision, recall", "At a fixed alert budget: share of alerts that are fraud (precision), share of fraud caught (recall), their balance (F1)", "higher"],
                           ["False-positive / false-negative rate", "Good customers flagged (FPR) and fraud let through (FNR)", "lower"],
                           ["Workload", "Fraud cases and dollars caught when analysts review the riskiest 5% of payments", "higher"]],
      [3.3, 7.7, 1.2], size=12)
text(s, 0.55, 6.15, 12.2, 0.4, [("Differences are checked over 3 seeds or a time-block bootstrap (95% interval must exclude 0).", 12, False, MUTED)])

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

s = slide("Final results · holdout, scored once", "Holdout scorecard: every metric agrees")
table(s, 0.55, 1.65, 12.2, [["Holdout", "AP", "ROC-AUC", "F1", "Precision", "Recall", "FPR", "FNR"],
                            ["LightGBM (final)", "0.589", "0.918", "0.527", "46.1%", "61.5%", "2.8%", "38.5%"],
                            ["XGBoost", "0.568", "0.915", "0.509", "44.5%", "59.4%", "2.9%", "40.6%"],
                            ["Neural net + embeddings", "0.518", "0.897", "0.488", "42.7%", "57.0%", "3.0%", "43.0%"],
                            ["Logistic regression", "0.472", "0.883", "0.439", "38.4%", "51.2%", "3.2%", "48.8%"],
                            ["Random ranking", "0.038", "0.500", "0.043", "3.8%", "5.0%", "5.0%", "95.0%"]],
      [3.4, 1.2, 1.35, 1.15, 1.35, 1.25, 1.1, 1.4], size=14, highlight=1, align_right=(1, 2, 3, 4, 5, 6, 7))
text(s, 0.55, 4.35, 12.2, 0.6, [("59,054 holdout payments, 2,213 fraud. F1, precision, recall, FPR and FNR at the same budget for every model: the riskiest 5% "
                                 "(2,953 payments) flagged. Neural-net AP is the 3-seed mean; its other columns are seed 1.", 11, False, MUTED)])
text(s, 0.55, 5.25, 12.2, 0.8, [("LightGBM fell from 0.655 on validation, which chose its settings; the later holdout is the honest number.", 15, False, BODY)])
notes(s, "Coach asked for more than AP. Same alert budget for all models makes F1/FPR/FNR comparable. "
         "FPR is low for every model because 96% of payments are legitimate; FNR is the share of fraud we let through.")

s = slide("Model comparison", "Why LightGBM won")
t = table(s, 0.55, 1.6, 12.2, [["Model", "Description", "Holdout", "Pros", "Cons"],
                               ["Logistic regression", "Linear model on the scaled 515-column table", "AP 0.472\nF1 0.44",
                                "Fast, stable, easy-to-read coefficients; a fair baseline", "No feature interactions; needs heavy preprocessing"],
                               ["Neural net + embeddings", "MLP 256–128 with a learned vector per card, address and email ID", "AP 0.518\nF1 0.49",
                                "Learns ID embeddings; the deep-learning path the challenge asked for", "Seed noise, more tuning, slower, harder to explain"],
                               ["XGBoost", "Gradient-boosted trees on the 537-column table", "AP 0.568\nF1 0.51",
                                "Strong out of the box; handles missing values", "Trails LightGBM on every metric; slower to train"],
                               ["LightGBM, tuned (final)", "Leaf-wise boosted trees, native categories, Optuna-tuned", "AP 0.589\nF1 0.53",
                                "Best on every metric; fast exact SHAP; keeps gaps as signal", "Largest validation-to-holdout drop; scores need recalibration"]],
          [2.3, 3.0, 1.4, 2.75, 2.75], size=12, highlight=4)
for j in (3, 4):
    c = t.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xD5, 0xDD, 0xE3)
    for r in c.text_frame.paragraphs[0].runs:
        r.font.color.rgb = NAVY

s = slide("Error analysis · final model at its frozen threshold", "Two thirds of fraud caught, 1.5 false alarms per catch")
pic(s, "fig_confusion.png", 0.45, 1.5, w=6.6)
text(s, 0.55, 6.25, 6.6, 0.5, [("59,054 holdout payments. Frozen threshold = riskiest 5% of validation; it flags 6.1% of holdout payments, about 170 alerts a day.",
                                10, False, MUTED)])
stat(s, 7.7, 1.55, "65%", "of fraud caught (recall); 60% of fraud dollars", w=4.9)
stat(s, 7.7, 3.0, "3.8%", "of good customers flagged (FPR); 40% of alerts are fraud", AMBER, w=4.9)
stat(s, 7.7, 4.45, "35%", "of fraud missed (FNR): 766 cases, $135k", RED, w=4.9)
text(s, 7.7, 5.9, 4.9, 0.4, [[("F1 = 0.50 ", 14, True, NAVY), ("at this threshold", 14, False, BODY)]])
notes(s, "Read the matrix clockwise: 54,684 legitimate payments pass; 2,157 false alarms; 1,447 frauds caught; 766 missed. "
         "The 5% budget is set on validation; on the later holdout it flags 6.1% because fraud rose.")

s = slide("Error analysis", "Which frauds slip through?")
stat(s, 0.55, 1.6, "766", "frauds missed at the frozen threshold (35%), worth $135k of $341k", RED)
stat(s, 4.75, 1.6, "65%", "of misses are product W, with no identity data", AMBER)
stat(s, 8.95, 1.6, "30%", "of fraud is missed by both LightGBM and the neural net")
card(s, 0.55, 3.75, 5.9, 2.3, "The largest misses", ["All $1.3k–$3.1k, product W, no device data, first-time accounts, scored below 0.002. "
                                                     "The model sees little more than card, amount and anonymized fields."])
card(s, 6.85, 3.75, 5.9, 2.3, "So the next gain is information", ["Device and network signals, merchant or item data, shared-email or shared-device "
                                                                 "links across accounts; a separate model or threshold for product W."])

s = slide("Robustness", "Strong on known accounts, weak on new product-W ones")
table(s, 0.55, 1.6, 6.3, [["Holdout segment", "Fraud", "LGBM", "LogReg"], ["Product C", "14.7%", "0.75", "0.70"], ["Product R", "4.7%", "0.84", "0.72"],
                          ["Product W (77% of rows)", "2.0%", "0.35", "0.11"], ["Identity data missing", "2.0%", "0.36", "0.13"],
                          ["Account seen in training", "1.4%", "0.75", "0.09"], ["New account", "3.1%", "0.39", "0.34"]],
      [3.1, 1.0, 1.0, 1.2], size=12, align_right=(1, 2, 3))
text(s, 0.55, 4.35, 6.3, 0.6, [("AP within each segment; compare across a row, not down a column. No decay over the holdout weeks.", 10, False, MUTED)])
rect(s, 7.2, 1.6, 5.6, 4.4, PANEL); rect(s, 7.2, 1.6, 5.6, 0.06, LIME)
text(s, 7.4, 1.8, 5.2, 0.4, [("Next steps for unseen and new accounts", 15, True, NAVY)])
bullets(s, 7.4, 2.35, 5.2, 3.5, ["Device, IP and network signals for payments with no identity data",
                                 "Links across accounts: shared email, device or address",
                                 "A separate model or alert threshold for product W",
                                 "Sequence models (RNN / Transformer) over an account's first payments"], size=13)

s = slide("Does temporal context help?", "Account history adds no measurable lift")
pic(s, "fig_history_ablation.png", 0.45, 1.55, w=6.9)
text(s, 7.7, 1.65, 5.1, 0.6, [("Same frozen LightGBM, refit without each feature group, time-block bootstrap on the holdout:", 13, False, BODY)])
table(s, 7.7, 2.4, 5.1, [["Comparison", "ΔAP [95% CI]"], ["+ history (48 cols)", "−0.0004 [−0.007, +0.007]"],
                         ["+ other engineered", "+0.010 [+0.002, +0.018]"]], [2.2, 2.9], size=12, align_right=(1,))
text(s, 7.7, 3.8, 5.1, 2.2, [[("Why? ", 13, True, NAVY), ("The anonymized C (counts) and D (time-delta) columns already summarize each card's past. "
                                "The model uses our history features (10% of SHAP), but as substitutes, not new information.", 13, False, BODY)]])
notes(s, "If asked what '≈0' means: removing all 48 account-history features changes holdout AP by −0.0004; the 95% interval "
         "(−0.007 to +0.007) includes zero, so there is no measurable lift. History still matters, but the raw C and D columns already carry it.")

s = slide("Explainability", "Every score comes with its reasons (SHAP)")
pic(s, "fig_shap_family.png", 0.45, 1.55, w=6.3)
text(s, 0.55, 5.85, 6.2, 0.3, [("Share of total mean |SHAP| over 20,000 holdout payments.", 10, False, MUTED)])
text(s, 7.2, 1.7, 5.6, 4.5, [[("Top single features: ", 14, True, NAVY), ("C13 and C14 (linked counts), past fraud rate of card2, amount vs. the "
                                                                          "product's typical amount, how common the card group is.", 14, False, BODY)],
                             [("Per payment: ", 14, True, NAVY), ("TreeSHAP splits the score into exact per-feature pushes toward fraud or legitimate. "
                                                                  "The demo shows the top 8 in plain English.", 14, False, BODY)],
                             [("Caution: ", 14, True, NAVY), ("SHAP shows what the model uses, not what causes fraud, and most strong features "
                                                              "are anonymized by the provider.", 14, False, BODY)]])

s = slide("Prototype · live demo, about 1 minute", "Live demo: score, explain, set the budget")
pic(s, "app_score.png", 0.55, 1.55, w=5.95)
pic(s, "app_queue.png", 6.8, 1.55, w=5.95)
text(s, 0.55, 5.35, 5.95, 0.3, [("1. Score a payment: risk band + top SHAP reasons.", 11, False, MUTED)])
text(s, 6.8, 5.35, 5.95, 0.3, [("2. Review queue: move the budget, see alerts per day.", 11, False, MUTED)])
text(s, 0.55, 5.9, 12.2, 0.5, [[("The frozen model scores real holdout payments. Live: ", 13, False, BODY),
                                 ("banking1b.streamlit.app", 13, True, BLUE), ("   (screenshots are the backup if the network fails)", 11, False, MUTED)]])
notes(s, "LIVE DEMO, about 1 minute. Open banking1b.streamlit.app in a tab before the talk (the free tier may need a wake-up).\n"
         "1) Score a transaction: pick a high-risk holdout payment, show the risk band and the top reasons.\n"
         "2) Review queue: drag the review budget from 5% to 10%; point at alerts per day, fraud caught and precision.\n"
         "3) Back to slides. If the app does not load, talk over these screenshots.")

s = slide("Takeaways", "Summary of insights & key findings")
for x, big, col, head, body in ((0.55, "0.589", BLUE, "holdout AP, 15.7× random", "Random ranking scores 0.0375. Tuned LightGBM leads on AP, ROC-AUC (0.918) and F1 (0.53)."),
                                (4.75, "65%", GREEN, "of fraud at a ~6% budget", "With 1.5 good-customer alerts per fraud and a threshold that carried over from validation."),
                                (8.95, "≈0", AMBER, "AP gained from account history", "Raw C/D columns already hold it. Remaining misses need new information, not a new algorithm.")):
    rect(s, x, 1.7, 3.8, 3.3, PANEL); rect(s, x, 1.7, 3.8, 0.06, LIME)
    text(s, x + 0.2, 1.9, 3.4, 3.0, [(big, 34, True, col), (head, 15, True, NAVY), (body, 13, False, BODY)])
text(s, 0.55, 5.4, 12.2, 0.8, [("All seven success criteria are met: reproducible pipeline, strong baseline, deep-learning model, temporal-context evidence, "
                                "SHAP explanations, a working prototype and documented limits.", 14, False, BODY)])
notes(s, "15.7× random = holdout AP 0.589 divided by the AP of a random ranking (0.0375, the holdout fraud rate). "
         "It is NOT k-fold or 15 samples: one time-forward holdout, scored once.")

# ================================================================== FINAL THOUGHTS
section("Final Thoughts", "SECTION 4")

s = slide("Looking ahead", "Limitations & potential next steps")
text(s, 0.55, 1.7, 5.9, 0.4, [("Limitations", 16, True, NAVY)])
bullets(s, 0.55, 2.2, 5.9, 4, ["One 21-day holdout; AP 0.589 is below the 0.7–0.8 often targeted",
                               "Labels mark later payments of a fraud account as fraud, so seen-account scores benefit",
                               "Account keys are approximate; most features are anonymized",
                               "No demographic data, so fairness cannot be measured"])
text(s, 6.85, 1.7, 5.9, 0.4, [("Next steps", 16, True, NAVY)])
bullets(s, 6.85, 2.2, 5.9, 4, ["Lift new-account and product-W detection with device, network and cross-account link features",
                               "Compute account features from a streaming store in milliseconds",
                               "Recalibrate scores; monitor alert volume, precision and drift; retrain on analyst labels",
                               "Set the threshold with the operations team's real capacity"])

s = slide("Reflection", "What we learned")
numbered(s, 0.55, 1.6, 12.2, [("Accuracy lies when fraud is rare.", "We learned to read AP, F1, false-alarm rates and analyst workload together."),
                              ("Honest evaluation takes discipline.", "A time-based split and a single holdout showed validation was 0.07 AP optimistic."),
                              ("More information beats more model.", "Blends, class weighting and history features added little; the misses need new signals."),
                              ("Seven people, one yardstick.", "A shared evaluate() function and merged notebooks let us compare everyone's models on the same rows.")],
         gap=1.2, head=16, body=14)
notes(s, "Personalize: each speaker can add one obstacle they overcame (e.g., memory limits on 590k x 434, leakage checks, merging two pipelines).")

s = navy_slide()
r = rect(s, 0.8, 0.75, 1.8, 0.4, LIME); text(s, 0.8, 0.8, 1.8, 0.35, [("THANK YOU!", 12, True, NAVY)]).text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text(s, 0.8, 1.4, 9, 1.0, [("Questions?", 48, True, WHITE)])
text(s, 0.8, 3.0, 11.5, 0.4, [("TEAM BANKING 1B", 12, True, LIME)])
text(s, 0.8, 3.45, 11.5, 1.2, [(" · ".join(TEAM[:4]), 20, False, WHITE), (" · ".join(TEAM[4:]), 20, False, WHITE)])
text(s, 0.8, 5.2, 11.5, 0.4, [[("Try it: ", 15, False, WHITE), ("banking1b.streamlit.app", 15, True, LIME)]])
text(s, 0.8, 6.6, 11.5, 0.4, [("With thanks to Break Through Tech, AI Studio Coach Harshini Donepudi and Challenge Advisor Debasmita Das.", 12, False,
                               RGBColor(0xAF, 0xBE, 0xC8))])

# Q&A backup slides (15.7x random, "~0 from history", is 0.589 good enough?) are in the PDF only.

# ================================================================== INTERNAL
s = prs.slides.add_slide(BLANK); N[0] += 1
r = rect(s, 0.55, 0.4, 3.0, 0.4, NAVY); text(s, 0.55, 0.46, 3.0, 0.3, [("TO DELETE · INTERNAL ONLY", 11, True, WHITE)]).text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text(s, 3.8, 0.36, 9, 0.5, [("Coach feedback & rubric tracker", 22, True, NAVY)])
table(s, 0.55, 1.0, 12.2, [["Coach feedback / rubric item", "Where / what we changed", "Status"],
                           ["Team intro: names, college, major, headshots in circles", "“Meet our team” (slide 2): details + photos from the team deck; initials elsewhere", "TEAM: 4 photos; Salamot & Salvador's college, major"],
                           ["Metrics beyond AP: F1, FPR / FNR, ROC-AUC", "“How we judge” + new “Holdout scorecard” (all 4 models, same 5% budget)", "Done"],
                           ["Next steps for unseen / new accounts", "Card on “Strong on known accounts” + “Limitations & next steps”", "Done"],
                           ["Error analysis: confusion matrix with FP / FN", "New confusion-matrix slide at the frozen threshold", "Done"],
                           ["Live demo of banking1b.streamlit.app, ~1 min", "Demo slide with numbered steps + speaker notes; 1 min in agenda", "Rehearse; open app first"],
                           ["AP 0.589 below the usual 0.7–0.8", "Left as is; in limitations; backup slide in the PDF only", "Done"],
                           ["“±0.000 from account history”", "Now “≈0 AP gained”; exact −0.0004 [−0.007, +0.007] on history slide; backup slide in the PDF only", "Done"],
                           ["“15× random”: k-fold?", "Not k-fold: holdout AP / random AP = 0.589 / 0.0375 = 15.7×; speaker notes + PDF backup slide", "Done"],
                           ["Rubric: hook at the start", "Quote slide “96.5% accurate, catches zero fraud”; ask the audience first", "Rehearse"],
                           ["Rubric: thank audience & supporters", "Coach & advisor slide + closing slide", "Done"],
                           ["Rubric: every member presents ≥1 technical slide", "7 presenters across technical slides 12–26; plan hand-offs", "TEAM: assign"],
                           ["Rubric: 15–20 min, natural delivery", "Agenda totals 15 min + Q&A", "Time a run-through"]],
      [4.2, 5.8, 2.2], size=10)
notes(s, "Delete this slide (and the appendix if unused) before presenting.")

prs.save(OUT)
print(f"{N[0]} slides -> {OUT}")
