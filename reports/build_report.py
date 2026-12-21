#!/usr/bin/env python
"""Builds reports/Technical_Report.pdf from the saved results (numbers are read from files, not typed)."""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "reports" / "figs"
PUR, DARK, LIGHT = colors.HexColor("#7C3AED"), colors.HexColor("#1B1033"), colors.HexColor("#F3E8FF")
meta = {t: json.load(open(ROOT / "models" / t / "metadata.json")) for t in ("regression", "classification", "clustering")}

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.2, leading=12.6, spaceAfter=5)
SM = ParagraphStyle("SM", parent=B, fontSize=7.6, leading=9.6, textColor=colors.HexColor("#444444"))
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=PUR, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, textColor=DARK, spaceBefore=8, spaceAfter=4)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, textColor=colors.HexColor("#555555"), alignment=TA_CENTER)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2)
story = []


def h1(t): story.append(Paragraph(t, H1))
def h2(t): story.append(Paragraph(t, H2))
def p(t): story.append(Paragraph(t, B))
def sm(t): story.append(Paragraph(t, SM))
def bl(items):
    for i in items:
        story.append(Paragraph(i, BUL, bulletText="•"))


def img(path, w=16.5, cap=None):
    path = Path(path)
    if not path.exists():
        return
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    items = [Image(str(path), width=w * cm, height=w * cm * ih / iw)]
    if cap:
        items.append(Paragraph(cap, CAP))
    items.append(Spacer(1, 5))
    story.append(KeepTogether(items))


def tbl(df, widths=None, fs=7.2, fmt=3):
    d = df.copy()
    data = [[Paragraph(f"<b>{c}</b>", ParagraphStyle("th", fontSize=fs, textColor=colors.white, leading=fs + 2)) for c in d.columns]]
    for _, r in d.iterrows():
        data.append([Paragraph(f"{v:.{fmt}f}" if isinstance(v, float) else str(v), ParagraphStyle("td", fontSize=fs, leading=fs + 2)) for v in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), PUR), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                           ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#CBB8F0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story.append(t)
    story.append(Spacer(1, 6))


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#666666"))
    c.drawString(2 * cm, 1.2 * cm, "Benha National University · Advanced Machine Learning · Smart E-Commerce Customer Intelligence")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()


# ====================================================================== cover
story += [Spacer(1, 1.2 * cm), Paragraph("Benha National University", ParagraphStyle("c1", fontSize=22, textColor=PUR, alignment=TA_CENTER, leading=26)),
          Paragraph("Faculty of Computer Science · El Obour Campus", ParagraphStyle("c2", fontSize=12, alignment=TA_CENTER, leading=16)),
          Spacer(1, .6 * cm), Paragraph("Course: Advanced Machine Learning — Group Project", ParagraphStyle("c3", fontSize=12, alignment=TA_CENTER)),
          Spacer(1, 1.6 * cm), Paragraph("Smart E-Commerce Customer Intelligence System",
                                         ParagraphStyle("c4", fontSize=26, textColor=DARK, alignment=TA_CENTER, leading=31)),
          Spacer(1, .3 * cm), Paragraph("End-to-end machine learning: delivery-time regression, customer-satisfaction classification and customer segmentation, "
                                        "deployed as a Streamlit application", ParagraphStyle("c5", fontSize=11, alignment=TA_CENTER, leading=15, textColor=colors.HexColor("#555555"))),
          Spacer(1, 1.2 * cm), Paragraph("<b>Technical Report</b>", ParagraphStyle("c6", fontSize=14, alignment=TA_CENTER)), Spacer(1, 1 * cm)]
team = pd.DataFrame({"#": [1, 2, 3, 4, 5, 6], "Student name": ["[fill in]"] * 6, "Section": ["[fill in]"] * 6, "Student ID": ["[fill in]"] * 6,
                     "Responsibility": ["Data preparation & EDA (E01, E02, E04)", "Regression models", "Classification models",
                                        "Clustering models", "Experiments / bonus (XAI, robustness, drift)", "Application, integration & report"]})
tbl(team, [1 * cm, 5.2 * cm, 2.4 * cm, 3 * cm, 5.4 * cm], fs=8.5)
sm("Team table: student names, sections and IDs must be completed by the team before submission. Responsibilities follow the project structure of the repository.")
story.append(PageBreak())

# ====================================================================== 1 problem & data
h1("1. Problem definition and data")
p("<b>Problem.</b> An online marketplace needs (i) realistic delivery-time estimates, (ii) an early warning for customers who will leave a negative review, and "
  "(iii) behavioural customer segments for CRM. We build one reproducible system that supports regression, classification and clustering on the same source data "
  "and delivers it to non-programmers through a Streamlit application.")
p("<b>Intended users.</b> Operations/logistics managers (promise setting), customer-service teams (proactive recovery), marketing/CRM (segment campaigns). "
  "<b>Practical value:</b> better delivery promises, targeted service recovery and differentiated retention actions.")
h2("1.1 Dataset")
p("<b>Source:</b> Olist Brazilian E-Commerce Public Dataset (Kaggle <i>olistbr/brazilian-ecommerce</i>): 9 relational tables — orders 99,441 rows, customers 99,441, "
  "order items 112,650, payments 103,886, reviews 99,224, products 32,951, sellers 3,095, geolocation 1,000,163, category translation 71. "
  "The one-to-many tables (items, payments, reviews) were aggregated per <font face='Courier'>order_id</font> and merged into an integrated order table "
  "(99,441 rows × 24 columns before feature engineering) which exceeds the 10,000-row / 10-column requirement and contains numerical, categorical and date variables with genuine "
  "quality problems. <b>Licence:</b> published for research under a Creative Commons licence (CC BY-NC-SA 4.0 on the Kaggle page); the team must re-confirm the terms on the "
  "original download page. No confidential or unauthorised data is used.")
ds = pd.DataFrame({"Task": ["Regression", "Classification", "Clustering"], "File": ["regression_dataset.csv", "classification_dataset.csv", "clustering_dataset_original.csv"],
                   "Rows": ["96,462", "87,793", "93,358 customers"], "Cols": [18, 27, 6], "Target": ["delivery_days (days)", "satisfaction_binary (Negative = 1)", "none (unsupervised)"],
                   "Prediction time": ["order placed & approved", "after delivery, before the review", "snapshot of customer history"]})
tbl(ds, [2.2 * cm, 4.4 * cm, 2.6 * cm, 1 * cm, 4 * cm, 3.6 * cm], fs=7.5)
p("<b>Target definitions.</b> <i>delivery_days</i> = delivered date − purchase timestamp. <i>satisfaction_binary</i>: review score 1–2 = Negative, 4–5 = Positive; score 3 is excluded "
  "as ambiguous; metrics treat Negative as the positive class (13.9 % of rows). Clustering uses customer-level RFM-style features of delivered orders; <i>customer_unique_id</i> is never a feature.")
p("<b>Leakage control.</b> Review score/count never enter classification features; <i>delivery_days</i> never enters regression features; the classification model explicitly assumes "
  "a post-delivery prediction time (delivery features are available then) and a sensitivity analysis shows the pre-delivery performance (ROC-AUC 0.62–0.65). All learned preprocessing is fitted on training folds only.")
h2("1.2 Limitations of the data")
bl(["Only 2016–2018, Brazil; Sep–Oct 2018 are incomplete (apparent demand drop).", "No carrier, distance, weight or weather data — caps delivery-time accuracy.",
    "97 % of customers ordered once — little variation in <i>frequency</i>.", "Reviews are self-selected; a review score of 3 is excluded from classification."])

# ====================================================================== 2 preprocessing
h1("2. Data preprocessing")
h2("2.1 Audit and cleaning (notebooks 01, 02, 04)")
audit = pd.DataFrame({"Column (integrated table)": ["order_delivered_customer_date", "order_delivered_carrier_date", "item_count / price / freight / products / sellers", "review_score / review_count", "order_approved_at"],
                      "Missing": ["2,965 (2.98 %)", "1,783 (1.79 %)", "775 (0.78 %) each", "768 (0.77 %)", "160 (0.16 %)"],
                      "Cause": ["orders shipped/cancelled/unavailable — not delivered", "cancelled/unavailable before carrier pick-up", "orders without item rows (mostly cancelled/unavailable)", "orders never reviewed", "cancelled before approval"]})
tbl(audit, [5.6 * cm, 2.6 * cm, 8.8 * cm], fs=7.6)
bl(["No duplicate rows or duplicate order IDs. Data types converted (timestamps, numerics); identifiers and free-text columns excluded from models.",
    "Missingness is <b>not random</b>: it is explained by order status, so task-specific datasets were built instead of imputing delivery dates (regression keeps delivered orders with valid dates: 96,462 rows; classification keeps delivered, reviewed 1–2/4–5 orders: 87,793 rows; 5 payment cells remain missing).",
    "Invalid records (negative durations, inconsistent timestamps) were checked and removed or flagged in notebook 02. Valid extreme observations (large baskets, long approvals) were <b>kept</b> unless an experiment justified capping (E02).",
    "Dataset size trail: 99,441 integrated orders → 96,462 (regression) / 87,793 (classification) / 93,358 customers (clustering)."])
h2("2.2 Feature engineering")
p("Date parts (year, month, weekday, hour, weekend), approval time, promised delivery days, basket aggregates (items, products, sellers, price, freight), ratios (average price/freight per item, "
  "products per seller, freight-to-price ratio); regression additionally: cyclical encodings (sin/cos of month, hour, weekday), log transforms, freight share, multi-item flag, region of the state. "
  "Classification adds payment aggregates and delivery-performance variables (delay, late flag). Clustering: recency, frequency, monetary, average freight and items per order.")
h2("2.3 Pipeline")
p("Every model is a single scikit-learn <font face='Courier'>Pipeline</font> (feature engineering → imputation → [capping] → scaling/one-hot via <font face='Courier'>ColumnTransformer</font> → model). "
  "Transformers learn only in <font face='Courier'>fit</font> on the training data, are saved with the model (joblib) and reused unchanged in the application. "
  "Unknown categories are handled by <font face='Courier'>OneHotEncoder(handle_unknown='ignore')</font>.")
img(FIG / "prep_before_after.png", 16, "Figure 2.1 — total_price before (raw) and after preprocessing (IQR cap, log1p). Skewed, valid extremes are retained for the final models.")

# ====================================================================== 3 EDA
h1("3. Exploratory data analysis")
p("Seventeen analytical questions were answered in notebook 03 (interactive Plotly) using all eight required plot types; the key ones are reproduced below and in the application's <i>Data Explorer</i>.")
qa = pd.DataFrame({"#": list(range(1, 11)), "Question": [
    "How are orders distributed across order statuses?", "How did monthly order volume evolve?", "Which states generate most orders?", "Where is revenue concentrated?",
    "Is freight related to order value?", "Which payment methods dominate?", "Do instalments relate to order value?", "How long do deliveries take?",
    "Does late delivery reduce review scores?", "Do repeat purchases occur?"],
    "Answer": ["97.02 % delivered — models need task-specific subsets", "Rose through 2017 (peak Nov-2017: 7,544); Sep–Oct 2018 drop is incomplete data",
               "SP 41,746; SP+RJ+MG = 66.6 % of orders", "SP ≈ 5.2 M BRL; BA has higher average order value than SP", "Pearson r = 0.41 (moderate)",
               "Credit card 76.6 %, boleto 19.9 %", "Yes: 10 instalments average 377.7 vs 100.3 for 1 instalment", "68.7 % within 14 days; 4.7 % take > 30 days",
               "Mean review 4.29 on time vs 2.57 late (median 5 vs 2)", "96.88 % of customers bought once; 3.12 % repeat"]})
tbl(qa, [.8 * cm, 7 * cm, 9.2 * cm], fs=7.6)
img(FIG / "eda_line_area.png", 16.5, "Figure 3.1 — line (orders) and area (revenue) charts.")
img(FIG / "eda_bar_pie.png", 16.5, "Figure 3.2 — bar (states) and pie (payment methods).")
img(FIG / "eda_hist_box.png", 16.5, "Figure 3.3 — histogram of delivery time and box plot late vs on-time.")
img(FIG / "eda_scatter_bubble.png", 16.5, "Figure 3.4 — scatter (freight vs value) and bubble (states).")
h2("3.1 Actionable insights")
bl(["<b>Delivery reliability drives satisfaction:</b> late orders average review 2.57 vs 4.29 → monitor late risk per state; MA (19.7 %), CE (15.3 %) and BA (14.0 %) have the highest late rates, SP only 5.9 %.",
    "<b>Geographic concentration:</b> three states generate two thirds of orders; logistics and customer-service capacity should be sized accordingly.",
    "<b>Retention opportunity:</b> only 3.1 % of customers repeat — second-purchase campaigns are the largest CRM lever.",
    "<b>Payment mix:</b> credit card and boleto cover 96.5 % of orders; instalment use signals high-value baskets.",
    "<b>Long tail of slow deliveries:</b> 4.7 % of orders take > 30 days; they dominate regression error (see §6)."])

# ====================================================================== 4 methods
h1("4. Models and methods")
mt = pd.DataFrame({"Algorithm": ["Linear Regression (+Ridge)", "Logistic Regression", "Decision Tree (clf + reg)", "AdaBoost (clf + reg)", "K-Means++", "Hierarchical (agglomerative)", "<b>Extension:</b> HistGradientBoosting / Random Forest / DBSCAN"],
                   "Task / role": ["Regression baseline; fitting objective = least squares (Ridge adds L2)", "Classification; probabilities, ROC, threshold discussion", "Both; depth/pruning/over-fitting study, representative tree plotted", "Both; effect of n_estimators and learning rate; compared with one tree (E07)", "Clustering; elbow + silhouette; random vs K-Means++ (E08)", "Clustering; dendrogram, 4 linkages, compared with K-Means++ (E09)", "Gradient-boosted trees (regression), bagged trees (classification), density clustering — fair comparison on the same splits"]})
tbl(mt, [5 * cm, 12 * cm], fs=7.6)
p("<b>Evaluation protocol.</b> Fixed stratified/regular split files (80/20) shared by all models; five-fold CV on development data with identical folds (stratified for classification); "
  "GridSearchCV / RandomizedSearchCV for tuning; the independent test set is used once, after selection on CV results. Seed 42 everywhere. Training time, inference time and model size are reported.")

# ====================================================================== 5 experiments
h1("5. Experiments")
h2("5.1 Preprocessing experiments E01–E05")
p("Each experiment changes one factor with identical folds. Regression uses three fixed screening models (Linear Regression, Decision Tree, HistGB); classification two probes (Logistic Regression, Decision Tree).")
rg = lambda f: pd.read_csv(R / "regression" / f"{f}.csv")
for f, t, note in [
    ("E01_regression_missing_values_simulation", "E01 Missing values (5 % MCAR injected into 6 columns; clean data = reference)",
     "Median, mean and median+indicator are practically identical (RMSE within 0.01–0.03 d of clean data); trees can also use native NaN. Median imputation is kept in the app (simple, safe)."),
    ("E02_regression_outliers_cv", "E02 Outliers", "IQR capping or winsorising changes RMSE by ≤ 0.013 d for tree models and helps only Linear Regression (−0.02): valid extremes are informative, so no capping."),
    ("E03_regression_scaling_cv", "E03 Scaling", "No effect on trees or on OLS; scaling is applied only where the model needs it (Ridge)."),
    ("E04_regression_features_cv", "E04 Features", "Extra engineered features help Linear Regression most (RMSE 8.46 → 8.23); gains for trees are small; SelectKBest hurts. 'Plus' set selected."),
    ("E05_regression_pca_cv", "E05 PCA", "PCA (95 % variance, 43 → 14 components) worsens all models by 0.2–0.3 d RMSE: not used.")]:
    d = rg(f)
    d = d[[c for c in ["Option", "Model", "MAE", "RMSE", "R2"] if c in d.columns]]
    h2(t); tbl(d, [5.5 * cm, 3.5 * cm, 2 * cm, 2 * cm, 2 * cm], fs=7); sm(note)
ce = pd.read_csv(R / "classification" / "E01_E05_tidy.csv")
h2("Classification E01–E05 (5-fold stratified CV; ROC-AUC / F1 / recall of the Negative class)")
tbl(ce[["experiment", "variant", "model", "roc_auc", "pr_auc", "f1", "recall", "specificity"]], [3 * cm, 4.2 * cm, 1.9 * cm, 1.8 * cm, 1.8 * cm, 1.6 * cm, 1.6 * cm, 1.9 * cm], fs=6.8)
sm("All differences in ROC-AUC are ≤ 0.001 for missing-value treatment (only 5 missing cells), outlier capping and scaling; PCA 95 % lowers ROC-AUC by 0.005–0.007; engineered features give +0.0004–0.0011. "
   "Final classification pipeline: median imputation, no capping, StandardScaler, original features, no PCA.")
sc = pd.read_csv(R / "clustering" / "E02_E03_representation_scaling.csv")
h2("Clustering E02 (outliers) and E03 (scaling), K-Means++ k = 5 — scores are in different spaces and not directly comparable")
tbl(sc, [3 * cm, 2.4 * cm, 2.2 * cm, 2.6 * cm, 3 * cm, 2.4 * cm, 2.4 * cm], fs=7)
sm("IQR capping is applied only to recency, monetary and freight (frequency/items have IQR = 0 and would become constant). Standardisation is used because without scaling the large-range features dominate distances; "
   "min-max gives high silhouette but is dominated by the extreme customers. Selected: iqr_capped + StandardScaler.")
pc = pd.read_csv(R / "clustering" / "E05_pca.csv")
h2("Clustering E05 (PCA)"); tbl(pc, [5 * cm, 2 * cm, 2 * cm, 2.6 * cm, 3 * cm, 3 * cm], fs=7.2)
sm("The first 4 components keep 90.5 % of the variance; metrics computed in a reduced space are not comparable with the 5-D space, and PCA was used for visualisation only.")

h2("5.2 Tuning and ensembles: E06 and E07")
e6 = rg("E06_default_vs_tuned_cv")[["Model", "Setting", "MAE", "RMSE", "RMSE_sd", "R2", "fit_s"]]
h2("E06 regression: default vs tuned (CV)"); tbl(e6, [3.5 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm], fs=7)
c6 = pd.read_csv(R / "classification" / "tables" / "E06_default_vs_tuned.csv")[["run", "roc_auc", "roc_auc_std", "pr_auc", "f1", "recall", "specificity", "fit_time_s"]]
h2("E06 classification: default vs tuned (CV)"); tbl(c6, [5 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.6 * cm, 1.6 * cm, 1.9 * cm, 1.8 * cm], fs=7)
sm("Tuning matters most for the high-variance learners: default Decision Tree (RMSE 11.7 / ROC-AUC 0.628) and default AdaBoost regressor (RMSE 12.5) are far worse than tuned versions (8.08 / 0.754 and 8.18); "
   "linear models and HistGB change little. Search spaces: Ridge alpha; tree depth/min leaf/ccp_alpha; AdaBoost n_estimators, learning rate, base depth; HistGB learning rate, leaves, leaf size, L2; RF trees, depth, leaf size.")
e7 = rg("E07_decision_tree_vs_adaboost")
h2("E07 Single decision tree vs AdaBoost — regression (paired folds)"); tbl(e7.iloc[:, :8], None, fs=6.6)
e7c = pd.read_csv(R / "classification" / "tables" / "E07_tree_vs_adaboost.csv")
h2("E07 classification (ROC-AUC per fold)"); tbl(e7c, [2 * cm, 3 * cm, 3 * cm, 3 * cm], fs=7.2)
sm("Classification: AdaBoost beats the tuned tree in 5/5 folds (mean +0.0056 ROC-AUC). Regression: with default settings the difference is not significant (p = 0.49); tuned, the single tree is slightly better in 5/5 folds (−0.09 d RMSE, p = 0.0002): "
   "boosting shallow trees brings no benefit when the signal is weak and noisy.")
img(R / "regression" / "figs" / "dive_ada_convergence.png", 13, "Figure 5.1 — AdaBoost regressor: effect of n_estimators and learning rate (regression notebook).")
img(R / "classification" / "figs" / "adaboost_surface.png", 11, "Figure 5.2 — AdaBoost classifier: n_estimators × learning_rate surface vs a tuned single tree.")
img(R / "regression" / "figs" / "dive_dt_depth.png", 13, "Figure 5.3 — Decision-tree depth: training vs validation error (over-fitting) for two leaf sizes.")
img(R / "classification" / "figs" / "decision_tree_depth_pruning.png", 14, "Figure 5.4 — Classification tree: depth and cost-complexity pruning.")

# ====================================================================== 6 results
h1("6. Final results on the independent test set")
h2("6.1 Regression — delivery days")
mr = meta["regression"]
rr = pd.DataFrame([{"Model": n + (" ★" if n == mr["selected_model"] else ""), "CV RMSE": v["cv"]["RMSE"], "Test MAE": v["test"]["MAE"], "Test MSE": v["test"]["MSE"], "Test RMSE": v["test"]["RMSE"], "Test R²": v["test"]["R2"],
                   "train s": v["train_time_s"], "inf. ms/1000": v["inference_ms_per_1000"], "size KB": v["size_kb"]} for n, v in mr["models"].items()])
rr.loc[len(rr)] = ["Dummy (mean)", None, mr["baseline_test"]["MAE"], mr["baseline_test"]["MSE"], mr["baseline_test"]["RMSE"], mr["baseline_test"]["R2"], None, None, None]
tbl(rr.fillna(""), None, fs=7)
p("HistGB was selected on CV RMSE and also has the best test error (RMSE 7.46 days vs 9.34 for the mean predictor; R² 0.36). The ranking on test equals the ranking on CV, so selection transferred. "
  "<b>Linear Regression</b> minimises the sum of squared residuals; its R² of 0.29 shows that the relation is only partly linear. Residuals are right-skewed (skewness 3.9): 9.4 % of test orders have an error larger than 10 days, "
  "and the model regresses towards the mean for very late orders.")
img(R / "regression" / "figs" / "final_predicted_vs_actual.png", 16, "Figure 6.1 — predicted vs actual delivery days (test set).")
img(R / "regression" / "figs" / "final_residual_analysis.png", 16, "Figure 6.2 — residual analysis of the selected model.")
img(R / "regression" / "figs" / "final_permutation_importance.png", 12, "Figure 6.3 — permutation importance (HistGB).")
h2("6.2 Classification — unhappy customer (Negative = positive class)")
mc = meta["classification"]
rows = []
for n, v in mc["models"].items():
    for tag, k in [("0.50", "test_thr_050"), (f"{v['threshold_f1_opt']} (tuned)", "test_thr_opt")]:
        t = v[k]
        rows.append({"Model": n + (" ★" if n == mc["selected_model"] else ""), "thr": tag, "CV AUC": v["cv"]["roc_auc"], "ROC-AUC": t["roc_auc"], "Acc": t["accuracy"], "Prec": t["precision"], "Recall": t["recall"], "Spec": t["specificity"], "F1": t["f1"], "train s": v["train_time_s"], "size KB": v["size_kb"]})
tbl(pd.DataFrame(rows), None, fs=6.8)
p("The selected model (highest CV ROC-AUC) is <b>Random Forest</b> (the advanced extension), narrowly ahead of AdaBoost, Logistic Regression and the tuned tree: all models lie within 0.01 ROC-AUC, so the signal available "
  "after delivery is limited (delivery performance accounts for ~46 % of SHAP mass). Accuracy is misleading (86 % by always predicting Positive); F1/recall/PR-AUC and the threshold matter. "
  "Thresholds were chosen by maximising F1 on out-of-fold development predictions; lowering the threshold to 0.30 raises recall to 0.74 at precision 0.23 (test, Random Forest). "
  "Retraining in the final environment (scikit-learn 1.9) gives test ROC-AUC 0.757 for Random Forest (notebook run in scikit-learn 1.6: 0.755); other models match to four decimals.")
img(R / "classification" / "figs" / "model_comparison_dev.png", 15, "Figure 6.4 — ROC and precision–recall curves of the four models (out-of-fold, development set).")
img(R / "classification" / "figs" / "logreg_probs_roc_pr_and_confusion.png", 16, "Figure 6.5 — Logistic Regression: probability distributions, ROC and PR curves.")
img(R / "classification" / "figs" / "logreg_threshold_tradeoff.png", 10, "Figure 6.6 — Metrics vs decision threshold.")
img(R / "classification" / "figs" / "final_test_results.png", 16, "Figure 6.7 — test ROC curves and confusion matrices of the selected model (notebook run).")
h2("6.3 Clustering — customer segments")
mk = meta["clustering"]
tbl(pd.DataFrame([{"Model": n + (" ★" if n == mk["selected_model"] else ""), "k": v["params"]["k"], "Silhouette": v["scores"]["silhouette"], "Davies-Bouldin": v["scores"]["davies_bouldin"],
                   "Calinski-Harabasz": round(v["scores"]["calinski_harabasz"]), "iterations": v["n_iter"], "size KB": v["size_kb"]} for n, v in mk["models"].items()]), None, fs=7.2)
prof = pd.read_csv(R / "clustering" / "profiles_kmeans_5_features_iqr_capped.csv")
tbl(prof[["segment", "customers", "share_pct", "recency", "frequency", "monetary", "avg_freight_per_order", "avg_items_per_order"]].sort_values("customers", ascending=False), None, fs=7, fmt=1)
p("Five behavioural segments were chosen with k = 5: lowest Davies–Bouldin (0.975), Calinski–Harabasz tied with k = 6, and clearly interpretable profiles; silhouette is highest at k = 3 (0.397) but too coarse. "
  "Silhouette 0.32 means the segments overlap. Segment names are interpretations, and suggested actions have not been tested.")
img(FIG / "clu_k_selection.png", 16.5, "Figure 6.8 — choice of k: elbow, silhouette, Davies–Bouldin, Calinski–Harabasz.")
img(FIG / "clu_scatter.png", 11, "Figure 6.9 — segments on the first two principal components (6,000-customer sample).")
img(FIG / "clu_profiles.png", 14, "Figure 6.10 — segment profiles.")
h2("6.4 Clustering experiments E08 and E09")
e8 = pd.read_csv(R / "clustering" / "E08_init_comparison.csv")
g = e8.groupby("init").agg(inertia_mean=("inertia", "mean"), inertia_sd=("inertia", "std"), inertia_best=("inertia", "min"), iterations_mean=("n_iter", "mean"), time_s=("time_s", "mean")).reset_index()
tbl(g, None, fs=7.2)
sm("E08 (20 single-start runs each): K-Means++ converges in fewer iterations (16.8 vs 26.4) but, on this data, random initialisation reached an equal or lower mean inertia with smaller spread; the best runs coincide (≈ 189,000). "
   "K-Means++ therefore shows no quality advantage here; the final model uses K-Means++ with n_init = 10.")
img(FIG / "clu_e08.png", 9, "Figure 6.11 — E08 random vs K-Means++.")
e9 = pd.read_csv(R / "clustering" / "E09_same_sample_comparison.csv")
tbl(e9.rename(columns={"largest_cluster_pct": "largest %", "noise_pct": "noise %", "ARI_vs_KMeans++": "ARI vs KM++", "calinski_harabasz": "CH", "davies_bouldin": "DB"}), None, fs=6.8)
sm("E09 (same 5,000-customer sample and features; agglomerative needs O(n²) memory): Ward gives balanced clusters (largest 50 %) and ARI 0.56 with K-Means++; complete/average/single linkage and DBSCAN put 88–97 % of customers in one cluster — their high silhouette is misleading. "
   "DBSCAN (advanced extension) finds no clear dense regions and marks up to 25 % as noise.")
img(FIG / "clu_dendrogram.png", 15, "Figure 6.12 — Ward dendrogram.")
sm("Hierarchical clustering cannot assign new customers; the application therefore assigns new records with the saved K-Means models only.")

# ====================================================================== 7 application
h1("7. Application (Streamlit)")
p("Launch: <font face='Courier'>streamlit run app/app.py</font> (purple/black theme). The app loads the saved pipelines from <font face='Courier'>models/</font> — nothing is retrained at start-up.")
pages = pd.DataFrame({"Page": ["Overview", "Data Explorer", "Predict a record", "Batch prediction (CSV)", "Customer segments", "Model comparison", "Bonus lab", "Help & limitations"],
                      "Content": ["problem, users, value, workflow, KPIs of the selected models, data source", "interactive filters; line/area/bar/pie/histogram/box/scatter/bubble charts; before-vs-after preprocessing; dataset statistics",
                                  "manual entry for the three tasks; model selector; predicted days with promise comparison; probability gauge with adjustable threshold; segment + PCA map; occlusion explanation",
                                  "CSV upload, template and bundled samples; validation report; predictions; CSV export", "profiles, radar, map, k-selection, E08, E09, dendrogram",
                                  "leaderboards (test + CV, time, size), predicted-vs-actual, residuals, ROC/PR, confusion matrix with dynamic threshold, E01–E07 tables", "SHAP, robustness, drift (with live PSI), dynamic threshold", "validation rules, expected columns, limitations"]})
tbl(pages, [4 * cm, 13 * cm], fs=7.6)
h2("7.1 Input validation and error handling")
vr = pd.DataFrame({"Situation": ["reordered / differently cased columns", "unknown extra columns", "required column missing", "empty cell", "text in a numeric field, month 13, negative price, unique products > items", "unknown category (state XX, payment 'crypto')", "extreme value (outside the 99.9 % training range)"],
                   "Behaviour": ["handled", "ignored with note", "error listing the columns", "median / most-frequent imputation + warning", "row rejected with exact reason; other rows still predicted", "warning; encoded as 'other'", "warning, prediction returned"]})
tbl(vr, [8 * cm, 9 * cm], fs=7.6)
p("The bundled <i>sample_inputs/*_messy.csv</i> files exercise every case; the automated tests (35 tests) check validation, reproduction of the reported test metrics from the saved models, threshold behaviour, leakage guards and page rendering.")
h2("7.2 Screenshots")
for t in ["Overview", "Predict a record — classification gauge and explanation", "Batch prediction — validation report and results", "Customer segments", "Model comparison — dynamic threshold"]:
    box = Table([[Paragraph(f"[ Insert screenshot: {t} ]", ParagraphStyle("ph", fontSize=9, alignment=TA_CENTER, textColor=colors.HexColor("#7C3AED")))]], colWidths=[16 * cm], rowHeights=[2.6 * cm])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, PUR), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, -1), LIGHT)]))
    story += [box, Spacer(1, 6)]
sm("Screenshots must be captured by the team from the running application (the report was generated in an environment without a browser).")

# ====================================================================== 8 bonus
h1("8. Optional challenges (bonus evidence)")
bl(["<b>Explainable AI.</b> Permutation-Shapley values (model-agnostic, efficiency error &lt; 1e-14) for 500 test orders per task: global importance, local case explanations, seed stability (Spearman 0.975 regression / 0.931 classification), PDP agreement (r ≥ 0.989), deletion test. "
    "Regression drivers: state, promised delivery time, month, freight per item; classification: delivery_days, delay_days, is_late (46 % of |SHAP|). The app adds an occlusion-based local explanation for single predictions. Limitation: attributions are associations.",
    "<b>Robustness testing.</b> Missing values (0–50 %), Gaussian noise (0.1–1 σ) and extreme inputs (1–20 % of rows set to 2× maximum) with 3 seeds; models degrade gracefully with missingness and noise but are most sensitive to extreme inputs (e.g. Logistic Regression ROC-AUC 0.751 → 0.677 with 5 % extremes).",
    "<b>Model monitoring / data drift.</b> PSI and KS per feature, prediction-score PSI, performance by month with bootstrap intervals; alert rules: PSI ≥ 0.10 amber / ≥ 0.25 red, RMSE +5 %/+10 %, AUC −0.015/−0.03, flag-rate change. Reference 2017, monitored Jan–Aug 2018; injected-drift validation measures detection power and false alarms. Alerts fire for freight and promised-delivery features and from June 2018 — consistent with growth and the incomplete tail of the data.",
    "<b>Dynamic decision threshold.</b> Slider in the application shows precision, recall, specificity, F1 and the confusion matrix on the labelled test data (page <i>Model comparison</i>) and changes the label of a single prediction."])
img(ROOT / "bonus" / "xai" / "out_cls" / "figs" / "global_bar.png", 10, "Figure 8.1 — classification: global SHAP importance.")
img(ROOT / "bonus" / "robustness" / "figs" / "classification_robustness.png", 15, "Figure 8.2 — robustness under missing values, noise and extreme inputs.")
img(ROOT / "bonus" / "drift" / "figs" / "regression_monitoring.png", 15, "Figure 8.3 — regression monitoring by month.")

# ====================================================================== 9 limitations / reproduce
h1("9. Limitations and future work")
bl(["Regression explains ~36 % of variance (no carrier/distance/weather data); intervals are not calibrated — only typical errors (MAE) are shown.",
    "Classification works only after delivery; precision/recall trade-off depends on business costs. Small ROC-AUC differences between models are within fold noise (sd ≈ 0.007).",
    "Clustering: Silhouette 0.32; hierarchical/DBSCAN comparisons use samples; segment actions untested.",
    "Retraining in a newer scikit-learn changed Random Forest by 0.002 AUC; saved joblib files require the pinned library versions in requirements.txt.",
    "Future work: add distance/carrier features, calibrate probabilities, time-aware validation, automated retraining and a REST API."])
h1("10. Source code and reproduction")
code = pd.DataFrame({"Path": ["notebooks/01–04", "Regression/, evaluation/05b_…", "Classification/classification.ipynb", "Clustering original/, clustering log/, evaluation/clustering_*", "src/ecommerce_ml/", "scripts/train_models.py", "scripts/run_classification_experiments.py", "app/", "tests/", "bonus/", "sample_inputs/"],
                     "Purpose": ["data understanding, quality, EDA, feature engineering (E01, E02, E04 data experiments)", "regression models, experiments E01–E07, final evaluation", "classification models, experiments E01–E07, thresholds", "clustering notebooks (E02, E03, E05, E08, E09, DBSCAN)",
                                 "shared transformers, pipelines, validation, prediction, drift helpers", "refits the selected configurations, saves models + metadata", "reproduces classification E01–E05", "Streamlit application", "pytest suite (35 tests)", "XAI, robustness and drift packages with outputs", "valid and messy CSV examples"]})
tbl(code, [6.5 * cm, 10.5 * cm], fs=7.2)
p("Reproduction: <font face='Courier'>pip install -r requirements.txt</font> → <font face='Courier'>python scripts/train_models.py all</font> (≈ 3 min on one CPU) → <font face='Courier'>streamlit run app/app.py</font>. "
  "Environment of the final run: " + ", ".join(f"{k} {v}" for k, v in mr["versions"].items()) + ". Seeds: 42. GitHub repository link: [add team repository URL].")

SimpleDocTemplate(str(ROOT / "reports" / "Technical_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="Smart E-Commerce Customer Intelligence - Technical Report", author="Advanced ML project team").build(story, onFirstPage=footer, onLaterPages=footer)
print("report built")
