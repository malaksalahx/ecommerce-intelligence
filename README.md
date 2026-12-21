# Smart E-Commerce Customer Intelligence System

End-to-end machine-learning system (Benha National University · Advanced Machine Learning group project) built on the
**Olist Brazilian E-Commerce** data (99,441 orders, 2016-2018). One Streamlit application (purple/black theme) serves:

| Task | Target | Selected model | Test result |
|---|---|---|---|
| Regression | `delivery_days` | HistGradientBoosting (extension) – also Linear Regression, Ridge, Decision Tree, AdaBoost | RMSE 7.46 d, MAE 4.70 d, R² 0.36 |
| Classification | `satisfaction_binary` (Negative = 1) | Random Forest (extension) – also Logistic Regression, Decision Tree, AdaBoost | ROC-AUC 0.757; F1 0.50 @ tuned threshold |
| Clustering | none | K-Means++ (k = 5, IQR-capped, standardised) – also RFM log model (k = 4); hierarchical & DBSCAN studied | Silhouette 0.32, DB 0.975 |

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py                                # or ./run_app.sh  |  run_app.bat
```
The trained models are already in `models/` – **nothing is retrained when the app starts**. Run from the project root so
that `.streamlit/config.toml` (purple/black theme) is picked up.

Re-create the models (≈ 3 minutes, one CPU) – optional:
```bash
python scripts/train_models.py all            # regression, classification, clustering, metadata
python scripts/run_classification_experiments.py   # optional: reproduces classification E01-E05 (≈ 3 min)
python scripts/make_report_figures.py && python reports/build_report.py   # optional: rebuild the PDF report
pytest -q                                      # 35 tests
```
Saved `.joblib` files are tied to scikit-learn **1.9.1** (pinned). With another version, re-run `train_models.py all`.

## 2. Dataset access
The nine raw Olist CSVs are in `data/raw/`; the integrated and task-specific datasets are in `data/processed/` and
`data/model_datasets/` (built by notebooks 01-04, see `docs/DATA_PREPARATION.md` and `data/data_dictionary.md`).
Source: Kaggle `olistbr/brazilian-ecommerce` (CC BY-NC-SA 4.0 on the dataset page – please re-confirm the terms before redistributing).

## 3. Repository map
```
app/                 Streamlit application (app.py + views/)         .streamlit/config.toml   theme
src/ecommerce_ml/    shared transformers, pipelines, validation, prediction, drift helpers
models/              saved pipelines (*.joblib) + metadata.json (metrics, thresholds, training statistics)
scripts/             train_models.py, run_classification_experiments.py, make_report_figures.py
notebooks/           01 data understanding · 02 data quality · 03 EDA · 04 feature engineering (E01, E02, E04 data work)
Regression/ evaluation/05b_…   regression notebooks and E01-E07
Classification/      classification notebook (E01-E07, thresholds, final test)
Clustering original/ clustering log/ evaluation/clustering_*   clustering notebooks (E02, E03, E05, E08, E09, DBSCAN)
results/             tidy result tables and figures per task (used by app and report)
bonus/               XAI (SHAP), robustness, drift monitoring, dynamic-threshold demo
sample_inputs/       valid and "messy" CSVs for live testing
tests/               pytest suite          reports/  Technical_Report.pdf + builder
docs/                data-preparation notes, demo script       legacy_artifacts/  old notebook-saved clustering models (not loadable)
```

## 4. Using the application
| Page | What you can do |
|---|---|
| Overview | project, users, workflow, KPIs of the selected models |
| Data Explorer | filters + line, area, bar, pie, histogram, box, scatter, bubble charts, before/after preprocessing, dataset statistics |
| Predict a record | manual entry for all three tasks, model selector, probability gauge, **decision-threshold slider**, local explanation |
| Batch prediction (CSV) | CSV template, upload, validation report, predictions, **export to CSV** |
| Customer segments | profiles, map, elbow/silhouette, E08, E09, dendrogram, DBSCAN |
| Model comparison | leaderboards (metrics, time, size), predicted-vs-actual, residuals, ROC/PR, confusion matrix, E01-E07 |
| Bonus lab | SHAP, robustness, drift (live PSI), dynamic threshold |

**Validation rules** (also on the *Help* page): column order/case ignored · missing required column → clear error ·
empty cell → training median / most frequent value (warning) · text, impossible or out-of-range values → that row is rejected
with the reason, other rows still predicted · unknown category → warning, encoded as "other" · extreme value → warning.

**Try it:** upload the files in `sample_inputs/` (`*_valid.csv`, `*_messy.csv`, `regression_missing_column.csv`).

## 5. Evaluation protocol (summary)
Fixed train/test split files (80/20) · 5-fold CV on development data with identical folds for all models
(stratified for classification) · GridSearchCV/RandomizedSearchCV · test set used once after selection on CV results ·
seed 42 · training time, inference time and model size recorded in `models/*/metadata.json`.
Classification positive class = **Negative review**; prediction time = after delivery, before the review (delivery features allowed; review data never used).

## 6. Optional challenges implemented
Explainable AI (permutation-Shapley), robustness testing, drift monitoring, dynamic decision threshold – see `bonus/`, the *Bonus lab* page and report §8.
A `Dockerfile` is included but was **not tested** in the authoring environment.

## 7. Known limitations
Associations not causes · 2016-2018 Brazil only · delivery-time R² ≈ 0.36 · satisfaction model works only after delivery ·
segments overlap (Silhouette ≈ 0.32), actions untested · hierarchical clustering and DBSCAN evaluated on samples.
`bonus/*/*.py` scripts contain hard-coded paths of the authors' working folder (outputs are included; edit paths to re-run).

## 8. Team
Fill in names, sections, IDs and the GitHub URL (also on the report cover page).
