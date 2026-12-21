# Explainable AI package (regression and classification models)

Run order (Python 3.12, scikit-learn 1.9, pandas 3):
1. `setup_reg.py`   loads the regression notebook's data code and refits the final model (HistGB, tuned parameters).
2. `reg_compute.py` Shapley values for 500 test orders + stability run (about 2 min on one CPU) -> `reg_shap.pkl`.
3. `reg_analyze.py` global/local/stability/PDP/deletion analysis -> `out_reg/`.
Classification: `setup_cls.py`, `cls_compute.py`, `cls_analyze.py` (same order; refits the RandomForest from the notebook parameters, about 22 s; outputs in `out_cls/`).
`shapley.py` is the reusable estimator (model-agnostic permutation Shapley values).

Classification needs `classification_dataset.csv` and `classification_split_indices.csv` in `model_datasets/` and the classification notebook path set in `setup_cls.py`.
Paths are hard-coded to the working folder used for this report (`/home/claude/w`): edit `setup_reg.py`, `reg_compute.py` and `reg_analyze.py` to your own folders. `setup_reg.py` executes the first three code cells of `05b_regression_experiments_evaluation.ipynb`, which must sit next to the model_datasets folder.
Optional cross-check where the `shap` package is installed (not run here):
`shap.explainers.Permutation(model.predict, background)(X_explain)` and compare with `shapley_values_500_orders.csv`.
