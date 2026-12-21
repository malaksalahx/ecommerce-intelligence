# Demonstration script (record this as the short demo video, ~5 minutes)

1. **Overview** – problem, users, the three tasks, headline metrics.
2. **Data Explorer** – filter year 2017, state SP; show line/area/bar/pie/box/bubble; open *Before vs after preprocessing*.
3. **Predict a record → Regression** – default form → predicted days vs promise; switch model to Linear Regression and compare; show explanation chart.
4. **Predict a record → Classification** – submit; move the threshold slider; show label change; change delivery_days to 40 and re-submit.
5. **Predict a record → Clustering** – default record, then frequency 3 → *Repeat customers*; show the map star.
6. **Batch prediction** – upload `sample_inputs/regression_valid.csv` → download results; upload `regression_messy.csv` → show validation report (missing value, unknown state, text, month 13, negative freight, extreme price, reordered/mixed-case headers); upload `regression_missing_column.csv` → clear error.
7. **Customer segments** – profiles, map, k selection, E08, E09, dendrogram.
8. **Model comparison** – leaderboard, predicted vs actual, ROC, dynamic threshold + confusion matrix.
9. **Bonus lab** – SHAP, robustness, drift (move the month slider), dynamic threshold.
10. Close with limitations (Help page).
