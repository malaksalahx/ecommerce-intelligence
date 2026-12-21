# Smart E-Commerce Customer Intelligence System

## 1. Project Overview

This project uses the Olist Brazilian E-Commerce dataset to prepare data for three machine-learning tasks:

1. **Regression:** predict order delivery duration.
2. **Classification:** predict customer satisfaction as Positive or Negative.
3. **Clustering:** segment customers according to purchasing behavior.

This repository includes the data preparation and exploratory analysis work completed by **Member 1 – Data Preparation & EDA**.

## 2. Project Structure

The main folders and files are organized as follows:

```text
project/
│
├── README.md
├── data/
│   ├── data_dictionary.md
│   ├── processed/
│   │   ├── integrated_orders.csv
│   │   └── orders_quality_checked.csv
│   │
│   └── model_datasets/
│       ├── regression_dataset.csv
│       ├── classification_dataset.csv
│       ├── clustering_dataset_original.csv
│       ├── clustering_dataset_log.csv
│       ├── regression_dataset_original_outliers.csv
│       ├── regression_dataset_iqr_capped.csv
│       ├── regression_split_indices.csv
│       ├── classification_split_indices.csv
│       ├── E01_missing_values_results.csv
│       ├── E02_outlier_model_comparison.csv
│       ├── E02_train_only_iqr_bounds.csv
│       └── E04_feature_engineering_results.csv
│
└── notebooks/
    ├── 01_data_understanding.ipynb
    ├── 02_data_quality.ipynb
    ├── 03_exploratory_data_analysis.ipynb
    └── 04_feature_engineering.ipynb
```

The tree above documents the expected organization of the Member 1 deliverables. Keep the actual folder and file names consistent with the repository.

## 3. Data Preparation Workflow

Run the notebooks in the following order:

| Order | Notebook | Purpose |
|---|---|---|
| 1 | `01_data_understanding.ipynb` | Load and inspect the nine raw Olist tables, understand their structure, aggregate one-to-many tables, and create the integrated order-level dataset. |
| 2 | `02_data_quality.ipynb` | Examine missing values, duplicates, invalid values, and date inconsistencies; save the quality-checked dataset. |
| 3 | `03_exploratory_data_analysis.ipynb` | Explore order behavior, customers, payments, delivery performance, satisfaction, and product categories; document analytical questions and insights. |
| 4 | `04_feature_engineering.ipynb` | Create task-specific features and prepare regression, classification, and clustering datasets; evaluate E01, E02, and E04 experiments. |

Run each notebook from top to bottom. The notebooks use relative paths, so preserve the expected relationship between the `notebooks/` and `data/` folders.

## 4. Prepared Datasets

The integrated order-level dataset contains **99,441 orders**. One-to-many item, payment, and review records are aggregated by `order_id` before the order-level tables are merged.

| Task | Dataset | Rows | Target / Purpose |
|---|---|---:|---|
| Regression | `regression_dataset.csv` | 96,462 | `delivery_days` |
| Classification | `classification_dataset.csv` | 87,793 | `satisfaction_binary` |
| Clustering | `clustering_dataset_original.csv` | 93,358 | Customer segmentation, original feature scale |
| Clustering | `clustering_dataset_log.csv` | 93,358 | Customer segmentation, log-transformed features |

For detailed column definitions, data types, roles, and modeling cautions, see [`data/data_dictionary.md`](data/data_dictionary.md).

### Prediction definitions

- **Regression:** predict actual delivery duration in days (`delivery_days`).
- **Classification:** predict `satisfaction_binary` (`Positive` or `Negative`). The target is based on review scores: 4–5 are Positive and 1–2 are Negative; neutral score 3 is excluded. The defined prediction scenario is after delivery and before review submission.
- **Clustering:** group customers using purchasing-behavior features. `customer_unique_id` is an identifier and must not be included as a clustering feature.

## 5. Experiment Results and Supporting Files

The following experiment artifacts are saved in `data/model_datasets/`:

| File | Description |
|---|---|
| `E01_missing_values_results.csv` | Comparison of missing-value imputation and row deletion. |
| `E02_outlier_model_comparison.csv` | Regression model comparison using original and training-bound-capped data. |
| `E02_train_only_iqr_bounds.csv` | IQR upper bounds calculated from the training data for the E02 experiment. |
| `E04_feature_engineering_results.csv` | Comparison of baseline and engineered regression features. |
| `regression_split_indices.csv` | Saved row positions for the regression train/test split. |
| `classification_split_indices.csv` | Saved row positions for the stratified classification train/test split. |

The `regression_dataset_original_outliers.csv` and `regression_dataset_iqr_capped.csv` files are exploratory full-dataset outlier-treatment artifacts. **Do not use the full-dataset capped file for final model evaluation.** The formal E02 comparison uses IQR bounds learned from training data and applied to the test data.

## 6. Important Modeling Notes

- Keep each task's target out of its predictor matrix.
- For classification, delivery-related predictors represent a **post-delivery, pre-review** prediction scenario. They are not suitable for a prediction made before delivery.
- Do not use review score or review count as classification predictors because they define or reveal the target.
- Exclude `customer_unique_id` from the clustering feature matrix.
- Fit imputers, encoders, scalers, feature selection, and other learned preprocessing using training data only. For cross-validation, fit these steps within each training fold using a Scikit-learn `Pipeline` or `ColumnTransformer`.
- Reuse the supplied split-index files when the team needs to reproduce the prepared regression and classification splits. Their `row_index` values are zero-based row positions in the matching dataset CSV; do not reorder or filter the CSV before applying them.
- The classification target is imbalanced (approximately 86.07% Positive and 13.93% Negative). Evaluate with precision, recall, F1-score, ROC-AUC, and a confusion matrix, not accuracy alone.
- The clustering dataset is based on delivered orders only. Its one-time/repeat-customer proportions therefore use a different cohort from the all-order EDA analysis.

## 7. Data Source, License, and Limitations

**Data source:** Olist Brazilian E-Commerce Public Dataset.

Before public distribution or final submission, add the exact source URL and confirm the dataset license/usage terms from the original download page or dataset provider. This README does not make an independent license determination.

Known scope and interpretation notes:

- The integrated table is order-level; item, payment, and review tables are aggregated before merging.
- The clustering data is restricted to delivered orders and uses the snapshot date documented in Notebook 04.
- `unique_products` in the customer clustering aggregation is the sum of per-order unique-product counts; it is not necessarily the number of distinct products purchased across the customer's entire history.
- Some raw source fields contain missing values or inconsistent timestamps; see the data quality notebook for the checks and treatment decisions.
- EDA findings describe associations and distributions; they should not be interpreted as proof of causation.

## 8. Member 1 Deliverables

Member 1 is responsible for:

- Data understanding and integration.
- Data quality assessment and cleaning decisions.
- Exploratory data analysis and documented insights.
- Feature engineering and task-specific dataset preparation.
- E01 – Missing Value Treatment.
- E02 – Outlier Detection and Treatment.
- E04 – Feature Engineering Experiment.
- Dataset documentation and handoff notes for the modeling team.
