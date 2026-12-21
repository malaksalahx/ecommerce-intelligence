# Customer Segmentation – Clustering (original-scale dataset)

This folder documents `clustering_full.ipynb`, the clustering part of the **Smart E-Commerce Customer Intelligence System** (Olist Brazilian E-Commerce data). The notebook segments customers by purchasing behavior using the **original-scale** dataset `clustering_dataset_original.csv`.

A second notebook works on the log-transformed dataset (`clustering_dataset_log.csv`). The two notebooks are **independent**: each runs on its own data, and only one final model is delivered to the application.

## 1. Task

- **Goal:** group customers into segments that a business can act on.
- **Type:** unsupervised (no target).
- **Unit of analysis:** one row per customer (93,358 customers, delivered orders only).
- **Identifier:** `customer_unique_id` is kept only to link results back to customers. It is **never** a model feature.

## 2. Data

| File | Rows | Columns |
|---|---:|---:|
| `clustering_dataset_original.csv` | 93,358 | 6 |

| Feature | Meaning |
|---|---|
| `recency` | Days since the customer's last order (relative to the snapshot date used in feature engineering). Lower = more recent. |
| `frequency` | Number of orders. |
| `monetary` | Total value of the customer's orders. |
| `avg_freight_per_order` | Average freight value per order. |
| `avg_items_per_order` | Average number of items per order. |

No missing values and no duplicate customers. The features are strongly right-skewed: for example `frequency` has about 97% of customers at exactly 1 order, and `monetary` ranges up to 13,440 while the median is about 90.

## 3. Requirements and how to run

**Libraries:** `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `joblib` (for example `pip install numpy pandas scikit-learn scipy matplotlib joblib`).

**Run:**

1. Put `clustering_dataset_original.csv` where the notebook can find it:
   - **Kaggle:** add the file as a dataset. The notebook searches `/kaggle/input` for a CSV whose name contains `original`.
   - **Local / Colab:** place the file in the same folder as the notebook (on Colab, upload it to the session storage first).
2. Open `clustering_full.ipynb` and run all cells from top to bottom (about 1–2 minutes on a normal CPU).
3. Outputs are written to `/kaggle/working` on Kaggle, otherwise to the current folder. On Colab, download them before the session ends.

If the notebook reports that no file was found, set `DATA_PATH` manually in the first code cell.

## 4. What the notebook does

| Section | Content | Required experiment |
|---|---|---|
| 1 | Data audit (missing values, duplicates, negatives, skewness) and histograms | Preprocessing audit |
| 2 | Three data representations: `original`, `iqr_capped`, `winsor_99` | **E02** Outliers |
| 3–4 | Evaluation function; each representation × each scaling (none / standard / min-max) | **E02**, **E03** Scaling |
| 5 | Choosing k: elbow, silhouette, Davies–Bouldin, Calinski–Harabasz for k = 2…8 | K-Means++ |
| 6 | Random vs K-Means++ initialization, 20 runs each | **E08** |
| 7 | With vs without PCA | **E05** |
| 8 | Agglomerative clustering, dendrogram, four linkage methods (5,000-customer sample) | Hierarchical |
| 9 | K-Means++ vs Hierarchical on the same sample and features | **E09** |
| 10 | DBSCAN (additional algorithm), k-distance plot, several `eps` values | Advanced extension |
| 11 | Final Pipeline, saved with `joblib`, tested on new customers | Deployment |
| 12 | Cluster profiles in original units, PCA scatter, saved results | Cluster visualization and profiles |
| 13 | Conclusions cell (to be written by the author) | Report |

**Evaluation metrics (all three are used everywhere):** Silhouette (higher is better, computed on a fixed 10,000-customer sample), Davies–Bouldin (lower is better), Calinski–Harabasz (higher is better). Seed: `42`.

### Design decisions

- **Outlier treatment.** IQR capping (`Q3 + 1.5·IQR`) is applied only to `recency`, `monetary` and `avg_freight_per_order`. It is **not** applied to `frequency` and `avg_items_per_order`: for these two columns the IQR is 0 (most customers have the value 1), so capping would turn the columns into a constant and erase the repeat customers. Customers are never removed. Capping changes about 8% of `monetary` values and about 10% of `avg_freight_per_order` values.
- **Scaling.** `StandardScaler` is used for the main model. Without scaling, features with large numeric ranges (`recency`, `monetary`) dominate the distances.
- **Main representation.** `iqr_capped` + `StandardScaler`, with **k = 5**.

## 5. Results

Numbers come from the executed notebook (seed 42). They may differ slightly on another machine or library version.

- **Choosing k (iqr_capped + standard):** k = 5 has the lowest Davies–Bouldin (0.975) and a Calinski–Harabasz (34,307) practically tied with k = 6. Silhouette is highest at k = 3 (0.397) but only slightly higher than at k = 5 (0.320). k = 5 gives clearly interpretable segments.
- **E08:** random initialization had a slightly lower mean inertia (191,144 vs 194,233) and a smaller spread than K-Means++, while K-Means++ needed fewer iterations (about 17 vs 26). The best run of each method reaches a very similar inertia (about 189,000), so K-Means++ shows no clear quality advantage on this data.
- **E05:** the first 4 principal components explain about 90% of the variance. Metrics computed in a reduced space are not directly comparable with the full space.
- **Hierarchical:** `ward` gives balanced clusters. `complete`, `average` and `single` put about 99% of the sample in one cluster, so their high silhouette is misleading.
- **E09:** K-Means++ and Ward agree moderately (Adjusted Rand Index about 0.65).
- **DBSCAN** (20,000-customer sample, `min_samples = 10`): depending on `eps` it finds 9 to 39 clusters and labels 0.6% to 20% of customers as noise. Its silhouette on the non-noise customers is low or negative for small `eps` (from -0.18 to 0.33), so it splits customers into many small groups and gives no clearer segmentation than K-Means.

> **Reading the metrics.** Silhouette, Davies–Bouldin and Calinski–Harabasz depend on distances, and distances change when the data is transformed or scaled. Scores computed in different feature spaces (for example original vs log data, or different scalings) cannot be compared directly. Always look at the cluster sizes and profiles as well, not only at one number.

## 6. Final model

The saved object `clustering_pipeline.joblib` is a scikit-learn `Pipeline`:

`IQR capping (upper bounds learned from the data)` → `StandardScaler` → `KMeans(k=5, init="k-means++", n_init=10, random_state=42)`

**Input** (raw values, one row per customer, original units):

| Column | Rule |
|---|---|
| `recency` | number ≥ 0 (days) |
| `frequency` | number ≥ 1 |
| `monetary` | number ≥ 0 |
| `avg_freight_per_order` | number ≥ 0 |
| `avg_items_per_order` | number ≥ 1 |

The pipeline expects a DataFrame with these column names. Values above the learned IQR upper bound for `recency`, `monetary` and `avg_freight_per_order` are capped automatically. The application must still validate missing values, text and negative numbers **before** calling the pipeline.

**Segments** (profiles from the executed notebook; cluster ids can change with the seed, so identify segments by their profile, not by id):

| Suggested name | Share | Recency (days) | Orders | Spending | Freight | Items/order |
|---|---:|---:|---:|---:|---:|---:|
| Recent low spenders | 44.6% | 193 | 1.0 | 74 | 15 | 1.0 |
| Inactive low spenders | 27.3% | 466 | 1.0 | 88 | 17 | 1.0 |
| Higher-value single-order customers | 23.0% | 261 | 1.0 | 307 | 40 | 1.2 |
| Repeat customers | 3.0% | 270 | 2.1 | 255 | 22 | 1.2 |
| Large multi-item orders | 2.2% | 285 | 1.0 | 311 | 71 | 3.8 |

The names are interpretations of the profiles, not outputs of the algorithm.

## 7. Output files

| File | Description |
|---|---|
| `clustering_pipeline.joblib` | Trained Pipeline (loads without retraining). |
| `clustering_results.csv` | `customer_unique_id` and its `cluster` for all customers. |

## 8. Limitations

- About 97% of customers ordered only once, so `frequency` has very little variation and the segmentation is driven mostly by spending, freight, items per order and recency.
- Silhouette is about 0.32, so the segments overlap and are not sharply separated.
- IQR capping changes the values of roughly 8–10% of customers in two features; very large customers are treated as equal above the cap.
- Hierarchical clustering (and its comparison with K-Means) uses a sample of 5,000 customers, and DBSCAN uses a sample of 20,000, because these methods need too much memory and time on all customers.
- Metrics from different data representations are not directly comparable (see the note in section 5).
- The cluster names and any business actions are suggestions and have not been tested.

## 9. Relation to the log-transformed notebook

- Same task and same customers, but the features are transformed with `log1p` instead of being capped.
- The data dictionary states that `log1p` was applied to all five features, but in `clustering_dataset_log.csv` the feature `recency` is **not** transformed (it is identical to the original file). The other four features are transformed.
- Only one of the two models goes to the application. The choice and its reasons belong in the project report.

## 10. Data source and license

Data: Olist Brazilian E-Commerce Public Dataset. Add the exact source URL and confirm the license before public distribution, as stated in the main project README.
