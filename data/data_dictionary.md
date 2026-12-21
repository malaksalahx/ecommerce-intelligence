# Data Dictionary – Smart E-Commerce Customer Intelligence System

This document describes the four model datasets uploaded for Member 1 (Data Preparation & EDA).

## 1. Dataset overview

| Dataset file | Rows | Columns | Intended task | Target |
|---|---:|---:|---|---|
| `regression_dataset.csv` | 96,462 | 18 | Delivery-time regression | `delivery_days` |
| `classification_dataset.csv` | 87,793 | 27 | Customer-satisfaction classification | `satisfaction_binary` |
| `clustering_dataset_original.csv` | 93,358 | 6 | Customer segmentation, original scale | None |
| `clustering_dataset_log.csv` | 93,358 | 6 | Customer segmentation, log-transformed scale | None |

The uploaded regression and clustering datasets contain no missing values. The classification dataset contains 5 missing cells: one each in `payment_value`, `payment_installments`, `payment_records`, `payment_types`, and `main_payment_type`.

## 2. Regression dataset

**File:** `regression_dataset.csv`  
**Shape:** 96,462 × 18  
**Target:** `delivery_days` (actual delivery duration in days).

| Feature | Type | Role | Description |
|---|---|---|---|
| `purchase_year` | Integer | Predictor | Calendar year of purchase. |
| `purchase_month` | Integer | Predictor | Month of purchase (1–12). |
| `purchase_dayofweek` | Integer | Predictor | Numeric day-of-week value for purchase. |
| `purchase_hour` | Integer | Predictor | Hour of purchase (0–23). |
| `is_weekend` | Integer | Predictor | Weekend flag (1 = weekend, 0 = weekday). |
| `approval_time_minutes` | Float | Predictor | Time between purchase and approval, in minutes. |
| `estimated_delivery_days` | Float | Predictor | Estimated delivery duration, in days. |
| `item_count` | Float | Predictor | Number of items in the order. |
| `total_price` | Float | Predictor | Total product value of the order. |
| `total_freight` | Float | Predictor | Total freight/shipping value of the order. |
| `unique_products` | Float | Predictor | Number of distinct products in the order. |
| `unique_sellers` | Float | Predictor | Number of distinct sellers in the order. |
| `avg_item_price` | Float | Predictor | Average product price per item. |
| `avg_freight_per_item` | Float | Predictor | Average freight value per item. |
| `products_per_seller` | Float | Predictor | Average number of products per seller in the order. |
| `freight_to_price_ratio` | Float | Predictor | Total freight divided by total product price. |
| `customer_state` | String | Predictor | Customer's Brazilian state abbreviation. |
| `delivery_days` | Float | **Target** | Actual delivery duration in days. |

**Checks:** 0 missing cells. Keep `delivery_days` out of the predictor matrix.

## 3. Classification dataset

**File:** `classification_dataset.csv`  
**Shape:** 87,793 × 27  
**Target:** `satisfaction_binary` (`Positive` or `Negative`).

| Feature | Type | Role | Description |
|---|---|---|---|
| `purchase_year` | Integer | Predictor | Calendar year of purchase. |
| `purchase_month` | Integer | Predictor | Month of purchase (1–12). |
| `purchase_dayofweek` | Integer | Predictor | Numeric day-of-week value for purchase. |
| `purchase_hour` | Integer | Predictor | Hour of purchase (0–23). |
| `is_weekend` | Integer | Predictor | Weekend flag (1 = weekend, 0 = weekday). |
| `item_count` | Float | Predictor | Number of items in the order. |
| `total_price` | Float | Predictor | Total product value of the order. |
| `total_freight` | Float | Predictor | Total freight/shipping value of the order. |
| `unique_products` | Float | Predictor | Number of distinct products in the order. |
| `unique_sellers` | Float | Predictor | Number of distinct sellers in the order. |
| `avg_item_price` | Float | Predictor | Average product price per item. |
| `avg_freight_per_item` | Float | Predictor | Average freight value per item. |
| `products_per_seller` | Float | Predictor | Average number of products per seller in the order. |
| `freight_to_price_ratio` | Float | Predictor | Total freight divided by total product price. |
| `is_multi_item_order` | Integer | Predictor | Flag for an order with multiple items (1 = yes, 0 = no). |
| `is_multi_seller_order` | Integer | Predictor | Flag for an order involving multiple sellers (1 = yes, 0 = no). |
| `payment_value` | Float | Predictor | Aggregated payment value for the order. |
| `payment_installments` | Float | Predictor | Aggregated installment feature retained for the order. |
| `payment_records` | Float | Predictor | Number of payment records for the order. |
| `payment_types` | Float | Predictor | Number of distinct payment types for the order. |
| `main_payment_type` | String | Predictor | Main payment type associated with the order. |
| `has_multiple_payments` | Integer | Predictor | Flag for multiple payment records (1 = yes, 0 = no). |
| `delivery_days` | Float | Predictor | Actual delivery duration in days. |
| `delay_days` | Float | Predictor | Actual minus estimated delivery duration, in days; negative means early delivery. |
| `is_late` | Integer | Predictor | Late-delivery flag (1 = late, 0 = not late). |
| `customer_state` | String | Predictor | Customer's Brazilian state abbreviation. |
| `satisfaction_binary` | String | **Target** | Binary satisfaction class: `Positive` or `Negative`. |

**Checks and cautions**
- 5 missing cells are present: one each in `payment_value`, `payment_installments`, `payment_records`, `payment_types`, and `main_payment_type`.
- Keep `satisfaction_binary` out of the predictor matrix.
- Delivery-related predictors imply a prediction scenario after delivery and before review submission. They are not appropriate for a pre-delivery prediction scenario.
- Do not use review score or review count as predictors because they define or reveal the satisfaction target.

## 4. Clustering datasets

**Files:** `clustering_dataset_original.csv` and `clustering_dataset_log.csv`  
**Shape of each:** 93,358 × 6  
**Task:** Customer segmentation; there is no supervised target.

| Feature | Type in original file | Description |
|---|---|---|
| `customer_unique_id` | String | Customer identifier. Use for identification/merging, not as a clustering feature. |
| `recency` | Float | Recency in days relative to the reference date used in feature engineering; lower means more recent activity. |
| `frequency` | Integer | Number of orders made by the customer in the observation period. |
| `monetary` | Float | Aggregated monetary value associated with the customer's orders. |
| `avg_freight_per_order` | Float | Average freight value per order for the customer. |
| `avg_items_per_order` | Float | Average number of items per order for the customer. |

### Original and log-transformed versions

- `clustering_dataset_original.csv` retains the original scale.
- `clustering_dataset_log.csv` applies `log1p` to the five numeric customer features: `recency`, `frequency`, `monetary`, `avg_freight_per_order`, and `avg_items_per_order`. Column names are unchanged.
- `customer_unique_id` is unchanged and must be excluded from the clustering feature matrix.
- Both uploaded files contain 93,358 rows and no missing values.
- Log transformation is not standardization; apply scaling separately if required by the clustering workflow.

## 5. Modeling handoff notes

1. **Targets:** Regression = `delivery_days`; Classification = `satisfaction_binary`; Clustering = no target.
2. **Categorical columns:** Regression = `customer_state`; Classification = `main_payment_type`, `customer_state`.
3. **Identifiers:** Exclude `customer_unique_id` from clustering model inputs.
4. **Leakage and prediction timing:** Exclude each task's target from its predictors. Classification delivery features describe a post-delivery scenario; confirm that this matches the intended prediction time.
5. **Preprocessing:** Fit imputers, encoders, scalers, feature selection, and other learned preprocessing on training data only; then apply the fitted transformations to validation/test data.
6. **Splits:** Use the supplied split-index files consistently where the project workflow requires a fixed split.
7. **Outlier experiment:** Do not automatically substitute an IQR-capped regression dataset for `regression_dataset.csv`; follow the E02 experiment decision.

This dictionary covers the four uploaded model datasets. It is not a complete dictionary for all nine raw Olist CSV files.
