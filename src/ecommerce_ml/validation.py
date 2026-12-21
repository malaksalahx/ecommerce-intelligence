"""Input validation for manual entry and CSV upload.

Policy (documented in the README and shown in the app):
* column names are normalised (case, spaces) and columns can be in any order;
* missing *columns* that cannot be derived  -> fatal, clear message listing them;
* empty cells                               -> imputed with the training median / mode (warning);
* non-numeric text, impossible values        -> the row is rejected with a reason (other rows still processed);
* unknown categories                        -> warning, handled by the encoder (all-zero one-hot);
* values far outside the training range      -> warning (prediction still returned, flagged as extrapolation).
"""
from dataclasses import dataclass, field
import re

import numpy as np
import pandas as pd

from .config import DERIVED_COLUMNS, INPUT_SCHEMAS, MODEL_COLUMNS, TASKS


@dataclass
class ValidationResult:
    task: str
    clean: pd.DataFrame                       # model-ready rows (valid rows only, original index kept)
    report: pd.DataFrame                      # one row per input row: row, status, errors, warnings
    fatal: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.fatal and len(self.clean) > 0

    def summary(self):
        n = len(self.report)
        rej = int((self.report.status == "rejected").sum()) if n else 0
        warn = int((self.report.status == "ok (warnings)").sum()) if n else 0
        return {"rows": n, "valid": n - rej, "valid_with_warnings": warn, "rejected": rej}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in df.columns]
    return df


def _fmt(v):
    return f"{v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


def required_columns(task: str, columns) -> tuple[list, list]:
    """Return (missing_required, optional_present_info). Classification accepts delay_days instead of
    estimated_delivery_days."""
    schema = INPUT_SCHEMAS[task]
    req = list(schema)
    if task == "classification" and "delay_days" in columns and "estimated_delivery_days" not in columns:
        req.remove("estimated_delivery_days")
    return [c for c in req if c not in columns], req


def validate_input(df_raw: pd.DataFrame, task: str, stats: dict, needed=None) -> ValidationResult:
    """Validate a raw frame for `task`. `stats` = metadata['train_stats'] saved at training time.
    `needed` (optional) = the input columns the chosen model really uses; other schema columns may then be absent
    (they are filled silently with training medians so that all models of a task share one schema)."""
    schema = INPUT_SCHEMAS[task]
    empty = pd.DataFrame(columns=MODEL_COLUMNS[task])
    res = ValidationResult(task, empty, pd.DataFrame(columns=["row", "status", "errors", "warnings"]))

    if df_raw is None or len(df_raw) == 0:
        res.fatal.append("The file/table contains no rows.")
        return res
    df = normalise_columns(df_raw).reset_index(drop=True)
    if df.columns.duplicated().any():
        dup = sorted(set(df.columns[df.columns.duplicated()]))
        res.fatal.append(f"Duplicate column names after normalisation: {', '.join(dup)}.")
        return res

    missing, _ = required_columns(task, set(df.columns))
    if needed is not None:
        for c in [m for m in missing if m not in needed]:
            df[c] = stats[c]["median"] if "median" in stats[c] else stats[c]["mode"]
        missing = [m for m in missing if m in needed]
    if missing:
        res.fatal.append("Missing required column(s): " + ", ".join(missing) +
                         ". Use the CSV template on the Batch-prediction or Help page to see the expected layout.")
        return res

    known = set(schema) | set(DERIVED_COLUMNS[task]) | {"delay_days", TASKS[task]["target"] or ""}
    extra = [c for c in df.columns if c not in known and not c.startswith("unnamed")]
    if extra:
        res.notes.append("Ignored unknown column(s): " + ", ".join(extra) + ".")
    if task == "regression" and "delivery_days" in df.columns:
        res.notes.append("Column 'delivery_days' is the regression target and was ignored as an input.")
    if task == "clustering" and "customer_unique_id" in df.columns:
        res.notes.append("'customer_unique_id' is an identifier and is never used as a clustering feature.")

    n = len(df)
    errors = [[] for _ in range(n)]
    warns = [[] for _ in range(n)]
    out = pd.DataFrame(index=df.index)

    def add(mask, bucket, msg):
        for i in np.flatnonzero(np.asarray(mask)):
            bucket[i].append(msg(i) if callable(msg) else msg)

    for col, spec in schema.items():
        if col not in df.columns:      # only possible for the optional alternative column
            continue
        raw = df[col]
        st = stats.get(col, {})
        if spec["kind"] == "cat":
            s = raw.astype("string").str.strip()
            blank = s.isna() | (s == "")
            s = s.str.upper() if col == "customer_state" else s.str.lower().str.replace(r"[\s\-]+", "_", regex=True)
            fill = st.get("mode", spec["default"])
            add(blank, warns, f"{col}: missing -> replaced by most frequent training value '{fill}'")
            s = s.mask(blank, fill)
            unknown = ~s.isin(spec["levels"])
            add(unknown, warns, lambda i, c=col, v=s: f"{c}: unknown category '{v.iloc[i]}' "
                                                      f"(not seen in training; encoded as 'other')")
            out[col] = s.astype(object)
            continue

        txt = raw.astype("string").str.strip()
        blank = raw.isna() | (txt == "")
        num = pd.to_numeric(raw.where(~blank), errors="coerce")
        bad_text = (~blank) & num.isna()
        add(bad_text, errors, lambda i, c=col, r=raw: f"{c}: '{r.iloc[i]}' is not a number")
        inf = np.isinf(num.fillna(0))
        add(inf, errors, f"{col}: infinite value")
        num = num.where(~inf)
        if spec["kind"] == "int":
            frac = num.notna() & (num != num.round())
            add(frac, errors, lambda i, c=col, v=num: f"{c}: {_fmt(v.iloc[i])} must be a whole number")
        lo, hi = spec["min"], spec["max"]
        below, above = num.notna() & (num < lo), num.notna() & (num > hi)
        add(below | above, errors, lambda i, c=col, v=num, a=lo, b=hi:
            f"{c}: {_fmt(v.iloc[i])} outside the allowed range [{_fmt(a)}, {_fmt(b)}]")
        fill = st.get("median", spec["default"])
        if spec["kind"] == "int":
            fill = float(round(fill))
        add(blank, warns, f"{col}: missing -> replaced by training median ({_fmt(fill)})")
        num = num.mask(blank, fill)
        if st:
            ext = num.notna() & ((num > st["q999"]) | (num < st["q001"])) & (num >= lo) & (num <= hi)
            ext &= ~blank
            add(ext, warns, lambda i, c=col, v=num, s_=st: f"{c}: {_fmt(v.iloc[i])} is extreme compared with the "
                f"training data (99.9% of orders lie in [{_fmt(s_['q001'])}, {_fmt(s_['q999'])}]); "
                "prediction may be unreliable")
        out[col] = num

    if "purchase_year" in out:
        add((out.purchase_year < 2016) | (out.purchase_year > 2018), warns,
            "purchase_year: outside the 2016-2018 training period (extrapolation)")

    # ---- logical consistency checks (impossible combinations -> reject row)
    if task in ("regression", "classification"):
        add(out.unique_products > out.item_count, errors,
            "unique_products cannot exceed item_count")
        add(out.unique_sellers > out.item_count, errors,
            "unique_sellers cannot exceed item_count")
    if task == "classification":
        add(out.payment_types > out.payment_records, errors, "payment_types cannot exceed payment_records")
    if task == "clustering":
        add(out.avg_items_per_order < 1, errors, "avg_items_per_order must be at least 1")

    # ---- derived columns (always recomputed from the validated raw inputs)
    if task in ("regression", "classification"):
        out["is_weekend"] = out.purchase_dayofweek.isin([5, 6]).astype(int)
        out["avg_item_price"] = out.total_price / out.item_count
        out["avg_freight_per_item"] = out.total_freight / out.item_count
        out["products_per_seller"] = out.item_count / out.unique_sellers
        out["freight_to_price_ratio"] = out.total_freight / out.total_price
    if task == "classification":
        if "estimated_delivery_days" in out:
            out["delay_days"] = out.delivery_days - out.estimated_delivery_days
        else:
            dd = pd.to_numeric(df["delay_days"], errors="coerce")
            bad = df["delay_days"].notna() & dd.isna()
            add(bad, errors, "delay_days: not a number")
            miss = dd.isna() & ~bad
            add(miss, warns, "delay_days: missing -> replaced by training median")
            out["delay_days"] = dd.fillna(stats.get("delay_days", {}).get("median", -12.0))
        out["is_late"] = (out.delay_days > 0).astype(int)
        out["is_multi_item_order"] = (out.item_count > 1).astype(int)
        out["is_multi_seller_order"] = (out.unique_sellers > 1).astype(int)
        out["has_multiple_payments"] = (out.payment_records > 1).astype(int)

    status = ["rejected" if e else ("ok (warnings)" if w else "ok") for e, w in zip(errors, warns)]
    res.report = pd.DataFrame({"row": np.arange(1, n + 1), "status": status,
                               "errors": ["; ".join(e) for e in errors],
                               "warnings": ["; ".join(w) for w in warns]})
    keep = np.array([s != "rejected" for s in status])
    cols = MODEL_COLUMNS[task]
    res.clean = out.loc[keep, cols].copy()
    res.clean.index = df.index[keep]
    if not keep.any():
        res.fatal.append("Every row was rejected - see the row report for the reasons.")
    return res
