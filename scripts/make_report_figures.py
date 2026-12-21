#!/usr/bin/env python
"""Static figures for the PDF report (EDA, clustering). Output: reports/figs/*.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
P, M, L, I = "#7C3AED", "#D946EF", "#C4B5FD", "#4C1D95"
plt.rcParams.update({"axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.prop_cycle": plt.cycler(color=[P, M, "#6366F1", "#F472B6", L, I]), "figure.dpi": 110, "font.size": 9})


def save(name):
    plt.tight_layout(); plt.savefig(OUT / f"{name}.png", dpi=140, bbox_inches="tight"); plt.close()


o = pd.read_csv(ROOT / "data/processed/orders_quality_checked.csv",
                parse_dates=["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"])
o["m"] = o.order_purchase_timestamp.dt.to_period("M").dt.to_timestamp()
o["late"] = o.order_delivered_customer_date > o.order_estimated_delivery_date
dl = o[o.order_delivered_customer_date.notna()]

mo = o.groupby("m").agg(n=("order_id", "size"), rev=("total_price", "sum"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(mo.index, mo.n, marker="o", color=P); ax[0].set_title("Q1  Monthly order volume (line)"); ax[0].set_ylabel("orders")
ax[1].fill_between(mo.index, mo.rev / 1e3, color=M, alpha=.5); ax[1].plot(mo.index, mo.rev / 1e3, color=M)
ax[1].set_title("Q2  Monthly product revenue (area)"); ax[1].set_ylabel("revenue (thousand BRL)")
save("eda_line_area")

st_ = o.groupby("customer_state").agg(n=("order_id", "size"), rev=("total_price", "sum"), aov=("total_price", "mean"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
t = st_.nlargest(10, "n").sort_values("n"); ax[0].barh(t.index, t.n, color=P); ax[0].set_title("Q3  Orders by state, top 10 (bar)")
pay = o.main_payment_type.value_counts(); ax[1].pie(pay, labels=pay.index, autopct="%1.1f%%", colors=[P, M, L, I], textprops={"fontsize": 8})
ax[1].set_title("Q4  Main payment method (pie)")
save("eda_bar_pie")

d = dl[dl.delivery_days.between(0, 60)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].hist(d.delivery_days, bins=60, color=P); ax[0].set_title("Q5  Delivery duration (histogram)"); ax[0].set_xlabel("days")
ax[1].boxplot([d[~d.late].delivery_days, d[d.late].delivery_days], tick_labels=["on time / early", "late"], patch_artist=True,
              boxprops=dict(facecolor=L), medianprops=dict(color=I)); ax[1].set_title("Q6  Duration, late vs on time (box)"); ax[1].set_ylabel("days")
save("eda_hist_box")

s = o[(o.total_price < 1500) & (o.total_freight < 200)].sample(6000, random_state=1)
top = st_.nlargest(10, "rev")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].scatter(s.total_price, s.total_freight, s=4, alpha=.3, color=P); k, c = np.polyfit(s.total_price, s.total_freight, 1)
ax[0].plot([0, 1500], [c, c + k * 1500], color=M); ax[0].set_title(f"Q7  Freight vs order value (scatter, r = {s[['total_price','total_freight']].corr().iloc[0,1]:.2f})")
ax[0].set_xlabel("total price (BRL)"); ax[0].set_ylabel("freight (BRL)")
ax[1].scatter(top.n, top.rev / 1e6, s=top.aov * 1.2, alpha=.6, color=M)
for sname, r in top.iterrows():
    ax[1].annotate(sname, (r.n, r.rev / 1e6), ha="center", fontsize=8)
ax[1].set_title("Q8  Top-10 states: orders vs revenue (bubble = avg order value)"); ax[1].set_xscale("log"); ax[1].set_xlabel("orders (log scale)"); ax[1].set_ylabel("revenue (million BRL)")
save("eda_scatter_bubble")

# ---- before / after preprocessing
reg = pd.read_csv(ROOT / "data/model_datasets/regression_dataset.csv")
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
x = reg.total_price; q1, q3 = x.quantile([.25, .75]); hi = q3 + 1.5 * (q3 - q1)
ax[0].hist(x, bins=80, color=P); ax[0].set_title("total_price - raw"); ax[1].hist(x.clip(upper=hi), bins=80, color=M); ax[1].set_title(f"IQR-capped at {hi:.0f}")
ax[2].hist(np.log1p(x), bins=80, color="#6366F1"); ax[2].set_title("log1p(total_price)")
save("prep_before_after")

# ---- clustering figures
cl = ROOT / "results" / "clustering"
k = pd.read_csv(cl / "k_selection.csv")
fig, ax = plt.subplots(1, 4, figsize=(12, 2.8))
for a, (c, t) in zip(ax, [("inertia", "Elbow (inertia)"), ("silhouette", "Silhouette"), ("davies_bouldin", "Davies-Bouldin"), ("calinski_harabasz", "Calinski-Harabasz")]):
    a.plot(k.k, k[c], marker="o", color=P); a.axvline(5, ls=":", color=M); a.set_title(t); a.set_xlabel("k")
save("clu_k_selection")
e8 = pd.read_csv(cl / "E08_init_comparison.csv")
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
for a, c in zip(ax, ["inertia", "n_iter"]):
    a.boxplot([e8[e8.init == i][c] for i in ["random", "k-means++"]], tick_labels=["random", "k-means++"], patch_artist=True, boxprops=dict(facecolor=L), medianprops=dict(color=I))
    a.set_title({"inertia": "E08 final inertia", "n_iter": "E08 iterations"}[c])
save("clu_e08")
sc = pd.read_csv(cl / "scatter_kmeans_5_features_iqr_capped.csv")
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for i, (seg, g) in enumerate(sc.groupby("segment")):
    ax.scatter(g.pc1, g.pc2, s=4, alpha=.5, label=seg, color=["#7C3AED", "#D946EF", "#6366F1", "#F472B6", "#C4B5FD"][i % 5])
ax.legend(markerscale=3, fontsize=7); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("K-Means++ segments on the first two principal components")
save("clu_scatter")
Zl = np.load(cl / "ward_linkage_1500.npy")
fig, ax = plt.subplots(figsize=(9, 3.2)); dendrogram(Zl, truncate_mode="lastp", p=30, ax=ax, color_threshold=0, above_threshold_color=P, no_labels=False, leaf_font_size=7)
ax.set_title("Dendrogram - Ward linkage (1,500-customer sample, truncated to 30 leaves)"); ax.set_xlabel("customers per branch"); ax.set_ylabel("merge distance")
save("clu_dendrogram")
prof = pd.read_csv(cl / "profiles_kmeans_5_features_iqr_capped.csv")
cols = ["recency", "monetary", "avg_freight_per_order", "avg_items_per_order", "frequency"]
z = (prof[cols] - prof[cols].mean()) / prof[cols].std(ddof=0)
fig, ax = plt.subplots(figsize=(7, 2.8)); im = ax.imshow(z.values, cmap="Purples", aspect="auto")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7); ax.set_yticks(range(len(prof))); ax.set_yticklabels(prof.segment, fontsize=7)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f"{prof[cols].iloc[i, j]:.1f}", ha="center", va="center", fontsize=7, color="black")
ax.set_title("Segment profiles (cell = mean in original units, colour = standardised)"); ax.grid(False)
save("clu_profiles")
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
