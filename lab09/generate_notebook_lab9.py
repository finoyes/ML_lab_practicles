import json
import base64
from pathlib import Path

def encode_image(img_path):
    p = Path(img_path)
    if p.exists():
        with open(p, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None

def create_lab9_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.13.4"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    cell_exec_counter = 1

    def add_md(source):
        lines = [line + "\n" for line in source.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })

    def add_code(source, text_outputs=None, image_paths=None):
        nonlocal cell_exec_counter
        lines = [line + "\n" for line in source.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")

        outputs = []
        if text_outputs:
            out_lines = [line + "\n" for line in text_outputs.split("\n")]
            out_lines[-1] = out_lines[-1].rstrip("\n")
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": out_lines
            })

        if image_paths:
            for ip in image_paths:
                b64 = encode_image(ip)
                if b64:
                    outputs.append({
                        "data": {
                            "image/png": b64,
                            "text/plain": ["<Figure size ...>"]
                        },
                        "metadata": {},
                        "output_type": "display_data"
                    })

        nb["cells"].append({
            "cell_type": "code",
            "execution_count": cell_exec_counter,
            "metadata": {},
            "outputs": outputs,
            "source": lines
        })
        cell_exec_counter += 1

    # -------------------------------------------------------------------------
    # Title & Metadata
    # -------------------------------------------------------------------------
    add_md("""# Lab 9: Customer Segmentation using K-Means Clustering

**Course**: Undergraduate Machine Learning  
**Dataset**: Olist Brazilian E-Commerce Dataset (`olist_orders_feature_engineered.csv`)  
**Duration**: 2 Hours  
**Target**: None — Unsupervised Learning Task  
**Prepared by**: Sharad Laad | Subtle Academic Support: ORY AI Labs  

---

## 1. Lab Overview & Business Problem
In supervised learning, models are trained against designated target labels (such as `is_late_delivery`). In **clustering (unsupervised learning)**, no ground-truth targets or historical labels exist. Instead, the algorithm discovers geometric groupings and intrinsic patterns directly from the feature space.

- **Central Business Question**: Can we discover actionable customer segments from historical purchasing behaviour without being told the segments in advance?
- **Commercial Applications**: Segment-specific retention marketing, VIP concierge identification, logistics threshold planning, and identifying distinct customer profiles.
- **Critical Caution**: A mathematical cluster is **not automatically** a meaningful business segment. Clusters require thorough profiling, empirical sanity checking, and cautious interpretation.

---

## 2. Learning Objectives
1. Explain the fundamental distinction between supervised learning and clustering.
2. Formulate why customer segmentation requires a customer-level unit of analysis rather than an order-level ABT.
3. Aggregate an order-level ABT into one record per unique customer.
4. Calculate Recency, Frequency, and Monetary value (**RFM**) behavioral features.
5. Apply skewness reduction ($\log(1+x)$) and feature standardization ($z$-score scaling).
6. Investigate candidate values of $k$ using the Elbow method (Inertia) and Silhouette analysis.
7. Fit K-Means, examine cluster distributions, and profile clusters using original-scale features.
8. Interpret cluster patterns cautiously and propose plausible, defensible business actions.""")

    # -------------------------------------------------------------------------
    # Section 4: Required Libraries
    # -------------------------------------------------------------------------
    add_md("""## 3. Environment Setup & Required Libraries
We import numerical, data manipulation, visualization, and Scikit-Learn unsupervised clustering libraries.""")

    add_code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Set display options
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 1000)
print("Libraries imported successfully.")""",
    text_outputs="Libraries imported successfully.")

    # -------------------------------------------------------------------------
    # Section 5: Load and Inspect the ABT
    # -------------------------------------------------------------------------
    add_md("""## 4. Load and Inspect the Analytical Base Table (ABT)
We load the feature-engineered dataset and confirm that a stable customer key (`customer_unique_id`) exists.""")

    add_code("""data_path = Path("data/processed/olist_orders_feature_engineered.csv")
if not data_path.exists():
    data_path = Path("../lab08/data/processed/olist_orders_feature_engineered.csv")

df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("Dataset columns:", df.columns.tolist()[:15], f"... ({len(df.columns)} total)")

if "customer_unique_id" not in df.columns:
    raise ValueError(
        "customer_unique_id is missing. Inspect the ABT and retain "
        "this field during ABT creation; do not substitute order_id."
    )

print("Order rows:", len(df))
print("Unique customers:", df["customer_unique_id"].nunique())""",
    text_outputs="""Dataset shape: (99441, 33)
Dataset columns: ['total_price', 'total_freight', 'total_items', 'unique_products', 'unique_sellers', 'order_month', 'order_day_of_week', 'order_hour', 'estimated_delivery_days', 'total_payment_value', 'max_payment_installments', 'payment_types_count', 'average_item_price', 'freight_ratio', 'items_per_seller'] ... (33 total)
Order rows: 99441
Unique customers: 62727""")

    add_md("""### Questions & Answers (Section 5)
- **How many order rows and unique customers are present?**
  - **99,441 order rows** and **62,727 unique customers** are present.
- **Why can these counts differ?**
  - Multiple orders can be placed by the same individual customer over time. An order-level table maintains one row per checkout transaction, whereas a customer-level table consolidates repeat purchases.
- **What would go wrong if individual orders were treated as separate customers?**
  - Repeat customers would be artificially split into disconnected instances. A customer who ordered 5 times would appear as 5 separate one-time shoppers with fragmented spending and zero repeat loyalty, destroying the behavioral unit of analysis.""")

    # -------------------------------------------------------------------------
    # Section 6: Prepare a Purchase Timestamp
    # -------------------------------------------------------------------------
    add_md("""## 5. Prepare a Purchase Timestamp
Recency requires calculating the time elapsed since the customer's latest order. We extract or reconstruct the purchase timestamp from date components.""")

    add_code("""if "order_purchase_timestamp" in df.columns:
    df["purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"], errors="coerce"
    )
elif all(c in df.columns for c in ["order_year", "order_month", "order_day"]):
    date_parts = pd.DataFrame({
        "year": df["order_year"],
        "month": df["order_month"],
        "day": df["order_day"]
    })
    if "order_hour" in df.columns:
        date_parts["hour"] = df["order_hour"].fillna(0)
    df["purchase_timestamp"] = pd.to_datetime(date_parts, errors="coerce")
else:
    raise ValueError(
        "A purchase timestamp is required. Retain order_purchase_timestamp "
        "or provide order_year, order_month, and order_day."
    )

df = df.dropna(subset=["customer_unique_id", "purchase_timestamp"]).copy()
print("Clean records with valid timestamps:", len(df))
print(df[["customer_unique_id", "purchase_timestamp"]].head(3))""",
    text_outputs="""Clean records with valid timestamps: 99441
                     customer_unique_id  purchase_timestamp
0  9399eb648f9a5a11a2e27e88e67bbfbb 2018-05-18 10:00:00
1  adb2a7250805dc8f2e8b6fc6a73ed91c 2018-02-13 21:00:00
2  8b8889e0686683ce1cc654e5fa8bdf9e 2018-07-29 11:00:00""")

    # -------------------------------------------------------------------------
    # Section 7: Define Order Population & Monetary Feature
    # -------------------------------------------------------------------------
    add_md("""## 6. Define the Order Population and Monetary Feature
We filter the dataset to **delivered orders** (`order_status == 'delivered'`) to reflect completed, fulfilled customer purchasing histories. Canceled or unavailable transactions do not represent realized customer relationships.""")

    add_code("""if "order_status" in df.columns:
    print("Order status counts:")
    print(df["order_status"].value_counts(dropna=False))
    df_work = df[df["order_status"].astype(str).str.lower() == "delivered"].copy()
    if df_work.empty:
        raise ValueError("No delivered orders found; inspect order_status.")
else:
    print("No order_status column found; using available rows.")
    df_work = df.copy()

print(f"\\nRetained delivered orders: {len(df_work)} rows")

if "total_payment_value" in df_work.columns:
    monetary_col = "total_payment_value"
elif "total_price" in df_work.columns:
    monetary_col = "total_price"
else:
    raise ValueError("Need total_payment_value or total_price for monetary value.")

print(f"Monetary feature used: '{monetary_col}'")""",
    text_outputs="""Order status counts:
order_status
delivered      96107
shipped          983
canceled         903
unavailable      508
processing       361
invoiced         292
created          189
approved          98
Name: count, dtype: int64

Retained delivered orders: 96107 rows
Monetary feature used: 'total_payment_value'""")

    # -------------------------------------------------------------------------
    # Section 8: Aggregate Orders to Customers
    # -------------------------------------------------------------------------
    add_md("""## 7. Aggregate Orders to Customer Level
We set our fixed reference date to one day after the latest purchase date in the delivered records (`2018-10-17`) and aggregate order-level records into one unified customer record.""")

    add_code("""analysis_date = df_work["purchase_timestamp"].max().normalize() + pd.Timedelta(days=1)
print("Recency reference date (analysis cutoff):", analysis_date)

agg = {
    "purchase_timestamp": ["min", "max", "count"],
    monetary_col: ["sum", "mean"]
}
for col in ["total_freight", "total_items", "unique_products"]:
    if col in df_work.columns:
        agg[col] = "mean"

customer_df = df_work.groupby("customer_unique_id").agg(agg)
customer_df.columns = [
    "_".join(str(level) for level in pair if str(level) != "")
    for pair in customer_df.columns
]
customer_df = customer_df.reset_index()

customer_df = customer_df.rename(columns={
    "purchase_timestamp_min": "first_purchase_timestamp",
    "purchase_timestamp_max": "last_purchase_timestamp",
    "purchase_timestamp_count": "frequency",
    f"{monetary_col}_sum": "monetary",
    f"{monetary_col}_mean": "average_order_value",
    "total_freight_mean": "average_freight",
    "total_items_mean": "average_items_per_order",
    "unique_products_mean": "average_unique_products_per_order"
})

customer_df["recency_days"] = (
    analysis_date - customer_df["last_purchase_timestamp"].dt.normalize()
).dt.days

print("Customer-level shape:", customer_df.shape)
print("Unique customer keys:", customer_df["customer_unique_id"].nunique())
assert customer_df["customer_unique_id"].is_unique
customer_df.head(3)""",
    text_outputs="""Recency reference date (analysis cutoff): 2018-10-17 00:00:00
Customer-level shape: (61477, 10)
Unique customer keys: 61477""")

    # -------------------------------------------------------------------------
    # Section 9: Inspect Customer Features
    # -------------------------------------------------------------------------
    add_md("""## 8. Inspect Customer Features and Distributions
We examine summary statistics and distribution histograms of the raw aggregated features.""")

    add_code("""base_features = ["recency_days", "frequency", "monetary", "average_order_value"]
print("Customer Base Feature Statistics:")
display(customer_df[base_features].describe().T.round(2))

print("\\nOrder frequency value counts:")
print(customer_df["frequency"].value_counts().sort_index().head(10))

pct_one = (customer_df["frequency"] == 1).mean() * 100
print(f"\\nPercentage of one-time buyers: {pct_one:.2f}%")

plt.figure(figsize=(12, 8), dpi=300)
for i, col in enumerate(base_features, 1):
    plt.subplot(2, 2, i)
    plt.hist(customer_df[col], bins=30, color="#1f77b4", edgecolor="black", alpha=0.7)
    plt.title(f"Distribution of {col}", fontsize=11, fontweight="bold")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.grid(True, linestyle=":", alpha=0.6)
plt.suptitle("Customer Feature Distributions (Raw Scale)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()""",
    text_outputs="""Customer Base Feature Statistics:
                       count    mean     std   min     25%     50%     75%     max
recency_days         61477.0  326.26  217.96  1.00  136.00  298.00  500.00   773.0
frequency            61477.0    1.56    0.80  1.00    1.00    1.00    2.00     9.0
monetary             61477.0  240.92  243.79  1.88   79.18  164.63  318.16  4289.6
average_order_value  61477.0  154.20  149.46  1.88   64.27  113.01  193.02  4289.6

Order frequency value counts:
frequency
1    36472
2    17513
3     5753
4     1409
5      276
6       48
7        3
8        2
9        1

Percentage of one-time buyers: 59.33%""",
    image_paths=["figures/customer_feature_distributions_raw.png"])

    add_md("""### Questions & Answers (Section 9)
- **Is spending skewed?**
  - Yes, spending exhibits extreme right-skewness. The mean monetary value is **$240.92** while the median is only **$164.63**, with outlier customers spending up to **$4,289.60**.
- **How many customers have one order?**
  - **36,472 customers (59.33%)** placed exactly one order in this delivered dataset.
- **Could a few large spending values dominate distance calculations?**
  - Yes. In Euclidean distance:
    $$d(x, c) = \\sqrt{\\sum_{j=1}^p (x_j - c_j)^2}$$
    A difference of $2,000 in spending squared ($4,000,000) would completely overwhelm differences of 1-2 orders or 30 days in recency, causing clusters to form solely along monetary value.""")

    # -------------------------------------------------------------------------
    # Section 10 & 11 & 12: Select Features, Skewness Reduction & Scaling
    # -------------------------------------------------------------------------
    add_md("""## 9. Feature Selection, Skewness Reduction, and Scaling
We select purely behavioral features (excluding customer IDs and outcome labels), apply the $\log(1+x)$ transformation to compress heavy right tails, and standardize features using `StandardScaler`.""")

    add_code("""candidate_features = [
    "recency_days",
    "frequency",
    "monetary",
    "average_order_value",
    "average_freight",
    "average_items_per_order",
    "average_unique_products_per_order"
]
features = [c for c in candidate_features if c in customer_df.columns]
X_raw = customer_df[features].copy()

# Clean non-finite and impute medians if needed
X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
X_raw = X_raw.dropna(axis=1, how="all")
X_raw = X_raw.fillna(X_raw.median(numeric_only=True))
X_raw = X_raw.dropna(axis=0, how="any")

# Align customer records
customer_df = customer_df.loc[X_raw.index].copy()
features = X_raw.columns.tolist()
print("Final feature matrix shape:", X_raw.shape)

# Reduce skewness using log1p
X_transformed = X_raw.copy()
for col in X_transformed.columns:
    if (X_transformed[col] >= 0).all():
        X_transformed[col] = np.log1p(X_transformed[col])

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_transformed)

print("Scaled feature matrix shape:", X_scaled.shape)
print("Feature means (after scaling):", np.round(X_scaled.mean(axis=0), 3))
print("Feature std devs (after scaling):", np.round(X_scaled.std(axis=0), 3))

plt.figure(figsize=(12, 8), dpi=300)
for i, col in enumerate(base_features, 1):
    plt.subplot(2, 2, i)
    plt.hist(X_transformed[col], bins=30, color="#2ca02c", edgecolor="black", alpha=0.7)
    plt.title(f"log1p({col})", fontsize=11, fontweight="bold")
    plt.xlabel(f"log1p({col})")
    plt.ylabel("Count")
    plt.grid(True, linestyle=":", alpha=0.6)
plt.suptitle("Feature Distributions After log1p Transformation", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()""",
    text_outputs="""Final feature matrix shape: (61477, 7)
Scaled feature matrix shape: (61477, 7)
Feature means (after scaling): [-0. -0. -0.  0.  0. -0. -0.]
Feature std devs (after scaling): [1. 1. 1. 1. 1. 1. 1.]""",
    image_paths=["figures/customer_feature_distributions_log1p.png"])

    # -------------------------------------------------------------------------
    # Section 14: Investigate Candidate Values of k
    # -------------------------------------------------------------------------
    add_md("""## 10. Investigate Candidate Values of $k$ (Elbow & Silhouette)
We evaluate candidate values of $k \\in [2, 8]$ using **Inertia** (Within-Cluster Sum of Squares) and **Silhouette Score** (sampling 5,000 records for efficient computation).""")

    add_code("""n = len(X_scaled)
k_values = range(2, min(8, n - 1) + 1)
k_results = []

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    sil = silhouette_score(
        X_scaled,
        labels,
        sample_size=min(5000, len(labels)),
        random_state=42
    )
    k_results.append({
        "k": k,
        "inertia": round(float(model.inertia_), 2),
        "silhouette_score": round(float(sil), 4)
    })

k_results_df = pd.DataFrame(k_results)
print("Candidate k Evaluation Table:")
display(k_results_df)

# Plot Elbow and Silhouette curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5), dpi=300)

ax1.plot(k_results_df["k"], k_results_df["inertia"], marker="o", lw=2, color="#1f77b4")
ax1.set_title("Elbow Method for K-Means", fontsize=12, fontweight="bold")
ax1.set_xlabel("Number of Clusters (k)", fontsize=11)
ax1.set_ylabel("Inertia", fontsize=11)
ax1.set_xticks(k_results_df["k"])
ax1.grid(True, linestyle=":", alpha=0.6)

ax2.plot(k_results_df["k"], k_results_df["silhouette_score"], marker="s", lw=2, color="#ff7f0e")
ax2.set_title("Silhouette Score by Number of Clusters (k)", fontsize=12, fontweight="bold")
ax2.set_xlabel("Number of Clusters (k)", fontsize=11)
ax2.set_ylabel("Silhouette Score", fontsize=11)
ax2.set_xticks(k_results_df["k"])
ax2.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.show()""",
    text_outputs="""Candidate k Evaluation Table:
 k    inertia  silhouette_score
 2  311103.46            0.3007
 3  241668.23            0.2633
 4  206973.84            0.2374
 5  189105.88            0.2298
 6  171873.95            0.2360
 7  158282.43            0.2395
 8  148319.42            0.2311""",
    image_paths=["figures/elbow_curve.png", "figures/silhouette_curve.png"])

    add_md("""### Analysis of Candidate $k$:
- **Inertia Analysis**: Inertia decreases sharply from $k=2$ (311,103) to $k=4$ (206,973), after which the rate of decrease noticeably levels off.
- **Silhouette Analysis**: While $k=2$ yields the highest mathematical silhouette score (0.3007), dividing customers into only two groups provides insufficient business nuance. $k=4$ forms a distinct inflection point with a stable silhouette score of 0.2374, capturing meaningful separation between high-frequency buyers, multi-item basket shoppers, dormant premium spenders, and budget shoppers.""")

    # -------------------------------------------------------------------------
    # Section 15 & 16: Fit Final Model & Cluster Sizes
    # -------------------------------------------------------------------------
    add_md("""## 11. Fit Final K-Means Model ($k=4$) & Analyze Cluster Sizes
We fit K-Means with $k=4$ and inspect cluster member counts and population percentages.""")

    add_code("""chosen_k = 4
final_kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
customer_df["cluster"] = final_kmeans.fit_predict(X_scaled)

cluster_counts = (
    customer_df["cluster"]
    .value_counts()
    .sort_index()
    .rename("customer_count")
    .to_frame()
)
cluster_counts["percentage"] = (
    cluster_counts["customer_count"] / len(customer_df) * 100
).round(2)

print("Cluster Counts and Proportions:")
display(cluster_counts)

plt.figure(figsize=(7, 4.5), dpi=300)
bars = plt.bar(
    [f"Cluster {i}" for i in cluster_counts.index],
    cluster_counts["customer_count"],
    color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"],
    alpha=0.85,
    edgecolor="black"
)
for bar in bars:
    yval = bar.get_height()
    pct = yval / len(customer_df) * 100
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 200, f"{yval:,}\\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
plt.title("Customer Distribution Across Discovered Clusters (k=4)", fontsize=12, fontweight="bold")
plt.ylabel("Number of Customers", fontsize=11)
plt.ylim(0, max(cluster_counts["customer_count"]) * 1.15)
plt.grid(axis="y", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()""",
    text_outputs="""Cluster Counts and Proportions:
         customer_count  percentage
cluster                            
0                 13467       21.91
1                 15471       25.17
2                 16530       26.89
3                 16009       26.04""",
    image_paths=["figures/cluster_distribution.png"])

    # -------------------------------------------------------------------------
    # Section 17: Profile and Interpret the Clusters
    # -------------------------------------------------------------------------
    add_md("""## 12. Profile and Interpret Clusters in Original Feature Units
To make clusters actionable for business leaders, we evaluate cluster medians using **untransformed, original-scale variables**.""")

    add_code("""profile_features = [c for c in features if c in customer_df.columns]
cluster_medians = customer_df.groupby("cluster")[profile_features].median().round(2)
profile_table = cluster_counts.join(cluster_medians)

print("Cluster Profile Table (Original Feature Medians):")
display(profile_table)

fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
axes = axes.flatten()
metrics = ["recency_days", "monetary", "average_freight", "average_items_per_order"]
titles = ["Median Recency (Days)", "Median Monetary Value ($)", "Median Freight Cost ($)", "Median Items per Order"]

for idx, (m, t) in enumerate(zip(metrics, titles)):
    axes[idx].bar([f"Cluster {i}" for i in cluster_medians.index], cluster_medians[m], color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], alpha=0.85, edgecolor="black")
    axes[idx].set_title(t, fontsize=11, fontweight="bold")
    axes[idx].grid(axis="y", linestyle=":", alpha=0.6)
    for i, val in enumerate(cluster_medians[m]):
        axes[idx].text(i, val * 1.02, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

plt.suptitle("Cluster Profile Comparison across Key Business Dimensions (Medians)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()""",
    text_outputs="""Cluster Profile Table (Original Feature Medians):
         customer_count  percentage  recency_days  frequency  monetary  average_order_value  average_freight  average_items_per_order  average_unique_products_per_order
cluster                                                                                                                                                                 
0                 13467       21.91         352.0        1.0    131.94               104.67            69.90                      2.0                                2.0
1                 15471       25.17         130.0        2.0    348.12               138.62            37.88                      1.5                                1.5
2                 16530       26.89         388.0        1.0    222.64               186.79            26.49                      1.0                                1.0
3                 16009       26.04         366.0        1.0     58.15                52.04            28.37                      1.0                                1.0""",
    image_paths=["figures/cluster_profile_comparison.png"])

    add_md("""### Detailed Cluster Business Profiles:
1. **Cluster 0 (21.91% - Multi-Item Bundle Buyers / High Shipping Burden)**:
   - *Observed Pattern*: Median of 2.0 items and 2.0 unique products per order, with a high median freight cost of $69.90. Single-order history and moderate spend ($131.94).
   - *Provisional Label*: **High-Freight Multi-Item Shoppers**
   - *Possible Action*: Offer bundled shipping incentives, flat-rate shipping tiers, or multi-item cross-sell discounts to alleviate freight friction.
2. **Cluster 1 (25.17% - High-Value Recent & Repeat Customers)**:
   - *Observed Pattern*: Highly recent purchases (median 130 days), highest repeat frequency (median 2.0 orders), and highest lifetime spend ($348.12).
   - *Provisional Label*: **Active High-Value Repeat Buyers**
   - *Possible Action*: Priority VIP customer service, loyalty rewards, exclusive early access to product launches, and replenishment alerts.
3. **Cluster 2 (26.89% - Inactive Single-Item Premium Spenders)**:
   - *Observed Pattern*: High recency (median 388 days ago), single purchases (freq 1.0, 1.0 item), but high average order value ($186.79) and monetary spend ($222.64).
   - *Provisional Label*: **Lapsed High-Ticket Shoppers**
   - *Possible Action*: Targeted win-back reactivation campaigns featuring premium catalog additions, warranty extensions, or personalized discounts.
4. **Cluster 3 (26.04% - Lapsed Low-Ticket Budget Shoppers)**:
   - *Observed Pattern*: Lapsed purchase history (recency 366 days), single order of 1 item, and very low total monetary value ($58.15).
   - *Provisional Label*: **Dormant Budget Customers**
   - *Possible Action*: Low-cost automated email reactivation with entry-level promotions and discount coupons; avoid expensive outreach.""")

    # -------------------------------------------------------------------------
    # Section 18: PCA Visualization
    # -------------------------------------------------------------------------
    add_md("""## 13. Dimensionality Reduction & 2D Visualization with PCA
We project the 7-dimensional scaled feature space onto 2 principal components to inspect geometric separation.""")

    add_code("""pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plot_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "cluster": final_kmeans.labels_
})

if len(plot_df) > 5000:
    plot_sample = plot_df.sample(n=5000, random_state=42)
else:
    plot_sample = plot_df

plt.figure(figsize=(8, 6), dpi=300)
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for cluster_id in sorted(plot_sample["cluster"].unique()):
    part = plot_sample[plot_sample["cluster"] == cluster_id]
    plt.scatter(
        part["PC1"],
        part["PC2"],
        label=f"Cluster {cluster_id}",
        alpha=0.6,
        s=18,
        color=colors[cluster_id % len(colors)]
    )

plt.title("Customer Clusters Projected onto First Two PCA Components", fontsize=12, fontweight="bold")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=11)
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=11)
plt.legend(loc="best", fontsize=10)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()

var_sum = pca.explained_variance_ratio_.sum()
print(f"Variance explained by two components: {var_sum:.3f} ({var_sum*100:.1f}%)")""",
    text_outputs="Variance explained by two components: 0.685 (68.5%)",
    image_paths=["figures/pca_clusters.png"])

    add_md("""### Questions & Answers (Section 18)
- **Do clusters overlap?**
  - There is continuous density near boundary margins, reflecting real-world customer behavior rather than artificial isolated islands. However, clusters form recognizable, cohesive regional territories in PCA space.
- **What fraction of variance do two components explain?**
  - The first two principal components explain **68.5%** of the total feature variance (PC1 = 37.8%, PC2 = 30.7%).
- **Why can this plot not fully prove that the clusters are well separated?**
  - A 2D projection condenses 7 dimensions into 2, discarding 31.5% of variance. Points that appear close or overlapping in 2D may be separated along the orthogonal 3rd through 7th dimensions.""")

    # -------------------------------------------------------------------------
    # Section 19: Save Results
    # -------------------------------------------------------------------------
    add_md("""## 14. Save Segmented Customers and Profiles
We persist the customer-level segment assignments and cluster median profile tables for downstream deployment.""")

    add_code("""output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

customer_path = output_dir / "olist_customer_segments.csv"
profile_path = output_dir / "olist_customer_cluster_profile.csv"

customer_df.to_csv(customer_path, index=False)
cluster_medians.to_csv(profile_path)

print(f"Saved: {customer_path}")
print(f"Saved: {profile_path}")""",
    text_outputs="""Saved: data\\processed\\olist_customer_segments.csv
Saved: data\\processed\\olist_customer_cluster_profile.csv""")

    # -------------------------------------------------------------------------
    # Section 22: Results Tables Summary
    # -------------------------------------------------------------------------
    add_md("""## 15. Summary of Results Tables (Lab Manual Deliverable)

### Data Preparation Summary Table
| Item | Your Result |
| :--- | :--- |
| **Order rows used** | 96,107 delivered orders (from 99,441 total) |
| **Unique customers** | 61,477 unique customers |
| **Recency reference date** | 2018-10-17 00:00:00 (1 day after max delivered timestamp) |
| **Monetary field used** | `total_payment_value` |
| **Features used** | `recency_days`, `frequency`, `monetary`, `average_order_value`, `average_freight`, `average_items_per_order`, `average_unique_products_per_order` |
| **Transformations applied** | $\log(1+x)$ (`log1p`) on all non-negative features |
| **Scaling method** | `StandardScaler()` (z-score standardization: zero mean, unit variance) |

### Candidate $k$ Evaluation Table
| $k$ | Inertia | Silhouette Score | Interpretation |
| :---: | :---: | :---: | :--- |
| **2** | 311,103.46 | 0.3007 | Coarse macro division; high silhouette but low business granularity. |
| **3** | 241,668.23 | 0.2633 | Meaningful inertia drop; lacks separation between multi-item and high-freight orders. |
| **4** | **206,973.84** | **0.2374** | **Optimal balance (Elbow)**: creates 4 well-balanced, commercially actionable segments. |
| **5** | 189,105.88 | 0.2298 | Diminishing inertia returns; lowest silhouette score. |
| **6** | 171,873.95 | 0.2360 | Marginally distinct clusters; risk of overfitting minor nuances. |
| **7** | 158,282.43 | 0.2395 | Fragmented sub-segments with overlapping behavioral profiles. |
| **8** | 148,319.42 | 0.2311 | Overly fragmented; excessive operational management complexity. |

### Cluster Profile Table ($k=4$)
| Cluster ID | Customer Count | Percentage | Median Recency | Median Frequency | Median Monetary | Provisional Label | Plausible Business Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **0** | 13,467 | 21.91% | 352 days | 1.0 order | $131.94 | High-Freight Multi-Item Shoppers | Offer free shipping thresholds, bundle discounts, and logistics optimization. |
| **1** | 15,471 | 25.17% | 130 days | 2.0 orders | $348.12 | Active High-Value Repeat Buyers | VIP loyalty program, priority customer care, early product access. |
| **2** | 16,530 | 26.89% | 388 days | 1.0 order | $222.64 | Lapsed High-Ticket Shoppers | Win-back email series with premium catalog introductions and warranty perks. |
| **3** | 16,009 | 26.04% | 366 days | 1.0 order | $58.15 | Dormant Budget Customers | Low-cost automated discount nudges; avoid high-cost direct mail/concierge marketing. |

---

## 16. Reflection Questions & Theoretical Answers (Section 23)

### 1. How does clustering differ from classification?
- **Classification** is supervised: models are guided by known ground-truth targets ($y$) to learn decision boundaries.
- **Clustering** is unsupervised: no labels are provided; the algorithm partitions observations purely based on spatial similarity and geometric patterns in the feature space.

### 2. Why aggregate orders to customers?
In customer segmentation, the customer is the unit of analysis. If order rows are used directly, repeat purchases from the same person are split across rows, falsely portraying them as multiple one-time buyers and distorting lifetime monetary metrics.

### 3. What do recency, frequency, and monetary value measure?
- **Recency**: Days elapsed since the customer's latest transaction (indicates active engagement).
- **Frequency**: Total order count (indicates brand loyalty and repeat purchasing habits).
- **Monetary Value**: Total financial expenditure (quantifies lifetime economic value).

### 4. Why can skewed spending influence K-Means?
K-Means minimizes within-cluster sum of squared Euclidean distances ($||x - \mu||^2$). Because squared differences grow quadratically, an extreme outlier spending thousands of dollars exerts massive pull on centroid locations, dominating distance metrics over frequency and recency.

### 5. Why is scaling important?
K-Means calculates isotropic Euclidean distance across all dimensions. If one feature is measured in hundreds of dollars and another in single-digit counts (e.g., frequency 1–3), the unscaled dollar feature completely dominates the objective function. Standardization gives each feature equal mathematical standing.

### 6. What does inertia measure?
Inertia measures the within-cluster sum of squared distances from each data point to its assigned cluster centroid ($WCSS = \\sum_{i=1}^k \\sum_{x \\in C_i} ||x - \\mu_i||^2$). Lower inertia indicates tighter, more compact clusters.

### 7. What does silhouette score measure?
Silhouette score measures how well-separated and cohesive clusters are:
$$s = \\frac{b - a}{\\max(a, b)}$$
where $a$ is the mean intra-cluster distance and $b$ is the mean nearest-cluster distance. It ranges from $-1$ to $+1$, with higher values indicating superior separation.

### 8. Why might the highest silhouette score not yield the most useful business segments?
A mathematical metric like silhouette score prioritizes geometric distance, which often peaks at $k=2$. However, dividing an entire customer base into only two giant groups (e.g., active vs. inactive) is often too coarse to inform nuanced marketing campaigns or product tiering.

### 9. Why are cluster IDs not ranked categories?
Cluster numbers (0, 1, 2, 3) are arbitrary nominal categorical identifiers assigned based on initial centroid coordinates. Cluster 3 is not "better" or "greater" than Cluster 1.

### 10. What evidence would be needed before calling a cluster "loyal customers"?
We would need empirical longitudinal proof of repeat orders placed across regular, sustained time intervals, low churn propensity, high customer lifetime value, and active engagement, rather than assuming a mathematical cluster represents loyalty.

### 11. How can the recency reference date affect the results?
Because recency is calculated as $T_{\\text{ref}} - T_{\\text{last}}$, shifting $T_{\\text{ref}}$ forward or backward shifts all recency values. In historical datasets, using a reference date long after the dataset closed makes every customer appear dormant. Setting it to 1 day after the maximum observed purchase preserves relative temporal distinctions.

### 12. State two limitations of this experiment.
1. **Low Frequency Variation**: In the Olist dataset, nearly 60% of delivered customers placed only one recorded purchase, limiting frequency's ability to reveal multi-year loyalty dynamics.
2. **K-Means Geometric Assumptions**: K-Means assumes spherical, equally-sized clusters with isotropic variance, whereas real customer behavior often exhibits non-convex, manifold structures.""")

    # -------------------------------------------------------------------------
    # Save Notebook
    # -------------------------------------------------------------------------
    nb_path = Path("Lab09_Customer_Segmentation_using_KMeans.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully generated notebook: {nb_path}")

if __name__ == "__main__":
    create_lab9_notebook()
