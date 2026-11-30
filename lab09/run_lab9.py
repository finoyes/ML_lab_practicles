import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Ensure output directories exist
os.makedirs("figures", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

def main():
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(str(msg))

    log("=" * 80)
    log("LAB 09: CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING")
    log("=" * 80)

    # -------------------------------------------------------------------------
    # Section 4 & 5: Load and Inspect the ABT
    # -------------------------------------------------------------------------
    data_path = Path("data/processed/olist_orders_feature_engineered.csv")
    if not data_path.exists():
        data_path = Path("../lab08/data/processed/olist_orders_feature_engineered.csv")

    df = pd.read_csv(data_path)
    log(f"\n[Section 5] Loaded dataset from: {data_path}")
    log(f"Dataset shape: {df.shape}")
    log(f"Dataset columns: {df.columns.tolist()[:15]}... ({len(df.columns)} total)")

    if "customer_unique_id" not in df.columns:
        raise ValueError(
            "customer_unique_id is missing. Inspect the ABT and retain "
            "this field during ABT creation; do not substitute order_id."
        )

    order_rows = len(df)
    unique_cust = df["customer_unique_id"].nunique()
    log(f"\nOrder rows: {order_rows}")
    log(f"Unique customers: {unique_cust}")

    log("\n[Section 5 Questions & Answers]:")
    log(f"Q1: How many order rows and unique customers are present?")
    log(f"A1: {order_rows} order rows and {unique_cust} unique customers.")
    log(f"Q2: Why can these counts differ?")
    log(f"A2: Multiple orders can be placed by the same customer over time. Hence, order count >= unique customer count.")
    log(f"Q3: What would go wrong if individual orders were treated as separate customers?")
    log(f"A3: Repeat purchasing behaviour would be split across multiple rows, falsifying customer frequency and distorting total lifetime spend per customer.")

    # -------------------------------------------------------------------------
    # Section 6: Prepare a Purchase Timestamp
    # -------------------------------------------------------------------------
    if "order_purchase_timestamp" in df.columns:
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
    log(f"\n[Section 6] Purchase timestamp prepared. Records after timestamp cleanup: {len(df)}")

    # -------------------------------------------------------------------------
    # Section 7: Define the Order Population and Monetary Feature
    # -------------------------------------------------------------------------
    if "order_status" in df.columns:
        status_counts = df["order_status"].value_counts(dropna=False)
        log("\n[Section 7] Order status counts:")
        log(status_counts.to_string())
        df_work = df[df["order_status"].astype(str).str.lower() == "delivered"].copy()
        if df_work.empty:
            raise ValueError("No delivered orders found; inspect order_status.")
        log(f"Retained delivered orders: {len(df_work)} rows")
    else:
        log("\n[Section 7] No order_status column found; using all available rows.")
        df_work = df.copy()

    if "total_payment_value" in df_work.columns:
        monetary_col = "total_payment_value"
    elif "total_price" in df_work.columns:
        monetary_col = "total_price"
    else:
        raise ValueError("Need total_payment_value or total_price for monetary value.")

    log(f"Monetary feature selected: '{monetary_col}'")

    # -------------------------------------------------------------------------
    # Section 8: Aggregate Orders to Customers
    # -------------------------------------------------------------------------
    analysis_date = df_work["purchase_timestamp"].max().normalize() + pd.Timedelta(days=1)
    log(f"\n[Section 8] Recency reference date (cutoff): {analysis_date}")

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

    log(f"Customer-level shape: {customer_df.shape}")
    log(f"Unique customer keys: {customer_df['customer_unique_id'].nunique()}")
    assert customer_df["customer_unique_id"].is_unique, "Customer IDs must be unique!"

    # -------------------------------------------------------------------------
    # Section 9: Inspect the Customer Features
    # -------------------------------------------------------------------------
    base_features = ["recency_days", "frequency", "monetary", "average_order_value"]
    log("\n[Section 9] Summary statistics of base customer features:")
    log(customer_df[base_features].describe().T.round(2).to_string())

    freq_counts = customer_df["frequency"].value_counts().sort_index().head(10)
    log("\nOrder frequency counts (Top 10):")
    log(freq_counts.to_string())

    pct_one_order = (customer_df["frequency"] == 1).mean() * 100
    log(f"Percentage of customers with only 1 order: {pct_one_order:.2f}%")

    # Plot customer feature distributions before transformation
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
    plt.savefig("figures/customer_feature_distributions_raw.png")
    plt.close()

    log("\n[Section 9 Questions & Answers]:")
    log("Q1: Is spending skewed?")
    log(f"A1: Yes, extremely right-skewed. Monetary mean is ${customer_df['monetary'].mean():.2f} while median is ${customer_df['monetary'].median():.2f}, with maximum reaching ${customer_df['monetary'].max():.2f}.")
    log(f"Q2: How many customers have one order?")
    log(f"A2: {(customer_df['frequency'] == 1).sum():,} customers ({pct_one_order:.2f}% of the population).")
    log("Q3: Could a few large spending values dominate distance calculations?")
    log("A3: Absolutely. Without skewness reduction, Euclidean distances would be almost entirely governed by high spenders and outlier purchases.")

    # -------------------------------------------------------------------------
    # Section 10: Select Clustering Features & Clean
    # -------------------------------------------------------------------------
    candidate_features = [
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

    log(f"\n[Section 10] Features selected for clustering: {features}")
    log("Missing values check before cleaning:")
    log(X_raw.isna().sum().to_string())

    X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
    X_raw = X_raw.dropna(axis=1, how="all")
    X_raw = X_raw.fillna(X_raw.median(numeric_only=True))
    X_raw = X_raw.dropna(axis=0, how="any")

    # Align customer records with rows retained in X_raw
    customer_df = customer_df.loc[X_raw.index].copy()
    features = X_raw.columns.tolist()
    log(f"Final feature matrix shape: {X_raw.shape}")

    # -------------------------------------------------------------------------
    # Section 11: Reduce Skewness Where Appropriate (log1p)
    # -------------------------------------------------------------------------
    X_transformed = X_raw.copy()
    log_transformed_cols = []
    for col in X_transformed.columns:
        if (X_transformed[col] >= 0).all():
            X_transformed[col] = np.log1p(X_transformed[col])
            log_transformed_cols.append(col)

    log(f"\n[Section 11] Features transformed with log1p(x): {log_transformed_cols}")

    # Plot customer feature distributions after log1p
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
    plt.savefig("figures/customer_feature_distributions_log1p.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Section 12: Scale the Features (StandardScaler)
    # -------------------------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_transformed)

    log(f"\n[Section 12] Scaled feature matrix shape: {X_scaled.shape}")
    log(f"Feature means (after scaling): {np.round(X_scaled.mean(axis=0), 3)}")
    log(f"Feature standard deviations:   {np.round(X_scaled.std(axis=0), 3)}")

    # -------------------------------------------------------------------------
    # Section 14: Investigate Candidate Values of k
    # -------------------------------------------------------------------------
    n = len(X_scaled)
    if n < 3:
        raise ValueError("At least 3 customers are required.")

    k_values = range(2, min(8, n - 1) + 1)
    k_results = []

    log("\n[Section 14] Investigating candidate values of k (2 to 8)...")
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        silhouette = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(5000, len(labels)),
            random_state=42
        )
        k_results.append({
            "k": k,
            "inertia": round(float(model.inertia_), 2),
            "silhouette_score": round(float(silhouette), 4)
        })

    k_results_df = pd.DataFrame(k_results)
    log("\nClustering Evaluation by k:")
    log(k_results_df.to_string(index=False))

    # Plot Elbow Curve
    plt.figure(figsize=(7, 4.5), dpi=300)
    plt.plot(k_results_df["k"], k_results_df["inertia"], marker="o", lw=2, color="#1f77b4")
    plt.title("Elbow Method for K-Means (Inertia vs k)", fontsize=12, fontweight="bold")
    plt.xlabel("Number of Clusters (k)", fontsize=11)
    plt.ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=11)
    plt.xticks(k_results_df["k"])
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("figures/elbow_curve.png")
    plt.close()

    # Plot Silhouette Curve
    plt.figure(figsize=(7, 4.5), dpi=300)
    plt.plot(k_results_df["k"], k_results_df["silhouette_score"], marker="s", lw=2, color="#ff7f0e")
    plt.title("Silhouette Score by Number of Clusters (k)", fontsize=12, fontweight="bold")
    plt.xlabel("Number of Clusters (k)", fontsize=11)
    plt.ylabel("Silhouette Score", fontsize=11)
    plt.xticks(k_results_df["k"])
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("figures/silhouette_curve.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Section 15 & 16: Fit Final K-Means Model & Examine Cluster Sizes
    # -------------------------------------------------------------------------
    chosen_k = 4
    log(f"\n[Section 15] Fitting final K-Means model with chosen k = {chosen_k}...")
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

    log("\n[Section 16] Cluster Sizes and Proportions:")
    log(cluster_counts.to_string())

    # Plot Cluster Sizes Bar Chart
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
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 200, f"{yval:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.title("Customer Distribution Across Discovered Clusters (k=4)", fontsize=12, fontweight="bold")
    plt.ylabel("Number of Customers", fontsize=11)
    plt.ylim(0, max(cluster_counts["customer_count"]) * 1.15)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("figures/cluster_distribution.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Section 17: Profile and Interpret the Clusters
    # -------------------------------------------------------------------------
    profile_features = [c for c in features if c in customer_df.columns]
    cluster_medians = customer_df.groupby("cluster")[profile_features].median().round(2)
    cluster_means = customer_df.groupby("cluster")[profile_features].mean().round(2)

    profile_table = cluster_counts.join(cluster_medians)
    log("\n[Section 17] Cluster Profiles (Medians across original features):")
    log(profile_table.to_string())

    # Plot Cluster Profiling Radar / Bar Comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
    axes = axes.flatten()
    metrics_to_plot = ["recency_days", "monetary", "average_freight", "average_items_per_order"]
    titles = ["Median Recency (Days)", "Median Monetary Value ($)", "Median Freight Cost ($)", "Median Items per Order"]

    for idx, (m, t) in enumerate(zip(metrics_to_plot, titles)):
        axes[idx].bar([f"Cluster {i}" for i in cluster_medians.index], cluster_medians[m], color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], alpha=0.85, edgecolor="black")
        axes[idx].set_title(t, fontsize=11, fontweight="bold")
        axes[idx].grid(axis="y", linestyle=":", alpha=0.6)
        for i, val in enumerate(cluster_medians[m]):
            axes[idx].text(i, val * 1.02, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.suptitle("Cluster Profile Comparison across Key Business Dimensions (Medians)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/cluster_profile_comparison.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Section 18: Visualize Clusters with PCA
    # -------------------------------------------------------------------------
    pca = PCA(n_components=2, random_state=42)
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
    plt.savefig("figures/pca_clusters.png")
    plt.close()

    var_explained = round(float(pca.explained_variance_ratio_.sum()), 3)
    log(f"\n[Section 18] PCA Variance explained by 2 components: {var_explained} ({var_explained*100:.1f}%)")

    # -------------------------------------------------------------------------
    # Section 19: Save Results
    # -------------------------------------------------------------------------
    output_dir = Path("data/processed")
    customer_path = output_dir / "olist_customer_segments.csv"
    profile_path = output_dir / "olist_customer_cluster_profile.csv"

    customer_df.to_csv(customer_path, index=False)
    cluster_medians.to_csv(profile_path)
    log(f"\n[Section 19] Successfully saved results:")
    log(f"  - Customer segments: {customer_path}")
    log(f"  - Cluster profiles:  {profile_path}")

    # Write output log
    with open("output_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    log("\nAll tasks completed successfully!")

if __name__ == "__main__":
    main()
