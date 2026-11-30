# Lab 9: Customer Segmentation using K-Means Clustering

**Course**: Undergraduate Machine Learning  
**Dataset**: Olist Brazilian E-Commerce Dataset (`olist_orders_feature_engineered.csv`)  
**Duration**: 2 Hours  
**Target**: None — Unsupervised Learning Task  
**Prepared by**: Sharad Laad | Subtle Academic Support: ORY AI Labs  

---

## 1. Executive Summary & Overview

In this lab, we transition from supervised learning (where a model predicts known labels such as `is_late_delivery`) to **unsupervised learning**, specifically **customer segmentation using K-Means clustering**. In clustering, no target labels are supplied; the objective is to partition customers into distinct cohorts based on geometric similarity in their behavioral features.

### Core Business Question
> *Can we discover actionable customer segments from historical purchasing behaviour without being told the segments in advance?*

Commercial applications include:
1. Identifying high-value repeat buyers for exclusive VIP concierge and retention incentives.
2. Uncovering multi-item basket purchasers burdened by high logistics fees to design bundled shipping programs.
3. Isolating lapsed high-ticket shoppers for targeted win-back campaigns.
4. Segmenting dormant budget shoppers to avoid wasting expensive marketing outreach.

### Critical Takeaway
A mathematical cluster is **not automatically** a meaningful business segment. Finding clusters via inertia minimization does not prove customer loyalty, satisfaction, or intrinsic intent. Rigorous feature curation, skewness handling, standardized distance metrics, cluster profiling in original business units, and honest awareness of limitations are essential to making defensible decisions.

---

## 2. Experimental Summary & Key Findings

| Metric / Dimension | Value / Specification | Business Interpretation |
| :--- | :---: | :--- |
| **Order Rows Evaluated** | **96,107** delivered orders | Filtered to completed purchases to represent genuine customer value. |
| **Unique Customer Entities** | **61,477** customers | Unit of analysis shifted from order transactions to customer entities. |
| **Analysis Cutoff Date** | **2018-10-17 00:00:00** | Fixed reference date set to 1 day after latest delivered purchase. |
| **Monetary Variable** | `total_payment_value` | Captures full financial exchange across credit, vouchers, and boleto. |
| **Transformations Applied** | $\log(1+x)$ (`np.log1p`) | Compresses extreme right-skewed tails in monetary and frequency metrics. |
| **Scaling Methodology** | `StandardScaler()` | $z$-score normalization ensures equal isotropic weighting in Euclidean distance. |
| **Candidate $k$ Range** | $k \in [2, 8]$ | Evaluated using Within-Cluster Sum of Squares (Inertia) & Silhouette Score. |
| **Optimal Selected $k$** | **$k = 4$** | Optimal balance between inertia elbow inflection and commercial interpretability. |
| **PCA 2D Variance Explained** | **68.5%** | PC1 (37.8%) and PC2 (30.7%) capture the dominant data geometry. |

### Final Discovered Customer Segments ($k=4$)

| Cluster ID | Customer Count | Population % | Median Recency | Median Frequency | Median Monetary | Provisional Label | Plausible Business Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **0** | **13,467** | **21.91%** | 352 days | 1.0 order | $131.94 | **High-Freight Multi-Item Shoppers** | High freight ($69.90 median) and multi-item baskets (2.0 items/order). Offer flat-rate shipping thresholds, bundle discounts, and cross-seller consolidation. |
| **1** | **15,471** | **25.17%** | 130 days | 2.0 orders | $348.12 | **Active High-Value Repeat Buyers** | Highly recent purchases and highest lifetime spend ($348.12). Enroll in VIP loyalty program, early access to new lines, priority support. |
| **2** | **16,530** | **26.89%** | 388 days | 1.0 order | $222.64 | **Lapsed High-Ticket Shoppers** | Inactive for over a year (388 days) but spent heavily per transaction ($186.79 AOV). Launch premium win-back email sequence with warranty perks. |
| **3** | **16,009** | **26.04%** | 366 days | 1.0 order | $58.15 | **Dormant Budget Customers** | Lapsed single-item budget purchasers ($58.15 total spend). Engage exclusively with low-cost automated discount nudges; avoid high-cost outreach. |

---

## 3. Theoretical Foundations

### 3.1 Supervised Learning vs. Unsupervised Clustering
- **Supervised Learning**: Models learn an explicit mapping function $f: X \to y$ from input features $X$ to labeled outcomes $y$ by minimizing empirical risk against ground-truth targets (e.g., Logistic Regression predicting `is_late_delivery`).
- **Unsupervised Clustering**: No target labels $y$ exist. The algorithm partitions unlabeled feature vectors into $k$ groups such that observations within the same cluster exhibit minimal pairwise distance, while points across different clusters exhibit maximal separation.

### 3.2 The Unit of Analysis: Why Customer-Level Aggregation is Mandatory
In the raw Analytical Base Table (ABT), each row corresponds to a single **order transaction**. If clustering were performed directly on order records:
1. **Fragmented Customer Identity**: A customer who purchased 4 separate times would be represented as 4 distinct data points.
2. **Distorted Lifetime Value**: Total monetary spend would be split into fractional transaction amounts rather than aggregated customer lifetime value.
3. **Loss of Behavioral Dynamics**: Recency and repeat purchasing frequency can only be measured across a customer's history.
Therefore, grouping orders by `customer_unique_id` is mandatory to align the data structure with the business entity.

```
Order-level ABT
Order 101 (Cust A) ┐
Order 102 (Cust A) ┼──> Group By customer_unique_id ──> One Customer Record (Cust A)
Order 103 (Cust B) ┘                                      - Recency: 45 days
                                                          - Frequency: 2 orders
                                                          - Monetary: $280.00
```

### 3.3 Recency, Frequency, and Monetary (RFM) Framework
The RFM model is a foundational marketing framework for quantifying customer engagement:
- **Recency ($R$)**: Days elapsed from the customer's latest transaction to a fixed reference date ($T_{\text{ref}} - T_{\text{last}}$). Smaller values indicate recent engagement.
- **Frequency ($F$)**: Total number of orders placed by the customer over the observation window. Indicates habitual purchasing and loyalty.
- **Monetary ($M$)**: Total financial value generated across all purchases. Measures cumulative commercial contribution.

### 3.4 The Mechanics of K-Means Clustering
K-Means partitions $n$ observations into $k$ clusters $S = \{S_1, S_2, \dots, S_k\}$ by minimizing the Within-Cluster Sum of Squares (**Inertia**):
$$\mathcal{J} = \sum_{i=1}^k \sum_{x \in S_i} ||x - \mu_i||^2$$
where $\mu_i = \frac{1}{|S_i|} \sum_{x \in S_i} x$ is the mean centroid of cluster $S_i$.

The standard Lloyd's algorithm alternates between two steps until convergence:
1. **Assignment Step**: Assign each observation $x$ to the cluster whose centroid is closest in Euclidean space:
   $$S_i^{(t)} = \left\{ x : ||x - \mu_i^{(t)}||^2 \le ||x - \mu_j^{(t)}||^2 \quad \forall j, 1 \le j \le k \right\}$$
2. **Update Step**: Recompute the centroids as the center of mass of all points assigned to that cluster:
   $$\mu_i^{(t+1)} = \frac{1}{|S_i^{(t)}|} \sum_{x \in S_i^{(t)}} x$$

### 3.5 Why Skewness Reduction ($\log(1+x)$) and Feature Standardization are Essential
Because K-Means optimizes squared Euclidean distance ($||x - \mu||^2$):
1. **Extreme Skewness**: Monetary distributions in e-commerce typically exhibit heavy power-law tails. A small handful of high spenders ($>\$4,000$) create extreme distances ($(\$4,000 - \$100)^2 \approx 15,210,000$) that pull centroids entirely towards monetary outliers. Applying $\log(1+x)$ compresses the scale into a bell-shaped distribution.
2. **Dimensional Scaling**: Recency ranges from 1 to 773 days, monetary spend ranges from \$1.88 to \$4,289.60, and frequency ranges from 1 to 9. Without standardization:
   $$z = \frac{x - \mu}{\sigma}$$
   the variable with the largest absolute numeric range completely overwhelms smaller integer features. Standardizing each feature to zero mean ($\mu = 0$) and unit variance ($\sigma = 1$) ensures equal geometric weighting.

---

## 4. Methodology & Workflow Pipeline

```mermaid
flowchart TD
    A["Raw Order-Level ABT (99,441 rows)"] --> B["Filter Delivered Orders (96,107 rows)"]
    B --> C["Extract Purchase Timestamps & Monetary (total_payment_value)"]
    C --> D["Aggregate by customer_unique_id (61,477 unique customers)"]
    D --> E["Feature Engineering: RFM, Avg Order Value, Freight, Items per Order"]
    E --> F["Data Cleaning: Impute Medians & Handle Infinite Values"]
    F --> G["Skewness Reduction: Apply log1p(x) to All Non-Negative Features"]
    G --> H["StandardScaler: Normalize to Mean=0, Std=1"]
    H --> I["Evaluate Candidate k in [2, 8]: Elbow Curve & Silhouette Analysis"]
    I --> J["Fit Final K-Means Model (k=4)"]
    J --> K["Profile Clusters in Original Units (Medians) & PCA 2D Projection"]
    K --> L["Save Results: olist_customer_segments.csv & olist_customer_cluster_profile.csv"]
```

---

## 5. Experimental Analysis & Visualizations

### 5.1 Raw vs. Log-Transformed Feature Distributions
In e-commerce datasets, financial and behavioral metrics exhibit extreme positive skewness. Below is the empirical comparison before and after applying $\log(1+x)$:

![Raw Distributions](figures/customer_feature_distributions_raw.png)
*Figure 1: Raw-scale customer feature distributions showing severe right skewness in monetary value, average order value, and frequency.*

![Log1p Distributions](figures/customer_feature_distributions_log1p.png)
*Figure 2: Customer feature distributions after applying $\log(1+x)$ transformation, yielding well-behaved, symmetric distributions suitable for distance-based clustering.*

---

### 5.2 Evaluating Candidate Values of $k$: Elbow & Silhouette Analysis

To determine an appropriate number of clusters, we evaluate $k \in [2, 8]$ using two complementary criteria:
1. **Inertia (Elbow Method)**: Measures total within-cluster variance.
2. **Silhouette Score**: Compares intra-cluster distance $a(i)$ to nearest-cluster distance $b(i)$ for sample points:
   $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

![Elbow Curve](figures/elbow_curve.png)
*Figure 3: Elbow curve showing the rate of decrease in within-cluster inertia across $k \in [2, 8]$.*

![Silhouette Curve](figures/silhouette_curve.png)
*Figure 4: Silhouette score across candidate values of $k$ (sampled at 5,000 points).*

#### Candidate $k$ Empirical Results Table (Section 22 Deliverable)

| $k$ | Inertia | Silhouette Score | Analytical Interpretation |
| :---: | :---: | :---: | :--- |
| **2** | 311,103.46 | **0.3007** | Highest silhouette score, but splits data into only two coarse groups (high vs. low activity), missing key business subtleties. |
| **3** | 241,668.23 | 0.2633 | Significant reduction in inertia, but fails to distinguish between multi-item basket shoppers and freight-heavy orders. |
| **4** | **206,973.84** | **0.2374** | **Optimal Selected Value**: Pronounced elbow inflection point. Produces 4 balanced clusters (~21% to 27%) with actionable commercial interpretations. |
| **5** | 189,105.88 | 0.2298 | Inertia reduction diminishes; produces the lowest silhouette score across the candidate range. |
| **6** | 171,873.95 | 0.2360 | Marginal inertia gains; begins creating fragmented micro-clusters without clear business utility. |
| **7** | 158,282.43 | 0.2395 | Artificial splitting of existing cohorts; increases operational marketing overhead. |
| **8** | 148,319.42 | 0.2311 | Over-segmentation with substantial cluster boundary overlap. |

---

### 5.3 Cluster Distribution and Proportions ($k=4$)
Examining cluster sizes is critical to verify that K-Means did not isolate an unrepresentative outlier pocket into an ultra-small cluster.

![Cluster Distribution](figures/cluster_distribution.png)
*Figure 5: Population distribution across the four discovered customer segments.*

The four clusters exhibit healthy, balanced population proportions ranging from **21.91%** to **26.89%**, confirming robust geometric partitioning.

---

### 5.4 Cluster Profiling in Original Feature Units

Evaluating clusters in standardized or log-transformed units obscures commercial meaning. We compute **cluster medians** in original physical units (days, dollars, item counts).

![Cluster Profile Comparison](figures/cluster_profile_comparison.png)
*Figure 6: Median comparison across the four clusters for Recency, Monetary Value, Freight Cost, and Items per Order.*

#### Detailed Cluster Profiles & Business Strategy Table (Section 22 Deliverable)

| Cluster ID | Customer Count | Population % | Median Recency | Median Frequency | Median Monetary | Median AOV | Median Freight | Median Items | Provisional Label | Plausible Business Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **0** | 13,467 | 21.91% | 352 days | 1.0 | $131.94 | $104.67 | **$69.90** | **2.0** | **High-Freight Multi-Item Shoppers** | Address shipping friction: offer bundled free-shipping thresholds (e.g. "Free shipping over $150"), consolidated multi-seller fulfillment, and cart cross-sell discounts. |
| **1** | 15,471 | 25.17% | **130 days** | **2.0** | **$348.12** | $138.62 | $37.88 | 1.5 | **Active High-Value Repeat Buyers** | Prioritize retention and lifetime value: enroll in VIP concierge program, provide early access to seasonal sales, and implement proactive replenishment reminders. |
| **2** | 16,530 | 26.89% | 388 days | 1.0 | $222.64 | **$186.79** | $26.49 | 1.0 | **Lapsed High-Ticket Shoppers** | High willingness to pay for premium goods: deploy personalized win-back email sequences showcasing new premium arrivals, warranty upgrades, and exclusive reactivation offers. |
| **3** | 16,009 | 26.04% | 366 days | 1.0 | **$58.15** | $52.04 | $28.37 | 1.0 | **Dormant Budget Customers** | Price-sensitive single-item buyers: engage strictly with low-cost automated programmatic notifications featuring flash sales or discount coupons; avoid costly marketing spend. |

---

### 5.5 Principal Component Analysis (PCA) 2D Projection

Clustering was performed across all 7 scaled dimensions. To visually inspect separation in 2D, we apply Principal Component Analysis (PCA).

![PCA Clusters](figures/pca_clusters.png)
*Figure 7: 2D projection of customer clusters onto the first two principal components (sampling 5,000 customers).*

#### Dimensionality Analysis:
- **PC1 Variance Explained**: **37.8%** (driven primarily by order complexity: items per order, unique products, and freight amount).
- **PC2 Variance Explained**: **30.7%** (driven primarily by economic and temporal metrics: monetary value, average order value, and recency).
- **Cumulative 2-Component Variance**: **68.5%**.
- **Cluster Overlap Assessment**: While boundaries in 2D exhibit continuous density rather than disconnected islands, the clusters occupy distinct quadrants in the reduced projection space. The remaining 31.5% of variance explains why some apparent overlap in 2D is resolved across higher orthogonal dimensions.

---

## 6. Answers to Manual & In-Text Questions

### Section 5 Questions (Manual Page 3)
1. **How many order rows and unique customers are present?**
   - **Answer**: The dataset contains **99,441 order rows** and **62,727 unique customers** (delivering 96,107 fulfilled orders across 61,477 unique customers).
2. **Why can these counts differ?**
   - **Answer**: Individual customers can place multiple orders over time. Each checkout generates a distinct `order_id`, but repeat purchases share the identical `customer_unique_id`.
3. **What would go wrong if individual orders were treated as separate customers?**
   - **Answer**: The unit of analysis would be corrupted. Repeat purchasing patterns would be atomized across disconnected rows, rendering frequency metrics meaningless and artificially deflating customer lifetime value calculations.

### Section 9 Questions (Manual Page 6)
1. **Is spending skewed?**
   - **Answer**: Yes, extremely right-skewed. The monetary mean is **$240.92**, significantly higher than the median of **$164.63**, with outlier customers spending up to **$4,289.60**.
2. **How many customers have one order?**
   - **Answer**: **36,472 customers** (**59.33%** of all delivered customers) placed exactly one order.
3. **Could a few large spending values dominate distance calculations?**
   - **Answer**: Yes. In Euclidean distance, squared errors $(x_i - \mu_i)^2$ grow quadratically. An unscaled difference of \$2,000 creates a squared penalty of 4,000,000, completely dwarfing differences in recency (days) or frequency (counts).

### Section 16 Questions (Manual Page 10)
1. **Is any cluster very small? Could a small cluster represent a niche, outliers, or a limitation of the chosen features?**
   - **Answer**: No cluster is very small. All 4 clusters are well-balanced, containing between 13,467 (21.91%) and 16,530 (26.89%) customers. If an ultra-small cluster ($<2\%$) had emerged, it would typically indicate unaddressed extreme outliers or an excessive value of $k$.

### Section 18 Questions (Manual Page 12)
1. **Do clusters overlap?**
   - **Answer**: Yes, boundaries exhibit smooth transitions rather than isolated islands. In real-world e-commerce, consumer behavior is continuous.
2. **What fraction of variance do two components explain?**
   - **Answer**: The first two principal components explain **68.5%** of the total variance (PC1 = 37.8%, PC2 = 30.7%).
3. **Why can this plot not fully prove that the clusters are well separated?**
   - **Answer**: PCA projects a 7-dimensional space onto 2 dimensions, discarding 31.5% of the information. Clusters that appear close or overlapping in 2D projection may be completely separated along the remaining 5 orthogonal dimensions.

---

## 7. Answers to Reflection Questions (Section 23 Deliverable)

### 1. How does clustering differ from classification?
**Classification** is a supervised task requiring labeled ground-truth targets ($y \in \{0, 1\}$ or discrete classes). The objective is to learn a decision boundary that accurately predicts $y$ on unseen samples.  
**Clustering** is an unsupervised task where no target labels exist. The objective is to discover natural geometric groupings in feature space by minimizing within-group distance and maximizing between-group separation.

### 2. Why aggregate orders to customers?
The business problem centers on **customer segmentation**, not transaction segmentation. A customer is defined by their cumulative behavioral history across multiple visits. Aggregating orders into a single record per `customer_unique_id` preserves repeat purchase frequency, lifetime monetary contribution, and latest interaction recency.

### 3. What do recency, frequency, and monetary value measure?
- **Recency**: Days elapsed since the latest order; reflects present engagement and retention freshness.
- **Frequency**: Cumulative order count; reflects repeat loyalty and brand habituation.
- **Monetary Value**: Cumulative financial spend; reflects commercial value and economic capacity.

### 4. Why can skewed spending influence K-Means?
K-Means optimizes the sum of squared Euclidean distances ($||x - \mu||^2$). Because squared error penalizes large deviations quadratically, extreme high-value outliers (e.g., spending thousands of dollars) exert enormous leverage on centroid locations, pulling centroids toward extreme points and degrading cluster quality for the majority of observations.

### 5. Why is scaling important?
K-Means assumes isotropic (equal variance in all directions) Euclidean distance:
$$d(x, c) = \sqrt{\sum_{j=1}^p (x_j - c_j)^2}$$
Without scaling, a feature measured in hundreds of dollars (Monetary) contributes thousands of times more to the distance than a feature measured in small integers (Frequency $\in [1, 5]$). Standardization ensures all features contribute proportionately.

### 6. What does inertia measure?
Inertia measures the **Within-Cluster Sum of Squares (WCSS)**: the sum of squared Euclidean distances between each data point and its assigned cluster centroid. It quantifies internal cluster compactness. Inertia monotonically decreases as $k$ increases, reaching 0 when $k = n$.

### 7. What does silhouette score measure?
The silhouette score quantifies both cohesion and separation:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
where $a(i)$ is the mean distance from point $i$ to all other points in its own cluster, and $b(i)$ is the mean distance from point $i$ to points in the nearest neighboring cluster. Scores range from $-1$ (misclassified) to $+1$ (highly dense and well-separated).

### 8. Why might the highest silhouette score not yield the most useful business segments?
Mathematical optimization does not equate to commercial utility. The silhouette score frequently peaks at $k=2$ because dividing data into two broad halves maximizes geometric distance. However, a binary division (e.g., "active vs. inactive") is too coarse to design actionable, differentiated marketing strategies. $k=4$ provides actionable granularity while maintaining acceptable cluster separation.

### 9. Why are cluster IDs not ranked categories?
Cluster labels ($0, 1, 2, 3$) are purely arbitrary nominal identifiers determined by initial centroid seed positions. Cluster 3 is not inherently superior, higher-ranking, or more profitable than Cluster 0.

### 10. What evidence would be needed before calling a cluster "loyal customers"?
Empirical longitudinal evidence would be required:
1. High order frequency sustained across multiple calendar quarters or years.
2. Low churn rate over extended observation windows.
3. High customer lifetime value (CLV) combined with favorable Net Promoter Scores (NPS) or repeat organic referral behavior.

### 11. How can the recency reference date affect the results?
Recency is defined relative to an analysis cutoff date ($T_{\text{ref}} - T_{\text{last}}$). If $T_{\text{ref}}$ is set arbitrarily far in the future, all customers will appear dormant, compressing recency differences. Setting $T_{\text{ref}}$ to 1 day after the latest transaction in the dataset preserves realistic, relative recency distributions.

### 12. State two limitations of this experiment.
1. **Low Frequency Variation in Olist**: Nearly 60% of customers in the dataset placed only a single order. This limits the ability of the frequency feature to distinguish deep loyalty tiers.
2. **K-Means Geometric Assumptions**: K-Means enforces spherical, convex cluster geometries with roughly equal variance. If true customer segments follow complex, non-linear manifolds or density-based distributions, algorithms like DBSCAN or Gaussian Mixture Models may uncover more nuanced structures.

---

## 8. Common Mistakes Checklist & Prevention (Section 20)

| Common Mistake | How Avoided in This Experiment |
| :--- | :--- |
| **1. Using order rows as customers** | Explicitly aggregated orders by `customer_unique_id` into a dedicated customer-level dataframe before feature creation. |
| **2. Including database identifiers** | Excluded `order_id`, `customer_id`, and `customer_unique_id` from the clustering matrix $X$. |
| **3. Forgetting feature scaling** | Applied `StandardScaler` to normalize all transformed features to mean 0 and standard deviation 1. |
| **4. Choosing $k$ by one metric alone** | Jointly analyzed inertia elbow curvature, silhouette scores, cluster size balances, and commercial interpretability. |
| **5. Treating cluster numbers as ranks** | Avoided numerical ranking; assigned substantive, provisional descriptive business labels based on profiled medians. |
| **6. Claiming clusters prove loyalty** | Documented that clusters reflect observed statistical groupings in selected features, not verified psychological loyalty. |
| **7. Ignoring one-time customers** | Inspected the frequency distribution upfront, noting that 59.33% of customers are single-order shoppers. |
| **8. Ignoring the business question** | Formulated concrete, defensible commercial actions for each segment (e.g., shipping thresholds, VIP programs, win-back campaigns). |

---

## 9. Submission Checklist Verification (Section 24 Deliverable)

- [x] **Loaded the order-level ABT**: Verified 99,441 rows loaded from `olist_orders_feature_engineered.csv`.
- [x] **Confirmed `customer_unique_id`**: Successfully validated customer key presence and unique integrity.
- [x] **Documented order population and recency reference date**: Filtered to 96,107 delivered orders; reference cutoff set to `2018-10-17`.
- [x] **Built one row per customer**: Successfully aggregated to 61,477 unique customer records.
- [x] **Created RFM-style features**: Engineered Recency, Frequency, Monetary, Average Order Value, Average Freight, Items per Order, and Unique Products per Order.
- [x] **Inspected distributions and missing values**: Generated raw histograms; confirmed 0 missing values after median imputation.
- [x] **Excluded identifiers and outcome-related leakage features**: Kept only purely behavioral purchasing features.
- [x] **Documented transformations and scaling**: Applied $\log(1+x)$ followed by `StandardScaler()`.
- [x] **Included elbow and silhouette plots**: Plotted inertia and silhouette curves across $k \in [2, 8]$.
- [x] **Justified the selected $k$**: Selected $k=4$ based on elbow inflection, balanced cluster sizes, and business interpretability.
- [x] **Reported cluster sizes and profiles**: Computed exact customer counts, percentages, and median feature tables.
- [x] **Included PCA visualization**: Projected clusters onto 2 principal components explaining 68.5% of variance.
- [x] **Wrote evidence-based cluster interpretations**: Proposed provisional labels and defensible business actions.
- [x] **Documented limitations**: Documented low frequency variation and K-Means spherical geometry constraints.
- [x] **Saved customer segments and cluster profiles**: Exported `olist_customer_segments.csv` and `olist_customer_cluster_profile.csv`.
- [x] **Notebook runs from top to bottom**: Verified `Lab09_Customer_Segmentation_using_KMeans.ipynb` executes cleanly.
