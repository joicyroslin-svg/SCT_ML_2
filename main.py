# =====================================
# SCT_ML_2 - Customer Segmentation
# =====================================

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

# -------------------------------
# STEP 1: Load Dataset
# -------------------------------
# The ZIP contains a folder entry and the actual CSV inside it.
# Pandas can’t auto-pick the CSV when multiple entries exist, so we specify the inner CSV name.
import zipfile

zip_path = "mall_customer.csv.zip"
inner_csv = "mall_customer.csv.zip"  # placeholder, will be replaced below

# Find the actual CSV file inside the zip (there is also a folder entry).
with zipfile.ZipFile(zip_path, "r") as zf:
    csv_members = [
        name for name in zf.namelist()
        if name.lower().endswith(".csv")
    ]
    if not csv_members:
        raise FileNotFoundError("No .csv file found inside the zip: mall_customer.csv.zip")
    inner_csv = csv_members[0]

with zipfile.ZipFile(zip_path, "r") as zf:
    with zf.open(inner_csv) as f:
        data = pd.read_csv(f)



print("\n First 5 Rows:\n")
print(data.head())

# -------------------------------
# STEP 2: Select Features
# -------------------------------
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# -------------------------------
# STEP 3: Find Best Number of Clusters
# (Elbow Method)
# -------------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# -------------------------------
# STEP 4: Plot Elbow Graph
# -------------------------------
plt.figure()
plt.plot(range(1, 11), wcss, marker='o', color="#1f77b4")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# -------------------------------
# STEP 5: Train K-Means Model
# -------------------------------
kmeans = KMeans(n_clusters=5, random_state=42)

# Predict clusters
y_kmeans = kmeans.fit_predict(X)

# -------------------------------
# STEP 6: Visualize Clusters (colored + named)
# -------------------------------
plt.figure()

cluster_centers = kmeans.cluster_centers_

# Name clusters based on centroid positions:
# - Income: Low/Mid/High via tertiles
# - Spending: Low/High via median
income_vals = cluster_centers[:, 0]
spend_vals = cluster_centers[:, 1]

income_1, income_2 = np.percentile(income_vals, [33.33, 66.66])
spend_median = np.median(spend_vals)

income_bucket = {}
for cid, inc in enumerate(income_vals):
    if inc <= income_1:
        income_bucket[cid] = "Low Income"
    elif inc <= income_2:
        income_bucket[cid] = "Mid Income"
    else:
        income_bucket[cid] = "High Income"

spend_bucket = {}
for cid, sp in enumerate(spend_vals):
    spend_bucket[cid] = "Low Spending" if sp <= spend_median else "High Spending"

cluster_names = {}
for cid in range(kmeans.n_clusters):
    cluster_names[cid] = f"{income_bucket[cid]} - {spend_bucket[cid]}"

# Fixed palette for 5 clusters
colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

# Plot points per cluster so we can control colors + legend labels.
for cid in range(kmeans.n_clusters):
    mask = y_kmeans == cid
    plt.scatter(
        X.loc[mask, 'Annual Income (k$)'],
        X.loc[mask, 'Spending Score (1-100)'],
        s=35,
        alpha=0.85,
        color=colors[cid],
        label=cluster_names[cid]
    )

# Centroids
plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    s=200,
    marker='X',
    c="#111111",
    linewidths=2,
    label='Centroids'
)

plt.title("Customer Segmentation")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()

plt.show()

print("\n K-Means clustering completed successfully!")