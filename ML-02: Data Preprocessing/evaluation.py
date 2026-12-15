# evaluation.py
# Step 4: Evaluate clustering result
#   Internal metrics (no ground-truth label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/cluster_summary_k3.csv
#         results/cluster_summary_k2.csv

import os
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

OUT_DIR = "results"
NON_FEATURE_COLS = ["sample_id", "file", "label", "cluster", "cluster_k3", "cluster_k2", "pc1", "pc2"]


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def evaluate(X, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "n_samples": len(cluster),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
    }


def summarize_by_cluster(df: pd.DataFrame, feature_cols: list[str], cluster_col: str) -> pd.DataFrame:
    temp = df[feature_cols].copy()
    temp["cluster"] = df[cluster_col].values
    counts = temp["cluster"].value_counts().rename("count")
    means = temp.groupby("cluster")[feature_cols].mean()
    summary = pd.concat([counts, means], axis=1).sort_index()
    return summary


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    features = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    feature_cols = get_feature_cols(features)
    X = StandardScaler().fit_transform(features[feature_cols])

    scores = []
    scores.append(evaluate(X, result["cluster_k3"], "KMeans k=3"))
    scores.append(evaluate(X, result["cluster_k2"], "KMeans k=2"))
    scores_df = pd.DataFrame(scores).round(4)
    scores_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores_df.to_string(index=False))

    # cluster summary: count and mean per channel
    sum_k3 = summarize_by_cluster(result, feature_cols, "cluster_k3")
    sum_k2 = summarize_by_cluster(result, feature_cols, "cluster_k2")
    sum_k3.to_csv(os.path.join(OUT_DIR, "cluster_summary_k3.csv"))
    sum_k2.to_csv(os.path.join(OUT_DIR, "cluster_summary_k2.csv"))

    print("\n=== Cluster size & mean (k=3, first 6 channels) ===")
    print(sum_k3[["count"] + feature_cols[:6]].round(4))

    print("\n=== Cluster size & mean (k=2, first 6 channels) ===")
    print(sum_k2[["count"] + feature_cols[:6]].round(4))

    print("\nSaved -> results/evaluation.csv, results/cluster_summary_k3.csv, results/cluster_summary_k2.csv")