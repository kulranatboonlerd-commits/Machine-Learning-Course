# tune_kmean.py
# Step 6: Fine-tune K-Means by changing its parameters
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust   (how features are scaled before K-Means)
#
# Experiment 2 - Stability test
#   run the same setting with 10 different random seeds
#   to see how much init and n_init change the result
#
# The best setting is chosen by silhouette score (no label needed),
# because clustering is unsupervised.
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/cluster_summary_tuned.csv

import os
import time
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

OUT_DIR = "results"
RANDOM_STATE = 42
K_MAIN = 3

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]
NON_FEATURE_COLS = ["sample_id", "file", "label", "cluster", "cluster_k3", "cluster_k2", "pc1", "pc2"]


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
    }, cluster


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols = get_feature_cols(df)
    print("Use", len(feature_cols), "features:", feature_cols)

    # scale data once for each scaler
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (
        len(SCALER_LIST)
        * len(K_LIST)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST)
    )
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler],
                                k,
                                init,
                                n_init,
                                max_iter,
                                algorithm,
                                RANDOM_STATE,
                            )
                            row = {
                                "scaler": scaler,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algorithm,
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # best setting for each (scaler, k) by highest silhouette score
    # if there is a tie, prefer higher n_init and higher max_iter
    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = [
        "scaler",
        "k",
        "init",
        "n_init",
        "max_iter",
        "algorithm",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
    ]
    print(best_per_k[show_cols].to_string(index=False))

    # ---------- Experiment 2: stability with 10 seeds ----------
    print(f"\n=== Experiment 2: Stability (10 seeds, standard scaler, k={K_MAIN}) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"],
                    K_MAIN,
                    init,
                    n_init,
                    300,
                    "lloyd",
                    seed,
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = (
        stability.groupby(["init", "n_init"])
        .agg(
            inertia_mean=("inertia", "mean"),
            inertia_std=("inertia", "std"),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            db_mean=("davies_bouldin", "mean"),
            ch_mean=("calinski_harabasz", "mean"),
        )
        .round(4)
    )
    print(summary)

    # ---------- Train the tuned model (k=3, standard scaler) ----------
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == K_MAIN)].iloc[0]
    print(
        f"\nTuned model (standard, k={K_MAIN}): init =",
        tuned["init"],
        ", n_init =",
        tuned["n_init"],
        ", max_iter =",
        tuned["max_iter"],
        ", algorithm =",
        tuned["algorithm"],
    )

    _, cluster = run_one(
        X_scaled["standard"],
        K_MAIN,
        tuned["init"],
        int(tuned["n_init"]),
        int(tuned["max_iter"]),
        tuned["algorithm"],
        RANDOM_STATE,
    )

    # keep pc1, pc2 from k_mean.py if available
    base_path = os.path.join(OUT_DIR, "cluster_result.csv")
    if os.path.exists(base_path):
        base = pd.read_csv(base_path)
        result = pd.DataFrame({"sample_id": range(len(df))})
        if "pc1" in base.columns and "pc2" in base.columns and len(base) == len(df):
            result["pc1"] = base["pc1"]
            result["pc2"] = base["pc2"]
    else:
        result = pd.DataFrame({"sample_id": range(len(df))})

    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    # cluster summary (count and mean per channel) for tuned model
    temp = df[feature_cols].copy()
    temp["cluster_tuned"] = cluster
    counts = temp["cluster_tuned"].value_counts().rename("count")
    means = temp.groupby("cluster_tuned")[feature_cols].mean()
    summary_tuned = pd.concat([counts, means], axis=1).sort_index()
    summary_tuned.to_csv(os.path.join(OUT_DIR, "cluster_summary_tuned.csv"))

    print("\nCluster size (tuned):")
    print(summary_tuned["count"])
    print(
        "\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_stability.csv,",
        "cluster_result_tuned.csv, cluster_summary_tuned.csv",
    )