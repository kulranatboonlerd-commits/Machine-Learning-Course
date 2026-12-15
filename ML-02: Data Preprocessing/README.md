import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
RANDOM_STATE = 42
K_MAIN = 3
K_ALT = 2
NON_FEATURE_COLS = {
    "Unnamed: 32", "label", "cluster",
    "cluster_k3", "cluster_k2", "cluster_tuned",
    "pc1", "pc2"
}

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_eeg_data():
    print("[1/6] Loading 32-channel EEG dataset...")
    local_candidates = [
        os.path.join("EEG-dataset", "features_raw.csv"),
        "features_raw.csv",
    ]
    for path in local_candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"Loaded local file: {path}")
            df.to_csv(os.path.join(RESULTS_DIR, "eeg_raw.csv"), index=False)
            return df

    import kagglehub
    dataset_path = kagglehub.dataset_download("samnikolas/eeg-dataset")
    csv_path = os.path.join(dataset_path, "features_raw.csv")
    if not os.path.exists(csv_path):
        for root, _, files in os.walk(dataset_path):
            for f in files:
                if f.endswith(".csv"):
                    csv_path = os.path.join(root, f)
                    break
    df = pd.read_csv(csv_path)
    df.to_csv(os.path.join(RESULTS_DIR, "eeg_raw.csv"), index=False)
    print(f"Loaded from kagglehub: {csv_path}")
    return df


def preprocess_eeg_data(df: pd.DataFrame):
    print("[2/6] Preprocessing & scaling features...")
    clean_df = df.copy()
    unnamed_cols = [c for c in clean_df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        clean_df = clean_df.drop(columns=unnamed_cols)

    feature_cols = [c for c in clean_df.columns if c not in NON_FEATURE_COLS]
    X = clean_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))
    X.to_csv(os.path.join(RESULTS_DIR, "eeg_features.csv"), index=False)

    X_scaled = StandardScaler().fit_transform(X.values)
    scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
    scaled_df.to_csv(os.path.join(RESULTS_DIR, "eeg_scaled.csv"), index=False)
    return X, scaled_df, feature_cols


def run_kmeans_and_pca(features_df: pd.DataFrame, scaled_df: pd.DataFrame, feature_cols: list):
    print("[3/6] Running Elbow analysis, K-Means (k=3, k=2), and PCA...")
    X_scaled = scaled_df.values

    elbow_rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        elbow_rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
        })
    elbow_df = pd.DataFrame(elbow_rows)
    elbow_df.to_csv(os.path.join(RESULTS_DIR, "elbow_result.csv"), index=False)

    model_k3 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    labels_k3 = model_k3.fit_predict(X_scaled)

    model_k2 = KMeans(n_clusters=K_ALT, n_init=10, random_state=RANDOM_STATE)
    labels_k2 = model_k2.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_

    result_df = features_df.copy()
    result_df["cluster_k3"] = labels_k3
    result_df["cluster"] = labels_k3
    result_df["cluster_k2"] = labels_k2
    result_df["pc1"] = coords[:, 0]
    result_df["pc2"] = coords[:, 1]
    result_df.to_csv(os.path.join(RESULTS_DIR, "cluster_result.csv"), index=False)

    centers_df = pd.DataFrame(model_k3.cluster_centers_, columns=feature_cols)
    centers_df.insert(0, "cluster", range(K_MAIN))
    centers_df.to_csv(os.path.join(RESULTS_DIR, "cluster_centers.csv"), index=False)

    result_df.groupby("cluster_k3")[feature_cols].agg(["count", "mean", "std"]).to_csv(
        os.path.join(RESULTS_DIR, "cluster_summary_k3.csv")
    )
    result_df.groupby("cluster_k2")[feature_cols].agg(["count", "mean", "std"]).to_csv(
        os.path.join(RESULTS_DIR, "cluster_summary_k2.csv")
    )
    return elbow_df, result_df, explained


def evaluate_clustering(scaled_df: pd.DataFrame, result_df: pd.DataFrame):
    print("[4/6] Evaluating clustering metrics...")
    X_scaled = scaled_df.values
    rows = []
    for name, col in [("KMeans_k3_Standard", "cluster_k3"), ("KMeans_k2_Standard", "cluster_k2")]:
        labels = result_df[col].values
        rows.append({
            "model": name,
            "k": int(len(np.unique(labels))),
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
        })
    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(os.path.join(RESULTS_DIR, "evaluation.csv"), index=False)
    return eval_df


def tune_kmeans(features_df: pd.DataFrame, feature_cols: list):
    print("[5/6] Tuning scalers & k=2..6...")
    X_raw = features_df[feature_cols].values
    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }

    tuning_rows = []
    for s_name, scaler in scalers.items():
        X_s = scaler.fit_transform(X_raw)
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
            labels = km.fit_predict(X_s)
            tuning_rows.append({
                "scaler": s_name,
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_s, labels)),
                "davies_bouldin": float(davies_bouldin_score(X_s, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(X_s, labels)),
            })

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(os.path.join(RESULTS_DIR, "tuning_result.csv"), index=False)

    best_per_k = (
        tuning_df.sort_values(["k", "silhouette"], ascending=[True, False])
        .groupby("k", as_index=False)
        .first()
    )
    best_per_k.to_csv(os.path.join(RESULTS_DIR, "tuning_best_per_k.csv"), index=False)

    X_rob = RobustScaler().fit_transform(X_raw)
    stab_rows = []
    for seed in [0, 1, 7, 21, 42, 99]:
        km = KMeans(n_clusters=K_MAIN, n_init=10, random_state=seed)
        labels = km.fit_predict(X_rob)
        stab_rows.append({
            "seed": seed,
            "k": K_MAIN,
            "silhouette": float(silhouette_score(X_rob, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_rob, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_rob, labels)),
        })
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(os.path.join(RESULTS_DIR, "tuning_stability.csv"), index=False)

    tuned_model = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    tuned_res = features_df.copy()
    tuned_res["cluster_tuned"] = tuned_model.fit_predict(X_rob)
    tuned_res.to_csv(os.path.join(RESULTS_DIR, "cluster_result_tuned.csv"), index=False)
    tuned_res.groupby("cluster_tuned")[feature_cols].agg(["count", "mean", "std"]).to_csv(
        os.path.join(RESULTS_DIR, "cluster_summary_tuned.csv")
    )
    return tuning_df, stab_df


def plot_all_figures(features_df, elbow_df, result_df, eval_df, tuning_df, stab_df, feature_cols, explained):
    print("[6/6] Generating all figures...")

    plt.figure(figsize=(14, 5))
    features_df[feature_cols[:16]].boxplot(rot=45)
    plt.title("32-Channel EEG Feature Distribution (First 16 Channels)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "1_channel_boxplot.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(elbow_df["k"], elbow_df["inertia"], marker="o")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("k")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(elbow_df["k"], elbow_df["silhouette"], marker="o", color="tab:green")
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("k")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "2_elbow.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    for c in sorted(result_df["cluster_k3"].unique()):
        sub = result_df[result_df["cluster_k3"] == c]
        plt.scatter(sub["pc1"], sub["pc2"], label=f"Cluster {c}", alpha=0.65, s=16)
    plt.title(f"K-Means (k=3) PCA (PC1: {explained[0]*100:.1f}%, PC2: {explained[1]*100:.1f}%)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "3_cluster_pca.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    counts = result_df["cluster_k3"].value_counts().sort_index()
    plt.bar(counts.index.astype(str), counts.values)
    plt.title("Cluster Sizes (K-Means, k=3)")
    plt.xlabel("Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "4_cluster_sizes.png"), dpi=150)
    plt.close()

    heat_data = result_df.groupby("cluster_k3")[feature_cols].mean()
    plt.figure(figsize=(14, 4.5))
    plt.imshow(heat_data.values, aspect="auto", cmap="coolwarm")
    plt.colorbar(label="Mean Feature Value")
    plt.yticks(range(len(heat_data.index)), [f"Cluster {i}" for i in heat_data.index])
    plt.xticks(range(len(feature_cols)), feature_cols, rotation=60, ha="right")
    plt.title("Channel Mean Across Clusters (k=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "5_cluster_heatmap_k3.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.bar(eval_df["model"], eval_df["silhouette"])
    plt.title("Evaluation: Silhouette Score")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "6_evaluation.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (col, title) in zip(axes, [
        ("silhouette", "Silhouette (higher better)"),
        ("davies_bouldin", "Davies-Bouldin (lower better)"),
        ("calinski_harabasz", "Calinski-Harabasz (higher better)"),
    ]):
        for s_name in ["standard", "minmax", "robust"]:
            sub = tuning_df[tuning_df["scaler"] == s_name].sort_values("k")
            ax.plot(sub["k"], sub[col], marker="o", label=s_name)
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Tuning: effect of scaler and k")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "7_tuning_scaler_k.png"), dpi=150)
    plt.close()

    k3_tune = tuning_df[tuning_df["k"] == K_MAIN]
    plt.figure(figsize=(7, 4.5))
    plt.bar(k3_tune["scaler"], k3_tune["silhouette"])
    plt.title("Scaler Comparison at k=3")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "8_tuning_params.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(stab_df["seed"].astype(str), stab_df["silhouette"], marker="o")
    plt.title("Seed Stability (RobustScaler, k=3)")
    plt.xlabel("Random Seed")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "9_tuning_stability.png"), dpi=150)
    plt.close()


def main():
    raw_df = load_eeg_data()
    features_df, scaled_df, feature_cols = preprocess_eeg_data(raw_df)
    elbow_df, result_df, explained = run_kmeans_and_pca(features_df, scaled_df, feature_cols)
    eval_df = evaluate_clustering(scaled_df, result_df)
    tuning_df, stab_df = tune_kmeans(features_df, feature_cols)
    plot_all_figures(features_df, elbow_df, result_df, eval_df, tuning_df, stab_df, feature_cols, explained)
    print("DONE!")


if __name__ == "__main__":
    main()
