# plot_result.py
# Plot figures from clustering and tuning .csv results
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"
K_MAIN = 3
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_channel_boxplot():
    # distribution across top 6 highest-variance channels
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    non_feat = {"sample_id", "file", "label", "cluster", "cluster_k3", "cluster_k2", "pc1", "pc2"}
    num_cols = [c for c in feat.select_dtypes(include="number").columns if c not in non_feat and not str(c).startswith("Unnamed:")]
    top_cols = feat[num_cols].std().sort_values(ascending=False).head(6).index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(top_cols):
        axes[i].boxplot(feat[col].dropna(), tick_labels=[col])
        axes[i].set_title(col + " distribution")
        axes[i].set_ylabel("Value")
    plt.suptitle("Top 6 highest-std EEG channels (before scaling)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_channel_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # left: main clusters (k=3)
    for idx, c in enumerate(sorted(res["cluster_k3"].unique())):
        sub = res[res["cluster_k3"] == c]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=12, alpha=0.75,
                        color=COLORS[idx % len(COLORS)], label="Cluster " + str(c))
    axes[0].set_title(f"K-Means result (k={K_MAIN})")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    # right: binary comparison (k=2)
    for idx, c in enumerate(sorted(res["cluster_k2"].unique())):
        sub = res[res["cluster_k2"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=12, alpha=0.75,
                        color=COLORS[idx % len(COLORS)], label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=2)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_cluster_pca.png"), dpi=150)
    plt.close()


def plot_cluster_sizes():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    c3 = res["cluster_k3"].value_counts().sort_index()
    c2 = res["cluster_k2"].value_counts().sort_index()

    axes[0].bar(["Cluster " + str(k) for k in c3.index], c3.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(c3))])
    axes[0].set_title(f"Cluster size (k={K_MAIN})")
    axes[0].set_ylabel("Samples")

    axes[1].bar(["Cluster " + str(k) for k in c2.index], c2.values,
                color=[COLORS[i % len(COLORS)] for i in range(len(c2))])
    axes[1].set_title("Cluster size (k=2)")
    axes[1].set_ylabel("Samples")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_sizes.png"), dpi=150)
    plt.close()


def plot_cluster_heatmap(summary_file, title, out_name):
    # top 12 channels by absolute mean difference across clusters
    summary = pd.read_csv(os.path.join(OUT_DIR, summary_file), index_col=0)
    ch_cols = [c for c in summary.columns if c != "count"]
    top_ch = summary[ch_cols].apply(lambda s: s.max() - s.min(), axis=0).sort_values(ascending=False).head(12).index.tolist()
    mat = summary[top_ch]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm")
    ax.set_xticks(range(len(top_ch)))
    ax.set_xticklabels(top_ch, rotation=35, ha="right")
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(["Cluster " + str(c) for c in mat.index])
    ax.set_title(title)
    plt.colorbar(im, label="Mean value")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "davies_bouldin"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, m in enumerate(metrics):
        bars = axes[i].bar(ev["model"], ev[m].astype(float),
                           color=[COLORS[j % len(COLORS)] for j in range(len(ev))])
        for b, v in zip(bars, ev[m].astype(float)):
            axes[i].text(b.get_x() + b.get_width() / 2, v, str(round(v, 4)),
                         ha="center", va="bottom", fontsize=8)
        axes[i].set_title(m)
        axes[i].set_ylabel("Score")
    plt.suptitle("Internal clustering evaluation")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "6_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    metrics = ["silhouette", "davies_bouldin", "calinski_harabasz"]
    titles = ["Silhouette (higher better)", "Davies-Bouldin (lower better)", "Calinski-Harabasz (higher better)"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "7_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == K_MAIN)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle(f"Tuning: average effect of each parameter (standard scaler, k={K_MAIN})")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(init + "\nn_init=" + str(n_init))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["silhouette"] for g in groups], tick_labels=names)
    axes[1].set_title("Silhouette over 10 random seeds (higher better)")
    plt.suptitle(f"Tuning: stability of init and n_init (standard scaler, k={K_MAIN})")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_channel_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_cluster_sizes()
    plot_cluster_heatmap("cluster_summary_k3.csv", f"Top 12 channels mean by cluster (k={K_MAIN})", "5_cluster_heatmap_k3.png")
    plot_evaluation()

    # figures from tune_kmean.py (only if it was run)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()

    print("Saved all figures in folder:", FIG_DIR)