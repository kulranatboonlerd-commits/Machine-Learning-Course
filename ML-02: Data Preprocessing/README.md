# ML-02-Clustering

**EEG Clustering** is a Python machine learning project that applies **K-Means clustering** to multi-channel EEG signals (32 channels, 8,064 samples) to discover latent brain activity patterns without ground-truth labels. The pipeline automates data loading, feature cleaning and scaling, clustering, internal metric evaluation, hyperparameter tuning, and result visualization. All outputs are exported as `.csv` files and `.png` figures.

---

## Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| **Dataset** | `samnikolas/eeg-dataset` (`features_raw.csv` via `kagglehub`) |
| **Samples** | 8,064 EEG signal instances |
| **Features** | 32 EEG channels (`Fp1`, `AF3`, `F3`, `F7`, `FC5`, `FC1`, `C3`, `T7`, `CP5`, `CP1`, `P3`, `P7`, `PO3`, `O1`, `Oz`, `Pz`, `Fp2`, `AF4`, `Fz`, `F4`, `F8`, `FC6`, `FC2`, `Cz`, `C4`, `T8`, `CP6`, `CP2`, `P4`, `P8`, `PO4`, `O2`) |
| **Preprocessing** | Drop artifact column (`Unnamed: 32`) + Feature Standardization |
| **Scaling** | `StandardScaler` (main pipeline); compared against `MinMaxScaler` and `RobustScaler` during tuning |
| **Algorithm** | K-Means (`n_init=10`, `random_state=42`) |
| **Models** | `k = 3` (main multi-cluster model) and `k = 2` (binary comparison) |
| **Choosing $k$** | Elbow method (Inertia) + Silhouette Score across $k = 2\dots10$ |
| **Visualization** | 2D PCA projection (`PC1` vs `PC2`) and channel-wise cluster heatmaps |

---

## Project Structure

```text
ML-02-Clustering/
├── k_cluster_run.py       # Master script to run all 6 pipeline steps in sequence
├── load_data.py           # Step 1: Download dataset -> results/eeg_raw.csv
├── preprocess.py          # Step 2: Clean & scale features -> results/eeg_features.csv, results/eeg_scaled.csv
├── k_mean.py              # Step 3: Elbow analysis, K-Means (k=3, k=2) & PCA -> results/cluster_result.csv
├── evaluation.py          # Step 4: Internal evaluation metrics & cluster summaries -> results/evaluation.csv
├── tune_kmean.py          # Step 5: Grid search & seed stability test -> results/tuning_*.csv
├── plot_result.py         # Step 6: Generate all charts from CSV outputs -> figures/*.png
├── requirements.txt       # Required Python dependencies
├── results/               # Generated .csv tables and cluster assignments
└── figures/               # Generated .png visualizations

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
