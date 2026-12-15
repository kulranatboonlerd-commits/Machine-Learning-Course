# load_data.py
# Step 1: Load raw EEG features from samnikolas/eeg-dataset
# Each row = 1 EEG sample across 32 channels (plus trailing Unnamed: 32 if present)
# Output: results/eeg_raw.csv

import os
import kagglehub
import pandas as pd

DATASET_HANDLE = "samnikolas/eeg-dataset"
CSV_FILENAME = "features_raw.csv"
OUT_DIR = "results"


def find_csv_file(dataset_dir: str, filename: str = CSV_FILENAME) -> str:
    # ค้นหาไฟล์ features_raw.csv ในโฟลเดอร์ที่ดาวน์โหลดมา
    direct_path = os.path.join(dataset_dir, filename)
    if os.path.isfile(direct_path):
        return direct_path

    for root, _, files in os.walk(dataset_dir):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(f"Could not find {filename} inside {dataset_dir}")


def load_eeg_features(
    dataset_handle: str = DATASET_HANDLE,
    filename: str = CSV_FILENAME,
) -> pd.DataFrame:
    dataset_dir = kagglehub.dataset_download(dataset_handle)
    csv_path = find_csv_file(dataset_dir, filename)
    df = pd.read_csv(csv_path)
    return df


def load_all_data() -> pd.DataFrame:
    df = load_eeg_features()
    print("Loaded dataset:", DATASET_HANDLE, "| File:", CSV_FILENAME)
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data()
    print("Data shape:", df.shape)
    print("Columns count:", len(df.columns))

    out_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)