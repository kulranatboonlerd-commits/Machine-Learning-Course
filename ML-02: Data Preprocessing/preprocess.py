# preprocess.py
# Step 2: Prepare EEG data for clustering
#   2.1 Drop trailing/empty columns (e.g., Unnamed: 32) and all-NaN columns
#   2.2 Select numeric channel features and drop any remaining NaN rows
#   2.3 Scale features using StandardScaler
# Input : results/eeg_raw.csv (or passed DataFrame)
# Output: results/eeg_features.csv and results/eeg_scaled.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

OUT_DIR = "results"


def preprocess_eeg_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    ทำความสะอาดข้อมูล EEG และทำ StandardScaler
    คืนค่า:
      - numeric_df: ข้อมูลตัวเลขที่เอาคอลัมน์ขยะ/NaN ออกแล้ว
      - scaled_df: ข้อมูลที่ผ่านการทำ StandardScaler พร้อมเข้าโมเดล Clustering
    """
    cleaned_df = df.copy()

    # 1. ลบคอลัมน์ขยะที่ขึ้นต้นด้วย Unnamed:
    unnamed_cols = [c for c in cleaned_df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        cleaned_df = cleaned_df.drop(columns=unnamed_cols)

    # 2. ลบคอลัมน์ที่ทุกแถวเป็น NaN
    cleaned_df = cleaned_df.dropna(axis=1, how="all")

    # 3. เลือกเฉพาะคอลัมน์ตัวเลข และตัดแถวที่มี NaN หากหลงเหลือ
    numeric_df = cleaned_df.select_dtypes(include="number").dropna(axis=0)

    # 4. ปรับสเกลข้อมูลด้วย StandardScaler
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(numeric_df)
    scaled_df = pd.DataFrame(scaled_array, columns=numeric_df.columns, index=numeric_df.index)

    return numeric_df, scaled_df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    raw_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    raw_df = pd.read_csv(raw_path)
    print("Raw data:", raw_df.shape)

    numeric_df, scaled_df = preprocess_eeg_data(raw_df)

    feat_out = os.path.join(OUT_DIR, "eeg_features.csv")
    scaled_out = os.path.join(OUT_DIR, "eeg_scaled.csv")

    numeric_df.to_csv(feat_out, index=False)
    scaled_df.to_csv(scaled_out, index=False)

    print("Feature table:", numeric_df.shape)
    print("Scaled table:", scaled_df.shape)
    print("Any NaN left?:", int(scaled_df.isna().sum().sum()))
    print("Saved ->", feat_out)
    print("Saved ->", scaled_out)