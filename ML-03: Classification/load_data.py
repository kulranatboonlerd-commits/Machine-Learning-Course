import pandas as pd
import config


def main() -> pd.DataFrame:
    df = pd.read_csv(config.RAW_DATA_FILE)

    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "n_unique": df.nunique().values,
    })

    out_path = config.CSV_DIR / "01_data_summary.csv"
    summary.to_csv(out_path, index=False)

    print(f"[Step 1] Shape: {df.shape}")
    print(f"[Step 1] Saved -> {out_path}")
    return df


if __name__ == "__main__":
    main()