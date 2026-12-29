from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_"
CSV_DIR = BASE_DIR / "result_csv"
PLOT_DIR = BASE_DIR / "result_plot"
MODEL_DIR = BASE_DIR / "model"

RAW_DATA_FILE = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET_COL = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2