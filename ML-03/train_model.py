import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import config
import load_data


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = df.copy()

    # แปลง TotalCharges ที่มักมีช่องว่างให้เป็นตัวเลข แล้วจัดการค่าหาย
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    y = (data[config.TARGET_COL] == "Yes").astype(int)
    X = data.drop(columns=[config.TARGET_COL])

    # แปลงฟีเจอร์หมวดหมู่เป็นตัวเลข
    X = pd.get_dummies(X, drop_first=False)
    return X, y


def main() -> None:
    df = load_data.main()
    X, y = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    joblib.dump(model, config.MODEL_DIR / "decision_tree_churn.joblib")
    pd.Series(X.columns, name="feature").to_csv(
        config.CSV_DIR / "02_feature_columns.csv", index=False
    )

    rules_text = export_text(model, feature_names=list(X.columns))
    rules_path = config.MODEL_DIR / "decision_tree_rules.txt"
    rules_path.write_text(rules_text, encoding="utf-8")

    metrics = pd.DataFrame([{
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }])
    metrics.to_csv(config.CSV_DIR / "03_dt_metrics.csv", index=False)

    report_text = classification_report(
        y_test, y_pred, target_names=["No Churn", "Churn"], digits=4
    )
    (config.CSV_DIR / "03_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: No", "Pred: Yes"],
        yticklabels=["Actual: No", "Actual: Yes"],
        ax=ax,
    )
    ax.set_title("Decision Tree Confusion Matrix")
    fig.tight_layout()
    fig.savefig(config.PLOT_DIR / "05_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(
        model,
        feature_names=list(X.columns),
        class_names=["No Churn", "Churn"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(config.PLOT_DIR / "06_decision_tree.png", dpi=150)
    plt.close(fig)

    print(f"[Step 3] Metrics: {metrics.to_dict(orient='records')[0]}")
    print(f"[Step 3] Saved rules -> {rules_path}")


if __name__ == "__main__":
    main()