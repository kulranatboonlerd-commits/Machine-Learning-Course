import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import config
import load_data


def main() -> None:
    df = load_data.main()
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x=config.TARGET_COL, ax=ax)
    ax.set_title("Churn Distribution")
    fig.tight_layout()
    fig.savefig(config.PLOT_DIR / "01_churn_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="tenure", hue=config.TARGET_COL, bins=30, kde=True, ax=ax)
    ax.set_title("Tenure by Churn")
    fig.tight_layout()
    fig.savefig(config.PLOT_DIR / "02_tenure_by_churn.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x=config.TARGET_COL, y="MonthlyCharges", ax=ax)
    ax.set_title("Monthly Charges by Churn")
    fig.tight_layout()
    fig.savefig(config.PLOT_DIR / "03_monthly_charges_by_churn.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x="Contract", hue=config.TARGET_COL, ax=ax)
    ax.set_title("Contract Type by Churn")
    fig.tight_layout()
    fig.savefig(config.PLOT_DIR / "04_contract_by_churn.png", dpi=150)
    plt.close(fig)

    print(f"[Step 2] Saved plots -> {config.PLOT_DIR}")


if __name__ == "__main__":
    main()