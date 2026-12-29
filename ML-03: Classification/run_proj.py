import load_data
import plot_data
import train_model


def main() -> None:
    load_data.main()
    plot_data.main()
    train_model.main()
    print("[DONE] Full ML-03 pipeline completed.")


if __name__ == "__main__":
    main()