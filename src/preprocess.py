import pandas as pd
from sklearn.model_selection import train_test_split

import config
from load_data import load_data


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print("y_train distribution:")
    print(y_train.value_counts().sort_index().rename({0: 'legitimate', 1: 'phishing'}))
    print("y_test distribution:")
    print(y_test.value_counts().sort_index().rename({0: 'legitimate', 1: 'phishing'}))

    X_train.to_csv(config.DATA_PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(config.DATA_PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(config.DATA_PROCESSED_DIR / "y_train.csv", index=False, header=True)
    y_test.to_csv(config.DATA_PROCESSED_DIR / "y_test.csv", index=False, header=True)

    print(f"Saved processed data to {config.DATA_PROCESSED_DIR}")


if __name__ == "__main__":
    main()
