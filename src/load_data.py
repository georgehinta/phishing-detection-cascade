import pandas as pd

import config


def load_data():
    if not config.DATA_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {config.DATA_RAW_PATH}\n"
            "Download Version 3 of the Web Page Phishing Detection dataset from:\n"
            "https://data.mendeley.com/datasets/c2gw7fy2j4/3\n"
            "Place dataset_B_05_2020.csv in data/raw/ and run the command again."
        )

    df = pd.read_csv(config.DATA_RAW_PATH)
    required_columns = {"url", "status"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}. "
            "Expected at least 'url' and 'status'."
        )

    if df["status"].isnull().any():
        raise ValueError("Found missing values in the status label column.")

    label_map = {"legitimate": 0, "phishing": 1}
    y_raw = df["status"].astype(str).str.strip().str.lower()
    unexpected_labels = set(y_raw.unique()) - set(label_map.keys())
    if unexpected_labels:
        raise ValueError(
            f"Unexpected labels found in status column: {sorted(unexpected_labels)}. "
            "Expected only 'legitimate' and 'phishing'."
        )

    y = y_raw.map(label_map)
    X = df.drop(columns=["url", "status"])

    if X.empty:
        raise ValueError("No feature columns remain after dropping 'url' and 'status'.")

    try:
        X = X.apply(pd.to_numeric, errors="coerce")
    except Exception as exc:
        raise ValueError(
            "Failed to convert feature columns to numeric values. "
            "Check dataset columns for invalid values."
        ) from exc

    non_numeric = X.columns[X.isna().all(axis=0)]
    if len(non_numeric) > 0:
        raise ValueError(
            "The following feature columns could not be converted to numeric values: "
            f"{list(non_numeric)}"
        )

    print(f"Loaded dataset with {X.shape[0]} rows and {X.shape[1]} features.")
    print("Class distribution:")
    print(y.value_counts().sort_index().rename({0: 'legitimate', 1: 'phishing'}))

    return X, y


if __name__ == "__main__":
    load_data()
