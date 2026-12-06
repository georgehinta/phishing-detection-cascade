import time

import joblib
import pandas as pd

import config
from models import get_all_models_with_cascade


def main():
    training_files = [
        config.DATA_PROCESSED_DIR / "X_train.csv",
        config.DATA_PROCESSED_DIR / "y_train.csv",
    ]
    missing = [str(path) for path in training_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Processed training files are missing. Run src/preprocess.py first. "
            f"Missing: {missing}"
        )

    X_train = pd.read_csv(config.DATA_PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(config.DATA_PROCESSED_DIR / "y_train.csv").iloc[:, 0]
    models = get_all_models_with_cascade()
    training_records = []

    for model_name, pipeline in models.items():
        print(f"Training {model_name}...")
        start = time.perf_counter()
        try:
            pipeline.fit(X_train, y_train)
            elapsed = time.perf_counter() - start
            joblib.dump(pipeline, config.MODEL_DIR / f"{model_name}.joblib")
            training_records.append(
                {"model": model_name, "train_time_seconds": elapsed}
            )
            print(f"Saved trained model to {config.MODEL_DIR / f'{model_name}.joblib'}")
        except Exception as error:
            elapsed = time.perf_counter() - start
            print(f"Failed training {model_name}: {error}")
            training_records.append(
                {"model": model_name, "train_time_seconds": float("nan")}
            )

        if model_name == "confidence_gated_cascade":
            try:
                if hasattr(pipeline, "threshold_search_results_") and pipeline.threshold_search_results_ is not None:
                    pipeline.threshold_search_results_.to_csv(
                        config.RESULTS_DIR / "cascade_threshold_search.csv", index=False
                    )
                if hasattr(pipeline, "threshold_selection_summary_") and pipeline.threshold_selection_summary_ is not None:
                    pd.DataFrame([pipeline.threshold_selection_summary_]).to_csv(
                        config.RESULTS_DIR / "cascade_threshold_selection.csv", index=False
                    )
            except Exception as e:
                print(f"Failed to export cascade threshold info: {e}")

    pd.DataFrame(training_records).to_csv(
        config.RESULTS_DIR / "training_times.csv", index=False
    )
    print(f"Saved training times to {config.RESULTS_DIR / 'training_times.csv'}")


if __name__ == "__main__":
    main()
