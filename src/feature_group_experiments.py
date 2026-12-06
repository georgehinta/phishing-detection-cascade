import time
import pandas as pd
import numpy as np

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from models import get_baseline_models
from feature_groups import (
    URL_FEATURE_COLUMNS,
    CONTENT_FEATURE_COLUMNS,
    EXTERNAL_FEATURE_COLUMNS,
    ALL_FEATURE_COLUMNS,
)


def _compute_roc_auc(model, X, y):
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)[:, 1]
            return roc_auc_score(y, proba)
        except Exception:
            return np.nan
    if hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X)
            return roc_auc_score(y, scores)
        except Exception:
            return np.nan
    return np.nan


def main():
    X_train = pd.read_csv(config.DATA_PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(config.DATA_PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(config.DATA_PROCESSED_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(config.DATA_PROCESSED_DIR / "y_test.csv").iloc[:, 0]

    models = get_baseline_models()

    groups = {
        "url_only": URL_FEATURE_COLUMNS,
        "content_only": CONTENT_FEATURE_COLUMNS,
        "external_only": EXTERNAL_FEATURE_COLUMNS,
        "all_features": ALL_FEATURE_COLUMNS,
    }
    records = []

    for group_name, group_cols in groups.items():
        print(f"Running experiments for feature group: {group_name} ({len(group_cols)} features)")
        Xtr = X_train[group_cols]
        Xte = X_test[group_cols]

        for model_name, pipeline in models.items():
            model = clone(pipeline)
            print(f"  Training {model_name} on {group_name}...")
            t0 = time.perf_counter()
            try:
                model.fit(Xtr, y_train)
                train_time = time.perf_counter() - t0
            except Exception as e:
                print(f"    Failed to train {model_name} on {group_name}: {e}")
                train_time = np.nan
                records.append(
                    {
                        "feature_group": group_name,
                        "model": model_name,
                        "accuracy": np.nan,
                        "precision": np.nan,
                        "recall": np.nan,
                        "f1": np.nan,
                        "false_positive_rate": np.nan,
                        "false_negative_rate": np.nan,
                        "roc_auc": np.nan,
                        "train_time_seconds": train_time,
                        "predict_time_seconds": np.nan,
                        "experiment_status": "failed",
                        "error_message": str(e),
                    }
                )
                continue

            pt0 = pd.Timestamp.now()
            try:
                y_pred = model.predict(Xte)
            except Exception as e:
                print(f"    Failed to predict {model_name} on {group_name}: {e}")
                records.append(
                    {
                        "feature_group": group_name,
                        "model": model_name,
                        "accuracy": np.nan,
                        "precision": np.nan,
                        "recall": np.nan,
                        "f1": np.nan,
                        "false_positive_rate": np.nan,
                        "false_negative_rate": np.nan,
                        "roc_auc": np.nan,
                        "train_time_seconds": train_time,
                        "predict_time_seconds": np.nan,
                        "experiment_status": "failed",
                        "error_message": str(e),
                    }
                )
                continue
            predict_time = (pd.Timestamp.now() - pt0).total_seconds()

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = _compute_roc_auc(model, Xte, y_test)
            cm = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
            fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan

            records.append(
                {
                    "feature_group": group_name,
                    "model": model_name,
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "false_positive_rate": fpr,
                    "false_negative_rate": fnr,
                    "roc_auc": roc_auc,
                    "train_time_seconds": train_time,
                    "predict_time_seconds": predict_time,
                    "experiment_status": "success",
                    "error_message": "",
                }
            )

            conf_df = pd.DataFrame([{"tn": tn, "fp": fp, "fn": fn, "tp": tp}])
            conf_df.to_csv(
                config.CONFUSION_MATRIX_DIR / f"{model_name}_{group_name}_confusion_matrix.csv",
                index=False,
            )

    out = pd.DataFrame(records)
    out.to_csv(config.RESULTS_DIR / "feature_group_metrics.csv", index=False)
    print(f"Saved feature group metrics to {config.RESULTS_DIR / 'feature_group_metrics.csv'}")


if __name__ == "__main__":
    main()
