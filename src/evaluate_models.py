import math

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from models import get_all_models_with_cascade


MODEL_NAMES = list(get_all_models_with_cascade().keys())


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


def _false_rates(cm):
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
    return fpr, fnr, tn, fp, fn, tp


def main():
    test_files = [
        config.DATA_PROCESSED_DIR / "X_test.csv",
        config.DATA_PROCESSED_DIR / "y_test.csv",
    ]
    missing = [str(path) for path in test_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Processed test files are missing. Run src/preprocess.py first. "
            f"Missing: {missing}"
        )

    X_test = pd.read_csv(config.DATA_PROCESSED_DIR / "X_test.csv")
    y_test = pd.read_csv(config.DATA_PROCESSED_DIR / "y_test.csv").iloc[:, 0]

    training_times_path = config.RESULTS_DIR / "training_times.csv"
    if training_times_path.exists():
        training_times = pd.read_csv(training_times_path).set_index("model")
    else:
        training_times = pd.DataFrame(columns=["model", "train_time_seconds"]).set_index("model")

    metrics_records = []
    predictions = {"true_label": y_test}

    for model_name in MODEL_NAMES:
        model_path = config.MODEL_DIR / f"{model_name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model {model_name} not found at {model_path}. "
                "Run src/train_models.py first."
            )

        model = joblib.load(model_path)
        print(f"Evaluating {model_name}...")
        start = pd.Timestamp.now()

        if model_name == "confidence_gated_cascade":
            routing = model.get_routing_details(X_test)
            routing["true_label"] = y_test.values
            routing.to_csv(config.RESULTS_DIR / "cascade_routing.csv", index=False)

            total = len(routing)
            s1 = (routing["stage_used"] == 1).sum()
            s2 = (routing["stage_used"] == 2).sum()
            s3 = (routing["stage_used"] == 3).sum()

            stage_summary = {
                "total_test_samples": total,
                "stage1_count": int(s1),
                "stage1_pct": float(s1 / total),
                "stage2_count": int(s2),
                "stage2_pct": float(s2 / total),
                "stage3_count": int(s3),
                "stage3_pct": float(s3 / total),
                "avoided_content_pct": float((s1) / total),
                "avoided_external_pct": float((s1 + s2) / total),
                "avg_features_accessed": float(routing["features_accessed"].mean()),
                "min_features_accessed": int(routing["features_accessed"].min()),
                "max_features_accessed": int(routing["features_accessed"].max()),
                "stage1_threshold": getattr(model, "stage1_confidence_threshold_", np.nan),
                "stage2_threshold": getattr(model, "stage2_confidence_threshold_", np.nan),
            }
            pd.DataFrame([stage_summary]).to_csv(
                config.RESULTS_DIR / "cascade_stage_summary.csv", index=False
            )

        y_pred = model.predict(X_test)
        predict_time = (pd.Timestamp.now() - start).total_seconds()

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro")

        roc_auc = _compute_roc_auc(model, X_test, y_test)
        ap = np.nan
        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)[:, 1]
                ap = average_precision_score(y_test, probs)
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                ap = average_precision_score(y_test, scores)
        except Exception:
            ap = np.nan

        cm = confusion_matrix(y_test, y_pred)
        fpr, fnr, tn, fp, fn, tp = _false_rates(cm)

        metrics_records.append(
            {
                "model": model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "macro_f1": macro_f1,
                "average_precision": ap,
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
                "roc_auc": roc_auc,
                "train_time_seconds": (
                    float(training_times.loc[model_name, "train_time_seconds"])
                    if model_name in training_times.index
                    else np.nan
                ),
                "predict_time_seconds": predict_time,
            }
        )

        predictions[f"{model_name}_pred"] = y_pred

        try:
            if hasattr(model, "predict_proba"):
                predictions[f"{model_name}_prob"] = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                predictions[f"{model_name}_score"] = model.decision_function(X_test)
        except Exception:
            pass

        confusion_df = pd.DataFrame([{"tn": tn, "fp": fp, "fn": fn, "tp": tp}])
        confusion_df.to_csv(
            config.CONFUSION_MATRIX_DIR / f"{model_name}_confusion_matrix.csv",
            index=False,
        )

        try:
            estimator = None
            if hasattr(model, "named_steps") and "model" in model.named_steps:
                estimator = model.named_steps["model"]
            elif hasattr(model, "named_steps") and "stacking" in model.named_steps:
                estimator = model.named_steps["stacking"]
            else:
                estimator = model

            if hasattr(estimator, "feature_importances_"):
                importances = estimator.feature_importances_
                feature_names = list(X_test.columns)
                fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
                fi_df = fi_df.sort_values("importance", ascending=False)
                fi_df.to_csv(
                    config.FEATURE_IMPORTANCE_DIR
                    / f"{model_name}_feature_importance.csv",
                    index=False,
                )
        except Exception:
            pass

    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    print(f"Saved metrics to {config.RESULTS_DIR / 'metrics.csv'}")

    predictions_df = pd.DataFrame(predictions)
    predictions_df.to_csv(config.RESULTS_DIR / "predictions.csv", index=False)
    print(f"Saved predictions to {config.RESULTS_DIR / 'predictions.csv'}")


if __name__ == "__main__":
    main()
