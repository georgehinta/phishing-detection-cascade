import matplotlib.pyplot as plt
import pandas as pd

import config


def _save_figure(fig, filename):
    fig.savefig(config.FIGURES_DIR / filename, bbox_inches="tight")
    fig.savefig(config.REPORT_FIGURES_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def plot_metrics():
    metrics = pd.read_csv(config.RESULTS_DIR / "metrics.csv")
    metrics = metrics.set_index("model")
    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_negative_rate",
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        metrics[metric].plot(kind="bar", ax=ax, color="#4c72b0")
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xlabel("Model")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        _save_figure(fig, f"{metric}_comparison.png")


def plot_confusion_matrix(model_name):
    cm_path = config.CONFUSION_MATRIX_DIR / f"{model_name}_confusion_matrix.csv"
    cm = pd.read_csv(cm_path).iloc[0].to_dict()
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    matrix = [[tn, fp], [fn, tp]]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = ["Legitimate", "Phishing"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Predicted legitimate", "Predicted phishing"],
        yticklabels=["Actual legitimate", "Actual phishing"],
        title=f"Confusion Matrix: {model_name.replace('_', ' ').title()}",
    )

    thresh = max(matrix[0] + matrix[1]) / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                matrix[i][j],
                ha="center",
                va="center",
                color="white" if matrix[i][j] > thresh else "black",
            )

    fig.tight_layout()
    _save_figure(fig, f"{model_name}_confusion_matrix.png")


def main():
    plot_metrics()
    for model_name in [
        "decision_tree",
        "linear_svm",
        "reproduced_random_forest",
        "hybrid_stacked_ensemble",
        "confidence_gated_cascade",
    ]:
        try:
            plot_confusion_matrix(model_name)
        except Exception:
            pass

    try:
        routing = pd.read_csv(config.RESULTS_DIR / "cascade_routing.csv")
        counts = routing["stage_used"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Stage 1", "Stage 2", "Stage 3"], [counts.get(1, 0), counts.get(2, 0), counts.get(3, 0)], color="#4c72b0")
        ax.set_ylabel("Number of samples")
        ax.set_title("Cascade Stage Usage")
        _save_figure(fig, "cascade_stage_usage.png")

        avg_accessed = routing["features_accessed"].mean()
        try:
            X_test = pd.read_csv(config.DATA_PROCESSED_DIR / "X_test.csv")
            full_features = X_test.shape[1]
        except Exception:
            full_features = 87

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Cascade avg", "Full model"], [avg_accessed, full_features], color=["#4c72b0", "#55a868"])
        ax.set_ylabel("Average simulated features accessed")
        ax.set_title("Cascade Feature Access")
        _save_figure(fig, "cascade_feature_access.png")
    except Exception:
        pass
    print(f"Saved figures to {config.FIGURES_DIR} and {config.REPORT_FIGURES_DIR}")


if __name__ == "__main__":
    main()
