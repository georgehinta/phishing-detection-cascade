from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from cascade import ConfidenceGatedFeatureCascade
import config
from feature_groups import ALL_FEATURE_COLUMNS


def get_decision_tree_pipeline():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def get_linear_svm_pipeline():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LinearSVC(
                    class_weight="balanced",
                    random_state=42,
                    max_iter=20000,
                ),
            ),
        ]
    )


def get_random_forest_pipeline():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def get_hybrid_stacking_pipeline():
    logistic_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    max_iter=10000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    random_forest_pipe = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    hgb_pipe = HistGradientBoostingClassifier(random_state=42)

    stacking = StackingClassifier(
        estimators=[
            ("logistic_regression", logistic_pipe),
            ("random_forest", random_forest_pipe),
            ("hist_gradient_boosting", hgb_pipe),
        ],
        final_estimator=LogisticRegression(
            max_iter=10000,
            class_weight="balanced",
            random_state=42,
        ),
        cv=5,
        n_jobs=-1,
    )

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("stacking", stacking),
        ]
    )


def get_all_models():
    return {
        "decision_tree": get_decision_tree_pipeline(),
        "linear_svm": get_linear_svm_pipeline(),
        "reproduced_random_forest": get_random_forest_pipeline(),
        "hybrid_stacked_ensemble": get_hybrid_stacking_pipeline(),
    }


def get_confidence_gated_cascade():
    """Return an instance of the ConfidenceGatedFeatureCascade with config defaults."""
    return ConfidenceGatedFeatureCascade()


def get_baseline_models():
    return {
        "decision_tree": get_decision_tree_pipeline(),
        "linear_svm": get_linear_svm_pipeline(),
        "reproduced_random_forest": get_random_forest_pipeline(),
        "hybrid_stacked_ensemble": get_hybrid_stacking_pipeline(),
    }


def get_all_models_with_cascade():
    models = get_baseline_models()
    models["confidence_gated_cascade"] = get_confidence_gated_cascade()
    return models
