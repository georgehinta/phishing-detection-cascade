from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    precision_score,
)
from sklearn.preprocessing import StandardScaler

import config
from feature_groups import (
    URL_FEATURE_COLUMNS,
    URL_CONTENT_FEATURE_COLUMNS,
    ALL_FEATURE_COLUMNS,
)


class ConfidenceGatedFeatureCascade(BaseEstimator, ClassifierMixin):
    """A three-stage classifier that routes samples based on prediction confidence."""

    def __init__(
        self,
        stage1_threshold: Optional[float] = None,
        stage2_threshold: Optional[float] = None,
        candidate_thresholds: Optional[list] = None,
        validation_size: float = config.CASCADE_VALIDATION_SIZE,
        random_state: int = config.RANDOM_STATE,
    ) -> None:
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold
        self.candidate_thresholds = (
            candidate_thresholds if candidate_thresholds is not None else config.CASCADE_CANDIDATE_THRESHOLDS
        )
        self.validation_size = validation_size
        self.random_state = random_state

        self.stage1_model_ = None
        self.stage2_model_ = None
        self.stage3_model_ = None
        self.threshold_search_results_ = None
        self.threshold_selection_summary_ = None

    def _validate_input(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("ConfidenceGatedFeatureCascade requires a pandas DataFrame as input")
        missing = set(ALL_FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Missing expected feature columns: {sorted(missing)}")
        dup = [c for c in X.columns if X.columns.tolist().count(c) > 1]
        if dup:
            raise ValueError(f"Duplicate column names found: {dup}")

    def _build_stage_models(self):
        stage1 = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=10000,
                        class_weight="balanced",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

        stage2 = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(random_state=self.random_state),
                ),
            ]
        )

        stage3 = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=self.random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        return stage1, stage2, stage3

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ConfidenceGatedFeatureCascade":
        self._validate_input(X)

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=self.validation_size,
            stratify=y,
            random_state=self.random_state,
        )

        t1_tmp, t2_tmp, t3_tmp = self._build_stage_models()
        t1_tmp.fit(X_train[URL_FEATURE_COLUMNS], y_train)
        t2_tmp.fit(X_train[URL_CONTENT_FEATURE_COLUMNS], y_train)
        t3_tmp.fit(X_train[ALL_FEATURE_COLUMNS], y_train)

        p1 = self._safe_proba(t1_tmp, X_val[URL_FEATURE_COLUMNS])
        p2 = self._safe_proba(t2_tmp, X_val[URL_CONTENT_FEATURE_COLUMNS])
        p3 = self._safe_proba(t3_tmp, X_val[ALL_FEATURE_COLUMNS])

        y3_pred = (p3 >= 0.5).astype(int)
        ref_recall = recall_score(y_val, y3_pred)
        ref_macro_f1 = f1_score(y_val, y3_pred, average="macro")

        results = []
        for t1 in self.candidate_thresholds:
            for t2 in self.candidate_thresholds:
                final_probs = []
                stage_used = []
                for i in range(len(y_val)):
                    prob1 = p1[i]
                    conf1 = max(prob1, 1 - prob1)
                    if conf1 >= t1:
                        final_probs.append(prob1)
                        stage_used.append(1)
                        continue

                    prob2 = p2[i]
                    conf2 = max(prob2, 1 - prob2)
                    if conf2 >= t2:
                        final_probs.append(prob2)
                        stage_used.append(2)
                        continue

                    final_probs.append(p3[i])
                    stage_used.append(3)

                final_probs = np.array(final_probs)
                y_pred = (final_probs >= 0.5).astype(int)

                accuracy = accuracy_score(y_val, y_pred)
                precision = precision_score(y_val, y_pred, zero_division=0)
                recall = recall_score(y_val, y_pred, zero_division=0)
                macro_f1 = f1_score(y_val, y_pred, average="macro")

                n = len(y_val)
                s1 = sum(1 for s in stage_used if s == 1)
                s2 = sum(1 for s in stage_used if s == 2)
                s3 = sum(1 for s in stage_used if s == 3)

                prop_s1 = s1 / n
                prop_s2 = s2 / n
                prop_s3 = s3 / n

                avg_features = (s1 * len(URL_FEATURE_COLUMNS) + s2 * len(URL_CONTENT_FEATURE_COLUMNS) + s3 * len(ALL_FEATURE_COLUMNS)) / n

                feasible = (recall >= (ref_recall - config.CASCADE_PERMITTED_RECALL_DROP)) and (
                    macro_f1 >= (ref_macro_f1 - config.CASCADE_PERMITTED_MACRO_F1_DROP)
                )

                results.append(
                    {
                        "stage1_threshold": t1,
                        "stage2_threshold": t2,
                        "accuracy": accuracy,
                        "precision": precision,
                        "recall": recall,
                        "macro_f1": macro_f1,
                        "feasible": feasible,
                        "prop_stage1": prop_s1,
                        "prop_stage2": prop_s2,
                        "prop_stage3": prop_s3,
                        "avg_features_accessed": avg_features,
                        "ref_recall": ref_recall,
                        "ref_macro_f1": ref_macro_f1,
                    }
                )

        df_results = pd.DataFrame(results)
        self.threshold_search_results_ = df_results

        feasible_df = df_results[df_results["feasible"]].copy()
        selected = None
        if not feasible_df.empty:
            feasible_df = feasible_df.sort_values(
                by=["prop_stage3", "prop_stage2", "macro_f1", "recall", "avg_features_accessed", "stage1_threshold", "stage2_threshold"],
                ascending=[True, True, False, False, True, False, False],
            )
            selected = feasible_df.iloc[0]
        else:
            df = df_results.sort_values(
                by=["macro_f1", "recall", "avg_features_accessed"],
                ascending=[False, False, True],
            )
            selected = df.iloc[0]

        self.threshold_selection_summary_ = selected.to_dict()
        self.stage1_confidence_threshold_ = float(selected["stage1_threshold"])
        self.stage2_confidence_threshold_ = float(selected["stage2_threshold"])

        s1, s2, s3 = self._build_stage_models()
        s1.fit(X[URL_FEATURE_COLUMNS], y)
        s2.fit(X[URL_CONTENT_FEATURE_COLUMNS], y)
        s3.fit(X[ALL_FEATURE_COLUMNS], y)

        self.stage1_model_ = s1
        self.stage2_model_ = s2
        self.stage3_model_ = s3

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = len(ALL_FEATURE_COLUMNS)
        self.feature_names_in_ = list(ALL_FEATURE_COLUMNS)

        return self

    def _safe_proba(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        try:
            proba = model.predict_proba(X)
            return np.asarray(proba)[:, 1]
        except Exception:
            pred = model.predict(X)
            return np.asarray(pred).astype(float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._validate_input(X)
        if self.stage1_model_ is None:
            raise ValueError("Cascade is not fitted")

        n = len(X)
        final_probs = np.zeros(n, dtype=float)

        p1 = self._safe_proba(self.stage1_model_, X[URL_FEATURE_COLUMNS])
        conf1 = np.maximum(p1, 1 - p1)
        mask_s1 = conf1 >= self.stage1_confidence_threshold_

        final_probs[mask_s1] = p1[mask_s1]

        unresolved_idx = np.where(~mask_s1)[0]
        if len(unresolved_idx) > 0:
            p2 = self._safe_proba(self.stage2_model_, X.iloc[unresolved_idx][URL_CONTENT_FEATURE_COLUMNS])
            conf2 = np.maximum(p2, 1 - p2)
            mask_s2 = conf2 >= self.stage2_confidence_threshold_
            resolved_s2 = unresolved_idx[mask_s2]
            final_probs[resolved_s2] = p2[mask_s2]

            remaining = unresolved_idx[~mask_s2]
            if len(remaining) > 0:
                p3 = self._safe_proba(self.stage3_model_, X.iloc[remaining][ALL_FEATURE_COLUMNS])
                final_probs[remaining] = p3

        legit = 1 - final_probs
        phish = final_probs
        return np.vstack([legit, phish]).T

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)

    def get_routing_details(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)
        if self.stage1_model_ is None:
            raise ValueError("Cascade is not fitted")

        n = len(X)
        rows = []

        p1 = self._safe_proba(self.stage1_model_, X[URL_FEATURE_COLUMNS])
        conf1 = np.maximum(p1, 1 - p1)

        for idx in range(n):
            row = {
                "sample_index": X.index[idx],
                "stage1_probability": float(p1[idx]),
                "stage1_confidence": float(conf1[idx]),
                "stage2_probability": np.nan,
                "stage2_confidence": np.nan,
                "stage3_probability": np.nan,
                "final_probability": np.nan,
                "prediction": np.nan,
                "features_accessed": np.nan,
            }

            if conf1[idx] >= self.stage1_confidence_threshold_:
                row["stage_used"] = 1
                row["final_probability"] = float(p1[idx])
                row["prediction"] = int(p1[idx] >= 0.5)
                row["features_accessed"] = len(URL_FEATURE_COLUMNS)
            else:
                p2 = self._safe_proba(self.stage2_model_, X.iloc[[idx]][URL_CONTENT_FEATURE_COLUMNS])[0]
                conf2 = max(p2, 1 - p2)
                row["stage2_probability"] = float(p2)
                row["stage2_confidence"] = float(conf2)
                if conf2 >= self.stage2_confidence_threshold_:
                    row["stage_used"] = 2
                    row["final_probability"] = float(p2)
                    row["prediction"] = int(p2 >= 0.5)
                    row["features_accessed"] = len(URL_CONTENT_FEATURE_COLUMNS)
                else:
                    p3 = self._safe_proba(self.stage3_model_, X.iloc[[idx]][ALL_FEATURE_COLUMNS])[0]
                    row["stage_used"] = 3
                    row["stage3_probability"] = float(p3)
                    row["final_probability"] = float(p3)
                    row["prediction"] = int(p3 >= 0.5)
                    row["features_accessed"] = len(ALL_FEATURE_COLUMNS)

            rows.append(row)

        df = pd.DataFrame(rows)
        df = df.set_index("sample_index").reindex(X.index).reset_index()
        return df

    def get_threshold_search_results(self) -> pd.DataFrame:
        return self.threshold_search_results_
