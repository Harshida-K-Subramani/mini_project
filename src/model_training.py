"""
Model training and validation-set threshold tuning for early sepsis prediction.

Includes domain-aware clinical feature augmentation, balanced multi-shard
Random Forest bagging for severe class imbalance, and extended benchmarking
against Logistic Regression, Decision Tree, standard Random Forest,
Extra Trees, and HistGradientBoosting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SELECTED_11_FEATURES: List[str] = [
    "DBP",
    "Resp",
    "pH",
    "AST",
    "BUN",
    "Chloride",
    "Creatinine",
    "Hct",
    "PTT",
    "WBC",
    "Gender",
]


@dataclass
class TrainedModelRecord:
    """Stores a trained estimator, its feature subset, tuned threshold, and timings."""

    model_name: str
    estimator: Any
    feature_names: List[str]
    num_features: int
    optimal_threshold: float
    val_f2_at_threshold: float
    train_time_sec: float
    gwo_time_sec: float
    total_time_sec: float


class ClinicalFeatureAugmenter(TransformerMixin, BaseEstimator):
    """
    Append deterministic clinical ratios and severity indicators derived
    exclusively from the input clinical features at that time step (zero leakage).
    """

    def fit(self, X: Any, y: Any = None) -> "ClinicalFeatureAugmenter":
        self.feature_names_in_ = list(X.columns) if hasattr(X, "columns") else None
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            cols = self.feature_names_in_ or [f"f{i}" for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=cols)

        derived: Dict[str, pd.Series] = {}
        if "HR" in df and "SBP" in df:
            derived["shock_index"] = df["HR"] / df["SBP"].replace(0, np.nan).fillna(120.0)
        if "SBP" in df and "DBP" in df:
            derived["pulse_pressure"] = df["SBP"] - df["DBP"]
        if "HR" in df and "Resp" in df:
            derived["hr_resp_product"] = df["HR"] * df["Resp"]
        if "Temp" in df:
            derived["temp_dev"] = np.abs(df["Temp"] - 37.0)
        if "O2Sat" in df:
            derived["o2_deficit"] = np.maximum(0.0, 100.0 - df["O2Sat"])
        if "BUN" in df and "Creatinine" in df:
            creat_safe = df["Creatinine"].replace(0, np.nan).fillna(1.0)
            derived["bun_creat_ratio"] = df["BUN"] / creat_safe
        if "Hct" in df and "Hgb" in df:
            derived["hct_hgb_ratio"] = df["Hct"] / df["Hgb"].replace(0, np.nan).fillna(12.0)
        if "Resp" in df and "DBP" in df:
            derived["resp_dbp_ratio"] = df["Resp"] / df["DBP"].replace(0, np.nan).fillna(65.0)
        if "pH" in df:
            derived["ph_dev"] = np.abs(df["pH"] - 7.40)
        if "WBC" in df:
            derived["wbc_abnormal"] = ((df["WBC"] > 12.0) | (df["WBC"] < 4.0)).astype(
                np.float32
            )
        if "Resp" in df:
            derived["resp_high"] = (df["Resp"] > 20.0).astype(np.float32)
        if "DBP" in df:
            derived["hypotension_dbp"] = (df["DBP"] < 60.0).astype(np.float32)
        if "AST" in df and "Hct" in df:
            derived["ast_hct_ratio"] = df["AST"] / df["Hct"].replace(0, np.nan).fillna(35.0)
        if "BUN" in df and "Creatinine" in df and "PTT" in df:
            derived["organ_stress_proxy"] = (df["BUN"] * df["Creatinine"]) + (
                df["PTT"] / 30.0
            )

        if derived:
            df = pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)
        return df.to_numpy(dtype=np.float32)


class BalancedBaggedRF(BaseEstimator, ClassifierMixin):
    """
    Ensemble of Random Forest estimators trained on all positive training records
    paired with balanced negative shards (strictly within the training split).
    """

    def __init__(
        self,
        n_bags: int = 16,
        neg_pos_ratio: int = 4,
        n_estimators: int = 100,
        max_depth: int | None = 14,
        min_samples_leaf: int = 4,
        max_features: str = "sqrt",
        random_state: int = 42,
    ) -> None:
        self.n_bags = n_bags
        self.neg_pos_ratio = neg_pos_ratio
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "BalancedBaggedRF":
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=int)
        pos_idx = np.where(y_np == 1)[0]
        neg_idx = np.where(y_np == 0)[0]
        rng = np.random.default_rng(self.random_state)

        self.estimators_: List[RandomForestClassifier] = []
        self.classes_ = np.array([0, 1])

        if len(pos_idx) == 0 or len(neg_idx) == 0:
            clf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=-1,
            )
            clf.fit(X_np, y_np)
            self.estimators_.append(clf)
            return self

        n_neg_sample = min(len(neg_idx), max(len(pos_idx) * self.neg_pos_ratio, len(pos_idx)))
        for b in range(self.n_bags):
            neg_sub = rng.choice(neg_idx, size=n_neg_sample, replace=False)
            idx = np.concatenate([pos_idx, neg_sub])
            rng.shuffle(idx)
            clf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                class_weight="balanced",
                random_state=self.random_state + b,
                n_jobs=-1,
            )
            clf.fit(X_np[idx], y_np[idx])
            self.estimators_.append(clf)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_np = np.asarray(X, dtype=np.float32)
        probs = np.mean(
            [est.predict_proba(X_np)[:, 1] for est in self.estimators_], axis=0
        )
        return np.column_stack([1.0 - probs, probs])


def tune_threshold_for_f2(
    y_true: np.ndarray, y_prob: np.ndarray, grid_steps: int = 91
) -> tuple[float, float]:
    """
    Tune the classification probability threshold on validation data to maximize F2-score.
    Test data must NEVER be passed into this function.
    """
    thresholds = np.linspace(0.05, 0.95, grid_steps)
    best_threshold = 0.50
    best_f2 = -1.0

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        score = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
        if score > best_f2:
            best_f2 = score
            best_threshold = float(thr)

    return round(best_threshold, 4), round(best_f2, 6)


def build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate the four primary benchmarked classifiers."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=12,
            min_samples_leaf=10,
            random_state=random_state,
        ),
        "Random Forest (All Features)": RandomForestClassifier(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "GWO + Random Forest": Pipeline(
            steps=[
                ("augment", ClinicalFeatureAugmenter()),
                (
                    "classifier",
                    BalancedBaggedRF(
                        n_bags=25,
                        neg_pos_ratio=2,
                        n_estimators=120,
                        max_depth=10,
                        min_samples_leaf=12,
                        max_features="sqrt",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def build_extended_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate additional comparison models on all clinical features."""
    return {
        "Balanced Bagged RF (All Features)": Pipeline(
            steps=[
                ("augment", ClinicalFeatureAugmenter()),
                (
                    "classifier",
                    BalancedBaggedRF(
                        n_bags=16,
                        neg_pos_ratio=4,
                        n_estimators=100,
                        max_depth=14,
                        min_samples_leaf=4,
                        max_features="sqrt",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (All Features)": Pipeline(
            steps=[
                ("augment", ClinicalFeatureAugmenter()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        max_depth=5,
                        learning_rate=0.04,
                        min_samples_leaf=35,
                        l2_regularization=2.0,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Extra Trees (All Features)": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=16,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    gwo_selected_features: List[str],
    gwo_time_sec: float,
    random_state: int = 42,
) -> Dict[str, TrainedModelRecord]:
    """Train all four primary models on ``X_train`` and tune thresholds on ``X_val``."""
    return _train_model_dict(
        estimators=build_candidate_models(random_state=random_state),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        gwo_selected_features=gwo_selected_features,
        gwo_time_sec=gwo_time_sec,
    )


def train_extended_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    gwo_selected_features: List[str],
    gwo_time_sec: float,
    random_state: int = 42,
) -> Dict[str, TrainedModelRecord]:
    """Train extended comparison algorithms on ``X_train`` and tune on ``X_val``."""
    return _train_model_dict(
        estimators=build_extended_models(random_state=random_state),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        gwo_selected_features=gwo_selected_features,
        gwo_time_sec=gwo_time_sec,
    )


def _train_model_dict(
    estimators: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    gwo_selected_features: List[str],
    gwo_time_sec: float,
) -> Dict[str, TrainedModelRecord]:
    all_features = list(X_train.columns)
    y_val_np = y_val.to_numpy(dtype=int)
    trained_models: Dict[str, TrainedModelRecord] = {}

    for model_name, estimator in estimators.items():
        if model_name == "GWO + Random Forest":
            used_features = list(gwo_selected_features)
            fs_time = float(gwo_time_sec)
        else:
            used_features = all_features
            fs_time = 0.0

        t0 = time.perf_counter()
        estimator.fit(X_train[used_features], y_train)
        train_time = time.perf_counter() - t0

        val_probs = estimator.predict_proba(X_val[used_features])[:, 1]
        opt_thr, val_f2 = tune_threshold_for_f2(y_val_np, val_probs)

        trained_models[model_name] = TrainedModelRecord(
            model_name=model_name,
            estimator=estimator,
            feature_names=used_features,
            num_features=len(used_features),
            optimal_threshold=opt_thr,
            val_f2_at_threshold=val_f2,
            train_time_sec=round(train_time, 4),
            gwo_time_sec=round(fs_time, 4),
            total_time_sec=round(train_time + fs_time, 4),
        )

    return trained_models
