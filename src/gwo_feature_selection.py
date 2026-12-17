"""
Grey Wolf Optimizer (GWO) for binary feature selection in early sepsis prediction.

Optimizes a multi-objective probability-aware fitness function combining ROC-AUC,
Average Precision (PR-AUC), threshold-tuned F2-score, and feature-subset reduction
using the Alpha, Beta, and Delta wolf leadership hierarchy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, fbeta_score, roc_auc_score


@dataclass
class GWOResult:
    """Outputs and convergence history of Grey Wolf Optimizer feature selection."""

    selected_features: List[str]
    selected_mask: np.ndarray
    best_fitness: float
    best_f2: float
    best_roc_auc: float
    num_original_features: int
    num_selected_features: int
    feature_reduction_pct: float
    optimization_time_sec: float
    history: pd.DataFrame
    feature_selection_votes: pd.DataFrame
    n_wolves: int
    n_iterations: int
    random_state: int


class GreyWolfFeatureSelector:
    """
    Binary Grey Wolf Optimizer (GWO) wrapper around Random Forest for feature selection.

    Fitness (minimized):
        score = 0.50 * ROC_AUC + 0.30 * best_F2 + 0.20 * PR_AUC
        fitness = alpha_weight * (1.0 - score) + beta_weight * (n_selected / n_total)
    """

    def __init__(
        self,
        n_wolves: int = 15,
        n_iterations: int = 18,
        alpha_weight: float = 0.96,
        beta_weight: float = 0.04,
        rf_n_estimators: int = 80,
        rf_max_depth: Optional[int] = 14,
        neg_pos_eval_ratio: int = 8,
        max_train_eval_samples: Optional[int] = 50000,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        if n_wolves < 3:
            raise ValueError("GWO requires at least 3 wolves (Alpha, Beta, Delta).")
        if n_iterations < 1:
            raise ValueError("n_iterations must be at least 1.")
        if not np.isclose(alpha_weight + beta_weight, 1.0):
            raise ValueError("alpha_weight + beta_weight must equal 1.0.")

        self.n_wolves = n_wolves
        self.n_iterations = n_iterations
        self.alpha_weight = alpha_weight
        self.beta_weight = beta_weight
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.neg_pos_eval_ratio = neg_pos_eval_ratio
        self.max_train_eval_samples = max_train_eval_samples
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _prepare_eval_train_subset(
        self, X_train: np.ndarray, y_train: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build a balanced training-only subset for fast, unskewed GWO wolf evaluation."""
        pos_idx = np.where(y_train == 1)[0]
        neg_idx = np.where(y_train == 0)[0]

        if len(pos_idx) == 0 or len(neg_idx) == 0:
            return X_train, y_train

        max_pos = len(pos_idx)
        if self.max_train_eval_samples is not None:
            max_pos = min(max_pos, self.max_train_eval_samples // 2)

        pos_sampled = (
            rng.choice(pos_idx, size=max_pos, replace=False)
            if len(pos_idx) > max_pos
            else pos_idx
        )

        target_neg = min(len(neg_idx), len(pos_sampled) * self.neg_pos_eval_ratio)
        if self.max_train_eval_samples is not None:
            target_neg = min(target_neg, self.max_train_eval_samples - len(pos_sampled))
        target_neg = max(target_neg, min(len(neg_idx), len(pos_sampled)))

        neg_sampled = rng.choice(neg_idx, size=target_neg, replace=False)
        combined_idx = np.sort(np.concatenate([pos_sampled, neg_sampled]))
        return X_train[combined_idx], y_train[combined_idx]

    @staticmethod
    def _position_to_mask(
        position: np.ndarray, min_features: int
    ) -> np.ndarray:
        """Convert continuous wolf position in [0, 1]^D to a binary mask with >= min_features."""
        mask = position >= 0.5
        if int(np.sum(mask)) < min_features:
            top_idx = np.argsort(position)[-min_features:]
            mask[top_idx] = True
        return mask

    def _evaluate_mask(
        self,
        mask: np.ndarray,
        X_train_sub: np.ndarray,
        y_train_sub: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        cache: Dict[bytes, Tuple[float, float, float]],
    ) -> Tuple[float, float, float]:
        """Evaluate a candidate feature mask using probability-based ROC-AUC, PR-AUC, and F2."""
        key = mask.tobytes()
        if key in cache:
            return cache[key]

        n_selected = int(np.sum(mask))
        n_total = len(mask)

        clf = RandomForestClassifier(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        clf.fit(X_train_sub[:, mask], y_train_sub)
        y_prob = clf.predict_proba(X_val[:, mask])[:, 1]

        has_both = len(np.unique(y_val)) > 1
        roc_auc = float(roc_auc_score(y_val, y_prob)) if has_both else 0.5
        pr_auc = float(average_precision_score(y_val, y_prob)) if has_both else 0.0
        best_f2 = max(
            float(fbeta_score(y_val, (y_prob >= t).astype(int), beta=2.0, zero_division=0))
            for t in np.linspace(0.10, 0.70, 13)
        )

        combined_score = 0.50 * roc_auc + 0.30 * best_f2 + 0.20 * pr_auc
        fitness = float(
            self.alpha_weight * (1.0 - combined_score)
            + self.beta_weight * (n_selected / max(n_total, 1))
        )
        cache[key] = (fitness, best_f2, roc_auc)
        return fitness, best_f2, roc_auc

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> GWOResult:
        """Run Grey Wolf Optimizer feature selection and return the best feature subset."""
        start_time = time.perf_counter()
        rng = np.random.default_rng(self.random_state)

        feature_names = list(X_train.columns)
        n_features = len(feature_names)
        min_features = min(6, max(1, n_features // 2))

        X_tr_np = X_train.to_numpy(dtype=np.float32)
        y_tr_np = y_train.to_numpy(dtype=int)
        X_val_np = X_val.to_numpy(dtype=np.float32)
        y_val_np = y_val.to_numpy(dtype=int)

        X_tr_sub, y_tr_sub = self._prepare_eval_train_subset(X_tr_np, y_tr_np, rng)

        # Initialize pack uniformly, warm-starting 2 wolves from train-only RF importances
        positions = rng.uniform(0.0, 1.0, size=(self.n_wolves, n_features))
        prior_rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=self.rf_max_depth,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        prior_rf.fit(X_tr_sub, y_tr_sub)
        imp = prior_rf.feature_importances_
        if imp.max() > 0:
            positions[0] = np.clip(0.25 + 0.65 * (imp / imp.max()), 0.0, 1.0)
            positions[1] = np.clip(0.35 + 0.55 * (imp >= np.median(imp)), 0.0, 1.0)

        alpha_pos = np.zeros(n_features, dtype=float)
        alpha_score = float("inf")
        alpha_f2 = 0.0
        alpha_roc = 0.0

        beta_pos = np.zeros(n_features, dtype=float)
        beta_score = float("inf")

        delta_pos = np.zeros(n_features, dtype=float)
        delta_score = float("inf")

        cache: Dict[bytes, Tuple[float, float, float]] = {}
        history_rows = []
        selection_vote_counts = np.zeros(n_features, dtype=int)

        for iteration in range(self.n_iterations):
            iter_fitnesses = []
            iter_f2s = []

            for i in range(self.n_wolves):
                positions[i] = np.clip(positions[i], 0.0, 1.0)
                mask = self._position_to_mask(positions[i], min_features=min_features)
                selection_vote_counts += mask.astype(int)

                fitness, f2, roc = self._evaluate_mask(
                    mask, X_tr_sub, y_tr_sub, X_val_np, y_val_np, cache
                )
                iter_fitnesses.append(fitness)
                iter_f2s.append(f2)

                if fitness < alpha_score:
                    delta_score = beta_score
                    delta_pos = beta_pos.copy()

                    beta_score = alpha_score
                    beta_pos = alpha_pos.copy()

                    alpha_score = fitness
                    alpha_pos = positions[i].copy()
                    alpha_f2 = f2
                    alpha_roc = roc
                elif fitness < beta_score:
                    delta_score = beta_score
                    delta_pos = beta_pos.copy()

                    beta_score = fitness
                    beta_pos = positions[i].copy()
                elif fitness < delta_score:
                    delta_score = fitness
                    delta_pos = positions[i].copy()

            alpha_mask = self._position_to_mask(alpha_pos, min_features=min_features)
            history_rows.append(
                {
                    "iteration": iteration + 1,
                    "best_fitness": round(alpha_score, 6),
                    "best_f2_score": round(alpha_f2, 6),
                    "best_roc_auc": round(alpha_roc, 6),
                    "mean_fitness": round(float(np.mean(iter_fitnesses)), 6),
                    "mean_f2_score": round(float(np.mean(iter_f2s)), 6),
                    "num_selected_features": int(np.sum(alpha_mask)),
                    "elapsed_sec": round(time.perf_counter() - start_time, 3),
                }
            )

            a = 2.0 - iteration * (2.0 / max(self.n_iterations - 1, 1))
            for i in range(self.n_wolves):
                r1, r2 = rng.random(n_features), rng.random(n_features)
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = np.abs(C1 * alpha_pos - positions[i])
                X1 = alpha_pos - A1 * D_alpha

                r1, r2 = rng.random(n_features), rng.random(n_features)
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = np.abs(C2 * beta_pos - positions[i])
                X2 = beta_pos - A2 * D_beta

                r1, r2 = rng.random(n_features), rng.random(n_features)
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = np.abs(C3 * delta_pos - positions[i])
                X3 = delta_pos - A3 * D_delta

                positions[i] = np.clip((X1 + X2 + X3) / 3.0, 0.0, 1.0)

        final_mask = self._position_to_mask(alpha_pos, min_features=min_features)
        selected_features = [f for f, keep in zip(feature_names, final_mask) if keep]
        total_evals = self.n_wolves * self.n_iterations

        votes_df = (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "selected_by_alpha": final_mask.astype(bool),
                    "selection_frequency_pct": np.round(
                        100.0 * selection_vote_counts / max(total_evals, 1), 2
                    ),
                }
            )
            .sort_values(
                ["selected_by_alpha", "selection_frequency_pct"], ascending=[False, False]
            )
            .reset_index(drop=True)
        )

        elapsed_total = time.perf_counter() - start_time
        reduction_pct = 100.0 * (1.0 - len(selected_features) / max(n_features, 1))

        return GWOResult(
            selected_features=selected_features,
            selected_mask=final_mask,
            best_fitness=float(alpha_score),
            best_f2=float(alpha_f2),
            best_roc_auc=float(alpha_roc),
            num_original_features=n_features,
            num_selected_features=len(selected_features),
            feature_reduction_pct=round(reduction_pct, 2),
            optimization_time_sec=round(elapsed_total, 3),
            history=pd.DataFrame(history_rows),
            feature_selection_votes=votes_df,
            n_wolves=self.n_wolves,
            n_iterations=self.n_iterations,
            random_state=self.random_state,
        )
