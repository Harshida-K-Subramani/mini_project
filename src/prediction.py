"""
Inference module for loading saved preprocessing objects and trained models
to predict early sepsis risk probability without hardcoded outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import joblib
import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    """Structured output returned by the sepsis risk predictor."""

    model_name: str
    probability: float
    threshold: float
    risk_category: str
    num_features_used: int
    selected_features: List[str]
    imputed_features: List[str]


class SepsisPredictor:
    """Loads saved imputer, model artifact, and metadata for real-time inference."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        metadata_path = self.models_dir / "models_metadata.joblib"
        imputer_path = self.models_dir / "imputer.joblib"

        if not metadata_path.exists() or not imputer_path.exists():
            raise FileNotFoundError(
                f"Trained artifacts not found in {self.models_dir.resolve()}. "
                "Please download the PhysioNet 2019 dataset and run 'python train.py' first."
            )

        self.metadata: Dict[str, Any] = joblib.load(metadata_path)
        self.imputer = joblib.load(imputer_path)
        self.all_features: List[str] = list(self.metadata["all_features"])
        self.gwo_selected_features: List[str] = list(self.metadata["gwo_selected_features"])
        self.model_registry: Dict[str, Dict[str, Any]] = self.metadata["models"]

    def available_models(self) -> List[str]:
        """Return names of all trained models available in ``models_dir``."""
        return list(self.model_registry.keys())

    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Return saved metadata (features, threshold, file path) for ``model_name``."""
        if model_name not in self.model_registry:
            raise KeyError(
                f"Unknown model '{model_name}'. Available: {self.available_models()}"
            )
        return self.model_registry[model_name]

    def get_training_medians(
        self, model_name: Optional[str] = None
    ) -> Dict[str, float]:
        """Return training-set median values fitted by the model's saved SimpleImputer."""
        if model_name is not None and model_name in self.model_registry:
            info = self.model_registry[model_name]
            imp_file = info.get("imputer_filename")
            if imp_file and (self.models_dir / imp_file).exists():
                sub_imp = joblib.load(self.models_dir / imp_file)
                return {
                    feat: float(val)
                    for feat, val in zip(info["feature_names"], sub_imp.statistics_)
                }
        return {
            feat: float(val)
            for feat, val in zip(self.all_features, self.imputer.statistics_)
        }

    def predict(
        self,
        clinical_inputs: Mapping[str, Optional[float]],
        model_name: str = "GWO + Random Forest",
    ) -> PredictionResult:
        """
        Preprocess clinical inputs using the saved training-fitted median imputer
        and compute sepsis risk probability using the selected trained model.
        """
        info = self.get_model_info(model_name)
        model_path = self.models_dir / info["filename"]
        estimator = joblib.load(model_path)
        model_features: List[str] = list(info["feature_names"])

        imp_file = info.get("imputer_filename")
        if imp_file and (self.models_dir / imp_file).exists():
            active_imputer = joblib.load(self.models_dir / imp_file)
            active_cols = model_features
        else:
            active_imputer = self.imputer
            active_cols = self.all_features

        row: Dict[str, float] = {}
        imputed_features: List[str] = []
        for feat in active_cols:
            val = clinical_inputs.get(feat, np.nan)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row[feat] = np.nan
                imputed_features.append(feat)
            else:
                row[feat] = float(val)

        raw_df = pd.DataFrame([row], columns=active_cols)
        imputed_arr = active_imputer.transform(raw_df)
        imputed_df = pd.DataFrame(imputed_arr, columns=active_cols)

        prob = float(estimator.predict_proba(imputed_df[model_features])[:, 1][0])
        threshold = float(info["optimal_threshold"])

        risk_category = "High Risk" if prob >= threshold else "Low Risk"

        return PredictionResult(
            model_name=model_name,
            probability=prob,
            threshold=threshold,
            risk_category=risk_category,
            num_features_used=len(model_features),
            selected_features=model_features,
            imputed_features=imputed_features,
        )
