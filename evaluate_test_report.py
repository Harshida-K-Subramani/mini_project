"""
Independent test-set evaluation script to compute all 11 required metrics
(including measured inference time) using the saved trained models and
preprocessing imputer without modifying or re-training any model.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_preprocessing import (
    ALL_CLINICAL_FEATURES,
    EARLY_TARGET_COL,
    PATIENT_ID_COL,
    load_and_aggregate_dataset,
    split_by_patient,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"


def evaluate_saved_models_on_independent_test() -> pd.DataFrame:
    """Load saved models and evaluate on the untouched independent test split."""
    metadata: Dict[str, Any] = joblib.load(MODELS_DIR / "models_metadata.joblib")
    imputer = joblib.load(MODELS_DIR / "imputer.joblib")
    gwo_cfg = metadata["gwo_config"]
    seed = int(gwo_cfg["random_state"])
    horizon = int(gwo_cfg["horizon_hours"])

    df, _, _ = load_and_aggregate_dataset(
        data_dir=DATA_DIR, horizon_hours=horizon, random_state=seed
    )
    train_df, val_df, test_df = split_by_patient(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=seed
    )

    # Assert strict zero overlap between training/validation and independent test patients
    assert set(train_df[PATIENT_ID_COL]).isdisjoint(set(test_df[PATIENT_ID_COL]))
    assert set(val_df[PATIENT_ID_COL]).isdisjoint(set(test_df[PATIENT_ID_COL]))

    feature_names: List[str] = list(metadata["all_features"])
    X_test = pd.DataFrame(
        imputer.transform(test_df[feature_names]), columns=feature_names
    )
    y_test = test_df[EARLY_TARGET_COL].to_numpy(dtype=int)

    rows = []
    for model_name, info in metadata["models"].items():
        estimator = joblib.load(MODELS_DIR / info["filename"])
        used_features = list(info["feature_names"])
        threshold = float(info["optimal_threshold"])
        imp_file = info.get("imputer_filename")
        if imp_file and (MODELS_DIR / imp_file).exists():
            sub_imp = joblib.load(MODELS_DIR / imp_file)
            X_sub = pd.DataFrame(
                sub_imp.transform(test_df[used_features]), columns=used_features
            )
        else:
            X_sub = X_test[used_features]

        # Warm single pass + timed batch inference on the full independent test set
        t0 = time.perf_counter()
        y_prob = estimator.predict_proba(X_sub)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        inference_sec = time.perf_counter() - t0

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        rows.append(
            {
                "Model": model_name,
                "Features": len(used_features),
                "Threshold": threshold,
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Recall (Sensitivity)": round(
                    float(recall_score(y_test, y_pred, zero_division=0)), 4
                ),
                "Specificity": round(float(specificity), 4),
                "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "F2-Score": round(
                    float(fbeta_score(y_test, y_pred, beta=2.0, zero_division=0)), 4
                ),
                "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "Confusion Matrix": f"[[{tn}, {fp}], [{fn}, {tp}]]",
                "Test Inference Time (s)": round(inference_sec, 4),
                "Avg Inference (ms/record)": round(
                    1000.0 * inference_sec / max(len(X_test), 1), 4
                ),
            }
        )

    out_df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(RESULTS_DIR / "independent_test_evaluation_with_inference.csv", index=False)
    print(f"Independent Test Set: {test_df[PATIENT_ID_COL].nunique()} patients, {len(X_test)} records "
          f"(positive={int(y_test.sum())}, negative={int((y_test == 0).sum())})")
    print(out_df.to_string(index=False))
    return out_df


if __name__ == "__main__":
    evaluate_saved_models_on_independent_test()
