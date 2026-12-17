"""
Automated end-to-end verification tests using temporary PSV fixtures in tmp_path.
These tests verify pipeline correctness without polluting ./data/ or ./outputs/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import (
    ALL_CLINICAL_FEATURES,
    EARLY_TARGET_COL,
    PATIENT_ID_COL,
    TARGET_COL,
    DatasetNotFoundError,
    construct_early_sepsis_target,
    discover_psv_files,
    load_single_patient_psv,
    prepare_datasets,
)
from src.gwo_feature_selection import GreyWolfFeatureSelector
from src.prediction import SepsisPredictor
from train import run_pipeline


def _write_temp_psv(
    folder: Path,
    patient_id: str,
    n_hours: int,
    sepsis_label_start_hour: int | None,
    seed: int,
) -> Path:
    """Create a temporary PSV file matching PhysioNet 2019 schema for unit testing."""
    rng = np.random.default_rng(seed)
    rows = []
    for hour in range(1, n_hours + 1):
        is_pos = (
            sepsis_label_start_hour is not None and hour >= sepsis_label_start_hour
        )
        row = {col: np.nan for col in ALL_CLINICAL_FEATURES}
        row["HR"] = float(rng.normal(105 if is_pos else 76, 6))
        row["O2Sat"] = float(rng.normal(93 if is_pos else 98, 1.5))
        row["Temp"] = float(rng.normal(38.4 if is_pos else 36.8, 0.3))
        row["SBP"] = float(rng.normal(95 if is_pos else 122, 8))
        row["MAP"] = float(rng.normal(64 if is_pos else 85, 6))
        row["DBP"] = float(rng.normal(54 if is_pos else 74, 5))
        row["Resp"] = float(rng.normal(24 if is_pos else 15, 2))
        if hour % 3 == 1:
            row["WBC"] = float(rng.normal(15.5 if is_pos else 7.5, 1.5))
            row["Lactate"] = float(rng.normal(3.1 if is_pos else 1.1, 0.4))
            row["Creatinine"] = float(rng.normal(1.8 if is_pos else 0.9, 0.2))
        row["Age"] = float(rng.integers(35, 85))
        row["Gender"] = float(rng.integers(0, 2))
        row["Unit1"] = 1.0
        row["Unit2"] = 0.0
        row["HospAdmTime"] = -12.0
        row["ICULOS"] = float(hour)
        row[TARGET_COL] = 1 if is_pos else 0
        rows.append(row)

    df = pd.DataFrame(rows, columns=ALL_CLINICAL_FEATURES + [TARGET_COL])
    out_path = folder / f"{patient_id}.psv"
    df.to_csv(out_path, sep="|", index=False)
    return out_path


def test_missing_dataset_raises_helpful_error(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()
    with pytest.raises(DatasetNotFoundError, match="physionet.org"):
        discover_psv_files(empty_dir)


def test_early_sepsis_target_drops_post_onset_and_prevents_bfill(tmp_path: Path) -> None:
    psv_path = _write_temp_psv(
        tmp_path, patient_id="p_test", n_hours=20, sepsis_label_start_hour=8, seed=1
    )
    raw_df, dups = load_single_patient_psv(psv_path)
    assert dups == 0

    proc_df, dropped = construct_early_sepsis_target(raw_df, horizon_hours=6)
    # First SepsisLabel==1 at ICULOS=8 -> estimated onset = 14 -> keep ICULOS < 14 (hours 1..13)
    assert dropped == 7
    assert proc_df["ICULOS"].max() == 13.0
    assert (proc_df.loc[proc_df["ICULOS"] < 8, EARLY_TARGET_COL] == 0).all()
    assert (proc_df.loc[proc_df["ICULOS"] >= 8, EARLY_TARGET_COL] == 1).all()


def test_patient_level_split_has_zero_leakage_and_train_only_imputation(tmp_path: Path) -> None:
    data_dir = tmp_path / "psv_data"
    data_dir.mkdir()
    for i in range(18):
        _write_temp_psv(data_dir, f"p_neg_{i:02d}", n_hours=14, sepsis_label_start_hour=None, seed=i)
    for i in range(9):
        _write_temp_psv(data_dir, f"p_pos_{i:02d}", n_hours=18, sepsis_label_start_hour=8, seed=100 + i)

    bundle = prepare_datasets(data_dir, random_state=42)
    train_pids = set(bundle.train_patient_ids)
    val_pids = set(bundle.val_patient_ids)
    test_pids = set(bundle.test_patient_ids)

    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)
    assert not bundle.X_train.isna().any().any()
    assert not bundle.X_val.isna().any().any()
    assert not bundle.X_test.isna().any().any()
    assert len(bundle.feature_names) == 40


def test_gwo_feature_selector_respects_config_and_reduces_features() -> None:
    rng = np.random.default_rng(42)
    X_train = pd.DataFrame(rng.normal(size=(120, 10)), columns=[f"f{i}" for i in range(10)])
    # Signal depends primarily on f0 and f1
    y_train = pd.Series(((X_train["f0"] + X_train["f1"]) > 0.8).astype(int))
    X_val = pd.DataFrame(rng.normal(size=(60, 10)), columns=[f"f{i}" for i in range(10)])
    y_val = pd.Series(((X_val["f0"] + X_val["f1"]) > 0.8).astype(int))

    with pytest.raises(ValueError, match="at least 3 wolves"):
        GreyWolfFeatureSelector(n_wolves=2)

    gwo = GreyWolfFeatureSelector(n_wolves=5, n_iterations=4, rf_n_estimators=20, random_state=42)
    res = gwo.fit(X_train, y_train, X_val, y_val)
    assert len(res.history) == 4
    assert 1 <= res.num_selected_features <= 10
    assert len(res.selected_features) == res.num_selected_features
    assert res.optimization_time_sec >= 0.0


def test_end_to_end_pipeline_outputs_and_prediction(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"
    data_dir.mkdir()

    for i in range(20):
        _write_temp_psv(data_dir, f"p_neg_{i:02d}", n_hours=14, sepsis_label_start_hour=None, seed=i)
    for i in range(10):
        _write_temp_psv(data_dir, f"p_pos_{i:02d}", n_hours=18, sepsis_label_start_hour=8, seed=200 + i)

    artifacts = run_pipeline(
        data_dir=data_dir,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        n_wolves=4,
        n_iterations=3,
        random_state=42,
    )

    test_df = artifacts["test_results"]
    assert list(test_df["Model"]) == [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest (All Features)",
        "GWO + Random Forest",
    ]
    expected_cols = {
        "Accuracy",
        "Precision",
        "Recall (Sensitivity)",
        "Specificity",
        "F1-Score",
        "F2-Score",
        "ROC-AUC",
        "Average Precision",
        "False Positives",
        "False Negatives",
        "Training Time (s)",
        "Selected Features",
    }
    assert expected_cols.issubset(set(test_df.columns))

    # All 11 graphs exported
    assert len(artifacts["graph_paths"]) == 11
    for p in artifacts["graph_paths"]:
        assert p.exists() and p.stat().st_size > 0

    # All CSV outputs exported
    results_dir = outputs_dir / "results"
    for csv_name in [
        "preprocessing_summary.csv",
        "split_summary.csv",
        "missing_value_analysis.csv",
        "gwo_convergence_history.csv",
        "gwo_selected_features.csv",
        "validation_results.csv",
        "test_model_comparison.csv",
    ]:
        assert (results_dir / csv_name).exists()

    # Inference via saved models and imputer (with missing optional lab fields)
    predictor = SepsisPredictor(models_dir)
    result = predictor.predict(
        {
            "HR": 112.0,
            "O2Sat": 92.0,
            "Temp": 38.7,
            "SBP": 90.0,
            "MAP": 60.0,
            "DBP": 50.0,
            "Resp": 26.0,
            "WBC": 16.0,
            "Lactate": 3.4,
            "Age": 68.0,
            "Gender": 1.0,
            "ICULOS": 10.0,
        },
        model_name="GWO + Random Forest",
    )
    assert 0.0 <= result.probability <= 1.0
    assert result.risk_category in {"Low Risk", "High Risk"}
    assert len(result.imputed_features) > 0


def test_streamlit_app_renders_missing_models_and_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"

    # 1. Verify graceful UI message when models/ is empty
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    monkeypatch.setenv("SEPSIS_MODELS_DIR", str(empty_models))
    at_empty = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at_empty.exception
    assert len(at_empty.error) >= 1

    # 2. Verify full prediction flow with trained artifacts in tmp_path
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"
    data_dir.mkdir()
    for i in range(16):
        _write_temp_psv(data_dir, f"p_neg_{i:02d}", n_hours=12, sepsis_label_start_hour=None, seed=i)
    for i in range(8):
        _write_temp_psv(data_dir, f"p_pos_{i:02d}", n_hours=16, sepsis_label_start_hour=7, seed=300 + i)

    run_pipeline(
        data_dir=data_dir,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        n_wolves=3,
        n_iterations=2,
        random_state=42,
    )

    monkeypatch.setenv("SEPSIS_MODELS_DIR", str(models_dir))
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception
    assert len(at.button) >= 1
    at.button[0].click().run(timeout=30)
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Predicted Sepsis Risk Probability" in metric_labels
    assert "Risk Category" in metric_labels


def test_exact_11_feature_mode_and_ui_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest
    from src.model_training import SELECTED_11_FEATURES

    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"
    data_dir.mkdir()
    for i in range(16):
        _write_temp_psv(data_dir, f"p_neg_{i:02d}", n_hours=12, sepsis_label_start_hour=None, seed=i)
    for i in range(8):
        _write_temp_psv(data_dir, f"p_pos_{i:02d}", n_hours=16, sepsis_label_start_hour=7, seed=400 + i)

    run_pipeline(
        data_dir=data_dir,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        n_wolves=3,
        n_iterations=2,
        random_state=42,
        run_extended=False,
        use_selected_11_features=True,
    )

    assert (models_dir / "gwo_11_imputer.joblib").exists()
    predictor = SepsisPredictor(models_dir)
    info = predictor.get_model_info("GWO + Random Forest")
    assert info["feature_names"] == SELECTED_11_FEATURES
    assert info["num_features"] == 11

    res = predictor.predict(
        {"DBP": 55.0, "Resp": 24.0, "WBC": 15.0, "Gender": 1.0},
        model_name="GWO + Random Forest",
    )
    assert res.selected_features == SELECTED_11_FEATURES
    assert 0.0 <= res.probability <= 1.0

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    monkeypatch.setenv("SEPSIS_MODELS_DIR", str(models_dir))
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception
    # 10 numeric inputs + 1 selectbox (Gender) = 11 exact inputs
    assert len(at.number_input) == 10
    assert len(at.selectbox) == 1
