"""
Data loading, early sepsis label construction, leakage-free splitting,
missing-value analysis, and median imputation for the PhysioNet 2019
Sepsis Prediction Challenge dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

VITAL_FEATURES: List[str] = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
]

LAB_FEATURES: List[str] = [
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
]

DEMOGRAPHIC_FEATURES: List[str] = [
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
    "ICULOS",
]

ALL_CLINICAL_FEATURES: List[str] = VITAL_FEATURES + LAB_FEATURES + DEMOGRAPHIC_FEATURES
TARGET_COL: str = "SepsisLabel"
EARLY_TARGET_COL: str = "EarlySepsisTarget"
PATIENT_ID_COL: str = "patient_id"
PREDICTION_HORIZON_HOURS: int = 6


class DatasetNotFoundError(FileNotFoundError):
    """Raised when PhysioNet 2019 PSV files cannot be found in the data directory."""


@dataclass
class DatasetBundle:
    """Container for split datasets, fitted preprocessing artifacts, and metadata."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    train_patient_ids: pd.Series
    val_patient_ids: pd.Series
    test_patient_ids: pd.Series
    feature_names: List[str]
    imputer: SimpleImputer
    missing_summary: pd.DataFrame
    split_summary: pd.DataFrame
    preprocessing_stats: Dict[str, float | int]


def get_missing_dataset_instructions(data_dir: Path) -> str:
    """Return clear instructions for downloading and placing PhysioNet 2019 PSV files."""
    return (
        f"No PhysioNet 2019 '.psv' files were found in: {data_dir.resolve()}\n\n"
        "To download and set up the dataset:\n"
        "1. Run the provided helper script to download official PhysioNet 2019 PSV files:\n"
        "   python download_data.py\n"
        "   (Or for a smaller subset: python download_data.py --max-per-set 1000)\n"
        "2. Or manually download 'training_setA' and 'training_setB' from:\n"
        "   https://physionet.org/content/challenge-2019/1.0.0/\n"
        "3. Place the '.psv' files into:\n"
        f"   {data_dir.resolve()}\n"
        "   (e.g., data/raw/training_setA/*.psv and data/raw/training_setB/*.psv).\n"
        "4. Re-run: python train.py\n"
    )


def discover_psv_files(data_dir: Path) -> List[Path]:
    """Recursively discover all patient PSV files under ``data_dir``."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise DatasetNotFoundError(get_missing_dataset_instructions(data_dir))

    psv_files = sorted(data_dir.rglob("*.psv"))
    if not psv_files:
        raise DatasetNotFoundError(get_missing_dataset_instructions(data_dir))
    return psv_files


def load_single_patient_psv(file_path: Path) -> Tuple[pd.DataFrame, int]:
    """
    Load one patient's PSV time-series file, preserve patient ID, sort
    chronologically by ICULOS, and remove duplicate hourly records.

    Returns
    -------
    df : pd.DataFrame
        Chronologically ordered patient dataframe with ``patient_id``.
    duplicates_removed : int
        Number of duplicate records dropped.
    """
    df = pd.read_csv(file_path, sep="|")
    missing_cols = [c for c in ALL_CLINICAL_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"File {file_path.name} is missing expected PhysioNet columns: {missing_cols}"
        )

    patient_id = file_path.stem
    df = df.copy()
    df[PATIENT_ID_COL] = patient_id

    if "ICULOS" in df.columns:
        df = df.sort_values("ICULOS", kind="mergesort").reset_index(drop=True)

    initial_len = len(df)
    # Remove exact duplicate rows first, then duplicate timestamps for the same patient.
    df = df.drop_duplicates().reset_index(drop=True)
    if "ICULOS" in df.columns:
        df = df.drop_duplicates(subset=[PATIENT_ID_COL, "ICULOS"], keep="last").reset_index(
            drop=True
        )
    duplicates_removed = initial_len - len(df)
    return df, duplicates_removed


def construct_early_sepsis_target(
    patient_df: pd.DataFrame,
    horizon_hours: int = PREDICTION_HORIZON_HOURS,
    apply_causal_ffill: bool = True,
) -> Tuple[pd.DataFrame, int]:
    """
    Construct the early sepsis prediction target and prevent post-onset or
    future-information leakage for a single patient.

    Official PhysioNet 2019 label definition:
    - For septic patients, ``SepsisLabel`` turns 1 starting 6 hours before
      clinical sepsis onset (``t_onset = t_first_positive + 6``).
    - To ensure the model predicts sepsis *before* clinical onset (rather than
      classifying post-onset observations), all rows with ``ICULOS >= t_onset``
      are excluded. Thus:
        * EarlySepsisTarget = 0: pre-window hours before early warning horizon
        * EarlySepsisTarget = 1: pre-onset early warning window [t_onset - horizon, t_onset)
    - Causal forward-fill propagates only past clinical observations forward
      within the same patient (never backward-fill).
    """
    df = patient_df.copy()
    if "ICULOS" in df.columns:
        df = df.sort_values("ICULOS", kind="mergesort").reset_index(drop=True)

    raw_len = len(df)
    pos_mask = df[TARGET_COL] == 1

    if pos_mask.any():
        first_pos_idx = int(pos_mask.idxmax())
        t_first_pos = float(df.loc[first_pos_idx, "ICULOS"])
        t_onset = t_first_pos + float(horizon_hours)
        # Keep strictly pre-onset observations: ICULOS < t_onset
        df = df.loc[df["ICULOS"] < t_onset].copy()
        df[EARLY_TARGET_COL] = df[TARGET_COL].astype(int)
    else:
        df[EARLY_TARGET_COL] = 0

    post_onset_dropped = raw_len - len(df)

    if apply_causal_ffill and not df.empty:
        # Only forward-fill vital/lab measurements and static demographics within patient;
        # never use backward-fill so future values never leak into earlier hours.
        causal_cols = VITAL_FEATURES + LAB_FEATURES + ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
        present_cols = [c for c in causal_cols if c in df.columns]
        df[present_cols] = df[present_cols].ffill()

    return df, post_onset_dropped


def compute_missing_value_analysis(
    raw_df: pd.DataFrame,
    after_ffill_df: Optional[pd.DataFrame] = None,
    feature_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute per-feature missing counts and percentages before and after causal forward-fill."""
    cols = feature_cols or ALL_CLINICAL_FEATURES
    n_rows = max(len(raw_df), 1)
    records = []
    for col in cols:
        raw_missing = int(raw_df[col].isna().sum())
        raw_pct = 100.0 * raw_missing / n_rows
        row = {
            "feature": col,
            "raw_missing_count": raw_missing,
            "raw_missing_pct": round(raw_pct, 3),
        }
        if after_ffill_df is not None and len(after_ffill_df) > 0:
            ffill_missing = int(after_ffill_df[col].isna().sum())
            row["post_ffill_missing_count"] = ffill_missing
            row["post_ffill_missing_pct"] = round(
                100.0 * ffill_missing / len(after_ffill_df), 3
            )
        records.append(row)

    summary = pd.DataFrame(records).sort_values("raw_missing_pct", ascending=False).reset_index(
        drop=True
    )
    return summary


def load_and_aggregate_dataset(
    data_dir: Path,
    max_patients: Optional[int] = None,
    horizon_hours: int = PREDICTION_HORIZON_HOURS,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float | int]]:
    """
    Load PSV files, aggregate patient-wise records, remove duplicates, compute
    missing-value statistics, and apply causal early-sepsis target construction.
    """
    psv_files = discover_psv_files(data_dir)
    total_files_found = len(psv_files)

    if max_patients is not None and max_patients < len(psv_files):
        rng = np.random.default_rng(random_state)
        selected_indices = np.sort(rng.choice(len(psv_files), size=max_patients, replace=False))
        psv_files = [psv_files[i] for i in selected_indices]

    raw_frames: List[pd.DataFrame] = []
    processed_frames: List[pd.DataFrame] = []
    total_duplicates_removed = 0
    total_post_onset_dropped = 0

    for file_path in psv_files:
        patient_raw, dup_count = load_single_patient_psv(file_path)
        total_duplicates_removed += dup_count
        raw_frames.append(patient_raw)

        patient_proc, dropped_post = construct_early_sepsis_target(
            patient_raw, horizon_hours=horizon_hours, apply_causal_ffill=True
        )
        total_post_onset_dropped += dropped_post
        if not patient_proc.empty:
            processed_frames.append(patient_proc)

    raw_combined = pd.concat(raw_frames, ignore_index=True)
    processed_combined = pd.concat(processed_frames, ignore_index=True)

    missing_summary = compute_missing_value_analysis(
        raw_df=raw_combined,
        after_ffill_df=processed_combined,
        feature_cols=ALL_CLINICAL_FEATURES,
    )

    patient_labels = processed_combined.groupby(PATIENT_ID_COL)[EARLY_TARGET_COL].max()
    stats: Dict[str, float | int] = {
        "total_psv_files_discovered": total_files_found,
        "patients_loaded": int(processed_combined[PATIENT_ID_COL].nunique()),
        "septic_patients": int((patient_labels == 1).sum()),
        "non_septic_patients": int((patient_labels == 0).sum()),
        "raw_records": int(len(raw_combined)),
        "duplicates_removed": int(total_duplicates_removed),
        "post_onset_records_dropped": int(total_post_onset_dropped),
        "pre_onset_records_retained": int(len(processed_combined)),
        "positive_records": int((processed_combined[EARLY_TARGET_COL] == 1).sum()),
        "negative_records": int((processed_combined[EARLY_TARGET_COL] == 0).sum()),
        "positive_record_rate_pct": round(
            100.0 * float(processed_combined[EARLY_TARGET_COL].mean()), 4
        ),
        "prediction_horizon_hours": int(horizon_hours),
    }
    return processed_combined, missing_summary, stats


def split_by_patient(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split records at the patient level (stratified by patient-level sepsis status)
    into train, validation, and test sets with zero patient overlap.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    patient_status = df.groupby(PATIENT_ID_COL)[EARLY_TARGET_COL].max()
    patient_ids = patient_status.index.to_numpy()
    strat_labels = patient_status.to_numpy()

    can_stratify = np.unique(strat_labels).size > 1 and np.min(np.bincount(strat_labels)) >= 3
    train_pids, temp_pids, _, temp_labels = train_test_split(
        patient_ids,
        strat_labels,
        test_size=(1.0 - train_ratio),
        random_state=random_state,
        stratify=strat_labels if can_stratify else None,
    )

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    can_stratify_temp = (
        np.unique(temp_labels).size > 1 and np.min(np.bincount(temp_labels)) >= 2
    )
    val_pids, test_pids = train_test_split(
        temp_pids,
        test_size=(1.0 - val_fraction_of_temp),
        random_state=random_state,
        stratify=temp_labels if can_stratify_temp else None,
    )

    # Strict patient-level leakage assertion
    train_set, val_set, test_set = set(train_pids), set(val_pids), set(test_pids)
    assert train_set.isdisjoint(val_set), "Patient leakage between train and validation!"
    assert train_set.isdisjoint(test_set), "Patient leakage between train and test!"
    assert val_set.isdisjoint(test_set), "Patient leakage between validation and test!"

    train_df = df[df[PATIENT_ID_COL].isin(train_set)].reset_index(drop=True)
    val_df = df[df[PATIENT_ID_COL].isin(val_set)].reset_index(drop=True)
    test_df = df[df[PATIENT_ID_COL].isin(test_set)].reset_index(drop=True)
    return train_df, val_df, test_df


def build_split_summary(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    """Summarize record and patient counts and class balance per split."""
    rows = []
    for name, split_df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        n_patients = int(split_df[PATIENT_ID_COL].nunique())
        n_septic_patients = int(
            (split_df.groupby(PATIENT_ID_COL)[EARLY_TARGET_COL].max() == 1).sum()
        )
        n_records = int(len(split_df))
        n_pos = int((split_df[EARLY_TARGET_COL] == 1).sum())
        n_neg = int((split_df[EARLY_TARGET_COL] == 0).sum())
        rows.append(
            {
                "split": name,
                "patients": n_patients,
                "septic_patients": n_septic_patients,
                "non_septic_patients": n_patients - n_septic_patients,
                "records": n_records,
                "positive_records": n_pos,
                "negative_records": n_neg,
                "positive_rate_pct": round(100.0 * n_pos / max(n_records, 1), 4),
            }
        )
    return pd.DataFrame(rows)


def prepare_datasets(
    data_dir: Path,
    max_patients: Optional[int] = None,
    horizon_hours: int = PREDICTION_HORIZON_HOURS,
    random_state: int = 42,
    feature_subset: Optional[List[str]] = None,
) -> DatasetBundle:
    """
    End-to-end preprocessing pipeline:
    1. Load and aggregate PhysioNet 2019 PSV files per patient
    2. Construct causal 6-hour pre-onset early sepsis targets
    3. Perform missing-value analysis
    4. Split strictly by patient into Train (70%), Validation (15%), Test (15%)
    5. Fit median imputer ONLY on training features and transform all splits
    """
    df, missing_summary, stats = load_and_aggregate_dataset(
        data_dir=data_dir,
        max_patients=max_patients,
        horizon_hours=horizon_hours,
        random_state=random_state,
    )

    train_df, val_df, test_df = split_by_patient(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=random_state
    )
    split_summary = build_split_summary(train_df, val_df, test_df)

    feature_names = list(feature_subset) if feature_subset is not None else list(ALL_CLINICAL_FEATURES)

    # Fit median imputer ONLY on training data to prevent data leakage
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_arr = imputer.fit_transform(train_df[feature_names])
    X_val_arr = imputer.transform(val_df[feature_names])
    X_test_arr = imputer.transform(test_df[feature_names])

    X_train = pd.DataFrame(X_train_arr, columns=feature_names)
    X_val = pd.DataFrame(X_val_arr, columns=feature_names)
    X_test = pd.DataFrame(X_test_arr, columns=feature_names)

    return DatasetBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=train_df[EARLY_TARGET_COL].astype(int).reset_index(drop=True),
        y_val=val_df[EARLY_TARGET_COL].astype(int).reset_index(drop=True),
        y_test=test_df[EARLY_TARGET_COL].astype(int).reset_index(drop=True),
        train_patient_ids=train_df[PATIENT_ID_COL].reset_index(drop=True),
        val_patient_ids=val_df[PATIENT_ID_COL].reset_index(drop=True),
        test_patient_ids=test_df[PATIENT_ID_COL].reset_index(drop=True),
        feature_names=feature_names,
        imputer=imputer,
        missing_summary=missing_summary,
        split_summary=split_summary,
        preprocessing_stats=stats,
    )
