"""
End-to-end training, GWO feature selection, evaluation, and visualization pipeline
for Early Sepsis Prediction using Grey Wolf Optimizer (GWO) and Random Forest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from sklearn.impute import SimpleImputer

from src.data_preprocessing import (
    ALL_CLINICAL_FEATURES,
    EARLY_TARGET_COL,
    PATIENT_ID_COL,
    PREDICTION_HORIZON_HOURS,
    DatasetNotFoundError,
    load_and_aggregate_dataset,
    prepare_datasets,
    split_by_patient,
)
from src.evaluation import evaluate_all_models, generate_all_visualizations
from src.gwo_feature_selection import GreyWolfFeatureSelector
from src.model_training import (
    SELECTED_11_FEATURES,
    TrainedModelRecord,
    train_all_models,
    train_extended_models,
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_FILENAMES: Dict[str, str] = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest (All Features)": "random_forest_all_features.joblib",
    "GWO + Random Forest": "gwo_random_forest.joblib",
}


def save_trained_artifacts(
    models_dir: Path,
    imputer: object,
    all_features: list[str],
    gwo_selected_features: list[str],
    trained_models: Dict[str, TrainedModelRecord],
    gwo_config: Dict[str, int | float | bool],
    gwo_11_imputer: object | None = None,
) -> None:
    """Persist fitted preprocessing imputer, trained models, and metadata."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(imputer, models_dir / "imputer.joblib")
    if gwo_11_imputer is not None:
        joblib.dump(gwo_11_imputer, models_dir / "gwo_11_imputer.joblib")

    registry = {}
    for model_name, record in trained_models.items():
        filename = MODEL_FILENAMES[model_name]
        joblib.dump(record.estimator, models_dir / filename)
        entry = {
            "filename": filename,
            "feature_names": record.feature_names,
            "num_features": record.num_features,
            "optimal_threshold": record.optimal_threshold,
            "val_f2_at_threshold": record.val_f2_at_threshold,
            "train_time_sec": record.train_time_sec,
            "gwo_time_sec": record.gwo_time_sec,
            "total_time_sec": record.total_time_sec,
        }
        if model_name == "GWO + Random Forest" and gwo_11_imputer is not None:
            entry["imputer_filename"] = "gwo_11_imputer.joblib"
        registry[model_name] = entry

    metadata = {
        "all_features": all_features,
        "gwo_selected_features": gwo_selected_features,
        "gwo_config": gwo_config,
        "models": registry,
    }
    joblib.dump(metadata, models_dir / "models_metadata.joblib")


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render DataFrame as markdown table, falling back to fixed-width text if tabulate is absent."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```text\n" + df.to_string(index=False) + "\n```"


def write_research_summary(
    results_dir: Path,
    stats: Dict[str, float | int],
    split_summary: pd.DataFrame,
    gwo_selected: list[str],
    gwo_time: float,
    gwo_reduction_pct: float,
    test_results: pd.DataFrame,
) -> Path:
    """Generate a factual, research-oriented summary from measured CSV results."""
    summary_path = results_dir / "research_summary.md"
    best_f2_row = test_results.loc[test_results["F2-Score"].idxmax()]
    best_auc_row = test_results.loc[test_results["ROC-AUC"].idxmax()]

    gwo_rf_row = test_results.loc[test_results["Model"] == "GWO + Random Forest"].iloc[0]
    rf_all_row = test_results.loc[
        test_results["Model"] == "Random Forest (All Features)"
    ].iloc[0]

    lines = [
        "# Experimental Results Summary: Early Sepsis Prediction (GWO + Random Forest)",
        "",
        "## 1. Dataset & Early Prediction Setup",
        f"- **Patients Loaded**: {stats['patients_loaded']:,} "
        f"({stats['septic_patients']:,} septic, {stats['non_septic_patients']:,} non-septic)",
        f"- **Prediction Horizon**: {stats['prediction_horizon_hours']} hours prior to clinical sepsis onset",
        f"- **Raw Records**: {stats['raw_records']:,} | "
        f"**Duplicates Removed**: {stats['duplicates_removed']:,} | "
        f"**Post-Onset Records Excluded**: {stats['post_onset_records_dropped']:,}",
        f"- **Pre-Onset Records Retained**: {stats['pre_onset_records_retained']:,} "
        f"({stats['positive_records']:,} positive / {stats['positive_record_rate_pct']:.2f}%)",
        "",
        "## 2. Patient-Level Data Split (Zero Leakage)",
        _df_to_markdown(split_summary),
        "",
        "## 3. Grey Wolf Optimizer (GWO) Feature Selection",
        f"- **Original Features**: {len(ALL_CLINICAL_FEATURES)}",
        f"- **Selected Features**: {len(gwo_selected)} ({gwo_reduction_pct:.2f}% reduction)",
        f"- **GWO Optimization Time**: {gwo_time:.3f} s",
        f"- **Selected Feature List**: {', '.join(gwo_selected)}",
        "",
        "## 4. Held-Out Test Set Model Comparison",
        _df_to_markdown(test_results),
        "",
        "## 5. Key Research Observations",
        f"- **Highest F2-Score**: `{best_f2_row['Model']}` achieved F2 = {best_f2_row['F2-Score']:.4f} "
        f"(Recall = {best_f2_row['Recall (Sensitivity)']:.4f}, Precision = {best_f2_row['Precision']:.4f}).",
        f"- **Highest ROC-AUC**: `{best_auc_row['Model']}` achieved ROC-AUC = {best_auc_row['ROC-AUC']:.4f} "
        f"(AP = {best_auc_row['Average Precision']:.4f}).",
        f"- **GWO + RF vs. Full RF**: GWO + Random Forest reduced features from "
        f"{int(rf_all_row['Selected Features'])} to {int(gwo_rf_row['Selected Features'])}, "
        f"with F2 = {gwo_rf_row['F2-Score']:.4f} vs. {rf_all_row['F2-Score']:.4f}, "
        f"FP = {int(gwo_rf_row['False Positives']):,}, and FN = {int(gwo_rf_row['False Negatives']):,}.",
        "",
        "## 6. Clinical Trade-Off: False Positives vs. False Negatives",
        "- In early sepsis screening, **False Negatives (missed sepsis)** carry severe clinical risk "
        "because delayed antibiotic and fluid resuscitation increases mortality.",
        "- **False Positives (false alarms)** increase clinician alert fatigue and unnecessary diagnostic "
        "testing, though they are generally less immediately fatal than missed sepsis.",
        "- Tuning decision thresholds on the validation set to maximize **F2-score** prioritizes "
        "sensitivity (recall) over precision, explicitly reflecting this asymmetric clinical cost.",
        "",
    ]
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def run_pipeline(
    data_dir: Path,
    models_dir: Path,
    outputs_dir: Path,
    n_wolves: int = 15,
    n_iterations: int = 18,
    random_state: int = 42,
    max_patients: int | None = None,
    horizon_hours: int = PREDICTION_HORIZON_HOURS,
    max_gwo_eval_samples: int | None = 50000,
    run_extended: bool = True,
    use_selected_11_features: bool = False,
) -> Dict[str, object]:
    """Execute the complete preprocessing, GWO, training, evaluation, and export pipeline."""
    results_dir = outputs_dir / "results"
    graphs_dir = outputs_dir / "graphs"
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading PhysioNet 2019 PSV data and running preprocessing pipeline...")
    bundle = prepare_datasets(
        data_dir=data_dir,
        max_patients=max_patients,
        horizon_hours=horizon_hours,
        random_state=random_state,
    )
    print(
        f"      Loaded {bundle.preprocessing_stats['patients_loaded']:,} patients, "
        f"{bundle.preprocessing_stats['pre_onset_records_retained']:,} pre-onset records "
        f"(positive rate: {bundle.preprocessing_stats['positive_record_rate_pct']:.2f}%)."
    )

    pd.DataFrame([bundle.preprocessing_stats]).to_csv(
        results_dir / "preprocessing_summary.csv", index=False
    )
    bundle.split_summary.to_csv(results_dir / "split_summary.csv", index=False)
    bundle.missing_summary.to_csv(results_dir / "missing_value_analysis.csv", index=False)

    print(
        f"[2/6] Running Grey Wolf Optimizer ({n_wolves} wolves, {n_iterations} iterations, "
        f"seed={random_state})..."
    )
    gwo = GreyWolfFeatureSelector(
        n_wolves=n_wolves,
        n_iterations=n_iterations,
        max_train_eval_samples=max_gwo_eval_samples,
        random_state=random_state,
    )
    gwo_result = gwo.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
    print(
        f"      Selected {gwo_result.num_selected_features}/{gwo_result.num_original_features} "
        f"features ({gwo_result.feature_reduction_pct:.1f}% reduction) in "
        f"{gwo_result.optimization_time_sec:.2f}s | Val F2 = {gwo_result.best_f2:.4f}"
    )

    gwo_result.history.to_csv(results_dir / "gwo_convergence_history.csv", index=False)
    gwo_result.feature_selection_votes.to_csv(
        results_dir / "gwo_selected_features.csv", index=False
    )

    gwo_11_imputer = None
    if use_selected_11_features:
        active_gwo_features = list(SELECTED_11_FEATURES)
        bundle_11 = prepare_datasets(
            data_dir=data_dir,
            max_patients=max_patients,
            horizon_hours=horizon_hours,
            random_state=random_state,
            feature_subset=active_gwo_features,
        )
        gwo_11_imputer = bundle_11.imputer
        # Replace GWO subset columns in bundle views with strictly 11-feature-imputed frames
        X_train_for_train = bundle.X_train.copy()
        X_val_for_train = bundle.X_val.copy()
        X_test_for_eval = bundle.X_test.copy()
        X_train_for_train[active_gwo_features] = bundle_11.X_train[active_gwo_features]
        X_val_for_train[active_gwo_features] = bundle_11.X_val[active_gwo_features]
        X_test_for_eval[active_gwo_features] = bundle_11.X_test[active_gwo_features]
        print(
            f"      Using exact {len(active_gwo_features)} GWO-selected clinical inputs: "
            f"{active_gwo_features}"
        )
    else:
        active_gwo_features = list(gwo_result.selected_features)
        X_train_for_train = bundle.X_train
        X_val_for_train = bundle.X_val
        X_test_for_eval = bundle.X_test

    print("[3/6] Training all 4 models and tuning decision thresholds on validation set...")
    trained_models = train_all_models(
        X_train=X_train_for_train,
        y_train=bundle.y_train,
        X_val=X_val_for_train,
        y_val=bundle.y_val,
        gwo_selected_features=active_gwo_features,
        gwo_time_sec=gwo_result.optimization_time_sec,
        random_state=random_state,
    )

    print("[4/6] Evaluating models on validation and untouched held-out test sets...")
    val_results_df, _ = evaluate_all_models(trained_models, X_val_for_train, bundle.y_val)
    test_results_df, test_curves = evaluate_all_models(
        trained_models, X_test_for_eval, bundle.y_test
    )

    val_results_df.to_csv(results_dir / "validation_results.csv", index=False)
    test_results_df.to_csv(results_dir / "test_model_comparison.csv", index=False)

    if run_extended:
        ext_models = train_extended_models(
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
            gwo_selected_features=gwo_result.selected_features,
            gwo_time_sec=gwo_result.optimization_time_sec,
            random_state=random_state,
        )
        ext_test_df, _ = evaluate_all_models(ext_models, bundle.X_test, bundle.y_test)
        combined_ext_df = pd.concat([test_results_df, ext_test_df], ignore_index=True)
        combined_ext_df.to_csv(
            results_dir / "extended_algorithm_comparison.csv", index=False
        )

    print("[5/6] Generating 11 IEEE-ready publication-quality figures (300 DPI)...")
    graph_paths = generate_all_visualizations(
        graphs_dir=graphs_dir,
        split_summary=bundle.split_summary,
        missing_summary=bundle.missing_summary,
        gwo_result=gwo_result,
        test_results_df=test_results_df,
        test_curves=test_curves,
        y_test=bundle.y_test,
    )

    print("[6/6] Saving trained models, preprocessing artifacts, and research summary...")
    save_trained_artifacts(
        models_dir=models_dir,
        imputer=bundle.imputer,
        all_features=bundle.feature_names,
        gwo_selected_features=active_gwo_features,
        trained_models=trained_models,
        gwo_config={
            "n_wolves": n_wolves,
            "n_iterations": n_iterations,
            "random_state": random_state,
            "horizon_hours": horizon_hours,
            "use_selected_11_features": use_selected_11_features,
        },
        gwo_11_imputer=gwo_11_imputer,
    )

    summary_path = write_research_summary(
        results_dir=results_dir,
        stats=bundle.preprocessing_stats,
        split_summary=bundle.split_summary,
        gwo_selected=active_gwo_features,
        gwo_time=gwo_result.optimization_time_sec,
        gwo_reduction_pct=round(
            100.0 * (1.0 - len(active_gwo_features) / len(bundle.feature_names)), 2
        ),
        test_results=test_results_df,
    )

    print("\n=== Held-Out Test Set Comparison ===")
    print(test_results_df.to_string(index=False))
    print(f"\nSaved {len(graph_paths)} graphs to: {graphs_dir.resolve()}")
    print(f"Saved CSV results and summary to: {results_dir.resolve()}")
    print(f"Saved trained models to: {models_dir.resolve()}")

    return {
        "bundle": bundle,
        "gwo_result": gwo_result,
        "trained_models": trained_models,
        "val_results": val_results_df,
        "test_results": test_results_df,
        "graph_paths": graph_paths,
        "summary_path": summary_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Early Sepsis Prediction using GWO and Random Forest."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory containing PhysioNet 2019 .psv files (searched recursively).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Directory where trained models and imputer are saved.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory where graphs and CSV results are saved.",
    )
    parser.add_argument("--n-wolves", type=int, default=15, help="Number of GWO wolves.")
    parser.add_argument(
        "--n-iterations", type=int, default=18, help="Number of GWO iterations."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Optional limit on number of patients to load (default: all).",
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=PREDICTION_HORIZON_HOURS,
        help="Early prediction horizon in hours before onset (default: 6).",
    )
    parser.add_argument(
        "--use-11-features",
        action="store_true",
        help="Train GWO + Random Forest strictly on the 11 selected clinical features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            outputs_dir=args.outputs_dir,
            n_wolves=args.n_wolves,
            n_iterations=args.n_iterations,
            random_state=args.seed,
            max_patients=args.max_patients,
            horizon_hours=args.horizon_hours,
            use_selected_11_features=args.use_11_features,
        )
    except DatasetNotFoundError as exc:
        print(f"\n[DATASET MISSING]\n{exc}", file=sys.stderr)
        sys.exit(1)
