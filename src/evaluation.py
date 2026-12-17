"""
Comprehensive model evaluation and IEEE-ready publication visualization suite.

Computes all required clinical classification metrics on validation and held-out
test splits and generates 11 high-resolution (300 DPI) figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.gwo_feature_selection import GWOResult  # noqa: E402
from src.model_training import TrainedModelRecord  # noqa: E402

MODEL_PALETTE = {
    "Logistic Regression": "#4C72B0",
    "Decision Tree": "#DD8452",
    "Random Forest (All Features)": "#55A868",
    "GWO + Random Forest": "#C44E52",
}


def configure_ieee_plot_style() -> None:
    """Apply consistent, publication-quality Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


@dataclass
class ModelEvaluationCurves:
    """Curve data and confusion matrix for a single evaluated model."""

    model_name: str
    y_prob: np.ndarray
    y_pred: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    roc_auc: float
    pr_precision: np.ndarray
    pr_recall: np.ndarray
    avg_precision: float
    confusion_matrix: np.ndarray


def evaluate_single_model(
    record: TrainedModelRecord,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    use_tuned_threshold: bool = True,
) -> Tuple[Dict[str, float | int | str], ModelEvaluationCurves]:
    """Evaluate one trained model and return metric dictionary + curve objects."""
    y_true = y_eval.to_numpy(dtype=int)
    X_sub = X_eval[record.feature_names]

    y_prob = record.estimator.predict_proba(X_sub)[:, 1]
    threshold = record.optimal_threshold if use_tuned_threshold else 0.50
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))

    has_both_classes = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.0
    avg_prec = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0

    if has_both_classes:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        pr_prec, pr_rec, _ = precision_recall_curve(y_true, y_prob)
    else:
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        pr_prec, pr_rec = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    metrics: Dict[str, float | int | str] = {
        "Model": record.model_name,
        "Selected Features": record.num_features,
        "Threshold": round(threshold, 4),
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall (Sensitivity)": round(recall, 4),
        "Specificity": round(specificity, 4),
        "F1-Score": round(f1, 4),
        "F2-Score": round(f2, 4),
        "ROC-AUC": round(roc_auc, 4),
        "Average Precision": round(avg_prec, 4),
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp,
        "Training Time (s)": round(record.train_time_sec, 4),
        "GWO Time (s)": round(record.gwo_time_sec, 4),
        "Total Time (s)": round(record.total_time_sec, 4),
    }

    curves = ModelEvaluationCurves(
        model_name=record.model_name,
        y_prob=y_prob,
        y_pred=y_pred,
        fpr=fpr,
        tpr=tpr,
        roc_auc=roc_auc,
        pr_precision=pr_prec,
        pr_recall=pr_rec,
        avg_precision=avg_prec,
        confusion_matrix=cm,
    )
    return metrics, curves


def evaluate_all_models(
    trained_models: Dict[str, TrainedModelRecord],
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, ModelEvaluationCurves]]:
    """Evaluate all trained models on a target split (validation or held-out test)."""
    rows = []
    curves_map: Dict[str, ModelEvaluationCurves] = {}
    for model_name, record in trained_models.items():
        metrics, curves = evaluate_single_model(record, X_eval, y_eval, use_tuned_threshold=True)
        rows.append(metrics)
        curves_map[model_name] = curves

    comparison_df = pd.DataFrame(rows)
    return comparison_df, curves_map


# ---------------------------------------------------------------------------
# Publication-Quality Visualizations (11 Required Graphs)
# ---------------------------------------------------------------------------

def plot_class_distribution(split_summary: pd.DataFrame, output_path: Path) -> Path:
    """Graph 1: Dataset class distribution across Train, Validation, and Test splits."""
    configure_ieee_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    splits = split_summary["split"].tolist()
    x = np.arange(len(splits))
    width = 0.36

    # Left: Record-level class imbalance
    neg_rec = split_summary["negative_records"].to_numpy()
    pos_rec = split_summary["positive_records"].to_numpy()
    b1 = axes[0].bar(x - width / 2, neg_rec, width, label="No Sepsis (0)", color="#4C72B0")
    b2 = axes[0].bar(x + width / 2, pos_rec, width, label="Pre-Onset Sepsis (1)", color="#C44E52")
    axes[0].set_title("Record-Level Class Distribution by Split")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].set_ylabel("Hourly Clinical Records")
    axes[0].legend()
    for bar, rate in zip(b2, split_summary["positive_rate_pct"]):
        axes[0].annotate(
            f"{int(bar.get_height()):,}\n({rate:.2f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for bar in b1:
        axes[0].annotate(
            f"{int(bar.get_height()):,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Right: Patient-level distribution
    non_sep = split_summary["non_septic_patients"].to_numpy()
    sep = split_summary["septic_patients"].to_numpy()
    p1 = axes[1].bar(x - width / 2, non_sep, width, label="Non-Septic Patients", color="#55A868")
    p2 = axes[1].bar(x + width / 2, sep, width, label="Septic Patients", color="#DD8452")
    axes[1].set_title("Patient-Level Class Distribution (Zero Leakage Split)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(splits)
    axes[1].set_ylabel("Number of Patients")
    axes[1].legend()
    for bar in list(p1) + list(p2):
        axes[1].annotate(
            f"{int(bar.get_height()):,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.suptitle("PhysioNet 2019 Early Sepsis Class Distribution", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_missing_value_analysis(
    missing_summary: pd.DataFrame, output_path: Path, top_n: int = 20
) -> Path:
    """Graph 2: Missing-value percentage across clinical features (raw vs causal ffill)."""
    configure_ieee_plot_style()
    top_df = missing_summary.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    y = np.arange(len(top_df))
    h = 0.38

    ax.barh(
        y + h / 2,
        top_df["raw_missing_pct"],
        height=h,
        label="Raw Missing (%)",
        color="#4C72B0",
        alpha=0.9,
    )
    if "post_ffill_missing_pct" in top_df.columns:
        ax.barh(
            y - h / 2,
            top_df["post_ffill_missing_pct"],
            height=h,
            label="After Causal Forward-Fill (%)",
            color="#55A868",
            alpha=0.9,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(top_df["feature"])
    ax.set_xlabel("Missing Values (%)")
    ax.set_xlim(0, 108)
    ax.set_title(f"Top {len(top_df)} Clinical Features by Missing-Value Percentage")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_gwo_feature_selection(gwo_result: GWOResult, output_path: Path) -> Path:
    """Graph 3: GWO convergence curve (fitness, F2-score, and selected feature count)."""
    configure_ieee_plot_style()
    hist = gwo_result.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: Fitness & F2 convergence
    axes[0].plot(
        hist["iteration"],
        hist["best_fitness"],
        marker="o",
        linewidth=2,
        color="#C44E52",
        label="Alpha Wolf Best Fitness (Minimized)",
    )
    axes[0].plot(
        hist["iteration"],
        hist["mean_fitness"],
        linestyle="--",
        linewidth=1.6,
        color="#4C72B0",
        label="Pack Mean Fitness",
    )
    axes[0].set_title("GWO Objective Fitness Convergence")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Fitness Value")
    axes[0].legend()

    # Right: Best F2 and Selected Feature Count
    ax_f2 = axes[1]
    ax_cnt = ax_f2.twinx()
    ax_cnt.spines["top"].set_visible(False)

    l1 = ax_f2.plot(
        hist["iteration"],
        hist["best_f2_score"],
        marker="s",
        linewidth=2,
        color="#55A868",
        label="Best Validation F2-Score",
    )
    l2 = ax_cnt.plot(
        hist["iteration"],
        hist["num_selected_features"],
        marker="^",
        linestyle=":",
        linewidth=2,
        color="#8172B3",
        label="Alpha Selected Feature Count",
    )
    ax_f2.set_title("GWO Validation F2-Score & Subset Size")
    ax_f2.set_xlabel("Iteration")
    ax_f2.set_ylabel("F2-Score", color="#55A868")
    ax_cnt.set_ylabel("Number of Selected Features", color="#8172B3")

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax_f2.legend(lines, labels, loc="center right")

    fig.suptitle(
        f"Grey Wolf Optimizer Feature Selection ({gwo_result.n_wolves} Wolves, "
        f"{gwo_result.n_iterations} Iterations)",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_selected_vs_original_features(
    gwo_result: GWOResult, output_path: Path
) -> Path:
    """Graph 4: Selected vs original feature count and top GWO-selected features."""
    configure_ieee_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1, 1.4]})

    # Left: Original vs Selected count bar chart
    counts = [gwo_result.num_original_features, gwo_result.num_selected_features]
    labels = ["Original Feature Set", "GWO Selected Subset"]
    colors = ["#4C72B0", "#C44E52"]
    bars = axes[0].bar(labels, counts, color=colors, width=0.52)
    axes[0].set_ylabel("Number of Features")
    axes[0].set_title("Dimensionality Reduction Summary")
    axes[0].set_ylim(0, max(counts) * 1.2)
    for bar in bars:
        axes[0].annotate(
            f"{int(bar.get_height())}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    axes[0].text(
        0.5,
        0.88,
        f"Reduction: {gwo_result.feature_reduction_pct:.1f}%",
        transform=axes[0].transAxes,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F5F5", edgecolor="#C44E52"),
        fontweight="bold",
    )

    # Right: Selected features ranked by pack vote frequency
    selected_votes = (
        gwo_result.feature_selection_votes[
            gwo_result.feature_selection_votes["selected_by_alpha"]
        ]
        .head(20)
        .iloc[::-1]
    )
    axes[1].barh(
        selected_votes["feature"],
        selected_votes["selection_frequency_pct"],
        color="#55A868",
    )
    axes[1].set_xlabel("Pack Selection Frequency (%)")
    axes[1].set_title(
        f"GWO-Selected Clinical Features (Showing {len(selected_votes)} of {gwo_result.num_selected_features})"
    )
    axes[1].set_xlim(0, 108)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_model_accuracy_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Graph 5: Accuracy comparison across all four models."""
    configure_ieee_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    models = results_df["Model"].tolist()
    accs = results_df["Accuracy"].to_numpy()
    colors = [MODEL_PALETTE.get(m, "#4C72B0") for m in models]

    bars = ax.bar(models, accs, color=colors, width=0.55)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.12)
    ax.set_title("Test Set Accuracy Comparison Across Models")
    plt.xticks(rotation=12, ha="right")

    for bar in bars:
        val = bar.get_height()
        ax.annotate(
            f"{val:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_prf_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Graph 6: Precision, Recall (Sensitivity), F1-Score, and F2-Score comparison."""
    configure_ieee_plot_style()
    metrics = ["Precision", "Recall (Sensitivity)", "F1-Score", "F2-Score"]
    melted = results_df.melt(
        id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score"
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette=MODEL_PALETTE,
        ax=ax,
    )
    ax.set_ylim(0, 1.12)
    ax.set_title("Test Set Precision, Recall, F1-Score, and F2-Score Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation Metric")
    ax.legend(title="Model", loc="upper right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_roc_curves(
    curves_map: Dict[str, ModelEvaluationCurves], output_path: Path
) -> Path:
    """Graph 7: ROC curves for all evaluated models."""
    configure_ieee_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 6.0))

    for model_name, curve in curves_map.items():
        ax.plot(
            curve.fpr,
            curve.tpr,
            linewidth=2.2,
            color=MODEL_PALETTE.get(model_name),
            label=f"{model_name} (AUC = {curve.roc_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Chance")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves — Test Set")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_precision_recall_curves(
    curves_map: Dict[str, ModelEvaluationCurves],
    y_test: pd.Series,
    output_path: Path,
) -> Path:
    """Graph 8: Precision-Recall curves for all evaluated models."""
    configure_ieee_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 6.0))

    for model_name, curve in curves_map.items():
        ax.plot(
            curve.pr_recall,
            curve.pr_precision,
            linewidth=2.2,
            color=MODEL_PALETTE.get(model_name),
            label=f"{model_name} (AP = {curve.avg_precision:.4f})",
        )

    prevalence = float(y_test.mean())
    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        linewidth=1.2,
        label=f"Baseline Prevalence ({prevalence:.4f})",
    )
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_title("Precision-Recall Curves — Test Set")
    ax.legend(loc="upper right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_confusion_matrices(
    curves_map: Dict[str, ModelEvaluationCurves], output_path: Path
) -> Path:
    """Graph 9: Confusion matrices for all four models in a 2x2 grid."""
    configure_ieee_plot_style()
    model_names = list(curves_map.keys())
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    axes_flat = axes.ravel()

    for ax, model_name in zip(axes_flat, model_names):
        cm = curves_map[model_name].confusion_matrix
        total = max(int(cm.sum()), 1)
        annot = np.empty_like(cm, dtype=object)
        for r in range(2):
            for c in range(2):
                annot[r, c] = f"{cm[r, c]:,}\n({100.0 * cm[r, c] / total:.1f}%)"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred: No Sepsis", "Pred: Sepsis"],
            yticklabels=["Actual: No Sepsis", "Actual: Sepsis"],
            annot_kws={"size": 10, "weight": "bold"},
        )
        ax.set_title(model_name)

    fig.suptitle("Test Set Confusion Matrices Across All Models", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_fp_fn_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Graph 10: False Positive and False Negative comparison across models."""
    configure_ieee_plot_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.0))

    models = results_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.36

    fps = results_df["False Positives"].to_numpy()
    fns = results_df["False Negatives"].to_numpy()

    b1 = ax.bar(x - width / 2, fps, width, label="False Positives (False Alarms)", color="#DD8452")
    b2 = ax.bar(x + width / 2, fns, width, label="False Negatives (Missed Sepsis)", color="#C44E52")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha="right")
    ax.set_ylabel("Number of Records")
    ax.set_title("False Positives vs. False Negatives Comparison — Test Set")
    ax.legend()

    for bar in list(b1) + list(b2):
        ax.annotate(
            f"{int(bar.get_height()):,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_training_time_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Graph 11: Model training time comparison (classifier fit vs GWO overhead)."""
    configure_ieee_plot_style()
    fig, ax = plt.subplots(figsize=(9.0, 5.0))

    models = results_df["Model"].tolist()
    train_times = results_df["Training Time (s)"].to_numpy()
    gwo_times = results_df["GWO Time (s)"].to_numpy()

    b1 = ax.bar(models, train_times, label="Classifier Training Time (s)", color="#4C72B0", width=0.52)
    b2 = ax.bar(
        models,
        gwo_times,
        bottom=train_times,
        label="GWO Feature Selection Time (s)",
        color="#8172B3",
        width=0.52,
    )

    ax.set_ylabel("Time (seconds)")
    ax.set_title("Model Training and Feature Selection Time Comparison")
    plt.xticks(rotation=12, ha="right")
    ax.legend()

    totals = train_times + gwo_times
    for bar, tot in zip(b2, totals):
        ax.annotate(
            f"{tot:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, tot),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_all_visualizations(
    graphs_dir: Path,
    split_summary: pd.DataFrame,
    missing_summary: pd.DataFrame,
    gwo_result: GWOResult,
    test_results_df: pd.DataFrame,
    test_curves: Dict[str, ModelEvaluationCurves],
    y_test: pd.Series,
) -> List[Path]:
    """Generate and export all 11 publication-quality graphs to ``graphs_dir``."""
    graphs_dir = Path(graphs_dir)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    generated = [
        plot_class_distribution(split_summary, graphs_dir / "01_class_distribution.png"),
        plot_missing_value_analysis(missing_summary, graphs_dir / "02_missing_value_analysis.png"),
        plot_gwo_feature_selection(gwo_result, graphs_dir / "03_gwo_convergence.png"),
        plot_selected_vs_original_features(
            gwo_result, graphs_dir / "04_selected_vs_original_features.png"
        ),
        plot_model_accuracy_comparison(
            test_results_df, graphs_dir / "05_model_accuracy_comparison.png"
        ),
        plot_prf_comparison(
            test_results_df, graphs_dir / "06_precision_recall_f1_f2_comparison.png"
        ),
        plot_roc_curves(test_curves, graphs_dir / "07_roc_curves.png"),
        plot_precision_recall_curves(
            test_curves, y_test, graphs_dir / "08_precision_recall_curves.png"
        ),
        plot_confusion_matrices(test_curves, graphs_dir / "09_confusion_matrices.png"),
        plot_fp_fn_comparison(test_results_df, graphs_dir / "10_fp_fn_comparison.png"),
        plot_training_time_comparison(
            test_results_df, graphs_dir / "11_training_time_comparison.png"
        ),
    ]
    return generated
