"""
evaluate.py - Evaluate trained sentiment pipelines and generate reports / plots.

Loads the saved pipelines and test split, computes metrics,
generates confusion matrices, comparison charts, and saves
everything into the results/ directory.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────
MODELS_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
}
LABELS = ["Negative", "Positive"]


def load_artifacts():
    """Load test split and trained pipelines."""
    X_test, y_test = joblib.load(os.path.join(MODELS_DIR, "test_split.joblib"))

    pipelines = {}
    for key in MODEL_NAMES:
        path = os.path.join(MODELS_DIR, f"{key}_pipeline.joblib")
        pipelines[key] = joblib.load(path)
        print(f"  Loaded pipeline: {path}")

    return X_test, y_test, pipelines


def compute_metrics(y_true, y_pred):
    """Return dict of core classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
    }


def plot_confusion_matrix(y_true, y_pred, model_display_name, filename):
    """Save a styled confusion-matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix – {model_display_name}", fontsize=14, pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
    plt.close(fig)
    print(f"    Saved {filename}")


def plot_accuracy_comparison(metrics_df):
    """Bar chart comparing model accuracies."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0", "#DD8452"]
    bars = ax.bar(metrics_df["Model"], metrics_df["Accuracy"], color=colors, width=0.5)
    for bar, val in zip(bars, metrics_df["Accuracy"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Accuracy Comparison", fontsize=14, pad=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "model_accuracy_comparison.png"), dpi=150)
    plt.close(fig)
    print("    Saved model_accuracy_comparison.png")


def plot_metrics_comparison(metrics_df):
    """Grouped bar chart: Precision, Recall, F1-Score per model."""
    metric_cols = ["Precision", "Recall", "F1-Score"]
    x = np.arange(len(metric_cols))
    width = 0.3
    colors = ["#4C72B0", "#DD8452"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        vals = [row[m] for m in metric_cols]
        bars = ax.bar(x + i * width, vals, width, label=row["Model"], color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metric_cols, fontsize=12)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Precision, Recall & F1-Score Comparison", fontsize=14, pad=12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "model_metrics_comparison.png"), dpi=150)
    plt.close(fig)
    print("    Saved model_metrics_comparison.png")


def plot_class_distribution(y_test):
    """Pie + bar of test-set class distribution."""
    counts = pd.Series(y_test).value_counts().sort_index()
    labels = LABELS
    colors = ["#E57373", "#81C784"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    axes[0].pie(counts, labels=labels, autopct="%1.1f%%", colors=colors,
                startangle=90, textprops={"fontsize": 12})
    axes[0].set_title("Class Distribution (Test Set)", fontsize=13)

    # Bar chart
    bars = axes[1].bar(labels, counts, color=colors, width=0.5)
    for bar, val in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                     str(val), ha="center", va="bottom", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Count", fontsize=12)
    axes[1].set_title("Class Distribution (Test Set)", fontsize=13)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=150)
    plt.close(fig)
    print("    Saved class_distribution.png")


def select_best_model(metrics_df, pipelines):
    """Pick the model with the highest F1-Score; break ties by accuracy."""
    best_idx = metrics_df["F1-Score"].idxmax()
    best_row = metrics_df.loc[best_idx]
    best_key = best_row["Key"]
    best_pipeline = pipelines[best_key]

    path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(best_pipeline, path)
    print(f"\n  ★ Best model: {best_row['Model']}  (F1={best_row['F1-Score']:.4f})")
    print(f"    Saved → {path}")
    return best_row


def main():
    print(f"\n{'='*60}")
    print("EVALUATION: Loading Artifacts")
    print(f"{'='*60}")
    X_test, y_test, pipelines = load_artifacts()

    # ── Compute metrics per model ────────────────────────────────
    print(f"\n{'='*60}")
    print("EVALUATION: Computing Metrics on Test Set")
    print(f"{'='*60}")

    rows = []
    for key, display in MODEL_NAMES.items():
        y_pred = pipelines[key].predict(X_test)
        m = compute_metrics(y_test, y_pred)
        m["Model"] = display
        m["Key"] = key
        rows.append(m)

        print(f"\n  {display}")
        print(f"    Accuracy : {m['Accuracy']:.4f}")
        print(f"    Precision: {m['Precision']:.4f}")
        print(f"    Recall   : {m['Recall']:.4f}")
        print(f"    F1-Score : {m['F1-Score']:.4f}")

        # Full classification report
        report = classification_report(y_test, y_pred, target_names=LABELS)
        print(f"\n{report}")

    metrics_df = pd.DataFrame(rows)

    # ── Save comparison CSV ──────────────────────────────────────
    out_cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    metrics_df[out_cols].to_csv(
        os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False
    )
    print("  Saved model_comparison.csv")

    # ── Plots ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("EVALUATION: Generating Visualizations")
    print(f"{'='*60}")

    cm_filenames = {
        "logistic_regression": "confusion_matrix_logistic.png",
        "naive_bayes": "confusion_matrix_naive_bayes.png",
    }
    for key, display in MODEL_NAMES.items():
        y_pred = pipelines[key].predict(X_test)
        fname = cm_filenames.get(key, f"confusion_matrix_{key}.png")
        plot_confusion_matrix(y_test, y_pred, display, fname)

    plot_accuracy_comparison(metrics_df)
    plot_metrics_comparison(metrics_df)
    plot_class_distribution(y_test)

    # ── Best model ───────────────────────────────────────────────
    best = select_best_model(metrics_df, pipelines)

    # ── Textual evaluation report ────────────────────────────────
    report_lines = [
        "=" * 60,
        "SENTIMENT CLASSIFIER – EVALUATION REPORT",
        "=" * 60,
        "",
    ]
    for _, row in metrics_df.iterrows():
        report_lines += [
            f"Model     : {row['Model']}",
            f"  Accuracy : {row['Accuracy']:.4f}",
            f"  Precision: {row['Precision']:.4f}",
            f"  Recall   : {row['Recall']:.4f}",
            f"  F1-Score : {row['F1-Score']:.4f}",
            "",
        ]
    report_lines += [
        f"Best Model: {best['Model']} (F1-Score = {best['F1-Score']:.4f})",
        "",
        "Generated files:",
        "  results/model_comparison.csv",
        "  results/confusion_matrix_logistic.png",
        "  results/confusion_matrix_naive_bayes.png",
        "  results/model_accuracy_comparison.png",
        "  results/model_metrics_comparison.png",
        "  results/class_distribution.png",
        "  results/evaluation_report.txt",
        "",
        "=" * 60,
    ]
    report_text = "\n".join(report_lines)
    with open(os.path.join(RESULTS_DIR, "evaluation_report.txt"), "w") as f:
        f.write(report_text)
    print("\n  Saved evaluation_report.txt")

    print(f"\n{'='*60}")
    print("All evaluations and visualizations complete.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

