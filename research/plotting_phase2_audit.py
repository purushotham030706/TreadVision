"""
TreadVision: Phase 2.1 Audit Publication Visualization Engine
Generates dark-themed, publication-ready figures (300 DPI) for Phase 2.1 audit:
1. fig01_leave_one_cad_pattern_out.png
2. fig02_deduplicated_vs_original_defect_benchmark.png
3. fig03_statistical_significance_audit.png
4. fig04_mileage_target_nature_and_residuals.png
"""
from typing import Dict, Any, List, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import binom

DARK_BG = "#0f172a"
PANEL_BG = "#1e293b"
TEXT_COLOR = "#f8fafc"
MUTED_TEXT = "#94a3b8"
GRID_COLOR = "#334155"

ACCENT_CYAN = "#38bdf8"
ACCENT_GREEN = "#34d399"
ACCENT_AMBER = "#fbbf24"
ACCENT_ROSE = "#f43f5e"
ACCENT_INDIGO = "#818cf8"
ACCENT_PURPLE = "#c084fc"

FIG_DIR = Path("reports") / "ai_ml" / "phase2_audit" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_plot_theme():
    """Apply consistent high-contrast dark automotive styling."""
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor": PANEL_BG,
        "savefig.facecolor": DARK_BG,
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": MUTED_TEXT,
        "ytick.color": MUTED_TEXT,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.labelweight": "bold",
        "figure.titlesize": 15,
        "figure.titleweight": "bold"
    })


def plot_leave_one_cad_pattern_out(locpo_results: Dict[str, Any], save_path: Path = FIG_DIR / "fig01_leave_one_cad_pattern_out.png"):
    """Plot per-fold and mean accuracy for Leave-One-CAD-Pattern-Out cross-validation."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    summary = locpo_results["summary"]
    patterns = locpo_results["patterns"]
    models = ["rf", "svm", "knn"]
    model_labels = ["Random Forest", "Linear SVM", "KNN (k=3)"]
    
    # Left: 25-D Baseline
    ax1 = axes[0]
    res_25 = [r for r in summary if r["feature_config"] == "25-D Baseline"]
    x = np.arange(len(patterns))
    width = 0.25
    
    for idx, (m, lbl, col) in enumerate(zip(models, model_labels, [ACCENT_CYAN, ACCENT_GREEN, ACCENT_AMBER])):
        match = next(r for r in res_25 if r["model"] == m)
        rects = ax1.bar(x + (idx - 1)*width, match["fold_accuracies"], width, label=lbl, color=col, alpha=0.85)
        for rect in rects:
            h = rect.get_height()
            ax1.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width()/2, h/2),
                         ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=9, rotation=90)
            
    ax1.set_title("25-D Baseline Features")
    ax1.set_xticks(x)
    ax1.set_xticklabels(patterns, rotation=15, ha="right")
    ax1.set_ylabel("Held-Out Pattern Accuracy")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    # Right: 31-D Enhanced
    ax2 = axes[1]
    res_31 = [r for r in summary if r["feature_config"] == "31-D Enhanced"]
    for idx, (m, lbl, col) in enumerate(zip(models, model_labels, [ACCENT_CYAN, ACCENT_GREEN, ACCENT_AMBER])):
        match = next(r for r in res_31 if r["model"] == m)
        rects = ax2.bar(x + (idx - 1)*width, match["fold_accuracies"], width, label=lbl, color=col, alpha=0.85)
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width()/2, h/2),
                         ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=9, rotation=90)
            
    ax2.set_title("31-D Enhanced Features")
    ax2.set_xticks(x)
    ax2.set_xticklabels(patterns, rotation=15, ha="right")
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(True, axis="y")
    
    fig.suptitle("Task 1: Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation (Unseen Tread Geometries)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_deduplicated_defect_benchmark(
    uncorrected_df: Path,
    corrected_results: List[Dict[str, Any]],
    save_path: Path = FIG_DIR / "fig02_deduplicated_vs_original_defect_benchmark.png"
):
    """Compare defect classification metrics before vs after deduplication."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    import pandas as pd
    old_df = pd.read_csv(uncorrected_df)
    new_df = pd.DataFrame(corrected_results)
    
    models = ["rf", "svm", "knn"]
    model_labels = ["Random Forest", "SVM (RBF)", "KNN"]
    x = np.arange(len(models))
    width = 0.35
    
    # Panel 1: TyreNet
    ax1 = axes[0]
    old_tn = old_df[(old_df["dataset_name"] == "TyreNet") & (old_df["feature_config"] == "31-D")]
    new_tn = new_df[(new_df["dataset_name"] == "TyreNet") & (new_df["feature_config"] == "31-D Enhanced")]
    
    acc_old_tn = [old_tn[old_tn["model"] == m]["accuracy_mean"].values[0] for m in models]
    acc_new_tn = [new_tn[new_tn["model"] == m]["accuracy_mean"].values[0] for m in models]
    
    r1 = ax1.bar(x - width/2, acc_old_tn, width, label="Original (N=1,698, With Duplicates)", color=ACCENT_ROSE, alpha=0.85)
    r2 = ax1.bar(x + width/2, acc_new_tn, width, label="Deduplicated (N=1,693, Canonical)", color=ACCENT_GREEN, alpha=0.85)
    ax1.set_title("TyreNet Defect Detection")
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels)
    ax1.set_ylabel("5-Fold CV Accuracy")
    ax1.set_ylim(0.75, 0.95)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    for r in r1:
        h = r.get_height()
        ax1.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h - 0.03), ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
    for r in r2:
        h = r.get_height()
        ax1.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h - 0.03), ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
        
    # Panel 2: Defective & Good Tyres
    ax2 = axes[1]
    old_dg = old_df[(old_df["dataset_name"] == "Digital Images of Defective and Good Condition Tyres") & (old_df["feature_config"] == "31-D")]
    new_dg = new_df[(new_df["dataset_name"] == "Digital Images of Defective and Good Condition Tyres") & (new_df["feature_config"] == "31-D Enhanced")]
    
    acc_old_dg = [old_dg[old_dg["model"] == m]["accuracy_mean"].values[0] for m in models]
    acc_new_dg = [new_dg[new_dg["model"] == m]["accuracy_mean"].values[0] for m in models]
    
    r3 = ax2.bar(x - width/2, acc_old_dg, width, label="Original (N=1,856, With Duplicates)", color=ACCENT_ROSE, alpha=0.85)
    r4 = ax2.bar(x + width/2, acc_new_dg, width, label="Deduplicated (N=1,828, Canonical)", color=ACCENT_GREEN, alpha=0.85)
    ax2.set_title("Defective & Good Tyres Defect Detection")
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_labels)
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    for r in r3:
        h = r.get_height()
        ax2.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h - 0.03), ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
    for r in r4:
        h = r.get_height()
        ax2.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h - 0.03), ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
        
    fig.suptitle("Task 4: Corrected Defect Detection Performance (Before vs. After Deduplication)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_statistical_significance_audit(paired_results: Dict[str, Any], save_path: Path = FIG_DIR / "fig03_statistical_significance_audit.png"):
    """Plot paired McNemar contingency matrix and exact binomial null distribution."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Contingency Matrix
    ax1 = axes[0]
    cm_data = np.array([
        [paired_results["knn_paired_contingency"]["both_correct"], paired_results["knn_paired_contingency"]["only_25d_correct"]],
        [paired_results["knn_paired_contingency"]["only_31d_correct"], paired_results["knn_paired_contingency"]["both_wrong"]]
    ])
    
    im = ax1.imshow(cm_data, cmap="Blues", interpolation="nearest")
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, str(cm_data[i, j]), ha="center", va="center",
                     color="#ffffff" if cm_data[i, j] > 10 else "#94a3b8",
                     fontsize=18, fontweight="bold")
            
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["31-D Correct", "31-D Incorrect"])
    ax1.set_yticklabels(["25-D Correct", "25-D Incorrect"])
    ax1.set_title(f"Paired Sample Discordance Matrix (N = 36)\nDiscordant: b=2 (25-D only), c=6 (31-D only)")
    ax1.set_xlabel("31-D Enhanced Outcome")
    ax1.set_ylabel("25-D Baseline Outcome")
    
    # Right: Exact Binomial Null Distribution (n=8, p=0.5)
    ax2 = axes[1]
    n_disc = paired_results["knn_paired_contingency"]["only_25d_correct"] + paired_results["knn_paired_contingency"]["only_31d_correct"]
    k_vals = np.arange(0, n_disc + 1)
    probs = binom.pmf(k_vals, n_disc, 0.5)
    
    bars = ax2.bar(k_vals, probs, color=ACCENT_CYAN, alpha=0.7, edgecolor="#ffffff", linewidth=0.5)
    # Highlight observed k <= 2 and k >= 6
    for k, b in zip(k_vals, bars):
        if k <= min(2, 6) or k >= max(2, 6):
            b.set_color(ACCENT_ROSE)
            
    pval = paired_results["mcnemar_exact_binomial_pvalue"]
    ax2.axvline(2, color=ACCENT_AMBER, linestyle="--", linewidth=2, label=f"Observed k=2 (p = {pval:.4f})")
    ax2.set_title(f"Exact Two-Sided Binomial Null Distribution (n = {n_disc}, p = 0.5)\np = {pval:.4f} > 0.05 (Not Statistically Significant)")
    ax2.set_xlabel("Number of Successes for 25-D among Discordant Pairs")
    ax2.set_ylabel("Null Probability")
    ax2.set_xticks(k_vals)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    fig.suptitle("Task 5: Statistical Rigor Audit: Paired McNemar / Exact Binomial Test for KNN", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_mileage_target_nature_and_residuals(save_path: Path = FIG_DIR / "fig04_mileage_target_nature_and_residuals.png"):
    """Plot distribution of odometer mileage readings with explicit non-depth disclaimer."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    import pandas as pd
    df = pd.read_csv("data/features/public_features_31d.csv")
    sub = df[df["dataset_name"] == "Annotated Tyre Image Dataset"].copy()
    
    mileages = []
    for lbl in sub["original_label"].tolist():
        digits = "".join([c for c in str(lbl) if c.isdigit()])
        mileages.append(float(digits) if digits else np.nan)
    sub["mileage"] = mileages
    sub = sub.dropna(subset=["mileage"])
    
    # Left: Histogram of vehicle odometer readings
    ax1 = axes[0]
    ax1.hist(sub["mileage"] / 1000.0, bins=25, color=ACCENT_INDIGO, edgecolor="#ffffff", linewidth=0.5, alpha=0.85)
    ax1.set_title("Annotated Tyre Dataset Target Distribution\n(Vehicle Odometer Readings across 45 Folders)")
    ax1.set_xlabel("Reported Vehicle Odometer Mileage (1,000 km)")
    ax1.set_ylabel("Number of Photographs (Total N = 445)")
    ax1.grid(True, axis="y")
    
    # Add prominent warning box
    ax1.text(0.50, 0.85, "NOTE: Represents vehicle odometer\nreading, NOT calibrated physical\ntread depth (mm) or verified tyre age.",
             transform=ax1.transAxes, ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.5", facecolor=ACCENT_ROSE, alpha=0.25, edgecolor=ACCENT_ROSE),
             fontsize=10, fontweight="bold", color="#fca5a5")
    
    # Right: Folder sample sizes and variance
    ax2 = axes[1]
    folder_counts = sub["original_label"].value_counts()
    ax2.bar(range(len(folder_counts)), folder_counts.values, color=ACCENT_CYAN, alpha=0.7)
    ax2.set_title("Photographs Per Odometer Reading Folder\n(Clustered Capture Structure: ~10 images / folder)")
    ax2.set_xlabel("45 Discrete Mileage Folders (0 km to 113,000 km)")
    ax2.set_ylabel("Image Count per Folder")
    ax2.set_ylim(0, 15)
    ax2.grid(True, axis="y")
    
    fig.suptitle("Task 3: Mileage Target Nature Audit: Vehicle Odometer Surrogacy", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")
