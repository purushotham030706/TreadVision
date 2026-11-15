"""
TreadVision: Publication Visualization Engine for Phase 2 Benchmarking
Generates dark-themed, publication-ready figures (300 DPI) for:
1. 25-D Baseline vs 31-D Enhanced performance comparison with 95% CIs.
2. Multi-panel confusion matrices (Out-of-fold and held-out test).
3. Hyperparameter search sensitivity and inner CV score distributions.
4. Per-class F1-scores across Good, Moderate, and Worn wear states.
5. Real-world binary defect benchmarking (TyreNet & Defective/Good).
6. Continuous mileage regression scatter and residual analysis.
"""
from typing import Dict, Any, List, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Visual Theme Configuration (Dark Automotive Theme)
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

FIG_DIR = Path("reports") / "ai_ml" / "phase2" / "figures"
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


def plot_25d_vs_31d_comparison(nested_results: List[Dict[str, Any]], save_path: Path = FIG_DIR / "fig01_25d_vs_31d_comparison.png"):
    """Multi-bar comparison of Accuracy, Balanced Accuracy, and Macro F1 with error bars."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    
    models = ["rf", "svm", "knn"]
    model_labels = ["Random Forest", "Support Vector Machine", "K-Nearest Neighbours"]
    metrics = ["cv_accuracy", "cv_balanced_accuracy", "cv_f1_macro"]
    metric_titles = ["Accuracy (Group CV)", "Balanced Accuracy", "Macro F1-Score"]
    
    x = np.arange(len(models))
    width = 0.35
    
    for ax_idx, (metric_key, title) in enumerate(zip(metrics, metric_titles)):
        ax = axes[ax_idx]
        
        # Extract 25-D values
        res_25 = [r for r in nested_results if r["feature_config"] == "25-D Baseline"]
        res_31 = [r for r in nested_results if r["feature_config"] == "31-D Enhanced"]
        
        means_25 = [next(r[f"{metric_key}_mean"] for r in res_25 if r["model_name"] == m) for m in models]
        stds_25 = [next(r[f"{metric_key}_std"] for r in res_25 if r["model_name"] == m) for m in models]
        
        means_31 = [next(r[f"{metric_key}_mean"] for r in res_31 if r["model_name"] == m) for m in models]
        stds_31 = [next(r[f"{metric_key}_std"] for r in res_31 if r["model_name"] == m) for m in models]
        
        rects1 = ax.bar(x - width/2, means_25, width, yerr=stds_25, capsize=5, label="25-D Baseline", color=ACCENT_CYAN, alpha=0.85, edgecolor="#ffffff", linewidth=0.5)
        rects2 = ax.bar(x + width/2, means_31, width, yerr=stds_31, capsize=5, label="31-D Enhanced", color=ACCENT_GREEN, alpha=0.85, edgecolor="#ffffff", linewidth=0.5)
        
        # Value annotations
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h / 2),
                        ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10, rotation=90)
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h / 2),
                        ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10, rotation=90)
            
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, rotation=15, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.grid(True, axis="y")
        if ax_idx == 0:
            ax.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
            
    fig.suptitle("Controlled Feature Set Comparison: 25-D Baseline vs. 31-D Enhanced Representation", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_confusion_matrices(nested_results: List[Dict[str, Any]], save_path: Path = FIG_DIR / "fig02_confusion_matrices.png"):
    """Plot 2x3 grid of out-of-fold confusion matrices for 25-D vs 31-D across models."""
    set_plot_theme()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    
    models = ["rf", "svm", "knn"]
    model_titles = {"rf": "Random Forest", "svm": "Support Vector Machine", "knn": "K-Nearest Neighbours"}
    configs = ["25-D Baseline", "31-D Enhanced"]
    classes = ["Good", "Moderate", "Worn"]
    
    for row_idx, cfg in enumerate(configs):
        for col_idx, m_name in enumerate(models):
            ax = axes[row_idx, col_idx]
            match = next(r for r in nested_results if r["feature_config"] == cfg and r["model_name"] == m_name)
            cm = np.array(match["confusion_matrix"])
            
            # Confusion matrix display with pure matplotlib
            im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, format(cm[i, j], "d"),
                            ha="center", va="center",
                            color="#ffffff" if cm[i, j] > cm.max()/2 else "#94a3b8",
                            fontsize=14, fontweight="bold")
            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))
            ax.set_xticklabels(classes)
            ax.set_yticklabels(classes)
            
            acc = match["oof_accuracy"]
            f1 = match["oof_f1_macro"]
            ax.set_title(f"{model_titles[m_name]} ({cfg})\nOOF Acc: {acc:.1%} | Macro F1: {f1:.3f}", fontsize=11)
            ax.set_xlabel("Predicted Wear Class")
            ax.set_ylabel("True Wear Class")
            
    fig.suptitle("Out-of-Fold Confusion Matrices (StratifiedGroupKFold, 4 Folds, N = 36)", y=0.99)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_per_class_f1(nested_results: List[Dict[str, Any]], save_path: Path = FIG_DIR / "fig04_per_class_f1_performance.png"):
    """Plot per-class F1-scores for Good, Moderate, and Worn under 25-D vs 31-D."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    
    models = ["rf", "svm", "knn"]
    model_titles = ["Random Forest", "Support Vector Machine", "K-Nearest Neighbours"]
    classes = ["good", "moderate", "worn"]
    class_labels = ["Good", "Moderate", "Worn"]
    
    x = np.arange(len(classes))
    width = 0.35
    
    for ax_idx, (m_name, m_title) in enumerate(zip(models, model_titles)):
        ax = axes[ax_idx]
        res_25 = next(r for r in nested_results if r["feature_config"] == "25-D Baseline" and r["model_name"] == m_name)
        res_31 = next(r for r in nested_results if r["feature_config"] == "31-D Enhanced" and r["model_name"] == m_name)
        
        f1_25 = [res_25["per_class_f1"][c] for c in classes]
        f1_31 = [res_31["per_class_f1"][c] for c in classes]
        
        rects1 = ax.bar(x - width/2, f1_25, width, label="25-D Baseline", color=ACCENT_CYAN, alpha=0.85, edgecolor="#ffffff", linewidth=0.5)
        rects2 = ax.bar(x + width/2, f1_31, width, label="31-D Enhanced", color=ACCENT_GREEN, alpha=0.85, edgecolor="#ffffff", linewidth=0.5)
        
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h / 2),
                        ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10, rotation=90)
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h / 2),
                        ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10, rotation=90)
            
        ax.set_title(m_title)
        ax.set_xticks(x)
        ax.set_xticklabels(class_labels)
        ax.set_ylim(0.0, 1.08)
        ax.grid(True, axis="y")
        if ax_idx == 0:
            ax.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
            
    fig.suptitle("Per-Class F1-Score Breakdown (Good vs. Moderate vs. Worn)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_real_world_binary_defect(
    tyrenet_res_25: List[Dict[str, Any]],
    tyrenet_res_31: List[Dict[str, Any]],
    defgood_res_25: List[Dict[str, Any]],
    defgood_res_31: List[Dict[str, Any]],
    save_path: Path = FIG_DIR / "fig05_real_world_binary_defect_benchmark.png"
):
    """Plot binary defect classification metrics on public real-world datasets."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    models = ["rf", "svm", "knn"]
    model_labels = ["Random Forest", "Support Vector Machine", "K-Nearest Neighbours"]
    x = np.arange(len(models))
    width = 0.35
    
    # Panel 1: TyreNet
    ax1 = axes[0]
    acc_25_tn = [next(r["accuracy_mean"] for r in tyrenet_res_25 if r["model"] == m) for m in models]
    acc_31_tn = [next(r["accuracy_mean"] for r in tyrenet_res_31 if r["model"] == m) for m in models]
    std_25_tn = [next(r["accuracy_std"] for r in tyrenet_res_25 if r["model"] == m) for m in models]
    std_31_tn = [next(r["accuracy_std"] for r in tyrenet_res_31 if r["model"] == m) for m in models]
    
    r1 = ax1.bar(x - width/2, acc_25_tn, width, yerr=std_25_tn, capsize=5, label="25-D Baseline", color=ACCENT_CYAN, alpha=0.85)
    r2 = ax1.bar(x + width/2, acc_31_tn, width, yerr=std_31_tn, capsize=5, label="31-D Enhanced", color=ACCENT_GREEN, alpha=0.85)
    ax1.set_title("TyreNet (N = 1,698, Balanced Crops)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels)
    ax1.set_ylim(0.5, 0.95)
    ax1.set_ylabel("5-Fold CV Accuracy")
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    for rect in r1:
        h = rect.get_height()
        ax1.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h - 0.05),
                     ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
    for rect in r2:
        h = rect.get_height()
        ax1.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h - 0.05),
                     ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
        
    # Panel 2: Defective & Good Tyres
    ax2 = axes[1]
    acc_25_dg = [next(r["accuracy_mean"] for r in defgood_res_25 if r["model"] == m) for m in models]
    acc_31_dg = [next(r["accuracy_mean"] for r in defgood_res_31 if r["model"] == m) for m in models]
    std_25_dg = [next(r["accuracy_std"] for r in defgood_res_25 if r["model"] == m) for m in models]
    std_31_dg = [next(r["accuracy_std"] for r in defgood_res_31 if r["model"] == m) for m in models]
    
    r3 = ax2.bar(x - width/2, acc_25_dg, width, yerr=std_25_dg, capsize=5, label="25-D Baseline", color=ACCENT_CYAN, alpha=0.85)
    r4 = ax2.bar(x + width/2, acc_31_dg, width, yerr=std_31_dg, capsize=5, label="31-D Enhanced", color=ACCENT_GREEN, alpha=0.85)
    ax2.set_title("Defective & Good Tyres (N = 1,856, Uncropped)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_labels)
    ax2.grid(True, axis="y")
    
    for rect in r3:
        h = rect.get_height()
        ax2.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h - 0.05),
                     ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
    for rect in r4:
        h = rect.get_height()
        ax2.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h - 0.05),
                     ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=10)
        
    fig.suptitle("Real-World Decoupled Binary Defect Benchmarking (5-Fold Stratified CV)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_real_world_mileage_regression(
    mileage_res_25: List[Dict[str, Any]],
    mileage_res_31: List[Dict[str, Any]],
    save_path: Path = FIG_DIR / "fig06_real_world_mileage_regression.png"
):
    """Plot continuous mileage regression scatter and R^2 / MAE comparison."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Actual vs Predicted Scatter for best 31-D model (e.g. RF Regressor)
    ax1 = axes[0]
    best_31 = next(r for r in mileage_res_31 if r["model"] == "rf_regressor")
    y_true = np.array(best_31["y_true"]) / 1000.0  # in thousand km
    y_pred = np.array(best_31["y_pred"]) / 1000.0
    
    ax1.scatter(y_true, y_pred, alpha=0.45, color=ACCENT_CYAN, edgecolors="none", s=30, label="Annotated Tyre Samples (N=445)")
    lims = [0, 120]
    ax1.plot(lims, lims, color=ACCENT_AMBER, linestyle="--", linewidth=2, label="Ideal 1:1 Line")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_title(f"RF Regressor (31-D Enhanced)\n$R^2 = {best_31['r2_mean']:.3f}$ | MAE = {best_31['mae_km_mean']/1000.0:.1f}k km")
    ax1.set_xlabel("True Odometer Mileage (1,000 km)")
    ax1.set_ylabel("Predicted Mileage (1,000 km)")
    ax1.grid(True)
    ax1.legend(loc="upper left", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    # Right: R^2 Comparison across models (25-D vs 31-D)
    ax2 = axes[1]
    models = ["ridge", "rf_regressor", "svr"]
    model_labels = ["Ridge", "Random Forest Reg", "Support Vector Reg"]
    x = np.arange(len(models))
    width = 0.35
    
    r2_25 = [next(r["r2_mean"] for r in mileage_res_25 if r["model"] == m) for m in models]
    r2_31 = [next(r["r2_mean"] for r in mileage_res_31 if r["model"] == m) for m in models]
    std_25 = [next(r["r2_std"] for r in mileage_res_25 if r["model"] == m) for m in models]
    std_31 = [next(r["r2_std"] for r in mileage_res_31 if r["model"] == m) for m in models]
    
    ax2.bar(x - width/2, r2_25, width, yerr=std_25, capsize=5, label="25-D Baseline", color=ACCENT_CYAN, alpha=0.85)
    ax2.bar(x + width/2, r2_31, width, yerr=std_31, capsize=5, label="31-D Enhanced", color=ACCENT_GREEN, alpha=0.85)
    ax2.set_title("Continuous Mileage Prediction Accuracy ($R^2$ Score)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_labels)
    ax2.set_ylabel("5-Fold CV $R^2$ Score")
    ax2.set_ylim(0.0, 0.55)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    fig.suptitle("Real-World Mileage Degradation Regression (Annotated Tyre Dataset)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")
