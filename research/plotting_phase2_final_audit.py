"""
TreadVision: Phase 2.2 Final Consistency Audit Visualization Engine
Generates dark-themed, publication-ready figures (300 DPI) for:
1. fig01_near_duplicate_sensitivity_protocols.png
2. fig02_corrected_canonical_mileage_regression.png
3. fig03_sample_vs_group_paired_hypothesis_test.png
"""
from typing import Dict, Any, List
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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

FIG_DIR = Path("reports") / "ai_ml" / "phase2_audit_final" / "figures"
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


def plot_near_duplicate_sensitivity(sensitivity_results: List[Dict[str, Any]], save_path: Path = FIG_DIR / "fig01_near_duplicate_sensitivity_protocols.png"):
    """Plot Accuracy and ROC-AUC across Protocol A (Exact), B (Deduplicated), and C (Grouped)."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    df = pd.DataFrame(sensitivity_results)
    models = ["rf", "svm", "knn"]
    model_labels = ["Random Forest", "SVM (RBF)", "KNN (k=5)"]
    protocols = [
        ("Protocol A: Exact Deduplicated (N=1828)", "Protocol A\n(Exact Dedup, N=1,828)", ACCENT_CYAN),
        ("Protocol B: Perceptual Deduplicated (N=1821)", "Protocol B\n(Perceptual Dedup, N=1,821)", ACCENT_GREEN),
        ("Protocol C: Perceptual Grouped (N=1828)", "Protocol C\n(Grouped Pairs, N=1,828)", ACCENT_AMBER)
    ]
    
    x = np.arange(len(models))
    width = 0.25
    
    # Left: Accuracy
    ax1 = axes[0]
    for idx, (p_full, p_short, col) in enumerate(protocols):
        sub = df[df["protocol"] == p_full]
        accs = [sub[sub["model"] == m]["accuracy_mean"].values[0] for m in models]
        stds = [sub[sub["model"] == m]["accuracy_std"].values[0] for m in models]
        rects = ax1.bar(x + (idx - 1)*width, accs, width, yerr=stds, capsize=4, label=p_short, color=col, alpha=0.85)
        for r in rects:
            h = r.get_height()
            ax1.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h - 0.05), ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=9)
            
    ax1.set_title("5-Fold CV Accuracy Across Protocols")
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_labels)
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.75, 0.92)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", facecolor=PANEL_BG, edgecolor=GRID_COLOR, fontsize=9)
    
    # Right: ROC-AUC
    ax2 = axes[1]
    for idx, (p_full, p_short, col) in enumerate(protocols):
        sub = df[df["protocol"] == p_full]
        aucs = [sub[sub["model"] == m]["roc_auc_mean"].values[0] for m in models]
        stds = [sub[sub["model"] == m]["roc_auc_std"].values[0] for m in models]
        rects = ax2.bar(x + (idx - 1)*width, aucs, width, yerr=stds, capsize=4, label=p_short, color=col, alpha=0.85)
        for r in rects:
            h = r.get_height()
            ax2.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h - 0.05), ha="center", va="center", color=DARK_BG, fontweight="bold", fontsize=9)
            
    ax2.set_title("ROC-AUC Across Protocols")
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_labels)
    ax2.set_ylabel("ROC-AUC")
    ax2.set_ylim(0.85, 0.97)
    ax2.grid(True, axis="y")
    
    fig.suptitle("Task 2: Near-Duplicate Sensitivity Evaluation (Defective & Good Tyres)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_sample_vs_group_paired_comparison(group_data: Dict[str, Any], save_path: Path = FIG_DIR / "fig03_sample_vs_group_paired_hypothesis_test.png"):
    """Plot sample-level vs group-level paired comparison and small-N p-value inflation."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Group-Level Entity Outcomes (12 entities)
    ax1 = axes[0]
    df_ent = pd.DataFrame(group_data["entity_table"])
    entities = df_ent["tyre_id"].tolist()
    c25 = df_ent["correct_25d"].values
    c31 = df_ent["correct_31d"].values
    x = np.arange(len(entities))
    width = 0.35
    
    ax1.bar(x - width/2, c25, width, label="25-D Baseline (Views Correct / 3)", color=ACCENT_CYAN, alpha=0.85)
    ax1.bar(x + width/2, c31, width, label="31-D Enhanced (Views Correct / 3)", color=ACCENT_GREEN, alpha=0.85)
    ax1.set_title("Physical Entity-Level Accuracy (N = 12 Entities, 3 Views Each)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(entities, rotation=35, ha="right", fontsize=9)
    ax1.set_ylabel("Number of Views Correctly Classified (Max 3)")
    ax1.set_ylim(0, 3.5)
    ax1.set_yticks([0, 1, 2, 3])
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower left", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    # Right: P-Value Comparison (Sample-level vs Group-level)
    ax2 = axes[1]
    levels = ["Sample-Level McNemar\n(N=36, Discordant=8)\nViolates Independence", "Group-Level Binomial\n(N=12, Discordant=4)\nAccount for Clustered Views"]
    p_vals = [0.2891, group_data["exact_binomial_pvalue_group_level"]]
    
    bars = ax2.bar([0, 1], p_vals, width=0.45, color=[ACCENT_ROSE, ACCENT_AMBER], alpha=0.85, edgecolor="#ffffff")
    ax2.axhline(0.05, color="#ef4444", linestyle="--", linewidth=2, label="Significance Threshold (alpha = 0.05)")
    for b in bars:
        h = b.get_height()
        ax2.annotate(f"p = {h:.4f}\n(Not Significant)", xy=(b.get_x() + b.get_width()/2, h + 0.02),
                     ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold", fontsize=11)
        
    ax2.set_title("Hypothesis Test P-Value Comparison (25-D vs. 31-D KNN)")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(levels)
    ax2.set_ylabel("Exact Two-Sided Binomial P-Value")
    ax2.set_ylim(0.0, 0.80)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", facecolor=PANEL_BG, edgecolor=GRID_COLOR)
    
    fig.suptitle("Task 4: Paired Hypothesis Test Qualification (Sample-Level vs. Entity-Level)", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")
