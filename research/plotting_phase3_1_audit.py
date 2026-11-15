"""
TreadVision: Phase 3.1.1 Feature Importance Validation Audit Visualization Engine
Generates high-contrast, publication-ready (300 DPI) dark automotive figures:
1. fig01_glcm_correlation_and_covariance.png
2. fig02_locpo_discrete_vs_continuous_erosion.png
3. fig03_hu_moment_pattern_distribution.png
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
ACCENT_PURPLE = "#c084fc"

FIG_DIR = Path("reports") / "ai_ml" / "phase3" / "phase3_1_audit" / "figures"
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
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "figure.titlesize": 14,
        "figure.titleweight": "bold"
    })


# ==============================================================================
# FIGURE 1: GLCM CORRELATION & MULTICOLLINEARITY
# ==============================================================================

def plot_glcm_correlation_matrices(
    pearson_df: pd.DataFrame,
    spearman_df: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig01_glcm_correlation_and_covariance.png"
):
    """Plot Pearson and Spearman correlation heatmaps of GLCM features."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    
    clean_labels = [
        "Contrast", "Dissimilarity", "Homogeneity",
        "Energy", "Correlation", "ASM"
    ]
    
    # 1. Pearson
    mat_p = pearson_df.values.astype(float)
    im0 = axes[0].imshow(mat_p, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    for i in range(len(clean_labels)):
        for j in range(len(clean_labels)):
            val = mat_p[i, j]
            text_col = "#ffffff" if abs(val) > 0.45 else "#000000"
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color=text_col, fontsize=10, fontweight="bold")
    axes[0].set_xticks(range(len(clean_labels)))
    axes[0].set_yticks(range(len(clean_labels)))
    axes[0].set_xticklabels(clean_labels, rotation=45, ha="right", fontsize=9.5)
    axes[0].set_yticklabels(clean_labels, fontsize=9.5)
    axes[0].set_title("A: GLCM Pearson Correlation (Linear Collinearity)", pad=10)
    
    # 2. Spearman
    mat_s = spearman_df.values.astype(float)
    im1 = axes[1].imshow(mat_s, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    for i in range(len(clean_labels)):
        for j in range(len(clean_labels)):
            val = mat_s[i, j]
            text_col = "#ffffff" if abs(val) > 0.45 else "#000000"
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", color=text_col, fontsize=10, fontweight="bold")
    axes[1].set_xticks(range(len(clean_labels)))
    axes[1].set_yticks(range(len(clean_labels)))
    axes[1].set_xticklabels(clean_labels, rotation=45, ha="right", fontsize=9.5)
    axes[1].set_yticklabels(clean_labels, fontsize=9.5)
    axes[1].set_title("B: GLCM Spearman Correlation (Monotonic Collinearity)", pad=10)
    
    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), fraction=0.03, pad=0.04)
    cbar.set_label("Correlation Coefficient", color=TEXT_COLOR, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    
    fig.suptitle("Phase 3.1.1 Audit: GLCM Texture Feature Collinearity Matrices", y=0.98)
    plt.tight_layout(rect=[0, 0, 0.92, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 2: LOCPO DISCRETE VS CONTINUOUS CONFIDENCE EROSION
# ==============================================================================

def plot_locpo_discrete_vs_continuous(
    df_locpo: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig02_locpo_discrete_vs_continuous_erosion.png"
):
    """Plot discrete F1 drop vs continuous decision margin drop across CAD patterns."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    
    # Top 10 features by Turanza margin drop
    top10 = df_locpo.sort_values(by="margin_drop_Turanza_T005", ascending=False).head(10).iloc[::-1]
    y_pos = np.arange(len(top10))
    h = 0.2
    
    # Left: Discrete Macro F1 Drops
    axes[0].barh(y_pos + 1.5*h, top10["f1_drop_Primacy_4"], height=h, color=ACCENT_CYAN, label="Primacy 4")
    axes[0].barh(y_pos + 0.5*h, top10["f1_drop_PremiumContact_6"], height=h, color=ACCENT_GREEN, label="PremiumContact 6")
    axes[0].barh(y_pos - 0.5*h, top10["f1_drop_Turanza_T005"], height=h, color=ACCENT_AMBER, label="Turanza T005")
    axes[0].barh(y_pos - 1.5*h, top10["f1_drop_EfficientGrip"], height=h, color=ACCENT_ROSE, label="EfficientGrip")
    
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top10["feature_name"], fontsize=9)
    axes[0].set_xlabel("Discrete Macro F1 Score Drop")
    axes[0].set_title("A: Discrete Metric (Masked at 0.0000 on 3 Patterns)", pad=10)
    axes[0].grid(True, axis="x")
    axes[0].axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    axes[0].legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=8.5)
    
    # Right: Continuous Decision Margin Drops
    axes[1].barh(y_pos + 1.5*h, top10["margin_drop_Primacy_4"], height=h, color=ACCENT_CYAN, label="Primacy 4")
    axes[1].barh(y_pos + 0.5*h, top10["margin_drop_PremiumContact_6"], height=h, color=ACCENT_GREEN, label="PremiumContact 6")
    axes[1].barh(y_pos - 0.5*h, top10["margin_drop_Turanza_T005"], height=h, color=ACCENT_AMBER, label="Turanza T005")
    axes[1].barh(y_pos - 1.5*h, top10["margin_drop_EfficientGrip"], height=h, color=ACCENT_ROSE, label="EfficientGrip")
    
    axes[1].set_xlabel("Continuous Decision Margin Drop (p_true - max_other)")
    axes[1].set_title("B: Continuous Decision Margin Drop (Confidence Erosion)", pad=10)
    axes[1].grid(True, axis="x")
    axes[1].axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    
    fig.suptitle("Phase 3.1.1 Audit: Discrete Metric Masking vs Continuous Margin Erosion in LOCPO", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 3: HU MOMENT PATTERN-LEVEL BEHAVIOR
# ==============================================================================

def plot_hu_moment_pattern_behavior(
    df_locpo: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig03_hu_moment_pattern_distribution.png"
):
    """Plot fold-by-fold LOCPO permutation drops of Hu invariant moments."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(11, 6))
    
    hu_cols = [f"hu_moment_{i}" for i in range(1, 8)]
    sub_hu = df_locpo[df_locpo["feature_name"].isin(hu_cols)].sort_values(by="feature_name").reset_index(drop=True)
    
    y_pos = np.arange(len(sub_hu))
    h = 0.2
    
    ax.barh(y_pos + 1.5*h, sub_hu["f1_drop_Primacy_4"], height=h, color=ACCENT_CYAN, label="Primacy 4")
    ax.barh(y_pos + 0.5*h, sub_hu["f1_drop_PremiumContact_6"], height=h, color=ACCENT_GREEN, label="PremiumContact 6")
    ax.barh(y_pos - 0.5*h, sub_hu["f1_drop_Turanza_T005"], height=h, color=ACCENT_AMBER, label="Turanza T005 (Localized Overfit)")
    ax.barh(y_pos - 1.5*h, sub_hu["f1_drop_EfficientGrip"], height=h, color=ACCENT_ROSE, label="EfficientGrip")
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub_hu["feature_name"], fontsize=10)
    ax.set_xlabel("Held-Out Permutation Macro F1 Score Drop")
    ax.set_title("Hu Invariant Moments: Permutation Drop Across 4 CAD Master Geometries", pad=12)
    ax.grid(True, axis="x")
    ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower left", fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
