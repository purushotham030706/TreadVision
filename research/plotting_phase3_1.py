"""
TreadVision: AI/ML Phase 3.1 Feature Importance & Model Interpretability Visualization Engine

Generates high-contrast, publication-ready (300 DPI) dark automotive themed figures:
1. fig01_rf_25d_feature_importance.png
2. fig02_rf_31d_feature_importance.png
3. fig03_permutation_importance_comparison.png
4. fig04_feature_group_contribution.png
5. fig05_cross_model_comparison.png
6. fig06_locpo_importance_stability.png
7. fig07_class_specific_importance.png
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

GROUP_COLORS = {
    "Edge Descriptors": ACCENT_CYAN,
    "GLCM Texture Descriptors": ACCENT_INDIGO,
    "Morphological Shape Descriptors": ACCENT_PURPLE,
    "Hu Invariant Moments": MUTED_TEXT,
    "Wear-Specific Descriptors": ACCENT_AMBER
}

FIG_DIR = Path("reports") / "ai_ml" / "phase3" / "phase3_1" / "figures"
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
# FIGURE 1: RF 25-D FEATURE IMPORTANCE
# ==============================================================================

def plot_rf_25d_feature_importance(
    df_mdi_25: pd.DataFrame,
    df_perm_25: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig01_rf_25d_feature_importance.png"
):
    """Plot RF 25-D MDI vs Permutation Importance ranking."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), sharey=False)
    
    # 1. MDI Ranking (top 15)
    top_mdi = df_mdi_25.head(15).iloc[::-1]
    y_pos = np.arange(len(top_mdi))
    colors_mdi = [GROUP_COLORS.get(g, ACCENT_CYAN) for g in top_mdi["feature_group"]]
    
    axes[0].barh(y_pos, top_mdi["importance_mean"], xerr=top_mdi["importance_std"],
                color=colors_mdi, alpha=0.85, edgecolor=TEXT_COLOR, linewidth=0.5, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_mdi["feature_name"], fontsize=9)
    axes[0].set_xlabel("Mean Decrease in Impurity (MDI)")
    axes[0].set_title("A: RF 25-D Impurity Importance (MDI, In-Sample)", pad=10)
    axes[0].grid(True, axis="x")
    
    # 2. Permutation Ranking (top 15)
    top_perm = df_perm_25.head(15).iloc[::-1]
    y_pos_p = np.arange(len(top_perm))
    colors_perm = [GROUP_COLORS.get(g, ACCENT_CYAN) for g in top_perm["feature_group"]]
    
    axes[1].barh(y_pos_p, top_perm["perm_importance_mean"], xerr=top_perm["perm_importance_std"],
                 color=colors_perm, alpha=0.85, edgecolor=TEXT_COLOR, linewidth=0.5, capsize=3)
    axes[1].set_yticks(y_pos_p)
    axes[1].set_yticklabels(top_perm["feature_name"], fontsize=9)
    axes[1].set_xlabel("Held-Out Permutation Drop (Macro F1)")
    axes[1].set_title("B: RF 25-D Permutation Importance (Held-Out CV)", pad=10)
    axes[1].grid(True, axis="x")
    axes[1].axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    
    # Legend
    legend_patches = [
        plt.Rectangle((0,0),1,1, color=c, label=grp)
        for grp, c in GROUP_COLORS.items() if grp != "Wear-Specific Descriptors"
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, fontsize=10)
    
    fig.suptitle("TreadVision Phase 3.1: Random Forest 25-D Baseline Feature Importance", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 2: RF 31-D FEATURE IMPORTANCE
# ==============================================================================

def plot_rf_31d_feature_importance(
    df_mdi_31: pd.DataFrame,
    df_perm_31: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig02_rf_31d_feature_importance.png"
):
    """Plot RF 31-D MDI vs Permutation Importance highlighting the 6 wear-specific descriptors."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(15, 10), sharey=False)
    
    # 1. MDI Ranking (top 18)
    top_mdi = df_mdi_31.head(18).iloc[::-1]
    y_pos = np.arange(len(top_mdi))
    colors_mdi = [GROUP_COLORS.get(g, ACCENT_CYAN) for g in top_mdi["feature_group"]]
    
    bars1 = axes[0].barh(y_pos, top_mdi["importance_mean"], xerr=top_mdi["importance_std"],
                        color=colors_mdi, alpha=0.88, edgecolor=TEXT_COLOR, linewidth=0.5, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_mdi["feature_name"], fontsize=9)
    axes[0].set_xlabel("Mean Decrease in Impurity (MDI)")
    axes[0].set_title("A: RF 31-D Impurity Importance (In-Sample)", pad=10)
    axes[0].grid(True, axis="x")
    
    # 2. Permutation Ranking (top 18)
    top_perm = df_perm_31.head(18).iloc[::-1]
    y_pos_p = np.arange(len(top_perm))
    colors_perm = [GROUP_COLORS.get(g, ACCENT_CYAN) for g in top_perm["feature_group"]]
    
    bars2 = axes[1].barh(y_pos_p, top_perm["perm_importance_mean"], xerr=top_perm["perm_importance_std"],
                         color=colors_perm, alpha=0.88, edgecolor=TEXT_COLOR, linewidth=0.5, capsize=3)
    axes[1].set_yticks(y_pos_p)
    axes[1].set_yticklabels(top_perm["feature_name"], fontsize=9)
    axes[1].set_xlabel("Held-Out Permutation Drop (Macro F1)")
    axes[1].set_title("B: RF 31-D Permutation Importance (Held-Out CV)", pad=10)
    axes[1].grid(True, axis="x")
    axes[1].axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    
    # Legend
    legend_patches = [
        plt.Rectangle((0,0),1,1, color=c, label=grp)
        for grp, c in GROUP_COLORS.items()
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02),
               frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, fontsize=9)
    
    fig.suptitle("TreadVision Phase 3.1: Random Forest 31-D Enhanced Feature Importance (Wear Descriptors in Amber)", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 3: PERMUTATION IMPORTANCE COMPARISON (25-D VS 31-D)
# ==============================================================================

def plot_permutation_importance_comparison(
    df_perm_25: pd.DataFrame,
    df_perm_31: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig03_permutation_importance_comparison.png"
):
    """Plot direct held-out permutation drop comparison between 25-D and 31-D models."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(13, 8))
    
    # Merge on feature name for common 25 features
    m = pd.merge(
        df_perm_25[["feature_name", "perm_importance_mean", "perm_importance_std"]].rename(
            columns={"perm_importance_mean": "perm_25d", "perm_importance_std": "std_25d"}
        ),
        df_perm_31[["feature_name", "perm_importance_mean", "perm_importance_std", "feature_group"]].rename(
            columns={"perm_importance_mean": "perm_31d", "perm_importance_std": "std_31d"}
        ),
        on="feature_name",
        how="outer"
    ).fillna(0.0)
    
    # Sort by 31-D importance
    m = m.sort_values(by="perm_31d", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(m))
    bar_height = 0.38
    
    ax.barh(y_pos - bar_height/2, m["perm_25d"], height=bar_height, color=ACCENT_CYAN,
            alpha=0.85, label="25-D Baseline Model", edgecolor=TEXT_COLOR, linewidth=0.4)
    ax.barh(y_pos + bar_height/2, m["perm_31d"], height=bar_height, color=ACCENT_AMBER,
            alpha=0.85, label="31-D Enhanced Model", edgecolor=TEXT_COLOR, linewidth=0.4)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m["feature_name"], fontsize=8.5)
    ax.set_xlabel("Held-Out Permutation Importance Delta (Macro F1 Drop)")
    ax.set_title("Held-Out Permutation Importance: 25-D Baseline vs 31-D Enhanced Representation", pad=12)
    ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    ax.grid(True, axis="x")
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 4: FEATURE-GROUP CONTRIBUTION (GROUPED PERMUTATION)
# ==============================================================================

def plot_feature_group_contribution(
    df_grouped: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig04_feature_group_contribution.png"
):
    """Plot grouped permutation drop vs sum of individual drops (highlighting redundancy/synergy)."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(12, 7))
    
    df_sorted = df_grouped.sort_values(by="grouped_perm_importance_mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))
    bar_height = 0.35
    
    # 1. Joint Grouped Permutation
    ax.barh(y_pos + bar_height/2, df_sorted["grouped_perm_importance_mean"],
            xerr=df_sorted["grouped_perm_importance_std"], height=bar_height,
            color=ACCENT_GREEN, alpha=0.9, label="Joint Group Permutation Drop (True Block Impact)",
            edgecolor=TEXT_COLOR, linewidth=0.5, capsize=4)
    
    # 2. Sum of Individual Drops
    ax.barh(y_pos - bar_height/2, df_sorted["sum_individual_perm_mean"],
            xerr=df_sorted["sum_individual_perm_std"], height=bar_height,
            color=ACCENT_INDIGO, alpha=0.75, label="Sum of Individual Feature Drops (Naive Sum)",
            edgecolor=TEXT_COLOR, linewidth=0.5, capsize=4)
    
    # Add redundancy ratio annotation
    for i, row in df_sorted.iterrows():
        ratio_str = f"Ratio: {row['redundancy_ratio']:.2f}x ({row['group_nature']})"
        x_val = max(row["grouped_perm_importance_mean"], row["sum_individual_perm_mean"]) + 0.01
        ax.text(x_val, y_pos[i], ratio_str, va="center", fontsize=9, color=ACCENT_AMBER, fontweight="bold")
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["feature_group"], fontsize=10)
    ax.set_xlabel("Held-Out Permutation Macro F1 Score Drop")
    ax.set_title("Feature-Group Contribution: Joint Group Permutation vs Sum of Individual Drops", pad=12)
    ax.grid(True, axis="x")
    ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 5: CROSS-MODEL COMPARISON (RF, SVM, KNN)
# ==============================================================================

def plot_cross_model_comparison(
    comp_dict: Dict[str, Any],
    output_path: Path = FIG_DIR / "fig05_cross_model_comparison.png"
):
    """Plot cross-model rank correlation heatmap and top feature agreement across RF, SVM, KNN."""
    set_plot_theme()
    df_comp = comp_dict["comparison_table"]
    corr_mat = comp_dict["rank_correlation_matrix"]
    
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.4])
    
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    
    # Left: Spearman Rank Correlation Heatmap
    clean_labels = [
        "RF Impurity", "RF Perm", "SVM |Weight|",
        "SVM Perm", "KNN Perm"
    ]
    mat = corr_mat.values.astype(float)
    im = ax0.imshow(mat, cmap="magma", vmin=min(0.0, np.nanmin(mat)), vmax=1.0)
    for i in range(len(clean_labels)):
        for j in range(len(clean_labels)):
            val = mat[i, j]
            text_col = "#ffffff" if val < 0.65 else "#000000"
            ax0.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_col, fontsize=10, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman Rank Correlation (rho)", color=TEXT_COLOR, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    ax0.set_xticks(range(len(clean_labels)))
    ax0.set_yticks(range(len(clean_labels)))
    ax0.set_xticklabels(clean_labels, rotation=45, ha="right", fontsize=9)
    ax0.set_yticklabels(clean_labels, fontsize=9)
    ax0.set_title("A: Spearman Rank Correlation Across Model Metrics", pad=10)
    
    # Right: Top 10 Features Permutation Drop Comparison across RF, SVM, KNN
    top10 = df_comp.sort_values(by="rf_perm_mean", ascending=False).head(10).iloc[::-1]
    y_pos = np.arange(len(top10))
    h = 0.25
    
    ax1.barh(y_pos + h, top10["rf_perm_mean"], height=h, color=ACCENT_CYAN, alpha=0.85, label="Random Forest")
    ax1.barh(y_pos, top10["svm_perm_mean"], height=h, color=ACCENT_AMBER, alpha=0.85, label="Linear SVM")
    ax1.barh(y_pos - h, top10["knn_perm_mean"], height=h, color=ACCENT_GREEN, alpha=0.85, label="KNN (k=3)")
    
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top10["feature_name"], fontsize=9)
    ax1.set_xlabel("Held-Out Permutation Drop (Macro F1)")
    ax1.set_title("B: Top 10 Features Permutation Importance Across Classifiers", pad=10)
    ax1.grid(True, axis="x")
    ax1.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    ax1.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=9)
    
    fig.suptitle("TreadVision Phase 3.1: Cross-Model Feature Importance Comparison (RF vs Linear SVM vs KNN)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 6: LOCPO IMPORTANCE STABILITY ACROSS CAD PATTERNS
# ==============================================================================

def plot_locpo_importance_stability(
    locpo_dict: Dict[str, Any],
    output_path: Path = FIG_DIR / "fig06_locpo_importance_stability.png"
):
    """Plot feature importance consistency when evaluating unseen CAD master patterns."""
    set_plot_theme()
    df_locpo = locpo_dict["locpo_table"]
    patterns = locpo_dict["patterns"]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Top 12 features by overall LOCPO mean
    top12 = df_locpo.head(12).iloc[::-1]
    y_pos = np.arange(len(top12))
    
    pattern_colors = {
        "Primacy 4": ACCENT_CYAN,
        "PremiumContact 6": ACCENT_GREEN,
        "Turanza T005": ACCENT_AMBER,
        "EfficientGrip": ACCENT_ROSE
    }
    
    h = 0.18
    for idx, pat in enumerate(patterns):
        col_name = f"drop_{pat.replace(' ', '_')}"
        offset = (idx - 1.5) * h
        ax.barh(y_pos + offset, top12[col_name], height=h, color=pattern_colors[pat],
                alpha=0.85, label=f"Held-out: {pat}", edgecolor=TEXT_COLOR, linewidth=0.3)
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12["feature_name"], fontsize=9.5)
    ax.set_xlabel("Held-Out Permutation Macro F1 Score Drop (Unseen Pattern Evaluation)")
    ax.set_title("Leave-One-CAD-Pattern-Out (LOCPO) Feature Importance Across Master Geometries", pad=12)
    ax.grid(True, axis="x")
    ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 7: CLASS-SPECIFIC PAIRWISE FEATURE IMPORTANCE
# ==============================================================================

def plot_class_specific_importance(
    df_pairwise: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig07_class_specific_importance.png"
):
    """Plot pairwise feature sensitivity across Good vs Mod, Mod vs Worn, and Good vs Worn."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 3, figsize=(16, 8), sharey=True)
    
    # Select top 12 features driven by Moderate vs Worn boundary
    top12 = df_pairwise.head(12).iloc[::-1]
    y_pos = np.arange(len(top12))
    
    contrasts = [
        ("drop_good_vs_moderate", "A: Good vs Moderate (Wear Onset)", ACCENT_CYAN, axes[0]),
        ("drop_moderate_vs_worn", "B: Moderate vs Worn (Safety Limit)", ACCENT_AMBER, axes[1]),
        ("drop_good_vs_worn", "C: Good vs Worn (Extreme Boundary)", ACCENT_GREEN, axes[2])
    ]
    
    for col_name, title, color, ax in contrasts:
        ax.barh(y_pos, top12[col_name], color=color, alpha=0.85,
                edgecolor=TEXT_COLOR, linewidth=0.4)
        ax.set_title(title, pad=10, fontsize=10)
        ax.set_xlabel("Balanced Accuracy Drop")
        ax.grid(True, axis="x")
        ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
        
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top12["feature_name"], fontsize=9)
    
    fig.suptitle("TreadVision Phase 3.1: Class-Specific Pairwise Decision Boundary Importance", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
