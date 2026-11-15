"""
TreadVision: AI/ML Phase 3.2 SHAP Explainability Visualization Engine

Generates high-contrast, publication-ready (300 DPI) dark automotive figures:
1. fig01_global_shap_feature_importance.png
2. fig02_shap_beeswarm_plot.png
3. fig03_class_specific_shap_importance.png
4. fig04_shap_waterfall_representative_predictions.png
5. fig05_25d_vs_31d_shap_comparison.png
6. fig06_cad_pattern_shap_comparison.png
7. fig07_feature_group_shap_contribution.png
8. fig08_correlated_feature_attribution_analysis.png
"""
from typing import Dict, Any, List
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from app.image_processing.feature_fusion import FEATURE_NAMES as FEATURE_NAMES_31D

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

FIG_DIR = Path("reports") / "ai_ml" / "phase3" / "phase3_2" / "figures"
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
# FIGURE 1: GLOBAL SHAP FEATURE IMPORTANCE (BAR PLOT)
# ==============================================================================

def plot_global_shap_importance(
    df_summary: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig01_global_shap_feature_importance.png"
):
    """Plot global mean absolute SHAP values across all 31 features."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(13, 9))
    
    top20 = df_summary.head(20).iloc[::-1]
    y_pos = np.arange(len(top20))
    colors = [GROUP_COLORS.get(g, ACCENT_CYAN) for g in top20["feature_group"]]
    
    bars = ax.barh(y_pos, top20["global_mean_abs_shap"], color=colors, alpha=0.88,
                   edgecolor=TEXT_COLOR, linewidth=0.5)
    
    # Add exact numerical labels
    for i, bar in enumerate(bars):
        val = top20["global_mean_abs_shap"].iloc[i]
        ax.text(val + 0.001, y_pos[i], f"{val:.4f}", va="center", fontsize=8.5, color=TEXT_COLOR)
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top20["feature_name"], fontsize=9.5)
    ax.set_xlabel("Global Mean Absolute SHAP Value (E[|SHAP|] on Class Probability Scale)")
    ax.set_title("Global SHAP Feature Importance: 31-D Random Forest Wear Classifier (Top 20 Features)", pad=12)
    ax.grid(True, axis="x")
    
    # Legend
    legend_patches = [
        plt.Rectangle((0,0),1,1, color=c, label=grp)
        for grp, c in GROUP_COLORS.items()
    ]
    ax.legend(handles=legend_patches, loc="lower right", frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 2: SHAP BEESWARM PLOT (DIRECTIONAL EFFECTS)
# ==============================================================================

def plot_shap_beeswarm(
    shap_vals: np.ndarray,
    X_s: np.ndarray,
    feature_names: List[str],
    output_path: Path = FIG_DIR / "fig02_shap_beeswarm_plot.png"
):
    """
    Generate high-contrast dark-themed beeswarm plot showing directional effects:
    Feature value (normalized 0 to 1, colored cyan to rose) vs SHAP impact on Worn class probability.
    """
    set_plot_theme()
    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharey=True)
    
    classes = ["Good", "Moderate", "Worn"]
    class_indices = [0, 1, 2]
    
    # Select top 12 features by global mean |SHAP|
    mean_abs_global = np.mean(np.mean(np.abs(shap_vals), axis=0), axis=1)
    top12_indices = np.argsort(mean_abs_global)[::-1][:12][::-1]  # ascending for plot
    y_pos = np.arange(len(top12_indices))
    
    # Normalize X_s to [0, 1] for coloring
    X_min = np.min(X_s, axis=0)
    X_max = np.max(X_s, axis=0)
    X_norm = (X_s - X_min) / (X_max - X_min + 1e-6)
    
    cmap = plt.cm.plasma
    
    for ax_idx, c_idx in enumerate(class_indices):
        ax = axes[ax_idx]
        c_shap = shap_vals[:, :, c_idx]
        
        for row_idx, f_idx in enumerate(top12_indices):
            f_vals = X_norm[:, f_idx]
            s_vals = c_shap[:, f_idx]
            
            # Add subtle jitter to y
            jitter = np.random.RandomState(42).normal(0, 0.08, size=len(s_vals))
            y_jitter = y_pos[row_idx] + jitter
            
            sc = ax.scatter(s_vals, y_jitter, c=f_vals, cmap=cmap, vmin=0, vmax=1,
                            s=28, alpha=0.85, edgecolors="none")
            
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feature_names[i] for i in top12_indices], fontsize=9.5)
        ax.set_xlabel(f"SHAP Value (Impact on P({classes[c_idx]}))")
        ax.set_title(f"Class: {classes[c_idx]}", pad=10)
        ax.grid(True, axis="x")
        ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
        
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.015, pad=0.03)
    cbar.set_label("Feature Value (Low: Dark Blue -> High: Bright Yellow)", color=TEXT_COLOR, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=MUTED_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED_TEXT)
    
    fig.suptitle("TreadVision Phase 3.2: SHAP Beeswarm Distribution Across Wear Classes", y=0.98)
    plt.tight_layout(rect=[0, 0, 0.94, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 3: CLASS-SPECIFIC SHAP DRIVERS (GOOD, MODERATE, WORN)
# ==============================================================================

def plot_class_specific_shap_drivers(
    class_results: Dict[str, pd.DataFrame],
    output_path: Path = FIG_DIR / "fig03_class_specific_shap_importance.png"
):
    """Plot top positive and negative driving features for Good, Moderate, and Worn."""
    set_plot_theme()
    fig, axes = plt.subplots(1, 3, figsize=(17, 8), sharey=False)
    
    classes = [("good", "Good Class Drivers", ACCENT_GREEN),
               ("moderate", "Moderate Class Drivers", ACCENT_CYAN),
               ("worn", "Worn Class Drivers", ACCENT_ROSE)]
    
    for ax_idx, (c_key, title, bar_color) in enumerate(classes):
        ax = axes[ax_idx]
        df_c = class_results[c_key].head(12).iloc[::-1]
        y_pos = np.arange(len(df_c))
        
        # Color positive vs negative signed impact
        bar_colors = [bar_color if val > 0 else MUTED_TEXT for val in df_c["mean_signed_shap"]]
        
        ax.barh(y_pos, df_c["mean_abs_shap"], color=bar_colors, alpha=0.85,
                edgecolor=TEXT_COLOR, linewidth=0.5)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_c["feature_name"], fontsize=9)
        ax.set_xlabel("Mean |SHAP| Value")
        ax.set_title(f"{title}", pad=10)
        ax.grid(True, axis="x")
        
    fig.suptitle("TreadVision Phase 3.2: Class-Specific SHAP Impact Magnitude", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 4: REPRESENTATIVE WATERFALL PREDICTION EXPLANATIONS
# ==============================================================================

def plot_representative_waterfalls(
    case_results: Dict[str, Any],
    output_path: Path = FIG_DIR / "fig04_shap_waterfall_representative_predictions.png"
):
    """
    Plot waterfall-style horizontal attribution bars for 4 representative instances:
    1. Correct Good
    2. Correct Moderate
    3. Correct Worn
    4. Misclassified Moderate (Turanza T005 view 1, true Moderate -> predicted Worn)
    """
    set_plot_theme()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes_flat = axes.flatten()
    
    case_keys = [
        ("correct_good", "Case A: Correct Good (synth_tyre_g03_view1)", axes_flat[0]),
        ("correct_moderate", "Case B: Correct Moderate (synth_tyre_m03_view2)", axes_flat[1]),
        ("correct_worn", "Case C: Correct Worn (synth_tyre_w03_view1)", axes_flat[2]),
        ("misclassified_moderate", "Case D: Misclassified Moderate -> Worn (synth_tyre_m03_view1)", axes_flat[3])
    ]
    
    for case_key, title, ax in case_keys:
        case = case_results[case_key]
        all_shap = np.array(case["all_shap_values"])
        
        # Select top 7 largest absolute SHAP features for this case
        top_indices = np.argsort(np.abs(all_shap))[::-1][:7][::-1]
        top_shap = all_shap[top_indices]
        top_names = [FEATURE_NAMES_31D[i] for i in top_indices]
        
        y_pos = np.arange(len(top_shap))
        colors = [ACCENT_GREEN if val > 0 else ACCENT_ROSE for val in top_shap]
        
        bars = ax.barh(y_pos, top_shap, color=colors, alpha=0.88, edgecolor=TEXT_COLOR, linewidth=0.5)
        
        for i, bar in enumerate(bars):
            val = top_shap[i]
            offset = 0.005 if val >= 0 else -0.02
            ax.text(val + offset, y_pos[i], f"{val:+.3f}", va="center", fontsize=8.5,
                    color=TEXT_COLOR, fontweight="bold")
            
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_names, fontsize=9)
        ax.set_xlabel(f"SHAP Attribution on P({case['target_explained_class']})")
        ax.axvline(0, color=MUTED_TEXT, linestyle=":", alpha=0.7)
        ax.grid(True, axis="x")
        
        base_str = f"Base E[f(x)]: {case['base_value_E_fx']:.2f} | Final P({case['target_explained_class']}): {case['model_output_fx']:.2f}"
        status_color = ACCENT_GREEN if case["is_correct"] else ACCENT_AMBER
        ax.set_title(f"{title}\n{base_str}", pad=8, fontsize=10, color=status_color)
        
    fig.suptitle("TreadVision Phase 3.2: SHAP Local Waterfall Feature Attributions (Representative Instances)", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 5: 25-D VS 31-D SHAP COMPARISON
# ==============================================================================

def plot_25d_vs_31d_shap_comparison(
    comp_df: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig05_25d_vs_31d_shap_comparison.png"
):
    """Plot grouped comparison of mean absolute SHAP between 25-D and 31-D models."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(13, 8))
    
    top18 = comp_df.head(18).iloc[::-1]
    y_pos = np.arange(len(top18))
    h = 0.38
    
    ax.barh(y_pos - h/2, top18["mean_abs_shap_25d"], height=h, color=ACCENT_CYAN,
            alpha=0.85, label="25-D Baseline Model", edgecolor=TEXT_COLOR, linewidth=0.4)
    ax.barh(y_pos + h/2, top18["mean_abs_shap_31d"], height=h, color=ACCENT_AMBER,
            alpha=0.85, label="31-D Enhanced Model (Wear Features Included)", edgecolor=TEXT_COLOR, linewidth=0.4)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top18["feature_name"], fontsize=9.5)
    ax.set_xlabel("Mean Absolute SHAP Value (Global Attribution)")
    ax.set_title("SHAP Feature Attribution: 25-D Baseline vs 31-D Enhanced Model", pad=12)
    ax.grid(True, axis="x")
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 6: CAD PATTERN-LEVEL SHAP STABILITY (LOCPO)
# ==============================================================================

def plot_cad_pattern_shap_stability(
    locpo_dict: Dict[str, Any],
    output_path: Path = FIG_DIR / "fig06_cad_pattern_shap_comparison.png"
):
    """Plot SHAP importance consistency across the 4 CAD patterns."""
    set_plot_theme()
    df_locpo = locpo_dict["locpo_shap_table"]
    patterns = locpo_dict["patterns"]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    top12 = df_locpo.head(12).iloc[::-1]
    y_pos = np.arange(len(top12))
    h = 0.18
    
    pattern_colors = {
        "Primacy 4": ACCENT_CYAN,
        "PremiumContact 6": ACCENT_GREEN,
        "Turanza T005": ACCENT_AMBER,
        "EfficientGrip": ACCENT_ROSE
    }
    
    for idx, pat in enumerate(patterns):
        col_name = f"mean_abs_{pat.replace(' ', '_')}"
        offset = (idx - 1.5) * h
        ax.barh(y_pos + offset, top12[col_name], height=h, color=pattern_colors[pat],
                alpha=0.85, label=f"Held-out: {pat}", edgecolor=TEXT_COLOR, linewidth=0.3)
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12["feature_name"], fontsize=9.5)
    ax.set_xlabel("Mean Absolute SHAP Value (Unseen CAD Pattern Evaluation)")
    ax.set_title("Leave-One-CAD-Pattern-Out (LOCPO) SHAP Attribution Stability Across Master Geometries", pad=12)
    ax.grid(True, axis="x")
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 7: FEATURE GROUP AGGREGATE SHAP CONTRIBUTION
# ==============================================================================

def plot_feature_group_shap_contribution(
    group_df: pd.DataFrame,
    output_path: Path = FIG_DIR / "fig07_feature_group_shap_contribution.png"
):
    """Plot aggregate group-level SHAP contributions broken down by Good, Moderate, and Worn."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(13, 7))
    
    df_sorted = group_df.sort_values(by="sum_mean_abs_shap", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))
    h = 0.25
    
    ax.barh(y_pos + h, df_sorted["sum_good"], height=h, color=ACCENT_GREEN, alpha=0.85, label="Good Class Attribution")
    ax.barh(y_pos, df_sorted["sum_moderate"], height=h, color=ACCENT_CYAN, alpha=0.85, label="Moderate Class Attribution")
    ax.barh(y_pos - h, df_sorted["sum_worn"], height=h, color=ACCENT_ROSE, alpha=0.85, label="Worn Class Attribution")
    
    # Add total annotation
    for i, row in df_sorted.iterrows():
        total_val = row["sum_mean_abs_shap"]
        ax.text(max(row["sum_good"], row["sum_moderate"], row["sum_worn"]) + 0.02, y_pos[i],
                f"Total: {total_val:.3f}", va="center", fontsize=9, color=ACCENT_AMBER, fontweight="bold")
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["feature_group"], fontsize=10)
    ax.set_xlabel("Aggregate Sum of Mean Absolute SHAP Values (Group Level)")
    ax.set_title("Feature-Group SHAP Contribution Across Tyre Wear Classes", pad=12)
    ax.grid(True, axis="x")
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 8: CORRELATED-FEATURE SHAP ATTRIBUTION ANALYSIS
# ==============================================================================

def plot_correlated_feature_attribution(
    corr_audit_dict: Dict[str, Any],
    output_path: Path = FIG_DIR / "fig08_correlated_feature_attribution_analysis.png"
):
    """Plot attribution shift between path-dependent and interventional explainers on GLCM features."""
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(12, 7))
    
    df_glcm = corr_audit_dict["glcm_subset"].sort_values(by="mean_abs_path_dependent", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_glcm))
    h = 0.35
    
    ax.barh(y_pos + h/2, df_glcm["mean_abs_path_dependent"], height=h, color=ACCENT_INDIGO,
            alpha=0.85, label="Tree Path-Dependent (Conditional Expectation E[f(x)|x_S])", edgecolor=TEXT_COLOR, linewidth=0.5)
    ax.barh(y_pos - h/2, df_glcm["mean_abs_interventional"], height=h, color=ACCENT_AMBER,
            alpha=0.85, label="Interventional (Independent Marginals p(x_j))", edgecolor=TEXT_COLOR, linewidth=0.5)
    
    # Annotate relative shift
    for i, row in df_glcm.iterrows():
        shift_str = f"Shift: {row['relative_shift_pct']:.1f}%"
        max_val = max(row["mean_abs_path_dependent"], row["mean_abs_interventional"])
        ax.text(max_val + 0.002, y_pos[i], shift_str, va="center", fontsize=8.5, color=TEXT_COLOR)
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_glcm["feature_name"], fontsize=10)
    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_title("Attribution Redistribution Across Correlated GLCM Features (Path-Dependent vs Interventional)", pad=12)
    ax.grid(True, axis="x")
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID_COLOR, loc="lower right", fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
