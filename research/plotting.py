"""
TreadVision: Publication-Grade Visual Research Plotting Engine
Generates dark-themed, academic presentation figures for AI/ML dataset intelligence.
"""
from typing import Dict, Any, List, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

# Dark Automotive Color Palette
COLOR_BG = "#1A1B21"        # Canvas background
COLOR_PANEL = "#252836"     # Axes background
COLOR_GRID = "#383B4A"      # Gridlines
COLOR_TEXT = "#F2F2F4"      # Primary text
COLOR_SUBTEXT = "#A0A2B0"   # Secondary text
COLOR_CRIMSON = "#D8125B"   # Primary highlight
COLOR_TEAL = "#00C9A7"      # Secondary accent (Good / low wear)
COLOR_AMBER = "#FFB800"     # Warning (Moderate wear)
COLOR_PURPLE = "#845EC2"    # Purple accent
COLOR_BLUE = "#4D80E6"      # Blue accent

FIGURES_DIR = Path("reports/ai_ml/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _apply_dark_style(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = ""):
    """Apply consistent dark automotive formatting to an Axes."""
    ax.set_facecolor(COLOR_PANEL)
    ax.grid(True, linestyle="--", alpha=0.35, color=COLOR_GRID, zorder=0)
    for spine in ax.spines.values():
        spine.set_color(COLOR_GRID)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=COLOR_SUBTEXT, labelsize=9)
    if title:
        ax.set_title(title, color=COLOR_TEXT, fontsize=11, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=COLOR_SUBTEXT, fontsize=10, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, color=COLOR_SUBTEXT, fontsize=10, labelpad=6)


def plot_dataset_class_distributions(
    datasets_dict: Dict[str, pd.DataFrame],
    output_path: Path = FIGURES_DIR / "fig01_dataset_class_distributions.png"
):
    """Figure 1: Class and label distributions across all 4 datasets."""
    fig = plt.figure(figsize=(15, 10), facecolor=COLOR_BG)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)
    
    # 1. Synthetic Dataset
    ax1 = fig.add_subplot(gs[0, 0])
    synth_df = datasets_dict.get("Synthetic Dataset", pd.DataFrame())
    if not synth_df.empty:
        counts = synth_df["original_label"].value_counts().reindex(["good", "moderate", "worn"])
        bars = ax1.bar(
            ["Good", "Moderate", "Worn"],
            counts.values,
            color=[COLOR_TEAL, COLOR_AMBER, COLOR_CRIMSON],
            width=0.55,
            edgecolor=COLOR_TEXT,
            linewidth=0.8,
            zorder=3
        )
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.3, f"{int(h)}", ha="center", va="bottom", color=COLOR_TEXT, fontweight="bold", fontsize=10)
    _apply_dark_style(ax1, title="A. Synthetic Dataset (3-Class Depth Ground Truth)", xlabel="Wear Class", ylabel="Image Count")
    ax1.set_ylim(0, 16)

    # 2. TyreNet
    ax2 = fig.add_subplot(gs[0, 1])
    tyrenet_df = datasets_dict.get("TyreNet", pd.DataFrame())
    if not tyrenet_df.empty:
        t_counts = tyrenet_df["original_label"].value_counts()
        labels = [str(x).capitalize() for x in t_counts.index]
        bars2 = ax2.bar(
            labels,
            t_counts.values,
            color=[COLOR_CRIMSON, COLOR_TEAL],
            width=0.5,
            edgecolor=COLOR_TEXT,
            linewidth=0.8,
            zorder=3
        )
        for bar in bars2:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 15, f"{int(h)} ({h/len(tyrenet_df)*100:.1f}%)", ha="center", va="bottom", color=COLOR_TEXT, fontweight="bold", fontsize=9)
    _apply_dark_style(ax2, title="B. TyreNet (Binary Defect Dataset)", xlabel="Original Label", ylabel="Image Count")
    ax2.set_ylim(0, 1050)

    # 3. Defective and Good Tyres
    ax3 = fig.add_subplot(gs[1, 0])
    dg_df = datasets_dict.get("Digital Images of Defective and Good Condition Tyres", pd.DataFrame())
    if not dg_df.empty:
        dg_counts = dg_df["original_label"].value_counts()
        labels3 = [str(x).capitalize() for x in dg_counts.index]
        bars3 = ax3.bar(
            labels3,
            dg_counts.values,
            color=[COLOR_CRIMSON, COLOR_TEAL],
            width=0.5,
            edgecolor=COLOR_TEXT,
            linewidth=0.8,
            zorder=3
        )
        for bar in bars3:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 15, f"{int(h)} ({h/len(dg_df)*100:.1f}%)", ha="center", va="bottom", color=COLOR_TEXT, fontweight="bold", fontsize=9)
    _apply_dark_style(ax3, title="C. Defective & Good Tyres (Workshop Mobile Captures)", xlabel="Original Label", ylabel="Image Count")
    ax3.set_ylim(0, 1200)

    # 4. Annotated Tyre Image Dataset (Top Mileage brackets)
    ax4 = fig.add_subplot(gs[1, 1])
    ann_df = datasets_dict.get("Annotated Tyre Image Dataset", pd.DataFrame())
    if not ann_df.empty:
        # Sample representative mileage brackets
        sample_brackets = ["0 KM", "1000 KM", "10500 KM", "24500 KM", "43500 KM", "60500 KM", "80000 km", "113000 km"]
        ann_counts = [int((ann_df["original_label"] == b).sum()) for b in sample_brackets]
        short_labels = ["0k", "1k", "10.5k", "24.5k", "43.5k", "60.5k", "80k", "113k"]
        bars4 = ax4.bar(
            short_labels,
            ann_counts,
            color=COLOR_BLUE,
            width=0.6,
            edgecolor=COLOR_TEXT,
            linewidth=0.8,
            zorder=3
        )
        for bar in bars4:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2.0, h + 0.2, f"{int(h)}", ha="center", va="bottom", color=COLOR_TEXT, fontsize=9)
    _apply_dark_style(ax4, title="D. Annotated Tyre Dataset (Sample Odometer Mileage Buckets)", xlabel="Odometer Mileage Interval", ylabel="Image Count")
    ax4.set_ylim(0, 14)

    plt.suptitle("TreadVision Research: Dataset Inventory and Label Taxonomy", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=0.98)
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def plot_image_dimensions_and_aspect_ratios(
    manifest_df: pd.DataFrame,
    synth_records: List[Dict[str, Any]],
    output_path: Path = FIGURES_DIR / "fig02_image_dimensions_aspect_ratios.png"
):
    """Figure 2: Image dimensions and aspect ratio profiles across datasets."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=COLOR_BG)
    
    # Color map for datasets
    d_colors = {
        "Synthetic Dataset": COLOR_AMBER,
        "TyreNet": COLOR_CRIMSON,
        "Annotated Tyre Image Dataset": COLOR_TEAL,
        "Digital Images of Defective and Good Condition Tyres": COLOR_BLUE
    }
    
    # Panel A: Width vs Height Scatter
    for d_name, col in d_colors.items():
        if d_name == "Synthetic Dataset":
            # Synthetic are all 512x512
            ax1.scatter([512]*len(synth_records), [512]*len(synth_records), color=col, label=d_name, alpha=0.9, s=45, edgecolor="white", zorder=5)
        else:
            sub = manifest_df[manifest_df["dataset_name"] == d_name]
            # Downsample for clear scatter visualization if large
            if len(sub) > 400:
                sub = sub.sample(400, random_state=42)
            ax1.scatter(sub["image_width"], sub["image_height"], color=col, label=d_name, alpha=0.55, s=25, edgecolor="none", zorder=3)
            
    _apply_dark_style(ax1, title="A. Image Resolution Landscape (Width vs Height)", xlabel="Image Width (Pixels)", ylabel="Image Height (Pixels)")
    ax1.plot([0, 8000], [0, 8000], linestyle=":", color=COLOR_TEXT, alpha=0.4, label="1:1 Aspect Ratio (Square)")
    leg1 = ax1.legend(facecolor=COLOR_PANEL, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT, fontsize=8.5, loc="upper left")
    
    # Panel B: Aspect Ratio Boxplots
    ar_data = []
    labels = []
    # Synthetic
    ar_data.append([1.0] * len(synth_records))
    labels.append("Synthetic")
    
    for d_name, short_lbl in [
        ("TyreNet", "TyreNet"),
        ("Annotated Tyre Image Dataset", "Annotated\nTyre"),
        ("Digital Images of Defective and Good Condition Tyres", "Defective &\nGood")
    ]:
        sub = manifest_df[manifest_df["dataset_name"] == d_name]
        ars = (sub["image_width"] / sub["image_height"]).dropna().values
        ar_data.append(ars)
        labels.append(short_lbl)
        
    bp = ax2.boxplot(ar_data, tick_labels=labels, patch_artist=True, zorder=3)
    box_colors = [COLOR_AMBER, COLOR_CRIMSON, COLOR_TEAL, COLOR_BLUE]
    for patch, c in zip(bp['boxes'], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
        patch.set_edgecolor(COLOR_TEXT)
    for median in bp['medians']:
        median.set_color(COLOR_TEXT)
        median.set_linewidth(1.8)
    for whisker in bp['whiskers']:
        whisker.set_color(COLOR_SUBTEXT)
    for cap in bp['caps']:
        cap.set_color(COLOR_SUBTEXT)
        
    _apply_dark_style(ax2, title="B. Aspect Ratio Distributions (Width / Height)", xlabel="Dataset", ylabel="Aspect Ratio")
    ax2.axhline(1.0, color=COLOR_TEXT, linestyle=":", alpha=0.5, label="1.0 (Square)")
    ax2.axhline(0.5, color=COLOR_TEAL, linestyle="--", alpha=0.4, label="0.5 (2:1 Portrait)")
    ax2.legend(facecolor=COLOR_PANEL, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT, fontsize=8.5, loc="upper right")
    
    plt.suptitle("TreadVision Research: Dimensional Geometries and Framing Diversity", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=1.02)
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def plot_preprocessing_and_failure_summary(
    all_features_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "fig03_preprocessing_extraction_pipeline_summary.png"
):
    """Figure 3: Preprocessing & feature extraction success rates and execution times."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=COLOR_BG)
    
    # Panel A: Success Rates
    datasets = all_features_df["dataset_name"].unique()
    short_names = [d.replace("Digital Images of Defective and Good Condition Tyres", "Defective & Good").replace("Annotated Tyre Image Dataset", "Annotated Tyre") for d in datasets]
    success_rates = []
    counts_text = []
    
    for d in datasets:
        sub = all_features_df[all_features_df["dataset_name"] == d]
        rate = (sub["success"] == True).sum() / len(sub) * 100.0
        success_rates.append(rate)
        counts_text.append(f"{(sub['success']==True).sum()} / {len(sub)}")
        
    bars1 = ax1.bar(
        short_names,
        success_rates,
        color=[COLOR_AMBER, COLOR_TEAL, COLOR_CRIMSON, COLOR_BLUE][:len(datasets)],
        width=0.5,
        edgecolor=COLOR_TEXT,
        linewidth=0.8,
        zorder=3
    )
    for bar, txt in zip(bars1, counts_text):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h - 7, f"{h:.1f}%\n({txt})", ha="center", va="center", color=COLOR_TEXT, fontweight="bold", fontsize=9.5)
        
    _apply_dark_style(ax1, title="A. 31-D Feature Extraction Success Rate by Dataset", xlabel="Dataset", ylabel="Pipeline Success Rate (%)")
    ax1.set_ylim(0, 110)
    
    # Panel B: Execution Time Distributions
    exec_data = []
    for d in datasets:
        sub = all_features_df[(all_features_df["dataset_name"] == d) & (all_features_df["success"] == True)]
        exec_data.append(sub["execution_time_ms"].dropna().values)
        
    bp = ax2.boxplot(exec_data, tick_labels=short_names, patch_artist=True, zorder=3, showfliers=False)
    box_colors = [COLOR_AMBER, COLOR_TEAL, COLOR_CRIMSON, COLOR_BLUE][:len(datasets)]
    for patch, c in zip(bp['boxes'], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
        patch.set_edgecolor(COLOR_TEXT)
    for median in bp['medians']:
        median.set_color(COLOR_TEXT)
        median.set_linewidth(1.8)
    for whisker in bp['whiskers']:
        whisker.set_color(COLOR_SUBTEXT)
    for cap in bp['caps']:
        cap.set_color(COLOR_SUBTEXT)
        
    _apply_dark_style(ax2, title="B. Per-Image Pipeline Processing Latency", xlabel="Dataset", ylabel="Processing Time (Milliseconds)")
    
    plt.suptitle("TreadVision Research: Classical Computer Vision Pipeline Reliability", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=1.02)
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def plot_synthetic_vs_real_feature_distributions(
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "fig04_synthetic_vs_real_feature_distributions.png"
):
    """Figure 4: Comparative distribution plots between synthetic and real features."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), facecolor=COLOR_BG)
    axes = axes.flatten()
    
    key_features = [
        ("edge_total_density", "Total Edge Density"),
        ("edge_orient_std", "Edge Orientation Std"),
        ("texture_contrast", "GLCM Contrast"),
        ("texture_homogeneity", "GLCM Homogeneity"),
        ("texture_energy", "GLCM Energy"),
        ("groove_to_land_contrast", "Groove-to-Land Contrast"),
        ("groove_visibility_ratio", "Groove Visibility Ratio"),
        ("sipe_visibility_freq", "Sipe Visibility Frequency")
    ]
    
    s_valid = synthetic_df[synthetic_df["success"] == True]
    r_valid = real_df[real_df["success"] == True]
    
    for idx, (feat, label) in enumerate(key_features):
        ax = axes[idx]
        s_vals = s_valid[feat].dropna().values
        r_vals = r_valid[feat].dropna().values
        
        # Boxplot comparing synthetic vs real
        bp = ax.boxplot([s_vals, r_vals], tick_labels=["Synthetic", "Real"], patch_artist=True, showfliers=False, zorder=3)
        bp['boxes'][0].set_facecolor(COLOR_AMBER)
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][0].set_edgecolor(COLOR_TEXT)
        
        bp['boxes'][1].set_facecolor(COLOR_TEAL)
        bp['boxes'][1].set_alpha(0.7)
        bp['boxes'][1].set_edgecolor(COLOR_TEXT)
        
        for median in bp['medians']:
            median.set_color(COLOR_TEXT)
            median.set_linewidth(1.8)
        for whisker in bp['whiskers']:
            whisker.set_color(COLOR_SUBTEXT)
        for cap in bp['caps']:
            cap.set_color(COLOR_SUBTEXT)
            
        # Add jitter points for synthetic (small sample)
        x_jitter = np.random.normal(1.0, 0.04, size=len(s_vals))
        ax.scatter(x_jitter, s_vals, color=COLOR_TEXT, alpha=0.6, s=12, zorder=4)
        
        _apply_dark_style(ax, title=label, ylabel="Feature Value")
        
    plt.suptitle("TreadVision Research: Feature Representation Shift (Synthetic CAD vs Real Photography)", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def plot_feature_correlation_heatmaps(
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame,
    output_path: Path = FIGURES_DIR / "fig05_feature_correlation_heatmaps.png"
):
    """Figure 5: Side-by-side feature correlation matrices and difference matrix."""
    from app.image_processing.feature_fusion import FEATURE_NAMES
    
    s_valid = synthetic_df[synthetic_df["success"] == True][FEATURE_NAMES].dropna()
    r_valid = real_df[real_df["success"] == True][FEATURE_NAMES].dropna()
    
    # Subselect 12 representative features for legible correlation heatmap
    sub_feats = [
        "edge_total_density", "edge_vert_density", "edge_orient_std",
        "texture_contrast", "texture_homogeneity", "texture_energy",
        "shape_area_ratio", "shape_solidity",
        "groove_to_land_contrast", "groove_visibility_ratio", "sipe_visibility_freq", "local_groove_continuity"
    ]
    short_labels = [
        "Edge Density", "Vert Edge", "Orient Std",
        "Contrast", "Homogeneity", "Energy",
        "Area Ratio", "Solidity",
        "Grv Contrast", "Grv Visib", "Sipe Freq", "Grv Contin"
    ]
    
    corr_synth = s_valid[sub_feats].corr().values
    corr_real = r_valid[sub_feats].corr().values
    corr_diff = np.abs(corr_synth - corr_real)
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6.5), facecolor=COLOR_BG)
    
    # Colormap
    cmap_diverging = "coolwarm"
    cmap_diff = "inferno"
    
    # 1. Synthetic Correlation
    im1 = ax1.imshow(corr_synth, cmap=cmap_diverging, vmin=-1.0, vmax=1.0)
    ax1.set_xticks(range(len(short_labels)))
    ax1.set_xticklabels(short_labels, rotation=90, color=COLOR_SUBTEXT, fontsize=8)
    ax1.set_yticks(range(len(short_labels)))
    ax1.set_yticklabels(short_labels, color=COLOR_SUBTEXT, fontsize=8)
    _apply_dark_style(ax1, title="A. Synthetic Feature Correlations (N=36)")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # 2. Real-World Correlation
    im2 = ax2.imshow(corr_real, cmap=cmap_diverging, vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(len(short_labels)))
    ax2.set_xticklabels(short_labels, rotation=90, color=COLOR_SUBTEXT, fontsize=8)
    ax2.set_yticks(range(len(short_labels)))
    ax2.set_yticklabels(short_labels, color=COLOR_SUBTEXT, fontsize=8)
    _apply_dark_style(ax2, title=f"B. Real-World Correlations (N={len(r_valid):,})")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # 3. Absolute Difference Matrix
    im3 = ax3.imshow(corr_diff, cmap=cmap_diff, vmin=0.0, vmax=1.5)
    ax3.set_xticks(range(len(short_labels)))
    ax3.set_xticklabels(short_labels, rotation=90, color=COLOR_SUBTEXT, fontsize=8)
    ax3.set_yticks(range(len(short_labels)))
    ax3.set_yticklabels(short_labels, color=COLOR_SUBTEXT, fontsize=8)
    _apply_dark_style(ax3, title="C. Absolute Shift |R_synth - R_real|")
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    plt.suptitle("TreadVision Research: Inter-Feature Covariance Structure and Domain Shift", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def plot_mileage_vs_wear_features(
    mileage_analysis: Dict[str, Any],
    output_path: Path = FIGURES_DIR / "fig06_mileage_vs_wear_features.png"
):
    """Figure 6: Scatter plots & linear regression of odometer mileage vs wear features."""
    clean_df = mileage_analysis["clean_df"]
    corrs_df = mileage_analysis["correlations"].set_index("feature_name")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), facecolor=COLOR_BG)
    axes = axes.flatten()
    
    target_feats = [
        ("groove_visibility_ratio", "Groove Visibility Ratio"),
        ("groove_to_land_contrast", "Groove-to-Land Contrast"),
        ("sipe_visibility_freq", "Sipe Visibility Frequency"),
        ("local_groove_continuity", "Local Groove Continuity")
    ]
    
    for idx, (feat, label) in enumerate(target_feats):
        ax = axes[idx]
        x = clean_df["mileage_km"].values / 1000.0  # in thousands of km
        y = clean_df[feat].values
        
        # Scatter
        ax.scatter(x, y, color=COLOR_TEAL, alpha=0.5, s=28, edgecolor="none", zorder=3)
        
        # Regression trendline
        if feat in corrs_df.index:
            r2 = corrs_df.loc[feat, "r_squared"]
            p_val = corrs_df.loc[feat, "pearson_pvalue"]
            slope = corrs_df.loc[feat, "slope"] * 1000.0  # per 1000 km
            intercept = corrs_df.loc[feat, "intercept"]
            
            x_line = np.linspace(np.min(x), np.max(x), 100)
            y_line = slope * x_line / 1000.0 + intercept
            ax.plot(x_line, y_line, color=COLOR_CRIMSON, linewidth=2.0, label=f"Fit (R² = {r2:.3f}, p = {p_val:.2e})", zorder=4)
            
            stat_str = f"R² = {r2:.3f}\nPearson r = {corrs_df.loc[feat, 'pearson_r']:.3f}\nSpearman ρ = {corrs_df.loc[feat, 'spearman_rho']:.3f}"
            ax.text(0.95, 0.95, stat_str, transform=ax.transAxes, ha="right", va="top",
                    color=COLOR_TEXT, fontsize=9.5, bbox=dict(boxstyle="round,pad=0.5", facecolor=COLOR_PANEL, edgecolor=COLOR_GRID, alpha=0.85))
            
        _apply_dark_style(ax, title=f"{label} vs Cumulative Mileage", xlabel="Odometer Mileage (x1,000 km)", ylabel=label)
        ax.legend(facecolor=COLOR_PANEL, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT, fontsize=9, loc="lower left")
        
    plt.suptitle("TreadVision Research: Continuous Mileage Proxy Degradation Analysis", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")


def plot_binary_defect_distributions(
    defect_analysis: Dict[str, Any],
    output_path: Path = FIGURES_DIR / "fig07_binary_defect_feature_distributions.png"
):
    """Figure 7: Distribution comparisons of Good vs Defective within TyreNet and Defective/Good."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=COLOR_BG)
    
    # TyreNet top discriminating feature
    t_diffs = defect_analysis["tyrenet"]["feature_differences"]
    top_t_feat = t_diffs.iloc[0]["feature_name"]
    top_t_d = t_diffs.iloc[0]["cohens_d"]
    top_t_ks = t_diffs.iloc[0]["ks_statistic"]
    
    # Defective/Good top discriminating feature
    dg_diffs = defect_analysis["defective_good"]["feature_differences"]
    top_dg_feat = dg_diffs.iloc[0]["feature_name"]
    top_dg_d = dg_diffs.iloc[0]["cohens_d"]
    top_dg_ks = dg_diffs.iloc[0]["ks_statistic"]
    
    # We plot top 5 Cohen's d magnitudes for each dataset
    t_top5 = t_diffs.head(6)
    bars1 = ax1.barh(
        t_top5["feature_name"],
        t_top5["cohens_d"],
        color=[COLOR_CRIMSON if x > 0 else COLOR_TEAL for x in t_top5["cohens_d"]],
        edgecolor=COLOR_TEXT,
        linewidth=0.8,
        height=0.55,
        zorder=3
    )
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + (0.02 if w >= 0 else -0.02), bar.get_y() + bar.get_height()/2.0, f"{w:.2f}",
                 ha="left" if w >= 0 else "right", va="center", color=COLOR_TEXT, fontsize=8.5, fontweight="bold")
    _apply_dark_style(ax1, title="A. TyreNet: Top Feature Shifts (Defective vs Good)", xlabel="Cohen's d Effect Size (Positive = Higher in Defective)")
    
    dg_top5 = dg_diffs.head(6)
    bars2 = ax2.barh(
        dg_top5["feature_name"],
        dg_top5["cohens_d"],
        color=[COLOR_CRIMSON if x > 0 else COLOR_TEAL for x in dg_top5["cohens_d"]],
        edgecolor=COLOR_TEXT,
        linewidth=0.8,
        height=0.55,
        zorder=3
    )
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + (0.02 if w >= 0 else -0.02), bar.get_y() + bar.get_height()/2.0, f"{w:.2f}",
                 ha="left" if w >= 0 else "right", va="center", color=COLOR_TEXT, fontsize=8.5, fontweight="bold")
    _apply_dark_style(ax2, title="B. Defective & Good Tyres: Top Feature Shifts", xlabel="Cohen's d Effect Size (Positive = Higher in Defective)")
    
    plt.suptitle("TreadVision Research: Binary Structural Defect Feature Discrimination", color=COLOR_TEXT, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=COLOR_BG, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {output_path}")
