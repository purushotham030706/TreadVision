"""
TreadVision: AI/ML Phase 3.2 SHAP Explainable AI Pipeline
Executes complete SHAP explainability analysis and generates all CSVs, JSON cases, and figures.
"""
import sys
import time
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from research.shap_explainability import (
    PHASE3_2_DIR,
    PHASE3_2_FIG_DIR,
    FEATURE_NAMES_31D,
    compute_global_shap_31d,
    compute_25d_vs_31d_shap_comparison,
    compute_class_specific_shap_analysis,
    extract_representative_predictions,
    compute_locpo_shap_stability,
    audit_correlated_feature_attribution
)
from research.plotting_phase3_2 import (
    plot_global_shap_importance,
    plot_shap_beeswarm,
    plot_class_specific_shap_drivers,
    plot_representative_waterfalls,
    plot_25d_vs_31d_shap_comparison,
    plot_cad_pattern_shap_stability,
    plot_feature_group_shap_contribution,
    plot_correlated_feature_attribution
)


def main():
    t0 = time.time()
    print("=" * 80)
    print("TREADVISION AI/ML PHASE 3.2: SHAP-BASED EXPLAINABLE AI")
    print("=" * 80)
    
    # 1. Global SHAP Analysis (31-D)
    print("\n[1/6] Computing Global TreeExplainer SHAP Attributions (31-D RF)...")
    global_res = compute_global_shap_31d()
    df_global = global_res["summary_table"]
    df_group = global_res["group_table"]
    df_global.to_csv(PHASE3_2_DIR / "shap_global_importance_31d.csv", index=False)
    df_group.to_csv(PHASE3_2_DIR / "shap_feature_group_importance.csv", index=False)
    print(f"      Top 3 Global SHAP: {list(df_global['feature_name'].head(3))}")
    print(f"      Max local accuracy/additivity error: {global_res['max_reconstruction_error']:.2e}")
    
    # 2. 25-D vs 31-D SHAP Comparison
    print("\n[2/6] Comparing 25-D Baseline vs 31-D Enhanced SHAP Feature Attribution...")
    comp_df = compute_25d_vs_31d_shap_comparison()
    comp_df.to_csv(PHASE3_2_DIR / "shap_25d_vs_31d_comparison.csv", index=False)
    print(f"      Top 3 25-D SHAP: {list(comp_df.sort_values(by='mean_abs_shap_25d', ascending=False)['feature_name'].head(3))}")
    
    # 3. Class-Specific SHAP Drivers
    print("\n[3/6] Computing Class-Specific Directional SHAP Attributions (Good, Moderate, Worn)...")
    class_results = compute_class_specific_shap_analysis()
    class_results["good"].to_csv(PHASE3_2_DIR / "shap_class_drivers_good.csv", index=False)
    class_results["moderate"].to_csv(PHASE3_2_DIR / "shap_class_drivers_moderate.csv", index=False)
    class_results["worn"].to_csv(PHASE3_2_DIR / "shap_class_drivers_worn.csv", index=False)
    print(f"      Top Worn driver: {class_results['worn']['feature_name'].iloc[0]} (mean |SHAP| = {class_results['worn']['mean_abs_shap'].iloc[0]:.4f})")
    
    # 4. Individual Representative Prediction Waterfalls
    print("\n[4/6] Extracting Representative Case Waterfalls (Correct Good, Mod, Worn, & Misclassified Mod)...")
    cases = extract_representative_predictions()
    import json
    with open(PHASE3_2_DIR / "shap_representative_waterfall_cases.json", "w") as f:
        json.dump(cases, f, indent=2)
    print(f"      Misclassified Moderate case on Turanza T005: {cases['misclassified_moderate']['image_id']} -> pred: {cases['misclassified_moderate']['predicted_label']}")
    
    # 5. CAD Pattern Generalization (LOCPO)
    print("\n[5/6] Computing Leave-One-CAD-Pattern-Out (LOCPO) SHAP Attribution Stability...")
    locpo_dict = compute_locpo_shap_stability()
    locpo_dict["locpo_shap_table"].to_csv(PHASE3_2_DIR / "shap_locpo_pattern_stability.csv", index=False)
    print(f"      Top 3 Stable Features across CAD Patterns: {list(locpo_dict['locpo_shap_table']['feature_name'].head(3))}")
    
    # 6. Correlated Feature Attribution Audit (Path-Dependent vs Interventional)
    print("\n[6/6] Auditing Collinear Feature Attribution (Path-Dependent vs Interventional)...")
    corr_audit = audit_correlated_feature_attribution()
    corr_audit["attribution_comparison_table"].to_csv(PHASE3_2_DIR / "shap_correlated_feature_attribution_audit.csv", index=False)
    print(f"      Rank correlation between Path-Dependent & Interventional: {corr_audit['spearman_rank_correlation']:.3f}")
    
    # Generate Visualizations
    print("\nGenerating publication figures (300 DPI, dark automotive theme)...")
    plot_global_shap_importance(df_global)
    print("  -> Saved fig01_global_shap_feature_importance.png")
    plot_shap_beeswarm(global_res["shap_values"], global_res["X_scaled"], FEATURE_NAMES_31D)
    print("  -> Saved fig02_shap_beeswarm_plot.png")
    plot_class_specific_shap_drivers(class_results)
    print("  -> Saved fig03_class_specific_shap_importance.png")
    plot_representative_waterfalls(cases)
    print("  -> Saved fig04_shap_waterfall_representative_predictions.png")
    plot_25d_vs_31d_shap_comparison(comp_df)
    print("  -> Saved fig05_25d_vs_31d_shap_comparison.png")
    plot_cad_pattern_shap_stability(locpo_dict)
    print("  -> Saved fig06_cad_pattern_shap_comparison.png")
    plot_feature_group_shap_contribution(df_group)
    print("  -> Saved fig07_feature_group_shap_contribution.png")
    plot_correlated_feature_attribution(corr_audit)
    print("  -> Saved fig08_correlated_feature_attribution_analysis.png")
    
    elapsed = time.time() - t0
    print(f"\nPhase 3.2 SHAP pipeline executed successfully in {elapsed:.1f}s.")
    print("=" * 80)


if __name__ == "__main__":
    main()
