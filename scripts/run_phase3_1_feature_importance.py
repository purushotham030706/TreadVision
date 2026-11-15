"""
TreadVision: AI/ML Phase 3.1 Feature Importance & Model Interpretability Pipeline
Executes complete Phase 3.1 analysis and generates all CSVs and publication figures.
"""
import sys
import time
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from research.feature_importance import (
    PHASE3_DIR,
    PHASE3_FIG_DIR,
    compute_rf_impurity_importance,
    compute_heldout_permutation_importance,
    compute_grouped_permutation_importance,
    compute_cross_model_comparison,
    compute_locpo_importance_stability,
    compute_class_specific_importance,
    compute_canonical_real_world_importance
)
from research.plotting_phase3_1 import (
    plot_rf_25d_feature_importance,
    plot_rf_31d_feature_importance,
    plot_permutation_importance_comparison,
    plot_feature_group_contribution,
    plot_cross_model_comparison,
    plot_locpo_importance_stability,
    plot_class_specific_importance
)


def main():
    t0 = time.time()
    print("=" * 80)
    print("TREADVISION AI/ML PHASE 3.1: FEATURE IMPORTANCE & INTERPRETABILITY")
    print("=" * 80)
    
    # 1. Random Forest Impurity Importance (MDI)
    print("\n[1/7] Computing Random Forest Impurity Importance (25-D & 31-D)...")
    rf_mdi_results = compute_rf_impurity_importance()
    df_mdi_25 = rf_mdi_results["25-D Baseline"]["feature_importance"]
    df_mdi_31 = rf_mdi_results["31-D Enhanced"]["feature_importance"]
    df_mdi_25.to_csv(PHASE3_DIR / "rf_25d_impurity_importance.csv", index=False)
    df_mdi_31.to_csv(PHASE3_DIR / "rf_31d_impurity_importance.csv", index=False)
    rf_mdi_results["31-D Enhanced"]["group_importance"].to_csv(PHASE3_DIR / "rf_31d_group_impurity_summary.csv", index=False)
    print(f"      Top 3 MDI (31-D): {list(df_mdi_31['feature_name'].head(3))}")
    
    # 2. Held-Out Permutation Importance
    print("\n[2/7] Computing Held-Out Permutation Importance (StratifiedGroupKFold, 20 repeats)...")
    perm_results = compute_heldout_permutation_importance()
    df_perm_25 = perm_results["25-D Baseline"]["feature_importance"]
    df_perm_31 = perm_results["31-D Enhanced"]["feature_importance"]
    df_perm_25.to_csv(PHASE3_DIR / "rf_25d_permutation_importance.csv", index=False)
    df_perm_31.to_csv(PHASE3_DIR / "rf_31d_permutation_importance.csv", index=False)
    print(f"      Top 3 Permutation (31-D): {list(df_perm_31['feature_name'].head(3))}")
    
    # 3. Grouped Permutation Importance
    print("\n[3/7] Computing Feature-Group Joint Contribution & Redundancy...")
    df_grouped = compute_grouped_permutation_importance()
    df_grouped.to_csv(PHASE3_DIR / "feature_group_importance_summary.csv", index=False)
    print(f"      Grouped Ranks: {list(df_grouped['feature_group'])}")
    
    # 4. Cross-Model Comparison (RF vs Linear SVM vs KNN)
    print("\n[4/7] Computing Cross-Model Comparison & Spearman Rank Correlations...")
    cross_dict = compute_cross_model_comparison()
    df_comp = cross_dict["comparison_table"]
    df_corr = cross_dict["rank_correlation_matrix"]
    df_comp.to_csv(PHASE3_DIR / "cross_model_importance_comparison.csv", index=False)
    df_corr.to_csv(PHASE3_DIR / "cross_model_rank_correlation.csv")
    print(f"      RF Perm vs SVM Perm Spearman rho: {df_corr.loc['rf_perm_rank', 'svm_perm_rank']:.3f}")
    print(f"      RF Perm vs KNN Perm Spearman rho: {df_corr.loc['rf_perm_rank', 'knn_perm_rank']:.3f}")
    
    # 5. LOCPO Pattern-Level Stability
    print("\n[5/7] Computing Leave-One-CAD-Pattern-Out (LOCPO) Feature Importance Stability...")
    locpo_dict = compute_locpo_importance_stability()
    locpo_dict["locpo_table"].to_csv(PHASE3_DIR / "locpo_pattern_importance_stability.csv", index=False)
    print(f"      Top 3 LOCPO Stable: {list(locpo_dict['locpo_table']['feature_name'].head(3))}")
    
    # 6. Class-Specific Pairwise Contrasts
    print("\n[6/7] Computing Class-Specific Pairwise Importance (Good vs Mod, Mod vs Worn, Good vs Worn)...")
    pairwise_dict = compute_class_specific_importance()
    pairwise_dict["pairwise_table"].to_csv(PHASE3_DIR / "class_specific_pairwise_importance.csv", index=False)
    print("      Top 3 for Moderate vs Worn (Critical boundary):")
    top_mod_worn = pairwise_dict["pairwise_table"].sort_values(by="drop_moderate_vs_worn", ascending=False).head(3)
    for _, r in top_mod_worn.iterrows():
        print(f"        - {r['feature_name']}: drop = {r['drop_moderate_vs_worn']:.4f}")
        
    # 7. Real-World Canonical Dataset Validation
    print("\n[7/7] Computing Canonical Real-World Feature Importance (N = 1,828)...")
    real_results = compute_canonical_real_world_importance()
    real_results["25-D Baseline"].to_csv(PHASE3_DIR / "real_world_canonical_importance_25d.csv", index=False)
    real_results["31-D Enhanced"].to_csv(PHASE3_DIR / "real_world_canonical_importance_31d.csv", index=False)
    print(f"      Top 3 Real-World Perm (31-D): {list(real_results['31-D Enhanced']['feature_name'].head(3))}")
    
    # Generate Figures
    print("\nGenerating publication figures (300 DPI, dark automotive theme)...")
    plot_rf_25d_feature_importance(df_mdi_25, df_perm_25)
    print("  -> Saved fig01_rf_25d_feature_importance.png")
    plot_rf_31d_feature_importance(df_mdi_31, df_perm_31)
    print("  -> Saved fig02_rf_31d_feature_importance.png")
    plot_permutation_importance_comparison(df_perm_25, df_perm_31)
    print("  -> Saved fig03_permutation_importance_comparison.png")
    plot_feature_group_contribution(df_grouped)
    print("  -> Saved fig04_feature_group_contribution.png")
    plot_cross_model_comparison(cross_dict)
    print("  -> Saved fig05_cross_model_comparison.png")
    plot_locpo_importance_stability(locpo_dict)
    print("  -> Saved fig06_locpo_importance_stability.png")
    plot_class_specific_importance(pairwise_dict["pairwise_table"])
    print("  -> Saved fig07_class_specific_importance.png")
    
    elapsed = time.time() - t0
    print(f"\nPhase 3.1 analysis executed successfully in {elapsed:.1f}s.")
    print("=" * 80)


if __name__ == "__main__":
    main()
