"""
TreadVision: Phase 2.1 Audit CLI Runner
Executes the independent evaluation audit and generates:
1. reports/ai_ml/phase2_audit/locpo_benchmark_results.csv
2. reports/ai_ml/phase2_audit/locpo_fold_details.csv
3. reports/ai_ml/phase2_audit/deduplication_manifest.csv
4. reports/ai_ml/phase2_audit/canonical_public_manifest.csv
5. reports/ai_ml/phase2_audit/corrected_defect_benchmark_results.csv
6. reports/ai_ml/phase2_audit/paired_statistical_test_results.json
7. reports/ai_ml/phase2_audit/figures/ (fig01 to fig04)
"""
import sys
import time
import json
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.phase2_audit import (
    run_leave_one_cad_pattern_out,
    audit_and_build_deduplication_manifest,
    run_corrected_defect_benchmarking,
    run_paired_inferential_tests,
    AUDIT_DIR
)
from research.plotting_phase2_audit import (
    plot_leave_one_cad_pattern_out,
    plot_deduplicated_defect_benchmark,
    plot_statistical_significance_audit,
    plot_mileage_target_nature_and_residuals
)


def main():
    t_start = time.time()
    print("=" * 80)
    print("TREADVISION: PHASE 2.1 INDEPENDENT EVALUATION AUDIT & CORRECTION")
    print("=" * 80)
    
    # Task 1: Leave-One-CAD-Pattern-Out (LOCPO)
    print("\n[Task 1/5] Executing Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation...")
    locpo_res = run_leave_one_cad_pattern_out()
    
    df_locpo_summary = pd.DataFrame(locpo_res["summary"])
    locpo_summary_path = AUDIT_DIR / "locpo_benchmark_results.csv"
    df_locpo_summary.to_csv(locpo_summary_path, index=False)
    print(f"Saved: {locpo_summary_path}")
    
    df_locpo_folds = pd.DataFrame(locpo_res["fold_details"])
    locpo_folds_path = AUDIT_DIR / "locpo_fold_details.csv"
    df_locpo_folds.to_csv(locpo_folds_path, index=False)
    print(f"Saved: {locpo_folds_path}")
    
    # Task 2: Deduplication Manifest
    print("\n[Task 2/5] Auditing Public Datasets for Cryptographic & Perceptual Duplication...")
    canonical_df, duplicates_df = audit_and_build_deduplication_manifest()
    print(f"Audit completed: {len(duplicates_df)} duplicates isolated, {len(canonical_df)} canonical images preserved.")
    
    # Task 4: Corrected Defect Detection on Deduplicated Corpora
    print("\n[Task 3/5] Re-running Defect Benchmarking on Canonical Deduplicated Public Data...")
    corrected_defects = run_corrected_defect_benchmarking(canonical_df)
    
    df_corr_defects = pd.DataFrame(corrected_defects)
    corr_defects_path = AUDIT_DIR / "corrected_defect_benchmark_results.csv"
    df_corr_defects.to_csv(corr_defects_path, index=False)
    print(f"Saved: {corr_defects_path}")
    
    # Task 5: Inferential Statistical Tests
    print("\n[Task 4/5] Executing Exact Paired McNemar / Binomial Statistical Tests...")
    paired_stats = run_paired_inferential_tests()
    stats_json_path = AUDIT_DIR / "paired_statistical_test_results.json"
    with open(stats_json_path, "w", encoding="utf-8") as f:
        json.dump(paired_stats, f, indent=2)
    print(f"Saved: {stats_json_path}")
    print(f"KNN Paired Binomial Test p-value: {paired_stats['mcnemar_exact_binomial_pvalue']:.4f} (Significant: {paired_stats['is_statistically_significant_alpha_005']})")
    
    # Visualizations
    print("\n[Task 5/5] Generating Publication-Grade Audit Visualizations...")
    plot_leave_one_cad_pattern_out(locpo_res)
    
    uncorrected_defects_path = Path("reports") / "ai_ml" / "phase2" / "real_world_binary_defect_results.csv"
    plot_deduplicated_defect_benchmark(uncorrected_defects_path, corrected_defects)
    plot_statistical_significance_audit(paired_stats)
    plot_mileage_target_nature_and_residuals()
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"PHASE 2.1 AUDIT & CORRECTION COMPLETE in {elapsed:.1f}s")
    print("=" * 80)
    
    print("\nSummary of Leave-One-CAD-Pattern-Out (LOCPO) Benchmark:")
    print(df_locpo_summary[["model", "feature_config", "mean_accuracy", "std_accuracy", "macro_f1", "f1_good", "f1_moderate", "f1_worn"]].to_string(index=False))
    
    print("\nSummary of Corrected Defect Benchmark (Deduplicated Canonical):")
    print(df_corr_defects[["dataset_name", "feature_config", "model", "canonical_samples", "accuracy_mean", "f1_macro_mean", "roc_auc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
