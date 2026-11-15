"""
TreadVision: Phase 2.2 Final Consistency Audit CLI Runner
Executes the consistency audit and generates:
1. reports/ai_ml/phase2_audit_final/defective_good_reconciliation.json
2. reports/ai_ml/phase2_audit_final/near_duplicate_sensitivity_results.csv
3. reports/ai_ml/phase2_audit_final/corrected_mileage_regression_results.csv
4. reports/ai_ml/phase2_audit_final/corrected_mileage_fold_details.csv
5. reports/ai_ml/phase2_audit_final/group_level_paired_comparison.json
6. reports/ai_ml/phase2_audit_final/figures/ (fig01 to fig03)
"""
import sys
import time
import json
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.phase2_final_audit import (
    audit_defective_good_class_counts,
    run_near_duplicate_sensitivity_evaluation,
    run_corrected_mileage_regression,
    run_group_level_paired_comparison,
    AUDIT_FINAL_DIR
)
from research.plotting_phase2_final_audit import (
    plot_near_duplicate_sensitivity,
    plot_sample_vs_group_paired_comparison
)


def main():
    t_start = time.time()
    print("=" * 80)
    print("TREADVISION: PHASE 2.2 FINAL EXPERIMENTAL CONSISTENCY AUDIT")
    print("=" * 80)
    
    # Task 1: Class Count Reconciliation
    print("\n[Task 1/5] Reconciling Defective & Good Tyres Class Counts...")
    recon_data = audit_defective_good_class_counts()
    recon_path = AUDIT_FINAL_DIR / "defective_good_reconciliation.json"
    with open(recon_path, "w", encoding="utf-8") as f:
        json.dump(recon_data, f, indent=2)
    print(f"Saved: {recon_path}")
    print(f"Verified Disk/Manifest/Cache: Defective = {recon_data['manifest_counts']['defective']}, Good = {recon_data['manifest_counts']['good']} (Total: {recon_data['manifest_counts']['total']})")
    print(f"Canonical (post-dedup): Defective = {recon_data['canonical_counts']['defective']}, Good = {recon_data['canonical_counts']['good']} (Total: {recon_data['canonical_counts']['total']})")
    
    # Task 2: Near-Duplicate Sensitivity Evaluation
    print("\n[Task 2/5] Running Near-Duplicate Sensitivity Evaluation (Protocols A, B, C)...")
    sensitivity_res = run_near_duplicate_sensitivity_evaluation()
    df_sens = pd.DataFrame(sensitivity_res["results"])
    sens_path = AUDIT_FINAL_DIR / "near_duplicate_sensitivity_results.csv"
    df_sens.to_csv(sens_path, index=False)
    print(f"Saved: {sens_path}")
    
    # Task 3: Corrected Mileage Regression on Canonical N = 442
    print("\n[Task 3/5] Running Corrected Mileage Regression on Canonical Data (N = 442)...")
    mileage_res = run_corrected_mileage_regression()
    df_mileage_summary = pd.DataFrame(mileage_res["summary"])
    mileage_summary_path = AUDIT_FINAL_DIR / "corrected_mileage_regression_results.csv"
    df_mileage_summary.to_csv(mileage_summary_path, index=False)
    print(f"Saved: {mileage_summary_path}")
    
    df_mileage_folds = pd.DataFrame(mileage_res["fold_details"])
    mileage_folds_path = AUDIT_FINAL_DIR / "corrected_mileage_fold_details.csv"
    df_mileage_folds.to_csv(mileage_folds_path, index=False)
    print(f"Saved: {mileage_folds_path}")
    
    # Task 4: Group-Level Paired Comparison
    print("\n[Task 4/5] Computing Group-Level Paired Hypothesis Test (N = 12 entities)...")
    grp_stats = run_group_level_paired_comparison()
    grp_path = AUDIT_FINAL_DIR / "group_level_paired_comparison.json"
    with open(grp_path, "w", encoding="utf-8") as f:
        json.dump(grp_stats, f, indent=2)
    print(f"Saved: {grp_path}")
    print(f"Entity-level Binomial p-value: {grp_stats['exact_binomial_pvalue_group_level']:.4f} (Significant: {grp_stats['is_significant_group_level']})")
    
    # Visualizations
    print("\n[Task 5/5] Generating Publication-Grade Visualizations...")
    plot_near_duplicate_sensitivity(sensitivity_res["results"])
    plot_sample_vs_group_paired_comparison(grp_stats)
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"PHASE 2.2 FINAL CONSISTENCY AUDIT COMPLETE in {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
