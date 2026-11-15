"""
TreadVision: Phase 2 Model Benchmarking CLI Runner
Executes the full experimental evaluation pipeline and generates:
1. reports/ai_ml/phase2/benchmark_results.csv
2. reports/ai_ml/phase2/cross_validation_results.csv
3. reports/ai_ml/phase2/hyperparameter_results.csv
4. reports/ai_ml/phase2/real_world_binary_defect_results.csv
5. reports/ai_ml/phase2/real_world_mileage_results.csv
6. reports/ai_ml/phase2/figures/ (fig01 to fig06)
"""
import sys
import time
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure root repository is in Python path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.model_benchmarking import (
    run_synthetic_benchmarks,
    run_real_world_binary_defect_benchmark,
    run_real_world_mileage_regression,
    REPORTS_DIR
)
from research.plotting_phase2 import (
    plot_25d_vs_31d_comparison,
    plot_confusion_matrices,
    plot_per_class_f1,
    plot_real_world_binary_defect,
    plot_real_world_mileage_regression
)


def main():
    t_start = time.time()
    print("=" * 80)
    print("TREADVISION: PHASE 2 MODEL BENCHMARKING & EXPERIMENTAL EVALUATION")
    print("=" * 80)
    
    # 1. Controlled Synthetic Benchmarks (25-D vs 31-D across RF, SVM, KNN)
    print("\n[Step 1/3] Executing Nested Group Cross-Validation on Synthetic Dataset...")
    synth_benchmarks = run_synthetic_benchmarks()
    nested_res = synth_benchmarks["nested_results"]
    heldout_res = synth_benchmarks["heldout_results"]
    
    # Build benchmark_results.csv
    benchmark_rows = []
    for n_item in nested_res:
        m_name = n_item["model_name"]
        cfg = n_item["feature_config"]
        # Find matching heldout
        h_match = next((h for h in heldout_res if h["model_name"] == m_name and h["feature_config"] == cfg), None)
        
        row = {
            "model": m_name,
            "feature_config": cfg,
            "n_features": n_item["n_features"],
            "cv_accuracy_mean": n_item["cv_accuracy_mean"],
            "cv_accuracy_std": n_item["cv_accuracy_std"],
            "cv_accuracy_ci95_lower": n_item["cv_accuracy_ci_95"][0],
            "cv_accuracy_ci95_upper": n_item["cv_accuracy_ci_95"][1],
            "cv_balanced_acc_mean": n_item["cv_balanced_accuracy_mean"],
            "cv_balanced_acc_std": n_item["cv_balanced_accuracy_std"],
            "cv_f1_macro_mean": n_item["cv_f1_macro_mean"],
            "cv_f1_macro_std": n_item["cv_f1_macro_std"],
            "cv_f1_macro_ci95_lower": n_item["cv_f1_macro_ci_95"][0],
            "cv_f1_macro_ci95_upper": n_item["cv_f1_macro_ci_95"][1],
            "oof_accuracy": n_item["oof_accuracy"],
            "oof_wilson_ci95_lower": n_item["oof_wilson_ci_95"][0],
            "oof_wilson_ci95_upper": n_item["oof_wilson_ci_95"][1],
            "oof_balanced_accuracy": n_item["oof_balanced_accuracy"],
            "oof_f1_macro": n_item["oof_f1_macro"],
            "f1_good": n_item["per_class_f1"]["good"],
            "f1_moderate": n_item["per_class_f1"]["moderate"],
            "f1_worn": n_item["per_class_f1"]["worn"],
            "heldout_accuracy": h_match["heldout_accuracy"] if h_match else None,
            "heldout_f1_macro": h_match["heldout_f1_macro"] if h_match else None,
            "confusion_matrix": json.dumps(n_item["confusion_matrix"])
        }
        benchmark_rows.append(row)
        
    df_benchmark = pd.DataFrame(benchmark_rows)
    benchmark_csv_path = REPORTS_DIR / "benchmark_results.csv"
    df_benchmark.to_csv(benchmark_csv_path, index=False)
    print(f"Saved: {benchmark_csv_path}")
    
    # Save cross-validation fold details
    df_cv = pd.DataFrame(synth_benchmarks["cv_fold_rows"])
    cv_csv_path = REPORTS_DIR / "cross_validation_results.csv"
    df_cv.to_csv(cv_csv_path, index=False)
    print(f"Saved: {cv_csv_path}")
    
    # Save chosen hyperparameters
    df_hp = pd.DataFrame(synth_benchmarks["hyperparam_rows"])
    hp_csv_path = REPORTS_DIR / "hyperparameter_results.csv"
    df_hp.to_csv(hp_csv_path, index=False)
    print(f"Saved: {hp_csv_path}")
    
    # 2. Decoupled Real-World Evaluations
    print("\n[Step 2/3] Executing Decoupled Real-World Public Dataset Benchmarking...")
    
    # TyreNet Binary Defect
    print("  Evaluating TyreNet (25-D vs 31-D)...")
    tn_res_25 = run_real_world_binary_defect_benchmark("TyreNet", feature_config="25-D")
    tn_res_31 = run_real_world_binary_defect_benchmark("TyreNet", feature_config="31-D")
    
    # Defective & Good Tyres Binary Defect
    print("  Evaluating Defective & Good Tyres (25-D vs 31-D)...")
    dg_res_25 = run_real_world_binary_defect_benchmark("Digital Images of Defective and Good Condition Tyres", feature_config="25-D")
    dg_res_31 = run_real_world_binary_defect_benchmark("Digital Images of Defective and Good Condition Tyres", feature_config="31-D")
    
    df_defects = pd.DataFrame(tn_res_25 + tn_res_31 + dg_res_25 + dg_res_31)
    defects_csv_path = REPORTS_DIR / "real_world_binary_defect_results.csv"
    df_defects.to_csv(defects_csv_path, index=False)
    print(f"Saved: {defects_csv_path}")
    
    # Annotated Tyre Continuous Mileage Regression
    print("  Evaluating Annotated Tyre Mileage Regression (25-D vs 31-D)...")
    mileage_res_25 = run_real_world_mileage_regression(feature_config="25-D")
    mileage_res_31 = run_real_world_mileage_regression(feature_config="31-D")
    
    df_mileage = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ["y_true", "y_pred"]} for r in (mileage_res_25 + mileage_res_31)]
    )
    mileage_csv_path = REPORTS_DIR / "real_world_mileage_results.csv"
    df_mileage.to_csv(mileage_csv_path, index=False)
    print(f"Saved: {mileage_csv_path}")
    
    # 3. Publication Visualizations
    print("\n[Step 3/3] Generating Publication-Grade Visualizations...")
    plot_25d_vs_31d_comparison(nested_res)
    plot_confusion_matrices(nested_res)
    plot_per_class_f1(nested_res)
    plot_real_world_binary_defect(tn_res_25, tn_res_31, dg_res_25, dg_res_31)
    plot_real_world_mileage_regression(mileage_res_25, mileage_res_31)
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"PHASE 2 BENCHMARKING COMPLETE in {elapsed:.1f}s")
    print("=" * 80)
    
    print("\nSummary of Controlled Benchmark Results (Synthetic Dataset, N = 36):")
    print(df_benchmark[["model", "feature_config", "cv_accuracy_mean", "cv_balanced_acc_mean", "cv_f1_macro_mean", "heldout_accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
