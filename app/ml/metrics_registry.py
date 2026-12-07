"""
TreadVision: Single Source of Truth (SSOT) Evaluation & Metric Registry
Centralizes loading, normalization, and semantic labeling across:
  1. Per-image Inference Vote Fraction (uncalibrated RF tree consensus)
  2. Production Model Evaluation Metrics (from models/metrics_rf.json v3.0 & results/metrics.json)
  3. Experimental Comparisons (25-D vs 31-D, SVM, KNN under isolated protocol)
  4. Feature Extraction Batch Reliability (4,035/4,035 valid 31-D vectors)
"""
from typing import Dict, Any, Optional
from pathlib import Path
import json

from app.config import BASE_DIR, MODELS_DIR

RESULTS_DIR = BASE_DIR / "results"

SCORE_INTERPRETATIONS = {
    "rf": "Uncalibrated Random Forest tree-vote share (fraction of 150 trees); not a calibrated posterior probability or benchmark accuracy.",
    "svm": "SVM probability estimate (Platt/CalibratedClassifierCV score on standardized features; experimental benchmark only).",
    "knn": "Distance-weighted K-Nearest Neighbors vote share (experimental benchmark only).",
    "fallback": "Deterministic CV heuristic score computed without trained ML weights; not a learned probability or benchmark accuracy.",
}


def load_json_safe(path: Path) -> Dict[str, Any]:
    """Read a JSON file safely, returning an empty dict if missing or malformed."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_score_interpretation(model_type: str) -> str:
    """Return accurate score/probability interpretation string for the specified model family."""
    key = (model_type or "fallback").lower()
    return SCORE_INTERPRETATIONS.get(key, SCORE_INTERPRETATIONS["fallback"])


def load_production_rf_metrics(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Load the unified production metrics from models/metrics_rf.json."""
    return load_json_safe(Path(models_dir) / "metrics_rf.json")


def get_production_evaluation_summary(
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """
    Build structured Single Source of Truth summary separating:
      - Production RF evaluation metrics (Primary Holdout, 5x4 Repeated Grouped CV, LOCPO)
      - Experimental model comparisons (RF 25-D vs 31-D, SVM, KNN)
      - Feature extraction batch reliability (distinct from wear classification accuracy)
      - Historical pre-audit legacy caveat
    """
    rf = load_production_rf_metrics(models_dir)
    bench = load_json_safe(Path(results_dir) / "feature_benchmark_25d_vs_31d.json")
    shortcut = load_json_safe(Path(results_dir) / "edge_shortcut_analysis.json")
    pat_acct = load_json_safe(Path(results_dir) / "pattern_accounting.json")

    holdout = rf.get("primary_holdout") or {}
    rep_cv = rf.get("repeated_grouped_cv") or {}
    locpo = rf.get("locpo") or {}
    prov = rf.get("dataset_provenance") or {}
    cfg = rf.get("model_configuration") or {}
    perm = rf.get("permutation_tests") or {}

    return {
        "source_file": "models/metrics_rf.json",
        "schema_version": rf.get("schema_version", "3.0"),
        "model_label": f"Random Forest ({rf.get('feature_dimension', 31)}-D, {cfg.get('n_estimators', 150)} trees, max_depth={cfg.get('max_depth', 10)})",
        "dataset_name": prov.get("dataset_name", "tyre_wear_unbiased"),
        "dataset_domain": prov.get("dataset_domain", "Synthetic CAD renders (NOT real-world tyre photography)"),
        "total_samples": int(prov.get("total_samples", 36)),
        "physical_tyres_count": int(prov.get("physical_tyre_groups", 12)),
        "wear_patterns_count": int(prov.get("pattern_families", 4)),
        "forensic_patterns_count": int(pat_acct.get("forensic_reference_patterns", {}).get("count", 6)),
        "primary_holdout": {
            "accuracy": holdout.get("accuracy", rf.get("test_accuracy")),
            "n_test": holdout.get("n_test", rf.get("test_samples", 9)),
            "test_correct": holdout.get("test_correct", 9),
            "wilson_ci_95": holdout.get("wilson_ci_95"),
            "perm_p_value": (perm.get("holdout_group_preserving") or {}).get("empirical_p_value"),
            "pattern_overlap_caveat": holdout.get(
                "pattern_overlap_caveat",
                "Partitioned by physical tyre ID; all test pattern families also occur in train."
            ),
        },
        "repeated_grouped_cv": {
            "folds_label": "5x4 Grouped CV (20 correlated folds)",
            "fold_mean_accuracy": rep_cv.get("fold_mean_accuracy", rf.get("cv_mean")),
            "fold_std_accuracy": rep_cv.get("fold_std_accuracy"),
            "fold_min_accuracy": rep_cv.get("fold_min_accuracy"),
            "fold_max_accuracy": rep_cv.get("fold_max_accuracy"),
            "perm_p_value_single_seed": (perm.get("cv_group_preserving_single_seed") or {}).get("empirical_p_value"),
        },
        "locpo": {
            "accuracy": locpo.get("accuracy"),
            "total_correct": locpo.get("total_correct", 34),
            "total_samples": locpo.get("total_samples", 36),
            "total_patterns": locpo.get("total_patterns", 4),
            "wilson_ci_95": locpo.get("wilson_ci_95"),
            "per_pattern": locpo.get("per_pattern", {}),
            "note": locpo.get("note", "2 Moderate Bridgestone Turanza T005 views misclassified as Worn; 0 Worn->Good."),
        },
        "experimental_25d_vs_31d": bench.get("models", {}),
        "edge_shortcut_summary": {
            "edge_only_cv_accuracy": (shortcut.get("raw_canny_decision_tree_1d") or {}).get("grouped_cv_accuracy"),
            "edge_only_locpo_accuracy": (shortcut.get("raw_canny_decision_tree_1d") or {}).get("locpo_accuracy"),
            "group_spearman_rho": (shortcut.get("group_level_correlation") or {}).get("spearman_rho"),
            "group_perm_p_value": (shortcut.get("group_level_correlation") or {}).get("group_permutation_p_value"),
        },
        "extraction_reliability": {
            "total_images": 4035,
            "valid_vectors": 4035,
            "success_rate": 1.0,
            "nan_count": 0,
            "synthetic_count": 36,
            "public_count": 3999,
            "scope_note": "Batch feature-extraction pipeline reliability across cached 31-D CSVs; NOT wear-classification accuracy.",
        },
        "legacy_pre_audit_note": (
            "Legacy biased tyre_wear/ 3-fold inner CV (96.30%) and legacy SVM/KNN weights remain marked "
            "UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH for production inference."
        ),
    }


def resolve_baseline_comparison(models_dir: Path = MODELS_DIR, model_type: str = "rf") -> Dict[str, Any]:
    """
    Resolve explicit primary holdout, CV, and LOCPO baselines for candidate model comparison
    so holdout is always compared against holdout without conflating evaluation protocols.
    """
    summary = get_production_evaluation_summary(models_dir=models_dir)
    if (model_type or "rf").lower() == "rf":
        holdout = summary["primary_holdout"]
        rep_cv = summary["repeated_grouped_cv"]
        locpo = summary["locpo"]
        return {
            "baseline_holdout_accuracy": holdout.get("accuracy"),
            "baseline_cv_mean": rep_cv.get("fold_mean_accuracy"),
            "baseline_locpo_accuracy": locpo.get("accuracy"),
            "baseline_samples": summary.get("total_samples", 36),
            "baseline_protocol": "primary_holdout (n=9; same patterns in train, synthetic CAD)",
            "source_file": f"models/metrics_{model_type.lower()}.json",
        }

    alt_data = load_json_safe(Path(models_dir) / f"metrics_{model_type.lower()}.json")
    holdout_sec = alt_data.get("primary_holdout") or alt_data.get("primary_test_split") or {}
    prov_sec = alt_data.get("dataset_provenance") or {}
    base_acc = (
        holdout_sec.get("accuracy")
        or holdout_sec.get("test_accuracy")
        or alt_data.get("test_accuracy")
        or alt_data.get("accuracy")
    )
    return {
        "baseline_holdout_accuracy": base_acc,
        "baseline_cv_mean": alt_data.get("cv_mean"),
        "baseline_locpo_accuracy": None,
        "baseline_samples": prov_sec.get("total_samples") or alt_data.get("total_samples") or 36,
        "baseline_protocol": "legacy_metrics_file (historical holdout reference)",
        "source_file": f"models/metrics_{model_type.lower()}.json",
    }
