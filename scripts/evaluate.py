"""
TreadVision: Comprehensive Scientific Evaluation & Experimental Benchmark Suite
Phase 2 Corrections Applied:
  1. Group-preserving Monte Carlo permutation testing (permuting at physical-tyre
     level with all 3 views bound together and exact class counts preserved,
     repeating the entire StandardScaler + classifier training pipeline per draw).
  2. Statistically sound repeated grouped CV reporting (fold mean, std, min, max)
     without invalid pooled pseudo-replicate Wilson CIs on N=180.
  3. Separate LOCPO evaluation with Wilson 95% CIs (acknowledging 4 synthetic CAD
     patterns vs 6 forensic reference patterns).
  4. Identical head-to-head 25-D vs 31-D and RF/SVM/KNN benchmarks exported to
     results/ and isolated strictly inside models/experimental/.

NEVER writes to production models/ or data/database/treadvision.db.
"""
import sys
from pathlib import Path
import json
import argparse
import math
import glob
from typing import Dict, Any, Tuple, List
import numpy as np
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut

from app.config import (
    BASE_DIR,
    WEAR_DATA_UNBIASED_DIR,
    REFERENCE_PATTERNS_DIR,
    FORENSIC_IMPRESSIONS_DIR,
    MODELS_DIR,
    WEAR_CLASSES
)
from app.image_processing.feature_fusion import FEATURE_NAMES
from app.image_processing.wear_features import WEAR_FEATURE_NAMES
from app.ml.dataset import WearDataset
from app.ml.models import get_model


EXPERIMENTAL_MODELS_DIR = MODELS_DIR / "experimental"


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Compute Wilson score confidence interval for a binomial proportion.
    Valid only for independent trials; do not pool repeated CV predictions.
    """
    if total == 0:
        return 0.0, 0.0

    p_hat = float(successes) / float(total)
    z = 1.95996398454 if abs(confidence - 0.95) < 1e-4 else 1.64485362695
    z2 = z * z
    n = float(total)

    denominator = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denominator
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))) / denominator

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return round(lower, 4), round(upper, 4)


def extract_pattern_groups(records: List[Dict[str, Any]]) -> np.ndarray:
    """Extract tyre pattern name for each wear record based on physical tyre suffix."""
    patterns = []
    pattern_map = {
        "01": "michelin_primacy_4",
        "02": "continental_premiumcontact_6",
        "03": "bridgestone_turanza_t005",
        "04": "goodyear_efficientgrip_2"
    }
    for r in records:
        tyre_id = str(r.get("tyre_id", ""))
        parts = tyre_id.split("_")
        suffix = parts[-1][-2:] if len(parts) >= 2 and len(parts[-1]) >= 2 else "01"
        patterns.append(pattern_map.get(suffix, f"pattern_{suffix}"))
    return np.array(patterns)


def permute_labels_by_group(
    y: np.ndarray,
    groups: np.ndarray,
    rng: np.random.RandomState
) -> np.ndarray:
    """
    Permute wear labels strictly at the physical-tyre group level:
      - Keeps all views belonging to the same physical tyre assigned the exact same label.
      - Preserves overall class counts and group-label homogeneity.
    """
    unique_groups = np.unique(groups)
    group_labels = []
    for g in unique_groups:
        mask = groups == g
        vals = np.unique(y[mask])
        if len(vals) != 1:
            raise ValueError(f"Group '{g}' has inconsistent labels {vals}; cannot perform group-preserving permutation.")
        group_labels.append(vals[0])

    permuted_group_labels = rng.permutation(np.array(group_labels))
    label_lookup = dict(zip(unique_groups, permuted_group_labels))
    return np.array([label_lookup[g] for g in groups], dtype=y.dtype)


def run_group_preserving_permutation_test_holdout(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    groups_train: np.ndarray,
    actual_accuracy: float,
    model_type: str = "rf",
    n_permutations: int = 500,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Group-preserving Monte Carlo permutation test on the primary holdout split.
    Permutes labels at the training physical-tyre level (9 tyres, keeping all 3 views
    per tyre together and preserving 3/3/3 class counts), and repeats the FULL
    StandardScaler + model training pipeline on raw features for each permutation.
    """
    rng = np.random.RandomState(seed)
    perm_accuracies = []

    for _ in range(n_permutations):
        y_train_perm = permute_labels_by_group(y_train, groups_train, rng)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train_raw)
        X_te_s = scaler.transform(X_test_raw)

        model = get_model(model_type)
        model.fit(X_tr_s, y_train_perm)
        y_pred = model.predict(X_te_s)
        perm_accuracies.append(float(accuracy_score(y_test, y_pred)))

    perm_array = np.array(perm_accuracies)
    p_value = float(np.sum(perm_array >= actual_accuracy) + 1) / float(n_permutations + 1)

    return {
        "test_type": "group_preserving_holdout_permutation",
        "model_type": model_type,
        "n_permutations": n_permutations,
        "n_train_tyre_groups": int(len(np.unique(groups_train))),
        "group_structure_preserved": True,
        "full_pipeline_repeated_per_permutation": True,
        "observed_accuracy": round(float(actual_accuracy), 4),
        "empirical_p_value": round(p_value, 4),
        "permuted_mean_accuracy": round(float(np.mean(perm_array)), 4),
        "permuted_std_accuracy": round(float(np.std(perm_array)), 4),
        "permuted_max_accuracy": round(float(np.max(perm_array)), 4),
        "statistically_significant_alpha_0_05": bool(p_value < 0.05),
        "null_hypothesis": (
            "Feature representations carry no predictive association with tyre wear labels "
            "beyond chance under physical-tyre group assignment on this synthetic holdout split."
        ),
        "limitations": (
            "Tests rejection of random group-label assignment on fixed synthetic test targets (n=9); "
            "cannot distinguish physical rubber degradation from synthetic geometric proxies (e.g. sipe removal) "
            "and does not establish real-world external generalisation."
        )
    }


def run_group_preserving_permutation_test_cv(
    X_raw: np.ndarray,
    y: np.ndarray,
    groups_tyre: np.ndarray,
    actual_cv_mean: float,
    model_type: str = "rf",
    n_permutations: int = 100,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Group-preserving Monte Carlo permutation test across full 4-fold StratifiedGroupKFold CV.
    Permutes labels across all 12 physical tyre groups (preserving 4/4/4 tyre class counts
    and keeping all 3 views per tyre together), and repeats all 4 folds (in-fold scaling
    + classifier training) per permutation.
    """
    rng = np.random.RandomState(seed)
    perm_cv_means = []

    for _ in range(n_permutations):
        y_perm = permute_labels_by_group(y, groups_tyre, rng)
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        fold_accs = []
        for tr_idx, val_idx in sgkf.split(X_raw, y_perm, groups=groups_tyre):
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_raw[tr_idx])
            X_va_s = scaler.transform(X_raw[val_idx])

            clf = get_model(model_type)
            clf.fit(X_tr_s, y_perm[tr_idx])
            y_pred = clf.predict(X_va_s)
            fold_accs.append(float(accuracy_score(y_perm[val_idx], y_pred)))
        perm_cv_means.append(float(np.mean(fold_accs)))

    perm_array = np.array(perm_cv_means)
    p_value = float(np.sum(perm_array >= actual_cv_mean) + 1) / float(n_permutations + 1)

    return {
        "test_type": "group_preserving_grouped_cv_permutation",
        "model_type": model_type,
        "n_permutations": n_permutations,
        "n_tyre_groups": int(len(np.unique(groups_tyre))),
        "group_structure_preserved": True,
        "full_pipeline_repeated_per_permutation": True,
        "observed_cv_mean_accuracy": round(float(actual_cv_mean), 4),
        "empirical_p_value": round(p_value, 4),
        "permuted_mean_cv_accuracy": round(float(np.mean(perm_array)), 4),
        "permuted_std_cv_accuracy": round(float(np.std(perm_array)), 4),
        "permuted_max_cv_accuracy": round(float(np.max(perm_array)), 4),
        "statistically_significant_alpha_0_05": bool(p_value < 0.05),
        "null_hypothesis": (
            "Under exchangeable assignment of wear labels across the 12 physical tyre groups, "
            "the 4-fold StratifiedGroupKFold pipeline performs no better than chance."
        ),
        "limitations": (
            "Confirms statistical signal within the 36-image synthetic CAD cohort only; "
            "cannot separate causal tread depth physics from procedural geometry cues or "
            "validate real-world photographic generalisation."
        )
    }


def run_repeated_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: str = "rf",
    seeds: List[int] = [42, 101, 2024, 777, 999]
) -> Dict[str, Any]:
    """
    Repeated StratifiedGroupKFold across multiple random seeds.
    Reports fold-level distribution (mean, std, min, max) WITHOUT pooling
    repeated evaluations into an invalid binomial confidence interval.
    """
    fold_accuracies = []
    per_repeat_means = []

    for s in seeds:
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=s)
        repeat_accs = []
        for train_idx, val_idx in sgkf.split(X, y, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_idx])
            X_va = scaler.transform(X[val_idx])

            clf = get_model(model_type)
            clf.fit(X_tr, y[train_idx])
            y_pred = clf.predict(X_va)

            fold_acc = float(accuracy_score(y[val_idx], y_pred))
            fold_accuracies.append(fold_acc)
            repeat_accs.append(fold_acc)
        per_repeat_means.append(round(float(np.mean(repeat_accs)), 4))

    return {
        "repeats": len(seeds),
        "n_splits_per_repeat": 4,
        "total_folds": len(fold_accuracies),
        "unique_images_count": int(len(X)),
        "fold_mean_accuracy": round(float(np.mean(fold_accuracies)), 4),
        "fold_std_accuracy": round(float(np.std(fold_accuracies)), 4),
        "fold_min_accuracy": round(float(np.min(fold_accuracies)), 4),
        "fold_max_accuracy": round(float(np.max(fold_accuracies)), 4),
        "per_repeat_mean_accuracies": per_repeat_means,
        "statistical_note": (
            "All 20 folds re-partition the same 36 synthetic CAD images (12 physical tyres); "
            "repeated folds are correlated pseudo-replicates, not independent external samples. "
            "No pooled binomial Wilson CI is computed across the 180 predictions."
        )
    }


def run_locpo_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    pattern_groups: np.ndarray,
    model_type: str = "rf"
) -> Dict[str, Any]:
    """
    Strict Leave-One-Pattern-Out (LOCPO) Cross-Validation.
    Holds out all 9 images of one synthetic CAD tread pattern in each fold.
    """
    unique_patterns = np.unique(pattern_groups)
    logo = LeaveOneGroupOut()

    pattern_results = {}
    total_correct = 0
    total_evaluated = 0

    for train_idx, val_idx in logo.split(X, y, groups=pattern_groups):
        held_out_pattern = str(pattern_groups[val_idx[0]])

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_va = scaler.transform(X[val_idx])

        clf = get_model(model_type)
        clf.fit(X_tr, y[train_idx])
        y_pred = clf.predict(X_va)

        correct = int(np.sum(y_pred == y[val_idx]))
        n_val = len(val_idx)
        acc = float(correct) / float(n_val)
        ci_l, ci_u = wilson_score_interval(correct, n_val)

        total_correct += correct
        total_evaluated += n_val

        pattern_results[held_out_pattern] = {
            "n_samples": n_val,
            "correct": correct,
            "accuracy": round(acc, 4),
            "wilson_ci_95": [ci_l, ci_u]
        }

    overall_acc = float(total_correct) / float(total_evaluated)
    ci_low, ci_high = wilson_score_interval(total_correct, total_evaluated)

    return {
        "total_patterns": int(len(unique_patterns)),
        "total_samples": int(total_evaluated),
        "total_correct": int(total_correct),
        "locpo_accuracy": round(overall_acc, 4),
        "locpo_wilson_ci_95": [ci_low, ci_high],
        "per_pattern_breakdown": pattern_results,
        "effective_sample_note": (
            "Evaluates 36 synthetic views across 4 patterns (3 views per physical tyre); "
            "within-tyre views are correlated and k=4 patterns limits external scope."
        )
    }


def compute_pattern_accounting(
    wear_data_dir: Path,
    pattern_groups: np.ndarray
) -> Dict[str, Any]:
    """
    Verify on-disk pattern accounting distinguishing:
      - 6 forensic reference patterns (data/raw/forensic/reference_patterns/)
      - 4 wear-classification CAD patterns (data/raw/tyre_wear_unbiased/)
    """
    ref_files = sorted([p.name for p in REFERENCE_PATTERNS_DIR.glob("*.jpg")]) if REFERENCE_PATTERNS_DIR.exists() else []
    impr_files = sorted([p.name for p in FORENSIC_IMPRESSIONS_DIR.glob("*.jpg")]) if FORENSIC_IMPRESSIONS_DIR.exists() else []
    wear_patterns = sorted(list(set(str(p) for p in pattern_groups)))
    wear_counts = {pat: int(np.sum(pattern_groups == pat)) for pat in wear_patterns}

    omitted = [
        fn.replace(".jpg", "")
        for fn in ref_files
        if not any(fn.startswith(wp.split("_")[0]) for wp in wear_patterns)
    ]

    return {
        "forensic_reference_patterns": {
            "directory": str(REFERENCE_PATTERNS_DIR),
            "count": len(ref_files),
            "files": ref_files,
            "impressions_count": len(impr_files),
            "purpose": "Forensic similarity matching reference library and demo impressions only."
        },
        "wear_classification_patterns": {
            "directory": str(wear_data_dir),
            "count": len(wear_patterns),
            "patterns": wear_patterns,
            "samples_per_pattern": wear_counts,
            "total_images": int(len(pattern_groups)),
            "omitted_from_wear_dataset": omitted,
            "explanation": (
                "generate_demo_assets.py renders 6 forensic reference patterns into data/raw/forensic/reference_patterns/, "
                "but the wear-dataset loop iterates i in range(1, 5) over the first 4 patterns only "
                "(Primacy 4, PremiumContact 6, Turanza T005, EfficientGrip 2). Pirelli Cinturato P7 and "
                "Hankook Ventus Prime 4 are NOT present in either tyre_wear/ or tyre_wear_unbiased/."
            )
        }
    }


def export_feature_manifests(results_dir: Path) -> Dict[str, Any]:
    """Export explicit 25-D baseline and 31-D enhanced feature manifests."""
    manifest_25d = {
        "schema_name": "TreadVision_25D_Baseline",
        "n_features": 25,
        "categories": {
            "edge_features": FEATURE_NAMES[0:5],
            "glcm_texture_features": FEATURE_NAMES[5:11],
            "shape_morphological_features": FEATURE_NAMES[11:18],
            "hu_invariant_moments": FEATURE_NAMES[18:25],
        },
        "feature_names": FEATURE_NAMES[:25],
    }
    manifest_31d = {
        "schema_name": "TreadVision_31D_Enhanced",
        "n_features": 31,
        "extends_25d_with_module": "app/image_processing/wear_features.py",
        "categories": {
            "edge_features": FEATURE_NAMES[0:5],
            "glcm_texture_features": FEATURE_NAMES[5:11],
            "shape_morphological_features": FEATURE_NAMES[11:18],
            "hu_invariant_moments": FEATURE_NAMES[18:25],
            "physical_wear_specific_features": FEATURE_NAMES[25:31],
        },
        "additional_6_features_detail": {
            "groove_to_land_contrast": "Michelson contrast between 85th and 15th percentile column projections",
            "groove_visibility_ratio": "Valley prominence (p85 - p15) normalized by dynamic range (p95 - p05)",
            "sipe_visibility_freq": "Fraction of land pixels exceeding Sobel vertical gradient threshold (> 14.0)",
            "local_groove_continuity": "Normalized longest vertical corridor below groove threshold",
            "local_texture_contrast": "Mean local std within 32x32 land blocks (land fraction > 0.65)",
            "groove_wall_gradient": "Mean Sobel horizontal gradient magnitude at groove-land transition columns",
        },
        "feature_names": FEATURE_NAMES[:31],
        "documentation_discrepancy_note": (
            "Earlier Phase 0 AUDIT.md line 132 inaccurately referenced Gabor filters and Fourier spectral energy, "
            "and app/ui/analyzer.py line 279 / app/ui/home.py line 37 still mention 25 features. "
            "Actual code in app/image_processing/feature_fusion.py implements these 31 descriptors."
        )
    }

    with open(results_dir / "feature_manifest_25d.json", "w") as f:
        json.dump(manifest_25d, f, indent=2)
    with open(results_dir / "feature_manifest_31d.json", "w") as f:
        json.dump(manifest_31d, f, indent=2)

    return {"manifest_25d": manifest_25d, "manifest_31d": manifest_31d}


def _evaluate_single_config(
    X_sub: np.ndarray,
    y: np.ndarray,
    groups_tyre: np.ndarray,
    pattern_groups: np.ndarray,
    dataset_mgr: WearDataset,
    model_type: str,
    feature_dim: int,
    seed: int = 42,
    n_holdout_perm: int = 500,
    n_cv_perm: int = 100,
    save_dir: Path = None
) -> Dict[str, Any]:
    """Run identical split, scaling, CV, LOCPO, and group-preserving permutation tests."""
    X_train, X_test, y_train, y_test, g_train, g_test = dataset_mgr.split_data(
        X_sub, y, groups_tyre, test_size=0.25, random_state=seed, return_groups=True
    )
    n_train, n_test = len(X_train), len(X_test)
    test_maj_base = round(float(np.max(np.bincount(y_test))) / float(n_test), 4)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = get_model(model_type)
    clf.fit(X_train_scaled, y_train)
    y_pred_test = clf.predict(X_test_scaled)

    test_correct = int(np.sum(y_pred_test == y_test))
    test_acc = float(test_correct) / float(n_test)
    test_ci_l, test_ci_u = wilson_score_interval(test_correct, n_test)
    test_f1 = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))

    # Single-seed 4-fold Grouped CV (matching seed for permutation baseline comparison)
    sgkf_base = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    single_cv_accs = []
    for tr_i, va_i in sgkf_base.split(X_sub, y, groups=groups_tyre):
        sc = StandardScaler()
        xtr = sc.fit_transform(X_sub[tr_i])
        xva = sc.transform(X_sub[va_i])
        m = get_model(model_type)
        m.fit(xtr, y[tr_i])
        single_cv_accs.append(float(accuracy_score(y[va_i], m.predict(xva))))
    single_cv_mean = float(np.mean(single_cv_accs))

    repeated_cv = run_repeated_grouped_cv(X_sub, y, groups_tyre, model_type=model_type)
    locpo = run_locpo_evaluation(X_sub, y, pattern_groups, model_type=model_type)

    holdout_perm = run_group_preserving_permutation_test_holdout(
        X_train, X_test, y_train, y_test, g_train,
        actual_accuracy=test_acc,
        model_type=model_type,
        n_permutations=n_holdout_perm,
        seed=seed
    )
    cv_perm = run_group_preserving_permutation_test_cv(
        X_sub, y, groups_tyre,
        actual_cv_mean=single_cv_mean,
        model_type=model_type,
        n_permutations=n_cv_perm,
        seed=seed
    )

    config_metrics = {
        "model_type": model_type,
        "feature_dimension": feature_dim,
        "feature_names": FEATURE_NAMES[:feature_dim],
        "is_experimental": True,
        "primary_test_split": {
            "n_train": n_train,
            "n_test": n_test,
            "train_tyre_groups": sorted(list(set(str(g) for g in g_train))),
            "test_tyre_groups": sorted(list(set(str(g) for g in g_test))),
            "test_correct": test_correct,
            "test_accuracy": round(test_acc, 4),
            "test_accuracy_wilson_ci_95": [test_ci_l, test_ci_u],
            "majority_baseline": test_maj_base,
            "precision_weighted": round(float(precision_score(y_test, y_pred_test, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_test, y_pred_test, average="weighted", zero_division=0)), 4),
            "f1_weighted": round(test_f1, 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred_test).tolist(),
            "pattern_leakage_note": (
                "Primary test split partitions by physical tyre ID, but all 3 test CAD patterns "
                "(Bridgestone, Continental, Goodyear) also appear in train. Not pattern-independent."
            )
        },
        "single_seed_grouped_cv_mean": round(single_cv_mean, 4),
        "repeated_grouped_cv": repeated_cv,
        "leave_one_pattern_out_cv": locpo,
        "permutation_test_holdout": holdout_perm,
        "permutation_test_grouped_cv": cv_perm,
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, save_dir / f"wear_classifier_{model_type}_{feature_dim}d.joblib")
        joblib.dump(scaler, save_dir / f"scaler_{feature_dim}d.joblib")
        joblib.dump(dataset_mgr.label_encoder, save_dir / "label_encoder.joblib")
        with open(save_dir / f"metrics_{model_type}_{feature_dim}d.json", "w") as f:
            json.dump(config_metrics, f, indent=2)

    return config_metrics


def evaluate_dataset(
    data_dir: Path = WEAR_DATA_UNBIASED_DIR,
    output_path: Path = BASE_DIR / "results" / "metrics.json",
    exp_models_dir: Path = EXPERIMENTAL_MODELS_DIR,
    save_experimental: bool = True,
    n_permutations: int = 250,
    n_cv_permutations: int = 100,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Run full Phase 2 scientific evaluation and isolated experimental benchmarking.
    Exports reproducible metrics to results/ and models to models/experimental/.
    NEVER alters production models/ or data/database/treadvision.db.
    """
    results_dir = output_path.parent
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset_mgr = WearDataset(data_dir=data_dir)
    records = dataset_mgr.scan_dataset()
    if len(records) == 0:
        raise ValueError(f"No images found in {data_dir}")

    X, y, groups_tyre, paths = dataset_mgr.build_feature_matrix(records)
    pattern_groups = extract_pattern_groups(records)

    n_total = len(X)
    classes, class_counts = np.unique(y, return_counts=True)
    majority_baseline = round(float(np.max(class_counts)) / float(n_total), 4)

    # 1. Export pattern accounting & feature manifests
    pattern_acct = compute_pattern_accounting(data_dir, pattern_groups)
    with open(results_dir / "pattern_accounting.json", "w") as f:
        json.dump(pattern_acct, f, indent=2)
    export_feature_manifests(results_dir)

    # 2. Evaluate all 6 experimental configurations identically: (rf, svm, knn) x (25D, 31D)
    all_benchmarks = {}
    for m_type in ("rf", "svm", "knn"):
        for dim in (25, 31):
            key = f"{m_type}_{dim}d"
            print(f"[Evaluating {key}] holdout_perm={n_permutations}, cv_perm={n_cv_permutations}...", flush=True)
            save_sub = (exp_models_dir / key) if save_experimental else None
            all_benchmarks[key] = _evaluate_single_config(
                X[:, :dim], y, groups_tyre, pattern_groups, dataset_mgr,
                model_type=m_type, feature_dim=dim, seed=seed,
                n_holdout_perm=n_permutations, n_cv_perm=n_cv_permutations, save_dir=save_sub
            )

    # 3. Build direct 25-D vs 31-D comparison summary
    comparison_25_vs_31 = {
        "dataset": data_dir.name,
        "total_samples": n_total,
        "identical_split_seed": seed,
        "identical_scaling": "StandardScaler fit in-fold only",
        "models": {}
    }
    for m_type in ("rf", "svm", "knn"):
        b25 = all_benchmarks[f"{m_type}_25d"]
        b31 = all_benchmarks[f"{m_type}_31d"]
        comparison_25_vs_31["models"][m_type] = {
            "25d": {
                "test_accuracy": b25["primary_test_split"]["test_accuracy"],
                "test_wilson_ci_95": b25["primary_test_split"]["test_accuracy_wilson_ci_95"],
                "repeated_cv_mean": b25["repeated_grouped_cv"]["fold_mean_accuracy"],
                "repeated_cv_std": b25["repeated_grouped_cv"]["fold_std_accuracy"],
                "locpo_accuracy": b25["leave_one_pattern_out_cv"]["locpo_accuracy"],
                "locpo_wilson_ci_95": b25["leave_one_pattern_out_cv"]["locpo_wilson_ci_95"],
            },
            "31d": {
                "test_accuracy": b31["primary_test_split"]["test_accuracy"],
                "test_wilson_ci_95": b31["primary_test_split"]["test_accuracy_wilson_ci_95"],
                "repeated_cv_mean": b31["repeated_grouped_cv"]["fold_mean_accuracy"],
                "repeated_cv_std": b31["repeated_grouped_cv"]["fold_std_accuracy"],
                "locpo_accuracy": b31["leave_one_pattern_out_cv"]["locpo_accuracy"],
                "locpo_wilson_ci_95": b31["leave_one_pattern_out_cv"]["locpo_wilson_ci_95"],
            },
            "delta_31d_minus_25d": {
                "test_accuracy": round(b31["primary_test_split"]["test_accuracy"] - b25["primary_test_split"]["test_accuracy"], 4),
                "repeated_cv_mean": round(b31["repeated_grouped_cv"]["fold_mean_accuracy"] - b25["repeated_grouped_cv"]["fold_mean_accuracy"], 4),
                "locpo_accuracy": round(b31["leave_one_pattern_out_cv"]["locpo_accuracy"] - b25["leave_one_pattern_out_cv"]["locpo_accuracy"], 4),
            }
        }

    with open(results_dir / "feature_benchmark_25d_vs_31d.json", "w") as f:
        json.dump(comparison_25_vs_31, f, indent=2)

    with open(results_dir / "experimental_model_benchmarks.json", "w") as f:
        json.dump(all_benchmarks, f, indent=2)

    # 4. Primary RF 31-D metrics.json summary (cleanly structured, no pooled N=180 CI)
    rf31 = all_benchmarks["rf_31d"]
    metrics = {
        "dataset_name": data_dir.name,
        "dataset_path": str(data_dir),
        "dataset_domain": "Synthetic CAD renders (NOT real-world tyre photography)",
        "total_samples": n_total,
        "classes": WEAR_CLASSES,
        "class_distribution": dict(zip([WEAR_CLASSES[c] for c in classes], class_counts.tolist())),
        "majority_class_baseline": majority_baseline,
        "pattern_accounting": {
            "forensic_reference_patterns_count": pattern_acct["forensic_reference_patterns"]["count"],
            "wear_classification_patterns_count": pattern_acct["wear_classification_patterns"]["count"],
            "wear_patterns": pattern_acct["wear_classification_patterns"]["patterns"],
        },
        "primary_test_split": rf31["primary_test_split"],
        "permutation_test_holdout": rf31["permutation_test_holdout"],
        "permutation_test_grouped_cv": rf31["permutation_test_grouped_cv"],
        "repeated_grouped_cv": rf31["repeated_grouped_cv"],
        "leave_one_pattern_out_cv": rf31["leave_one_pattern_out_cv"],
        "feature_25d_vs_31d_summary": comparison_25_vs_31["models"]["rf"],
        "evaluation_protocol": (
            "Phase 2 scientifically corrected evaluation on 36 synthetic CAD renders (4 patterns, 12 physical tyres). "
            "Uses group-preserving permutations, fold-level repeated CV statistics without pseudo-replicate pooling, "
            "and separate LOCPO Wilson 95% confidence intervals. Experimental artifacts isolated in models/experimental/."
        )
    }

    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TreadVision Phase 2 Scientific Evaluation")
    parser.add_argument("--data-dir", type=Path, default=WEAR_DATA_UNBIASED_DIR)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results" / "metrics.json")
    parser.add_argument("--permutations", type=int, default=250)
    parser.add_argument("--cv-permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-experimental", action="store_true")

    args = parser.parse_args()
    res = evaluate_dataset(
        data_dir=args.data_dir,
        output_path=args.output,
        save_experimental=not args.no_save_experimental,
        n_permutations=args.permutations,
        n_cv_permutations=args.cv_permutations,
        seed=args.seed
    )
    print(f"Primary RF 31-D Test Acc (n=9): {res['primary_test_split']['test_accuracy']:.4f} "
          f"CI={res['primary_test_split']['test_accuracy_wilson_ci_95']}")
    print(f"Repeated CV Fold Mean: {res['repeated_grouped_cv']['fold_mean_accuracy']:.4f} +/- "
          f"{res['repeated_grouped_cv']['fold_std_accuracy']:.4f} "
          f"[{res['repeated_grouped_cv']['fold_min_accuracy']:.4f}, {res['repeated_grouped_cv']['fold_max_accuracy']:.4f}]")
    print(f"LOCPO Acc (N=36): {res['leave_one_pattern_out_cv']['locpo_accuracy']:.4f} "
          f"CI={res['leave_one_pattern_out_cv']['locpo_wilson_ci_95']}")
    print(f"Group-Preserving Holdout Perm p={res['permutation_test_holdout']['empirical_p_value']:.4f} | "
          f"CV Perm p={res['permutation_test_grouped_cv']['empirical_p_value']:.4f}")
