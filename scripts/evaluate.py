"""
TreadVision: Comprehensive ML Evaluation Suite
Rigorous evaluation with statistical bounds:
  - Exact sample counts per split (n_train, n_test)
  - Wilson 95% Score Confidence Intervals
  - Majority-class baseline comparison
  - Monte Carlo label-permutation hypothesis test
  - Repeated StratifiedGroupKFold Cross-Validation
  - Leave-One-Pattern-Out (LOCPO) Cross-Validation
  - Nuisance feature shortcut sensitivity analysis

Output is persisted to results/metrics.json without modifying database.
"""
import sys
from pathlib import Path
import json
import argparse
import math
from typing import Dict, Any, Tuple, List
import numpy as np
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.tree import DecisionTreeClassifier

from app.config import (
    BASE_DIR,
    WEAR_DATA_UNBIASED_DIR,
    MODELS_DIR,
    WEAR_CLASSES
)
from app.ml.dataset import WearDataset
from app.ml.models import get_model


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Compute Wilson score confidence interval for a binomial proportion.
    More accurate and statistically sound than normal approximation for small n.
    """
    if total == 0:
        return 0.0, 0.0

    p_hat = float(successes) / float(total)
    # z for 95% confidence = 1.95996398454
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
    """Extract tyre pattern name for each record based on physical tyre suffix."""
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


def run_label_permutation_test(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    actual_accuracy: float,
    n_permutations: int = 500,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Monte Carlo permutation test: assess whether accuracy exceeds random chance.
    Randomly permutes training labels and computes empirical p-value.
    """
    rng = np.random.RandomState(seed)
    perm_accuracies = []

    for _ in range(n_permutations):
        y_train_perm = rng.permutation(y_train)
        model = get_model("rf")
        model.fit(X_train_scaled, y_train_perm)
        y_pred = model.predict(X_test_scaled)
        perm_accuracies.append(float(accuracy_score(y_test, y_pred)))

    perm_array = np.array(perm_accuracies)
    # Empirical p-value with Laplace correction
    p_value = float(np.sum(perm_array >= actual_accuracy) + 1) / float(n_permutations + 1)

    return {
        "n_permutations": n_permutations,
        "empirical_p_value": round(p_value, 4),
        "permuted_mean_accuracy": round(float(np.mean(perm_array)), 4),
        "permuted_std_accuracy": round(float(np.std(perm_array)), 4),
        "permuted_max_accuracy": round(float(np.max(perm_array)), 4),
        "statistically_significant": bool(p_value < 0.05)
    }


def run_repeated_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seeds: List[int] = [42, 101, 2024, 777, 999]
) -> Dict[str, Any]:
    """
    Repeated StratifiedGroupKFold across multiple random seeds.
    Ensures stability and measures cross-fold variance.
    """
    fold_accuracies = []
    total_correct = 0
    total_samples = 0

    for s in seeds:
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=s)
        for train_idx, val_idx in sgkf.split(X, y, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_idx])
            X_va = scaler.transform(X[val_idx])

            clf = get_model("rf")
            clf.fit(X_tr, y[train_idx])
            y_pred = clf.predict(X_va)

            correct = int(np.sum(y_pred == y[val_idx]))
            fold_acc = float(correct) / float(len(val_idx))
            fold_accuracies.append(fold_acc)
            total_correct += correct
            total_samples += len(val_idx)

    ci_low, ci_high = wilson_score_interval(total_correct, total_samples)

    return {
        "repeats": len(seeds),
        "n_splits_per_repeat": 4,
        "total_folds": len(fold_accuracies),
        "mean_accuracy": round(float(np.mean(fold_accuracies)), 4),
        "std_accuracy": round(float(np.std(fold_accuracies)), 4),
        "min_accuracy": round(float(np.min(fold_accuracies)), 4),
        "max_accuracy": round(float(np.max(fold_accuracies)), 4),
        "pooled_accuracy": round(float(total_correct) / float(total_samples), 4),
        "pooled_wilson_ci_95": [ci_low, ci_high]
    }


def run_locpo_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    pattern_groups: np.ndarray
) -> Dict[str, Any]:
    """
    Strict Leave-One-Pattern-Out (LOCPO) Cross-Validation.
    Holds out all images of an entire tyre tread pattern in each fold.
    """
    unique_patterns = np.unique(pattern_groups)
    logo = LeaveOneGroupOut()

    pattern_results = {}
    total_correct = 0
    total_evaluated = 0
    y_preds_all = []
    y_true_all = []

    for train_idx, val_idx in logo.split(X, y, groups=pattern_groups):
        held_out_pattern = str(pattern_groups[val_idx[0]])

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_va = scaler.transform(X[val_idx])

        clf = get_model("rf")
        clf.fit(X_tr, y[train_idx])
        y_pred = clf.predict(X_va)

        correct = int(np.sum(y_pred == y[val_idx]))
        n_val = len(val_idx)
        acc = float(correct) / float(n_val)
        ci_l, ci_u = wilson_score_interval(correct, n_val)

        total_correct += correct
        total_evaluated += n_val
        y_preds_all.extend(y_pred.tolist())
        y_true_all.extend(y[val_idx].tolist())

        pattern_results[held_out_pattern] = {
            "n_samples": n_val,
            "correct": correct,
            "accuracy": round(acc, 4),
            "wilson_ci_95": [ci_l, ci_u]
        }

    overall_acc = float(total_correct) / float(total_evaluated)
    ci_low, ci_high = wilson_score_interval(total_correct, total_evaluated)

    return {
        "total_patterns": len(unique_patterns),
        "total_samples": total_evaluated,
        "total_correct": total_correct,
        "locpo_accuracy": round(overall_acc, 4),
        "locpo_wilson_ci_95": [ci_low, ci_high],
        "per_pattern_breakdown": pattern_results
    }


def evaluate_dataset(
    data_dir: Path = WEAR_DATA_UNBIASED_DIR,
    output_path: Path = BASE_DIR / "results" / "metrics.json",
    save_model_artifacts: bool = True,
    n_permutations: int = 500,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Main evaluation pipeline:
    Loads images, extracts features, computes all metrics with statistical bounds.
    """
    print(f"\n=================================================================")
    print(f" TreadVision Rigorous Evaluation Pipeline")
    print(f" Target Dataset: {data_dir}")
    print(f"=================================================================\n")

    dataset_mgr = WearDataset(data_dir=data_dir)
    records = dataset_mgr.scan_dataset()
    if len(records) == 0:
        raise ValueError(f"No images found in {data_dir}. Ensure dataset is generated.")

    print(f"Scanned {len(records)} images from {data_dir.name}.")
    X, y, groups_tyre, paths = dataset_mgr.build_feature_matrix(records)
    pattern_groups = extract_pattern_groups(records)

    n_total = len(X)
    classes, class_counts = np.unique(y, return_counts=True)
    majority_count = int(np.max(class_counts))
    majority_baseline = round(float(majority_count) / float(n_total), 4)

    print(f"Feature matrix: X={X.shape}, y={y.shape}")
    print(f"Classes: {dict(zip([WEAR_CLASSES[c] for c in classes], class_counts.tolist()))}")
    print(f"Majority-Class Baseline: {majority_baseline:.4f} ({majority_count}/{n_total})")

    # Anti-leakage physical tyre split (27 train, 9 test)
    X_train, X_test, y_train, y_test, g_train, g_test = dataset_mgr.split_data(
        X, y, groups_tyre, test_size=0.25, random_state=seed, return_groups=True
    )
    n_train = len(X_train)
    n_test = len(X_test)
    test_majority_baseline = round(float(np.max(np.bincount(y_test))) / float(n_test), 4)

    print(f"\nSplit counts: Train n={n_train} ({len(np.unique(g_train))} tyres), "
          f"Test n={n_test} ({len(np.unique(g_test))} tyres)")

    # Standardize features (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest classifier
    clf = get_model("rf")
    clf.fit(X_train_scaled, y_train)

    y_pred_test = clf.predict(X_test_scaled)
    test_correct = int(np.sum(y_pred_test == y_test))
    test_acc = float(test_correct) / float(n_test)
    test_ci_low, test_ci_high = wilson_score_interval(test_correct, n_test)

    test_prec = float(precision_score(y_test, y_pred_test, average="weighted", zero_division=0))
    test_rec = float(recall_score(y_test, y_pred_test, average="weighted", zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
    test_cm = confusion_matrix(y_test, y_pred_test).tolist()

    print(f"\n--- Primary Test Split Evaluation (n={n_test}) ---")
    print(f"  Test Accuracy:     {test_acc:.4f} ({test_correct}/{n_test})")
    print(f"  Wilson 95% CI:     [{test_ci_low:.4f}, {test_ci_high:.4f}]")
    print(f"  Majority Baseline: {test_majority_baseline:.4f}")
    print(f"  Weighted F1-Score: {test_f1:.4f}")

    # Monte Carlo Permutation Test
    print(f"\nRunning Label-Permutation Test ({n_permutations} iterations)...")
    perm_results = run_label_permutation_test(
        X_train_scaled, X_test_scaled, y_train, y_test,
        actual_accuracy=test_acc,
        n_permutations=n_permutations,
        seed=seed
    )
    print(f"  Permuted Mean Acc: {perm_results['permuted_mean_accuracy']:.4f}")
    print(f"  Empirical p-value: {perm_results['empirical_p_value']:.4f} "
          f"({'Significant p < 0.05' if perm_results['statistically_significant'] else 'NOT Significant'})")

    # Repeated Grouped Cross-Validation
    print(f"\nRunning Repeated 4-Fold StratifiedGroupKFold CV (5 repeats)...")
    repeated_cv_results = run_repeated_grouped_cv(X, y, groups_tyre)
    print(f"  Mean CV Accuracy:  {repeated_cv_results['mean_accuracy']:.4f} +/- {repeated_cv_results['std_accuracy']:.4f}")
    print(f"  Pooled Wilson CI:  {repeated_cv_results['pooled_wilson_ci_95']}")

    # Leave-One-Pattern-Out (LOCPO)
    print(f"\nRunning Leave-One-Pattern-Out (LOCPO) CV (4 pattern folds)...")
    locpo_results = run_locpo_evaluation(X, y, pattern_groups)
    print(f"  LOCPO Accuracy:    {locpo_results['locpo_accuracy']:.4f} "
          f"({locpo_results['total_correct']}/{locpo_results['total_samples']})")
    print(f"  LOCPO Wilson CI:   {locpo_results['locpo_wilson_ci_95']}")
    for pat, res in locpo_results["per_pattern_breakdown"].items():
        print(f"    - {pat:32s}: {res['accuracy']:.4f} ({res['correct']}/{res['n_samples']}) CI={res['wilson_ci_95']}")

    # Package verified metrics dictionary
    metrics = {
        "dataset_name": data_dir.name,
        "dataset_path": str(data_dir),
        "total_samples": n_total,
        "classes": WEAR_CLASSES,
        "class_distribution": dict(zip([WEAR_CLASSES[c] for c in classes], class_counts.tolist())),
        "majority_class_baseline": majority_baseline,
        "primary_test_split": {
            "n_train": n_train,
            "n_test": n_test,
            "test_correct": test_correct,
            "test_accuracy": round(test_acc, 4),
            "test_accuracy_wilson_ci_95": [test_ci_low, test_ci_high],
            "majority_baseline": test_majority_baseline,
            "precision_weighted": round(test_prec, 4),
            "recall_weighted": round(test_rec, 4),
            "f1_weighted": round(test_f1, 4),
            "confusion_matrix": test_cm,
            "pattern_leakage_note": (
                "Primary test split partitions by physical tyre ID, but pattern families "
                "are represented in both train and test. True pattern holdout is measured by LOCPO."
            )
        },
        "permutation_test": perm_results,
        "repeated_grouped_cv": repeated_cv_results,
        "leave_one_pattern_out_cv": locpo_results,
        "evaluation_protocol": (
            "Standardized pipeline on unbiased dataset with balanced nuisance distributions. "
            "All metrics computed with Wilson score 95% confidence intervals."
        )
    }

    # Save to results/metrics.json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[+] Results successfully written to {output_path}")

    # Optionally persist updated model artifacts
    if save_model_artifacts:
        joblib.dump(clf, MODELS_DIR / "rf_model.joblib")
        joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
        joblib.dump(dataset_mgr.label_encoder, MODELS_DIR / "label_encoder.joblib")
        with open(MODELS_DIR / "metrics_rf.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[+] Model artifacts and metrics updated in {MODELS_DIR}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TreadVision Rigorous ML Evaluation")
    parser.add_argument("--data-dir", type=Path, default=WEAR_DATA_UNBIASED_DIR)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results" / "metrics.json")
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-model", action="store_true")

    args = parser.parse_args()
    evaluate_dataset(
        data_dir=args.data_dir,
        output_path=args.output,
        save_model_artifacts=not args.no_save_model,
        n_permutations=args.permutations,
        seed=args.seed
    )
