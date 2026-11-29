"""
TreadVision: Phase 2 Scientific Evaluation Integrity & Artifact Regression Suite
Validates:
1. Group-preserving label permutation mechanics (all views of a tyre move together, class counts preserved).
2. Absence of invalid pooled N=180 Wilson CIs in repeated grouped CV results.
3. Explicit separation of 6 forensic reference patterns vs 4 wear dataset patterns.
4. Identical protocol 25-D vs 31-D feature benchmark manifests and results.
5. Complete isolation of experimental models (models/experimental/) from production artifacts.
6. Non-destructive preservation of original (data/raw/tyre_wear/) and unbiased (data/raw/tyre_wear_unbiased/) datasets.
"""
import json
import glob
from pathlib import Path
import numpy as np
import joblib
import pytest

from app.config import BASE_DIR, MODELS_DIR, WEAR_DATA_DIR, WEAR_DATA_UNBIASED_DIR
from app.image_processing.feature_fusion import FEATURE_NAMES
from scripts.evaluate import permute_labels_by_group
from tests.conftest import assert_production_artifacts_manifest_integrity


RESULTS_DIR = BASE_DIR / "results"
EXPERIMENTAL_DIR = MODELS_DIR / "experimental"


def test_group_preserving_permutation_invariants():
    """
    Verify permute_labels_by_group keeps all views of every physical tyre identical
    and preserves exact class counts across permutations.
    """
    groups = np.array([f"tyre_{i//3:02d}" for i in range(36)])
    y = np.array([0] * 12 + [1] * 12 + [2] * 12)
    rng = np.random.RandomState(42)

    for _ in range(25):
        y_perm = permute_labels_by_group(y, groups, rng)
        assert len(y_perm) == len(y)
        # Exact class counts preserved
        assert np.array_equal(np.bincount(y_perm), np.bincount(y))
        # Every tyre group remains 100% label-homogeneous
        for g in np.unique(groups):
            vals = y_perm[groups == g]
            assert len(np.unique(vals)) == 1, f"Group {g} split across classes: {vals}"


def test_results_metrics_statistical_reporting_integrity():
    """Verify results/metrics.json avoids pooled N=180 CI and contains corrected fields."""
    metrics_path = RESULTS_DIR / "metrics.json"
    assert metrics_path.exists(), f"Missing {metrics_path}"
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Repeated CV must NOT report pooled N=180 Wilson CI
    rep_cv = m["repeated_grouped_cv"]
    assert "pooled_wilson_ci_95" not in rep_cv
    assert "pooled_accuracy" not in rep_cv
    assert rep_cv["unique_images_count"] == 36
    assert rep_cv["total_folds"] == 20
    for k in ("fold_mean_accuracy", "fold_std_accuracy", "fold_min_accuracy", "fold_max_accuracy", "per_repeat_mean_accuracies"):
        assert k in rep_cv

    # Separate LOCPO Wilson CI on N=36
    locpo = m["leave_one_pattern_out_cv"]
    assert locpo["total_samples"] == 36
    assert locpo["total_patterns"] == 4
    assert len(locpo["locpo_wilson_ci_95"]) == 2

    # Group-preserving permutation tests with full pipeline repetition
    for p_key in ("permutation_test_holdout", "permutation_test_grouped_cv"):
        pt = m[p_key]
        assert pt["group_structure_preserved"] is True
        assert pt["full_pipeline_repeated_per_permutation"] is True
        assert 0.0 < pt["empirical_p_value"] <= 1.0


def test_pattern_accounting_separation():
    """Verify 6 forensic reference patterns vs 4 wear classification patterns are documented accurately."""
    acct_path = RESULTS_DIR / "pattern_accounting.json"
    assert acct_path.exists(), f"Missing {acct_path}"
    acct = json.loads(acct_path.read_text(encoding="utf-8"))

    assert acct["forensic_reference_patterns"]["count"] == 6
    assert acct["wear_classification_patterns"]["count"] == 4
    assert acct["wear_classification_patterns"]["total_images"] == 36
    omitted = acct["wear_classification_patterns"]["omitted_from_wear_dataset"]
    assert any("pirelli" in x for x in omitted)
    assert any("hankook" in x for x in omitted)


def test_feature_manifests_and_25d_vs_31d_benchmark():
    """Verify 25-D/31-D manifests match code schema and benchmark files exist."""
    m25 = json.loads((RESULTS_DIR / "feature_manifest_25d.json").read_text(encoding="utf-8"))
    m31 = json.loads((RESULTS_DIR / "feature_manifest_31d.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS_DIR / "feature_benchmark_25d_vs_31d.json").read_text(encoding="utf-8"))

    assert m25["n_features"] == 25 and m25["feature_names"] == FEATURE_NAMES[:25]
    assert m31["n_features"] == 31 and m31["feature_names"] == FEATURE_NAMES[:31]
    assert set(bench["models"].keys()) == {"rf", "svm", "knn"}
    for m_type in ("rf", "svm", "knn"):
        assert "25d" in bench["models"][m_type]
        assert "31d" in bench["models"][m_type]


def test_experimental_artifacts_isolation_and_manifest():
    """Verify experimental artifacts reside inside models/experimental/ and manifest passes."""
    assert_production_artifacts_manifest_integrity()
    assert EXPERIMENTAL_DIR.exists()
    for m_type in ("rf", "svm", "knn"):
        for dim in (25, 31):
            sub = EXPERIMENTAL_DIR / f"{m_type}_{dim}d"
            m_file = sub / f"wear_classifier_{m_type}_{dim}d.joblib"
            s_file = sub / f"scaler_{dim}d.joblib"
            assert m_file.exists(), f"Missing experimental model: {m_file}"
            assert s_file.exists(), f"Missing experimental scaler: {s_file}"
            assert joblib.load(m_file).n_features_in_ == dim
            assert joblib.load(s_file).n_features_in_ == dim


def test_original_and_phase1_datasets_preserved():
    """Ensure both original biased (tyre_wear) and Phase 1 debiased (tyre_wear_unbiased) datasets hold 36 JPEGs."""
    orig_imgs = glob.glob(str(WEAR_DATA_DIR / "*" / "*.jpg"))
    unbiased_imgs = glob.glob(str(WEAR_DATA_UNBIASED_DIR / "*" / "*.jpg"))
    assert len(orig_imgs) == 36
    assert len(unbiased_imgs) == 36
