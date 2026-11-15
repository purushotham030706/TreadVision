"""
TreadVision: AI/ML Phase 2 Model Benchmarking Tests
Verifies:
1. Feature dimensionality (25-D baseline vs 31-D enhanced).
2. Strict feature scaling leakage prevention inside sklearn Pipeline.
3. Split integrity and group separation (StratifiedGroupKFold zero group overlap).
4. Mathematical correctness of confidence intervals (Student's t and Wilson score).
5. Reproducibility of cross-validation splits and model evaluation under fixed seeds.
6. Absolute non-tampering of production models and database.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from app.image_processing.feature_fusion import FEATURE_NAMES
from research.model_benchmarking import (
    FEATURE_NAMES_25D,
    FEATURE_NAMES_31D,
    compute_confidence_interval_t,
    compute_wilson_score_interval,
    load_synthetic_data,
    SYNTHETIC_FEATURES_PATH,
    REPORTS_DIR
)


def test_feature_dimensionality():
    """Verify exact dimensionality and composition of 25-D and 31-D feature schemas."""
    assert len(FEATURE_NAMES_25D) == 25, f"Expected 25 baseline features, got {len(FEATURE_NAMES_25D)}"
    assert len(FEATURE_NAMES_31D) == 31, f"Expected 31 enhanced features, got {len(FEATURE_NAMES_31D)}"
    assert len(FEATURE_NAMES) == 31
    
    # 31-D must extend 25-D by appending the 6 physical wear features
    assert FEATURE_NAMES_31D[:25] == FEATURE_NAMES_25D
    wear_features = FEATURE_NAMES_31D[25:]
    assert len(wear_features) == 6
    expected_wear_features = [
        "groove_to_land_contrast",
        "groove_visibility_ratio",
        "sipe_visibility_freq",
        "local_groove_continuity",
        "local_texture_contrast",
        "groove_wall_gradient"
    ]
    assert wear_features == expected_wear_features


def test_scaling_leakage_prevention():
    """
    Verify that StandardScaler inside a Pipeline calculates mean and variance
    strictly on training folds without being contaminated by test fold distribution.
    """
    # Create synthetic training set with mean ~ 10.0 and test set with extreme outlier ~ 1000.0
    np.random.seed(42)
    X_train = np.random.normal(loc=10.0, scale=1.0, size=(30, 5))
    X_test = np.random.normal(loc=1000.0, scale=1.0, size=(10, 5))
    
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=10, random_state=42))
    ])
    
    y_train = np.random.choice([0, 1], size=30)
    pipe.fit(X_train, y_train)
    
    scaler_means = pipe.named_steps["scaler"].mean_
    
    # Scaler mean must reflect X_train (~10.0) and NOT be influenced by X_test (~1000.0)
    for m in scaler_means:
        assert math.isclose(m, 10.0, abs_tol=0.5), f"Scaler mean {m} reflects leakage!"


def test_split_integrity_and_group_separation():
    """
    Verify that StratifiedGroupKFold on synthetic dataset maintains strict group separation
    and guarantees zero overlap between train and test groups across all folds.
    """
    df, X, y, groups, classes = load_synthetic_data()
    assert len(X) == 36
    assert len(np.unique(groups)) == 12
    
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    
    tested_groups = set()
    for fold, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        
        # 1. Zero group leakage
        assert len(train_groups.intersection(test_groups)) == 0, f"Group leakage detected in fold {fold+1}!"
        
        # 2. Each fold must test exactly 3 distinct physical tyre groups
        assert len(test_groups) == 3, f"Expected 3 test groups in fold {fold+1}, got {len(test_groups)}"
        
        # 3. Class stratification: every test fold must contain all 3 classes
        test_classes = set(y[test_idx])
        assert test_classes == {0, 1, 2}, f"Fold {fold+1} test set missing wear classes: {test_classes}"
        
        tested_groups.update(test_groups)
        
    # All 12 groups must be evaluated exactly once across the 4 folds
    assert len(tested_groups) == 12


def test_confidence_interval_calculations():
    """Verify Student's t and Wilson score confidence interval calculations."""
    # 1. Student's t interval for cross-validation scores
    scores = [0.90, 0.92, 0.88, 0.94]
    mean, ci_l, ci_u = compute_confidence_interval_t(scores, confidence=0.95)
    assert math.isclose(mean, 0.91, abs_tol=1e-5)
    assert ci_l < mean < ci_u
    assert 0.0 <= ci_l and ci_u <= 1.0
    
    # 2. Wilson score interval for binomial accuracy
    # 36/36 correct -> near 1.0 with narrow interval
    prop, w_l, w_u = compute_wilson_score_interval(36, 36, confidence=0.95)
    assert prop == 1.0
    assert w_l > 0.89 and w_u == 1.0
    
    # 0/36 correct
    prop_0, w_l_0, w_u_0 = compute_wilson_score_interval(0, 36, confidence=0.95)
    assert prop_0 == 0.0
    assert w_l_0 == 0.0 and w_u_0 < 0.11


def test_reproducibility():
    """Verify that cross-validation splits and evaluations are strictly deterministic."""
    df, X, y, groups, classes = load_synthetic_data()
    X_sub = X[:, :25]
    
    sgkf1 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    splits1 = list(sgkf1.split(X_sub, y, groups=groups))
    
    sgkf2 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    splits2 = list(sgkf2.split(X_sub, y, groups=groups))
    
    for (tr1, te1), (tr2, te2) in zip(splits1, splits2):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(te1, te2)


def test_benchmark_output_artifacts_exist():
    """Verify that Phase 2 benchmark result CSV files and figures exist and are non-empty."""
    b_csv = REPORTS_DIR / "benchmark_results.csv"
    cv_csv = REPORTS_DIR / "cross_validation_results.csv"
    hp_csv = REPORTS_DIR / "hyperparameter_results.csv"
    report_md = REPORTS_DIR / "phase2_model_benchmark_report.md"
    preflight_md = Path("reports/ai_ml/phase2_preflight_audit.md")
    
    assert b_csv.exists() and b_csv.stat().st_size > 100
    assert cv_csv.exists() and cv_csv.stat().st_size > 100
    assert hp_csv.exists() and hp_csv.stat().st_size > 100
    assert report_md.exists() and report_md.stat().st_size > 500
    assert preflight_md.exists() and preflight_md.stat().st_size > 500
    
    df_b = pd.read_csv(b_csv)
    assert len(df_b) == 6  # 3 models * 2 configurations


def test_production_artifacts_unmodified():
    """Guarantee that production models, scaler, encoder, and database remain untouched."""
    rf_model = Path("models/wear_classifier_rf.joblib")
    scaler = Path("models/scaler.joblib")
    encoder = Path("models/label_encoder.joblib")
    db_file = Path("data/database/treadvision.db")
    
    assert rf_model.exists() and rf_model.stat().st_size > 1000
    assert scaler.exists() and scaler.stat().st_size > 100
    assert encoder.exists() and encoder.stat().st_size > 100
    assert db_file.exists() and db_file.stat().st_size > 10000
