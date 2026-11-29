"""
Unit tests for Machine Learning Group-Stratified Holdout, Pattern Leakage Detection, and Cross-Validation
Verifies both physical-tyre separation and pattern-level overlap behavior.
"""
import pytest
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut

from app.config import WEAR_CLASSES, WEAR_DATA_UNBIASED_DIR
from app.ml.dataset import WearDataset
from app.ml.train import ModelTrainer
from scripts.evaluate import extract_pattern_groups


@pytest.fixture(scope="module")
def wear_data():
    dataset_mgr = WearDataset(data_dir=WEAR_DATA_UNBIASED_DIR)
    records = dataset_mgr.scan_dataset()
    X, y, groups, paths = dataset_mgr.build_feature_matrix(records)
    pattern_groups = extract_pattern_groups(records)
    return dataset_mgr, X, y, groups, pattern_groups


def test_group_holdout_zero_physical_tyre_leakage(wear_data):
    """
    Verify that the holdout split satisfies zero physical-tyre leakage
    while explicitly detecting that CAD tread patterns STILL overlap between splits.
    """
    dataset_mgr, X, y, groups, pattern_groups = wear_data
    assert len(X) == 36

    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X, y, groups=groups))

    train_tyres = set(str(g) for g in groups[train_idx])
    test_tyres = set(str(g) for g in groups[test_idx])

    # 1. Zero physical tyre ID overlap
    assert len(train_tyres.intersection(test_tyres)) == 0
    assert set(y[test_idx]) == {0, 1, 2}
    assert set(y[train_idx]) == {0, 1, 2}

    # 2. Explicitly assert known pattern leakage in primary holdout split
    train_patterns = set(str(p) for p in pattern_groups[train_idx])
    test_patterns = set(str(p) for p in pattern_groups[test_idx])
    pattern_overlap = train_patterns.intersection(test_patterns)
    assert len(pattern_overlap) == len(test_patterns), (
        "Expected pattern-level overlap in primary tyre-grouped split; all test patterns are seen in train."
    )


def test_locpo_zero_pattern_and_zero_tyre_leakage(wear_data):
    """Verify Leave-One-Pattern-Out (LOCPO) enforces strict zero overlap at BOTH tyre and pattern levels."""
    _, X, y, groups, pattern_groups = wear_data
    logo = LeaveOneGroupOut()

    tested_patterns = set()
    for fold_idx, (tr, val) in enumerate(logo.split(X, y, groups=pattern_groups), 1):
        tr_pats = set(str(p) for p in pattern_groups[tr])
        va_pats = set(str(p) for p in pattern_groups[val])
        assert len(tr_pats.intersection(va_pats)) == 0, f"Pattern leakage in LOCPO fold {fold_idx}"

        tr_tyres = set(str(g) for g in groups[tr])
        va_tyres = set(str(g) for g in groups[val])
        assert len(tr_tyres.intersection(va_tyres)) == 0, f"Tyre leakage in LOCPO fold {fold_idx}"

        assert len(va_pats) == 1
        assert set(y[val]) == {0, 1, 2}
        tested_patterns.update(va_pats)

    assert len(tested_patterns) == 4


def test_stratified_group_kfold_cross_validation_leakage(wear_data):
    """Verify zero physical-tyre leakage and full class stratification across CV folds."""
    dataset_mgr, X, y, groups, _ = wear_data
    X_train, X_test, y_train, y_test, groups_train, groups_test = dataset_mgr.split_data(
        X, y, groups, test_size=0.25, random_state=42, return_groups=True
    )

    sgkf_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for fold_idx, (f_train, f_val) in enumerate(sgkf_cv.split(X_train, y_train, groups=groups_train), 1):
        fold_train_tyres = set(str(g) for g in groups_train[f_train])
        fold_val_tyres = set(str(g) for g in groups_train[f_val])
        assert len(fold_train_tyres.intersection(fold_val_tyres)) == 0
        assert len(set(y_train[f_val])) == len(WEAR_CLASSES)


def test_model_training_and_metrics_generation(wear_data, tmp_path):
    """Verify ModelTrainer computes metrics, preserves group separation, and writes strictly to target dir."""
    dataset_mgr, X, y, groups, _ = wear_data
    X_train, X_test, y_train, y_test, groups_train, groups_test = dataset_mgr.split_data(
        X, y, groups, test_size=0.25, random_state=42, return_groups=True
    )

    trainer = ModelTrainer(models_dir=tmp_path)
    model, metrics = trainer.train_and_evaluate(
        X_train, X_test, y_train, y_test,
        groups_train=groups_train,
        groups_test=groups_test,
        model_type="rf"
    )

    assert metrics["leakage_check_passed"] is True
    assert len(metrics["cv_fold_details"]) == 3
    assert "accuracy" in metrics and "f1_score" in metrics
    assert (tmp_path / "wear_classifier_rf.joblib").exists()
    assert model.n_features_in_ == 31
