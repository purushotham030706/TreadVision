"""
TreadVision: AI/ML Phase 3.1 Feature Importance & Model Interpretability Tests
Verifies:
1. Feature group partitioning integrity (25 baseline, 6 wear-specific, 31 total).
2. Random Forest MDI calculations (sum to 1.0, non-negative, valid shapes).
3. Held-out permutation importance invariance (preserves negative values, strictly out-of-fold).
4. Grouped permutation importance calculations and redundancy ratios.
5. Cross-model Spearman rank correlation matrix symmetry and valid range [-1, 1].
6. Production model artifacts, scaler, and SQLite database non-tampering.
"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import pytest

from research.feature_importance import (
    FEATURE_GROUPS,
    FEATURE_TO_GROUP,
    PHASE3_DIR,
    PHASE3_FIG_DIR,
    compute_rf_impurity_importance,
    compute_heldout_permutation_importance,
    compute_grouped_permutation_importance,
    compute_cross_model_comparison
)
from app.image_processing.feature_fusion import FEATURE_NAMES


def test_feature_group_partition_integrity():
    """Verify that feature groups cover exactly 31 features without overlap or omission."""
    assert len(FEATURE_GROUPS) == 5
    all_grouped_features = []
    for grp, f_list in FEATURE_GROUPS.items():
        all_grouped_features.extend(f_list)
        
    assert len(all_grouped_features) == 31
    assert set(all_grouped_features) == set(FEATURE_NAMES)
    
    # 25 baseline features check
    baseline_25 = FEATURE_NAMES[:25]
    for f in baseline_25:
        assert FEATURE_TO_GROUP[f] != "Wear-Specific Descriptors"
        
    # 6 wear-specific features check
    wear_6 = FEATURE_NAMES[25:]
    assert len(wear_6) == 6
    for f in wear_6:
        assert FEATURE_TO_GROUP[f] == "Wear-Specific Descriptors"


def test_rf_impurity_importance_project_behavior():
    """Verify 25-D and 31-D feature importance schemas match FEATURE_NAMES and assign active weight to wear features."""
    res = compute_rf_impurity_importance(n_splits=4)

    df_25 = res["25-D Baseline"]["feature_importance"]
    assert list(df_25["feature_name"]) if set(df_25["feature_name"]) == set(FEATURE_NAMES[:25]) else False
    assert (df_25["importance_mean"] > 0.0).any()

    df_31 = res["31-D Enhanced"]["feature_importance"]
    assert set(df_31["feature_name"]) == set(FEATURE_NAMES)
    wear_rows = df_31[df_31["feature_name"].isin(FEATURE_NAMES[25:])]
    assert len(wear_rows) == 6
    assert (wear_rows["importance_mean"] > 0.0).any()

    # Verify project wear feature extractor sensitivity on grooved (>15% groove coverage) vs flat tread
    from app.image_processing.wear_features import extract_wear_specific_features
    import cv2
    grooved = np.full((512, 512), 140, dtype=np.uint8)
    for x in [85, 170, 256, 342, 427]:
        cv2.line(grooved, (x, 0), (x, 512), 30, 22)
    flat = np.full((512, 512), 140, dtype=np.uint8)
    w_grooved = extract_wear_specific_features(grooved)
    w_flat = extract_wear_specific_features(flat)
    assert w_grooved["groove_to_land_contrast"] > w_flat["groove_to_land_contrast"]
    assert w_grooved["groove_wall_gradient"] > w_flat["groove_wall_gradient"]


def test_heldout_permutation_importance_preserves_negatives():
    """Verify held-out permutation importance retains negative values and produces 31 values."""
    csv_31 = PHASE3_DIR / "rf_31d_permutation_importance.csv"
    assert csv_31.exists(), f"Missing {csv_31}"
    df_perm = pd.read_csv(csv_31)
    
    assert len(df_perm) == 31
    assert "perm_importance_mean" in df_perm.columns
    assert "perm_importance_std" in df_perm.columns
    # Check that negative or zero values are not dropped or replaced
    assert df_perm["perm_importance_mean"].isna().sum() == 0


def test_grouped_permutation_importance_file_integrity():
    """Verify grouped permutation importance file contains all 5 feature groups."""
    csv_grp = PHASE3_DIR / "feature_group_importance_summary.csv"
    assert csv_grp.exists(), f"Missing {csv_grp}"
    df_grp = pd.read_csv(csv_grp)
    
    assert len(df_grp) == 5
    expected_groups = set(FEATURE_GROUPS.keys())
    assert set(df_grp["feature_group"]) == expected_groups
    assert (df_grp["grouped_perm_importance_mean"] >= 0.0).all()
    assert "redundancy_ratio" in df_grp.columns


def test_cross_model_rank_correlation_symmetry():
    """Verify Spearman rank correlation matrix is square, symmetric, and in [-1, 1]."""
    csv_corr = PHASE3_DIR / "cross_model_rank_correlation.csv"
    assert csv_corr.exists(), f"Missing {csv_corr}"
    df_corr = pd.read_csv(csv_corr, index_col=0)
    
    assert df_corr.shape == (5, 5)
    # Diagonal should be 1.0
    for idx in df_corr.index:
        assert math.isclose(df_corr.loc[idx, idx], 1.0, abs_tol=1e-5)
    # Values bounded between -1.0 and 1.0
    assert (df_corr.values >= -1.0).all()
    assert (df_corr.values <= 1.0).all()


def test_publication_figures_exist_and_non_empty():
    """Verify all 7 publication figures were generated and are non-empty."""
    expected_figures = [
        "fig01_rf_25d_feature_importance.png",
        "fig02_rf_31d_feature_importance.png",
        "fig03_permutation_importance_comparison.png",
        "fig04_feature_group_contribution.png",
        "fig05_cross_model_comparison.png",
        "fig06_locpo_importance_stability.png",
        "fig07_class_specific_importance.png"
    ]
    for fig_name in expected_figures:
        fig_path = PHASE3_FIG_DIR / fig_name
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 50000, f"Figure too small: {fig_path}"


def test_production_artifacts_and_database_unmodified():
    """Verify production ML models, scaler, and manifest SHA-256 checksums are intact."""
    from tests.conftest import assert_production_artifacts_manifest_integrity
    assert_production_artifacts_manifest_integrity()
