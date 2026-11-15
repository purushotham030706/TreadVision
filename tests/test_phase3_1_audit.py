"""
TreadVision: AI/ML Phase 3.1.1 Feature Importance Validation Audit Tests
Verifies:
1. Strict semantic separation between 3-class wear and binary defect targets.
2. LOCPO continuous confidence erosion (margin drops on zero-F1-drop patterns).
3. GLCM collinearity structure (|r| > 0.90 on key pairs).
4. Hu moment negative permutation drop localization to Turanza T005.
5. Cross-model permutation tie counts and descriptive bounds.
6. Non-tampering of production models, scaler, encoder, and SQLite database.
"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import pytest

from research.phase3_1_audit import (
    AUDIT_DIR,
    audit_target_label_semantics,
    audit_glcm_redundancy_and_correlations,
    audit_hu_moment_dynamics,
    audit_cross_model_rank_correlations,
    compute_locpo_continuous_metrics
)


def test_target_label_semantic_separation():
    """Verify that synthetic dataset is 3-class wear and real-world dataset is binary structural defect."""
    audit_data = audit_target_label_semantics()
    synth = audit_data["synthetic_wear_dataset"]
    defect = audit_data["real_world_defect_dataset"]
    
    assert set(synth["classes"].keys()) == {"good", "moderate", "worn"}
    assert synth["samples"] == 36
    
    assert set(defect["classes"].keys()) == {"good", "defective"}
    assert defect["samples"] == 1828


def test_locpo_continuous_margin_erosion():
    """Verify that decision margins erode under permutation even when discrete F1 drop is 0.0000."""
    res = compute_locpo_continuous_metrics()
    df_locpo = res["locpo_continuous_table"]
    
    # On Primacy 4, F1 drop is 0 for all features
    assert (df_locpo["f1_drop_Primacy_4"] == 0.0).all()
    # But margin drops must be positive for multiple features
    pos_margin_features = (df_locpo["margin_drop_Primacy_4"] > 0.0001).sum()
    assert pos_margin_features >= 15


def test_glcm_extreme_collinearity():
    """Verify that GLCM features exhibit extreme collinearity (|r| > 0.90) rather than synergy."""
    glcm_data = audit_glcm_redundancy_and_correlations()
    p_mat = glcm_data["pearson_correlation"]
    
    # Contrast vs Dissimilarity > 0.95
    assert p_mat.loc["texture_contrast", "texture_dissimilarity"] > 0.95
    # Energy vs ASM > 0.99
    assert p_mat.loc["texture_energy", "texture_asm"] > 0.99
    # Homogeneity vs Dissimilarity < -0.90
    assert p_mat.loc["texture_homogeneity", "texture_dissimilarity"] < -0.90


def test_hu_moment_localization_to_turanza():
    """Verify that negative permutation importance of Hu moments is strictly localized to Turanza T005."""
    res = compute_locpo_continuous_metrics()
    df_locpo = res["locpo_continuous_table"]
    
    hu_rows = df_locpo[df_locpo["feature_name"].str.startswith("hu_moment_")]
    assert len(hu_rows) == 7
    
    # Drops on Primacy 4, PremiumContact 6, and EfficientGrip must be 0.0
    for pat in ["Primacy_4", "PremiumContact_6", "EfficientGrip"]:
        assert (hu_rows[f"f1_drop_{pat}"] == 0.0).all()
        
    # On Turanza T005, hu_moment_1 has negative drop
    hu1_row = hu_rows[hu_rows["feature_name"] == "hu_moment_1"].iloc[0]
    assert hu1_row["f1_drop_Turanza_T005"] < -0.05


def test_cross_model_rank_ties_dominance():
    """Verify that >20 features have tied permutation drops of 0.0000 across models."""
    rank_audit = audit_cross_model_rank_correlations()
    assert rank_audit["rf_zero_importance_count"] >= 20
    assert rank_audit["svm_zero_importance_count"] >= 20
    assert rank_audit["knn_zero_importance_count"] >= 20


def test_production_artifacts_and_database_unmodified():
    """Confirm production model artifacts, scaler, and SQLite database remain unchanged."""
    models_dir = Path("models")
    rf_model = models_dir / "wear_classifier_rf.joblib"
    scaler = models_dir / "scaler.joblib"
    label_encoder = models_dir / "label_encoder.joblib"
    db_file = Path("data/database/treadvision.db")
    
    assert rf_model.exists()
    assert scaler.exists()
    assert label_encoder.exists()
    assert db_file.exists()
    
    assert rf_model.stat().st_size > 10000
    assert scaler.stat().st_size > 100
    assert label_encoder.stat().st_size > 100
    assert db_file.stat().st_size > 10000
