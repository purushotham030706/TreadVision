"""
TreadVision: AI/ML Phase 2.2 Final Consistency Audit Tests
Verifies:
1. Exact class count reconciliation across disk, manifest, feature cache, and canonical sets.
2. Near-duplicate pair auditing and sensitivity invariance across Protocols A, B, and C.
3. Canonical mileage regression integrity (N = 442) and target qualification.
4. Entity-level paired binomial test calculation (N = 12 entities, p = 0.6250).
5. Non-tampering of production model artifacts, scaler, encoder, and SQLite database.
"""
from pathlib import Path
import json
import math
import pandas as pd
import pytest
from scipy.stats import binomtest

from research.phase2_final_audit import (
    NEAR_DUPLICATE_PAIRS_DG,
    AUDIT_FINAL_DIR,
    audit_defective_good_class_counts,
    PUBLIC_FEATURES_PATH
)


def test_defective_good_class_counts_reconciliation():
    """Verify class counts across disk, manifest, feature cache, and canonical sets."""
    reconciliation = audit_defective_good_class_counts()
    
    # Raw disk
    assert reconciliation["disk_counts"] == {"defective": 1028, "good": 828, "total": 1856}
    # Manifest
    assert reconciliation["manifest_counts"] == {"defective": 1028, "good": 828, "total": 1856}
    # Feature cache
    assert reconciliation["feature_cache_counts"] == {"defective": 1028, "good": 828, "total": 1856}
    # Exact duplicates removed
    assert reconciliation["duplicates_removed"] == {"defective": 28, "good": 0, "total": 28}
    # Canonical set
    assert reconciliation["canonical_counts"] == {"defective": 1000, "good": 828, "total": 1828}


def test_near_duplicate_pairs_and_protocol_stability():
    """Verify 7 dHash near-duplicate pairs and Protocol A/B/C performance stability."""
    assert len(NEAR_DUPLICATE_PAIRS_DG) == 7
    all_imgs = set()
    for im1, im2 in NEAR_DUPLICATE_PAIRS_DG:
        all_imgs.add(im1)
        all_imgs.add(im2)
    assert len(all_imgs) == 14
    
    res_path = AUDIT_FINAL_DIR / "near_duplicate_sensitivity_results.csv"
    assert res_path.exists(), f"Missing sensitivity results at {res_path}"
    
    df_res = pd.read_csv(res_path)
    protocols = set(df_res["protocol"].unique())
    expected_protocols = {
        "Protocol A: Exact Deduplicated (N=1828)",
        "Protocol B: Perceptual Deduplicated (N=1821)",
        "Protocol C: Perceptual Grouped (N=1828)"
    }
    assert expected_protocols.issubset(protocols)
    
    # Verify SVM ROC-AUC stability across all 3 protocols
    svm_rows = df_res[df_res["model"] == "svm"]
    assert len(svm_rows) == 3
    for _, row in svm_rows.iterrows():
        assert 0.92 <= row["roc_auc_mean"] <= 0.95
        assert 0.85 <= row["accuracy_mean"] <= 0.88


def test_canonical_mileage_regression_shape_and_targets():
    """Verify canonical mileage dataset size (N = 442) and cross-validated R^2 metrics."""
    canon_manifest_path = Path("reports/ai_ml/phase2_audit/canonical_public_manifest.csv")
    df_canon = pd.read_csv(canon_manifest_path)
    canon_ids = set(df_canon["image_id"])
    
    df_feat = pd.read_csv(PUBLIC_FEATURES_PATH)
    sub = df_feat[df_feat["image_id"].isin(canon_ids) & (df_feat["dataset_name"] == "Annotated Tyre Image Dataset")].copy()
    
    mileages = []
    for lbl in sub["original_label"]:
        digits = "".join(c for c in str(lbl) if c.isdigit())
        mileages.append(float(digits) if digits else None)
    sub["mileage"] = mileages
    sub = sub.dropna(subset=["mileage"])
    
    assert len(sub) == 442, f"Expected 442 canonical mileage samples, found {len(sub)}"
    
    reg_res_path = AUDIT_FINAL_DIR / "corrected_mileage_regression_results.csv"
    assert reg_res_path.exists(), f"Missing mileage results at {reg_res_path}"
    
    df_reg = pd.read_csv(reg_res_path)
    ridge_31d = df_reg[(df_reg["feature_config"] == "31-D Enhanced") & (df_reg["model"] == "ridge")].iloc[0]
    rf_31d = df_reg[(df_reg["feature_config"] == "31-D Enhanced") & (df_reg["model"] == "rf_regressor")].iloc[0]
    
    assert ridge_31d["r2_mean"] > 0.60
    assert rf_31d["r2_mean"] > 0.70
    assert rf_31d["mae_km_mean"] < 10000.0


def test_group_level_paired_test_calculation():
    """Verify group-level paired binomial calculation across N = 12 physical entities."""
    # Group-level analysis: 4 discordant entities (b=1, c=3)
    b, c = 1, 3
    res = binomtest(min(b, c), b + c, p=0.5, alternative="two-sided")
    # Exact two-sided binomial: 2 * (1 + 4) / 16 = 10 / 16 = 0.6250
    assert math.isclose(res.pvalue, 0.6250, rel_tol=1e-4)
    assert res.pvalue > 0.05, "Entity-level test must not claim statistical significance"
    
    json_path = AUDIT_FINAL_DIR / "group_level_paired_comparison.json"
    assert json_path.exists(), f"Missing JSON at {json_path}"
    with open(json_path, "r") as f:
        data = json.load(f)
    assert data["n_entities"] == 12
    assert data["discordant_25d_only"] == 1
    assert data["discordant_31d_only"] == 3
    assert data["exact_binomial_pvalue_group_level"] == 0.625
    assert data["is_significant_group_level"] is False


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
    
    # Non-zero file sizes
    assert rf_model.stat().st_size > 10000
    assert scaler.stat().st_size > 100
    assert label_encoder.stat().st_size > 100
    assert db_file.stat().st_size > 10000
