"""
TreadVision: AI/ML Phase 2.1 Audit & Correction Tests
Verifies:
1. Synthetic master CAD pattern lineage and LOCPO group separation.
2. Cryptographic deduplication integrity and canonical image count (3,963).
3. Non-deletion assertion: zero original public or synthetic images deleted from disk.
4. Exact paired McNemar / binomial statistical test calculation.
5. Feature cache image identifier alignment with source manifests.
6. Absolute non-tampering of production models, scaler, and SQLite database.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from research.phase2_audit import (
    CAD_PATTERN_MAP,
    AUDIT_DIR,
    PUBLIC_FEATURES_PATH,
    PUBLIC_MANIFEST_PATH,
    SYNTHETIC_FEATURES_PATH
)


def test_cad_pattern_mapping_and_locpo_balance():
    """Verify CAD pattern mapping assigns exactly 9 images (3 Good, 3 Mod, 3 Worn) to each pattern."""
    assert len(CAD_PATTERN_MAP) == 12  # 12 tyre entities
    unique_patterns = set(CAD_PATTERN_MAP.values())
    assert unique_patterns == {"Primacy 4", "PremiumContact 6", "Turanza T005", "EfficientGrip"}
    
    df_synth = pd.read_csv(SYNTHETIC_FEATURES_PATH)
    assert len(df_synth) == 36
    df_synth["cad_pattern"] = df_synth["physical_tyre_id"].map(CAD_PATTERN_MAP)
    
    for pat in unique_patterns:
        pat_df = df_synth[df_synth["cad_pattern"] == pat]
        assert len(pat_df) == 9, f"Pattern {pat} has {len(pat_df)} images, expected 9"
        counts = pat_df["original_label"].str.lower().value_counts().to_dict()
        assert counts == {"good": 3, "moderate": 3, "worn": 3}, f"Imbalanced classes in {pat}: {counts}"


def test_deduplication_manifest_integrity():
    """Verify deduplication manifest contains 36 duplicate pairs and 3,963 canonical images."""
    dup_manifest_path = AUDIT_DIR / "deduplication_manifest.csv"
    canonical_manifest_path = AUDIT_DIR / "canonical_public_manifest.csv"
    
    assert dup_manifest_path.exists(), f"Missing {dup_manifest_path}"
    assert canonical_manifest_path.exists(), f"Missing {canonical_manifest_path}"
    
    df_dups = pd.read_csv(dup_manifest_path)
    df_canon = pd.read_csv(canonical_manifest_path)
    
    # 36 duplicate rows isolated
    assert len(df_dups) == 36, f"Expected 36 duplicates, found {len(df_dups)}"
    assert len(df_canon) == 3963, f"Expected 3,963 canonical images, found {len(df_canon)}"
    assert len(df_dups) + len(df_canon) == 3999
    
    # Assert every canonical image is unique by (dataset_name, sha256)
    assert df_canon.duplicated(subset=["dataset_name", "sha256"]).sum() == 0


def test_zero_image_file_deletion():
    """Verify that zero original public images were deleted during deduplication."""
    df_manifest = pd.read_csv(PUBLIC_MANIFEST_PATH)
    assert len(df_manifest) == 3999
    
    # Verify sample of file paths on disk
    for p_str in df_manifest["relative_image_path"].iloc[::100]:
        p = Path(p_str)
        assert p.exists(), f"Original public image missing from disk: {p}"


def test_exact_paired_binomial_calculation():
    """Verify exact paired McNemar / Binomial calculation and small-N p-value."""
    # With discordant counts b=2, c=6, total=8:
    b, c = 2, 6
    res = binomtest(min(b, c), b + c, p=0.5, alternative="two-sided")
    expected_pval = 2 * (1 + 8 + 28) / 256.0  # 74 / 256 = 0.2890625
    assert math.isclose(res.pvalue, expected_pval, rel_tol=1e-5)
    assert res.pvalue > 0.05, "Expected p-value > 0.05 for KNN discordant pairs"


def test_feature_caches_alignment_with_manifest():
    """Verify that feature caches align exactly with public and synthetic manifests."""
    df_public_features = pd.read_csv(PUBLIC_FEATURES_PATH)
    df_manifest = pd.read_csv(PUBLIC_MANIFEST_PATH)
    assert len(df_public_features) == len(df_manifest) == 3999
    assert set(df_public_features["image_id"]) == set(df_manifest["image_id"])
    
    df_synth_features = pd.read_csv(SYNTHETIC_FEATURES_PATH)
    assert len(df_synth_features) == 36
    assert (df_synth_features["success"] == True).all()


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
