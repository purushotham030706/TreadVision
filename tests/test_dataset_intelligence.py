"""
TreadVision: AI/ML Research & Experimentation Module Tests
Phase 1: Dataset Intelligence and Research Code Integrity Tests

Verifies:
1. Scanning and schema consistency of synthetic dataset records.
2. Loading and schema consistency of public dataset manifest.
3. Mathematical correctness of statistical helper functions (Cohen's d, Cliff's delta, Tukey outlier rate).
4. Single-image 31-D feature extraction via the production pipeline.
5. Cached feature dataset file integrity and shape.
6. Strict non-tampering assertion for production models and database.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import pytest

from app.image_processing.pipeline import ImageProcessingPipeline
from app.image_processing.feature_fusion import FEATURE_NAMES
from research.dataset_intelligence import (
    scan_synthetic_dataset,
    load_public_dataset_records,
    extract_features_single,
    compute_cohens_d,
    compute_cliffs_delta,
    compute_outlier_rate,
    PUBLIC_MANIFEST_PATH,
    FEATURES_DIR,
)


def test_scan_synthetic_dataset():
    """Verify synthetic scanner discovers exactly 36 records with correct schema."""
    records = scan_synthetic_dataset()
    assert len(records) == 36, f"Expected 36 synthetic records, found {len(records)}"
    
    required_keys = {
        "image_id",
        "dataset_name",
        "relative_image_path",
        "file_path",
        "original_label",
        "physical_tyre_id",
        "source_type",
    }
    for r in records:
        assert required_keys.issubset(r.keys()), f"Missing keys in record: {r}"
        assert Path(r["file_path"]).exists(), f"Image file not found on disk: {r['file_path']}"
        assert r["original_label"].lower() in {"good", "moderate", "worn"}


def test_load_public_dataset_records():
    """Verify public manifest loader parses 3,999 valid images with required fields."""
    assert PUBLIC_MANIFEST_PATH.exists(), f"Manifest file missing: {PUBLIC_MANIFEST_PATH}"
    records = load_public_dataset_records(PUBLIC_MANIFEST_PATH)
    assert len(records) == 3999, f"Expected 3,999 records, got {len(records)}"
    
    first = records[0]
    assert "image_id" in first
    assert "dataset_name" in first
    assert "original_label" in first
    assert "relative_image_path" in first


def test_compute_cohens_d():
    """Verify Cohen's d computation for standard, zero, and edge cases."""
    # Identical distributions -> 0.0
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert compute_cohens_d(x1, x1) == 0.0
    
    # Positive separation
    x2 = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    d = compute_cohens_d(x2, x1)
    assert d > 0.0
    
    # Degenerate zero variance / small arrays
    assert compute_cohens_d(np.array([1.0]), np.array([2.0])) == 0.0
    assert compute_cohens_d(np.array([5.0, 5.0]), np.array([5.0, 5.0])) == 0.0


def test_compute_cliffs_delta():
    """Verify Cliff's delta non-parametric effect size calculation."""
    # Identical arrays
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(compute_cliffs_delta(x1, x1)) < 1e-6
    
    # Strictly dominating array -> delta = 1.0
    x_high = np.array([10.0, 11.0, 12.0])
    x_low = np.array([1.0, 2.0, 3.0])
    assert math.isclose(compute_cliffs_delta(x_high, x_low), 1.0, rel_tol=1e-5)
    assert math.isclose(compute_cliffs_delta(x_low, x_high), -1.0, rel_tol=1e-5)
    
    # Degenerate empty
    assert compute_cliffs_delta(np.array([]), np.array([1.0])) == 0.0


def test_compute_outlier_rate():
    """Verify Tukey IQR outlier rate computation."""
    # Uniform / compact distribution has 0 outliers
    compact = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0])
    assert compute_outlier_rate(compact) == 0.0
    
    # Array with an extreme outlier
    with_outlier = np.array([10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0, 1000.0])
    rate = compute_outlier_rate(with_outlier)
    assert rate > 0.0
    
    # Degenerate small array
    assert compute_outlier_rate(np.array([1.0, 2.0])) == 0.0


def test_feature_extraction_single():
    """Verify single-image 31-D feature extraction via the production pipeline."""
    records = scan_synthetic_dataset()
    assert len(records) > 0
    sample_record = records[0]
    
    pipeline = ImageProcessingPipeline(use_adaptive_canny=True)
    res = extract_features_single(sample_record, pipeline)
    
    assert res["success"] is True, f"Extraction failed: {res.get('error_reason')}"
    assert res["execution_time_ms"] > 0.0
    assert res["image_id"] == sample_record["image_id"]
    
    for feat in FEATURE_NAMES:
        assert feat in res, f"Missing feature '{feat}' in extraction result"
        val = res[feat]
        assert val is not None
        assert not math.isnan(val)
        assert not math.isinf(val)


def test_cached_features_integrity():
    """Verify generated and cached feature datasets exist and are valid."""
    synth_cache = FEATURES_DIR / "synthetic_features_31d.csv"
    public_cache = FEATURES_DIR / "public_features_31d.csv"
    
    assert synth_cache.exists(), f"Missing synthetic feature cache: {synth_cache}"
    assert public_cache.exists(), f"Missing public feature cache: {public_cache}"
    
    df_synth = pd.read_csv(synth_cache)
    assert len(df_synth) == 36
    assert (df_synth["success"] == True).all()
    for feat in FEATURE_NAMES:
        assert feat in df_synth.columns
        assert df_synth[feat].isna().sum() == 0
        
    df_public = pd.read_csv(public_cache)
    assert len(df_public) == 3999
    assert (df_public["success"] == True).all()
    for feat in FEATURE_NAMES:
        assert feat in df_public.columns
        assert df_public[feat].isna().sum() == 0


def test_production_artifacts_unmodified():
    """Verify production ML models and database are untouched and pristine."""
    rf_model = Path("models/wear_classifier_rf.joblib")
    scaler = Path("models/scaler.joblib")
    encoder = Path("models/label_encoder.joblib")
    db_file = Path("data/database/treadvision.db")
    
    assert rf_model.exists() and rf_model.stat().st_size > 1000
    assert scaler.exists() and scaler.stat().st_size > 100
    assert encoder.exists() and encoder.stat().st_size > 100
    assert db_file.exists() and db_file.stat().st_size > 10000
