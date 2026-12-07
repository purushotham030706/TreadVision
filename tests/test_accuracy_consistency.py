"""
Regression Tests for TreadVision Accuracy, Vote-Share, and SSOT Metric Consistency.
Verifies:
  1. Single Source of Truth (app.ml.metrics_registry) matches models/metrics_rf.json & results/metrics.json
  2. RF predict_proba() tree-vote share is separated from model evaluation accuracy & calibrated confidence
  3. Experimental SVM/KNN benchmarks stay isolated from unavailable legacy production weights
  4. Batch extraction success rate (4,035/4,035 = 100.0%) is never conflated with wear classification accuracy
  5. ModelTrainer candidate comparison compares holdout-to-holdout with explicit protocol metadata
  6. UI modules label Ensemble Vote Share & SSOT evaluation figures cleanly
"""
import json
import math
import numpy as np
import pandas as pd

from app.config import BASE_DIR, MODELS_DIR, WEAR_DATA_UNBIASED_DIR
from app.image_processing.feature_fusion import FEATURE_NAMES
from app.ml.dataset import WearDataset
from app.ml.inference import WearInferenceEngine
from app.ml.metrics_registry import (
    get_production_evaluation_summary,
    get_score_interpretation,
    resolve_baseline_comparison,
)
from app.ml.train import ModelTrainer


def test_ssot_matches_artifacts():
    """Verify SSOT summary aligns identically with models/metrics_rf.json and results/metrics.json."""
    ssot = get_production_evaluation_summary()
    rf_json = json.loads((MODELS_DIR / "metrics_rf.json").read_text(encoding="utf-8"))
    res_json = json.loads((BASE_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))

    assert math.isclose(ssot["primary_holdout"]["accuracy"], rf_json["primary_holdout"]["accuracy"], abs_tol=1e-6)
    assert math.isclose(ssot["primary_holdout"]["accuracy"], res_json["primary_test_split"]["test_accuracy"], abs_tol=1e-6)
    assert math.isclose(ssot["repeated_grouped_cv"]["fold_mean_accuracy"], rf_json["repeated_grouped_cv"]["fold_mean_accuracy"], abs_tol=1e-6)
    assert math.isclose(ssot["repeated_grouped_cv"]["fold_mean_accuracy"], res_json["repeated_grouped_cv"]["fold_mean_accuracy"], abs_tol=1e-6)
    assert math.isclose(ssot["locpo"]["accuracy"], rf_json["locpo"]["accuracy"], abs_tol=1e-6)
    assert math.isclose(ssot["locpo"]["accuracy"], res_json["leave_one_pattern_out_cv"]["locpo_accuracy"], abs_tol=1e-6)

    assert ssot["total_samples"] == 36
    assert ssot["physical_tyres_count"] == 12
    assert ssot["wear_patterns_count"] == 4
    assert ssot["forensic_patterns_count"] == 6


def test_inference_exposes_uncalibrated_vote_share_metadata():
    """Verify inference outputs explicitly identify RF tree-vote shares vs heuristic fallback scores."""
    rf_engine = WearInferenceEngine()
    assert rf_engine.is_model_trained() is True
    assert rf_engine.model_type == "rf"

    pred = rf_engine.predict(np.zeros(len(FEATURE_NAMES), dtype=np.float64))
    assert pred["is_fallback"] is False
    assert "Tree-Vote Share" in pred["score_type"]
    assert "not a calibrated posterior probability" in pred["score_interpretation"]
    assert math.isclose(sum(pred["probabilities"].values()), 1.0, abs_tol=0.02)

    fb_engine = WearInferenceEngine(preferred_model="svm")
    assert fb_engine.is_model_trained() is False
    fb_pred = fb_engine.predict(np.zeros(len(FEATURE_NAMES), dtype=np.float64))
    assert fb_pred["is_fallback"] is True
    assert fb_pred["score_type"] == "Heuristic CV Rule Score"
    assert fb_pred["model_metrics"] is None


def test_batch_extraction_csv_counts_reconcile():
    """Verify actual 31-D extraction CSVs contain 4,035 / 4,035 valid rows with zero NaNs."""
    df_syn = pd.read_csv(BASE_DIR / "data" / "features" / "synthetic_features_31d.csv")
    df_pub = pd.read_csv(BASE_DIR / "data" / "features" / "public_features_31d.csv")
    assert len(df_syn) == 36
    assert len(df_pub) == 3999
    assert int(df_syn[FEATURE_NAMES].isna().sum().sum()) == 0
    assert int(df_pub[FEATURE_NAMES].isna().sum().sum()) == 0
    if "success" in df_syn.columns:
        assert bool(df_syn["success"].all()) is True
    if "success" in df_pub.columns:
        assert bool(df_pub["success"].all()) is True


def test_wear_dataset_defaults_to_unbiased_directory():
    """Verify WearDataset() defaults to data/raw/tyre_wear_unbiased when present."""
    ds = WearDataset()
    assert ds.data_dir == WEAR_DATA_UNBIASED_DIR
    recs = ds.scan_dataset()
    assert len(recs) == 36


def test_candidate_baseline_comparison_protocol(isolated_db_session, tmp_path):
    """Verify candidate baseline resolution keeps holdout-to-holdout alignment cleanly."""
    import shutil
    for fname in ("metrics_rf.json",):
        shutil.copy(MODELS_DIR / fname, tmp_path / fname)

    base = resolve_baseline_comparison(models_dir=tmp_path, model_type="rf")
    assert math.isclose(base["baseline_holdout_accuracy"], 1.0, abs_tol=1e-6)
    assert math.isclose(base["baseline_cv_mean"], 0.8778, abs_tol=1e-6)
    assert math.isclose(base["baseline_locpo_accuracy"], 0.9444, abs_tol=1e-6)
    assert "primary_holdout" in base["baseline_protocol"]

    trainer = ModelTrainer(models_dir=tmp_path)
    res = trainer.train_candidate_model(model_type="rf", session=isolated_db_session)
    assert res["success"] is True
    assert "baseline_protocol" in res
    assert "score_interpretation" in res
    assert "SVM" not in get_score_interpretation("rf")


def test_ui_distinguishes_vote_share_and_extraction_rate():
    """Verify UI modules use clear Ensemble Vote Share and SSOT evaluation labels."""
    analyzer_src = (BASE_DIR / "app" / "ui" / "analyzer.py").read_text(encoding="utf-8")
    db_src = (BASE_DIR / "app" / "ui" / "database_view.py").read_text(encoding="utf-8")

    assert "ENSEMBLE VOTE SHARE" in analyzer_src
    assert "CLASSIFICATION CONFIDENCE" not in analyzer_src
    assert "CLASS VOTE DISTRIBUTION (UNCALIBRATED)" in analyzer_src
    assert "Batch Feature Extraction Reliability" in analyzer_src
    assert "get_production_evaluation_summary" in db_src
