"""
Phase 3 Stabilization & Governance Regression Tests for TreadVision.
Covers:
  - End-to-end RF/SVM/KNN compatibility matrix & legacy provenance enforcement
  - Zero silent loading/substitution of legacy biased-dataset SVM/KNN weights
  - Unified models/metrics_rf.json v3.0 schema & invalid pooled CI removal
  - UI 31-D synchronization & Streamlit AppTest smoke verification on isolated DB
"""
import json
from pathlib import Path
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.config import BASE_DIR, MODELS_DIR
from app.image_processing.feature_fusion import FEATURE_NAMES
from app.ml.inference import WearInferenceEngine


def test_compatibility_matrix_governance():
    """Verify RF is AVAILABLE while legacy biased SVM and KNN are UNAVAILABLE."""
    engine = WearInferenceEngine()
    matrix = engine.get_compatibility_matrix()

    assert set(matrix.keys()) == {"rf", "svm", "knn"}

    rf = matrix["rf"]
    assert rf["status"] == "AVAILABLE"
    assert rf["usable"] is True
    assert rf["extractor_feature_count"] == 31
    assert rf["expected_input_features"] == 31
    assert rf["scaler_feature_count"] == 31
    assert rf["feature_ordering_match"] is True
    assert rf["label_encoder_compatible"] is True
    assert rf["provenance_compatible"] is True

    for legacy_key in ("svm", "knn"):
        entry = matrix[legacy_key]
        assert entry["status"] == "UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH"
        assert entry["usable"] is False
        assert entry["provenance_compatible"] is False
        assert entry["expected_input_features"] == 31
        assert entry["scaler_feature_count"] == 31
        assert entry["historical_metrics"] is not None


def test_no_silent_legacy_loading_or_substitution():
    """Verify requesting legacy SVM/KNN neither loads legacy weights nor silently substitutes RF."""
    rf_engine = WearInferenceEngine()
    assert rf_engine.is_model_trained() is True
    assert rf_engine.model_type == "rf"

    for legacy_model in ("svm", "knn"):
        eng = WearInferenceEngine(preferred_model=legacy_model)
        assert eng.is_model_trained() is False
        assert eng.model_type == "none"
        res = eng.predict(np.zeros(len(FEATURE_NAMES), dtype=np.float64))
        assert res["is_fallback"] is True
        assert res["compatibility_status"] == "FALLBACK"
        assert "Deterministic CV Feature Engine" in res["engine"]


def test_unified_metrics_rf_schema_and_no_pooled_ci():
    """Verify models/metrics_rf.json uses unified v3.0 schema without invalid pooled Wilson CIs."""
    metrics_path = MODELS_DIR / "metrics_rf.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert data.get("schema_version") == "3.0"
    for required_section in (
        "model_configuration",
        "dataset_provenance",
        "primary_holdout",
        "repeated_grouped_cv",
        "locpo",
        "confidence_intervals",
    ):
        assert required_section in data

    # Backward-compatible top-level summary fields for UI & ModelTrainer
    assert data["feature_dimension"] == 31
    assert data["feature_names"] == FEATURE_NAMES
    assert data["primary_holdout"]["accuracy"] == data["test_accuracy"] == data["accuracy"]

    # Invalid pooled repeated-CV Wilson CI fields must remain absent
    assert "pooled_wilson_ci_95" not in data["repeated_grouped_cv"]
    assert "pooled_accuracy" not in data["repeated_grouped_cv"]
    assert "pooled_repeated_cv_wilson_ci_95" not in data["confidence_intervals"]


def test_ui_31d_synchronization_strings():
    """Ensure Home, Analyzer, Components, and Database View reflect 31-D and live unbiased metrics."""
    ui_dir = BASE_DIR / "app" / "ui"
    home_src = (ui_dir / "home.py").read_text(encoding="utf-8")
    analyzer_src = (ui_dir / "analyzer.py").read_text(encoding="utf-8")
    comp_src = (ui_dir / "components.py").read_text(encoding="utf-8")
    db_src = (ui_dir / "database_view.py").read_text(encoding="utf-8")

    assert "25 deterministic" not in home_src
    assert "31 deterministic" in home_src

    assert "25 normalized" not in analyzer_src
    assert "31 normalized" in analyzer_src
    assert "WEAR_DATA_UNBIASED_DIR" in analyzer_src
    assert "get_compatibility_matrix" in analyzer_src

    assert "Wear-Specific Relief (6)" in comp_src
    assert "groove_wall_gradient" in comp_src

    assert "Inner Group CV: <strong>96.30%</strong>" not in db_src
    assert "metrics_rf.json" in db_src


def test_streamlit_apptest_smoke_home_analyzer_database(isolated_app_db):
    """Verify Streamlit app boots and renders Overview, Analyzer, and Database pages cleanly."""
    at = AppTest.from_file(str(BASE_DIR / "app" / "main.py"))
    at.run(timeout=30)
    assert not at.exception

    # Switch to Tread Analyzer via sidebar workflow selector
    at.sidebar.radio[0].set_value("analyzer").run(timeout=30)
    assert not at.exception

    # Switch to Tread Database via sidebar workflow selector
    at.sidebar.radio[0].set_value("database").run(timeout=30)
    assert not at.exception
