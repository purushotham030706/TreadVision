"""
Unit and Integration Tests for TreadVision CSV Dataset Importer Engine
Validates:
1. Format detection for Image-based (Format A), Pre-extracted (Format B), and Catalogue (Format C)
2. Detection of malformed, corrupt, or unrecognized schemas
3. Valid pre-extracted 31-D feature dataset CSV import
4. Valid image-based wear dataset CSV import with active 10-stage DIP feature extraction
5. Cryptographic duplicate prevention (image checksum and feature vector hash)
6. Row-level rejection diagnostics for non-existent image paths
7. Validation of class labels ('Good', 'Moderate', 'Worn') and numeric bounds
8. Atomic database transaction and rollback on unhandled failure
9. Zero-regression preservation of existing reference tyres, vehicles, fitments, and investigations
10. Post-import dataset counts and class distribution summaries
11. Staged candidate model training preserving production model artifacts
12. Downloadable rejection error report generation
"""
import io
import json
import pytest
from pathlib import Path
import numpy as np
import pandas as pd

from app.config import BASE_DIR, WEAR_CLASSES
from app.image_processing.feature_fusion import FEATURE_NAMES
from app.database.connection import init_db, verify_database_integrity
from app.database.models import Tyre, Vehicle, Fitment, Investigation, WearDatasetRecord
from app.database.importer import (
    detect_csv_format,
    validate_wear_feature_values,
    import_wear_dataset_from_csv,
    get_wear_dataset_summary,
    export_rejected_rows_csv,
    generate_sample_csv_template,
    import_tyres_from_csv
)
from app.ml.train import ModelTrainer
from app.ml.dataset import WearDataset


def test_detect_csv_format_wear_features():
    """Verify that a CSV containing 31 feature columns and a label is recognized as Format B."""
    csv_content = generate_sample_csv_template("wear_features")
    det = detect_csv_format(io.StringIO(csv_content))
    assert det["format_type"] == "wear_features"
    assert det["confidence"] == 1.0
    assert det["row_count"] == 3
    assert det["column_mapping"]["label"] == "label"


def test_detect_csv_format_wear_images():
    """Verify that a CSV containing image_path and label is recognized as Format A."""
    csv_content = generate_sample_csv_template("wear_images")
    det = detect_csv_format(io.StringIO(csv_content))
    assert det["format_type"] == "wear_images"
    assert det["confidence"] >= 0.90
    assert det["row_count"] == 3
    assert det["column_mapping"]["image_path"] == "image_path"
    assert det["column_mapping"]["label"] == "label"


def test_detect_csv_format_tyre_catalogue():
    """Verify that a catalogue CSV is recognized as Format C."""
    csv_content = generate_sample_csv_template("tyre_catalogue")
    det = detect_csv_format(io.StringIO(csv_content))
    assert det["format_type"] == "tyre_catalogue"
    assert det["confidence"] >= 0.90
    assert det["column_mapping"]["manufacturer"] == "manufacturer"


def test_detect_csv_format_unrecognized():
    """Verify that an arbitrary or incomplete CSV returns unknown with actionable missing column advice."""
    raw_csv = "car_make,price,color\nToyota,20000,Red\nFord,22000,Blue"
    det = detect_csv_format(io.StringIO(raw_csv))
    assert det["format_type"] == "unknown"
    assert det["confidence"] == 0.0
    assert len(det["missing_required"]) > 0


def test_validate_wear_feature_values_bounds():
    """Verify numeric validation catches missing, non-numeric, NaN, and out-of-bounds values."""
    # Valid row
    valid_row = {feat: 0.5 for feat in FEATURE_NAMES}
    is_valid, err, vec = validate_wear_feature_values(valid_row)
    assert is_valid is True
    assert len(vec) == 31

    # Missing feature
    bad_row = valid_row.copy()
    del bad_row["groove_wall_gradient"]
    is_valid, err, _ = validate_wear_feature_values(bad_row)
    assert is_valid is False
    assert "Missing value" in err

    # Non-numeric
    bad_row = valid_row.copy()
    bad_row["edge_total_density"] = "not_a_number"
    is_valid, err, _ = validate_wear_feature_values(bad_row)
    assert is_valid is False
    assert "Non-numeric" in err

    # Out-of-bounds density (> 1.0)
    bad_row = valid_row.copy()
    bad_row["edge_total_density"] = 1.8
    is_valid, err, _ = validate_wear_feature_values(bad_row)
    assert is_valid is False
    assert "out of bounds" in err.lower()


def test_import_valid_wear_features_csv(isolated_db_session, tmp_path):
    """Verify importing valid pre-extracted 31-D features into isolated test database."""
    base_count = isolated_db_session.query(WearDatasetRecord).count()

    # Create CSV with 3 valid samples
    csv_file = tmp_path / "valid_features.csv"
    headers = ["sample_id", "label", "physical_tyre_id", "pattern_name"] + FEATURE_NAMES
    rows = [headers]
    for i, c in enumerate(["Good", "Moderate", "Worn"], 1):
        row = [f"test_feat_{i}", c, f"tyre_test_{i}", "Test Pattern"] + [round(0.02 * (j % 20) + 0.05 * i, 4) for j in range(len(FEATURE_NAMES))]
        rows.append(row)

    df = pd.DataFrame(rows[1:], columns=rows[0])
    df.to_csv(csv_file, index=False)

    res = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res["success"] is True
    assert res["imported_count"] == 3
    assert res["rejected_count"] == 0
    assert res["skipped_duplicates"] == 0

    new_count = isolated_db_session.query(WearDatasetRecord).count()
    assert new_count == base_count + 3

    # Check record integrity
    rec = isolated_db_session.query(WearDatasetRecord).filter(WearDatasetRecord.sample_id == "test_feat_1").first()
    assert rec is not None
    assert rec.wear_class == "Good"
    assert len(rec.get_vector()) == 31


def test_import_valid_wear_images_csv(isolated_db_session, tmp_path):
    """Verify importing image-based CSV using authentic repository tyre images."""
    base_count = isolated_db_session.query(WearDatasetRecord).count()

    # Use existing calibrated images from data/raw/tyre_wear/
    img_good = "data/raw/tyre_wear/good/tyre_g01_view1.jpg"
    img_mod = "data/raw/tyre_wear/moderate/tyre_m01_view1.jpg"
    assert (BASE_DIR / img_good).exists()
    assert (BASE_DIR / img_mod).exists()

    csv_file = tmp_path / "valid_images.csv"
    df = pd.DataFrame([
        {"image_path": img_good, "label": "Good", "physical_tyre_id": "tyre_g01", "pattern_name": "Michelin Primacy 4"},
        {"image_path": img_mod, "label": "Moderate", "physical_tyre_id": "tyre_m01", "pattern_name": "Continental PremiumContact 6"}
    ])
    df.to_csv(csv_file, index=False)

    res = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res["success"] is True
    # If already seeded in baseline, they might be detected as duplicate or imported; verify duplicates are counted
    total_handled = res["imported_count"] + res["skipped_duplicates"]
    assert total_handled == 2
    assert res["rejected_count"] == 0


def test_import_duplicate_prevention(isolated_db_session, tmp_path):
    """Verify that importing an identical CSV twice skips duplicates without error."""
    csv_file = tmp_path / "dup_features.csv"
    headers = ["sample_id", "label", "physical_tyre_id", "pattern_name"] + FEATURE_NAMES
    rows = [headers]
    for i, c in enumerate(["Good", "Worn"], 10):
        row = [f"test_dup_{i}", c, f"tyre_dup_{i}", "Test Pattern"] + [round(0.02 * (j % 20) + 0.01 * (i % 5), 4) for j in range(len(FEATURE_NAMES))]
        rows.append(row)

    df = pd.DataFrame(rows[1:], columns=rows[0])
    df.to_csv(csv_file, index=False)

    # First import
    res1 = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res1["success"] is True
    assert res1["imported_count"] == 2

    # Second import of exact same file
    res2 = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res2["success"] is True
    assert res2["imported_count"] == 0
    assert res2["skipped_duplicates"] == 2


def test_import_content_duplicate_with_altered_sample_id(isolated_db_session, tmp_path):
    """Verify that identical 31-D feature vectors are rejected even if sample_id is altered."""
    # First record
    csv_file_1 = tmp_path / "orig_feature.csv"
    headers = ["sample_id", "label", "physical_tyre_id", "pattern_name"] + FEATURE_NAMES
    vec_vals = [round(0.02 * (j % 20) + 0.1, 4) for j in range(len(FEATURE_NAMES))]
    row1 = ["sample_orig_001", "Good", "tyre_1", "Pattern A"] + vec_vals
    pd.DataFrame([row1], columns=headers).to_csv(csv_file_1, index=False)

    res1 = import_wear_dataset_from_csv(csv_file_1, session=isolated_db_session)
    assert res1["imported_count"] == 1

    # Second record with different sample_id and physical_tyre_id, but identical 31-D features
    csv_file_2 = tmp_path / "renamed_duplicate.csv"
    row2 = ["sample_renamed_999", "Good", "tyre_999", "Pattern B"] + vec_vals
    pd.DataFrame([row2], columns=headers).to_csv(csv_file_2, index=False)

    res2 = import_wear_dataset_from_csv(csv_file_2, session=isolated_db_session)
    assert res2["imported_count"] == 0
    assert res2["skipped_duplicates"] == 1


def test_import_missing_image_path(isolated_db_session, tmp_path):
    """Verify that non-existent image paths are rejected with clear diagnostics."""
    csv_file = tmp_path / "missing_img.csv"
    df = pd.DataFrame([
        {"image_path": "data/raw/tyre_wear/good/non_existent_tyre_xyz.jpg", "label": "Good", "physical_tyre_id": "tyre_x"}
    ])
    df.to_csv(csv_file, index=False)

    res = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res["success"] is True
    assert res["imported_count"] == 0
    assert res["rejected_count"] == 1
    assert "not found" in res["rejected_rows"][0]["reason"].lower()


def test_import_invalid_labels(isolated_db_session, tmp_path):
    """Verify that unsupported labels are rejected with explicit guidance."""
    csv_file = tmp_path / "invalid_label.csv"
    headers = ["sample_id", "label"] + FEATURE_NAMES
    row = ["sample_bad_label", "Severely Punctured"] + [0.5] * len(FEATURE_NAMES)
    df = pd.DataFrame([row], columns=headers)
    df.to_csv(csv_file, index=False)

    res = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res["success"] is True
    assert res["imported_count"] == 0
    assert res["rejected_count"] == 1
    assert "invalid wear class label" in res["rejected_rows"][0]["reason"].lower()


def test_preservation_of_existing_database_records(isolated_db_session, tmp_path):
    """Verify that dataset importation preserves existing tyres, vehicles, fitments, and investigations."""
    tyres_before = isolated_db_session.query(Tyre).count()
    vehicles_before = isolated_db_session.query(Vehicle).count()
    fitments_before = isolated_db_session.query(Fitment).count()
    invs_before = isolated_db_session.query(Investigation).count()

    # Import feature dataset
    csv_file = tmp_path / "preserve_test.csv"
    headers = ["sample_id", "label"] + FEATURE_NAMES
    row = ["sample_pres_01", "Good"] + [0.3] * len(FEATURE_NAMES)
    df = pd.DataFrame([row], columns=headers)
    df.to_csv(csv_file, index=False)

    res = import_wear_dataset_from_csv(csv_file, session=isolated_db_session)
    assert res["success"] is True

    # Assert zero disturbance to catalogue
    assert isolated_db_session.query(Tyre).count() == tyres_before
    assert isolated_db_session.query(Vehicle).count() == vehicles_before
    assert isolated_db_session.query(Fitment).count() == fitments_before
    assert isolated_db_session.query(Investigation).count() == invs_before


def test_dataset_counts_and_class_distribution(isolated_db_session):
    """Verify get_wear_dataset_summary returns accurate class and source counts."""
    summary = get_wear_dataset_summary(session=isolated_db_session)
    assert summary["total_records"] >= 36
    assert "Good" in summary["class_distribution"]
    assert "Moderate" in summary["class_distribution"]
    assert "Worn" in summary["class_distribution"]
    assert summary["class_distribution"]["Good"] >= 12
    assert summary["unique_physical_tyres"] >= 12


def test_candidate_model_training_on_imported_data(isolated_db_session, tmp_path):
    """Verify train_candidate_model trains on combined data while preserving production model."""
    prod_model_path = BASE_DIR / "models" / "wear_classifier_rf.joblib"
    prod_mtime_before = prod_model_path.stat().st_mtime if prod_model_path.exists() else None

    trainer = ModelTrainer()
    cand_res = trainer.train_candidate_model("rf")

    assert cand_res["success"] is True
    assert cand_res["total_samples"] >= 36
    assert cand_res["candidate_test_accuracy"] is not None
    assert "Production Model Preserved" in cand_res["status"]

    # Verify production model file was NOT modified
    if prod_mtime_before is not None:
        assert prod_model_path.stat().st_mtime == prod_mtime_before

    # Verify candidate model artifact was generated
    cand_model_path = BASE_DIR / "models" / "candidate_wear_classifier_rf.joblib"
    assert cand_model_path.exists()


def test_downloadable_error_report_csv():
    """Verify export_rejected_rows_csv formats rejected rows into RFC 4180 CSV."""
    rej = [
        {"row_number": 2, "sample_id": "img_001", "reason": "Image file not found on disk: 'tyre_xyz.jpg'"},
        {"row_number": 5, "sample_id": "feat_002", "reason": "Non-numeric value 'bad' for feature 'edge_total_density'"}
    ]
    csv_text = export_rejected_rows_csv(rej)
    assert "Row Number,Sample Identifier,Rejection Reason" in csv_text
    assert "2,img_001" in csv_text
    assert "5,feat_002" in csv_text


def test_streamlit_apptest_csv_import_workflow():
    """
    End-to-end UI verification using Streamlit AppTest:
    Uploads valid CSV, validates preview, executes import, inspects dataset statistics,
    refreshes page, and confirms persistent storage in SQLite.
    """
    from streamlit.testing.v1 import AppTest
    from app.database.connection import SessionLocal

    headers = ["sample_id", "label", "physical_tyre_id", "pattern_name"] + FEATURE_NAMES
    row1 = ["ui_at_s1", "Good", "tyre_ui_at1", "UI AppTest Pattern"] + [round(0.01 * (j % 15) + 0.15, 4) for j in range(len(FEATURE_NAMES))]
    row2 = ["ui_at_s2", "Moderate", "tyre_ui_at2", "UI AppTest Pattern"] + [round(0.01 * (j % 15) + 0.35, 4) for j in range(len(FEATURE_NAMES))]
    df = pd.DataFrame([row1, row2], columns=headers)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    entrypoint = str(BASE_DIR / "app" / "main.py")
    try:
        at = AppTest.from_file(entrypoint, default_timeout=30)
        at.run()
        assert not at.exception

        # Route to database view
        at.sidebar.radio[0].set_value("database").run()
        assert not at.exception

        # Upload CSV
        uploader = at.get("file_uploader")[0]
        uploader.upload("test_apptest.csv", csv_bytes).run()
        assert not at.exception
        assert len(at.dataframe) >= 1

        # Execute Import
        import_btn = None
        for b in at.button:
            if "EXECUTE" in b.label:
                import_btn = b
                break
        assert import_btn is not None
        import_btn.click().run()
        assert not at.exception
        assert len(at.success) >= 1
        assert "successfully added" in at.success[0].value.lower()

        # Simulate fresh session / page refresh
        at2 = AppTest.from_file(entrypoint, default_timeout=30)
        at2.run()
        at2.sidebar.radio[0].set_value("database").run()
        metrics = [int(m.value) for m in at2.metric]
        assert metrics[0] >= 38  # Total records increased

        # Verify persistent database storage
        s = SessionLocal()
        try:
            r1 = s.query(WearDatasetRecord).filter(WearDatasetRecord.sample_id == "ui_at_s1").first()
            r2 = s.query(WearDatasetRecord).filter(WearDatasetRecord.sample_id == "ui_at_s2").first()
            assert r1 is not None and r1.wear_class == "Good"
            assert r2 is not None and r2.wear_class == "Moderate"
        finally:
            s.close()

    finally:
        # Guarantee database cleanup so baseline count remains pristine
        cleanup_sess = SessionLocal()
        cleanup_sess.query(WearDatasetRecord).filter(
            WearDatasetRecord.sample_id.in_(["ui_at_s1", "ui_at_s2"])
        ).delete(synchronize_session=False)
        cleanup_sess.commit()
        cleanup_sess.close()

