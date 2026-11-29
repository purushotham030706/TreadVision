"""
Pytest configuration and isolated database/artifact verification helpers for TreadVision.
Ensures zero coupling with data/database/treadvision.db during all tests, including AppTest.
"""
import json
import hashlib
from pathlib import Path
import pytest
import joblib
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import BASE_DIR, MODELS_DIR
from app.database.connection import init_db
from app.database.seed_data import seed_database


@pytest.fixture(scope="function")
def isolated_engine(tmp_path):
    """Create an isolated, temporary SQLite database for each test."""
    db_file = tmp_path / "isolated_test_treadvision.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        echo=False
    )
    init_db(engine)
    seed_database(target_engine=engine)
    yield engine
    engine.dispose()
    if db_file.exists():
        try:
            db_file.unlink()
        except Exception:
            pass


@pytest.fixture(scope="function")
def isolated_db_session(isolated_engine):
    """Provide a scoped session connected strictly to the isolated test database."""
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=isolated_engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(scope="function")
def isolated_app_db(isolated_engine, monkeypatch):
    """
    Redirect app.database.connection.engine, SessionLocal, and importer.SessionLocal
    to the isolated temporary SQLite database so Streamlit AppTest runs never
    touch or mutate data/database/treadvision.db.
    """
    import app.database.connection as db_conn
    import app.database.importer as db_imp

    iso_session_factory = sessionmaker(autocommit=False, autoflush=False, bind=isolated_engine)
    monkeypatch.setattr(db_conn, "engine", isolated_engine)
    monkeypatch.setattr(db_conn, "SessionLocal", iso_session_factory)
    monkeypatch.setattr(db_imp, "SessionLocal", iso_session_factory)
    return isolated_engine, iso_session_factory


def assert_production_artifacts_manifest_integrity():
    """
    Verify production model artifacts and database integrity against models/artifact_manifest.json
    using SHA-256 checksums and scikit-learn feature-dimension compatibility checks.
    """
    manifest_path = MODELS_DIR / "artifact_manifest.json"
    assert manifest_path.exists(), f"Missing versioned artifact manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    prod_artifacts = manifest["production_and_legacy_artifacts"]
    for rel_path, expected in prod_artifacts.items():
        fpath = BASE_DIR / rel_path
        assert fpath.exists(), f"Missing tracked artifact: {rel_path}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected["sha256"], (
            f"Artifact checksum mismatch for {rel_path}: "
            f"expected {expected['sha256'][:12]}, got {actual_sha[:12]}"
        )
        if fpath.suffix == ".joblib" and "n_features_in_" in expected:
            obj = joblib.load(fpath)
            assert getattr(obj, "n_features_in_", None) == expected["n_features_in_"]

    compat = manifest["production_schema_compatibility"]
    assert compat["rf"]["compatible"] is True, "RF production model must be schema and provenance compatible"
    assert compat["rf"]["status"] == "AVAILABLE"
    for legacy_name in ("svm", "knn"):
        assert compat[legacy_name]["compatible"] is False, (
            f"Legacy {legacy_name.upper()} must be flagged incompatible until retrained on unbiased 31-D features"
        )
        assert compat[legacy_name]["status"] == "UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH"

    db_file = BASE_DIR / "data" / "database" / "treadvision.db"
    assert db_file.exists() and db_file.stat().st_size > 10000
