"""
TreadVision: Versioned Artifact Integrity & Schema Compatibility Manifest Generator
Records SHA-256 checksums, byte sizes, scikit-learn feature dimensions (n_features_in_),
scaler compatibility, and training dataset provenance for all production, legacy, and
experimental model artifacts.
"""
import json
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone
import sys
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import BASE_DIR, MODELS_DIR


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inspect_joblib(path: Path) -> dict:
    obj = joblib.load(path)
    info = {"python_type": type(obj).__name__}
    if hasattr(obj, "n_features_in_"):
        info["n_features_in_"] = int(obj.n_features_in_)
    if hasattr(obj, "classes_"):
        info["classes_"] = [str(c) for c in obj.classes_]
    return info


def build_artifact_manifest(output_path: Path = MODELS_DIR / "artifact_manifest.json") -> dict:
    """Inspect all production, legacy, and experimental model artifacts and save manifest."""
    artifacts = {}

    # 1. Production / tracked models/ directory (exclude transient candidate_* staging files)
    prod_files = sorted([
        p for p in MODELS_DIR.iterdir()
        if p.is_file() and p.name != "artifact_manifest.json" and not p.name.startswith("candidate_")
    ])
    pre_phase1_hashes = {}
    same_normalized_json = {}
    for p in prod_files:
        rel = p.relative_to(BASE_DIR).as_posix()
        try:
            old_bytes = subprocess.check_output(
                ["git", "show", f"26f5622:{rel}"],
                cwd=str(BASE_DIR),
                stderr=subprocess.DEVNULL
            )
            pre_phase1_hashes[rel] = hashlib.sha256(old_bytes).hexdigest()
            if p.suffix == ".json":
                cur_norm = p.read_bytes().replace(b"\r\n", b"\n")
                old_norm = old_bytes.replace(b"\r\n", b"\n")
                same_normalized_json[rel] = (cur_norm == old_norm)
            else:
                same_normalized_json[rel] = (p.read_bytes() == old_bytes)
        except Exception:
            pre_phase1_hashes[rel] = None
            same_normalized_json[rel] = False

    for p in prod_files:
        rel = p.relative_to(BASE_DIR).as_posix()
        cur_hash = _sha256(p)
        old_hash = pre_phase1_hashes.get(rel)

        if old_hash is None:
            provenance = "added_in_phase1_be4df6f"
        elif not same_normalized_json.get(rel, False):
            provenance = "replaced_in_phase1_be4df6f"
        elif "svm" in p.name or "knn" in p.name:
            provenance = "legacy_biased_31d_dataset_unmodified"
        else:
            provenance = "pre_phase1_preserved"

        entry = {
            "path": rel,
            "role": "production_or_legacy",
            "bytes": p.stat().st_size,
            "sha256": cur_hash,
            "pre_phase1_commit_26f5622_sha256": old_hash,
            "provenance": provenance,
        }
        if p.suffix == ".joblib":
            entry.update(_inspect_joblib(p))
        elif p.suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                entry["json_keys"] = list(data.keys())[:10]
                if "legacy_biased" in provenance:
                    entry["warning"] = "Metrics computed on pre-audit biased synthetic dataset (shortcut present)."
            except Exception:
                pass
        artifacts[rel] = entry

    # Verify RF/SVM/KNN end-to-end schema AND provenance compatibility
    scaler_rel = "models/scaler.joblib"
    scaler_dim = artifacts.get(scaler_rel, {}).get("n_features_in_")
    scaler_prov = artifacts.get(scaler_rel, {}).get("provenance", "unknown")
    schema_checks = {}
    for m_name in ("rf", "svm", "knn"):
        m_rel = f"models/wear_classifier_{m_name}.joblib"
        m_dim = artifacts.get(m_rel, {}).get("n_features_in_")
        m_prov = artifacts.get(m_rel, {}).get("provenance", "unknown")
        prov_ok = not ("legacy_biased" in m_prov and "phase1" in scaler_prov)
        dim_ok = (m_dim is not None and m_dim == scaler_dim)
        schema_checks[m_name] = {
            "model_dim": m_dim,
            "scaler_dim": scaler_dim,
            "model_provenance": m_prov,
            "scaler_provenance": scaler_prov,
            "provenance_compatible": prov_ok,
            "compatible": bool(dim_ok and prov_ok),
            "status": "AVAILABLE" if (dim_ok and prov_ok) else "UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH",
        }

    # 2. Legacy 25-D archive
    legacy_dir = BASE_DIR / "models_legacy_25d"
    legacy_entries = {}
    if legacy_dir.exists():
        for p in sorted(legacy_dir.iterdir()):
            if p.is_file():
                rel = p.relative_to(BASE_DIR).as_posix()
                entry = {"path": rel, "bytes": p.stat().st_size, "sha256": _sha256(p)}
                if p.suffix == ".joblib":
                    entry.update(_inspect_joblib(p))
                legacy_entries[rel] = entry

    # 3. Experimental models/experimental/
    exp_dir = MODELS_DIR / "experimental"
    exp_entries = {}
    if exp_dir.exists():
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(BASE_DIR).as_posix()
                entry = {"path": rel, "bytes": p.stat().st_size, "sha256": _sha256(p)}
                if p.suffix == ".joblib":
                    entry.update(_inspect_joblib(p))
                exp_entries[rel] = entry

    manifest = {
        "schema_version": "2.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "application_inference_loader_order": ["rf", "svm", "knn"],
        "production_schema_compatibility": schema_checks,
        "phase1_replacement_summary": {
            "replaced_in_be4df6f": [
                "models/wear_classifier_rf.joblib",
                "models/scaler.joblib",
                "models/metrics_rf.json"
            ],
            "added_in_be4df6f": ["models/rf_model.joblib"],
            "legacy_biased_models_not_retrained_in_production": [
                "models/wear_classifier_svm.joblib",
                "models/metrics_svm.json",
                "models/wear_classifier_knn.joblib",
                "models/metrics_knn.json"
            ]
        },
        "production_and_legacy_artifacts": artifacts,
        "legacy_25d_archive": legacy_entries,
        "experimental_artifacts": exp_entries,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    m = build_artifact_manifest()
    print("Generated models/artifact_manifest.json")
    print("Schema compatibility:", m["production_schema_compatibility"])
    print("Experimental artifact count:", len(m["experimental_artifacts"]))
