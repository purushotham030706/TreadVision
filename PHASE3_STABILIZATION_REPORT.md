# TreadVision — Phase 3 Stabilization & Submission Readiness Report

**Branch:** `audit-fixes` (uncommitted working tree preserved; no commit, push, or merge performed)  
**Production Database:** `data/database/treadvision.db` preserved untouched (`SHA-256: 932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3`)  
**Verification Status:** `141 passed, 3 warnings in 161.37s (0:02:41)` across all 17 pytest modules (`0` failures, `0` skipped)

---

## 1. Executive Summary

Phase 3 stabilized the TreadVision runtime inference layer, metrics schema, UI views, regression tests, and public documentation while strictly preserving the 90-tyre SQLite working database, forensic evidence images, Phase 1/2 datasets, production/experimental models, and prior audit reports (`AUDIT.md`, `PHASE2_AUDIT.md`, `PHASE2_1_FINAL_VERIFICATION.md`).

Key engineering remediations completed:
1. **Strict Inference Governance (`app/ml/inference.py`)**: Enforced full-pipeline verification across `FEATURE_NAMES` (31-D), `StandardScaler.n_features_in_`, `model.n_features_in_`, feature ordering, `LabelEncoder` classes, and `models/artifact_manifest.json` provenance. Legacy biased-dataset `SVM` and `KNN` models are explicitly flagged `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` and never silently loaded or substituted.
2. **Unified `models/metrics_rf.json` Schema (`v3.0`)**: Consolidated Phase 2 unbiased evaluation metrics (`primary_holdout`, `repeated_grouped_cv`, `locpo`, `confidence_intervals`, `permutation_tests`, `model_configuration`, `dataset_provenance`) from `results/metrics.json` without retraining models, removed invalid pooled repeated-CV Wilson CI fields, and aligned `app/ml/train.py` and `scripts/generate_artifact_manifest.py`.
3. **UI Synchronization (`app/ui/`)**: Updated `home.py`, `components.py`, `analyzer.py`, and `database_view.py` from stale `25-D` / unlabelled `96.30%` text to `31-D` (adding a 4th `Wear-Specific Relief (6)` feature table tab), live `models/metrics_rf.json` metrics, explicit synthetic CAD disclaimers, and runtime compatibility matrix visibility.
4. **Documentation Synchronization (`README.md`, `PROJECT_OVERVIEW.md`)**: Marked `reports/ai_ml/phase3/phase3_2/` SHAP metrics as historical pre-Phase-1 legacy findings, corrected the forensic similarity formula to `0.30 / 0.25 / 0.25 / 0.20` (with bounded L1 and ratio-test ORB renormalization, removing unsupported Hausdorff/cross-correlation/RANSAC claims), resolved quickstart placeholders, clarified the `4` wear patterns vs `6` forensic patterns distinction, and reported Phase 2 unbiased CV/LOCPO and edge-density shortcut limitations honestly.

---

## 2. Model Compatibility Matrix

Verified via `WearInferenceEngine.get_compatibility_matrix()` and `models/artifact_manifest.json`:

| Model | Extractor Dim | Expected Model Dim | Scaler Dim | Feature Order Match | LabelEncoder Compatible | Model Provenance | Scaler Provenance | Provenance Compatible | Usable | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **RF** (`models/wear_classifier_rf.joblib`) | `31` | `31` | `31` | `True` | `True` | `replaced_in_phase1_be4df6f` | `replaced_in_phase1_be4df6f` | `True` | **Yes** | `AVAILABLE` |
| **SVM** (`models/wear_classifier_svm.joblib`) | `31` | `31` | `31` | `True` | `True` | `legacy_biased_31d_dataset_unmodified` | `replaced_in_phase1_be4df6f` | `False` | **No** | `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` |
| **KNN** (`models/wear_classifier_knn.joblib`) | `31` | `31` | `31` | `True` | `True` | `legacy_biased_31d_dataset_unmodified` | `replaced_in_phase1_be4df6f` | `False` | **No** | `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` |

### Governance Guarantees Implemented
- Calling `WearInferenceEngine()` loads only verified compatible **`RF`** (`Trained ML Model (RF - 31D)`).
- Calling `WearInferenceEngine(preferred_model="svm")` or `WearInferenceEngine(preferred_model="knn")` refuses to load the legacy weights (`is_model_trained() == False`, `model_type == "none"`), refuses silent fallback to RF, and routes `.predict(...)` cleanly to `"Deterministic CV Feature Engine (No compatible ML weights loaded)"` (`is_fallback == True`, `compatibility_status == "FALLBACK"`).
- Legacy 25-D rollback (`models_legacy_25d/`, verified via `tests/test_rollback.py`) remains functional without manifest errors.
- Historical metrics JSON files for SVM and KNN (`models/metrics_svm.json`, `models/metrics_knn.json`) remain accessible in `historical_metrics` for audit provenance while unbiased comparative RF/SVM/KNN models reside separately in `models/experimental/` and `results/metrics.json`.

---

## 3. Database & Untracked / Modified Forensic Asset Inventory

### Verified Backups Created Before Any Cleanup Proposal
- **Off-repo backup directory**: `C:\Users\puru\.gemini\antigravity\brain\2ab4a37c-e2ff-463d-a77e-4f68bf3e8933\scratch\phase3_backup` (20 files + `backup_manifest.json`).
- **Local gitignored DB backup**: `data/database/treadvision_phase3_backup.db.bak` (`*.db.bak` ignored via `.gitignore`).

| Asset / Path | Git Status | Size / Count | SHA-256 Checksum | Origin & Application Dependency |
| :--- | :--- | :--- | :--- | :--- |
| `data/database/treadvision.db` | `M` | `348,160` bytes (`90` tyres, `6` patterns, `21` fitments, `36` wear records, `9` investigations, `20` evidence rows) | `932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3` | Working catalogue (84 Indian-market tyres IDs 7–90 from commit `c3d6722` + 6 seed tyres IDs 1–6), whereas `HEAD` holds the older 6-tyre DB (`94a9dd29...`, `331,776` bytes). Directly queried by `app/ui/database_view.py`, `replacement.py`, `forensic_view.py`, `main.py`. **Preserved untouched.** |
| `data/raw/forensic/impressions/` (5 `.jpg` files) | `M` (Git-tracked) | 5 images (`01`..`05`) | Documented in `backup_manifest.json` (`02ea01d0...`, `942e8348...`, `da5fdc32...`, `f4568be7...`, `ad8f7c23...`) | Overwritten when Phase 1 ran `scripts/generate_demo_assets.py`. Loaded directly as clickable forensic demo samples in `app/ui/forensic_view.py`. |
| `data/raw/forensic/reference_patterns/` (6 `.jpg` files) | `M` (Git-tracked) | 6 images (Bridgestone, Continental, Goodyear, Hankook, Michelin, Pirelli) | Documented in `backup_manifest.json` (`13b4e225...`, `deef69db...`, `06f16907...`, `bbf3ff7c...`, `d3ae5d51...`, `67dfab4a...`) | Overwritten when Phase 1 ran `scripts/generate_demo_assets.py`. Referenced by `tread_patterns.image_path` in SQLite and rendered in `app/ui/database_view.py`. |
| `data/raw/forensic/evidence_uploads/` (4 `.jpg` files) | Gitignored (`!!`) | 4 uploaded evidence JPEGs | Identical image payload `02ea01d0...` | Ignored via `.gitignore`; referenced by `evidence_images.file_path` in `treadvision.db` and checked by `verify_evidence_storage_integrity()`. |
| `models/candidate_*` (3 files) | Gitignored (`!!`) | `candidate_metrics_rf.json`, `candidate_scaler.joblib`, `candidate_wear_classifier_rf.joblib` | `b26507d1...`, `19aa119d...`, `bda669f9...` | Pre-existing staged candidate training outputs from CSV/candidate UI workflow. Ignored via `.gitignore`; preserved. |

---

## 4. Modified & Added Phase 3 Files

### Modified Files (Phase 3 Changes)
- [app/ml/inference.py](file:///c:/Users/puru/Desktop/IP-Event/app/ml/inference.py) — Strict 31-D compatibility matrix (`inspect_model_compatibility`, `get_compatibility_matrix`), provenance check against `artifact_manifest.json`, explicit rejection of `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` (`preferred_model`), zero silent fallback substitution.
- [app/ml/train.py](file:///c:/Users/puru/Desktop/IP-Event/app/ml/train.py) — Updated baseline accuracy lookup in `train_candidate_model` to consume unified `metrics_rf.json` (`primary_holdout.accuracy`) alongside legacy flat keys.
- [models/metrics_rf.json](file:///c:/Users/puru/Desktop/IP-Event/models/metrics_rf.json) — Unified `v3.0` schema built directly from `results/metrics.json` without model retraining; removed invalid pooled repeated-CV Wilson CI fields while keeping backward-compatible top-level keys.
- [scripts/generate_artifact_manifest.py](file:///c:/Users/puru/Desktop/IP-Event/scripts/generate_artifact_manifest.py) — Added `provenance_compatible` check so `production_schema_compatibility` records `rf: AVAILABLE` (`compatible: true`) and `svm`/`knn: UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` (`compatible: false`).
- [models/artifact_manifest.json](file:///c:/Users/puru/Desktop/IP-Event/models/artifact_manifest.json) — Regenerated with updated `metrics_rf.json` hash and updated `production_schema_compatibility` entries (`9` prod/legacy + `24` experimental artifacts).
- [app/ui/home.py](file:///c:/Users/puru/Desktop/IP-Event/app/ui/home.py) — Updated `25` -> `31` deterministic descriptors and updated pipeline diagram label.
- [app/ui/components.py](file:///c:/Users/puru/Desktop/IP-Event/app/ui/components.py) — Added `Equivalent Diameter Ratio` to Shape tab and added 4th tab `Wear-Specific Relief (6)` displaying all 6 features from `WEAR_FEATURE_NAMES`.
- [app/ui/analyzer.py](file:///c:/Users/puru/Desktop/IP-Event/app/ui/analyzer.py) — Switched demo sample lookup to prefer `WEAR_DATA_UNBIASED_DIR`, replaced `25` -> `31` descriptors, added live Holdout/5x4 CV/LOCPO metrics and synthetic limitation warning, and exposed an expandable Model Compatibility & Provenance Matrix table.
- [app/ui/database_view.py](file:///c:/Users/puru/Desktop/IP-Event/app/ui/database_view.py) — Replaced hardcoded `96.30%` Inner Group CV card with live `models/metrics_rf.json` metrics and clearly separated the pre-audit `96.30%` historical reference.
- [tests/conftest.py](file:///c:/Users/puru/Desktop/IP-Event/tests/conftest.py) — Updated `assert_production_artifacts_manifest_integrity()` to expect `rf` `AVAILABLE` (`compatible=True`) and legacy `svm`/`knn` `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` (`compatible=False`).
- [README.md](file:///c:/Users/puru/Desktop/IP-Event/README.md) & [PROJECT_OVERVIEW.md](file:///c:/Users/puru/Desktop/IP-Event/PROJECT_OVERVIEW.md) — Synchronized SHAP historical attribution caveats, actual `0.30/0.25/0.25/0.20` L1 + Lowe's-ratio ORB forensic formula, quickstart URL/dir (`TreadVision`), 4 wear vs 6 forensic patterns, RF active vs legacy SVM/KNN status, Phase 2 unbiased metrics & edge-density shortcut limitation, and `141` test count across `17` modules.

### Added Files (Phase 3)
- [tests/test_phase3_stabilization.py](file:///c:/Users/puru/Desktop/IP-Event/tests/test_phase3_stabilization.py) — 5 regression tests for compatibility governance, zero silent legacy fallback/substitution, unified `metrics_rf.json` schema, UI 31-D strings, and Streamlit `AppTest` smoke rendering (`Home`, `Analyzer`, `Database`) against `isolated_app_db`.
- [PHASE3_STABILIZATION_REPORT.md](file:///c:/Users/puru/Desktop/IP-Event/PHASE3_STABILIZATION_REPORT.md) — This report.

---

## 5. Verification & Smoke-Test Results

All checks below were executed after all code, schema, UI, test, and `README.md`/`PROJECT_OVERVIEW.md` edits completed:

1. **Full Automated Test Suite (`pytest -v`)**:
   - **Result**: `141 passed, 3 warnings in 161.37s (0:02:41)` (`0` failed, `0` skipped).
   - *(Note: The 3 warnings are expected `scipy.stats.ConstantInputWarning` inside `research/shap_explainability.py:252` tested by `tests/test_phase3_2_shap.py::test_class_specific_shap_data`.)*
2. **Database Non-Mutation Check (`data/database/treadvision.db`)**:
   - `PRE_DB_SHA256`:  `932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3`
   - `POST_DB_SHA256`: `932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3` (bit-identical)
3. **Application Import & UI Startup Check**:
   - Imported `app.main`, `app.ui.home`, `app.ui.analyzer`, `app.ui.components`, and `app.ui.database_view` cleanly with exit code `0`.
   - `AppTest.from_file("app/main.py")` rendered `home`, `analyzer`, and `database` cleanly against `isolated_app_db` with zero exceptions.
4. **RF Production Inference Smoke Test**:
   - Processed `data/raw/tyre_wear_unbiased/good/tyre_g01_view1.jpg` via `ImageProcessingPipeline` -> `WearInferenceEngine().predict(...)`:
   - Output: `predicted_class='good'`, `confidence=0.993`, `engine='Trained ML Model (RF - 31D)'`, `is_fallback=False`, `compatibility_status='AVAILABLE'`.
5. **SVM / KNN Legacy-Rejection Smoke Test**:
   - `WearInferenceEngine(preferred_model='svm')` -> `is_model_trained()=False`, `predict(...)` engine = `'Deterministic CV Feature Engine (No compatible ML weights loaded)'`.
   - `WearInferenceEngine(preferred_model='knn')` -> `is_model_trained()=False`, `predict(...)` engine = `'Deterministic CV Feature Engine (No compatible ML weights loaded)'`.
6. **Artifact Manifest Checksum Verification (`models/artifact_manifest.json`)**:
   - Verified all `9` entries in `production_and_legacy_artifacts` and all `24` entries in `experimental_artifacts`: `MANIFEST_CHECKSUM_ERRORS: []`.

---

## 6. Remaining Blockers & Open Decisions Before Commit / Merge

1. **Git Working-Tree Policy on Database & Forensic Images (`M`)**: `data/database/treadvision.db` (upgraded 90-tyre working DB) and the 11 regenerated images in `data/raw/forensic/{impressions,reference_patterns}/` remain modified in `git status`. Before staging/committing on `audit-fixes`, decide explicitly whether to include these updated assets in the commit or keep the working DB excluded while preserving local backups.
2. **Legacy SVM/KNN Production Weights**: `models/wear_classifier_svm.joblib` and `models/wear_classifier_knn.joblib` remain legacy biased-dataset weights in `models/` (properly blocked at runtime). Unless retrained cleanly from `data/raw/tyre_wear_unbiased/` (out of scope for Phase 3's no-retrain constraint), only `RF` is active for production inference; unbiased comparative SVM/KNN weights live in `models/experimental/`.
3. **Real-World Validation & Forensic Retrieval Ground Truth**: All wear accuracies remain bounded to 36 synthetic CAD renders (`4` patterns) with a residual synthetic edge-density shortcut (`group Spearman rho = -0.9461`, `p = 0.0002`), and `FORENSIC_WEIGHTS` (`0.30/0.25/0.25/0.20`) remain uncalibrated by a physical crime-scene cast retrieval benchmark. Phase 1/2 TreeSHAP re-computation on `tyre_wear_unbiased` also remains future work (`reports/ai_ml/phase3/phase3_2/` reflects legacy data only).
