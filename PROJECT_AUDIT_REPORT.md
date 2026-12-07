# TreadVision Final Project-Wide Audit Report

**Repository:** `c:\Users\puru\Desktop\IP-Event`  
**Branch:** `audit-fixes`  
**Database Preservation:** `data/database/treadvision.db` preserved untouched (SHA-256 `a5c44ad37dc0a8820e41fe5ded27750b8d5e8275d698d03439b14a14fd5cd1a6`).  
**Production Model Artifacts:** `models/wear_classifier_rf.joblib`, `models/scaler.joblib`, `models/label_encoder.joblib`, `models/metrics_rf.json`, and `models/artifact_manifest.json` preserved untouched with verified checksums.

---

## 1. Summary of Discrepancies Resolved

| Subsystem | Issue Discovered Before Final Audit | Resolution Applied |
| :--- | :--- | :--- |
| **Inference & UI Metrics** | `CLASSIFICATION CONFIDENCE` / `CLASS PROBABILITIES` blurred uncalibrated RF tree votes with statistical confidence; `WearDataset` defaulted to biased `tyre_wear/`; `database_view.py` parsed `metrics_rf.json` inline; CSV schema match score labeled `Confidence:`. | Created [`app/ml/metrics_registry.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/metrics_registry.py); updated `inference.py`, `dataset.py`, `train.py`, `analyzer.py`, `database_view.py`; added 6 tests in [`tests/test_accuracy_consistency.py`](file:///c:/Users/puru/Desktop/IP-Event/tests/test_accuracy_consistency.py). |
| **Pattern & Seed Mapping** | `README.md` and `PROJECT_OVERVIEW.md` cited nonexistent forensic patterns (`Pirelli P-Zero`, `Apollo Alnac 4G`); `app/database/seed_data.py` misaligned `tyre_g02..w04` pattern names relative to `generate_demo_assets.py`. | Corrected documentation to actual `Pirelli Cinturato P7` and `Hankook Ventus Prime 4` (verified via `results/pattern_accounting.json`); fixed `seed_baseline_wear_dataset()` `pattern_map` for new databases without modifying live `treadvision.db`. |
| **AI Project Report & Figures** | Old AI report embedded pre-audit Phase 3.2 SHAP figures (`100-tree depth-5` model), cited `+15/-15 deg`, `EfficientGrip Performance`, `k=3`, `256x256`, `sub-20 ms`, claimed +6 descriptors improved RF generalization, and reused a collinearity heatmap as the optical perturbation figure. | Computed live TreeSHAP on current 150-tree RF (`max_recon_err = 4.44e-16`), generated updated 300 DPI figures in `ai/assets/`, ran live 18-run perturbation audit (`18/18` extraction, `17/18 = 94.4%` invariance), documented `66.67%` Canny shortcut audit, and exported [`TreadVision_AI_Project_Report_Final.pdf`](file:///c:/Users/puru/Desktop/IP-Event/TreadVision_AI_Project_Report_Final.pdf). |
| **DBMS Project Report & Schema** | Old DBMS report claimed `11 tables` (actual: **12 tables + 1 view + 2 triggers**), wrong column/check definitions (`load_index INT`, missing `'Under Review'`, `image_checksum UNIQUE NOT NULL`, `similarity_score [0.0, 1.0]`, uppercase-only `wear_class CHECK`), and outdated ER diagram. | Audited `sqlite_master` read-only on `data/database/treadvision.db`; generated accurate 12-table ER diagram + SQL view + ACID trigger diagrams in `dbms/assets/`; rewrote Chapter 6 & Appendix C DDL; exported [`TreadVision_DBMS_Project_Report_Final.pdf`](file:///c:/Users/puru/Desktop/IP-Event/TreadVision_DBMS_Project_Report_Final.pdf). |
| **Documentation & Tests** | `README.md` / `PROJECT_OVERVIEW.md` mixed `136` vs `141` tests, `256x256` vs `512x512`, `5x5` vs `3x3` morphology, and outdated archival references; `phase1_dataset_intelligence.md` showed stale `4,033/4,035 (99.95%)`. | Synchronized `README.md`, `PROJECT_OVERVIEW.md`, and `reports/ai_ml/phase1_dataset_intelligence.md` to verified source code, CSVs (`4,035/4,035`), and **147 collected pytest tests across 18 modules**. |

---

## 2. Verified Live SQLite Schema Summary (`data/database/treadvision.db`)

- **12 Tables (live row counts):** `tyres (90)`, `tread_patterns (6)`, `tyre_sizes (19)`, `vehicles (7)`, `fitments (21)`, `tread_features (6)`, `investigations (10)`, `evidence_images (34)`, `evidence_features (34)`, `matching_runs (34)`, `match_results (170)`, `wear_dataset_records (36)`.
- **1 Analytical View:** `v_investigation_summaries`.
- **2 Consistency Triggers:** `trg_validate_match_result_evidence_id` (BEFORE INSERT) and `trg_validate_match_result_evidence_id_update` (BEFORE UPDATE).
- **Verified Constraints:** `investigations.status IN ('Active', 'Under Review', 'Closed', 'Archived')`, `match_results.similarity_score >= 0.0 AND similarity_score <= 100.0`, `evidence_images` `ON DELETE RESTRICT` from `investigations`, composite `FOREIGN KEY(run_id, evidence_id) REFERENCES matching_runs(id, evidence_id) ON DELETE CASCADE`, and `wear_dataset_records.wear_class IN ('Good', 'Moderate', 'Worn', 'good', 'moderate', 'worn')`.
