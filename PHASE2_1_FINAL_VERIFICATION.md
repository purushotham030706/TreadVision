# TreadVision — Phase 2.1 Final Verification Report (Read-Only)

**Verification Mode:** Strictly Read-Only (zero source edits, zero dataset regenerations, zero model retraining, zero database writes, zero git commits/merges/pushes)  
**Branch Verified:** `audit-fixes` (head commit `be4df6f` + uncommitted Phase 2 working-tree changes)  
**Verification Date:** 2026-11-28  

---

## Executive Verdict

- **Automated Test Suite:** `136 passed, 3 warnings in 116.68s` (`pytest -v`).
- **Database Non-Mutation Proven:** `data/database/treadvision.db` full 64-character SHA-256 was identically `932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3` (348,160 bytes) before and after running all 136 tests.
- **Scientific & Merge Readiness:** Phase 2 statistical and isolation fixes are technically verified on the synthetic benchmark, **but `audit-fixes` is NOT yet ready to merge into `main`** due to dirty working-tree database/forensic binaries, schema drift in `models/metrics_rf.json` vs. production UI/legacy models, untracked candidate files in `models/`, and stale documentation/research CSVs that still reference pre-Phase-1 biased data and legacy formulas. **A passing 136-test suite is not scientific validation of real-world tyre wear estimation.**

---

## 1. Verified Findings

### 1.1 Edge-Density Statistical Validity at the Group Level ($n = 12$ Tyres)
Rather than treating all 36 images as independent observations, metrics from [`data/raw/tyre_wear_unbiased/`](file:///c:/Users/puru/Desktop/IP-Event/data/raw/tyre_wear_unbiased) were aggregated by `physical_tyre_id` ($n = 12$ tyre groups: 4 Good, 4 Moderate, 4 Worn; mean of 3 views per tyre) and evaluated via $B = 10,000$ group-level label permutations:

| Edge Metric (Per-Tyre Group Mean, $n=12$) | Group Spearman $\rho$ (Asym. $p$) | Group Pearson $r$ | Group Permutation $p$ (2-sided / 1-sided, $B=10,000$) |
| :--- | :---: | :---: | :---: |
| `raw_canny_50_150` | **$-0.9461$** ($3.272 \times 10^{-6}$) | $-0.9532$ | **$0.0002$** / **$0.0001$** |
| `pipe_edge_total` (`FEATURE_NAMES[0]`) | **$-0.8278$** ($8.853 \times 10^{-4}$) | $-0.8269$ | **$0.0021$** / **$0.0014$** |

- **Sipe-Removal Ablation Verification ([`results/edge_shortcut_analysis.json`](file:///c:/Users/puru/Desktop/IP-Event/results/edge_shortcut_analysis.json)):** Re-running `_render_primacy_ablation()` confirms that varying groove depth/width alone (`wear_sipe=0.14` fixed) leaves `raw_canny_50_150` flat (`0.06644 -> 0.06931 -> 0.06833`), whereas removing lateral sipes alone (`wear_groove=0.14` fixed via `sipe_alpha = max(0, 1 - (wear/0.78)**1.3)`) collapses edge density from `0.06644` to `0.01562`, matching combined wear.
- **Scientific Distinction:** This strong statistical correlation ($\rho = -0.9461$ at $n=12$) demonstrates an **intrinsic synthetic CAD generator cue** (parametric erasure of clean 1–2 px lateral lines onto uniform gray blocks), **not** verified real-world elastomeric tyre wear. Real worn tyres contain road scuffing, cracks, embedded stones, and specular illumination gradients absent in CAD renders.

### 1.2 Permutation-Test Implementation ([`scripts/evaluate.py`](file:///c:/Users/puru/Desktop/IP-Event/scripts/evaluate.py))
Inspection of lines `91–230` and `442–510` verifies:
- `permute_labels_by_group()` extracts each physical tyre's single label, asserts intra-group label homogeneity, permutes group-level labels via `rng.permutation()`, and broadcasts them back so all 3 rotated views of any tyre receive identical labels and total class counts stay balanced (`3/3/3` in train holdout; `4/4/4` in full CV).
- **Holdout Permutation (`run_group_preserving_permutation_test_holdout`, lines `115–171`):** Keeps `X_test_raw` and `y_test` fixed; for all $B=250$ permutations, fits a fresh `StandardScaler` on `X_train_raw`, transforms `X_test_raw`, fits a fresh classifier on `y_train_perm`, and computes Laplace-smoothed $p = (\sum [acc_{\text{perm}} \ge acc_{\text{obs}}] + 1) / (B + 1)$ (`RF 31-D p = 0.0319`, `RF 25-D p = 0.0398`, `SVM p = 0.0398`, `KNN 31-D p = 0.2470`).
- **Grouped-CV Permutation (`run_group_preserving_permutation_test_cv`, lines `174–230`):** Permutes all 12 tyre labels for $B=100$ iterations and repeats full 4-fold `StratifiedGroupKFold` with in-fold `StandardScaler` + model fitting (`RF 31-D p = 0.0099`, `SVM 31-D p = 0.0198`, `KNN 31-D p = 0.1089`).

### 1.3 Results Integrity ([`results/`](file:///c:/Users/puru/Desktop/IP-Event/results))
- [`results/feature_manifest_25d.json`](file:///c:/Users/puru/Desktop/IP-Event/results/feature_manifest_25d.json) and [`results/feature_manifest_31d.json`](file:///c:/Users/puru/Desktop/IP-Event/results/feature_manifest_31d.json) match `FEATURE_NAMES[:25]` and `FEATURE_NAMES[:31]` (`5 Edge + 6 GLCM + 7 Shape + 7 Hu + 6 Wear-Specific`).
- [`results/feature_benchmark_25d_vs_31d.json`](file:///c:/Users/puru/Desktop/IP-Event/results/feature_benchmark_25d_vs_31d.json) evaluates RF, SVM, and KNN under identical split seed (`42`), grouping (`tyre_id` / `pattern`), and in-fold `StandardScaler` preprocessing.
- [`results/metrics.json`](file:///c:/Users/puru/Desktop/IP-Event/results/metrics.json) omits the invalid $N=180$ pooled repeated-CV Wilson CI and reports fold-level statistics (`0.8778 ± 0.1753`, range `[0.4444, 1.0000]`) separately from LOCPO (`0.9444`, `34/36`, Wilson 95% CI `[0.8186, 0.9846]`).
- [`results/pattern_accounting.json`](file:///c:/Users/puru/Desktop/IP-Event/results/pattern_accounting.json) accurately verifies 6 forensic reference JPGs vs. 4 CAD patterns (36 images) in wear classification.

---

## 2. Unverified Findings & Discrepancies

1. **Real-World Tyre Wear Performance Unverified:** No empirical validation exists on real-world tyre photographs with continuous millimetre tread-depth ground truth. `data/raw/public_defect_dataset/` is binary structural defect vs. non-defect, not tread wear severity.
2. **Offline Research CSVs & SHAP Figures Reflect Pre-Phase-1 Biased Data:** Files in `data/features/synthetic_features_31d.csv`, `reports/ai_ml/phase2/`, `reports/ai_ml/phase3/phase3_2/` (including `README.md` Section 7 claiming `local_groove_continuity #1 global`, `26.3%` mass) were computed on the legacy `data/raw/tyre_wear/` dataset, **not** `data/raw/tyre_wear_unbiased/`.
3. **Production `models/metrics_rf.json` Schema Drift:** Replaced during Phase 1 commit `be4df6f`, `models/metrics_rf.json` uses the Phase 1 `results/metrics.json` schema (still containing `pooled_wilson_ci_95`) rather than the schema used by `models/metrics_svm.json` and `models/metrics_knn.json` (`accuracy`, `cv_mean`, `feature_names`).
4. **Stale UI & Documentation Copy:**
   - [`app/ui/analyzer.py#L279`](file:///c:/Users/puru/Desktop/IP-Event/app/ui/analyzer.py#L279) and [`app/ui/home.py#L37`](file:///c:/Users/puru/Desktop/IP-Event/app/ui/home.py#L37) still state `25` features instead of `31`, and `analyzer.py#L54` calibrated sample paths point to legacy `data/raw/tyre_wear/`.
   - [`README.md#L255`](file:///c:/Users/puru/Desktop/IP-Event/README.md#L255) still shows the incorrect forensic formula `0.50 edge + 0.30 texture + 0.20 shape + ORB` (code uses `0.30/0.25/0.25/0.20`), and lines `295–296` contain `<repository-url>` and `cd IP-Event`.
   - [`PROJECT_OVERVIEW.md`](file:///c:/Users/puru/Desktop/IP-Event/PROJECT_OVERVIEW.md) remains unsynchronized with Phase 2 (still claims Hausdorff contour distance, normalized cross-correlation, `0.50/0.30/0.20` forensic weights, and `116 tests in 50.53s`).
5. **Untracked Candidate Files in Production Directory:** `models/candidate_metrics_rf.json`, `models/candidate_scaler.joblib`, and `models/candidate_wear_classifier_rf.joblib` sit untracked inside `models/` from prior pre-Phase-2 runs and are excluded from `models/artifact_manifest.json`.
6. **Uncommitted Phase 1 Forensic JPEGs:** 11 files under `data/raw/forensic/{impressions,reference_patterns}/*.jpg` remain modified in the working tree from running `generate_demo_assets.py` in Phase 1.

---

## 3. Methodological Limitations

1. **Synthetic Ablation Otsu Artifact (`pipe_edge_total = 0.0` in Moderate):** In `_render_primacy_ablation(0.14, 0.49)`, omitting additive sensor noise causes Otsu segmentation (`segment_tread_region`) to cover only `13.3%` (grooves rather than rubber blocks), so masking + `filter_structural_edges(min_size=12)` drops all edges to `0.0`. Thus, `raw_canny_50_150` (not `pipe_edge_total`) provides the clean ablation control proving sipe-removal dominance.
2. **Permutation Granularity & Stratification Dynamics:**
   - The holdout permutation operates over $9$ training tyres ($3$ per class), giving only $\binom{9}{3}\binom{6}{3} = 1,680$ distinct group permutations; extreme outcomes ($1.0000$) occur occasionally by chance ($p = 0.0319$).
   - Inside `run_group_preserving_permutation_test_cv` (`scripts/evaluate.py#L196`), `sgkf.split(X_raw, y_perm, groups=groups_tyre)` uses `y_perm` for stratification, meaning the 4 fold partitions vary per permutation rather than holding fold partitions fixed across permutations.
3. **Correlated Views Within LOCPO:** Although LOCPO separates all 4 patterns, each pattern's $n=9$ subset comprises $3$ physical tyres $\times$ $3$ slight rotations ($\pm 3.5^\circ$), so effective independent units per pattern fold are $3$ correlated synthetic renders, not $9$ independent vehicles.
4. **Test Suite Quality Audit (136 Tests Collected):**
   - **Library-Invariant / Formula Checks Remaining:** `test_confidence_interval_calculations` (`tests/test_model_benchmarking.py#L112`), `test_exact_paired_binomial_calculation` (`tests/test_phase2_audit.py#L75`), and `test_group_level_paired_test_calculation` (`tests/test_phase2_final_audit.py#L100`) test `scipy`/`math` formulas against hardcoded inputs.
   - **Size/Existence Checks on Non-Model Research Artifacts:** `test_publication_figures_exist_and_non_empty` (`tests/test_phase3_2_shap.py#L94`, `tests/test_phase3_feature_importance.py#L121`) check `st_size > 50000` without inspecting figure contents; `test_benchmark_output_artifacts_exist` (`tests/test_model_benchmarking.py#L149`) checks CSV size/row count without verifying values match unbiased runs.
   - **Tests Asserting Claims Over Legacy Biased Research Data:** `tests/test_phase2_audit.py`, `tests/test_phase2_final_audit.py`, `tests/test_phase3_1_audit.py`, `tests/test_phase3_2_shap.py`, and `tests/test_phase3_feature_importance.py` validate assertions against legacy `reports/ai_ml/` and `data/features/synthetic_features_31d.csv`, not the Phase 2 unbiased benchmark.
   - **Actual Execution Output:** `136 passed, 3 warnings in 116.68s` (all 3 warnings are `ConstantInputWarning: An input array is constant` from `research/shap_explainability.py:252` in `test_class_specific_shap_data`).

---

## 4. Artifact Provenance (Chronological Matrix)

Application inference (`app/ml/inference.py#L29-L44`) loads `models/wear_classifier_{rf,svm,knn}.joblib` (preferring `rf` first), `models/scaler.joblib`, `models/label_encoder.joblib`, and `models/metrics_{rf,svm,knn}.json`. `ModelTrainer.train_and_evaluate` writes those same paths, while `models/rf_model.joblib` (added in `be4df6f`) is **not** read by `WearInferenceEngine`.

| Artifact | Pre-Phase-1 (`88b7d96` / `26f5622`) SHA-256 (12) | Phase 1 (`be4df6f`) SHA-256 (12) | Current Working Dir SHA-256 (Full / Status) | Schema (`n_features_in_`) & Provenance Classification |
| :--- | :---: | :---: | :--- | :--- |
| `models/wear_classifier_rf.joblib` | `1ca9b71a3e16` | `cb611ac55c7d` | `cb611ac55c7d...a568` (145,713 B) | `31` — **Replaced in Phase 1 (`be4df6f`)**; preserved in Phase 2 |
| `models/scaler.joblib` | `468814e77c6b` | `27bb8ba0e54a` | `27bb8ba0e54a...dfe2` (1,311 B) | `31` — **Replaced in Phase 1 (`be4df6f`)**; preserved in Phase 2 |
| `models/metrics_rf.json` | `25c57ccb3703` | `d7e196a3859a` | `033447e30059...4579` (2,805 B) | N/A — **Replaced in Phase 1 (`be4df6f`)** (CRLF vs LF matches `be4df6f`); retains stale `pooled_wilson_ci_95` |
| `models/rf_model.joblib` | *MISSING* | `cb611ac55c7d` | `cb611ac55c7d...a568` (145,713 B) | `31` — **Added in Phase 1 (`be4df6f`)** (duplicate of `wear_classifier_rf.joblib`); unused by inference |
| `models/label_encoder.joblib` | `bb2faa0ad077` | `bb2faa0ad077` | `bb2faa0ad077...6feb` (423 B) | `LabelEncoder(['good','moderate','worn'])` — **Original preserved** |
| `models/wear_classifier_svm.joblib` | `e0dee1999136` | `e0dee1999136` | `e0dee1999136...4a20` (7,868 B) | `31` — **Legacy biased-dataset artifact**; compatible with `scaler.joblib` dim, incompatible with Phase 1 RF scaler distribution |
| `models/metrics_svm.json` | `742316bf6f75` | `742316bf6f75` | `b293d45ee770...da1a` (3,814 B) | Legacy biased-dataset metrics (CRLF matches `88b7d96`/`26f5622`) |
| `models/wear_classifier_knn.joblib` | `8497eff27b32` | `8497eff27b32` | `8497eff27b32...437f` (4,375 B) | `31` — **Legacy biased-dataset artifact**; outdated vs. Phase 2 debiased KNN collapse (`55.56%`) |
| `models/metrics_knn.json` | `c9a2a2e27bae` | `c9a2a2e27bae` | `21a8e37caaff...af59` (3,969 B) | Legacy biased-dataset metrics (CRLF matches `88b7d96`/`26f5622`) |
| `models/experimental/**` (24 files) | *MISSING* | *MISSING* | Generated in Phase 2 (`models/artifact_manifest.json` has 0 mismatches) | `25` (`*_25d`) / `31` (`*_31d`) — Isolated Phase 2 experimental RF/SVM/KNN artifacts |
| `models/candidate_*` (3 files) | *MISSING* | *MISSING* | Untracked (`bda669f9...`, `19aa119d...`, `b26507d1...`) | `31` — Leftover transient candidate files in `models/`, excluded from manifest |

---

## 5. Database Integrity Evidence

- **Production/Active Database File:** `data/database/treadvision.db` (configured via `DATABASE_PATH` / `DATABASE_URL` in [`app/config.py`](file:///c:/Users/puru/Desktop/IP-Event/app/config.py#L12-L61), bound to `engine` and `SessionLocal` in [`app/database/connection.py`](file:///c:/Users/puru/Desktop/IP-Event/app/database/connection.py#L51-L57)).
- **64-Character SHA-256 Digest Across Full 136-Test Execution:**
  - `DB_SHA64_BEFORE`: `932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3` (348,160 bytes)
  - `DB_SHA64_AFTER`: `932d71204a4746f0578e6220c64f85ebf1d092a79fb470580c3864ab7d8756e3` (348,160 bytes)
  - **Zero bytes written** during the complete `pytest -v` run.
- **Test Fixture Isolation:** `tests/conftest.py` provides `isolated_engine`, `isolated_db_session` (temp DB in `tmp_path`), and `isolated_app_db` (monkeypatching `app.database.connection.engine`, `app.database.connection.SessionLocal`, and `app.database.importer.SessionLocal`). All write/AppTest tests use these fixtures. `test_database_state_and_backup_preservation` opens `treadvision.db` strictly read-only (`SELECT COUNT(*)`).
- **Pre-Phase-2 Uncommitted State Note:** Git commits `88b7d96`, `26f5622`, and `be4df6f` contain a **6-tyre** database (`94a9dd2943b6882b02ff8def0a21369a776c3e8781dabe1957b10726be5ddca9`, 331,776 bytes), whereas the current working copy holds **90 tyres** (`6` baseline + `84` seeded catalogue tyres, `6` tread patterns, `7` vehicles, `21` fitments, `36` wear records, `9` investigations), matching the 90-tyre count in `data/database/treadvision_pre_audit.db.bak` (`4595b95c0c61fde0cdc4f5bcde15226a81577bbcbfa03c5335c0b8394a2de760`, 143,360 bytes).

---

## 6. Remaining Blockers to Merging `audit-fixes`

1. **Uncommitted Working-Tree State on Binaries:** Decide whether to commit, restore, or isolate the 90-tyre working-tree `data/database/treadvision.db` and the 11 modified forensic JPEGs (`data/raw/forensic/`) from Phase 1.
2. **Production `models/` Consistency & Cleanup:** `models/metrics_rf.json` has Phase 1 schema Drift (incompatible top-level keys vs. SVM/KNN and retains `pooled_wilson_ci_95`); `models/rf_model.joblib` is redundant; `models/wear_classifier_{svm,knn}.joblib` still come from the biased dataset while `models/scaler.joblib` comes from the unbiased dataset (meaning fallback SVM/KNN inference in `WearInferenceEngine` would scale unbiased-era stats into biased-era decision boundaries!); and 3 untracked `models/candidate_*` files sit in `models/`.
3. **Documentation Sync:** `PROJECT_OVERVIEW.md`, `README.md` (Section 7 pre-Phase-1 SHAP figures, Section 9 forensic formula, quickstart `<repository-url>` / `cd IP-Event`), and UI copy (`25` vs `31` features in `analyzer.py`/`home.py`) remain out of sync.
4. **Scientific Scope Caveat:** Before any external or clinical claim, note that an edge-density shortcut (`66.67%` 1-D accuracy via sipe removal) remains unresolved in the synthetic generator and zero real-world tyre wear validation has been performed.
