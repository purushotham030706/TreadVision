# TreadVision — Phase 2: Scientific Corrections & Evaluation Integrity Report

**Branch:** `audit-fixes`  
**Audit Stage:** Phase 2 Remediation & Empirical Verification  
**Target Unbiased Dataset:** `data/raw/tyre_wear_unbiased/` (36 synthetic CAD renders; original `data/raw/tyre_wear/` untouched)  
**Isolated Experimental Artifacts:** `models/experimental/` (production `models/` and `data/database/treadvision.db` preserved)

---

## Executive Summary

Phase 2 resolves the statistical, methodological, schema, artifact-tracking, and test-integrity weaknesses identified during the second-stage scientific audit, while strictly preserving the existing TreadVision application, original synthetic dataset, and SQLite database.

Crucially, **this report does not claim that shortcut learning has been completely eliminated.** While low-level scalar intensity statistics (image mean, std, JPEG byte size, Laplacian blur variance, and high-frequency FFT energy) score near random chance ($\le 38.89\%$), an edge-density-only 1-D decision tree still achieves **66.67%** accuracy under both Grouped CV and LOCPO due to procedural sipe erasure in the synthetic CAD generator. Furthermore, removing whole-image brightness/noise shortcuts causes Euclidean KNN accuracy to collapse to **55.56%** on the holdout split (group-preserving permutation $p = 0.2470$, statistically indistinguishable from chance), and shows that the 6 additional 31-D wear features yield **zero LOCPO accuracy gain** over the 25-D baseline for Random Forest ($94.44\%$ vs. $94.44\%$).

---

## Task 1 — Edge-Density Shortcut Investigation (`results/edge_shortcut_analysis.json`)

Investigated via [`scripts/investigate_edge_shortcut.py`](file:///c:/Users/puru/Desktop/IP-Event/scripts/investigate_edge_shortcut.py).

### 1.1 Univariate 1-D Classification Reproduction
Using a depth-1 `DecisionTreeClassifier` under 4-fold `StratifiedGroupKFold` (grouped by physical tyre ID) and Leave-One-Pattern-Out (`LOCPO`) on `data/raw/tyre_wear_unbiased/` (majority baseline = $0.3333$):

| Univariate Feature | Grouped CV Acc | LOCPO Acc | Spearman $\rho$ ($p$-value) |
| :--- | :---: | :---: | :---: |
| `raw_canny_50_150` | **0.6667** | **0.6667** | $-0.8812$ ($1.32 \times 10^{-12}$) |
| `norm_canny_50_150` (per-image z-score contrast norm) | **0.6667** | **0.6667** | $-0.7434$ ($2.06 \times 10^{-7}$) |
| `pipe_edge_total` (`FEATURE_NAMES[0]`, adaptive Canny + mask) | **0.6111** | **0.6111** | $-0.7991$ ($5.14 \times 10^{-9}$) |
| `pipe_edge_vert` (`FEATURE_NAMES[2]`) | 0.5833 | 0.5833 | $-0.7958$ ($6.59 \times 10^{-9}$) |
| `pipe_edge_horiz` (`FEATURE_NAMES[1]`) | 0.5556 | 0.5556 | $-0.7796$ ($2.10 \times 10^{-8}$) |
| `vert_to_total_ratio` | 0.6389 | 0.6389 | $+0.7549$ ($1.04 \times 10^{-7}$) |
| `horiz_to_total_ratio` | 0.5556 | 0.5556 | $+0.6927$ ($2.85 \times 10^{-6}$) |
| `sipe_visibility_freq` (`FEATURE_NAMES[27]`) | 0.3889 | 0.3889 | $+0.4487$ ($6.06 \times 10^{-3}$) |

### 1.2 Distributions Across Wear Classes & Patterns
- **By Wear Class (mean $\pm$ std):**
  - `good` ($n=12$): `raw_canny = 0.05748 ± 0.00886`, `pipe_edge_total = 0.01453 ± 0.00496`
  - `moderate` ($n=12$): `raw_canny = 0.03605 ± 0.01536`, `pipe_edge_total = 0.00271 ± 0.00131`
  - `worn` ($n=12$): `raw_canny = 0.01483 ± 0.00181`, `pipe_edge_total = 0.00172 ± 0.00130`
- **By Tread Pattern (`raw_canny` / `pipe_edge_total`):**
  - Bridgestone Turanza T005: Good `0.0646 / 0.0188` $\to$ Mod `0.0369 / 0.0029` $\to$ Worn `0.0159 / 0.0034`
  - Continental PremiumContact 6: Good `0.0537 / 0.0132` $\to$ Mod `0.0408 / 0.0023` $\to$ Worn `0.0117 / 0.0005`
  - Goodyear EfficientGrip 2: Good `0.0448 / 0.0084` $\to$ Mod `0.0323 / 0.0024` $\to$ Worn `0.0159 / 0.0015`
  - Michelin Primacy 4: Good `0.0668 / 0.0178` $\to$ Mod `0.0342 / 0.0033` $\to$ Worn `0.0158 / 0.0015`

### 1.3 In-Memory Ablation: Synthetic Sipe Removal vs. Groove Wear
Rendering Michelin Primacy 4 in memory while decoupling groove depth/width (`wear_groove`) from lateral sipe opacity (`wear_sipe` controlled by `sipe_alpha = max(0.0, 1.0 - (wear_sipe / 0.78)**1.3)`):
- **Only Groove Wear (`wear_sipe = 0.14` fixed):** `raw_canny = 0.06644` (Good) $\to$ `0.06931` (Moderate) $\to$ `0.06833` (Worn). Groove narrowing/shallowing produces **zero decline** in raw Canny edge density.
- **Only Sipe Removal (`wear_groove = 0.14` fixed):** `raw_canny = 0.06644` (Good) $\to$ `0.06541` (Moderate) $\to$ `0.01562` (Worn), matching Combined Wear (`0.06644 -> 0.06688 -> 0.01562`).

**Conclusion:** Virtually 100% of the Canny edge-density collapse between Good and Worn synthetic renders is caused by procedural sipe fading to zero at `wear_level >= 0.78`. Per-image z-score contrast normalization (`norm_canny_50_150`) does **not** eliminate this ($0.6667$ accuracy remains) because missing geometric lines cannot be restored by contrast scaling. Meanwhile, ratio normalizations (`horiz_to_total_ratio`, `vert_to_total_ratio`) still retain $0.5556-0.6389$ separation while discarding overall spatial edge magnitude. No production features were removed.

---

## Task 2 & Task 3 — Group-Preserving Permutation Testing & Statistical Reporting (`results/metrics.json`)

Implemented in [`scripts/evaluate.py`](file:///c:/Users/puru/Desktop/IP-Event/scripts/evaluate.py):

1. **Group-Preserving Permutation (`permute_labels_by_group`):**
   - Labels are permuted **strictly at the physical-tyre group level** (keeping all 3 rotated views of each tyre bound to the exact same label and preserving balanced class counts).
   - For every permutation, the **entire preprocessing and model training pipeline** (`StandardScaler().fit_transform(X_train)` + classifier `fit`) is executed from raw unscaled features.
   - **Null Hypothesis ($H_0$):** Extracted CV feature representations have no predictive association with tyre-unit wear labels beyond chance under physical-tyre group exchangeability.
   - **Scope Limitation:** Rejection of $H_0$ confirms statistical signal within the 36 synthetic CAD renders, **not** causal physical rubber depth measurement or real-world photographic generalisation.
   - **RF 31-D Results:**
     - Holdout Split Group-Preserving Permutation ($B=250$, 9 training tyre groups): Observed = `1.0000` ($n=9$), Permuted Mean = `0.3213 ± 0.2524`, Empirical $p = 0.0319$ (previously inflated in Phase 1 as `0.0040` due to unstructured row-level shuffling).
     - Grouped-CV Group-Preserving Permutation ($B=100$, all 12 tyre groups): Observed 4-fold Mean = `0.8889`, Permuted Mean = `0.3667 ± 0.1554`, Empirical $p = 0.0099$.
2. **Removal of Invalid Pooled Repeated-CV Wilson CI:**
   - Removed `pooled_accuracy` and `pooled_wilson_ci_95` computed over 180 correlated repeated-CV predictions.
   - Reported fold-level repeated CV statistics directly (`5 repeats × 4 folds = 20 folds`, `unique_images_count = 36`):
     - Fold Mean $\pm$ Std: **$87.78\% \pm 17.53\%$**
     - Fold Min / Max: **$44.44\%$ / $100.00\%$**
     - Per-Repeat Means: `[0.8889, 0.8611, 0.8611, 0.8889, 0.8889]`
3. **Separate LOCPO Reporting ($N=36$ synthetic images, $k=4$ patterns):**
   - Overall LOCPO: **$94.44\%$** ($34/36$), Wilson 95% CI: **$[81.86\%, 98.46\%]$**
   - Bridgestone Turanza T005: $7/9$ ($77.78\%$), Wilson 95% CI: $[45.26\%, 93.68\%]$
   - Continental PremiumContact 6 / Goodyear EfficientGrip 2 / Michelin Primacy 4: $9/9$ ($100.00\%$), Wilson 95% CI: $[70.09\%, 100.00\%]$

---

## Task 4 — Pattern Accounting Resolution (`results/pattern_accounting.json`)

- **Forensic Reference Patterns (`data/raw/forensic/reference_patterns/`): 6 patterns** (`michelin_primacy4`, `continental_premiumcontact6`, `bridgestone_turanza_t005`, `goodyear_efficientgrip2`, `pirelli_cinturato_p7`, `hankook_ventus_prime4`), plus 5 synthetic impressions in `data/raw/forensic/impressions/`.
- **Wear Classification Dataset (`data/raw/tyre_wear/` and `data/raw/tyre_wear_unbiased/`): 4 patterns only** (9 images per pattern = 36 images). `pirelli_cinturato_p7` and `hankook_ventus_prime4` are omitted because the generator loop indexes `i in range(1, 5)` over the first 4 functions in `tyre_types`. Neither dataset has been altered to add Pirelli or Hankook.

---

## Task 5 — Feature Benchmark Integrity (25-D vs. 31-D) (`results/feature_benchmark_25d_vs_31d.json`)

Exported exact feature manifests in `results/feature_manifest_25d.json` and `results/feature_manifest_31d.json`.

### What the 6 Additional Features Actually Are
Defined in [`app/image_processing/wear_features.py`](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/wear_features.py) (indices 25–30 of `FEATURE_NAMES`):
`groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, `local_groove_continuity`, `local_texture_contrast`, `groove_wall_gradient`.
*Resolved Documentation Discrepancy:* Earlier `AUDIT.md` (line 132) erroneously referred to "Gabor filters" and "Fourier spectral energy", while UI files `app/ui/analyzer.py` (line 279) and `app/ui/home.py` (line 37) still state "25" features. Code extracts the 31 features above.

### Head-to-Head Comparison (Identical Split Seed 42, In-Fold StandardScaler, Debiased Dataset)

| Model Family | Dim | Holdout Test ($n=9$, 95% CI) | Repeated CV Mean $\pm$ Std | LOCPO ($N=36$, 95% CI) | Holdout Perm $p$ | CV Perm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 25-D | 1.0000 `[0.7009, 1.0000]` | **0.8889** $\pm$ 0.1757 | 0.9444 `[0.8186, 0.9846]` | 0.0398 | 0.0099 |
| **Random Forest** | 31-D | 1.0000 `[0.7009, 1.0000]` | 0.8778 $\pm$ 0.1753 | 0.9444 `[0.8186, 0.9846]` | 0.0319 | 0.0099 |
| **SVM (RBF)** | 25-D | 1.0000 `[0.7009, 1.0000]` | 0.8556 $\pm$ 0.1319 | 0.9167 `[0.7817, 0.9713]` | 0.0398 | 0.0198 |
| **SVM (RBF)** | 31-D | 1.0000 `[0.7009, 1.0000]` | **0.8722** $\pm$ **0.0726** | 0.9167 `[0.7817, 0.9713]` | 0.0398 | 0.0198 |
| **KNN (k=5)** | 25-D | 0.5556 `[0.2667, 0.8112]` | 0.5500 $\pm$ 0.1469 | 0.8611 `[0.7134, 0.9392]` | 0.2351 (NS) | 0.0990 (NS) |
| **KNN (k=5)** | 31-D | 0.5556 `[0.2667, 0.8112]` | 0.5889 $\pm$ 0.1575 | **0.9444** `[0.8186, 0.9846]` | 0.2470 (NS) | 0.1089 (NS) |

**Finding:** For Random Forest, adding the 6 wear features provides **zero improvement** in LOCPO (94.44% for both) and a `-0.0111` delta in repeated CV mean. For KNN, once pixel intensity/noise shortcuts were neutralized, holdout accuracy collapses to `55.56%` ($p = 0.2470$, not significant). Only SVM exhibits reduced repeated-CV variance (`0.1319 -> 0.0726`) and KNN improves on LOCPO (`0.8611 -> 0.9444`). We make no blanket claim of 31-D superiority.

---

## Task 6 — Artifact Integrity & Experimental Isolation (`models/artifact_manifest.json`)

- **Application Inference Files (`app/ml/inference.py`):** Loads `models/wear_classifier_{rf,svm,knn}.joblib`, `models/scaler.joblib`, `models/label_encoder.joblib`, `models/metrics_{rf,svm,knn}.json`.
- **Phase 1 Changes Audit (`be4df6f` vs `26f5622`):** Phase 1 replaced `models/wear_classifier_rf.joblib`, `models/scaler.joblib`, and `models/metrics_rf.json` with debiased-dataset RF artifacts, and added `models/rf_model.joblib`. `wear_classifier_svm.joblib`, `metrics_svm.json`, `wear_classifier_knn.joblib`, and `metrics_knn.json` were untouched and remain legacy biased-dataset artifacts.
- **Schema Compatibility:** All 3 production `.joblib` models and `models/scaler.joblib` expect `n_features_in_ == 31`.
- **Phase 2 Isolation:** `scripts/evaluate.py` no longer writes to `models/`. All 24 newly trained Phase 2 models, scalers, encoders, and metrics are stored exclusively inside `models/experimental/{rf,svm,knn}_{25d,31d}/`. SHA-256 checksums for all tracked assets are recorded in `models/artifact_manifest.json`.

---

## Task 7 — Test Quality & Database Isolation Upgrades

1. **Zero-Mutation Database Isolation (`tests/conftest.py`):** Added `isolated_app_db` fixture redirecting `app.database.connection.engine`, `SessionLocal`, and `importer.SessionLocal` to `tmp_path`, and added `session=isolated_db_session` + `models_dir=tmp_path` in `tests/test_csv_importer.py` and `tests/test_forensic_dbms.py`. Running `pytest` no longer mutates `data/database/treadvision.db` or `models/`.
2. **Nuisance & Shortcut Tests (`tests/test_nuisance_shortcuts.py`):** Removed duplicate `brightness`/`mean`; added `laplacian_var`, `fft_high_freq`, and `aspect_ratio` checks; added `test_edge_density_shortcut_persists_via_sipe_removal` reproducing the `0.6667` edge shortcut and sipe-removal ablation.
3. **Leakage & Integrity Tests (`tests/test_ml_validation.py`, `tests/test_evaluation_integrity.py`):** Added assertions verifying both physical-tyre separation and pattern overlap in `split_data()`, strict zero pattern/tyre leakage in LOCPO, group-preserving permutations, absence of pooled `N=180` CIs, pattern accounting, and experimental artifact isolation.
4. **Checksum & Project Behavior Tests:** Replaced existence/size-only checks across 7 test files with `assert_production_artifacts_manifest_integrity()` verifying SHA-256 digests and `n_features_in_` compatibility, and updated `test_shap_31d_dimensions_and_project_consistency` and `test_rf_impurity_importance_project_behavior`.

---

## Remaining Unresolved Limitations

1. **Edge-Density Geometric Shortcut (~66.67%):** Procedural CAD sipe disappearance drives edge-density separation independently of true elastomeric tread wear.
2. **Tiny Synthetic Sample Size ($N=36$, $k=4$ patterns):** Holdout test set ($n=9$) carries wide binomial uncertainty (`[70.09%, 100.00%]`), and Bridgestone Turanza LOCPO drops to `77.78%` (`[45.26%, 93.68%]`).
3. **Zero Real-World Wear Calibration:** Neither the debiased CAD dataset nor experimental models have been validated against real-world road tyre photographs with continuous millimetre tread-depth measurements.
