# TreadVision Accuracy, Vote-Share & Metric Consistency Audit

**Branch:** `audit-fixes`  
**Audit Baseline Commit:** `34a8071b04f0d97c6a8f420971faf4dd5e27e146`  
**Audit Scope:** Application code, ML artifacts, UI labels, evaluation JSONs, SQLite persistence, and academic reports/docs.

---

## 1. Root Causes of Metric & Accuracy Inconsistency Found

1. **Uncalibrated RF Tree-Vote Share vs Evaluation Accuracy Labeling**:
   - `app/ml/inference.py` (`predict_proba()`) outputs the ensemble agreement fraction across 150 decision trees.
   - `app/ui/analyzer.py` previously rendered this per-image value under `CLASSIFICATION CONFIDENCE` and `CLASS PROBABILITIES`, risking confusion with benchmark accuracy or calibrated Bayesian posterior probability.
2. **Legacy Dataset Default in `WearDataset`**:
   - `app/ml/dataset.py` still defaulted `data_dir` to `WEAR_DATA_DIR` (`data/raw/tyre_wear/`, the legacy biased dataset) instead of `WEAR_DATA_UNBIASED_DIR` (`data/raw/tyre_wear_unbiased/`).
3. **Copy-Pasted Probability String in `app/ml/train.py`**:
   - Line 135 hardcoded `"Random Forest tree ensemble vote fractions..."` regardless of `model_type` (which caused `models/metrics_svm.json` and `models/metrics_knn.json` to carry a Random Forest interpretation string).
   - `train_candidate_model()` also parsed `metrics_rf.json` ad-hoc rather than explicitly pairing holdout-to-holdout with protocol provenance.
4. **Decentralized UI Metric Reads**:
   - `app/ui/database_view.py` parsed `models/metrics_rf.json` inline and displayed CSV schema-detection match scores as `Confidence:`.
5. **Stale Pre-Audit Report / Figure Artifacts**:
   - `scripts/generate_three_reports.py`, `scripts/report_ai_chapter6.py`, `scripts/report_dbms_chapter6.py`, `scripts/report_chapters_common.py`, and `ai/assets/fig01..fig08` contained pre-Phase-1 biased metrics (`k=3`, `91.67%/100% CV`, `texture_dissimilarity #1 0.0547`, `< 3.2e-16`, `+15/-15 deg`, `EfficientGrip Performance`, `11 tables`, `similarity_score [0.0, 1.0]`, `116 tests`).
6. **Batch Extraction Hardcoding**:
   - `reports/ai_ml/phase1_dataset_intelligence.md` prose reported `4,033/4,035 (99.95%)` and `25.4 ms`, whereas actual `data/features/synthetic_features_31d.csv` (36) + `data/features/public_features_31d.csv` (3,999) contain **4,035 / 4,035 (100.0%)** `success=True` 31-D rows with 0 NaNs.

---

## 2. Canonical Single Source of Truth (Verified Authoritative Metrics)

Implemented in [`app/ml/metrics_registry.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/metrics_registry.py) reading [`models/metrics_rf.json`](file:///c:/Users/puru/Desktop/IP-Event/models/metrics_rf.json) (v3.0) and [`results/`](file:///c:/Users/puru/Desktop/IP-Event/results/):

| Metric Category | Scope / Protocol | Verified Authoritative Value |
| :--- | :--- | :--- |
| **Per-Image Prediction Score** | Active 150-tree 31-D RF (`predict_proba`) | **Uncalibrated RF Tree-Vote Share** (`score_type`, not calibrated probability or accuracy) |
| **Primary Holdout (RF 31-D)** | `n_train=27, n_test=9` (test patterns also in train) | **100.0% (9/9)**, Wilson 95% CI `[70.09%, 100.0%]`, perm `p=0.0319` |
| **Repeated Grouped CV (RF 31-D)** | 5x4 = 20 correlated folds on same 36 CAD images | **87.78% ± 17.53%** (min `44.44%`, max `100.0%`, single-seed perm `p=0.0099`) |
| **Repeated Grouped CV (RF 25-D)** | 5x4 = 20 correlated folds on same 36 CAD images | **88.89% ± 17.57%** (+6 descriptors did NOT improve RF generalization) |
| **LOCPO (RF 31-D & RF 25-D)** | 4 unseen synthetic CAD pattern folds (`N=36`) | **94.44% (34/36)**, Wilson 95% CI `[81.86%, 98.46%]` (`0/12` Worn->Good) |
| **Experimental SVM (31-D)** | Isolated `models/experimental/` (production SVM blocked) | Holdout `100.0%`, 5x4 CV `87.22% ± 7.26%`, LOCPO `91.67% (33/36)` |
| **Experimental KNN (31-D)** | Isolated `models/experimental/` (production KNN blocked) | Holdout `55.56%`, 5x4 CV `58.89% ± 15.75%`, LOCPO `94.44% (34/36)` |
| **Production 150-Tree TreeSHAP** | `models/wear_classifier_rf.joblib` on `tyre_wear_unbiased/` | Max recon error `4.44e-16`; Shape `38.32%`, Edge `21.70%`, GLCM `19.99%`, Hu `15.47%`, Wear-6 `4.51%` |
| **Shortcut Audit** | `tyre_wear_unbiased/` (`results/edge_shortcut_analysis.json`) | Raw Canny(50,150) 1-D DT `66.67%`; Group Spearman `rho = -0.9461` (`p=0.0002`) |
| **Batch 31-D Extraction Reliability** | `data/features/{synthetic,public}_features_31d.csv` | **4,035 / 4,035 (100.0%)** valid vectors, `0` NaNs (separate from classification accuracy) |
| **Live 18-Run Optical Perturbation** | Seed 42 on `g01, m01, w01` x 6 transforms | Extraction `18/18 (100.0%)`, Invariance `17/18 (94.4%)` (1 Worn blur flip; legacy sweep `16/18 = 88.9%`) |
| **Legacy Pre-Audit Reference** | Biased `tyre_wear/` + `models/wear_classifier_{svm,knn}` | Blocked under `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH` |

---

## 3. Code Changes Applied & Regression Protection

- Added [`app/ml/metrics_registry.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/metrics_registry.py) as the centralized SSOT loader and baseline resolver.
- Updated [`app/ml/inference.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/inference.py) to include `score_type` and `score_interpretation` on every prediction result without altering classification behavior or model binaries.
- Updated [`app/ml/dataset.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/dataset.py) to default `WearDataset` to `WEAR_DATA_UNBIASED_DIR`.
- Updated [`app/ml/train.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/train.py) to use `resolve_baseline_comparison()` and model-accurate `probability_interpretation`.
- Updated [`app/ui/analyzer.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ui/analyzer.py) and [`app/ui/database_view.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ui/database_view.py) to label `ENSEMBLE VOTE SHARE`, `CLASS VOTE DISTRIBUTION (UNCALIBRATED)`, `Schema Detection Score`, and `Batch Feature Extraction Reliability` distinctly from model accuracy.
- Added [`tests/test_accuracy_consistency.py`](file:///c:/Users/puru/Desktop/IP-Event/tests/test_accuracy_consistency.py) (6 tests) guarding all SSOT contracts and labels.
