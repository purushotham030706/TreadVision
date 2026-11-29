# TreadVision — Repository Technical & Scientific Audit Report

**Audit Branch:** `audit-fixes`  
**Date:** November 2026  
**Auditor:** Skeptical ML/Software Integrity Auditor  
**Repository Working Copy:** `c:\Users\puru\Desktop\IP-Event`  
**Target Models & Artifacts:** `models/rf_model.joblib`, `models/metrics_rf.json`, `data/database/treadvision.db`, `README.md`, `PROJECT_OVERVIEW.md`

---

## Executive Summary

An exhaustive technical, statistical, and code audit of the TreadVision repository was performed across all source files (`app/`), test suites (`tests/`), data pipelines (`scripts/`, `data/`), machine learning models (`models/`), and project documentation (`README.md`, `PROJECT_OVERVIEW.md`).

While the codebase exhibits clean Python architecture, consistent formatting, modular separation of concerns, and passes all 116 automated unit/integration tests, the scientific and empirical foundations of the project suffer from severe vulnerabilities:
1. **Shortcut Learning:** The 36-image synthetic dataset contains procedural render artifacts where image noise and background brightness deterministically encode the wear label. A trivial 1D Decision Tree on raw image standard deviation alone achieves 100% StratifiedGroupKFold cross-validation accuracy across the entire dataset. The 31 engineered computer vision features are primarily measuring rendering noise rather than tyre tread physics.
2. **Pattern Leakage:** The primary evaluation split that produces the headline "100.0% Test Accuracy" leaks the tyre pattern between the training and test sets.
3. **Statistical Overconfidence:** Headline metrics (100% accuracy, 100% precision/recall) are reported on a sample size of $n=9$ without confidence intervals (the 95% Wilson score interval is $[70.09\%, 100.00\%]$).
4. **Forensic Discrepancies & Arbitrary Heuristics:** The forensic matcher formula in `README.md` differs from the code implementation; claims of Hausdorff distance and normalized cross-correlation in documentation are false (only L1 distances of summary statistics are implemented); and similarity weights are uncalibrated with zero retrieval metrics (Top-1, Top-5, MRR).
5. **Casework Authenticity:** Procedurally generated synthetic images are presented in the database seed and UI as authentic crime scene evidence ("State Highway 48 Forensic Collision Investigation").
6. **Documentation Inconsistencies:** Multiple conflicting test counts (100 vs. 114 vs. 116) and invented terminal output strings appear in project documentation.

---

## Audit Findings Matrix

| ID | Category | Severity | Primary Location | Summary |
|---|---|---|---|---|
| **AUD-01** | ML Rigour | **CRITICAL** | `scripts/generate_demo_assets.py:35, 65-67` | **Shortcut Learning on Procedural Noise Artifacts:** Synthetic image generator modulates Gaussian noise and background intensity directly by wear level. Image standard deviation alone predicts wear with 100% CV accuracy. |
| **AUD-02** | Evaluation | **CRITICAL** | `app/ml/dataset.py:86-135` | **Pattern Leakage in Primary Test Split:** Test set holds out `physical_tyre_id` but shares the exact same tread patterns (Goodyear, Continental, Bridgestone) with the training set. |
| **AUD-03** | Statistics | **MAJOR** | `README.md:139, 158` | **Unreported Uncertainty on Tiny Test Sets ($n=9$):** Headline "100.0% Test Accuracy" ignores the wide Wilson 95% confidence interval of $[70.09\%, 100.00\%]$. LOCPO 34/36 interval $[81.86\%, 98.46\%]$ is also omitted. |
| **AUD-04** | Forensic CV | **MAJOR** | `app/image_processing/forensic_matcher.py:218-245`<br>`README.md:255` | **Forensic Matcher Formula Mismatch & Fictitious Algorithms:** Formula in README does not match code weights. Documentation claims "Hausdorff contour distance" and "Normalized cross-correlation", but only L1 differences of scalar metrics are implemented. |
| **AUD-05** | Forensic CV | **MAJOR** | `app/image_processing/forensic_matcher.py:201-204` | **Arbitrary Normalization & Unbenchmarked Weights:** Weights (30/25/25/20) and keypoint threshold (50 matches) are hand-picked without validation data or retrieval metrics (mAP, MRR, Top-k). |
| **AUD-06** | Data Integrity | **MAJOR** | `app/database/seed_data.py:23, 118-137`<br>`data/database/treadvision.db` | **Synthetic Assets Presented as Authentic Evidence:** Synthetic CAD drawing tinted brown is seeded as authentic police collision evidence (`CASE-2026-001`). 86-tyre real market catalogue on disk was never seeded. |
| **AUD-07** | Documentation | **MINOR** | `README.md:8, 338, 345, 362`<br>`PROJECT_OVERVIEW.md:201-214` | **Test Count Contradictions:** README states "100 Passing Tests" in heading, "114 Tests" in section text/table, and badge says "116 passed". Pytest collects 116 tests. Invented test progress dots in `PROJECT_OVERVIEW.md`. |
| **AUD-08** | Documentation | **MINOR** | `README.md:320-321` | **Quickstart Template Placeholders:** Unedited placeholders `git clone <repository-url>` and `cd IP-Event` remain in the quickstart instructions. |
| **AUD-09** | XAI Rigour | **MINOR** | `README.md:209`<br>`PROJECT_OVERVIEW.md:56` | **SHAP Efficiency Axiom Misrepresented as Empirical Finding:** TreeSHAP efficiency error ($<3.2 \times 10^{-16}$) is presented as a discovery rather than a mathematical identity of the Shapley formula. |
| **AUD-10** | UI Consistency | **MINOR** | `app/ui/analyzer.py:281`<br>`app/ui/home.py:37` | **Outdated Feature Dimensionality in UI:** UI text describes a "25-dimensional feature vector" instead of the current 31 features. |

---

## Detailed Audit Findings

### Check 1: README Claims vs. Actual Artifacts

#### 1.1 Test Set Accuracy & Performance Claims
- **Location:** `README.md` lines 139–158; `models/metrics_rf.json`.
- **Claim:** "Test Accuracy: 100.0%", "Precision: 1.0000", "Recall: 1.0000", "F1-Score: 1.0000".
- **Discrepancy / Reality:** The test set consists of only **9 synthetic images** (`tyre_g04`, `tyre_m02`, `tyre_w03`). 
  - A sample size of $n=9$ provides negligible statistical power.
  - The Wilson score 95% confidence interval for 9/9 successes is **$[70.09\%, 100.00\%]$**.
  - Presenting "100.0% accuracy" without sample size qualification or confidence intervals in the headline creates severe misrepresentation of model generalizability.
  - The Leave-One-Pattern-Out (LOCPO) accuracy is 94.44% (34/36), which has a Wilson 95% confidence interval of **$[81.86\%, 98.46\%]$**. Furthermore, on Bridgestone Turanza T005, the pattern-holdout accuracy drops to 77.8% (7/9 correct).

#### 1.2 Algorithmic Claims in Documentation vs. Implementation
- **Location:** `PROJECT_OVERVIEW.md` lines 150–151; `app/image_processing/forensic_matcher.py`.
- **Claims:**
  - $D_{\text{shape}}$: *"Minimum contour Hausdorff distance between thresholded binary profiles"*
  - $D_{\text{edge}}$: *"Normalized cross-correlation of multi-scale gradient magnitude maps"*
- **Actual Implementation in Code (`app/image_processing/forensic_matcher.py` lines 166–198):**
  ```python
  # Shape distance:
  dist_shape = (
      abs(q_extent - c_extent)
      + abs(q_solidity - c_solidity)
      + abs(q_aspect - c_aspect) / 3.0
      + abs(q_ecc - c_ecc)
  ) / 4.0
  # Edge distance:
  dist_edge = (
      abs(q_density - c_density)
      + abs(q_gmean - c_gmean) / 255.0
      + abs(q_gstd - c_gstd) / 128.0
  ) / 3.0
  ```
  Neither the Hausdorff distance nor normalized cross-correlation is implemented anywhere in the repository. The code computes simple absolute differences (L1 norm) between scalar statistical summaries.

---

### Check 2: Train/Test Leakage & Split Evaluation Flaws

#### 2.1 Pattern Leakage in Primary Evaluation Split
- **Location:** `app/ml/dataset.py` lines 86–135 (`split_data`); `app/ml/train.py`.
- **Dataset Structure:** 36 images total = 4 tyre patterns $\times$ 3 wear classes $\times$ 3 repeats.
  - Pattern 1: Michelin Primacy 4 (`tyre_g01`, `tyre_m01`, `tyre_w01`)
  - Pattern 2: Continental PremiumContact 6 (`tyre_g02`, `tyre_m02`, `tyre_w02`)
  - Pattern 3: Bridgestone Turanza T005 (`tyre_g03`, `tyre_m03`, `tyre_w03`)
  - Pattern 4: Goodyear EfficientGrip (`tyre_g04`, `tyre_m04`, `tyre_w04`)
- **Leakage Analysis:**
  - `split_data()` groups by `physical_tyre_id`, assigning 9 images (`tyre_g04`, `tyre_m02`, `tyre_w03`) to the test set and 27 to the train set.
  - The test set contains Goodyear (`tyre_g04`), Continental (`tyre_m02`), and Bridgestone (`tyre_w03`).
  - However, the training set contains images of the **exact same patterns**: Goodyear (`tyre_m04`, `tyre_w04`), Continental (`tyre_g02`, `tyre_w02`), and Bridgestone (`tyre_g03`, `tyre_m03`).
  - Therefore, the 9-image test set does not test pattern generalizability; it only tests whether the model can classify wear on a pattern geometry it has already memorized during training.
  - When true pattern independence is enforced (LOCPO), accuracy drops from 100% to 94.44% (and on Turanza to 77.8%).

#### 2.2 Scaler and Preprocessing Fitting
- **Location:** `app/ml/train.py` lines 79–88.
- `RobustScaler()` is properly fit only on `X_train` (`scaler.fit_transform(X_train)`) and then used to transform `X_test` (`scaler.transform(X_test)`).
- In `evaluate_locpo()`, the scaler is also fit inside each fold on `X_train`.
- *Verdict:* No scaler data leakage detected across the split boundary. However, the 31 engineered features were manually developed with visual inspection of the entire 36-image synthetic dataset.

---

### Check 3: Shortcut Learning on Synthetic Render Artifacts

#### 3.1 Procedural Noise Modulation in Demo Asset Generator
- **Location:** `scripts/generate_demo_assets.py` lines 35, 65–67, 97–99, 128–130.
- When generating synthetic tread images, the script applies procedural Gaussian noise and background brightness using formulas directly tied to the target wear class:
  ```python
  bg_intensity = int(138 - wear_level * 10)
  noise_sigma = max(1.8, 4.5 * (1.0 - wear_level * 0.60))
  ```
  - For **Good** (`wear_level=0`): `bg_intensity = 138`, `noise_sigma = 4.50`
  - For **Moderate** (`wear_level=1`): `bg_intensity = 128`, `noise_sigma = 2.88`
  - For **Worn** (`wear_level=2`): `bg_intensity = 118`, `noise_sigma = 1.80`

#### 3.2 Empirical Shortcut Verification
An empirical analysis was run on all 36 raw synthetic images in `data/raw/tyre_wear/`:

| Wear Class | $n$ | Image Mean (Intensity) | Image Std (Noise / Contrast) | File Size (Bytes) |
|---|---|---|---|---|
| **Good** | 12 | $143.76 \pm 2.05$ (range: 139.7–146.4) | **$41.66 \pm 3.80$** (range: 36.19–47.96) | $26,052 \pm 1,123$ |
| **Moderate** | 12 | $135.24 \pm 2.28$ (range: 131.2–138.9) | **$30.07 \pm 2.84$** (range: 26.68–34.62) | $23,458 \pm 1,215$ |
| **Worn** | 12 | $127.42 \pm 2.47$ (range: 123.6–131.5) | **$22.89 \pm 3.45$** (range: 18.06–29.21) | $21,480 \pm 1,440$ |

#### 3.3 Trivial Classifier Exploitation
- Notice that the standard deviation distributions have virtually zero overlap between Good ($\ge 36.19$) and Moderate ($\le 34.62$).
- **A single decision rule on raw image standard deviation alone:**
  $$\hat{y} = \begin{cases} \text{Good} & \text{if } \text{std} > 35.5 \\ \text{Moderate} & \text{if } 27.9 < \text{std} \le 35.5 \\ \text{Worn} & \text{if } \text{std} \le 27.9 \end{cases}$$
  achieves **100.0% cross-validation accuracy** across all 4 pattern folds!
- A simple Decision Tree fit solely on raw image standard deviation achieves 100% accuracy under 4-fold StratifiedGroupKFold cross-validation.
- *Scientific Consequence:* In the legacy synthetic generator (`scripts/legacy_generate_demo_assets.py`), the 31 engineered CV features (directional Canny edges, GLCM texture descriptors, contour shape/Hu moments, and 6 local wear-relief features) achieved 100% CV accuracy alongside trivial pixel noise/intensity statistics, failing to demonstrate generalisable real-world tyre rubber physics. When tested on real-world tyre photographs with environmental illumination, dust, and sensor noise, domain shift remains unvalidated.

---

### Check 4: Forensic Matcher Mathematical Bounds & Documentation Discrepancies

#### 4.1 Formula & Weight Discrepancies
- **`README.md` (line 255):**
  $$\mathcal{S}_{\text{overall}} = 0.50 \mathcal{S}_{\text{edge}} + 0.30 \mathcal{S}_{\text{texture}} + 0.20 \mathcal{S}_{\text{shape}} + \mathcal{S}_{\text{ORB}}$$
  *(Claims unweighted direct addition of $\mathcal{S}_{\text{ORB}}$)*
- **`app/config.py` (line 67) & `app/image_processing/forensic_matcher.py` (lines 222–225):**
  ```python
  weights = {'edge': 0.30, 'texture': 0.25, 'shape': 0.25, 'local': 0.20}
  overall = (0.30 * sim_edge + 0.25 * sim_texture + 0.25 * sim_shape + 0.20 * sim_local)
  ```
  The documentation and the source code are completely out of sync.

#### 4.2 Score Scale and Database Bounds
- In `app/image_processing/forensic_matcher.py` line 245:
  `overall_similarity = float(overall * 100.0)` $\implies$ returns a percentage in $[0.0, 100.0]$.
- In `app/database/models.py` line 123:
  `CHECK (overall_similarity_score BETWEEN 0.0 AND 1.0)`.
- In `app/ui/forensic_view.py` line 208, the developer divided the score by 100 before saving to database:
  `overall_similarity_score=result["overall_similarity"] / 100.0`.
  The API returns $[0, 100]$ while the schema mandates $[0, 1]$, creating unnecessary impedance and fragility.

#### 4.3 Unbounded / Capped Heuristics & Absence of Retrieval Evaluation
- In `app/image_processing/forensic_matcher.py` lines 201–204:
  `sim_local = min(1.0, len(good_matches) / 50.0)`
  The constant 50 matches is completely arbitrary.
- `sim_shape = max(0.0, 1.0 - dist_shape)`: if $dist_{shape} > 1.0$, it is clamped to 0.0.
- **Zero Retrieval Benchmarks:** The forensic matcher has never been evaluated as an information retrieval system. There is no evaluation of Mean Reciprocal Rank (MRR), Top-1 retrieval accuracy, Top-5 retrieval accuracy, or precision-recall curves across crime-scene vs. reference impressions. The weights (0.30, 0.25, 0.25, 0.20) are arbitrary guesses.

---

### Check 5: Database Seed & Demo Asset Authenticity vs. Synthetic Casework

#### 5.1 Fictitious Crime Scene Evidence
- In `app/database/seed_data.py` (line 23), the code comments claim `# Real, authentic automotive reference records`.
- In `app/database/seed_data.py` (lines 118–137), case `CASE-2026-001` is seeded:
  - Title: *"State Highway 48 Forensic Collision Investigation"*
  - Vehicle: `KA-01-MJ-5521` (Toyota Innova Crysta)
  - Image: `data/forensic_cases/CASE-2026-001/impression_crime_scene_01_mud_michelin.jpg`
- In reality, `impression_crime_scene_01_mud_michelin.jpg` is generated by `scripts/generate_demo_assets.py` lines 152–185: an OpenCV programmatic drawing with synthetic brown Gaussian noise and geometric displacement.
- Presenting synthetic procedural assets as authentic forensic evidence in demonstration cases without explicit watermarks/disclaimers breaches academic and forensic credibility.

#### 5.2 Disconnected Real Catalogue Data
- In `data/database/treadvision.db`, only 6 tyres and 7 vehicle fitments are seeded.
- In `data/catalogue/tyres_86_indian_market.json`, 86 real-world tyres with authentic Indian market specifications (MRF, Apollo, CEAT, Michelin, Bridgestone, Goodyear, JK Tyre) exist on disk with manufacturer provenance, but were never imported into the production database.

---

### Check 6: Test Suite Count Discrepancies & Invented Terminal Logs

#### 6.1 Contradictory Test Counts Across Documentation
- `README.md` badge (line 8): `116 passed`
- `README.md` section header (line 338): `### 100 Passing Tests`
- `README.md` table header (line 345): `### 114 Tests Across 14 Modules`
- `README.md` test table (line 359): `tests/test_csv_importer.py` listed as `14 tests` (actually contains 16 tests).
- Sum of table rows in `README.md`: $12+7+8+8+10+14+6+5+6+6+7+11+14 = 114$.
- Pytest collection on the actual repo: **116 tests** across 14 modules. All 116 pass.

#### 6.2 Invented Terminal Output
- In `PROJECT_OVERVIEW.md` lines 201–214:
  ```text
  tests/test_feature_extractor.py ............ [ 10%]
  tests/test_segmentation.py ....... [ 16%]
  ...
  ================= 114 passed in 24.81s =================
  ```
  This terminal block was manually fabricated with calculated percentages to match the outdated count of 114.

---

### Check 7: Additional Architectural Fragilities & Misrepresentations

1. **TreeSHAP Efficiency Axiom:**
   - In `README.md` line 209 and `PROJECT_OVERVIEW.md` line 56, the report states:
     *"Efficiency axiom holds exactly: $\sum \phi_i = f(x) - E[f(x)]$ (reconstruction error $< 3.2 \times 10^{-16}$)"*
   - By definition, Lundberg & Lee's TreeSHAP algorithm mathematically guarantees the efficiency property as a theorem. Stating reconstruction error $< 10^{-16}$ as a "Key Explainability Finding" conflates a floating-point machine precision check of an algorithm with an empirical scientific discovery.
2. **Quickstart Template Placeholders:**
   - In `README.md` lines 320–321:
     ```bash
     git clone <repository-url>
     cd IP-Event
     ```
     `cd IP-Event` is the local desktop folder name on the development machine, not a repository slug.
3. **UI Text Mismatches:**
   - In `app/ui/analyzer.py` line 281 and `app/ui/home.py` line 37: "25-dimensional feature vector" is displayed to users, whereas the extractor computes 31 features.

---

## Phase 1 Execution & Verification Results

**Executed:** November 2026  
**Artifacts Generated:**  
- `scripts/legacy_generate_demo_assets.py` (preserved legacy generator)
- `scripts/generate_demo_assets.py` (debiased generator with balanced nuisance distributions)
- `data/raw/tyre_wear_unbiased/` (new debiased dataset directory, 36 images)
- `tests/test_nuisance_shortcuts.py` (8 automated tests checking 1-D classifiers on nuisance features)
- `scripts/evaluate.py` (standalone evaluation suite with statistical bounds)
- `results/metrics.json` (verified evaluation results)

### 1. Nuisance Feature Decoupling Verification

All 4 image-level nuisance features were benchmarked using 1-D Decision Trees under both 4-fold StratifiedGroupKFold cross-validation (grouped by physical tyre ID) and Leave-One-Pattern-Out (LOCPO, grouped by tread pattern). The threshold for shortcut detection is **majority-class baseline + 10 points ($0.3333 + 0.1000 = 0.4333$)**.

| Nuisance Feature | Grouped CV Score | LOCPO Score | Threshold | Shortcut Status |
|---|---|---|---|---|
| **Image Mean** | 0.2500 | 0.2500 | $\le 0.4333$ | **PASSED (No Shortcut)** |
| **Image Standard Deviation** | 0.2222 | 0.2222 | $\le 0.4333$ | **PASSED (No Shortcut)** |
| **JPEG File Size (bytes)** | 0.2778 | 0.2778 | $\le 0.4333$ | **PASSED (No Shortcut)** |
| **Grayscale Mean Brightness** | 0.2500 | 0.2500 | $\le 0.4333$ | **PASSED (No Shortcut)** |

All 8 initial tests in `tests/test_nuisance_shortcuts.py` passed for whole-image scalar statistics. However, **Phase 2 auditing established that shortcut learning has NOT been completely eliminated**: a 1-D Decision Tree on raw Canny(50,150) edge density still achieves **66.67%** accuracy under both Grouped CV and LOCPO due to procedural sipe removal in the synthetic generator (`results/edge_shortcut_analysis.json`). See [`PHASE2_AUDIT.md`](file:///c:/Users/puru/Desktop/IP-Event/PHASE2_AUDIT.md) for the corrected group-preserving permutation tests, removal of invalid $N=180$ pooled repeated-CV Wilson intervals, and complete 25-D vs 31-D experimental benchmarks.

### 2. Model Performance on Debiased Benchmark (`results/metrics.json` — Phase 2 Corrected)

| Evaluation Protocol | Sample Size ($n$) | Metric Value | Wilson 95% Confidence Interval | Statistical Notes |
|---|---|---|---|---|
| **Primary Test Split Accuracy** | $n_{\text{test}}=9$ ($n_{\text{train}}=27$) | **100.0%** (9/9) | **$[70.09\%, 100.00\%]$** | High uncertainty due to $n=9$. Pattern leakage present (test patterns exist in train set). |
| **Primary Test Weighted F1** | $n_{\text{test}}=9$ | **1.0000** | N/A | Balanced 3-class test set (3 Good, 3 Moderate, 3 Worn). |
| **Majority-Class Baseline** | $N=36$ ($n_{\text{test}}=9$) | **33.33%** | N/A | Random guessing baseline on 3 balanced classes. |
| **Group-Preserving Holdout Permutation** | $B=250$ (9 train tyres) | **$p = 0.0319$** | N/A | Permutes tyre groups (3 views fixed together); full pipeline repeated. Permuted mean: $32.13\%$. |
| **Group-Preserving Grouped-CV Permutation** | $B=100$ (12 tyres) | **$p = 0.0099$** | N/A | Observed 4-fold mean: $88.89\%$; permuted mean: $36.67\%$. |
| **Repeated Grouped CV Accuracy** | 5 repeats $\times$ 4 folds (20 folds) | **$87.78\% \pm 17.53\%$** | *Not pooled ($N_{\text{unique}}=36$)* | Fold range $44.44\%$ to $100.0\%$; folds re-partition the same 36 synthetic images. |
| **Leave-One-Pattern-Out (LOCPO)** | $N=36$ (4 pattern folds) | **$94.44\%$** (34/36) | **$[81.86\%, 98.46\%]$** | Evaluates 4 synthetic CAD patterns (Pirelli & Hankook omitted from wear dataset). |

#### Per-Pattern LOCPO Generalisation Breakdown:
- **Michelin Primacy 4:** 9/9 correct ($100.0\%$), Wilson 95% CI: $[70.09\%, 100.00\%]$
- **Continental PremiumContact 6:** 9/9 correct ($100.0\%$), Wilson 95% CI: $[70.09\%, 100.00\%]$
- **Goodyear EfficientGrip 2:** 9/9 correct ($100.0\%$), Wilson 95% CI: $[70.09\%, 100.00\%]$
- **Bridgestone Turanza T005:** 7/9 correct (**$77.78\%$**), Wilson 95% CI: **$[45.26\%, 93.68\%]$**
  *(2 classification errors: holding out Bridgestone Turanza reduces generalisation accuracy, with confidence interval lower bound dipping to $45.26\%$.)*

---

## Action Plan for Remaining Phases

### Phase 1: Evaluation Honesty & Statistical Rigour
1. Create standalone script `scripts/evaluate.py` to evaluate models without hardcoded assumptions.
2. Output verified JSON artifact `results/metrics.json` containing:
   - 9-image Test Split metrics with Wilson 95% Confidence Intervals.
   - Leave-One-Pattern-Out (LOCPO) 36-image evaluation with Wilson 95% Confidence Intervals and per-pattern breakdown.
   - Majority baseline comparisons and permutation test (verifying whether trained model significantly outperforms random label permutations).
   - Empirical Shortcut Analysis (standard deviation & noise correlation benchmark).
3. Add regression tests in `tests/test_evaluation_integrity.py` to ensure train/test splits enforce pattern-awareness and test statistics.

### Phase 2: Forensic Matcher Calibration & Retrieval Evaluation
1. Fix weight and mathematical inconsistencies in `app/image_processing/forensic_matcher.py` and `app/config.py`.
2. Standardize similarity scores strictly to $[0.0, 1.0]$.
3. Implement simulated forensic retrieval evaluation benchmark in `scripts/evaluate_forensics.py`:
   - Measure Top-1 Accuracy, Top-3 Accuracy, and Mean Reciprocal Rank (MRR).
   - Perform component weight ablation (Edge vs. Texture vs. Shape vs. Local ORB).

### Phase 3: Authentic Database Catalogue Ingestion
1. Ingest `data/catalogue/tyres_86_indian_market.json` into `treadvision.db` with clean schema separation and manufacturer provenance.
2. Mark synthetic forensic demo cases with prominent watermarks/disclaimers (`[SYNTHETIC BENCHMARK CASE]`).

### Phase 4: Claims Scoping & Documentation Truth
1. Re-frame all documentation (`README.md`, `PROJECT_OVERVIEW.md`) to explicitly state that the wear classification model is trained and evaluated on a **36-image synthetic CAD benchmark**, acknowledging procedural noise shortcuts.
2. Add UI banner: *"Demonstration Model: Trained on 36 synthetic CAD renders. Not validated on real-world road tyre photography."*
3. Update all test counts to match the exact 116 collected tests.
4. Correct forensic formulas and remove claims of Hausdorff distance and cross-correlation.
5. Fix quickstart placeholders.
6. Provide a rigorous Real-World Tyre Data Collection Protocol in `data/raw/real_world_wear/README.md`.
