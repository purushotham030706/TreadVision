# TreadVision: Project Overview & Comprehensive Technical Architecture

**Platform Name**: TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence  
**Institution**: Department of Computer Science and Engineering, JSS Science and Technology University (SJCE), Mysuru  
**Academic Guides**: Dr. Trisiladevi C. Nagavi (Associate Professor) & Prof. B. S. Shankara (Assistant Professor)  
**Repository Working Tree**: `C:\Users\puru\Desktop\IP-Event`  
**License**: Proprietary — Copyright © 2026 Purushotham Mahesh. All Rights Reserved. (See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md))  

---

## 1. Executive Summary & Problem Formulation

Pneumatic tyres are the sole physical medium transmitting tractive, braking, and steering forces between a motor vehicle and the road surface. As tyres accumulate mileage, mechanical friction against road aggregates abrades the tread rubber, reducing circumferential groove depth from new-tyre levels (7.5 mm–8.5 mm) toward zero. When tread depth drops below the statutory legal limit of **1.6 mm** (enforced across the UK, EU, and India), fluid evacuation channels fail during wet weather, causing dynamic hydroplaning (aquaplaning), loss of vehicular control, and up to a 300% increase in stopping distance. Traditional inspection relies on mechanical depth gauges, which are subjective, labor-intensive, and rarely utilized proactively by vehicle owners.

Simultaneously, tyre tread patterns represent critical physical trace evidence in criminal and collision investigations. Vehicles traversing unpaved earth, mud, snow, sand, or fresh asphalt leave distinctive two-dimensional and three-dimensional tread impression marks. In hit-and-run incidents and vehicular homicides, tyre marks frequently constitute the sole link between a crime scene and a suspect vehicle. Traditional forensic examination involves manual comparison against printed reference manuals spanning thousands of commercial patterns—a process prone to observer fatigue and delay. Furthermore, manual impression identification is decoupled from vehicle fitment databases, preventing immediate translation into actionable suspect vehicle leads.

**TreadVision** resolves these challenges through a unified, production-grade desktop engineering workstation integrating:
1. **Classical Digital Image Processing (DIP)**: 10-stage deterministic filtering, adaptive thresholding, and multi-domain feature extraction.
2. **Explainable Machine Learning (AI/ML & XAI)**: Anti-leakage group-stratified classification (Good, Moderate, Worn) with historical TreeSHAP XAI analysis and Phase 2 unbiased CV/LOCPO validation.
3. **Forensic Multi-Criteria Pattern Matching**: Mathematical similarity ranking fusing bounded L1 edge, GLCM texture, contour shape/Hu moments, and ORB keypoints.
4. **Relational Database Management (DBMS)**: An ACID-compliant SQLite relational architecture linking tyres, sizes, vehicle fitments, precomputed feature vectors, and forensic case dossiers.

---

## 2. Complete System Architecture

TreadVision is organized into four core operational modules and an offline scientific research and explainability engine:

```
+-----------------------------------------------------------------------------------------+
|                                    TreadVision                                          |
+-----------------------------------------------------------------------------------------+
  |
  +---> [Module 1] Tyre Tread Analyzer (Inspection Station)
  |     - Ingests surface imagery (JPEG, PNG, WEBP)
  |     - 10-Stage DIP pipeline (Bilateral, CLAHE, Otsu, Adaptive Canny, GLCM, Hu moments)
  |     - 31-Dimensional feature fusion vector assembly
  |     - Random Forest classification (Good / Moderate / Worn) with ensemble vote consensus
  |
  +---> [Module 2] Tyre Replacement Advisor (Decision Support)
  |     - Statutory 1.6 mm legal depth threshold evaluation
  |     - Remaining safe operational mileage estimation
  |     - Automated relational queries retrieving exact OEM-compatible replacement tyres
  |
  +---> [Module 3] Tyre Tread Database & Technical Reference Catalogue
  |     - Relational knowledge base spanning 12 normalized tables, 1 analytical view, and 2 SQLite triggers
  |     - Multi-criteria filtering by manufacturer, model, speed rating, and axle fitment
  |     - CSV Dataset Ingestion Workstation (Formats A, B, C) with cryptographic deduplication
  |
  +---> [Module 4] Forensic Tread Impression Matcher (Forensic Workstation)
  |     - Forensic case dossier management with SHA-256 evidence integrity hashing
  |     - Multi-criteria similarity scoring: 0.30 S_edge + 0.25 S_texture + 0.25 S_shape + 0.20 S_local (renormalized when ORB unavailable)
  |     - Automated ranking of candidate patterns linked to verified OEM vehicle fitments
  |
  +---> [Research Engine] Explainable AI (XAI) & Validation Suite
        - Production 150-tree RF TreeSHAP attributions (max recon error 4.44e-16)
        - Phase 2 group-preserving repeated CV, Wilson 95% CIs, and permutation significance testing
        - Leave-One-CAD-Pattern-Out (LOCPO) validation across 4 wear patterns
```

---

## 3. Digital Image Processing (DIP) Pipeline

Tread rubber is an optically diffuse, low-albedo elastomeric material with minimal chromatic variance. TreadVision employs a deterministic 10-stage classical DIP pipeline grounded in spatial filtering and differential geometry:

1. **Image Validation**: Verifies file readability and validates spatial dimensions ($W \ge 64$, $H \ge 64$ pixels).
2. **Standardised Resizing**: Standardizes images to $512 \times 512$ pixels (`DEFAULT_IMAGE_SIZE`) using area-based interpolation (`cv2.INTER_AREA`) for decimation to prevent moiré aliasing.
3. **Grayscale Conversion**: Applies ITU-R BT.601 perceptual luminance weighting:
   $$Y(x, y) = 0.299 \cdot R(x, y) + 0.587 \cdot G(x, y) + 0.114 \cdot B(x, y)$$
4. **Bilateral Filtering**: Edge-preserving spatial smoothing combining a spatial Gaussian kernel $g_s$ with a radiometric range Gaussian kernel $f_r$ ($d=9, \sigma_{\text{color}}=75, \sigma_{\text{space}}=75$):
   $$I^{\text{filtered}}(x) = \frac{1}{W_p} \sum_{x_i \in \Omega} I(x_i) f_r(\|I(x_i) - I(x)\|) g_s(\|x_i - x\|)$$
   Attenuates high-frequency sensor noise across flat rubber blocks while preserving sharp groove boundaries.
5. **Contrast Limited Adaptive Histogram Equalization (CLAHE)**: Operates across an $8 \times 8$ grid of contextual tiles with a clip limit of 2.0, mitigating groove self-shadowing without noise over-amplification.
6. **Otsu Global Binarization**: Computes optimal threshold $t^*$ maximizing inter-class variance $\sigma_B^2(t) = \omega_0(t)\omega_1(t)[\mu_0(t) - \mu_1(t)]^2$.
7. **Morphological Closing**: Applies dilation followed by erosion with a $3 \times 3$ default structuring element to bridge fine intra-rib gaps while maintaining circumferential channel geometry.
8. **Adaptive Canny Edge Detection**: Dynamically calculates dual hysteresis thresholds using Otsu's optimal thresholding on the normalized Sobel gradient magnitude distribution ($M = \sqrt{S_x^2 + S_y^2}$):
   $$T_{\text{high}} = \frac{T_{\text{otsu}}}{255} \cdot \max(M), \quad T_{\text{low}} = 0.40 \cdot T_{\text{high}}$$
   $$T_{\text{lower}} = \text{clamp}(\lfloor T_{\text{low}} \rfloor, 15, 120), \quad T_{\text{upper}} = \text{clamp}(\lfloor T_{\text{high}} \rfloor, 40, 220)$$
   Followed by connected-component structural edge filtering ($\ge 12\text{ px}$) to eliminate isolated speckle noise while preserving continuous groove boundaries.
9. **Continuous Gradient Operators**: Computes horizontal $G_x$ and vertical $G_y$ Sobel spatial derivatives, yielding continuous gradient magnitude $G = \sqrt{G_x^2 + G_y^2}$ and orientation $\theta = \arctan(G_y / G_x)$.
10. **Unified Feature Fusion**: Assembles the extracted mathematical descriptors into a cohesive 31-dimensional representation.

---

## 4. 31-Dimensional Feature Fusion Representation

The 31-dimensional feature vector ($x \in \mathbb{R}^{31}$) unifies four complementary descriptor domains:

| Sub-Vector Domain | Count | Descriptors | Physical Degradation Significance |
| :--- | :---: | :--- | :--- |
| **Edge Descriptors** | 5 | `edge_total_density`, `edge_horiz_density`, `edge_vert_density`, `edge_orient_mean`, `edge_orient_std` | Quantifies total boundary transitions, directional sipe densities, and orientation dispersion across tread blocks. |
| **GLCM Texture Descriptors** | 6 | `texture_contrast`, `texture_dissimilarity`, `texture_homogeneity`, `texture_energy`, `texture_correlation`, `texture_asm` | Second-order gray-level spatial co-occurrence across $0^\circ, 45^\circ, 90^\circ, 135^\circ$; measures rubber surface pitting and abrasion. |
| **Morphological Shape Descriptors** | 7 | `shape_area_ratio`, `shape_perimeter_ratio`, `shape_aspect_ratio`, `shape_extent`, `shape_solidity`, `shape_circularity`, `shape_equiv_diameter` | Captures macroscopic rib geometry, convexity, compactness, and equivalent circular diameter. |
| **Hu Invariant Moments** | 7 | `hu_moment_1`, `hu_moment_2`, `hu_moment_3`, `hu_moment_4`, `hu_moment_5`, `hu_moment_6`, `hu_moment_7` | 7 non-linear algebraic central moments invariant to 2D scale, translation, and rotation. |
| **Wear-Related Image Descriptors** | 6 | `groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, `local_groove_continuity`, `local_texture_contrast`, `groove_wall_gradient` | Quantifies relative channel-to-land contrast, valley prominence, sipe gradient density, block texture contrast, and groove wall slope steepness (categorical wear heuristics, not physical mm gauges). |

Features are standardized via `StandardScaler` fitted exclusively on training splits to prevent data leakage.

---

## 5. Machine Learning Architecture & Technical Audit

### 5.1 Classifier Governance & Production Model
TreadVision evaluates three supervised learning algorithms on standardized 31-D features (`StandardScaler` fitted strictly on training folds):
- **Random Forest (Active Production Engine — `models/wear_classifier_rf.joblib`)**: 150 decision trees (`max_depth=10`, `min_samples_split=2`, `random_state=42`). Verified provenance-aligned with the Phase 1 unbiased `StandardScaler` (`models/scaler.joblib`) and `AVAILABLE` for runtime inference. Output confidence scores represent tree ensemble vote fractions, not calibrated Bayesian posteriors.
- **SVM (RBF) & KNN ($k=5$) (Legacy Weights Unavailable at Runtime; Isolated Phase 2 Benchmarks)**: Legacy `models/wear_classifier_svm.joblib` and `models/wear_classifier_knn.joblib` were trained on the legacy biased dataset whereas `models/scaler.joblib` was updated in Phase 1; `WearInferenceEngine` explicitly marks them **`UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH`** and refuses runtime inference loading without silent substitution. Unbiased comparative benchmarks across RF, SVM, and KNN (both 25-D and 31-D) live separately in `models/experimental/` and `results/metrics.json`.

### 5.2 Anti-Leakage Cross-Validation (Phase 2 Unbiased Benchmark — 4 Patterns, 36 Images)
To eliminate multi-view leakage, group-preserving splits partition strictly by physical tyre unit (`tyre_g01`–`tyre_w04`). On the Phase 1 unbiased synthetic CAD dataset (`data/raw/tyre_wear_unbiased/`, 36 images across 12 physical tyres and 4 patterns):
- **Primary Holdout (`n_train=27`, `n_test=9`)**: RF 31-D achieves `100.0%` (`9/9`, Wilson 95% CI `[70.09%, 100.0%]`, permutation $p=0.0319$), SVM 31-D `100.0%` ($p=0.0398$), KNN 31-D `55.56%` (`[26.67%, 81.12%]`, $p=0.2470$ NS). *(Note: train and test both share the same 4 CAD pattern families.)*
- **5x4 Repeated Grouped CV (`20` folds re-partitioning the same 36 images)**: RF 31-D `87.78% ± 17.53%` (`[44.4%, 100.0%]`, CV permutation $p=0.0099$), SVM 31-D `87.22% ± 7.26%` ($p=0.0198$), KNN 31-D `58.89% ± 15.75%` ($p=0.1089$ NS).
- *(Historical Pre-Audit Reference on biased `tyre_wear/`: legacy 3-fold inner group CV reported `96.30%`.)*

### 5.3 Out-of-Distribution Generalisation (LOCPO — 4 Wear Patterns vs. 6 Forensic Patterns)
Leave-One-CAD-Pattern-Out (LOCPO) holds out one complete CAD pattern family per fold across the **4** wear classification patterns (whereas the full **6** reference patterns—adding **Pirelli Cinturato P7** and **Hankook Ventus Prime 4**—are used exclusively in forensic matching; see `results/pattern_accounting.json`). Note also that adding the 6 wear-related descriptors did not improve RF generalization (`94.44%` LOCPO for both 25-D and 31-D; `88.89%` vs `87.78%` CV). On unbiased RF 31-D:
- **Fold 1 (Michelin Primacy 4)**: 100.0% (9/9 correct, Wilson 95% CI `[70.09%, 100.0%]`)
- **Fold 2 (Continental PremiumContact 6)**: 100.0% (9/9 correct, Wilson 95% CI `[70.09%, 100.0%]`)
- **Fold 3 (Bridgestone Turanza T005)**: 77.78% (7/9 correct, Wilson 95% CI `[45.26%, 93.68%]`; 2 Moderate instances classified as Worn)
- **Fold 4 (Goodyear EfficientGrip 2)**: 100.0% (9/9 correct, Wilson 95% CI `[70.09%, 100.0%]`)
- **Overall LOCPO Mean**: **94.44% (34/36 correct, Wilson 95% CI `[81.86%, 98.46%]`)** (SVM 31-D: `91.67%`; KNN 31-D: `94.44%`).

> **Synthetic Domain & Edge-Density Shortcut Limitation**: All 36 wear images are synthetic CAD renders, not real-world tyre photographs. Phase 2 ablation further established that procedural sipe removal creates a strong synthetic edge-density proxy (`66.67%` 1-D image-level accuracy; group Spearman $\rho = -0.9461$, group permutation $p=0.0002$ across $n=12$ tyres); shortcut learning is not completely eliminated.

### 5.4 Neural Network Status & Rigorous Architectural Evaluation
**Current Status**: No neural network was trained or evaluated in this project. The production system strictly utilizes classical computer vision feature extraction combined with ensemble machine learning (Random Forest, SVM, KNN).

**Theoretical Design Rationale**:
1. *Sample Size Constraints & Overfitting*: Deep convolutional architectures (e.g., ResNet, EfficientNet) and Vision Transformers typically require tens of thousands of diverse training images to converge without catastrophic overfitting. In small-sample regimes (such as our 36-sample CAD dataset), training deep networks from scratch or fine-tuning without massive regularization risks severe memorisation and catastrophic failure on unseen tread geometries.
2. *Sample Efficiency of Tree Ensembles*: Random Forest fits 150 orthogonal trees over 31 physically engineered descriptors. The ratio of 36 samples to 31 domain-separated features is well-suited for tree ensemble partitioning, where each decision split operates on orthogonal, physically grounded thresholds.
3. *Axiomatic vs. Heuristic Explainability*: TreeSHAP calculates exact, polynomial-time Shapley values satisfying the efficiency, symmetry, and additivity axioms. Neural network explainability methods (Grad-CAM, Integrated Gradients) are heuristic, sensitive to gradient saturation, and do not provide game-theoretic uniqueness guarantees.
4. *Hardware Accessibility*: Classical feature extraction and Random Forest inference execute entirely on commodity CPU hardware with minimal memory footprint, eliminating dependencies on dedicated GPU accelerators.

**Proposed Future Deep Architecture**: When large-scale datasets spanning tens of thousands of physical vehicle inspections become available, future extensions will explore semantic segmentation backbones (e.g., Mask R-CNN or U-Net) for automated groove boundary delineation and Vision Transformers for multi-view representation learning.

---

## 6. Explainable AI (XAI) via Production TreeSHAP
Running `shap.TreeExplainer` on the active production 150-tree RF (`models/wear_classifier_rf.joblib` + `models/scaler.joblib` over `data/raw/tyre_wear_unbiased/`) yields:
- **Efficiency Axiom Check**: Reconstructs uncalibrated tree vote predictions $f(x) - \mathbb{E}[f(x)]$ with max absolute reconstruction error `4.44e-16` across all 36 renders.
- **Top Global Attribution Drivers (Mean `|SHAP|`)**: `#1 shape_area_ratio (0.0640)`, `#2 shape_equiv_diameter (0.0422)`, `#3 hu_moment_1 (0.0410)`, `#4 texture_dissimilarity (0.0345)`, `#5 edge_horiz_density (0.0230)`.
- **5-Group Attribution Shares**: Morphological Shape `38.32%`, Edge `21.70%`, GLCM Texture `19.99%`, Hu Moments `15.47%`, Engineered Wear-Related Descriptors (6) `4.51%`.
- *(Historical Note: Legacy pre-Phase-1 SHAP outputs on the biased `tyre_wear/` dataset are preserved in `reports/ai_ml/phase3/phase3_2/` strictly for regression test compatibility.)*

---

## 7. Multi-Criteria Forensic Tread Impression Matching

Implemented in `app/image_processing/forensic_matcher.py` using `FORENSIC_WEIGHTS` (`0.30 / 0.25 / 0.25 / 0.20`), forensic impression matching ranks crime-scene evidence against the **6** reference tyre patterns using a bounded similarity fusion:
- When ORB keypoints yield at least one Lowe's-ratio match:
  $$\mathcal{S}_{\text{overall}}(Q, R) = 0.30 \cdot \mathcal{S}_{\text{edge}} + 0.25 \cdot \mathcal{S}_{\text{texture}} + 0.25 \cdot \mathcal{S}_{\text{shape}} + 0.20 \cdot \mathcal{S}_{\text{local}}$$
- **$\mathcal{S}_{\text{edge}}$ (weight 0.30)**: Bounded $1 - L_1$ similarity across `total_edge_density` ($0.5$), `horizontal_edge_density` ($0.3$), and `vertical_edge_density` ($0.2$).
- **$\mathcal{S}_{\text{texture}}$ (weight 0.25)**: Bounded $1 - L_1$ similarity across 6 normalized GLCM properties (`contrast/50`, `dissimilarity/20`, `homogeneity`, `energy`, `correlation/2`, `ASM`).
- **$\mathcal{S}_{\text{shape}}$ (weight 0.25)**: Bounded $1 - L_1$ similarity across `area_ratio`, `solidity`, `circularity`, and mean normalized diff of 7 log-Hu moments (`diff_hu / 15.0`).
- **$\mathcal{S}_{\text{local}}$ (weight 0.20)**: `good_matches / min(des1, des2)` using ORB descriptors, Hamming `BFMatcher`, and Lowe's ratio test ($0.75$). When zero matches or $<2$ keypoints occur, weights renormalize to `0.30 / 0.25 / 0.25` (sum `0.80`). Note: weights are domain-chosen heuristics without physical cast retrieval evaluation.
- **Forensic Disclaimer**: Similarity scores represent comparative investigative triage rankings, not definitive individualized legal identification.

---

## 8. Relational Database Management Architecture (DBMS)

The persistence layer is implemented in SQLite 3 managed via SQLAlchemy ORM (Declarative Base), operating in Write-Ahead Logging (WAL) mode (`PRAGMA journal_mode = WAL;`) with foreign key enforcement (`PRAGMA foreign_keys = ON;`).

### 8.1 Schema Overview (12 Tables + 1 Analytical View + 2 SQLite Triggers)
1. `tyres`: Core tyre catalogue (manufacturer, model, pattern_name, category, construction, description).
2. `tread_patterns`: Pattern geometry specifications (image_path, pattern_type, symmetry, groove_count, description; FK `tyre_id` UNIQUE).
3. `tyre_sizes`: Dimensional sizes (width, aspect_ratio, rim_diameter, load_index `VARCHAR(20)`, speed_rating; FK `tyre_id`).
4. `vehicles`: OEM vehicle specifications (manufacturer, model, generation, year_from, year_to).
5. `fitments`: Associative junction table linking tyres and vehicles (size, fitment_type, source; FKs `tyre_id`, `vehicle_id`).
6. `tread_features`: Precomputed reference 31-D feature vectors and serialized JSON descriptors (FK `tyre_id` UNIQUE).
7. `investigations`: Forensic case dossiers (case_number UNIQUE, title, investigation_date, description, location, status `CHECK ('Active','Under Review','Closed','Archived')`, is_archived, archived_at, created_at).
8. `evidence_images`: Physical impression evidence (image_path, original_filename, image_format, image_width, image_height `CHECK(width>0 AND height>0)`, upload_timestamp, image_checksum `VARCHAR(64)` nullable/indexed; FK `investigation_id` `RESTRICT`).
9. `evidence_features`: 31-D extracted vectors and descriptors for evidence images (FK `evidence_id` `CASCADE`).
10. `matching_runs`: Forensic matching execution logs (run_number `CHECK >= 1`, matching_method, weights_json, run_timestamp, execution_time_ms, notes; UNIQUE(evidence_id, run_number), UNIQUE(id, evidence_id); FK `evidence_id` `CASCADE`).
11. `match_results`: Forensic candidate rankings (rank `CHECK >= 1`, similarity_score `CHECK >= 0.0 AND <= 100.0`, matching_method, match_details, match_timestamp; UNIQUE(run_id, tread_pattern_id), UNIQUE(run_id, rank); FKs `evidence_id`, `(run_id, evidence_id)` `CASCADE`, `tread_pattern_id` `RESTRICT`). Enforced via `trg_validate_match_result_evidence_id` & `_update`.
12. `wear_dataset_records`: ML dataset repository storing baseline and CSV-imported samples (sample_id UNIQUE, wear_class `CHECK ('Good','Moderate','Worn','good','moderate','worn')`, image_path, image_checksum, pattern_name, physical_tyre_id, source_type, dataset_name, features_json, feature_vector, record_hash UNIQUE).
13. View `v_investigation_summaries`: Aggregated analytical view joining cases, evidence counts, matching runs, and top candidate manufacturers.

### 8.2 Referential Integrity & ACID Compliance
- **Cascading & Restricted Deletion**: `ON DELETE RESTRICT` on `investigations -> evidence_images` and `tread_patterns -> match_results`; `ON DELETE CASCADE` on `evidence_images -> evidence_features`, `evidence_images -> matching_runs`, `evidence_images -> match_results`, and composite `(run_id, evidence_id) -> match_results`.
- **Domain Constraints**: `CHECK(status IN ('Active','Under Review','Closed','Archived'))`, `CHECK(similarity_score >= 0.0 AND similarity_score <= 100.0)`, `CHECK(rank >= 1)`, `CHECK(image_width > 0 AND image_height > 0)`.
- **ACID Guarantees**: Transaction atomicity verified via automated rollback unit tests (`session.rollback()`) and SQLite consistency triggers.

---

## 9. CSV Dataset & Catalogue Importer Workstation

The CSV Importer workstation enables dynamic expansion of datasets and catalogues:
- **Format A (Image-based Wear Dataset)**: Ingests `image_path` + `label`, executes the 10-stage DIP pipeline, and inserts records into SQLite.
- **Format B (Pre-extracted 31-D Features)**: Ingests pre-computed 31 feature columns + `label`, validating bounds ($[0, 1]$ for densities/normalized textures) and bypassing image rendering for instant ingestion.
- **Format C (Tyre Catalogue)**: Ingests commercial catalogue records (`manufacturer`, `model`, `category`, `sizes`).
- **Content-Based Deduplication**: Employs `compute_feature_vector_hash(vec, wear_class)` hashing normalized float values and labels independently of `sample_id`. Renamed identical vectors are rejected.
- **Group Integrity Preservation**: Unassigned samples are clustered into grouped entities (`group_{dataset}_{pattern}`), guaranteeing that intra-batch samples stay bound together in cross-validation splits.
- **Candidate Model Staging**: Retraining outputs strictly to candidate artifacts (`models/candidate_wear_classifier_rf.joblib`, `models/candidate_metrics_rf.json`), preserving production models until verified.

---

## 10. Automated Testing & Verification Suite

TreadVision includes an automated regression suite comprising **147 pytest tests across 18 modules**, covering isolated SQLite CRUD/constraints, CSV ingestion, 10-stage DIP & 31-D feature verification, nuisance-shortcut guards, SSOT accuracy consistency, Phase 2 evaluation integrity, legacy SVM/KNN governance, unified `metrics_rf.json` schema, and Streamlit `AppTest` UI smoke checks (`pytest tests/ -v`).

---

## 11. Technology Stack

- **Programming Language**: Python 3.10+ (64-bit)
- **Computer Vision & Image Processing**: OpenCV (`opencv-python` 4.8.1), scikit-image (0.22.0)
- **Machine Learning & Numerics**: scikit-learn (1.3.2), NumPy (1.26.2), SciPy (1.11.4), Pandas (2.1.3)
- **Model Explainability (XAI)**: SHAP (0.44.0; TreeExplainer)
- **Database & Persistence**: SQLite 3 (3.41.2), SQLAlchemy (2.0.23)
- **User Interface**: Streamlit (1.29.0) with dark automotive engineering styling
- **Testing & Quality Assurance**: pytest (7.4.3), Streamlit AppTest (`streamlit.testing.v1`)
- **Document & Reporting Automation**: python-docx (1.1.0), pywin32 (`win32com.client`)

---

## 12. Setup and Execution Instructions

### 12.1 Prerequisites
- Python 3.10 or higher installed and accessible on PATH.
- Microsoft Windows 10/11 (or Linux/macOS with compatible SQLite/Python).

### 12.2 Installation
```bash
# Clone the repository
git clone https://github.com/purushotham030706/TreadVision.git
cd TreadVision

# Create and activate virtual environment
python -m venv .venv
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 12.3 Running the Application
```bash
# Launch via desktop launcher
python run.py

# Alternatively, launch directly via Streamlit:
streamlit run app/main.py
```
The browser will automatically open to `http://localhost:8501`.

### 12.4 Running the Test Suite
```bash
# Execute all 147 automated unit and integration tests
pytest tests/ -v
```

---

## 13. Author Attribution, Copyright & Third-Party Notices

### Sole Author & Developer
- **Purushotham Mahesh (`01JST24UCS112`)**: Conceived, architected, and implemented the complete TreadVision platform, including the 10-stage classical DIP pipeline, 31-D feature engineering, Random Forest wear classifier and anti-leakage evaluation suite, TreeSHAP XAI analysis, SQLite relational schema, forensic matcher, Streamlit workstation, and automated test suite.

Developed in the context of academic engineering study at the **Department of Computer Science and Engineering, JSS Science and Technology University (SJCE), Mysuru** (Faculty Guidance: **Dr. Trisiladevi C. Nagavi**, Associate Professor, and **Prof. B. S. Shankara**, Assistant Professor).

### Copyright & Third-Party Licensing
- **Original Materials**: `Copyright © 2026 Purushotham Mahesh. All Rights Reserved.` See [`LICENSE`](LICENSE).
- **Third-Party Libraries & External Datasets**: Governed strictly by their respective upstream licenses (`Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `MIT`, `MIT-CMU`, `Matplotlib License`, and `CC BY 4.0` for Mendeley Data datasets). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
