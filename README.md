# TreadVision

### Project Title
**TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence Using Image Processing, Machine Learning, and Explainable AI (XAI)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/tests-116%20passed-brightgreen.svg)](https://pytest.org/)
[![UI](https://img.shields.io/badge/interface-Streamlit-red.svg)](https://streamlit.io/)
[![DBMS](https://img.shields.io/badge/database-SQLite%203%20%7C%20ACID-blue.svg)](https://www.sqlite.org/)
[![License](https://img.shields.io/badge/license-Academic%20Project-lightgrey.svg)]()

---

## 1. Executive Summary & Problem Statement

Tyre tread patterns provide critical engineering, vehicle safety, and forensic information:
- **Automotive Safety & Maintenance**: Regular detection of tyre wear is necessary to prevent hydroplaning, catastrophic tread delamination, and loss of wet braking grip. The statutory minimum legal tread depth in the United Kingdom, European Union, and India is **1.6 mm**. Manual inspection using mechanical depth gauges is subjective, sporadic, and error-prone.
- **Forensic & Traffic Collision Investigation**: Tyre impression marks recovered at crime scenes and traffic collision sites (in soil, mud, dirt, sand, and asphalt) provide vital physical evidence. However, manual matching of tyre impressions across thousands of commercial tread patterns is labor-intensive and susceptible to observer bias.

### Project Objectives
1. **Automated Wear State Classification**: Provide objective, transparent image-based classification of tyre wear into **Good**, **Moderate**, and **Worn** states using classical digital image processing (DIP) feature extraction fused with group-aware machine learning.
2. **Forensic Impression Matching**: Enable multi-criteria pattern similarity matching between crime-scene impressions and reference manufacturer tyre patterns.
3. **Vehicle Fitment Intelligence**: Relate identified tyre patterns to verified vehicle fitment databases across manufacturers, models, tyre size dimensions, and production years.
4. **Predictive Replacement Guidance**: Deliver rule-based tyre replacement recommendations based on wear state, legal depth compliance (1.6 mm), and estimated remaining service life.
5. **Model Explainability & Interpretability (XAI)**: Implement a complete SHAP (SHapley Additive exPlanations) framework validating feature attributions, verifying the game-theoretic efficiency axiom, and auditing Leave-One-CAD-Pattern-Out (LOCPO) stability.

---

## 2. Core System Modules

TreadVision is organized into four core production application modules and an offline scientific research and explainability framework:

```
+-----------------------------------------------------------------------------+
|                                 TreadVision                                 |
+-----------------------------------------------------------------------------+
  |
  +---> [1] Tyre Tread Analyzer (Inspection Station)
  |         10-stage DIP pipeline, 31-D feature extraction, and Random Forest
  |         wear classification (Good / Moderate / Worn) with ensemble vote confidence.
  |
  +---> [2] Tyre Replacement Advisor (Decision Support)
  |         Predictive replacement schedules, legal compliance checks (1.6 mm),
  |         estimated remaining mileage, and OEM-matched tyre recommendations.
  |
  +---> [3] Tyre Tread Database (Catalogue Explorer)
  |         Relational catalogue storing tyres, patterns, dimensional sizes,
  |         precomputed 31-D feature vectors, and OEM vehicle fitments.
  |
  +---> [4] Forensic Tread Matcher (Forensic Workstation)
  |         Multi-criteria impression similarity matching (Edge, Texture, Shape, ORB),
  |         supported by an ACID-compliant forensic SQLite DBMS with SHA-256 evidence
  |         hashing, SQLite triggers, and analytical reporting views.
  |
  +---> [*] Research & Explainable AI Engine (Offline Framework)
            TreeSHAP feature attributions, efficiency axiom validation, class-specific
            monotonicity audits, and Leave-One-CAD-Pattern-Out (LOCPO) evaluation.
```

---

## 3. System Architecture

The TreadVision architecture strictly isolates feature extraction, statistical classification, and forensic relational search:

```mermaid
flowchart TD
    A["Input Image (Photo / Impression)"] --> B["Image Validation & Normalization (512x512)"]
    B --> C["Grayscale Conversion & Bilateral Filtering (d=9, s=75)"]
    C --> D["CLAHE Contrast Enhancement (Clip=2.0, 8x8 Grid)"]
    D --> E["Tread Contact Patch Segmentation (Otsu)"]
    E --> F["Morphological Cleanup (Closing 3x3)"]
    F --> G["Gradient Otsu Adaptive Canny Edge Detection"]
    
    G --> H["31-D Feature Extraction & Fusion"]
    H --> H1["5 Edge Density & Orientation Features"]
    H --> H2["6 GLCM Texture Descriptors"]
    H --> H3["14 Morphological & Hu Invariant Moments"]
    H --> H4["6 Physical Wear-Specific Relief Descriptors"]
    
    H1 & H2 & H3 & H4 --> I["Unified 31-D Feature Vector"]
    
    I --> J["StandardScaler Normalization"]
    J --> K["Random Forest Classifier (150 Trees)"]
    K --> L["Wear Prediction: Good / Moderate / Worn"]
    
    I --> M["TreeSHAP Explainability Engine"]
    M --> M1["Global & Class-Specific Attributions"]
    M --> M2["Beeswarm & Dependence Plots"]
    
    H --> N["Forensic Matcher (Multi-Criteria Similarity)"]
    N --> O["Forensic DBMS (SQLite + SHA-256 Hashing)"]
    O --> P["Ranked Candidate Patterns & Vehicle Fitments"]
```

---

## 4. Digital Image Processing Pipeline

The 10-stage classical image-processing pipeline is implemented in [`app/image_processing/pipeline.py`](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/pipeline.py):

1. **Format Validation & Standardization**: Validates image integrity, color space, and dimensions; resizes to $512 \times 512$ while preserving aspect ratio with zero-padding.
2. **Grayscale Conversion**:
   $$Y = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$
3. **Bilateral Filtering**: Suppresses sensor noise and road grit while preserving groove edges ($d=9, \sigma_{\text{color}}=75, \sigma_{\text{space}}=75$):
   $$I^{\text{filtered}}(x) = \frac{1}{W_p} \sum_{x_i \in \Omega} I(x_i) \exp\left(-\frac{\|x_i - x\|^2}{2\sigma_s^2}\right) \exp\left(-\frac{\|I(x_i) - I(x)\|^2}{2\sigma_r^2}\right)$$
4. **Contrast Limited Adaptive Histogram Equalization (CLAHE)**: Operates over $8 \times 8$ contextual tiles with a clip limit of $2.0$ to enhance low-contrast groove valleys without noise blooming.
5. **Tread Region Segmentation (Otsu's Thresholding)**: Dynamically separates rubber contact ribs from background grooves by maximizing between-class variance:
   $$\sigma_b^2(t) = \omega_0(t)(\mu_0(t) - \mu_T)^2 + \omega_1(t)(\mu_1(t) - \mu_T)^2$$
6. **Morphological Closing**: Applies mathematical closing with a $3 \times 3$ structuring element ($A \bullet B = (A \oplus B) \ominus B$) to bridge minor intra-rib voids.
7. **Gradient Otsu Adaptive Canny Edge Detection**: Dynamically calculates edge detection thresholds based on image gradient statistics:
   $$|\nabla I| = \sqrt{I_x^2 + I_y^2}$$
   $$T_{\text{high}} = \text{clip}\left(\frac{T_{\text{otsu}}(|\nabla I|)}{255} \cdot \max(|\nabla I|),\, 40,\, 220\right), \quad T_{\text{low}} = \text{clip}\left(0.40 \cdot T_{\text{high}},\, 15,\, 120\right)$$
   *Advantage over fixed Canny*: Prevents **catastrophic threshold extinction** on worn tyres under low contrast or mild blur, where fixed thresholds ($50, 150$) fail to detect shallow worn grooves.
8. **Edge Orientation Profiling**: Computes directional Sobel gradients ($\theta = \arctan(I_y / I_x)$) into horizontal ($60^\circ \le \theta \le 120^\circ$) and vertical/transverse bins.
9. **GLCM Texture Haralick Analysis**: Computes the Gray-Level Co-occurrence Matrix across 4 directions ($0^\circ, 45^\circ, 90^\circ, 135^\circ$) at distance $d=1$.
10. **Morphological & Hu Invariant Moment Extraction**: Calculates 7 spatial contour properties and 7 scale-, translation-, and rotation-invariant log Hu moments.

---

## 5. Feature Engineering: 31-Dimensional Vector

The feature extraction engine ([`app/image_processing/feature_fusion.py`](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/feature_fusion.py)) extracts a standardized 31-dimensional vector spanning four domain categories:

| Index | Category | Feature Name | Description |
| :---: | :--- | :--- | :--- |
| `0` | Edge | `edge_total_density` | Structural groove pixels / total contact area |
| `1` | Edge | `edge_horiz_density` | Circumferential edge pixels ($\theta \in [60^\circ, 120^\circ]$) / area |
| `2` | Edge | `edge_vert_density` | Transverse lateral edge pixels ($\theta \le 30^\circ \lor \theta \ge 150^\circ$) / area |
| `3` | Edge | `edge_orient_mean` | Mean edge gradient orientation in degrees ($[0^\circ, 180^\circ]$) |
| `4` | Edge | `edge_orient_std` | Standard deviation of edge orientation angles |
| `5` | Texture | `texture_contrast` | GLCM intensity contrast between adjacent pixels |
| `6` | Texture | `texture_dissimilarity` | GLCM linear difference metric |
| `7` | Texture | `texture_homogeneity` | GLCM inverse difference moment ($[0, 1]$) |
| `8` | Texture | `texture_energy` | GLCM angular second moment root ($[0, 1]$) |
| `9` | Texture | `texture_correlation` | GLCM linear dependency between neighboring pixels ($[-1, 1]$) |
| `10` | Texture | `texture_asm` | GLCM Angular Second Moment |
| `11` | Shape | `shape_area_ratio` | Contact patch area / bounding box area |
| `12` | Shape | `shape_perimeter_ratio` | Contact perimeter / bounding perimeter |
| `13` | Shape | `shape_aspect_ratio` | Contact patch bounding width / height |
| `14` | Shape | `shape_extent` | Contact area / bounding box rectangle area |
| `15` | Shape | `shape_solidity` | Contact area / convex hull area |
| `16` | Shape | `shape_circularity` | Isoperimetric quotient: $4\pi \cdot \text{Area} / \text{Perimeter}^2$ |
| `17` | Shape | `shape_equiv_diameter` | Equivalent circular diameter / image diagonal |
| `18` | Hu Moment | `hu_moment_1` | 1st log-transformed invariant moment (inertia spread) |
| `19` | Hu Moment | `hu_moment_2` | 2nd log-transformed invariant moment |
| `20` | Hu Moment | `hu_moment_3` | 3rd log-transformed invariant moment |
| `21` | Hu Moment | `hu_moment_4` | 4th log-transformed invariant moment |
| `22` | Hu Moment | `hu_moment_5` | 5th log-transformed invariant moment |
| `23` | Hu Moment | `hu_moment_6` | 6th log-transformed invariant moment |
| `24` | Hu Moment | `hu_moment_7` | 7th log-transformed invariant moment (skewness/chirality) |
| `25` | Wear-Specific | `groove_to_land_contrast` | Michelson contrast: $(I_{\text{land}} - I_{\text{groove}}) / (I_{\text{land}} + I_{\text{groove}})$ |
| `26` | Wear-Specific | `groove_visibility_ratio` | Valley prominence normalized by dynamic range ($p_{95} - p_{05}$) |
| `27` | Wear-Specific | `sipe_visibility_freq` | High-frequency vertical/angled gradient density in land zones |
| `28` | Wear-Specific | `local_groove_continuity` | Normalized maximum vertical continuous corridor fraction |
| `29` | Wear-Specific | `local_texture_contrast` | Average standard deviation within $32 \times 32$ block land regions |
| `30` | Wear-Specific | `groove_wall_gradient` | Mean lateral gradient slope at groove-to-land transition boundaries |

---

## 6. Machine Learning Architecture & Benchmark Validation

### Production Classifier Configuration
- **Model**: Random Forest Classifier ([`app/ml/models.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/models.py))
- **Hyperparameters**: `n_estimators=150`, `max_depth=10`, `min_samples_split=2`, `random_state=42`.
- **Scaling**: Standard z-score normalization (`StandardScaler`) fitted strictly on training folds to prevent data leakage.
- **Vote Fraction Clarification**: Random Forest class probability outputs represent **tree ensemble vote fractions**, not empirically calibrated Bayesian posterior probabilities.

### Multi-Model Benchmark Comparison (31-D vs. Legacy 25-D)
Evaluated across 36 controlled reference observations (12 physical tyres, 4 CAD patterns):

| Metric | Random Forest (31-D) | SVM (RBF, 31-D) | KNN (k=3, 31-D) | Legacy RF (25-D) |
| :--- | :---: | :---: | :---: | :---: |
| **Held-Out Test Accuracy** | **100.0%** (9/9) | 100.0% (9/9) | 88.89% (8/9) | 100.0% (9/9) |
| **Held-Out Weighted F1** | **1.0000** | 1.0000 | 0.8889 | 1.0000 |
| **3-Fold Group CV Mean Acc** | **96.30%** | 92.59% | 85.19% | 96.30% |
| **CV Fold Score Variance** | **0.0031** | 0.0050 | 0.0078 | 0.0198 |
| **LOCPO Generalization Acc** | **94.44%** | 91.67% | 80.56% | 88.89% |

*Augmentation Impact*: Integrating the 6 physical wear descriptors reduced SVM cross-validation fold variance by **75%** ($0.0198 \to 0.0050$) and elevated KNN accuracy by **11.1%**, proving that local relief features provide pattern-invariant wear separation.

### Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation
To rigorously test cross-pattern generalization, models were evaluated by training on 3 CAD patterns (27 images) and evaluating on the 4th unseen pattern (9 images):
- **Fold 1 (Holdout Bridgestone Turanza T005)**: 88.89% (8/9 correct; 1 Moderate misclassified as Worn)
- **Fold 2 (Holdout Continental PremiumContact 6)**: 100.0% (9/9 correct)
- **Fold 3 (Holdout Goodyear EfficientGrip)**: 88.89% (8/9 correct; 1 Moderate misclassified as Good)
- **Fold 4 (Holdout Michelin Primacy 4)**: 100.0% (9/9 correct)
- **Overall LOCPO Mean Accuracy**: **94.44%** (34/36 correct). **Zero Worn tyres were misclassified across all folds.**

---

## 7. Explainable AI: SHAP Framework (Completed Research)

The complete SHAP explainability framework is implemented in [`research/shap_explainability.py`](file:///c:/Users/puru/Desktop/IP-Event/research/shap_explainability.py), generating 8 publication-grade analytical figures:

```
reports/ai_ml/phase3/phase3_2/
├── fig01_global_bar.png                  # Global mean |SHAP| feature attribution ranking
├── fig02_class_specific_bar.png          # Class-wise attribution decomposition (Good / Moderate / Worn)
├── fig03_beeswarm_good.png               # SHAP beeswarm attribution distribution for Good class
├── fig04_beeswarm_moderate.png           # SHAP beeswarm attribution distribution for Moderate class
├── fig05_beeswarm_worn.png               # SHAP beeswarm attribution distribution for Worn class
├── fig06_wear_specific_dependence.png    # Dependence scatter plots for top 6 wear-specific features
├── fig07_collinearity_attribution_audit.png # Spearman correlation heatmap vs. SHAP attribution sharing
└── fig08_composite_wear_audit.png        # Four-panel composite executive report
```

### Key Explainability Findings
1. **Mathematical Efficiency Axiom Verified**: TreeSHAP attributions rigorously satisfy the additivity efficiency property:
   $$\sum_{j=1}^{31} \phi_j(x) = f(x) - \mathbb{E}[f(X)]$$
   Maximum absolute reconstruction error across all 36 samples and 3 output classes is $< 3.2 \times 10^{-16}$ (numerical machine precision zero).
2. **Global Feature Rankings**:
   - `#1 Global Discriminator`: `local_groove_continuity` (mean $|SHAP| = 0.0827 \pm 0.0135$, contributing **16.5%** of global attribution mass).
   - `#7 Feature (#1 Wear-Specific)`: `groove_wall_gradient` (mean $|SHAP| = 0.0388 \pm 0.0076$).
   - The 6 wear-specific features account for **26.3%** of total global attribution mass ($0.1315 / 0.5003$), demonstrating that local wear relief descriptors directly drive model decisions alongside macro geometry.
3. **Directional Attribution Monotonicity**:
   - `local_groove_continuity`: Strongly drives Good predictions when high ($r = +0.893$) and Worn predictions when low ($r = -0.908$).
   - `groove_wall_gradient`: Positively correlates with Good ($r = +0.841$) and negatively with Worn ($r = -0.857$).
4. **Collinearity Audit**: Confirms that while `texture_energy` and `texture_asm` are collinear ($r = 0.98$), TreeSHAP partitions attribution without destabilizing wear feature attributions.

---

## 8. Dataset Domain Separation: Synthetic CAD vs. Real-World Defects

TreadVision enforces a clear distinction between the two datasets maintained in the repository:

```
                    +------------------------------------------+
                    |          Dataset Architectures           |
                    +------------------------------------------+
                                         |
            +----------------------------+----------------------------+
            |                                                         |
  [Synthetic CAD Wear Dataset]                               [Public Tyre Defect Dataset]
  (data/raw/tyre_wear/)                                      (data/raw/public_defect_dataset/)
  - Controlled parametric CAD models                         - Kaggle / Roboflow web imagery
  - 36 images, 12 physical tyres, 4 patterns                 - 1,028 images (796 train, 232 test)
  - Ground Truth: Exact mm tread depth                       - Ground Truth: Binary anomaly label
  - Classes: Good, Moderate, Worn                            - Classes: "good" vs. "defective"
  - Target: Continuous mechanical wear                       - Target: Structural damage (punctures,
  - Used for: Production wear classifier,                              sidewall bulges, bead tears)
              DIP validation, and SHAP XAI                   - Finding: Domain mismatch; cannot be used
                                                                        for tread depth calibration
```

> [!IMPORTANT]
> **Dataset Limitation & Validation Notice**: The primary 3-class wear classifier is trained and evaluated on calibrated CAD reference imagery (36 images across 12 physical tyre units). The 100% holdout accuracy and 94.44% LOCPO accuracy reflect separation on this controlled reference domain. **Real-world deployment requires continuous depth data collected from physical vehicles across uncontrolled road dirt, wet surfaces, uneven tyre wear, and diverse smartphone cameras.**

---

## 9. Forensic DBMS Architecture

The forensic matching module ([`app/ui/forensic_view.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ui/forensic_view.py), [`app/database/forensic_repository.py`](file:///c:/Users/puru/Desktop/IP-Event/app/database/forensic_repository.py)) provides a secure, ACID-compliant workstation for pattern screening:

### Multi-Criteria Pattern Similarity
$$\mathcal{S}_{\text{overall}} = 0.50 \cdot \mathcal{S}_{\text{edge}} + 0.30 \cdot \mathcal{S}_{\text{texture}} + 0.20 \cdot \mathcal{S}_{\text{shape}} + \mathcal{S}_{\text{ORB}}$$
- **Edge Distance ($\mathcal{S}_{\text{edge}}$, weight 0.50)**: Bounded L1 difference on edge density and horizontal/vertical directional gradient bins.
- **Texture Distance ($\mathcal{S}_{\text{texture}}$, weight 0.30)**: Bounded L1 difference across 6 GLCM Haralick texture descriptors.
- **Shape Distance ($\mathcal{S}_{\text{shape}}$, weight 0.20)**: Bounded difference across contour area ratio, circularity, solidity, and 7 invariant Hu moments.
- **Local Keypoints ($\mathcal{S}_{\text{ORB}}$)**: Scale-space FAST keypoint detection with oriented BRIEF descriptors and Lowe's ratio test matching.

### Forensic DBMS Technical Features
1. **ACID Transactions**: Atomic evidence ingestion and matching run persistence via SQLite transactions with full rollback on exception.
2. **Cryptographic Chain-of-Custody**: Computes SHA-256 checksums on all ingested evidence image files, guaranteeing tamper detection.
3. **Foreign Key Enforcement**: Connection events enforce `PRAGMA foreign_keys = ON` on all connections and pool checkouts.
4. **Integrity Triggers**: SQLite triggers (`trg_validate_match_result_evidence_id`, `trg_validate_match_result_evidence_id_update`) prevent orphaned match results or mismatched run/evidence IDs.
5. **Analytical SQL Views**: `v_investigation_summaries` aggregates case metrics, total evidence items, run counts, top candidate tyres, and maximum similarity scores.
6. **Self-Healing Schema Initialization**: `ensure_system_initialized()` automatically creates missing tables and views on startup without dropping or altering existing tyre records.

> [!WARNING]
> **Forensic Investigative Triage Notice**: TreadVision provides investigative similarity screening and candidate ranking. It generates leads to prioritize reference tyre search. It **does not provide individualizing physical forensic evidence** and cannot establish that a specific vehicle was present at a crime scene without physical examination of accidental wear marks, cuts, embedded stones, and strict photogrammetric calibration.

---

## 10. Technology Stack

- **Runtime**: Python 3.10+ (Tested on Python 3.14.7, 64-bit Windows)
- **Computer Vision**: OpenCV (`opencv-python` $\ge 4.8.0$), Scikit-Image (`scikit-image` $\ge 0.21.0$)
- **Machine Learning & Statistics**: Scikit-Learn (`scikit-learn` $\ge 1.3.0$), SciPy (`scipy` $\ge 1.10.0$), NumPy (`numpy` $\ge 1.24.0$)
- **Explainable AI**: SHAP (`shap` $\ge 0.44.0$), Matplotlib (`matplotlib` $\ge 3.8.0$)
- **Database & Persistence**: SQLite 3, SQLAlchemy 2.0 (`SQLAlchemy` $\ge 2.0.0$), Joblib (`joblib` $\ge 1.3.0$)
- **Application Framework**: Streamlit (`streamlit` $\ge 1.30.0$) with custom dark automotive engineering CSS
- **Test Automation**: Pytest (`pytest` $\ge 7.0.0$) with `pytest-cov`

---

## 11. Installation & Quickstart

### Prerequisites
- Python 3.10 or higher
- Git

### 1. Clone Repository & Setup Virtual Environment
```powershell
git clone <repository-url>
cd IP-Event

python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Initialize Database & Seed Assets
```powershell
python -c "from app.database.connection import init_db; from app.database.seed_data import seed_database; from scripts.generate_demo_assets import generate_all_demo_assets; generate_all_demo_assets(); init_db(); seed_database(force_reseed=False)"
```

### 4. Run the Streamlit Application
```powershell
streamlit run app/main.py
```
Open `http://localhost:8501` in your browser. Use the sidebar to navigate between **Overview**, **Tread Analyzer**, **Tyre Replacement**, **Tread Database**, and **Forensic Matcher**.

---

## 12. Automated Test Suite (100 Passing Tests)

Run the full automated test suite:
```powershell
pytest -v
```

### Test Suite Breakdown (114 Tests, 14 Test Suites)
| Test Module | Tests | Focus Area |
| :--- | :---: | :--- |
| `tests/test_csv_importer.py` | 14 | CSV format detection, validation, duplicate prevention, atomic transactions |
| `tests/test_database.py` | 4 | SQLite schema, foreign keys, relationships, 31-D vector deserialization |
| `tests/test_dataset_intelligence.py` | 8 | Public Kaggle dataset audit, label distribution, domain gap checks |
| `tests/test_forensic.py` | 5 | Multi-criteria similarity math, ORB keypoint matching, weight normalization |
| `tests/test_forensic_dbms.py` | 23 | Forensic ACID transactions, triggers, views, self-healing, AppTest rendering |
| `tests/test_ml_validation.py` | 3 | Zero physical-tyre leakage verification, StratifiedGroupKFold integrity |
| `tests/test_model_benchmarking.py` | 7 | RF, SVM, KNN comparison, 31-D vs. 25-D accuracy and variance |
| `tests/test_phase2_audit.py` | 6 | Wear-specific feature mathematical boundaries, Michelson contrast |
| `tests/test_phase2_final_audit.py` | 5 | Feature augmentation verification and statistical significance |
| `tests/test_phase3_1_audit.py` | 6 | Adaptive Canny stress testing, blur resistance, noise bounds |
| `tests/test_phase3_2_shap.py` | 10 | TreeSHAP efficiency axiom, global rankings, class attributions, LOCPO |
| `tests/test_phase3_feature_importance.py` | 7 | Random Forest Gini impurity vs. permutation importance verification |
| `tests/test_pipeline.py` | 12 | 10-stage DIP pipeline steps, bilateral filter, CLAHE, feature parity |
| `tests/test_rollback.py` | 4 | Legacy 25-D model archive presence, rollback inference dimension guard |
| **Total** | **114** | **100% Pass Rate (0 Failed, 0 Skipped)** |

---

## 13. Repository Structure

```
IP-Event/
├── app/
│   ├── config.py                       # Global paths, wear classes, thresholds
│   ├── main.py                         # Streamlit entrypoint with self-healing DB check
│   ├── database/
│   │   ├── connection.py               # SQLite engine, PRAGMA foreign keys, triggers, views
│   │   ├── models.py                   # SQLAlchemy ORM models (Tyre, Fitment, Investigation, etc.)
│   │   ├── seed_data.py                # Reference catalogue seeder & demo investigation
│   │   ├── forensic_repository.py      # ACID transactions, SHA-256 hashing, forensic queries
│   │   └── importer.py                 # CLI database importer & verification
│   ├── image_processing/
│   │   ├── preprocessing.py            # Validation, resize, bilateral filtering
│   │   ├── enhancement.py              # CLAHE contrast enhancement
│   │   ├── segmentation.py             # Otsu contact patch thresholding
│   │   ├── morphology.py               # Morphological closing
│   │   ├── edges.py                    # Gradient Otsu Adaptive Canny detection
│   │   ├── texture.py                  # GLCM Haralick texture extraction (6 descriptors)
│   │   ├── shape.py                    # 7 morphological descriptors + 7 Hu moments
│   │   ├── wear_features.py            # 6 wear-specific local descriptors
│   │   ├── feature_fusion.py           # Unified 31-D vector assembly
│   │   ├── pipeline.py                 # End-to-end 10-stage DIP ImageProcessingPipeline
│   │   └── forensic_matcher.py         # Multi-criteria similarity matching engine
│   ├── ml/
│   │   ├── dataset.py                  # StratifiedGroupKFold dataset builder
│   │   ├── models.py                   # Model factory (Random Forest, SVM, KNN)
│   │   ├── train.py                    # Training pipeline with anti-leakage guards
│   │   └── inference.py                # WearInferenceEngine with dimension guard
│   ├── recommender/
│   │   └── replacement_advisor.py      # Legal depth checks (1.6 mm) & safety rules
│   └── ui/
│       ├── theme.py                    # Dark technical workstation color system
│       ├── components.py               # Technical UI components & metrics cards
│       ├── analyzer.py                 # Tread analyzer screen
│       ├── replacement.py              # Replacement advisor screen
│       ├── database_view.py            # Tyre & vehicle catalogue explorer
│       ├── forensic_view.py            # Forensic workstation (Matching, Archive, DBMS)
│       └── home.py                     # Workstation overview dashboard
├── data/
│   ├── database/
│   │   └── treadvision.db              # SQLite relational database (11 tables, 1 view)
│   ├── raw/
│   │   ├── forensic/                   # Crime-scene impressions & reference scans
│   │   ├── tyre_wear/                  # 36 calibrated reference tyre images
│   │   └── public_defect_dataset/      # Kaggle/Roboflow defect benchmark images
├── models/                             # Active 31-D production models
│   ├── wear_classifier_rf.joblib       # Trained Random Forest (31-D)
│   ├── scaler.joblib                   # Fitted StandardScaler (31-D)
│   ├── label_encoder.joblib            # Class mapping (Good, Moderate, Worn)
│   └── metrics_rf.json                 # Production evaluation audit metrics
├── models_legacy_25d/                  # Archived 25-D models for rollback
├── reports/ai_ml/phase3/phase3_2/      # SHAP research report, CSV attributions & 8 figures
├── research/
│   ├── shap_explainability.py          # Complete TreeSHAP explainability engine
│   └── audit_phase3_2_consistency.py   # Mathematical attribution consistency audit
├── final_submission/                   # Academic report, slides, and figures
│   ├── TreadVision_Final_Report.docx   # 30-page academic report
│   ├── TreadVision_Final_Report.pdf    # Compiled PDF report
│   └── TreadVision_Final_Presentation.pptx # 14-slide academic presentation
├── scripts/
│   ├── generate_demo_assets.py         # Calibrated synthetic asset generator
│   └── run_phase3_2_shap.py            # SHAP research runner
├── tests/                              # Pytest test suite (116 passing tests)
│   ├── test_csv_importer.py
│   ├── test_pipeline.py
│   ├── test_database.py
│   ├── test_forensic.py
│   ├── test_forensic_dbms.py
│   ├── test_ml_validation.py
│   ├── test_model_benchmarking.py
│   ├── test_phase2_audit.py
│   ├── test_phase2_final_audit.py
│   ├── test_phase3_1_audit.py
│   ├── test_phase3_2_shap.py
│   ├── test_phase3_feature_importance.py
│   ├── test_dataset_intelligence.py
│   └── test_rollback.py
├── pytest.ini                          # Pytest configuration
├── requirements.txt                    # Project dependencies
└── run.py                              # Desktop launcher script
```

---

## 14. Academic Attribution & Team

Developed as a Major Academic Capstone Project at **JSS Science and Technology University (SJCE), Mysuru**, Department of Computer Science and Engineering.

### Project Team
1. **Purushotham Mahesh (01JST24UCS112)** — Project Lead & Lead Developer
2. **Gaurang Luthra (01JST24UCS039)** — Computer Vision & Image Processing Engineer
3. **Aditya G (02JST24UCS005)** — Testing & Quality Assurance Engineer
4. **Shaurya Kumar (02JST24UCS101)** — Database & Backend Developer

*Academic Project Guide*: **Prof. B. S. Shankara**, Assistant Professor, Department of Computer Science and Engineering.
