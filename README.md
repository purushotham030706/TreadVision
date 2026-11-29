# TreadVision

### Project Title
**TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence Using Image Processing, Machine Learning, and Explainable AI (XAI)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/tests-136%20passed-brightgreen.svg)](https://pytest.org/)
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

### Production Classifier & Legacy Governance Configuration
- **Active Production Engine**: Random Forest Classifier ([`models/wear_classifier_rf.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_rf.joblib), [`app/ml/models.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ml/models.py)) — `31-D`, provenance aligned with the Phase 1 unbiased `StandardScaler` ([`models/scaler.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/scaler.joblib)).
- **Legacy SVM / KNN Governance**: Legacy [`models/wear_classifier_svm.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_svm.joblib) and [`models/wear_classifier_knn.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_knn.joblib) were trained on the legacy biased dataset whereas [`models/scaler.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/scaler.joblib) was replaced in Phase 1. `WearInferenceEngine` marks them **`UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH`** and refuses to load or substitute them for inference (while retaining historical benchmark records). Comparative unbiased RF/SVM/KNN models live separately in [`models/experimental/`](file:///c:/Users/puru/Desktop/IP-Event/models/experimental).
- **Hyperparameters**: `n_estimators=150`, `max_depth=10`, `min_samples_split=2`, `random_state=42`.
- **Scaling**: Standard z-score normalization (`StandardScaler`) fitted strictly on training folds to prevent data leakage.
- **Vote Fraction Clarification**: Random Forest class probability outputs represent **tree ensemble vote fractions**, not empirically calibrated Bayesian posterior probabilities.

### Experimental Benchmark Validation (Debiased Synthetic CAD Dataset — 4 Patterns, 36 Images)
To prevent nuisance shortcut learning (where legacy synthetic brightness/noise correlated with wear labels), an updated unbiased synthetic benchmark ([`data/raw/tyre_wear_unbiased/`](file:///c:/Users/puru/Desktop/IP-Event/data/raw/tyre_wear_unbiased)) and strict evaluation suite ([`scripts/evaluate.py`](file:///c:/Users/puru/Desktop/IP-Event/scripts/evaluate.py)) were executed in isolation ([`models/experimental/`](file:///c:/Users/puru/Desktop/IP-Event/models/experimental), [`results/metrics.json`](file:///c:/Users/puru/Desktop/IP-Event/results/metrics.json)):

> [!WARNING]
> **Methodological & Domain Scope**: The 36-image wear benchmark evaluates **only 4 synthetic CAD patterns** (Michelin Primacy 4, Continental PremiumContact 6, Bridgestone Turanza T005, Goodyear EfficientGrip 2). All 6 patterns in [`data/raw/forensic/reference_patterns/`](file:///c:/Users/puru/Desktop/IP-Event/data/raw/forensic/reference_patterns) (adding Pirelli P-Zero and Apollo Alnac 4G) are used in the **Forensic Pattern Matcher**, whereas only the 4 wear patterns are included in classification and LOCPO evaluation (see [`results/pattern_accounting.json`](file:///c:/Users/puru/Desktop/IP-Event/results/pattern_accounting.json)). Furthermore, while pixel intensity/noise shortcuts are decoupled, procedural sipe removal still leaves an **edge-density geometric proxy (66.67% 1-D image-level accuracy; group Spearman $\rho = -0.9461$, group permutation $p = 0.0002$ across $n=12$ tyres)**; shortcut learning is **not** completely eliminated.

| Model (Experimental) | Dim | Holdout Split ($n=9$, 95% Wilson CI)* | Repeated 4-Fold Grouped CV (20 folds) | LOCPO ($N=36$, 95% Wilson CI) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 25-D | 100.0% `[70.09%, 100.0%]` | **88.89%** $\pm$ 17.57% `[44.4%, 100.0%]` | 94.44% (34/36) `[81.86%, 98.46%]` |
| **Random Forest** | 31-D | 100.0% `[70.09%, 100.0%]` | 87.78% $\pm$ 17.53% `[44.4%, 100.0%]` | 94.44% (34/36) `[81.86%, 98.46%]` |
| **SVM (RBF)** | 25-D | 100.0% `[70.09%, 100.0%]` | 85.56% $\pm$ 13.19% `[66.7%, 100.0%]` | 91.67% (33/36) `[78.17%, 97.13%]` |
| **SVM (RBF)** | 31-D | 100.0% `[70.09%, 100.0%]` | 87.22% $\pm$ 7.26% `[77.8%, 100.0%]` | 91.67% (33/36) `[78.17%, 97.13%]` |
| **KNN (k=5)** | 25-D | 55.56% `[26.67%, 81.12%]` | 55.00% $\pm$ 14.69% `[33.3%, 88.9%]` | 86.11% (31/36) `[71.34%, 93.92%]` |
| **KNN (k=5)** | 31-D | 55.56% `[26.67%, 81.12%]` | 58.89% $\pm$ 15.75% `[33.3%, 88.9%]` | 94.44% (34/36) `[81.86%, 98.46%]` |

*\*Note: The primary holdout split partitions by physical tyre ID ($n_{\text{train}}=27, n_{\text{test}}=9$), so all 3 test CAD patterns also appear in training. Group-preserving permutation testing confirms statistical significance for RF (`p=0.0319` holdout, `p=0.0099` CV) and SVM (`p=0.0398` holdout, `p=0.0198` CV), whereas KNN fails significance (`p=0.2470` holdout, `p=0.1089` CV).*

### Leave-One-CAD-Pattern-Out (LOCPO) Breakdown (RF 31-D Unbiased Benchmark)
Holding out all 9 views of an entire synthetic CAD pattern family ($N=36$, $k=4$ patterns):
- **Holdout Bridgestone Turanza T005**: **77.78%** (7/9 correct, Wilson 95% CI `[45.26%, 93.68%]`)
- **Holdout Continental PremiumContact 6**: **100.0%** (9/9 correct, Wilson 95% CI `[70.09%, 100.0%]`)
- **Holdout Goodyear EfficientGrip 2**: **100.0%** (9/9 correct, Wilson 95% CI `[70.09%, 100.0%]`)
- **Holdout Michelin Primacy 4**: **100.0%** (9/9 correct, Wilson 95% CI `[70.09%, 100.0%]`)
- **Overall LOCPO Accuracy**: **94.44%** (34/36 correct, Wilson 95% CI `[81.86%, 98.46%]`) — identical for both 25-D and 31-D Random Forest models (see [`PHASE2_AUDIT.md`](file:///c:/Users/puru/Desktop/IP-Event/PHASE2_AUDIT.md) and [`results/feature_benchmark_25d_vs_31d.json`](file:///c:/Users/puru/Desktop/IP-Event/results/feature_benchmark_25d_vs_31d.json)).

---

## 7. Explainable AI: SHAP Framework (Historical Pre-Phase-1 Research Artifact)

> [!NOTE]
> **Historical Provenance Notice**: The SHAP analysis in `reports/ai_ml/phase3/phase3_2/` was executed on the pre-audit Random Forest model trained on legacy `data/raw/tyre_wear/` (before Phase 1 decoupled brightness/noise shortcuts). The metrics below are preserved as historical XAI verification on that legacy model and should not be conflated with the Phase 1/2 `tyre_wear_unbiased/` benchmark.

The legacy SHAP explainability framework is implemented in [`research/shap_explainability.py`](file:///c:/Users/puru/Desktop/IP-Event/research/shap_explainability.py), generating 8 analytical figures:

```
reports/ai_ml/phase3/phase3_2/
├── fig01_global_bar.png                  # Global mean |SHAP| feature attribution ranking (legacy model)
├── fig02_class_specific_bar.png          # Class-wise attribution decomposition (Good / Moderate / Worn)
├── fig03_beeswarm_good.png               # SHAP beeswarm attribution distribution for Good class
├── fig04_beeswarm_moderate.png           # SHAP beeswarm attribution distribution for Moderate class
├── fig05_beeswarm_worn.png               # SHAP beeswarm attribution distribution for Worn class
├── fig06_wear_specific_dependence.png    # Dependence scatter plots for top 6 wear-specific features
├── fig07_collinearity_attribution_audit.png # Spearman correlation heatmap vs. SHAP attribution sharing
└── fig08_composite_wear_audit.png        # Four-panel composite executive report
```

### Historical Explainability Findings (Legacy `tyre_wear` Model)
1. **Efficiency Axiom Numerical Check**: TreeSHAP attributions satisfied the numerical additivity check on the legacy model ($\sum_{j=1}^{31} \phi_j(x) = f(x) - \mathbb{E}[f(X)]$, max absolute reconstruction error $< 3.2 \times 10^{-16}$ across the 36 legacy images).
2. **Legacy Global Feature Rankings**:
   - `#1 Global Discriminator`: `local_groove_continuity` (mean $|SHAP| = 0.0827 \pm 0.0135$, **16.5%** of legacy attribution mass).
   - `#7 Feature (#1 Wear-Specific)`: `groove_wall_gradient` (mean $|SHAP| = 0.0388 \pm 0.0076$).
   - The 6 wear-specific features accounted for **26.3%** of legacy global attribution mass ($0.1315 / 0.5003$).
3. **Legacy Directional Attribution Correlation**:
   - `local_groove_continuity`: $r = +0.893$ (Good), $r = -0.908$ (Worn).
   - `groove_wall_gradient`: $r = +0.841$ (Good), $r = -0.857$ (Worn).
4. **Collinearity Audit**: Confirmed that `texture_energy` and `texture_asm` were strongly collinear ($r = 0.98$) on the legacy dataset.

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
  [Synthetic CAD Wear Datasets]                                [Public Tyre Defect Dataset]
  (data/raw/tyre_wear_unbiased/ & legacy tyre_wear/)         (data/raw/public_defect_dataset/)
  - Controlled parametric CAD models (4 patterns)            - Kaggle / Roboflow web imagery
  - 36 images, 12 simulated physical tyres                   - 1,028 images (796 train, 232 test)
  - Unbiased version decouples brightness/noise              - Ground Truth: Binary anomaly label
  - Classes: Good, Moderate, Worn                            - Classes: "good" vs. "defective"
  - Note: 6 forensic reference patterns live separately      - Target: Structural damage (punctures,
          in data/raw/forensic/reference_patterns/                   sidewall bulges, bead tears)
  - Used for: Active 31-D RF classifier & Phase 2 CV/LOCPO   - Finding: Domain mismatch; cannot calibrate depth
```

> [!IMPORTANT]
> **Dataset Limitation & Validation Notice**: The primary 3-class wear classifier is trained and evaluated on 36 synthetic CAD reference renders (12 simulated physical tyres across 4 patterns), **not real-world tyre photographs**. The 100% tiny-holdout accuracy (`n=9`, Wilson 95% CI `[70.09%, 100.0%]`), 87.78% $\pm$ 17.53% 5x4 repeated grouped CV accuracy, and 94.44% LOCPO accuracy reflect separation within this controlled synthetic CAD domain, where procedural sipe removal also introduces an edge-density proxy ($\rho = -0.9461$). **Real-world deployment requires physically measured tread depth data collected across real vehicles, lighting, substrates, and cameras.**

---

## 9. Forensic DBMS Architecture

The forensic matching module ([`app/ui/forensic_view.py`](file:///c:/Users/puru/Desktop/IP-Event/app/ui/forensic_view.py), [`app/database/forensic_repository.py`](file:///c:/Users/puru/Desktop/IP-Event/app/database/forensic_repository.py)) provides a secure, ACID-compliant workstation for pattern screening:

### Multi-Criteria Pattern Similarity
Implemented in [`ForensicMatcher`](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/forensic_matcher.py) using [`FORENSIC_WEIGHTS`](file:///c:/Users/puru/Desktop/IP-Event/app/config.py) (`0.30 / 0.25 / 0.25 / 0.20`):

- When ORB keypoints yield at least one Lowe's-ratio match (`status == "AVAILABLE"`):
$$\mathcal{S}_{\text{overall}} = 0.30 \cdot \mathcal{S}_{\text{edge}} + 0.25 \cdot \mathcal{S}_{\text{texture}} + 0.25 \cdot \mathcal{S}_{\text{shape}} + 0.20 \cdot \mathcal{S}_{\text{local}}$$
- When insufficient local keypoints or zero ratio-test matches occur (`status == "INSUFFICIENT_LOCAL_FEATURES"`), weights renormalize across available descriptors ($0.30 + 0.25 + 0.25 = 0.80$):
$$\mathcal{S}_{\text{overall}} = \frac{0.30 \cdot \mathcal{S}_{\text{edge}} + 0.25 \cdot \mathcal{S}_{\text{texture}} + 0.25 \cdot \mathcal{S}_{\text{shape}}}{0.80}$$

- **Edge Similarity ($\mathcal{S}_{\text{edge}}$, weight 0.30)**: $1 - L_1$ across `total_edge_density` ($0.5$), `horizontal_edge_density` ($0.3$), and `vertical_edge_density` ($0.2$).
- **Texture Similarity ($\mathcal{S}_{\text{texture}}$, weight 0.25)**: Bounded L1 similarity across 6 normalized GLCM properties (`contrast/50`, `dissimilarity/20`, `homogeneity`, `energy`, `correlation/2`, `ASM`).
- **Shape Similarity ($\mathcal{S}_{\text{shape}}$, weight 0.25)**: Bounded L1 similarity across `area_ratio`, `solidity`, `circularity`, and mean normalized diff of 7 log-Hu moments (`diff_hu / 15.0`).
- **Local Keypoint Similarity ($\mathcal{S}_{\text{local}}$, weight 0.20)**: `good_matches / min(des1, des2)` using ORB keypoints + Hamming `BFMatcher` + Lowe's ratio test ($0.75$). Weights are heuristic domain weights; no quantitative MAP/top-$k$ forensic benchmark on physical casts has been conducted.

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
git clone https://github.com/purushotham030706/TreadVision.git
cd TreadVision

python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Initialize Database & Generate Synthetic Assets (Optional Fresh Environment)
> Note: On a pre-populated working database (`data/database/treadvision.db`), `init_db()` + `seed_database(force_reseed=False)` preserves existing tyre rows; run `generate_all_demo_assets()` only when setting up synthetic unbiased images (`data/raw/tyre_wear_unbiased/`) and forensic reference scans from scratch.

```powershell
python -c "from app.database.connection import init_db; from app.database.seed_data import seed_database; from scripts.generate_demo_assets import generate_all_demo_assets; generate_all_demo_assets(); init_db(); seed_database(force_reseed=False)"
```

### 4. Run the Streamlit Application
```powershell
streamlit run app/main.py
```
Open `http://localhost:8501` in your browser. Use the sidebar to navigate between **Overview**, **Tread Analyzer**, **Tyre Replacement**, **Tread Database**, and **Forensic Matcher**.

---

## 12. Automated Test Suite (141 Passing Tests Across 17 Modules)

Run the full automated test suite:
```powershell
pytest -v
```
All 141 tests run against isolated temporary SQLite databases (`tmp_path`) without mutating `data/database/treadvision.db`, and verify production artifact integrity via SHA-256 checksums in [`models/artifact_manifest.json`](file:///c:/Users/puru/Desktop/IP-Event/models/artifact_manifest.json). See [`PHASE2_AUDIT.md`](file:///c:/Users/puru/Desktop/IP-Event/PHASE2_AUDIT.md), [`PHASE2_1_FINAL_VERIFICATION.md`](file:///c:/Users/puru/Desktop/IP-Event/PHASE2_1_FINAL_VERIFICATION.md), and [`PHASE3_STABILIZATION_REPORT.md`](file:///c:/Users/puru/Desktop/IP-Event/PHASE3_STABILIZATION_REPORT.md) for the complete audit and stabilization details.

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
│   │   ├── forensic/                   # Crime-scene impressions & 6 reference patterns
│   │   ├── tyre_wear/                  # Legacy biased 36 CAD images (4 patterns; preserved)
│   │   ├── tyre_wear_unbiased/         # Phase 1 unbiased 36 CAD images (4 patterns)
│   │   └── public_defect_dataset/      # Kaggle/Roboflow defect benchmark images
├── models/                             # Active RF 31-D + legacy SVM/KNN governance
│   ├── wear_classifier_rf.joblib       # Active Random Forest (31-D, unbiased scaler)
│   ├── wear_classifier_svm.joblib      # Legacy biased SVM (marked UNAVAILABLE at runtime)
│   ├── wear_classifier_knn.joblib      # Legacy biased KNN (marked UNAVAILABLE at runtime)
│   ├── scaler.joblib                   # Fitted StandardScaler (31-D, Phase 1 unbiased)
│   ├── label_encoder.joblib            # Class mapping (Good, Moderate, Worn)
│   ├── metrics_rf.json                 # Unified schema evaluation metrics (v3.0)
│   ├── artifact_manifest.json          # SHA-256 checksum & provenance manifest
│   └── experimental/                   # Phase 2 isolated 25-D & 31-D RF/SVM/KNN artifacts
├── models_legacy_25d/                  # Archived 25-D models for rollback
├── results/                            # Phase 2 JSON metrics, CIs, permutation & ablation results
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
├── tests/                              # Pytest test suite (141 passing tests across 17 modules)
│   ├── test_csv_importer.py
│   ├── test_pipeline.py
│   ├── test_database.py
│   ├── test_forensic.py
│   ├── test_forensic_dbms.py
│   ├── test_ml_validation.py
│   ├── test_model_benchmarking.py
│   ├── test_nuisance_shortcuts.py
│   ├── test_evaluation_integrity.py
│   ├── test_phase2_audit.py
│   ├── test_phase2_final_audit.py
│   ├── test_phase3_1_audit.py
│   ├── test_phase3_2_shap.py
│   ├── test_phase3_feature_importance.py
│   ├── test_phase3_stabilization.py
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
