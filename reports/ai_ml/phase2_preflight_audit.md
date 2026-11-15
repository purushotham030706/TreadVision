# TreadVision AI/ML — Phase 2 Preflight Data Integrity Audit

**Document Status:** Complete & Verified  
**Date:** 2026-11-10  
**Repository:** `C:\Users\puru\Desktop\IP-Event`  
**Scope:** Preflight data integrity audit across synthetic and acquired public datasets prior to Phase 2 model benchmarking.

---

## 1. Executive Summary

Prior to initiating model benchmarking and cross-validation experiments, an exhaustive preflight data integrity audit was conducted across the TreadVision synthetic dataset ($N = 36$) and the three public real-world datasets ($N = 3,999$ across Annotated Tyre, TyreNet, and Defective & Good Tyres).

### Key Audit Findings
1. **Zero Cross-Domain Hash Collision**: SHA-256 collision analysis confirmed zero byte-level overlap between the synthetic dataset and the public datasets ($0 / 4,035$).
2. **Duplicate Detection in Public Repositories**:
   - Synthetic dataset ($N = 36$): Exactly 36 unique SHA-256 hashes ($0$ duplicate files).
   - Public datasets ($N = 3,999$): Exactly 3,963 unique SHA-256 hashes. A total of 72 rows (36 duplicate image pairs) were detected in the public manifest:
     - *Digital Images of Defective and Good Condition Tyres*: 56 duplicate rows (28 identical pairs, e.g., `Defective (820).jpg` and `Defective (821).jpg`).
     - *TyreNet*: 10 duplicate rows (5 identical pairs).
     - *Annotated Tyre Image Dataset*: 6 duplicate rows (3 identical pairs).
3. **Physical Tyre Identity Availability & Multi-View Structure**:
   - **Synthetic Dataset**: Contains 12 discrete physical tyre entities (`tyre_g01` to `tyre_g04`, `tyre_m01` to `tyre_m04`, `tyre_w01` to `tyre_w04`), each captured across exactly 3 rotational/perspective views (`_view1`, `_view2`, `_view3`).
   - **Public Datasets**: Zero physical tyre tracking IDs exist ($0 / 3,999$). Each public image represents an unlinked, single-perspective photograph.
4. **Shared CAD Pattern Lineage (Critical Limitation)**:
   - The 12 synthetic entities are derived from 4 foundational 3D CAD tread patterns:
     - *Primacy 4*: `tyre_g01` (Good), `tyre_m01` (Moderate), `tyre_w01` (Worn)
     - *PremiumContact 6*: `tyre_g02` (Good), `tyre_m02` (Moderate), `tyre_w02` (Worn)
     - *Turanza T005*: `tyre_g03` (Good), `tyre_m03` (Moderate), `tyre_w03` (Worn)
     - *EfficientGrip*: `tyre_g04` (Good), `tyre_m04` (Moderate), `tyre_w04` (Worn)
   - *Limitation Statement*: The synthetic dataset does not contain 36 independently sourced physical tyres. It contains 12 simulated wear entities spanning 4 tread designs. Standard cross-validation without grouping introduces severe multi-view leakage. Grouping by `tyre_id` isolates multi-view leakage, but shared CAD pattern geometry remains across wear classes.
5. **Real-World Ground Truth Boundary**:
   - None of the three public datasets contain verified 3-class (Good, Moderate, Worn) wear labels.
   - Independent real-world 3-class classification accuracy **cannot** be measured without synthetic-to-real transfer assumptions or unverified heuristic label mapping. Public evaluations must be conducted as strictly decoupled binary defect or continuous mileage regression experiments.

---

## 2. Dataset & Metadata Inventory

| Dataset Name | Domain / Modality | Total Samples | Unique Hashes | Classes / Labels | Physical Groups Available |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Synthetic Wear Dataset** | 3D CAD Procedural Render | 36 | 36 | 3-Class: Good (12), Moderate (12), Worn (12) | Yes (12 tyre entities, 3 views each) |
| **Annotated Tyre Image Dataset** | Real Camera (In-situ Odometer) | 445 | 442 | Continuous: Mileage (0 – 113,000 km) | None (Unlinked photographs) |
| **TyreNet** | Real Camera (Cropped Tread) | 1,698 | 1,693 | Binary: Good (832), Defective (866) | None (Single isolated crops) |
| **Defective & Good Tyres** | Real Camera (Full Wheel/Vehicle) | 1,856 | 1,828 | Binary: Good (1,079), Defective (777) | None (Unlinked vehicle photos) |
| **Total Ingested Data** | Multi-Domain | 4,035 | 3,999 | — | 12 (Synthetic Only) |

### Feature Cache Verification
- **[`data/features/synthetic_features_31d.csv`](file:///c:/Users/puru/Desktop/IP-Event/data/features/synthetic_features_31d.csv)**:
  - 36 rows $\times$ 40 columns (9 metadata attributes + 31 numeric features).
  - Null/Inf Count: Exactly 0 across all 31 dimensions.
  - Extraction Success Rate: 100.0% ($36/36$).
- **[`data/features/public_features_31d.csv`](file:///c:/Users/puru/Desktop/IP-Event/data/features/public_features_31d.csv)**:
  - 3,999 rows $\times$ 40 columns.
  - Null/Inf Count: Exactly 0 across all 31 dimensions.
  - Extraction Success Rate: 100.0% ($3,999/3,999$).

---

## 3. Feature Representation Schemas: 25-D vs. 31-D

The TreadVision analytical architecture establishes two standardized feature sets extracted via [`app/image_processing/feature_fusion.py`](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/feature_fusion.py):

### 25-Dimensional Baseline Representation ($\mathbb{R}^{25}$)
1. **Edge Spatial Distribution (5 features, indices 0–4)**:
   - `edge_total_density`: Ratio of Canny edge pixels to total segmented tread pixels.
   - `edge_horiz_density`: Horizontal gradient projection magnitude density.
   - `edge_vert_density`: Vertical gradient projection magnitude density (longitudinal ribs).
   - `edge_orient_mean`: Mean edge gradient orientation angle ($\mu_\theta \in [-\pi, \pi]$).
   - `edge_orient_std`: Circular standard deviation of gradient orientation ($\sigma_\theta$).
2. **GLCM Surface Texture (6 features, indices 5–10)**:
   - `texture_contrast`: Gray-Level Co-occurrence Matrix intensity contrast.
   - `texture_dissimilarity`: Mean absolute pair difference.
   - `texture_homogeneity`: Inverse difference moment.
   - `texture_energy`: Uniformity of gray-level distribution ($\sum P_{i,j}^2$).
   - `texture_correlation`: Linear dependency of gray levels.
   - `texture_asm`: Angular Second Moment.
3. **Morphological Geometry (7 features, indices 11–17)**:
   - `shape_area_ratio`: Foreground tread segment area normalized to bounding rectangle.
   - `shape_perimeter_ratio`: Contour boundary perimeter normalized to equivalent circle.
   - `shape_aspect_ratio`: Bounding box width-to-height ratio.
   - `shape_extent`: Ratio of contour area to bounding box area.
   - `shape_solidity`: Ratio of contour area to convex hull area.
   - `shape_circularity`: Form factor $4\pi \cdot \text{Area} / \text{Perimeter}^2$.
   - `shape_equiv_diameter`: Diameter of circle with equivalent area.
4. **Scale-Invariant Hu Moments (7 features, indices 18–24)**:
   - `hu_moment_1` to `hu_moment_7`: Log-transformed algebraic moment invariants $\text{sign}(h_i) \cdot \log_{10}(|h_i|)$.

### 31-Dimensional Enhanced Representation ($\mathbb{R}^{31}$)
Incorporates the 25 baseline descriptors plus **6 Physical Wear-Specific Features (indices 25–30)**:
5. **Physical Tread Wear Descriptors (6 features)**:
   - `groove_to_land_contrast`: Local intensity difference between deepest tread channels and adjacent tread blocks.
   - `groove_visibility_ratio`: Proportion of continuous longitudinal channels exceeding visibility threshold.
   - `sipe_visibility_freq`: Spectral high-frequency peak density representing micro-sipe incisions.
   - `local_groove_continuity`: Length and unbroken connectivity of detected void paths.
   - `local_texture_contrast`: High-resolution localized patch variance along rib plateaus.
   - `groove_wall_gradient`: Gradient steepness across the transition zone between tread block and groove wall.

---

## 4. Leakage Risk Analysis & Mitigation

Prior evaluation systems often report overly optimistic classification performance due to subtle forms of data leakage. Three potential leakage vectors were audited:

### Leakage Vector 1: Multi-View Instance Leakage
- **Risk**: The synthetic dataset contains 3 views per tyre entity (e.g., `tyre_g01_view1.jpg`, `tyre_g01_view2.jpg`, `tyre_g01_view3.jpg`). In a naive $k$-fold cross-validation or random train/test split, view 1 may fall in train while view 2 falls in test. Because these views share identical CAD geometry, lighting parameters, and simulated wear states, the classifier memorizes instance features rather than learning generalizable wear patterns.
- **Audit Verification**: Confirmed that naive random splitting yields artificial $\approx 100\%$ accuracy due to multi-view memorization.
- **Mitigation Protocol**: Mandatory enforcement of `StratifiedGroupKFold` grouped strictly by `tyre_id`. All 3 views of any physical entity are constrained to either the training fold or the testing fold.

### Leakage Vector 2: Shared Pattern Lineage
- **Risk**: The synthetic dataset derives from 4 CAD tread pattern models. Each pattern exists across all three wear stages (e.g., `tyre_g01` = Good Primacy 4, `tyre_m01` = Moderate Primacy 4, `tyre_w01` = Worn Primacy 4). While grouping by `tyre_id` separates the 3 views of `tyre_g01`, the structural pattern design of Primacy 4 is still seen in the training fold if `tyre_m01` or `tyre_w01` is present.
- **Assessment**: With only 4 distinct pattern geometries in the synthetic dataset, full leave-one-pattern-out cross-validation would reduce the training set to 3 patterns and testing to 1 pattern. While this tests pattern-invariance, it must be acknowledged that the synthetic dataset's pattern diversity is limited ($N_{\text{patterns}} = 4$).
- **Reporting Requirement**: This report explicitly records this limitation. We do not claim synthetic evaluation represents unconstrained real-world pattern invariance.

### Leakage Vector 3: Feature Preprocessing & Scaling Leakage
- **Risk**: Fitting `StandardScaler` on the entire feature matrix prior to splitting leaks the global mean $\mu$ and standard deviation $\sigma$ from held-out test folds into the training process.
- **Mitigation Protocol**: All preprocessing scalers and transformers are encapsulated strictly within `sklearn.pipeline.Pipeline`. In every cross-validation fold, the scaler is fitted solely on $X_{\text{train}}$ and transformed on $X_{\text{test}}$.

---

## 5. Preflight Conclusion & Experimental Directives

1. **Synthetic Benchmarking Framework**:
   - The 25-D vs. 31-D comparison must use nested `StratifiedGroupKFold` grouped by `tyre_id` ($K_{\text{outer}} = 4$, $K_{\text{inner}} = 3$) with pipelines preventing scaling leakage.
   - Algorithms to benchmark under identical folds: Random Forest, Support Vector Machine (RBF/Linear/Poly), and K-Nearest Neighbours.
   - Fixed held-out test split must align with the historical baseline (`tyre_g04`, `tyre_m02`, `tyre_w03`) to ensure strict backward comparability.
2. **Real-World Benchmarking Framework**:
   - Do not force public images into 3-class wear categories.
   - Execute decoupled binary defect experiments on TyreNet ($N = 1,698$) and Defective/Good Tyres ($N = 1,856$) using 5-fold Stratified K-Fold.
   - Execute continuous mileage regression on Annotated Tyre ($N = 445$) using 5-fold K-Fold.
3. **Production Safety**:
   - All Phase 2 artifacts must reside in `reports/ai_ml/phase2/` and `models/research/`. Production files remain untouched.
