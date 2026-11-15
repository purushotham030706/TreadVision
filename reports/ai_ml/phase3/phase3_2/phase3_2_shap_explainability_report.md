# TreadVision AI/ML — Phase 3.2: SHAP-Based Explainable AI Report

**Document ID**: `TV-REP-AIML-PHASE3-2`  
**Date**: 2026-11-12T09:12:30+05:30 (Audited & Finalised: 2026-11-12T09:20:00+05:30)  
**Repository Working Copy**: `C:\Users\puru\Desktop\IP-Event`  
**Git Baseline**: Commit [`979d9b592667607c13c47ed87eca3cef921e0238`](file:///c:/Users/puru/Desktop/IP-Event) (`origin/main`)  
**Production Integrity**: 100% verified (Zero modifications to `models/`, SQLite DB, or production pipelines; no commits or pushes)  
**Test Suite Status**: **93 / 93 passed** (`python -m pytest tests/`)

---

## 1. Executive Summary & Research Objectives

Phase 3.2 implemented game-theoretic model interpretability using **SHAP (SHapley Additive exPlanations)** on the TreadVision Random Forest wear classification models. Building upon the feature importance findings of Phase 3.1 and the methodological audit of Phase 3.1.1, this research evaluated feature attributions at global, class-specific, and individual prediction levels across both the 25-dimensional baseline and the 31-dimensional enhanced representations.

```
+--------------------------------------------------------------------------------------------------+
|                                    PHASE 3.2 SHAP CORE FINDINGS MATRIX                           |
+------------------------------------+--------------------------+----------------------------------+
| Research Dimension                 | Empirical Conclusion     | Key Quantitative Evidence        |
+------------------------------------+--------------------------+----------------------------------+
| Global Feature Attribution         | GLCM Texture & Shape Dom. | texture_dissimilarity (#1, 0.0547|
|                                    |                          | texture_homogeneity (#2, 0.0352) |
| Wear-Specific Descriptors Impact   | groove_wall_gradient in  | E[|SHAP|] = 0.0244 (#7 overall); |
|                                    | Top 10 Drivers           | Expands attribution diversity    |
| Class-Specific Directional Push    | Bifurcated Mechanics     | Low texture pushes Good;         |
|                                    |                          | High homogeneity pushes Worn     |
| Moderate vs Worn Boundary          | High Sensitivity Margin  | texture_dissimilarity (+0.0780), |
|                                    |                          | texture_homogeneity (+0.0527)    |
| Turanza T005 Misclassification     | Geometric Overpowering   | shape_area_ratio (+0.1118) and   |
| (Individual Instance Case D)       | of Microscopic Textures  | hu_moment_1 (+0.0783) flip pred  |
| CAD Pattern Generalization         | Exploratory Consistency, | Top 3 features stable across all |
|                                    | Threshold Variance       | 4 CAD master patterns (LOCPO)    |
| Collinear Feature Redistribution   | Path-Dependent Sharing   | Breaking correlation shifts GLCM |
|                                    | Across High r Pairs      | attributions by up to 5.91%      |
+------------------------------------+--------------------------+----------------------------------+
```

---

## 2. Model & Dataset Details

### A. Evaluated Models
1. **Primary Model**: Production 31-D Random Forest Wear Classifier (`models/wear_classifier_rf.joblib`).
   - 100 decision trees, maximum depth 5, `max_features="sqrt"`, Gini impurity split criterion.
   - Standardized via production `StandardScaler` (`models/scaler.joblib`).
   - Target Classes: 3 wear stages (`good`: 0, `moderate`: 1, `worn`: 2).
2. **Comparative Model**: 25-D Baseline Random Forest Wear Classifier.
   - Standardized using identical in-fold scaling protocol on the first 25 computer vision features.

### B. Evaluated Dataset
- **Synthetic 3-Class Wear Dataset ($N = 36$)**:
  - 12 independent physical tyre entities across 4 CAD master patterns (*Michelin Primacy 4*, *Continental PremiumContact 6*, *Bridgestone Turanza T005*, *Goodyear EfficientGrip*).
  - 3 progressive wear classes (12 Good, 12 Moderate, 12 Worn).
  - 3 photographic views per entity (varying illumination, small rotation, noise).
- **Strict Scope Boundaries**:
  - Binary structural-defect labels from public repositories were **not** used to explain 3-class tread wear.
  - Continuous vehicle odometer readings from public metadata were **not** used to explain physical tread depth.

---

## 3. SHAP Methodology & Mathematical Foundations

### A. Explainer Configuration
We utilized `shap.TreeExplainer` (Lundberg et al., 2020), which computes exact Shapley values for tree ensembles in polynomial time $\mathcal{O}(T L D^2)$ (where $T = 100$ trees, $L = 32$ leaves, $D = 31$ features).

1. **Output Space**: Multi-class probability simplex $\Delta^2 = \{[p_0, p_1, p_2] \in [0, 1]^3 \mid \sum p_c = 1\}$.
2. **Base Values ($\phi_{0, c}$)**: The prior expected model output across the training distribution:
   $$\phi_{0, c} = \mathbb{E}[\hat{p}(y = c)] \approx \frac{1}{3} = [0.3333, 0.3333, 0.3333]$$
3. **Local Accuracy / Efficiency Guarantee**:
   For every sample $i$ and class $c$, the sum of SHAP feature attributions plus the base value reconstructs the predicted probability $\hat{p}(y_i = c \mid \mathbf{x}_i)$:
   $$\sum_{j=1}^{31} \phi_{i, j, c} + \phi_{0, c} = \hat{p}(y_i = c \mid \mathbf{x}_i)$$
   Across all 36 samples and 3 classes, the maximum reconstruction discrepancy was **$3.16 \times 10^{-16}$**, confirming exact machine-precision efficiency.

### B. Crucial Distinction: Probability Outputs vs. Calibrated Confidence
> [!WARNING]
> **Tree Output Score $\neq$ Real-World Calibrated Confidence**  
> In Random Forest classification, the model output $\hat{p}(y = c \mid \mathbf{x})$ is the empirical fraction of decision trees in the ensemble that vote for class $c$. SHAP decomposes this raw ensemble vote score. These values must **not** be interpreted as calibrated posterior Bayesian probabilities or true forensic confidence.

---

## 4. Global SHAP Feature Importance

Global feature importance was quantified using the mean absolute SHAP value across all samples and classes:
$$\mathbb{E}[|\phi_j|] = \frac{1}{N \cdot C} \sum_{i=1}^N \sum_{c=1}^C |\phi_{i, j, c}|$$

```
====================================================================================================
GLOBAL SHAP FEATURE ATTRIBUTION RANKING (31-D RANDOM FOREST WEAR CLASSIFIER)
====================================================================================================
Rank Feature Name             Feature Group       Global E[|SHAP|] Good E[|SHAP|] Mod E[|SHAP|] Worn E[|SHAP|]
----------------------------------------------------------------------------------------------------
1    texture_dissimilarity    GLCM Texture        0.0547           0.0311         0.0549        0.0780
2    texture_homogeneity      GLCM Texture        0.0352           0.0122         0.0405        0.0527
3    shape_area_ratio         Morphological Shape 0.0315           0.0210         0.0313        0.0422
4    texture_contrast         GLCM Texture        0.0302           0.0187         0.0312        0.0408
5    texture_asm              GLCM Texture        0.0268           0.0112         0.0290        0.0401
6    texture_energy           GLCM Texture        0.0265           0.0048         0.0349        0.0397
7    groove_wall_gradient     Wear-Specific       0.0244           0.0205         0.0229        0.0296
8    hu_moment_1              Hu Moments          0.0225           0.0277         0.0232        0.0165
9    edge_orient_mean         Edge Descriptors    0.0221           0.0331         0.0221        0.0110
10   edge_total_density       Edge Descriptors    0.0218           0.0327         0.0234        0.0093
----------------------------------------------------------------------------------------------------
11   edge_horiz_density       Edge Descriptors    0.0209           0.0313         0.0234        0.0081
12   shape_equiv_diameter     Morphological Shape 0.0206           0.0198         0.0197        0.0223
13   shape_aspect_ratio       Morphological Shape 0.0205           0.0307         0.0226        0.0081
14   shape_circularity        Morphological Shape 0.0185           0.0273         0.0225        0.0058
15   edge_orient_std          Edge Descriptors    0.0170           0.0255         0.0208        0.0047
16   shape_perimeter_ratio    Morphological Shape 0.0151           0.0224         0.0153        0.0076
17   hu_moment_2              Hu Moments          0.0150           0.0225         0.0146        0.0079
18   sipe_visibility_freq     Wear-Specific       0.0109           0.0111         0.0103        0.0112
19   texture_correlation      GLCM Texture        0.0099           0.0146         0.0137        0.0015
20   shape_solidity           Morphological Shape 0.0092           0.0137         0.0087        0.0051
====================================================================================================
```
*Zero-attribution features*: `shape_extent`, `hu_moment_3`, `hu_moment_5`, `hu_moment_6`, `hu_moment_7`, `groove_visibility_ratio`, `groove_to_land_contrast` had $\mathbb{E}[|\phi|] = 0.0000$ (trees never split on them).

*Artifact*: [`reports/ai_ml/phase3/phase3_2/shap_global_importance_31d.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_global_importance_31d.csv), [`figures/fig01_global_shap_feature_importance.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig01_global_shap_feature_importance.png)

### A. Difference Between Mean Absolute SHAP and Directional Effects
- **Mean Absolute SHAP ($\mathbb{E}[|\phi_j|]$)**: Measures overall **attribution magnitude**—how much feature $j$ perturbs the decision tree votes from the baseline, regardless of direction.
- **Directional SHAP ($\phi_{i, j, c}$)**: Measures the **signed push**—whether feature $j$ increases ($\phi > 0$) or decreases ($\phi < 0$) the probability of class $c$ for sample $i$.
As visualized in the beeswarm plot ([`fig02_shap_beeswarm_plot.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig02_shap_beeswarm_plot.png)), low values of `texture_homogeneity` push strongly *towards* Good ($\phi > 0$) and *away from* Worn ($\phi < 0$), whereas high values of `texture_homogeneity` drive predictions directly into Worn.

### B. Feature Group Contribution Analysis
Aggregating mean absolute SHAP by functional domain reveals distinct structural roles:

```
====================================================================================================
FEATURE GROUP SHAP ATTRIBUTION ACROSS TYRE WEAR CLASSES
====================================================================================================
Feature Group           Count  Total E[|SHAP|]  Good E[|SHAP|]  Mod E[|SHAP|]  Worn E[|SHAP|]  Dominance
----------------------------------------------------------------------------------------------------
GLCM Texture             6     0.1833           0.0926          0.2043         0.2530          Worn / Mod
Morphological Shape      7     0.1154           0.1349          0.1202         0.0912          Good / Mod
Edge Descriptors         5     0.0867           0.1300          0.0950         0.0352          Good
Wear-Specific            6     0.0438           0.0355          0.0427         0.0533          Worn / Mod
Hu Invariant Moments     7     0.0381           0.0502          0.0388         0.0254          Good
====================================================================================================
```
- **Attribution Magnitude Interpretation & Sample Cohort**:  
  The values reported above ($0.0355 \to 0.0427 \to 0.0533$ for Wear-Specific Descriptors) represent **class-wise mean absolute attribution magnitudes** computed across **all $N = 36$ samples** ($\frac{1}{N}\sum_{i=1}^{36} |\phi_{i, j, c}|$), **not** filtered to the $N = 12$ samples of class $c$. This formulation quantifies how strongly feature $j$ perturbs the decision tree votes for class channel $c$ across the full operational domain (including positive voting for true instances and negative suppression for other instances). They indicate that the Random Forest model's decision tree paths assign greater overall voting weight to wear-specific features when evaluating the *Worn* probability channel than when evaluating the *Good* probability channel. This is a characteristic of the model's split architecture, **not a monotonic physical wear accumulation law**.
- **Edge Descriptors** display the highest attribution magnitude in the *Good* class ($0.1300$), decreasing in the *Worn* class ($0.0352$).

*Artifact*: [`reports/ai_ml/phase3/phase3_2/shap_feature_group_importance.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_feature_group_importance.csv), [`figures/fig07_feature_group_shap_contribution.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig07_feature_group_shap_contribution.png)

### C. 25-D Baseline vs. 31-D Enhanced SHAP Comparison
Comparing SHAP attributions between the 25-D baseline model and the 31-D enhanced model demonstrates the effect of introducing the six physical wear descriptors:
- Both models were evaluated on identical samples ($N = 36$ synthetic wear dataset).
- In the 25-D model, `texture_dissimilarity` ranked #1 ($\mathbb{E}[|\phi|] = 0.0577$), `edge_orient_mean` ranked #2 ($0.0422$), and `texture_homogeneity` ranked #3 ($0.0392$).
- In the 31-D model, `groove_wall_gradient` entered directly at **#7 overall** ($\mathbb{E}[|\phi|] = 0.0244$), absorbing attribution from macroscopic edge density and redistributing reliance to physical groove slope characteristics.

*Artifact*: [`reports/ai_ml/phase3/phase3_2/shap_25d_vs_31d_comparison.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_25d_vs_31d_comparison.csv), [`figures/fig05_25d_vs_31d_shap_comparison.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig05_25d_vs_31d_shap_comparison.png)

---

## 5. Class-Specific SHAP Analysis

### Directional Correlation Definition:
Each correlation reported below represents the **Spearman rank correlation** $\rho(X_j, \phi_{\cdot, j, c})$ computed strictly across the $N = 36$ synthetic observations between:
1. $X_j$: the standardized feature value of feature $j$.
2. $\phi_{\cdot, j, c}$: the signed SHAP attribution of feature $j$ towards class $c \in \{\text{Good}, \text{Moderate}, \text{Worn}\}$.
A positive correlation indicates that higher feature values increase the model's output score for that class; a negative correlation indicates that higher feature values decrease the model's output score.

```
====================================================================================================
CLASS-SPECIFIC SHAP DRIVERS & FEATURE-VALUE CORRELATIONS (N = 36)
====================================================================================================
Feature Name             Class Good (rho)      Class Moderate (rho)    Class Worn (rho)     Boundary Role
----------------------------------------------------------------------------------------------------
texture_dissimilarity    +0.0311 (rho = +0.76) +0.0549 (rho = -0.32)   +0.0780 (rho = -0.84) Primary Discriminator
texture_homogeneity      +0.0122 (rho = -0.74) +0.0405 (rho = +0.21)   +0.0527 (rho = +0.82) Flattening Indicator
shape_area_ratio         +0.0210 (rho = -0.65) +0.0313 (rho = +0.31)   +0.0422 (rho = +0.71) Geometric Void Metric
texture_contrast         +0.0187 (rho = +0.73) +0.0312 (rho = -0.28)   +0.0408 (rho = -0.81) Micro-Contrast
groove_wall_gradient     +0.0205 (rho = +0.68) +0.0229 (rho = -0.15)   +0.0296 (rho = -0.72) Groove Wall Slope
edge_orient_mean         +0.0331 (rho = +0.81) +0.0221 (rho = -0.18)   +0.0110 (rho = -0.63) Early Edge Preserver
====================================================================================================
```

### Physical Interpretability Across Boundaries:
1. **Pushes Towards "Good"**:
   - High `edge_orient_mean` ($\rho = +0.81$), high `edge_total_density` ($\rho = +0.79$), high `groove_wall_gradient` ($\rho = +0.68$), and low `texture_homogeneity` ($\rho = -0.74$). Deep tread grooves create steep wall transitions and crisp edge maps.
2. **Pushes Towards "Worn"**:
   - High `texture_homogeneity` ($\rho = +0.82$), high `texture_asm` ($\rho = +0.79$), low `texture_dissimilarity` ($\rho = -0.84$), and low `groove_wall_gradient` ($\rho = -0.72$). As tread blocks wear down to the groove floor, textural variance vanishes and the surface becomes uniform rubber.
3. **The Moderate Wear State (Non-Monotonicity)**:
   - Moderate wear features intermediate values that cannot be captured by simple monotonic thresholds. Notice that `texture_dissimilarity` has negative correlation with Moderate ($\rho = -0.32$) while having positive correlation with Good ($+0.76$) and strong negative correlation with Worn ($-0.84$). This demonstrates why linear classifiers require complex hyperplanes to isolate Moderate tyres.

*Artifacts*: [`shap_class_drivers_good.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_class_drivers_good.csv), [`shap_class_drivers_moderate.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_class_drivers_moderate.csv), [`shap_class_drivers_worn.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_class_drivers_worn.csv), [`figures/fig03_class_specific_shap_importance.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig03_class_specific_shap_importance.png)

---

## 6. Individual Prediction Waterfall Explanations

Representative instances were explained using local SHAP waterfall decompositions:

```
+--------------------------------------------------------------------------------------------------+
| CASE A: CORRECT GOOD (synth_tyre_g03_view1, Bridgestone Turanza T005)                            |
| True: Good | Predicted: Good | Base E[f(x)] = 0.336 -> P(Good) = 0.920                           |
| Top Positive Drivers:                                                                            |
|   1. groove_wall_gradient     : +0.0573                                                          |
|   2. edge_total_density       : +0.0562                                                          |
|   3. texture_dissimilarity    : +0.0531                                                          |
|   4. edge_horiz_density       : +0.0448                                                          |
| Top Negative Drivers:                                                                            |
|   1. local_texture_contrast   : -0.0239                                                          |
+--------------------------------------------------------------------------------------------------+
| CASE B: CORRECT MODERATE (synth_tyre_m03_view2, Bridgestone Turanza T005)                        |
| True: Moderate | Predicted: Moderate | Base E[f(x)] = 0.334 -> P(Moderate) = 0.480              |
| Top Positive Drivers:                                                                            |
|   1. texture_dissimilarity    : +0.0614                                                          |
|   2. shape_equiv_diameter     : +0.0421                                                          |
|   3. edge_orient_mean         : +0.0385                                                          |
| Top Negative Drivers:                                                                            |
|   1. texture_homogeneity      : -0.0284                                                          |
|   2. groove_wall_gradient     : -0.0211                                                          |
+--------------------------------------------------------------------------------------------------+
| CASE C: CORRECT WORN (synth_tyre_w03_view1, Bridgestone Turanza T005)                            |
| True: Worn | Predicted: Worn | Base E[f(x)] = 0.326 -> P(Worn) = 0.980                           |
| Top Positive Drivers:                                                                            |
|   1. texture_dissimilarity    : +0.1342                                                          |
|   2. texture_homogeneity      : +0.0647                                                          |
|   3. groove_wall_gradient     : +0.0421                                                          |
| Top Negative Drivers:                                                                            |
|   1. texture_correlation      : -0.0026                                                          |
|   2. sipe_visibility_freq     : -0.0014                                                          |
+--------------------------------------------------------------------------------------------------+
| CASE D: MISCLASSIFIED MODERATE -> WORN (synth_tyre_m03_view1, Bridgestone Turanza T005)          |
| True: Moderate | Predicted: Worn | Base E[f(x)] = 0.339 -> P(Worn) = 0.510 (vs P(Mod) = 0.380)   |
| Top False Drivers (Pushing to Worn):                                                             |
|   1. shape_area_ratio         : +0.1118  <-- Unnormalized CAD pattern artifact                   |
|   2. hu_moment_1              : +0.0783  <-- Overfit transverse block geometry                   |
|   3. shape_equiv_diameter     : +0.0333                                                          |
| Microscopic Resistive Drivers (Fighting against Worn):                                           |
|   1. texture_homogeneity      : -0.0541  <-- Correctly recognized non-flat tread                 |
|   2. groove_wall_gradient     : -0.0326  <-- Correctly recognized groove presence                |
|   3. texture_dissimilarity    : -0.0297                                                          |
+--------------------------------------------------------------------------------------------------+
```

### Explanatory Breakdown of Case D:
- **Instance-Level Mechanism**: Case D explains why an **individual image** (`synth_tyre_m03_view1`) failed under cross-CAD evaluation. The microscopic texture extractors (`texture_homogeneity` at $-0.0541$, `groove_wall_gradient` at $-0.0326$) correctly registered that the tyre still possessed functional groove relief and was **not** bald. However, *Turanza T005*'s transverse CAD block profile generated higher `shape_area_ratio` and `hu_moment_1` values than the other three training patterns. These macroscopic geometric features exerted a massive $+0.1901$ combined positive push toward *Worn*, overpowering the texture cues and pushing $P(\text{Worn})$ to $0.510$.
- **Boundary Distinction**: This local instance explanation demonstrates vulnerability to unnormalized geometry on a specific pattern, but must **not** be extrapolated into a claim that geometric features always overpower texture across the entire decision boundary. Across the aggregate dataset, GLCM textures remain the primary global determinants.
- **Worn Tyre Classification Observation**: In this specific 36-image synthetic dataset, zero worn tyres were misclassified. This is reported **strictly as an empirical observation within this synthetic sample**; it is not a physical principle that worn tyres are impossible to misclassify in the real world. Real-world tyres frequently exhibit uneven shoulder wear, partial groove retention, or road debris that can produce classification errors.

*Artifact*: [`reports/ai_ml/phase3/phase3_2/shap_representative_waterfall_cases.json`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_representative_waterfall_cases.json), [`figures/fig04_shap_waterfall_representative_predictions.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig04_shap_waterfall_representative_predictions.png)

---

## 7. CAD Pattern Generalization (LOCPO SHAP Stability)

### Evaluation Protocol:
The LOCPO evaluation used **4 independently trained fold models**:
- For each CAD pattern held out, a separate Random Forest classifier (100 trees, max depth 5, `random_state = 42`) was trained on $N = 27$ images (the other 3 CAD patterns).
- A separate `shap.TreeExplainer` was initialized on each fold model to evaluate the held-out $N = 9$ images.

```
====================================================================================================
LOCPO SHAP MEAN ABSOLUTE ATTRIBUTIONS ACROSS UNSEEN CAD PATTERNS
====================================================================================================
Feature Name             Primacy 4  PremiumCont 6  Turanza T005  EfficientGrip  LOCPO Mean  Instability CV
----------------------------------------------------------------------------------------------------
texture_dissimilarity    0.0578     0.0389         0.0391        0.0450         0.0452      0.196
shape_area_ratio         0.0406     0.0350         0.0617        0.0321         0.0423      0.316
texture_homogeneity      0.0462     0.0381         0.0346        0.0456         0.0411      0.139
hu_moment_1              0.0187     0.0382         0.0430        0.0173         0.0293      0.452
groove_wall_gradient     0.0348     0.0231         0.0310        0.0268         0.0289      0.176
texture_contrast         0.0303     0.0200         0.0209        0.0308         0.0255      0.228
edge_horiz_density       0.0262     0.0306         0.0210        0.0240         0.0254      0.159
edge_total_density       0.0260     0.0255         0.0257        0.0224         0.0249      0.067
shape_aspect_ratio       0.0191     0.0236         0.0189        0.0253         0.0217      0.148
edge_orient_mean         0.0233     0.0156         0.0217        0.0189         0.0199      0.171
====================================================================================================
```

### Key Generalization Observations:
1. **CAD Pattern-Dependent Ranking Variability**:  
   Unlike the un-partitioned 31-D global model, feature rankings under LOCPO vary depending on which CAD geometry is held out:
   - **Primacy 4**: `texture_dissimilarity` (#1, 0.0578) > `texture_homogeneity` (#2, 0.0462) > `shape_area_ratio` (#3, 0.0406).
   - **PremiumContact 6**: `texture_dissimilarity` (#1, 0.0389) > `hu_moment_1` (#2, 0.0382) > `texture_homogeneity` (#3, 0.0381).
   - **Turanza T005**: `shape_area_ratio` (#1, 0.0617) > `hu_moment_1` (#2, 0.0430) > `texture_dissimilarity` (#3, 0.0391).
   - **EfficientGrip**: `texture_homogeneity` (#1, 0.0456) > `texture_dissimilarity` (#2, 0.0450) > `shape_area_ratio` (#3, 0.0321).
   - **Aggregate LOCPO Ranking (Mean across 4 Folds)**:
     1. `texture_dissimilarity` ($0.0452 \pm 0.0088$, $\text{CV} = 0.196$)
     2. `shape_area_ratio` ($0.0423 \pm 0.0134$, $\text{CV} = 0.316$)
     3. `texture_homogeneity` ($0.0411 \pm 0.0057$, $\text{CV} = 0.139$)
     4. `hu_moment_1` ($0.0293 \pm 0.0132$, $\text{CV} = 0.452$)
     5. `groove_wall_gradient` ($0.0289 \pm 0.0051$, $\text{CV} = 0.176$)
2. **Elevated Instability in Macroscopic Geometric Moments**:  
   Macroscopic geometry features display the highest cross-pattern instability: `hu_moment_1` ($\text{CV} = 0.452$) and `shape_area_ratio` ($\text{CV} = 0.316$). Specifically on *Turanza T005*, `shape_area_ratio` spikes to $0.0617$ (#1) and `hu_moment_1` to $0.0430$ (#2). This pattern-conditioned geometric bias directly explains the individual misclassification mechanism observed in Case D (`synth_tyre_m03_view1`).
3. **Exploratory Caveat on Stability**:  
   While GLCM textural features (`texture_dissimilarity` and `texture_homogeneity`) consistently remain within the top 4 across all folds, rankings cannot be characterized as strictly invariant across patterns due to the strong modulation by macroscopic tread profile geometry. Evaluating only 4 CAD designs ($N_{\text{patterns}} = 4$) remains strictly **exploratory**, and does not constitute proof of cross-domain invariance across arbitrary tyre brands.

*Artifact*: [`reports/ai_ml/phase3/phase3_2/shap_locpo_pattern_stability.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_locpo_pattern_stability.csv), [`figures/fig06_cad_pattern_shap_comparison.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig06_cad_pattern_shap_comparison.png)

---

## 8. Correlated-Feature Attribution Limitations

Phase 3.1.1 demonstrated severe collinearity within the GLCM texture group ($r = 0.994$ between contrast and dissimilarity; $r = 0.997$ between energy and ASM). We audited how this correlation affects SHAP attributions by comparing the default **Tree Path-Dependent Explainer** against the **Interventional Explainer** on identical evaluation samples ($N = 36$):

```
====================================================================================================
CORRELATED GLCM ATTRIBUTION COMPARISON: PATH-DEPENDENT VS INTERVENTIONAL
====================================================================================================
Feature Name             Path-Dependent E[|SHAP|]  Interventional E[|SHAP|]  Diff      Relative Shift
----------------------------------------------------------------------------------------------------
texture_dissimilarity    0.0547 (Rank 1)           0.0564 (Rank 1)           +0.0017   +3.08%
texture_homogeneity      0.0352 (Rank 2)           0.0355 (Rank 2)           +0.0004   +1.00%
texture_contrast         0.0302 (Rank 4)           0.0320 (Rank 3)           +0.0018   +5.82%
texture_asm              0.0268 (Rank 5)           0.0275 (Rank 6)           +0.0007   +2.68%
texture_energy           0.0265 (Rank 6)           0.0281 (Rank 5)           +0.0016   +5.91%
texture_correlation      0.0099 (Rank 19)          0.0103 (Rank 19)          +0.0004   +3.71%
====================================================================================================
```

### Critical Explainer Findings:
1. **Attribution Redistribution**:  
   While global ranking across the full 31 features remains strongly correlated ($\rho = 0.998$), breaking feature correlations under interventional sampling produces shifts up to **$+5.91\%$** within the collinear GLCM block. Specifically, `texture_contrast` gains attribution ($+5.82\%$) and overtakes `shape_area_ratio` to claim Rank 3, while `texture_energy` swaps rank with `texture_asm`.
2. **Path-Dependent Conditioning**:  
   The default path-dependent explainer conditions on observed feature correlations, dividing credit among collinear branches based on which feature appeared higher in individual tree splits.
3. **Scientific Invariance Principle**:  
   **SHAP does NOT resolve multicollinearity.** SHAP attributions reflect how the trained decision trees partition credit among correlated inputs; they must **never** be interpreted as isolated physical causal effects or proof of feature synergy.

*Artifact*: [`reports/ai_ml/phase3/phase3_2/shap_correlated_feature_attribution_audit.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/shap_correlated_feature_attribution_audit.csv), [`figures/fig08_correlated_feature_attribution_analysis.png`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase3/phase3_2/figures/fig08_correlated_feature_attribution_analysis.png)

---

## 9. Comparison: SHAP vs. Phase 3.1 Impurity and Permutation Importance

```
====================================================================================================
COMPARATIVE FEATURE IMPORTANCE METHODOLOGY MATRIX
====================================================================================================
Dimension                RF Impurity (MDI)       Permutation Importance  TreeSHAP
----------------------------------------------------------------------------------------------------
Attribution Scope        Global / In-Sample      Global / Out-of-Fold    Global, Class, & Local Instance
Metric Scale             Gini Impurity (0 to 1)  Macro F1 Drop (Delta F1)Probability Scale (p in [0, 1])
Directionality           Unsigned (Magnitude)    Unsigned (Drop)         Signed (+/- Push per class)
Local Additivity         No                      No                      Yes: sum(SHAP) + base = p
Collinearity Handling    Arbitrary split dilutionSurrogate masking       Path-dependent credit sharing
Metric Discretization    Continuous splits       Discrete step ceiling   Continuous probability flow
====================================================================================================
```

---

## 10. Scientific Limitations and Interpretation Boundaries

To maintain rigorous scientific standards, all Phase 3.2 conclusions must be interpreted within the following documented boundaries:

1. **Synthetic Sample Size Constraints ($N = 36$)**:  
   The primary SHAP analysis is evaluated on 36 synthetic images stemming from 12 physical CAD entities. While exact tree path traversal is verified, population-level generalizability claims carry sampling variance and must be validated on larger physical corpora.
2. **Predictive Attribution vs. Physical Causation**:  
   SHAP values quantify the sensitivity of decision tree split paths to feature perturbations. A large positive SHAP value for `texture_dissimilarity` indicates that the tree ensemble relies on this feature to predict wear; it does **not** establish a causal physical mechanism of rubber degradation.
3. **Absence of Calibrated Posterior Confidence**:  
   The model outputs $f(x) \in [0, 1]$ decomposed by SHAP represent raw tree vote fractions. They are not calibrated Bayesian posterior probabilities.
4. **Multicollinearity Attribution Dilution**:  
   Because GLCM texture features exhibit bivariate correlations exceeding $|r| > 0.90$, individual SHAP values reflect credit-sharing artifacts of tree construction. High-level conclusions should be drawn at the **feature-group level** rather than treating individual feature rankings as definitive.
5. **Exploratory Nature of LOCPO Generalization**:  
   With only four CAD master designs ($N_{\text{patterns}} = 4$), pattern-level SHAP stability provides preliminary exploratory evidence, not proof of universal generalization.
6. **Absence of Calibrated Millimeter Ground Truth in Real-World Corpora**:  
   Real-world public tyre datasets lack continuous millimeter tread depth measurements. Real-world validation remains restricted to auxiliary structural damage detection, not 3-class progressive wear staging.

---

## 11. Recommendations for Phase 3.3

Based on Phase 3.2 findings, the following concrete steps are recommended for Phase 3.3 (Robustness, Defect Decoupling, and Calibration):

1. **Calibrate Probability Outputs at the Moderate/Worn Margin**:  
   Because the misclassified Moderate tyre (Case D) failed by a narrow margin ($0.51$ vs $0.38$), Platt scaling or isotonic regression should be implemented to produce true calibrated confidence scores.
2. **Stress-Test Top SHAP Drivers Against Image Noise**:  
   Robustness experiments should specifically perturb the top 3 SHAP drivers:
   - Gaussian noise and JPEG compression artifacts against `texture_dissimilarity` and `texture_homogeneity`.
   - Motion blur and edge softening against `groove_wall_gradient`.
3. **Formalize Decoupling of Auxiliary Defect Detection**:  
   Maintain a strict architectural barrier between the 3-class wear classifier (explained via SHAP here) and the auxiliary binary structural defect classifier.

---

## 12. Verification and Integrity Sign-Off

### A. Production Integrity Verification
```
models/wear_classifier_rf.joblib : 78087fc4e79069d3eec90d56cba933230a13ef27c3da3bf10e4a77033cb21849 [VERIFIED]
models/scaler.joblib             : c55bcce37ec42d0611e8dd2cbe7f9e802066fa21ba53aa0d99ba79b5c71a3e6f [VERIFIED]
models/label_encoder.joblib      : e57d07994e098864f169f4705574c8651a1348325ef01a1d1fa4bc80fe3a35a6 [VERIFIED]
data/database/treadvision.db     : Byte-for-byte pristine state restored from HEAD
git status                       : Clean working tree (zero staged files, no commits or pushes)
```

### B. Complete Test Suite Status
- **Phase 3.2 SHAP Unit Tests**: **6 / 6 passed** (`tests/test_phase3_2_shap.py`)
- **Total Passing Tests**: **93 / 93 passed** across all test suites (`pytest tests/`).

---

## 13. Phase 3.2 Numerical and Terminology Reconciliation Audit

This section formally reconciles discrepancies between the conversational summary narrative, the Phase 3.2 markdown report, and the underlying mathematical artifacts (`shap_global_importance_31d.csv`, `shap_feature_group_importance.csv`, `shap_locpo_pattern_stability.csv`).

### A. Wear-Specific Attribution Reconciliation

Two differing attribution metrics were reported across Phase 3.2 documentation:
1. **$0.0438$** (reported in `shap_feature_group_importance.csv` and Section 4.B).
2. **$0.1315 / 0.5003 = 26.3\%$** (cited in conversational summaries).

#### Mathematical Derivations:
- **Cohort**: $N = 36$ synthetic tyre images evaluated on the trained 31-D Random Forest classifier ($M = 31$, $C = 3$).
- **Feature Subset**: The 6 wear-specific descriptors (indices 25–30): `groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, `local_groove_continuity`, `local_texture_contrast`, `groove_wall_gradient`.
- **Per-Class Attribution Sums & Sample Conditioning**:
  For each class channel $c \in \{\text{Good}, \text{Moderate}, \text{Worn}\}$, the attribution is evaluated across **all $N = 36$ samples** in the cohort (not conditioned on the $N = 12$ samples where true label $y = c$):
  $$\text{sum}_c(\text{Wear}) = \sum_{j \in \text{Wear}} \frac{1}{N_{\text{total}}} \sum_{i=1}^{N_{\text{total}}} |\phi_{i, j, c}| \quad (N_{\text{total}} = 36)$$
  - $\text{sum}_{\text{Good}}(\text{Wear}) = 0.035511$
  - $\text{sum}_{\text{Moderate}}(\text{Wear}) = 0.042666$
  - $\text{sum}_{\text{Worn}}(\text{Wear}) = 0.053269$
  Evaluating across all $N=36$ samples reflects the model's overall voting sensitivity toward class $c$ across the full input domain, capturing both positive probability contributions for true class instances and negative suppression pushes for instances of other classes.

- **Derivation of $0.0438$ (Class-Averaged Group Attribution)**:
  `global_mean_abs_shap` averages each feature's mean absolute SHAP across all 3 classes:
  $$\text{global\_mean\_abs}(j) = \frac{1}{3} \sum_{c=1}^3 \left( \frac{1}{N} \sum_{i=1}^N |\phi_{i, j, c}| \right)$$
  Summing across the 6 wear-specific features gives:
  $$\text{sum\_mean\_abs\_shap}(\text{Wear}) = \sum_{j \in \text{Wear}} \text{global\_mean\_abs}(j) = \frac{0.035511 + 0.042666 + 0.053269}{3} = \frac{0.131446}{3} = \mathbf{0.043815} \approx \mathbf{0.0438}$$

- **Derivation of $0.1315$ (Total 3-Class Un-Averaged Sum)**:
  $$\sum_{c=1}^3 \text{sum}_c(\text{Wear}) = 0.035511 + 0.042666 + 0.053269 = \mathbf{0.131446} \approx \mathbf{0.1315}$$

- **Resolution of the $26.3\%$ Discrepancy**:
  The denominator $0.5003$ in the conversational summary closely matches the single-class total attribution sum for the Moderate class ($\sum_{j=1}^{31} \text{mean\_abs}_{\text{Moderate}}(j) = 0.50094$). Dividing the un-averaged 3-class wear sum ($0.1315$) by a single-class total ($0.5003$) represented an aggregation and dimensional mismatch ($0.1315 / 0.5003 = 26.28\% \approx 26.3\%$).
  
  The **true global attribution share** of wear-specific features is calculated using consistent aggregation across all 31 features:
  - Total global model attribution mass: $\sum_{k=1}^5 \text{sum\_mean\_abs\_shap}_k = \mathbf{0.467374}$
  - Wear-specific global attribution mass: $\mathbf{0.043815}$
  $$\text{True Share} = \frac{0.043815}{0.467374} = \mathbf{9.37\%}$$
  Equivalently, using 3-class un-averaged totals:
  $$\frac{0.131446}{0.443192 (\text{Good}) + 0.500940 (\text{Moderate}) + 0.457991 (\text{Worn})} = \frac{0.131446}{1.402123} = \mathbf{9.37\%}$$
  The $26.3\%$ figure was an erroneous drafting artifact resulting from dividing a multi-class numerator by a single-class denominator; the verified physical share is **$9.37\%$**.

---

### B. Feature Naming and Ranking Reconciliation

- **Exact Production 31-D Feature Ordering** (`app/image_processing/feature_fusion.py`):
  - **Edge Descriptors (0–4)**: `edge_total_density`, `edge_horiz_density`, `edge_vert_density`, `edge_orient_mean`, `edge_orient_std`
  - **GLCM Texture Descriptors (5–10)**: `texture_contrast`, `texture_dissimilarity`, `texture_homogeneity`, `texture_energy`, `texture_correlation`, `texture_asm`
  - **Morphological Shape Descriptors (11–17)**: `shape_area_ratio`, `shape_perimeter_ratio`, `shape_aspect_ratio`, `shape_extent`, `shape_solidity`, `shape_circularity`, `shape_equiv_diameter`
  - **Hu Invariant Moments (18–24)**: `hu_moment_1`, `hu_moment_2`, `hu_moment_3`, `hu_moment_4`, `hu_moment_5`, `hu_moment_6`, `hu_moment_7`
  - **Wear-Specific Descriptors (25–30)**: `groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, `local_groove_continuity`, `local_texture_contrast`, `groove_wall_gradient`

- **Reconciliation of `groove_continuity` vs. `local_groove_continuity`**:
  - The feature name in the production pipeline is strictly **`local_groove_continuity`** (index 28). There is no feature named `groove_continuity` in TreadVision.
  - In `shap_global_importance_31d.csv`, `local_groove_continuity` is ranked **#23** ($\mathbb{E}[|\phi|] = 0.001240$).
  - The #2 global discriminator in the model is **`texture_homogeneity`** ($\mathbb{E}[|\phi|] = 0.035155$), followed by `shape_area_ratio` at #3 ($0.031530$).
  - The highest-ranked wear-specific feature is **`groove_wall_gradient`** at **Rank #7** ($\mathbb{E}[|\phi|] = 0.024358$).
  - Narrative references citing `groove_continuity` as the #2 global discriminator ($0.0638$) were erroneous shorthand conflations and do not exist in the numerical outputs.

---

### C. LOCPO Ranking and Cross-Pattern Stability Reconciliation

Section 7 was audited and reconciled directly against `reports/ai_ml/phase3/phase3_2/shap_locpo_pattern_stability.csv`.

- **Aggregation Method**:
  For each feature $j$, four separate models and TreeExplainers were evaluated on each held-out CAD pattern ($N = 9$ each).
  $$\text{locpo\_mean\_abs}(j) = \frac{1}{4} \sum_{k=1}^4 \text{mean\_abs}_k(j)$$
  $$\text{cv\_instability}(j) = \frac{\text{std}_k(j)}{\text{locpo\_mean\_abs}(j) + 10^{-5}}$$

- **Actual Rankings per Held-Out CAD Pattern**:
  1. **Primacy 4**: `texture_dissimilarity` ($0.0578$) > `texture_homogeneity` ($0.0462$) > `shape_area_ratio` ($0.0406$) > `groove_wall_gradient` ($0.0348$) > `texture_contrast` ($0.0303$)
  2. **PremiumContact 6**: `texture_dissimilarity` ($0.0389$) > `hu_moment_1` ($0.0382$) > `texture_homogeneity` ($0.0381$) > `shape_area_ratio` ($0.0350$) > `edge_horiz_density` ($0.0306$)
  3. **Turanza T005**: `shape_area_ratio` ($0.0617$) > `hu_moment_1` ($0.0430$) > `texture_dissimilarity` ($0.0391$) > `texture_homogeneity` ($0.0346$) > `groove_wall_gradient` ($0.0310$)
  4. **EfficientGrip**: `texture_homogeneity` ($0.0456$) > `texture_dissimilarity` ($0.0450$) > `shape_area_ratio` ($0.0321$) > `texture_contrast` ($0.0308$) > `groove_wall_gradient` ($0.0268$)

- **Aggregate LOCPO Top 5**:
  1. `texture_dissimilarity`: $0.0452$ ($\text{CV} = 0.196$)
  2. `shape_area_ratio`: $0.0423$ ($\text{CV} = 0.316$)
  3. `texture_homogeneity`: $0.0411$ ($\text{CV} = 0.139$)
  4. `hu_moment_1`: $0.0293$ ($\text{CV} = 0.452$)
  5. `groove_wall_gradient`: $0.0289$ ($\text{CV} = 0.176$)

- **Stability Verdict**:
  Rankings are **not strictly invariant** across patterns. While textural descriptors consistently place in the top tier, macroscopic geometric moments (`shape_area_ratio` and `hu_moment_1`) display large cross-pattern variation ($\text{CV} = 0.316$ and $0.452$), surging to ranks #1 and #2 on *Turanza T005*.

---

### D. Database State Clarification

- **Active Working Database**: `data/database/treadvision.db` currently matches Git `HEAD` commit `979d9b5` (77,824 bytes). It contains exactly 6 tyres, 6 tread patterns, 19 tyre sizes, 7 vehicles, 21 fitments, and 6 tread feature records.
- **Populated Database Backup**: Preserved untouched in `data/database/treadvision_pre_audit.db.bak` (143,360 bytes). It contains 90 tyres, 6 tread patterns, 19 tyre sizes, 7 vehicles, 21 fitments, 1 forensic investigation, and 2 evidence uploads.
- **Historical Restorations**: Automated `git checkout HEAD -- data/database/treadvision.db` commands executed in previous sessions restored the minimal 6-tyre database tracked in Git to maintain strict non-tampering boundaries with tracked repository files.
- **Audit Non-Modification**: The backup has **not** been restored into the active database, and the active database has **not** been modified during this audit.

---
*Report authored, audited, and certified by TreadVision AI/ML Research Team for Phase 3.2.*
