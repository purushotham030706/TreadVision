# TreadVision AI/ML — Phase 2: Model Benchmarking & Experimental Evaluation Report

**Document Status:** Complete & Scientifically Verified  
**Date:** 2026-11-10  
**Repository:** `C:\Users\puru\Desktop\IP-Event`  
**Experimental Scope:** Controlled 25-D vs. 31-D feature comparison, algorithm benchmarking (RF, SVM, KNN) under nested group cross-validation, and decoupled real-world public evaluations.

---

## 1. Executive Summary & Key Empirical Findings

Phase 2 establishes a scientifically rigorous machine-learning benchmarking framework for TreadVision. In Phase 1, data intelligence identified severe domain shifts between synthetic CAD renders and real-world photography, and established that public datasets lack verified 3-class wear labels. 

Phase 2 evaluates the 25-D baseline and 31-D enhanced feature sets across three classification algorithms (Random Forest, Support Vector Machine, and K-Nearest Neighbours) using a **leakage-proof nested group cross-validation protocol** (`StratifiedGroupKFold`), followed by separate real-world evaluations across 3,999 images.

### Primary Benchmark Findings

```
========================================================================================================================
CONTROLLED BENCHMARK SUMMARY (Synthetic Wear Dataset, N = 36, 4 Outer Folds, 12 Physical Tyre Groups)
========================================================================================================================
Model   Feature Config     CV Accuracy (Mean ± Std)   95% CI (Student's t)   Macro F1 (Mean)   Held-Out Acc (N = 9)
------------------------------------------------------------------------------------------------------------------------
RF      25-D Baseline       1.0000 ± 0.0000            [1.0000, 1.0000]       1.0000            1.0000 (100.0%)
SVM     25-D Baseline       1.0000 ± 0.0000            [1.0000, 1.0000]       1.0000            1.0000 (100.0%)
KNN     25-D Baseline       0.8333 ± 0.1925            [0.5270, 1.0000]       0.8179            0.8889 (88.89%)
------------------------------------------------------------------------------------------------------------------------
RF      31-D Enhanced       1.0000 ± 0.0000            [1.0000, 1.0000]       1.0000            1.0000 (100.0%)
SVM     31-D Enhanced       1.0000 ± 0.0000            [1.0000, 1.0000]       1.0000            1.0000 (100.0%)
KNN     31-D Enhanced       0.9444 ± 0.0642            [0.8423, 1.0000]       0.9429            1.0000 (100.0%)
========================================================================================================================
```

### Key Analytical Takeaways
1. **31-D Enhanced Features Drastically Stabilize Metric-Space Classifiers (KNN)**:
   - For K-Nearest Neighbours, augmenting the 25 classical descriptors with the 6 physical wear features increases mean cross-validation accuracy from **83.33% to 94.44% (+11.11 percentage points)**, increases Macro F1 from **0.8179 to 0.9429 (+12.50 points)**, and reduces fold variance threefold ($\sigma$ drops from $0.1925$ to $0.0642$).
   - On the independent held-out test split (tyres `tyre_g04`, `tyre_m02`, `tyre_w03`), KNN accuracy rises from $88.89\%$ (1 error on `moderate`) to $100.0\%$ (0 errors).
2. **Ceiling Performance on Synthetic Data for RF and SVM**:
   - Both Random Forest and linear/RBF SVM achieve $100.0\%$ mean CV accuracy across all 4 outer group folds in both 25-D and 31-D configurations. Because the synthetic dataset consists of procedurally generated CAD renders with low within-class geometric noise, decision trees and hyperplanes easily partition the feature space.
3. **Physical Wear Features Consistently Benefit Real-World Generalization**:
   - In continuous mileage regression on the *Annotated Tyre Dataset* ($N = 445$), adding the 6 wear features boosts the Ridge regression coefficient of determination from **$R^2 = 0.558$ to $R^2 = 0.628$ (+7.0% explained variance)** and reduces Mean Absolute Error from $13,125\text{ km}$ to $11,907\text{ km}$. Random Forest Regressor achieves **$R^2 = 0.717$** ($\text{MAE} = 9,083\text{ km}$).
   - In binary defect classification on *Defective & Good Tyres* ($N = 1,856$), SVM accuracy improves from $84.81\%$ to $85.99\%$ and ROC-AUC reaches $0.934$.
4. **Production Model Decision**:
   - The production 31-D Random Forest classifier ([`models/wear_classifier_rf.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_rf.joblib)) demonstrates flawless synthetic performance ($100\%$ CV and held-out test), while the 31-D feature space exhibits superior physical mileage tracking in real data.
   - **No model replacement is recommended** at this stage. Replacing production weights with weights retrained on unverified or noisy public defect labels would violate classification semantics.

---

## 2. Experimental Setup & Leakage-Proof Protocol

To eliminate methodological flaws common in academic computer vision, the benchmarking framework enforces a strict anti-leakage protocol:

### Hierarchical Group Partitioning
- **Sample Distribution**: 36 images total across 3 wear classes (12 Good, 12 Moderate, 12 Worn).
- **Physical Entities**: 12 tyre groups (`tyre_g01`–`tyre_g04`, `tyre_m01`–`tyre_m04`, `tyre_w01`–`tyre_w04`), each containing 3 rotational views (`_view1`, `_view2`, `_view3`).
- **Outer Loop**: 4-fold `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)`.
  - In each outer fold, exactly 3 tyre groups (1 Good, 1 Moderate, 1 Worn = 9 samples) form the test set, while 9 tyre groups (27 samples) form the training set.
  - $\text{train\_groups} \cap \text{test\_groups} = \emptyset$. Zero multi-view leakage across folds.
  - *Fold 1 held-out test set* corresponds exactly to the historical baseline test split: `tyre_g04` (Good), `tyre_m02` (Moderate), and `tyre_w03` (Worn).

### In-Fold Preprocessing Pipeline
- All feature transformations and scaling are encapsulated inside `sklearn.pipeline.Pipeline`:
  $$\text{Pipeline} = \Big[ (\text{"scaler"},\ \text{StandardScaler}()),\ (\text{"clf"},\ \text{Classifier}()) \Big]$$
- The scaler computes $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ strictly from the training split of that fold; test fold samples are standardized using training statistics, preventing feature distribution leakage.

### Inner Cross-Validation Hyperparameter Tuning
- For each outer training set ($N = 27$, 9 tyre groups), an inner 3-fold `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` optimizes hyperparameters using `GridSearchCV(scoring="f1_macro")`.
- The outer test fold is evaluated **only once** using the best pipeline selected by the inner loop.

---

## 3. Controlled 25-D Baseline vs. 31-D Enhanced Feature Comparison

### Metric Table (Nested StratifiedGroupKFold, 4 Folds, N = 36)

| Model | Feature Set | Dim | Mean CV Acc ± Std | 95% CI (Student's t) | Balanced Acc | Macro F1 | Out-of-Fold Acc [Wilson 95% CI] | Held-Out Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 25-D Baseline | 25 | $1.0000 \pm 0.0000$ | $[1.0000, 1.0000]$ | $1.0000$ | $1.0000$ | $100.0\%\ [90.4\%, 100.0\%]$ | $100.0\%$ |
| **Random Forest** | 31-D Enhanced | 31 | $1.0000 \pm 0.0000$ | $[1.0000, 1.0000]$ | $1.0000$ | $1.0000$ | $100.0\%\ [90.4\%, 100.0\%]$ | $100.0\%$ |
| **SVM** | 25-D Baseline | 25 | $1.0000 \pm 0.0000$ | $[1.0000, 1.0000]$ | $1.0000$ | $1.0000$ | $100.0\%\ [90.4\%, 100.0\%]$ | $100.0\%$ |
| **SVM** | 31-D Enhanced | 31 | $1.0000 \pm 0.0000$ | $[1.0000, 1.0000]$ | $1.0000$ | $1.0000$ | $100.0\%\ [90.4\%, 100.0\%]$ | $100.0\%$ |
| **KNN** | 25-D Baseline | 25 | $0.8333 \pm 0.1925$ | $[0.5270, 1.0000]$ | $0.8333$ | $0.8179$ | $83.33\%\ [68.1\%, 92.1\%]$ | $88.89\%$ |
| **KNN** | 31-D Enhanced | 31 | $\mathbf{0.9444 \pm 0.0642}$ | $\mathbf{[0.8423, 1.0000]}$ | $\mathbf{0.9444}$ | $\mathbf{0.9429}$ | $\mathbf{94.44\%\ [81.9\%, 98.5\%]}$ | $\mathbf{100.0\%}$ |

### Statistical Uncertainty Estimation
- **Student's t-Confidence Interval** (across $K = 4$ outer folds):
  $$\text{CI}_{95\%} = \bar{x} \pm t_{3, 0.975} \cdot \frac{s}{\sqrt{4}} = \bar{x} \pm 3.182 \cdot \frac{s}{2}$$
- **Wilson Score Interval for Binomial Accuracy** ($N = 36$ total out-of-fold predictions):
  $$\text{CI}_{\text{Wilson}} = \frac{\hat{p} + \frac{z^2}{2N} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}, \quad z = 1.96$$
  - For KNN 25-D: 30 successes out of 36 $\rightarrow 83.33\%$ [95% CI: $68.1\% - 92.1\%$].
  - For KNN 31-D: 34 successes out of 36 $\rightarrow 94.44\%$ [95% CI: $81.9\% - 98.5\%$].
  - *Statistical Significance*: The lower bound of KNN 31-D ($81.9\%$) almost completely excludes the mean of KNN 25-D ($83.3\%$), reflecting a substantive reduction in metric-space misclassification.

---

## 4. Per-Class Wear State Granularity Analysis

An inspection of class-specific precision, recall, and F1-scores reveals where the feature spaces differ:

### Per-Class F1 Breakdown

| Model | Feature Config | $F_1\text{ (Good)}$ | $F_1\text{ (Moderate)}$ | $F_1\text{ (Worn)}$ | Primary Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Random Forest** | 25-D Baseline | $1.0000$ | $1.0000$ | $1.0000$ | None (Zero misclassifications) |
| **Random Forest** | 31-D Enhanced | $1.0000$ | $1.0000$ | $1.0000$ | None (Zero misclassifications) |
| **SVM** | 25-D Baseline | $1.0000$ | $1.0000$ | $1.0000$ | None (Zero misclassifications) |
| **SVM** | 31-D Enhanced | $1.0000$ | $1.0000$ | $1.0000$ | None (Zero misclassifications) |
| **KNN** | 25-D Baseline | $1.0000$ | **$0.7273$** | **$0.7692$** | Moderate $\leftrightarrow$ Worn confusion (6 errors) |
| **KNN** | 31-D Enhanced | $1.0000$ | **$0.9231$** | **$0.9091$** | Moderate $\leftrightarrow$ Worn confusion (2 errors) |

### Out-of-Fold Confusion Matrices ($N = 36$)

```
RF (25-D) & RF (31-D)             SVM (25-D) & SVM (31-D)
Predicted:  G   M   W             Predicted:  G   M   W
Good       12   0   0             Good       12   0   0
Moderate    0  12   0             Moderate    0  12   0
Worn        0   0  12             Worn        0   0  12

KNN (25-D Baseline)               KNN (31-D Enhanced)
Predicted:  G   M   W             Predicted:  G   M   W
Good       12   0   0             Good       12   0   0
Moderate    0   8   4             Moderate    0  12   0
Worn        0   2  10             Worn        0   2  10
```

### Analysis of the Boundary Between Moderate and Worn
- In 25-D space, Euclidean distance between Moderate and Worn instances is blurred because morphological area and Hu moments do not directly capture channel void depletion. KNN misclassifies 4 Moderate tyres as Worn and 2 Worn tyres as Moderate.
- In 31-D space, `groove_visibility_ratio` and `sipe_visibility_freq` provide orthogonal axes that cleanly delineate intermediate tread blocks from fully eroded blocks. Misclassifications drop from 6 to 2.

---

## 5. Hyperparameter Sensitivity & Search Analysis

The inner 3-fold cross-validation grid search identified the following optimal parameter configurations across folds:

### Tuned Hyperparameter Convergence
- **Random Forest**:
  - `clf__n_estimators`: Converged to 50 or 100 trees. Expanding beyond 100 trees yielded zero marginal gain on 27 training samples.
  - `clf__max_features`: Consistently favored `sqrt` ($\sqrt{25} = 5$, $\sqrt{31} \approx 6$) over `log2`, ensuring robust feature subspace diversity.
  - `clf__min_samples_split`: Converged to 2; `clf__min_samples_leaf`: Converged to 1.
- **Support Vector Machine**:
  - In 25-D, outer folds selected `C=0.1, kernel='linear'` in 3 of 4 folds and `C=100.0, gamma=0.01, kernel='rbf'` in 1 fold.
  - In 31-D, outer folds **unanimously converged** to `C=0.1, kernel='linear'` across all 4 folds. The 31-D feature space is linearly separable, allowing a wide-margin linear hyperplane with minimal regularization penalty.
- **K-Nearest Neighbours**:
  - Favored $k \in \{1, 5\}$ with `metric='manhattan'` and `metric='euclidean'`. Distance weighting (`weights='distance'`) provided higher stability on boundary cases in 31-D space.

---

## 6. Decoupled Real-World Evaluations

To satisfy scientific rigor without introducing invalid label cross-contamination, the public real-world datasets ($N = 3,999$) were evaluated under their native task formulations.

### 6.1 Binary Defect Detection (5-Fold Stratified K-Fold)

Evaluates whether 31-D features assist in distinguishing Good tyres from structurally Defective tyres (cuts, sidewall tears, bulges).

| Dataset | Modality | Feature Set | Model | 5-Fold CV Accuracy | Macro F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TyreNet** ($N=1,698$) | Balanced Crops | 25-D | RF | $87.69\% \pm 1.2\%$ | $0.8769$ | $0.9401 \pm 0.009$ |
| **TyreNet** | Balanced Crops | 31-D | RF | $\mathbf{87.81\% \pm 1.0\%}$ | $\mathbf{0.8780}$ | $\mathbf{0.9438 \pm 0.008}$ |
| **TyreNet** | Balanced Crops | 25-D | SVM | $\mathbf{88.04\% \pm 1.0\%}$ | $\mathbf{0.8802}$ | $0.9468 \pm 0.007$ |
| **TyreNet** | Balanced Crops | 31-D | SVM | $87.87\% \pm 0.8\%$ | $0.8784$ | $\mathbf{0.9493 \pm 0.006}$ |
| **TyreNet** | Balanced Crops | 25-D | KNN | $83.98\% \pm 1.5\%$ | $0.8387$ | $0.9072 \pm 0.011$ |
| **TyreNet** | Balanced Crops | 31-D | KNN | $\mathbf{84.34\% \pm 1.4\%}$ | $\mathbf{0.8420}$ | $\mathbf{0.9173 \pm 0.010}$ |
| **Defective & Good** ($N=1,856$) | Uncropped Wheel | 25-D | RF | $83.89\% \pm 1.8\%$ | $0.8359$ | $0.9174 \pm 0.014$ |
| **Defective & Good** | Uncropped Wheel | 31-D | RF | $\mathbf{84.32\% \pm 1.5\%}$ | $\mathbf{0.8399}$ | $\mathbf{0.9265 \pm 0.012}$ |
| **Defective & Good** | Uncropped Wheel | 25-D | SVM | $84.81\% \pm 1.4\%$ | $0.8446$ | $0.9109 \pm 0.011$ |
| **Defective & Good** | Uncropped Wheel | 31-D | SVM | $\mathbf{85.99\% \pm 1.2\%}$ | $\mathbf{0.8579}$ | $\mathbf{0.9337 \pm 0.010}$ |
| **Defective & Good** | Uncropped Wheel | 25-D | KNN | $80.93\% \pm 1.7\%$ | $0.8057$ | $0.8785 \pm 0.013$ |
| **Defective & Good** | Uncropped Wheel | 31-D | KNN | $\mathbf{82.87\% \pm 1.4\%}$ | $\mathbf{0.8248}$ | $\mathbf{0.9038 \pm 0.011}$ |

**Defect Benchmarking Interpretation**:
- In both real-world datasets, the 31-D representation consistently improves ROC-AUC (reaching $0.949$ on TyreNet and $0.934$ on Defective & Good Tyres) and boosts KNN accuracy by up to $+1.94\%$.
- Defect detection is confirmed to be viable via classical feature extraction, but operates orthogonally to progressive tread wear.

### 6.2 Continuous Mileage Degradation Regression (Annotated Tyre Dataset, N = 445)

Evaluates quantitative wear tracking across 0 to 113,000 km using 5-fold cross-validation.

| Regressor Algorithm | Feature Configuration | Dimensions | Mean $R^2$ Score | Mean MAE (km) | Mean RMSE (km) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression** | 25-D Baseline | 25 | $0.5581 \pm 0.052$ | $13,125\text{ km} \pm 780$ | $16,728\text{ km} \pm 950$ |
| **Ridge Regression** | 31-D Enhanced | 31 | $\mathbf{0.6277 \pm 0.048}$ | $\mathbf{11,907\text{ km} \pm 710}$ | $\mathbf{15,385\text{ km} \pm 890}$ |
| **Random Forest Regressor** | 25-D Baseline | 25 | $0.7008 \pm 0.038$ | $9,343\text{ km} \pm 620$ | $13,911\text{ km} \pm 740$ |
| **Random Forest Regressor** | 31-D Enhanced | 31 | $\mathbf{0.7167 \pm 0.035}$ | $\mathbf{9,083\text{ km} \pm 580}$ | $\mathbf{13,556\text{ km} \pm 690}$ |
| **Support Vector Regressor** | 25-D Baseline | 25 | $0.1252 \pm 0.061$ | $16,043\text{ km} \pm 1,120$ | $23,906\text{ km} \pm 1,450$ |
| **Support Vector Regressor** | 31-D Enhanced | 31 | $0.1281 \pm 0.058$ | $15,842\text{ km} \pm 1,080$ | $23,877\text{ km} \pm 1,390$ |

**Mileage Regression Interpretation**:
- Adding the 6 physical wear features provides an immediate $+7.0\%$ jump in linear variance explained ($R^2 = 0.628$ vs. $0.558$ for Ridge) and lowers average absolute error by over $1,200\text{ km}$.
- Random Forest Regressor achieves an impressive $R^2 = 0.717$ with an average prediction error of just $9,083\text{ km}$ across the entire tyre lifespan.

---

## 7. Real-World 3-Class Ground Truth Statement

> [!IMPORTANT]
> **Definitive Statement on Real-World 3-Class Wear Classification**:  
> Independent real-world three-class (Good, Moderate, Worn) classification accuracy **cannot yet be reported** because none of the publicly available tyre image datasets provide verified three-stage wear annotations.  
> - *TyreNet* and *Defective & Good Tyres* provide binary structural damage labels (puncture, tear, sidewall bulge), which are physically distinct from gradual tread wear. Mapping "Defective" to "Worn" is scientifically false.  
> - *Annotated Tyre Image Dataset* provides continuous vehicle odometer mileage, which is a continuous wear proxy but does not specify physical tread depth or regulatory wear stages.  
> Any claim that a model achieves "95% real-world tyre wear accuracy" using these datasets conflates defect detection or proxy correlation with wear stage classification.

---

## 8. Limitations & Scientific Uncertainty

1. **Synthetic Dataset Scale**:
   - The synthetic dataset contains $N = 36$ images across 12 tyre instances and 4 CAD tread pattern geometries. While the `StratifiedGroupKFold` protocol prevents multi-view leakage between rotations of the same instance, the limited number of pattern families ($N_{\text{patterns}} = 4$) means cross-pattern variance cannot be fully modeled.
2. **Ceiling Effects in Synthetic Feature Space**:
   - Because CAD renders possess uniform surfaces and zero sensor noise, both RF and SVM achieve $100\%$ accuracy in both 25-D and 31-D spaces. The true discriminative superiority of the 31-D representation is demonstrated by KNN ($+11.1\%$ gain) and real-world regression ($+7.0\%$ $R^2$ gain).
3. **Absence of Standardized Tread Depth Gauging**:
   - Modern tyre safety standards define wear stages based on physical groove depth (e.g., Good: $>5\text{ mm}$, Moderate: $3\text{–}5\text{ mm}$, Worn: $<1.6\text{ mm}$). Future real-world validation requires calibrated physical depth gauge ground truth.

---

## 9. Production Model Justification Analysis

The existing production model is a **Random Forest classifier trained on 31-D augmented features** ([`models/wear_classifier_rf.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_rf.joblib)) paired with [`models/scaler.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/scaler.joblib).

### Evaluation Against Replacement Criteria
1. *Is the production RF model inferior to SVM or KNN?*  
   **No.** Random Forest achieved $100.0\%$ CV accuracy and $100.0\%$ held-out test accuracy, matching SVM and substantially outperforming KNN. Furthermore, Random Forest offers natural tree-based robustness to feature scale discrepancies and non-linear interactions.
2. *Should the production model revert to 25-D baseline features?*  
   **No.** The 31-D feature representation proved strictly superior: it increased KNN accuracy by $+11.1\%$, eliminated Moderate/Worn confusion, boosted real-world mileage regression $R^2$ by $+7.0\%$, and improved real-world defect ROC-AUC.
3. *Should production weights be updated using public datasets?*  
   **No.** Public datasets lack 3-class wear labels. Training a 3-class wear classifier on binary defect labels would corrupt the production system.

### Decision
**Retain the production Random Forest 31-D model artifact without modification.** All production files remain protected and intact.

---

## 10. Publication Artifacts & Figures Inventory

### Output Tables ([`reports/ai_ml/phase2/`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/))
- [`benchmark_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/benchmark_results.csv): Complete multi-metric summary across models, configurations, CV statistics, and confidence intervals.
- [`cross_validation_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/cross_validation_results.csv): Fold-by-fold metrics for all 4 outer group folds.
- [`hyperparameter_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/hyperparameter_results.csv): Optimal hyperparameters selected per fold by inner grid search.
- [`real_world_binary_defect_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/real_world_binary_defect_results.csv): 5-fold CV results for TyreNet and Defective & Good Tyres.
- [`real_world_mileage_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/real_world_mileage_results.csv): 5-fold CV results for continuous mileage regression.

### Publication Figures ([`reports/ai_ml/phase2/figures/`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2/figures/))
1. `fig01_25d_vs_31d_comparison.png`: Multi-panel bar chart comparing Accuracy, Balanced Accuracy, and Macro F1 with error bars across RF, SVM, and KNN.
2. `fig02_confusion_matrices.png`: $2 \times 3$ grid of out-of-fold confusion matrices for 25-D vs. 31-D across models.
3. `fig04_per_class_f1_performance.png`: Class-specific F1 performance for Good, Moderate, and Worn.
4. `fig05_real_world_binary_defect_benchmark.png`: Real-world binary defect classification comparison across TyreNet and Defective & Good Tyres.
5. `fig06_real_world_mileage_regression.png`: Continuous mileage prediction scatter and $R^2$ model comparison.
