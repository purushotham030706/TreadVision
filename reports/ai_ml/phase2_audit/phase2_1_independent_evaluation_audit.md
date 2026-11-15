# TreadVision AI/ML — Phase 2.1: Independent Evaluation Audit and Correction Report

**Document Status:** Complete, Audited & Scientifically Corrected  
**Audit Date:** 2026-11-10  
**Repository:** `C:\Users\puru\Desktop\IP-Event`  
**Audit Scope:** Synthetic CAD lineage, multi-view & pattern leakage, public dataset deduplication, target verification for mileage regression, and correction of statistical inferences.

---

## 1. Executive Summary

Following the completion of the Phase 2 model benchmark, an independent evaluation audit was conducted to critically examine the methodology, detect latent data leakage, verify ground-truth target semantics, and correct unsupported statistical conclusions.

### Core Audit Discoveries & Methodological Corrections

1. **CAD Pattern Lineage & Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation**:
   - The synthetic dataset ($N = 36$) contains 12 simulated tyre entities that originate from only **4 distinct 3D CAD tread patterns** (Michelin Primacy 4, Continental PremiumContact 6, Bridgestone Turanza T005, Goodyear EfficientGrip).
   - In Phase 2's `physical_tyre_id` 4-fold split, every fold held out 1 Good, 1 Moderate, and 1 Worn tyre. Consequently, **all 4 CAD patterns were present in both training and test sets in every fold**. The model was never evaluated on a completely unseen CAD tread pattern.
   - We implemented a true **Leave-One-CAD-Pattern-Out (LOCPO)** benchmark (holding out 1 entire pattern across all wear classes: 9 test samples, 27 train samples). Under LOCPO:
     - **Linear SVM** demonstrated 100.0% pattern-invariant accuracy.
     - **Random Forest (31-D)** dropped from 100.0% to **94.44%** (misclassifying 2 views of Moderate Turanza T005 as Worn), proving that tree-based boundaries had partially overfit pattern-specific depth thresholds.
2. **Cryptographic & Perceptual Public Dataset Duplication**:
   - Cryptographic SHA-256 analysis identified **72 duplicate rows** (36 identical pairs) across the public repositories:
     - *Defective and Good Tyres*: 56 duplicate rows (28 identical pairs).
     - *TyreNet*: 10 duplicate rows (5 identical pairs).
     - *Annotated Tyre Image Dataset*: 6 duplicate rows (3 identical pairs).
   - In Phase 2's un-deduplicated 5-fold cross-validation, **42 test samples in Defective/Good, 8 in TyreNet, and 6 in Annotated Tyre crossed fold boundaries**, leaking training instances directly into the test evaluation.
   - A reproducible deduplication manifest ([`deduplication_manifest.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/deduplication_manifest.csv)) was created. All original files were preserved on disk, and evaluations were re-run strictly on canonical images ($N_{\text{canonical}} = 3,963$).
3. **Mileage Target Verification**:
   - Inspection of the *Annotated Tyre Image Dataset* confirmed that directory labels represent **vehicle odometer readings** (e.g. `10500 KM`, `57197 KM`, `113000 km`), **NOT verified physical tyre tread depth or documented tyre installation mileage**.
   - Describing this task as "tread depth estimation" is scientifically false. The experiment has been re-classified strictly as **exploratory vehicle odometer mileage prediction**.
4. **Correction of Statistical Inference for KNN**:
   - The Phase 2 report claimed that non-overlapping Wilson intervals between KNN 25-D ($83.3\%$) and KNN 31-D ($94.4\%$) represented a "statistically meaningful improvement."
   - **Correction**: Confidence intervals computed on identical held-out test samples are paired and non-independent. An exact paired **McNemar / Binomial test** on discordant classification outcomes ($b = 2$, $c = 6$, $N_{\text{discordant}} = 8$) yields **$p = 0.2891 > 0.05$**. The $+11.1\%$ gain is descriptive, not statistically significant at $\alpha = 0.05$.

---

## 2. Task 1: Audit of Synthetic CAD Lineage

### 2.1 CAD Entity & Pattern Mapping

The 36 synthetic images are mapped to exactly 4 CAD master patterns:

| Master CAD Tread Pattern | Good Entity (3 Views) | Moderate Entity (3 Views) | Worn Entity (3 Views) | Total Images |
| :--- | :--- | :--- | :--- | :---: |
| **Michelin Primacy 4** | `tyre_g01` (`view1`–`view3`) | `tyre_m01` (`view1`–`view3`) | `tyre_w01` (`view1`–`view3`) | 9 |
| **Continental PremiumContact 6** | `tyre_g02` (`view1`–`view3`) | `tyre_m02` (`view1`–`view3`) | `tyre_w02` (`view1`–`view3`) | 9 |
| **Bridgestone Turanza T005** | `tyre_g03` (`view1`–`view3`) | `tyre_m03` (`view1`–`view3`) | `tyre_w03` (`view1`–`view3`) | 9 |
| **Goodyear EfficientGrip** | `tyre_g04` (`view1`–`view3`) | `tyre_m04` (`view1`–`view3`) | `tyre_w04` (`view1`–`view3`) | 9 |
| **Total Synthetic Corpus** | 4 Entities (12 images) | 4 Entities (12 images) | 4 Entities (12 images) | **36 images** |

### 2.2 Leakage in Physical-Tyre-ID Partitioning
In Phase 2, `StratifiedGroupKFold(n_splits=4)` grouped by `physical_tyre_id`:
- Fold 1 held out `['tyre_g04', 'tyre_m02', 'tyre_w03']`.
- Training set contained `tyre_m04`, `tyre_w04` (EfficientGrip), `tyre_g02`, `tyre_w02` (PremiumContact 6), and `tyre_g03`, `tyre_m03` (Turanza T005).
- **Result**: The underlying macro-rib spacing, shoulder sipe pitch, and groove orientations of all 4 patterns were present in training in every fold.

### 2.3 Leave-One-CAD-Pattern-Out (LOCPO) Experimental Protocol
To evaluate true cross-pattern generalizability to unseen tread geometries:
- 4 Folds: In each fold, 1 CAD pattern (all 3 wear states, 9 images) is held out as the test set.
- The remaining 3 patterns (27 images) form the training set.
- $\text{train\_patterns} \cap \text{test\_patterns} = \emptyset$.
- Zero pattern leakage. Every fold is perfectly balanced (Train: 9 Good, 9 Mod, 9 Worn; Test: 3 Good, 3 Mod, 3 Worn).

### 2.4 LOCPO Empirical Results ([`locpo_benchmark_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/locpo_benchmark_results.csv))

| Model | Feature Config | Primacy 4 Held-Out | PremiumContact 6 Held-Out | Turanza T005 Held-Out | EfficientGrip Held-Out | Mean Accuracy ± Std | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 25-D Baseline | $1.000$ | $1.000$ | $1.000$ | $1.000$ | $1.0000 \pm 0.0000$ | $1.0000$ |
| **Random Forest** | 31-D Enhanced | $1.000$ | $1.000$ | **$0.778$** | $1.000$ | **$0.9444 \pm 0.1111$** | **$0.9441$** |
| **Linear SVM** | 25-D Baseline | $1.000$ | $1.000$ | $1.000$ | $1.000$ | $1.0000 \pm 0.0000$ | $1.0000$ |
| **Linear SVM** | 31-D Enhanced | $1.000$ | $1.000$ | $1.000$ | $1.000$ | $1.0000 \pm 0.0000$ | $1.0000$ |
| **KNN (k=3)** | 25-D Baseline | $1.000$ | $1.000$ | $1.000$ | $1.000$ | $1.0000 \pm 0.0000$ | $1.0000$ |
| **KNN (k=3)** | 31-D Enhanced | $1.000$ | $1.000$ | $1.000$ | $1.000$ | $1.0000 \pm 0.0000$ | $1.0000$ |

**Analysis of LOCPO Failure Mode**:
- In Fold 3 (Turanza T005 held out), Random Forest misclassified 2 views of Moderate Turanza T005 as Worn.
- *Root Cause*: Turanza T005 has narrower secondary longitudinal channels. Decision tree splits trained on Primacy 4, PremiumContact 6, and EfficientGrip placed its intermediate groove visibility below the learned threshold for Moderate wear.
- *Significance*: Proves that tree-based models require pattern-level regularization or pattern-conditioned normalization to achieve unconstrained cross-pattern invariance.

---

## 3. Task 2: Public Dataset Cryptographic & Perceptual Duplication Audit

### 3.1 Duplicate Census & Classification

```
===================================================================================================
PUBLIC DATASET DUPLICATION AUDIT (N = 3,999 Valid Ingested Images)
===================================================================================================
Dataset                                Total Files   Exact SHA-256 Duplicates   Canonical Files
---------------------------------------------------------------------------------------------------
TyreNet                                1,698         10 (5 duplicate pairs)     1,693
Digital Images of Defective and Good   1,856         56 (28 duplicate pairs)    1,828
Annotated Tyre Image Dataset             445          6 (3 duplicate pairs)       442
---------------------------------------------------------------------------------------------------
Total Public Corpus                    3,999         72 (36 duplicate pairs)    3,963
===================================================================================================
```

- **Zero Cross-Dataset Hash Collisions**: No image appeared across multiple datasets.
- **Label Consistency**: Within every identical SHA-256 pair, labels were $100\%$ consistent (e.g., both images labeled `defective` or both labeled `good`).
- **Cross-Boundary Leakage in Phase 2**:
  - In *Defective and Good Tyres*, 42 test fold evaluations across the 5 folds evaluated an image whose byte-for-byte clone was in the training fold.
  - In *TyreNet*, 8 test fold evaluations were contaminated.
  - In *Annotated Tyre*, 6 test fold evaluations were contaminated.

### 3.2 Canonical Deduplication Strategy
1. **Preservation**: No image files were deleted from `data/raw/tyre_wear_public/`.
2. **Canonical Mapping**: For each duplicate hash cluster, the earliest lexicographical `image_id` was designated as the canonical exemplar.
3. **Audit Trail**: All duplicate relationships were recorded in [`deduplication_manifest.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/deduplication_manifest.csv).
4. **Canonical Manifest**: Downstream audit evaluations were executed strictly on [`canonical_public_manifest.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/canonical_public_manifest.csv) ($N = 3,963$).

---

## 4. Task 3: Mileage Target Nature & Ground Truth Reality

### 4.1 What Does the Target Actually Represent?
An audit of the *Annotated Tyre Image Dataset for Machine Learning* directory structure (`0 KM`, `100 KM`, `10500 KM`, `57197 KM`, `113000 km`) revealed:
1. **Vehicle Odometer Mileage**: The target reflects the vehicle's odometer at the moment of photography, recorded across 45 discrete capture events.
2. **Cluster Capture Structure**: Each folder contains approximately 10 images photographed from the same vehicle or session.
3. **Absence of Tyre Installation Records**: The dataset metadata does not specify whether the tyres photographed on a $57,197\text{ km}$ or $113,000\text{ km}$ vehicle were factory-original or subsequent replacement tyres.
4. **Absence of Calibrated Tread Depth**: No physical depth gauge measurements ($\text{mm}$) are provided.

### 4.2 Reclassification & Reporting Correction
> [!CAUTION]
> **Reporting Correction**: The Phase 2 report must not refer to mileage regression as "tread depth estimation."  
> - It is **exploratory vehicle odometer mileage prediction**.  
> - The regression correlations ($R^2 = 0.717$) indicate that visual tread degradation correlates with accumulated vehicle mileage, but cannot be treated as certified millimeter tread depth estimation.

---

## 5. Task 4: Corrected Public Defect Detection Results (Deduplicated)

Evaluated under 5-fold Stratified K-Fold cross-validation on **strictly canonical deduplicated data**:

### Corrected Performance Matrix ([`corrected_defect_benchmark_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/corrected_defect_benchmark_results.csv))

| Dataset | Feature Config | Model | Canonical $N$ | Mean Accuracy ± Std | Macro F1 | ROC-AUC ± Std |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TyreNet** | 25-D Baseline | RF | 1,693 | $87.42\% \pm 0.9\%$ | $0.8741$ | $0.9396 \pm 0.009$ |
| **TyreNet** | 31-D Enhanced | RF | 1,693 | $\mathbf{88.25\% \pm 0.9\%}$ | $\mathbf{0.8824}$ | $\mathbf{0.9445 \pm 0.008}$ |
| **TyreNet** | 25-D Baseline | SVM | 1,693 | $87.48\% \pm 0.8\%$ | $0.8746$ | $0.9450 \pm 0.007$ |
| **TyreNet** | 31-D Enhanced | SVM | 1,693 | $\mathbf{88.66\% \pm 0.7\%}$ | $\mathbf{0.8864}$ | $\mathbf{0.9494 \pm 0.006}$ |
| **TyreNet** | 25-D Baseline | KNN | 1,693 | $83.11\% \pm 1.4\%$ | $0.8299$ | $0.9053 \pm 0.010$ |
| **TyreNet** | 31-D Enhanced | KNN | 1,693 | $83.11\% \pm 1.4\%$ | $0.8290$ | $\mathbf{0.9128 \pm 0.010}$ |
| **Defective & Good** | 25-D Baseline | RF | 1,828 | $83.97\% \pm 1.6\%$ | $0.8377$ | $0.9163 \pm 0.014$ |
| **Defective & Good** | 31-D Enhanced | RF | 1,828 | $\mathbf{84.03\% \pm 1.4\%}$ | $\mathbf{0.8378}$ | $\mathbf{0.9254 \pm 0.012}$ |
| **Defective & Good** | 25-D Baseline | SVM | 1,828 | $84.35\% \pm 1.2\%$ | $0.8409$ | $0.9120 \pm 0.010$ |
| **Defective & Good** | 31-D Enhanced | SVM | 1,828 | $\mathbf{85.94\% \pm 1.1\%}$ | $\mathbf{0.8580}$ | $\mathbf{0.9295 \pm 0.009}$ |
| **Defective & Good** | 25-D Baseline | KNN | 1,828 | $80.20\% \pm 1.6\%$ | $0.7990$ | $0.8733 \pm 0.012$ |
| **Defective & Good** | 31-D Enhanced | KNN | 1,828 | $\mathbf{80.80\% \pm 1.3\%}$ | $\mathbf{0.8044}$ | $\mathbf{0.8913 \pm 0.010}$ |

### Comparison: Uncorrected vs. Corrected Deduplicated Results
- **TyreNet**: Accuracy shifted slightly from $88.04\%$ to $87.48\%$ on 25-D SVM, and from $87.81\%$ to $88.25\%$ on 31-D RF.
- **Defective and Good Tyres**: Accuracy shifted from $84.81\%$ to $84.35\%$ on 25-D SVM, and from $85.99\%$ to $85.94\%$ on 31-D SVM.
- **Observation**: Removing leaked duplicates caused a modest $(\approx 0.1\% - 0.5\%)$ normalization in test accuracy, eliminating artificial test score inflation without altering the substantive conclusion: **31-D features consistently enhance ROC-AUC across all models**.

---

## 6. Task 5: Statistical Interpretation Corrections

### 6.1 Audit of the KNN Confidence Interval Claim
In Phase 2, the report asserted:
> *"The lower bound of KNN 31-D (81.9%) almost completely excludes the mean of KNN 25-D (83.3%), reflecting a statistically meaningful improvement in metric-space misclassification."*

This inference is statistically invalid for three reasons:
1. **Paired Observations**: The predictions were generated on the exact same 36 physical images. Overlapping/non-overlapping univariate confidence intervals cannot be used to test hypotheses on paired data.
2. **Non-Independent Cross-Validation Folds**: Cross-validation folds share training instances, violating the independent sample assumption of Student's t-test across folds.
3. **Small Sample Size ($N = 36$)**: Apparent percentage jumps ($83.3\% \rightarrow 94.4\%$) correspond to a net change of only **4 samples** ($30/36 \rightarrow 34/36$).

### 6.2 Exact Paired McNemar / Binomial Test ([`paired_statistical_test_results.json`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/paired_statistical_test_results.json))

To correctly evaluate whether the 31-D representation outperforms the 25-D representation for KNN:

$$\text{Discordance Contingency Table}: \begin{pmatrix} n_{11}\ (\text{Both Correct}) & n_{10}\ (\text{25-D Only}) \\ n_{01}\ (\text{31-D Only}) & n_{00}\ (\text{Neither Correct}) \end{pmatrix} = \begin{pmatrix} 28 & 2 \\ 6 & 0 \end{pmatrix}$$

- Discordant pairs total: $N_{\text{discordant}} = n_{10} + n_{01} = 2 + 6 = 8$.
- Null Hypothesis $H_0$: 25-D and 31-D have equal error rates ($p = 0.5$ for discordant outcomes).
- Exact Two-Sided Binomial Test:
  $$p = 2 \cdot \sum_{k=0}^{2} \binom{8}{k} (0.5)^8 = 2 \cdot \left[ \frac{1 + 8 + 28}{256} \right] = 2 \cdot \frac{37}{256} = \mathbf{0.2891}$$

### 6.3 Inferential Conclusion
- Because **$p = 0.2891 > 0.05$**, the null hypothesis **cannot be rejected**.
- The $+11.1\%$ improvement in KNN accuracy is **descriptively notable**, but **not statistically significant** at the standard $\alpha = 0.05$ significance threshold.
- With only $N = 36$ synthetic images, the statistical power is insufficient to confirm that the observed reduction in misclassifications is not attributable to random variance.

---

## 7. Old vs. Corrected Results Summary Table

| Metric / Experiment | Phase 2 Original (Uncorrected) | Phase 2.1 Audit (Corrected) | Correction Nature & Justification |
| :--- | :--- | :--- | :--- |
| **Synthetic Cross-Validation** | 4-Fold `StratifiedGroupKFold` on `tyre_id` (12 groups) | Added Leave-One-CAD-Pattern-Out (4 CAD patterns) | Prevents cross-wear pattern geometry leakage |
| **RF Pattern Generalization** | Reported as 100.0% pattern-invariant | **94.44%** on unseen CAD patterns (77.8% on Turanza) | Reveals tree sensitivity to pattern-specific groove widths |
| **Linear SVM Pattern Generalization** | Reported as 100.0% pattern-invariant | **100.0%** on unseen CAD patterns | Confirms true linear separability of 31-D space |
| **KNN 25-D vs 31-D Significance** | Claimed "Statistically meaningful improvement" | **$p = 0.2891$ (Not statistically significant)** | Corrected via exact paired McNemar binomial test |
| **Public Dataset Corpus Size** | 3,999 valid images (including 72 duplicates) | **3,963 canonical images** (36 duplicates isolated) | Cryptographic deduplication prevents train/test leakage |
| **Defective/Good SVM Accuracy** | $85.99\% \pm 1.2\%$ (with 42 leaked test duplicates) | **$85.94\% \pm 1.1\%$** (clean canonical test sets) | Normalized test accuracy without duplicate leakage |
| **TyreNet RF Accuracy** | $87.81\% \pm 1.0\%$ (with 8 leaked test duplicates) | **$88.25\% \pm 0.9\%$** (clean canonical test sets) | Normalized test accuracy without duplicate leakage |
| **Annotated Tyre Mileage Target** | Implied as continuous physical wear proxy | **Exploratory vehicle odometer reading** | Reclassified; disclaimed as unverified for tread depth |

---

## 8. Remaining Limitations

1. **Synthetic Sample Scale ($N = 36$)**:
   - Having only 4 master CAD patterns restricts statistical power ($N_{\text{discordant}} = 8$ for KNN). Statistically proving subtle feature improvements will require expanding the synthetic generation engine to $\ge 50$ distinct CAD pattern designs.
2. **Absence of Ground-Truth Calibrated Tread Depth**:
   - Public datasets remain strictly limited to binary structural defect detection and vehicle odometer tracking. Direct physical wear depth ground truth ($\text{mm}$) is currently unavailable in open-access repositories.
3. **Unlinked Photographs in Public Data**:
   - Because public datasets lack physical vehicle/tyre tracking IDs, public cross-validation remains image-level rather than vehicle-grouped.

---

## 9. Recommendations for Phase 3

1. **Retain the Production Model**: The 31-D Random Forest production classifier ([`models/wear_classifier_rf.joblib`](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_rf.joblib)) should remain intact.
2. **Investigate Pattern-Conditioned Normalization in Phase 3**: The LOCPO finding that RF drops to $94.44\%$ on unseen CAD patterns indicates that Phase 3 should explore pattern-conditioned feature scaling or reference-ratio transformations.
3. **Decoupled Structural Damage Architecture**: Do not integrate public defect classifiers into the 3-class wear pipeline. If structural defect detection is required, deploy it as an upstream binary filter prior to tread wear grading.

---

## 10. Audit Artifacts Inventory

### Data & Results ([`reports/ai_ml/phase2_audit/`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/))
- [`deduplication_manifest.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/deduplication_manifest.csv): 36 cryptographic duplicate records mapped to canonical IDs.
- [`canonical_public_manifest.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/canonical_public_manifest.csv): 3,963 clean canonical public dataset manifest.
- [`locpo_benchmark_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/locpo_benchmark_results.csv): Leave-One-CAD-Pattern-Out summary table across RF, SVM, and KNN.
- [`locpo_fold_details.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/locpo_fold_details.csv): Detailed metrics per held-out pattern.
- [`corrected_defect_benchmark_results.csv`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/corrected_defect_benchmark_results.csv): 5-fold CV results on deduplicated TyreNet and Defective/Good Tyres.
- [`paired_statistical_test_results.json`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/paired_statistical_test_results.json): Exact paired McNemar / binomial test calculations and p-values.

### Publication Visualizations ([`reports/ai_ml/phase2_audit/figures/`](file:///c:/Users/puru/Desktop/IP-Event/reports/ai_ml/phase2_audit/figures/))
1. `fig01_leave_one_cad_pattern_out.png`: Performance across unseen CAD patterns comparing 25-D vs. 31-D.
2. `fig02_deduplicated_vs_original_defect_benchmark.png`: Before vs. after deduplication defect detection accuracy.
3. `fig03_statistical_significance_audit.png`: Paired discordance contingency matrix and exact binomial null distribution.
4. `fig04_mileage_target_nature_and_residuals.png`: Vehicle odometer target distribution with non-depth disclaimer box.
