# TreadVision — Pre-Submission Audit, Technical Reconciliation & Authorship Summary

**Document**: `FINAL_AUDIT_SUMMARY.md`  
**Date**: November 15, 2026 *(Authorship metadata corrected Dec 2026)*  
**Institution**: S J College of Engineering (SJCE), JSS Science and Technology University, Mysuru  
**Department**: Department of Computer Science and Engineering  
**Course**: Image Processing and Computer Vision (24CS551)  
**Academic Year / Semester**: V Semester B.E. (CSE), Academic Year 2026  
**Author & Sole Developer**: Purushotham Mahesh (`01JST24UCS112`)  
**Deliverables Directory**: `C:\Users\puru\Desktop\IP-Event\final_submission\`

---

## 1. Executive Summary & Verification Status

This document certifies the historical pre-submission technical audit and consistency reconciliation for **TreadVision**, an individually authored project by **Purushotham Mahesh (`01JST24UCS112`)**.

- **Final Academic Report (`TreadVision_Final_Report.docx` & `.pdf`)**: Exactly **30 pages** (meets the departmental 25–30 page requirement).
- **Final Presentation (`TreadVision_Final_Presentation.pptx`)**: Exactly **14 slides** (meets the 12–15 slide viva/presentation requirement).
- **Automated Verification**: **97 / 97 tests passed** (100% test pass rate across 13 test suites).
- **Codebase & Git Integrity**: Zero changes made to application code (`src/`), models (`models/`), database (`data/database/`), or raw datasets. No commits or pushes made to GitHub during this audit.

---

## 2. Issues Identified and Corrections Made

| # | Subsystem / Topic | Issue Identified in Earlier Drafts | Correction Applied & Ground Truth Evidence | Pages / Slides Affected |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Lecturer's 50:50 Guideline** | Inexact phrasing implied a literal 50% line-of-code division between custom code and libraries. | Clarified as the instructor's **marking allocation**: up to 50% for established tools (OpenCV, scikit-learn, etc.) and 50% for custom code/algorithms (Adaptive Canny, 31-D features, 6 wear descriptors, forensic matcher, DBMS). | Report: pp. vi, 5–6; Slide 13 |
| **2** | **LOCPO Evaluation Accuracy** | Report draft and presentation previously quoted **83.33%** out-of-fold generalization accuracy. | **Discovered Root Cause**: 83.33% was originally the Stratified CV mean accuracy of **KNN on 25-D Baseline** (`reports/ai_ml/phase2/cross_validation_results.csv`). The verified ground-truth LOCPO accuracy for **Random Forest 31-D** across 4 CAD master patterns is **94.44% (34 / 36 correct)** (`reports/ai_ml/phase2_audit/locpo_benchmark_results.csv`). Folds 1, 2, 4 achieved 100% (9/9); Fold 3 (Turanza T005) achieved 77.78% (7/9) with 2 Moderate instances classified as Worn. Zero Worn instances were misclassified as Good. | Report: p. 13 (Section 4.2); Slide 8 |
| **3** | **Optical Perturbation Robustness** | Occasional informal text mentioned "100% classification robustness," obscuring boundary shifts. | Explicitly disclosed as a **small controlled robustness check** (18 tests: 3 images $\times$ 6 conditions). Correctly reported: **100% preprocessing stability** (18/18) and **88.9% classification invariance** (16/18). Two boundary shifts disclosed: (1) Moderate under -30% brightness became Worn; (2) Worn under Gaussian noise $\sigma=15$ became Moderate. | Report: p. 14 (Section 4.3); Slide 11 |
| **4** | **SHAP Interpretability** | Need to ensure attribution values are not interpreted as causal or calibrated probabilities. | Decomposed across all **36 synthetic samples** and **31 features**. Clarified that mean absolute SHAP attributions represent model decision tree vote contributions, not physical causation. Tree vote shares are uncalibrated decision fractions. TreeExplainer reconstruction error verified $< 3.2 \times 10^{-16}$. | Report: pp. 15–17 (Section 4.4); Slide 12 |
| **5** | **Forensic Matcher Positioning** | Previous descriptions required caution regarding legal identification claims. | Strictly characterized as a **comparative pattern similarity and investigative triage ranking tool** ($D_{\text{total}} = 0.50 D_{\text{edge}} + 0.30 D_{\text{texture}} + 0.20 D_{\text{shape}}$). Explicitly disclaims legal certainty or automated forensic identification. | Report: pp. 11, 18 (Section 3.6, 4.5); Slide 9 |
| **6** | **Dataset Ground Truth Decoupling** | Public datasets could be confused with continuous wear depth measurements. | Maintained explicit boundary: (1) Synthetic CAD images have verified millimeter wear depths; (2) Public datasets (TyreNet, Mendeley) have binary structural defect labels; (3) Vehicle mileage readings represent usage intervals, not physical tread depth. | Report: p. 19 (Section 4.6) |
| **7** | **Academic References Audit** | Foundational Random Forest citation and dataset sources were missing; duplicates needed removal. | Added **Breiman (2001)** for Random Forests and corrected **TyreNet** attribution to **Mahendrada & Parameswaran (2024)** (`DOI: 10.17632/32b5vfj6tc.1`, CC BY 4.0). | Report: p. 22 (References) |
| **8** | **Authorship Attribution** | Earlier academic presentation drafts contained placeholder group/team listings. | Corrected to reflect verified individual authorship: **Purushotham Mahesh (`01JST24UCS112`)** solely designed, implemented, tested, and integrated all TreadVision modules. | Report & Repository Attribution |

---

## 3. Verified LOCPO Ground-Truth Evidence

From `reports/ai_ml/phase2_audit/locpo_benchmark_results.csv` and `locpo_fold_details.csv`:

```text
Feature Configuration : 31-D Enhanced
Primary Classifier    : Production Random Forest Ensemble (150 trees, max depth 10)
Total Synthetic Cohort: N = 36 images across 4 master CAD patterns

Fold 1: Michelin Primacy 4        — Train: 27, Test: 9 | Accuracy: 1.0000 (9/9) | Macro F1: 1.0000
Fold 2: Continental PremiumContact 6 — Train: 27, Test: 9 | Accuracy: 1.0000 (9/9) | Macro F1: 1.0000
Fold 3: Bridgestone Turanza T005  — Train: 27, Test: 9 | Accuracy: 0.7778 (7/9) | Macro F1: 0.7500
Fold 4: Goodyear EfficientGrip    — Train: 27, Test: 9 | Accuracy: 1.0000 (9/9) | Macro F1: 1.0000

Overall Out-of-Fold Performance:
- Mean Accuracy      : 94.44% (34 / 36 correct) [Std: 11.11%]
- Overall Macro F1   : 0.9441
- Class F1 (Good)    : 1.0000 (12 / 12)
- Class F1 (Moderate): 0.9091 (10 / 12) [2 Turanza Moderate classified as Worn]
- Class F1 (Worn)    : 0.9231 (12 / 12)
- Confusion Matrix   : [[12, 0, 0], [0, 10, 2], [0, 0, 12]]
- Unsafe Flips (Worn -> Good): 0 / 12 (0.00%)
```

---

## 4. Author & Sole Contribution Summary

TreadVision was conceived, architected, implemented, tested, and documented individually by:

| Student Name | USN | Designation / Role | Core Responsibilities & Deliverables |
| :--- | :--- | :--- | :--- |
| **Purushotham Mahesh** | `01JST24UCS112` | **Sole Author & Lead Developer** | End-to-end architecture; 10-stage vision pipeline, 31-D feature engineering, Random Forest wear classifier & anti-leakage evaluation, SHAP explainability, SQLite relational schema & forensic matcher, Streamlit UI, and automated test suite. |

---

## 5. Historical Physical Academic Submission Placeholders

For institutional print formatting at SJCE, JSS STU, Mysuru:
1. **Outer Cover Page (Page i)**: Printed on departmental light blue sheet.
2. **College Certificate (Page ii)**: Faculty signature blocks (`Dr. Trisiladevi C. Nagavi`, `Dr. Srinath S.`, Principal, S J College of Engineering).
3. **Student Declaration (Page iii)**: Signature block for Purushotham Mahesh (`01JST24UCS112`).

---

## 6. Final Page and Slide Count Verification

- **Final Word Document (`TreadVision_Final_Report.docx`)**: **30 pages** (6,318 words, verified via Word COM).
- **Final Compiled PDF (`TreadVision_Final_Report.pdf`)**: **30 pages** (1.20 MB, exported via Word COM).
- **Final Presentation (`TreadVision_Final_Presentation.pptx`)**: **14 slides** (16:9 widescreen, verified via `python-pptx`).
- **All requirements met**: Target report page count was 25–30 pages (result: 30); target presentation slide count was 12–15 slides (result: 14).
