# TreadVision — Pre-Submission Audit, Technical Reconciliation & Team Allocation Report

**Document**: `FINAL_AUDIT_SUMMARY.md`  
**Date**: November 15, 2026  
**Institution**: S J College of Engineering (SJCE), JSS Science and Technology University, Mysuru  
**Department**: Department of Computer Science and Engineering  
**Course**: Image Processing and Computer Vision (24CS551)  
**Academic Year / Semester**: V Semester B.E. (CSE), Academic Year 2026  
**Project Group & Section**: Group 1, Section D  
**Deliverables Directory**: `C:\Users\puru\Desktop\IP-Event\final_submission\`

---

## 1. Executive Summary & Verification Status

This document certifies the pre-submission technical audit, consistency reconciliation, and team contribution allocation for the **TreadVision** academic project.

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
| **7** | **Academic References Audit** | Foundational Random Forest citation and dataset sources were missing; duplicates needed removal. | Added **Breiman (2001)** for Random Forests and peer-reviewed citation for **TyreNet (Khan et al., 2023)**. Cleaned and alphabetically arranged all 22 verified academic references. | Report: p. 22 (References) |
| **8** | **Team Role Allocation** | Previous contribution table suggested equal distribution without reflecting actual project leadership. | Replaced with verified functional role allocation reflecting that **Purushotham Mahesh** served as Project Lead & Lead Developer, conceiving the architecture and executing the majority of implementation, research, and integration. Gaurang Luthra, Aditya G, and Shaurya Kumar are documented in supporting engineering roles. | Report: p. vi; Slide 1 |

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

## 4. Final Team Role Allocation & Contribution Table

The finalized contribution table embedded on **Page vi** of [`TreadVision_Final_Report.docx`](file:///c:/Users/puru/Desktop/IP-Event/final_submission/TreadVision_Final_Report.docx) and **Slide 1** of [`TreadVision_Final_Presentation.pptx`](file:///c:/Users/puru/Desktop/IP-Event/final_submission/TreadVision_Final_Presentation.pptx) is:

| Student Name | USN | Designation / Functional Role | Core Responsibilities & Verified Deliverables |
| :--- | :--- | :--- | :--- |
| **Purushotham Mahesh** | `01JST24UCS112` | **Project Lead & Lead Developer** | Led end-to-end architecture; developed 10-stage vision pipeline, 31-D feature engineering, Random Forest wear classifier, SHAP explainability, and full system integration. |
| **Gaurang Luthra** | `01JST24UCS039` | **Computer Vision & Image Processing Engineer** | Assisted with classical vision pipeline verification, edge detection parameter testing, bilateral/CLAHE filter review, and preprocessing documentation. |
| **Aditya G** | `02JST24UCS005` | **Testing & Quality Assurance Engineer** | Assisted with unit and integration test suite execution (97 tests), controlled optical perturbation robustness logging, and model evaluation verification. |
| **Shaurya Kumar** | `02JST24UCS101` | **Database & Backend Developer** | Assisted with SQLite relational database setup, vehicle fitment reference schema population, and forensic pattern retrieval query verification. |

---

## 5. Items Requiring Physical Manual Action (Placeholders Provided)

The following items are intentionally left as physical placeholders for the team:
1. **Outer Cover Page (Page i)**: Must be printed on the departmentally prescribed **light blue** sheet.
2. **College Certificate (Page ii)**: Blank signature placeholders for:
   - Project Guide: Dr. Trisiladevi C. Nagavi, Associate Professor
   - Head of Department: Dr. Srinath S., Professor and Head
   - Principal: Principal, S J College of Engineering
3. **Student Declaration (Page iii)**: Blank signature lines above the printed names and USNs of all four team members.
4. **Group Photograph (Page vi)**: A designated $3.5" \times 5.0"$ grey bordered container box ready for the team's glossy physical group photograph.

---

## 6. Final Page and Slide Count Verification

- **Final Word Document (`TreadVision_Final_Report.docx`)**: **30 pages** (6,318 words, verified via Word COM).
- **Final Compiled PDF (`TreadVision_Final_Report.pdf`)**: **30 pages** (1.20 MB, exported via Word COM).
- **Final Presentation (`TreadVision_Final_Presentation.pptx`)**: **14 slides** (16:9 widescreen, verified via `python-pptx`).
- **All requirements met**: Target report page count was 25–30 pages (result: 30); target presentation slide count was 12–15 slides (result: 14).
