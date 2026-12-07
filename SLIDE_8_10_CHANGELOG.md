# TreadVision Presentation — Targeted Slide 8 & Slide 10 Changelog

**Source Deck Edited:** `C:\Users\puru\Downloads\AI_TreadVision_Presentation.pptx` (identical to `AI_Tyre_Intelligence_Presentation_Final.pptx`)  
**Updated Deliverables:**
- [AI_TreadVision_Presentation_Final.pptx](file:///c:/Users/puru/Desktop/IP-Event/AI_TreadVision_Presentation_Final.pptx)
- [AI_TreadVision_Presentation_Final.pdf](file:///c:/Users/puru/Desktop/IP-Event/AI_TreadVision_Presentation_Final.pdf)
- [SLIDE_8_10_CHANGELOG.md](file:///c:/Users/puru/Desktop/IP-Event/SLIDE_8_10_CHANGELOG.md)

**Scope Verification:** Only **Slide 8** and **Slide 10** were modified. Slides 1–7, 9, 11, and 12 remain **byte-for-byte XML-identical** to the source presentation (verified via `python-pptx` XML comparison across all 12 slides).

---

## 1. Slide 8 — Evaluation & Shortcut Investigation

### What Changed
1. **Added Two-Stage Experimental Comparison Chart (Figure 8.2):**
   - Replaced the previous single-stage edge-only bar panel with a two-stage comparison (`Stage 1 Nuisance vs Stage 2 Edge`) paired with the `Sipe-Removal Ablation (Primacy 4)` line plot.
   - Explicitly contrasts **Stage 1 initial nuisance checks** (`Image Std: 22.2%`, `Mean/Brightness: 25.0%`, `JPEG Size: 27.8%`, `FFT High-Freq: 38.9%` 1-D LOCPO) against **Stage 2 subsequent edge-density investigation** (`Pipe Edge Total: 61.1%`, `Raw Fixed-Canny: 66.7%`).
2. **Updated Top KPI Strip & Bottom Two-Card Hierarchy:**
   - Retained all existing benchmark metrics (`9 / 9 (100%)` qualified primary holdout, `87.78% +/- 17.53%` 20-fold Repeated Grouped CV across 12 simulated tyre groups, `94.44% (34/36)` stronger LOCPO evaluation with 95% Wilson CI `81.86%–98.46%`).
   - Added explicit 12-group statistical context to the shortcut KPI card (`66.67% (1-D Canny) | Group rho = -0.9461 (12 Groups, perm p = 0.0002)`).
   - Replaced the single bottom summary box with a structured two-card hierarchy:
     - **Card 1 (`1. Initial Nuisance Tests -> 2. Edge-Density Investigation`):** Summarizes that raw image mean, image std, JPEG byte size, and grayscale brightness were weak standalone predictors (`<= 38.9%`), whereas subsequent testing revealed raw fixed-Canny `(50, 150)` achieved `66.67%` alone (`group Spearman rho = -0.9461`, `perm p = 0.0002`) driven by procedural sipe disappearance.
     - **Card 2 (`3. Scientific Conclusion & Evaluation Scope`):** States the exact concluding synthesis (*"Although several nuisance-feature shortcuts were reduced, edge density remains a strong wear-correlated signal driven partly by procedural sipe disappearance. The dataset is improved, but complete shortcut elimination has not been demonstrated."*) and clarifies that correlation does not establish physical causation and 36 synthetic views (12 simulated tyre groups) do not establish real-world tyre-wear accuracy.

### Supporting Repository Artifacts
- [tests/test_nuisance_shortcuts.py](file:///c:/Users/puru/Desktop/IP-Event/tests/test_nuisance_shortcuts.py) & [data/raw/tyre_wear_unbiased/](file:///c:/Users/puru/Desktop/IP-Event/data/raw/tyre_wear_unbiased): Direct 1-D Decision Tree (`max_depth=1`) verification on the 36 unbiased CAD images yields `mean = 25.00%`, `std = 22.22%`, `size = 27.78%`, `laplacian_var = 33.33%`, `fft_high_freq = 38.89%`, `aspect_ratio = 33.33%` (both Grouped CV and LOCPO).
- [results/edge_shortcut_analysis.json](file:///c:/Users/puru/Desktop/IP-Event/results/edge_shortcut_analysis.json) & [scripts/investigate_edge_shortcut.py](file:///c:/Users/puru/Desktop/IP-Event/scripts/investigate_edge_shortcut.py): Verifies `raw_canny_50_150` `66.67%` Grouped CV & LOCPO accuracy, `pipe_edge_total` `61.11%`, and the Primacy 4 ablation (`groove_wear_only_sipes_fixed`: `0.06644 -> 0.06931 -> 0.06833` vs `sipe_removal_only_grooves_fixed`: `0.06644 -> 0.06541 -> 0.01562`).
- [PHASE2_1_FINAL_VERIFICATION.md](file:///c:/Users/puru/Desktop/IP-Event/PHASE2_1_FINAL_VERIFICATION.md) (Section 1.1): Verifies `raw_canny_50_150` group-level Spearman $\rho = -0.9461$ ($p = 3.272 \times 10^{-6}$) and group permutation $p = 0.0002$ ($B = 10,000$) across $n = 12$ simulated tyre groups.
- [results/feature_benchmark_25d_vs_31d.json](file:///c:/Users/puru/Desktop/IP-Event/results/feature_benchmark_25d_vs_31d.json) & [models/metrics_rf.json](file:///c:/Users/puru/Desktop/IP-Event/models/metrics_rf.json): Verifies `9/9` primary holdout (with test patterns also in train), `87.78% ± 17.53%` 20-fold CV, and `94.44% (34/36)` LOCPO (Wilson 95% CI `81.86%–98.46%`).

---

## 2. Slide 10 — Explainable AI (TreeSHAP)

### SHAP Artifact Verification Performed Before Retaining Figure 10.1
Before keeping Figure 10.1, all five required checks were executed directly against the repository:
1. **Source Data:** Inspected `data/raw/tyre_wear_unbiased/` (36 synthetic CAD images across 4 patterns × 3 wear classes × 3 views = 12 simulated entities). Confirmed Figure 10.1 does **not** use the historical pre-Phase-1 `data/features/synthetic_features_31d.csv` or `reports/ai_ml/phase3/phase3_2/` artifacts.
2. **Unbiased Dataset:** Confirmed `shap.TreeExplainer` was evaluated directly on `data/raw/tyre_wear_unbiased/`.
3. **Production 31-D RF Model:** Confirmed evaluation used `models/wear_classifier_rf.joblib` (`RandomForestClassifier`, `150` trees, `max_depth=10`) + `models/scaler.joblib` + `models/label_encoder.joblib` (and LOCPO Fold 3 used an unbiased RF with identical hyperparameters on the 3 remaining patterns).
4. **Feature Names & Ordering:** Verified `app.image_processing.feature_fusion.FEATURE_NAMES` (31 features) matches `models/metrics_rf.json["feature_names"]` element-for-element (`True`).
5. **Verified Attribution & Error Values:** Confirmed exact TreeSHAP max reconstruction error = **`4.44e-16`** (`4.44 × 10⁻¹⁶`) across all `36 × 3` outputs, and global mean absolute SHAP share of the 6 wear-related descriptors (`FEATURE_NAMES[25:31]`) = **`4.52%`** (`0.0203 / 0.4496`).

### What Changed on Slide 10
1. **Removed Causal Claim on Performance Parity:**
   - Replaced *"6 engineered wear-related descriptors carry 4.52% of global SHAP mass, explaining RF's 25-D vs 31-D LOCPO tie"* with the exact scientifically accurate wording:
     > *"The six additional wear-related descriptors contribute 4.52% of global mean absolute SHAP attribution. This is consistent with their limited additional contribution to the evaluated model, although it does not establish the cause of the performance parity."*
2. **Strengthened Provenance & Interpretation Clarifications:**
   - Explicitly documented current artifact provenance (`data/raw/tyre_wear_unbiased/` + `models/wear_classifier_rf.joblib` + matched `FEATURE_NAMES`) and `4.44 × 10⁻¹⁶` reconstruction error in Card 1.
   - Added explicit statements clarifying that:
     - SHAP explains feature contributions to RF tree-vote outputs, **not physical causation**.
     - SHAP values do **not** prove why 25-D and 31-D feature configurations achieve similar accuracy (`94.44%` LOCPO).
     - All 31 features (including the 6 wear-related descriptors) are engineered image descriptors, **not** direct physical tread-depth measurements in millimetres.

### Supporting Repository Artifacts
- [data/raw/tyre_wear_unbiased/](file:///c:/Users/puru/Desktop/IP-Event/data/raw/tyre_wear_unbiased) (36 unbiased CAD images).
- [models/wear_classifier_rf.joblib](file:///c:/Users/puru/Desktop/IP-Event/models/wear_classifier_rf.joblib), [models/scaler.joblib](file:///c:/Users/puru/Desktop/IP-Event/models/scaler.joblib), [models/metrics_rf.json](file:///c:/Users/puru/Desktop/IP-Event/models/metrics_rf.json).
- [app/image_processing/feature_fusion.py](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/feature_fusion.py) (`FEATURE_NAMES`, indices `0–30`).
- [app/image_processing/pipeline.py](file:///c:/Users/puru/Desktop/IP-Event/app/image_processing/pipeline.py) (`ImageProcessingPipeline`).
