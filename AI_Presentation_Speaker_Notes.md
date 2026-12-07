# TreadVision — AI Event Presentation Speaker Notes

**Presentation Title:** TreadVision — Intelligent Tyre Analysis Using AI  
**Target Duration:** 9 minutes total (~3 minutes per presenter, ~45 seconds per slide)  
**Repository Truth Source:** Branch `audit-fixes`  
**Presenter & Sole Author:** Purushotham Mahesh (Slides 1–12, ~9 minutes total)

---

## Section 1 — Overview & Vision Pipeline (Slides 1–4 | ~3:00)

### Slide 1: Title — TreadVision — Intelligent Tyre Analysis Using AI (~0:30)
- **Key Points to Explain:**
  - Introduce **TreadVision**, an AI-driven tyre analysis system built around classical computer vision, interpretable machine learning, forensic similarity retrieval, and explainable AI.
  - Frame the presentation for an **AI project evaluation**: today I focus on how tread wear is formulated as an AI problem, how features and models are trained and audited, how similarity retrieval and TreeSHAP work, and where current limitations lie.
  - Briefly preview the three-part structure: first problem formulation, architecture, and image preprocessing (Slides 1–4); next 31-D features, Random Forest modeling, dataset splits, and evaluation/shortcut audits (Slides 5–8); and finally forensic matching, TreeSHAP explainability, limitations, and conclusions (Slides 9–12).

### Slide 2: AI Problem Formulation (~0:50)
- **Key Points to Explain:**
  - Emphasize that TreadVision focuses on two primary AI tasks, with vehicle fitment acting purely as a supporting downstream application:
    1. **Primary AI Task 1 — 3-Class Wear Classification:** Maps a 31-dimensional engineered vector $x \in \mathbb{R}^{31}$ to $\{Good, Moderate, Worn\}$ using a 150-tree Random Forest (`max_depth=10`), minimizing Gini impurity under group-aware splits. Clarify that RF outputs **uncalibrated tree-vote fractions**, not calibrated probabilities, and RF is the sole verified production inference model.
    2. **Primary AI Task 2 — Forensic Similarity Retrieval:** Ranked retrieval $\arg\max_{r \in \mathcal{D}} S_{\text{overall}}(Q, r)$ across 6 OEM reference patterns using bounded $L_1$ distances (Edge `0.30`, GLCM Texture `0.25`, Shape `0.25`) plus ORB local matching (`0.20`), with dynamic weight renormalization when ORB yields zero matches. Clarify that this produces ranked investigative leads, not legal identification.
    3. **Supporting Downstream Application — Fitment & Safety Advisory:** Consumes the RF wear class, matched pattern, and optional manual gauge depth (`mm`) against `1.6 mm` legal / `3.0 mm` wet / `4.0 mm` winter thresholds to look up compatible OEM tyre sizes.

### Slide 3: End-to-End AI System Architecture (~0:50)
- **Key Points to Explain:**
  - Walk left-to-right across Figure 3.1:
    1. Raw input image (at least `64×64` px) is aspect-preserving letterbox resized to `512×512`.
    2. The **10-stage OpenCV DIP pipeline** conditions illumination and extracts segmentation masks and edges.
    3. **31-D Feature Fusion** produces a deterministic `float32` vector standardized with an in-fold `StandardScaler`.
  - Highlight architectural decoupling, provenance, and substantiated runtime metrics:
    - `WearInferenceEngine` validates the 31-D schema and artifact manifest before loading RF, explicitly blocking legacy `SVM` and `KNN` weights due to provenance mismatch.
    - Exact **TreeSHAP** (`shap.TreeExplainer`) evaluated on `tyre_wear_unbiased` (`N=36`) with `models/wear_classifier_rf.joblib` verifies additivity with max error `4.44e-16`.
    - Batch feature caching (`data/features/*.csv`) achieved **`100.0%` valid 31-D extraction (`4,035 / 4,035`, `0` NaNs)** across all 4 corpora. Single-thread latency measured on `512×512` `tyre_wear_unbiased` (`N=36`) averages `37.4 ms` (`35.7 ms` median), while 8-worker batch extraction across full-resolution public photos runs at `~320–417 ms` median per image.

### Slide 4: Image Processing Foundation (~0:50)
- **Key Points to Explain:**
  - Explain how classical DIP converts raw tyre images into clean, reproducible representations for downstream AI (referencing Figure 4.1 on `tyre_g01_view1.jpg`, Michelin Primacy 4):
    - **Noise & Contrast Conditioning:** `512×512` `INTER_AREA` letterbox + Rec.601 grayscale → edge-preserving Bilateral filter (`d=9`, $\sigma_c=\sigma_s=75$) → `8×8` CLAHE (`clipLimit=2.0`, `3.0` in forensic mode) to normalize curved lighting.
    - **Segmentation & Morphology:** Otsu thresholding (`THRESH_BINARY_INV`, or Adaptive Gaussian for shadows), 8-connected-component noise filtering (`<0.05%` area) with a central 70% ROI fallback, and `3×3` rectangular morphological closing.
    - **Gradient Otsu Adaptive Canny:** Computes Otsu threshold on the normalized Sobel gradient magnitude $|\nabla I|$, clipping $T_{\text{high}} \in [40, 220]$ and $T_{\text{low}} = 0.40\,T_{\text{high}} \in [15, 120]$. This prevents edge extinction on shallow worn grooves where static `(50, 150)` thresholds fail.
- **Transition to Features & Modeling:**
  - *"Now that our 10-stage preprocessing pipeline produces clean masks, enhanced gray maps, and adaptive edges, next I'll walk through how those representations convert into 31 engineered descriptors, how the Random Forest classifier is trained, and how its generalization is audited."*

---

## Section 2 — Features, Modeling & Evaluation Audit (Slides 5–8 | ~3:00)

### Slide 5: 31-D Engineered Feature Representation (~0:45)
- **Key Points to Explain:**
  - Explain the five descriptor groups totaling **31 dimensions**:
    - **Classical 25-D (Indices 0–24):** `5` directional edge descriptors (`>=12px` CC filtered), `6` GLCM Haralick texture descriptors (`64` levels, `d=[1,2,4]`, `4` angles), `7` morphological contour properties, and `7` log Hu invariant moments.
    - **6 Engineered Wear-Related Image Descriptors (Indices 25–30):** `groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, `local_groove_continuity`, `local_texture_contrast`, and `groove_wall_gradient`. Clarify that these are purely 2D image descriptors—the model does **not** directly measure tread depth in millimetres.
  - Explain **why engineered descriptors were chosen** over end-to-end CNNs: with `N=36` synthetic renders (`12` simulated tyres), deep networks would severely overfit, whereas compact engineered features remain sample-efficient and auditable via TreeSHAP.
  - Emphasize Figure 5.1's honest comparison: **25-D RF LOCPO (`94.44%`) equals 31-D RF LOCPO (`94.44%`), and 25-D RF repeated grouped CV (`88.89% ± 17.57%`) slightly exceeds 31-D RF CV (`87.78% ± 17.53%`)**. Adding the 6 extra descriptors did **not** improve Random Forest generalization in these evaluations.

### Slide 6: Random Forest Wear Classifier (~0:45)
- **Key Points to Explain:**
  - Detail the production classifier configuration: `RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_split=2, random_state=42)` using Gini impurity and an in-fold `StandardScaler` over the 31-D vector.
  - Clarify **prediction semantics**: outputs across `{Good, Moderate, Worn}` are **uncalibrated tree-vote fractions** across the 150 trees—not calibrated Bayesian posterior probabilities.
  - Highlight **runtime governance** (Figure 6.1):
    - **RF (`AVAILABLE`)** is the sole verified inference model in the application, matched to the Phase-1 unbiased `scaler.joblib`.
    - **Legacy SVM and KNN weights** in `models/` are explicitly blocked (`UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH`) because they were trained on an earlier biased dataset; unbiased experimental SVM/KNN benchmarks live separately in `models/experimental/` for offline audit only and are not selectable in production.
    - If verified ML weights are missing, the engine cleanly falls back to deterministic CV heuristics without silent substitution.

### Slide 7: Dataset and Training Methodology (~0:45)
- **Key Points to Explain:**
  - Be completely transparent about dataset scale and domain:
    - The 3-class wear dataset (`tyre_wear_unbiased`) consists of **36 synthetic CAD renders** representing **12 simulated tyre entities** (`4 Good, 4 Moderate, 4 Worn`; `3` rotated views each at `0°`, `±3.5°`) across **4 wear-classification pattern families**: **Michelin Primacy 4**, **Continental PremiumContact 6**, **Bridgestone Turanza T005**, and **Goodyear EfficientGrip 2**. Stress that these are **simulated CAD entities, not independently collected physical tyres**.
    - Maintain the exact pattern distinction: the **forensic reference collection holds 6 patterns** (adding **Hankook Ventus Prime 4** and **Pirelli Cinturato P7**), while **wear classification and LOCPO use only 4**. Public real-world datasets (`3,963` canonical deduplicated images) are separate and do not contain calibrated millimeter wear-depth labels.
  - Explain our **anti-leakage validation protocols** (Figure 7.1):
    - **Repeated Grouped CV:** 5 repeats × 4-fold `StratifiedGroupKFold` (`20` folds) grouped by `physical_tyre_id` prevents view-level leakage.
    - **LOCPO:** Leave-One-CAD-Pattern-Out holds out 1 entire pattern (`9` test / `27` train) with in-fold `StandardScaler`, plus group-preserving permutation tests (`p = 0.0319` holdout, `p = 0.0099` CV for RF 31-D).

### Slide 8: Evaluation & Shortcut Investigation (~0:45)
- **Key Points to Explain:**
  - Present the honest quantitative metrics in the KPI strip and Figure 8.1:
    - **Primary Holdout:** `9/9 (100%)` (Wilson 95% CI: `70.09%–100.0%`), **explicitly qualified:** the 3 test pattern families also occur in training, so this split is not pattern-independent.
    - **Stronger Unseen-Pattern Evaluation — LOCPO:** `34/36 = 94.44%` (Wilson 95% CI: `81.86%–98.46%`) for both 25-D RF and 31-D RF (`9/9` on Primacy 4, PremiumContact 6, and EfficientGrip 2; `7/9` on Turanza T005 with 2 Moderate classified as Worn, and `0` unsafe Worn-to-Good flips).
    - **Repeated Grouped CV (20 folds):** `87.78% ± 17.53%` (31-D RF) vs `88.89% ± 17.57%` (25-D RF).
  - Highlight the **Shortcut Investigation** (Figure 8.2):
    - Even after decoupling brightness and noise biases, a 1-D decision tree on **raw Canny `(50,150)` edge density alone achieves `66.67%` accuracy** (`ρ = -0.9461`, permutation `p = 0.0002` across `n=12` tyre groups).
    - Our ablation isolates **procedural sipe disappearance** (`sipe_alpha` decaying to zero for `wear >= 0.78`) as the primary driver: groove wear alone keeps raw Canny flat (`0.0664 -> 0.0683`), whereas sipe removal collapses it (`0.0664 -> 0.0156`). Thus, **shortcut learning has not been fully eliminated**.
- **Transition to Forensics, XAI & Limitations:**
  - *"With the classifier's performance and remaining shortcuts thoroughly audited, next I'll cover the forensic similarity retrieval engine, TreeSHAP explainability, limitations, and conclusions."*

---

## Section 3 — Forensics, TreeSHAP & Conclusions (Slides 9–12 | ~3:00)

### Slide 9: Forensic Tread Matching (~0:45)
- **Key Points to Explain:**
  - Explain how TreadVision retrieves matching tread patterns from field impressions against the **6 OEM reference patterns**:
    - **Multi-Criteria Bounded $L_1$ Fusion:** Combines global Edge similarity (`0.30`), GLCM Texture similarity (`0.25`), and Shape + log-Hu similarity (`0.25`) using bounded $1 - L_1/\text{max}_{L1}$ metrics, plus **ORB local keypoint matching** (`0.20`) with `nfeatures=500`, Hamming `BFMatcher(k=2)`, and Lowe's ratio test (`0.75`).
    - **Dynamic Weight Renormalization** (Figure 9.1): On clean same-polarity impressions, ORB finds `71/500` matches; however, on contrast-inverted mud impressions ORB drops to `0` matches (`INSUFFICIENT_LOCAL_FEATURES`), triggering automatic renormalization across global descriptors (`0.375` Edge, `0.3125` Texture, `0.3125` Shape).
    - **Scope & Integration:** Produces **ranked candidate leads for investigative triage**, never definitive legal identity; matched patterns bridge cleanly to the supporting vehicle fitment tables.

### Slide 10: Explainable AI (TreeSHAP) (~0:50)
- **Key Points to Explain:**
  - Explain how `shap.TreeExplainer` audits the production 31-D Random Forest in exact polynomial time $O(TLD^2)$:
    - **Verified Provenance:** Figure 10.1 was computed directly on `tyre_wear_unbiased` (`N=36`) with `models/wear_classifier_rf.joblib` and `models/scaler.joblib`, achieving max local additivity error `4.44e-16`.
    - **Global Drivers:** Top RF tree-vote contributors are `shape_area_ratio (0.0628)`, `shape_equiv_diameter (0.0422)`, `hu_moment_1 (0.0410)`, `texture_dissimilarity (0.0345)`, and `edge_horiz_density (0.0230)`. The 6 engineered wear-related descriptors carry `4.52%` of total SHAP mass—consistent with the 25-D vs 31-D RF parity.
    - **Local Diagnostics & Causal Caveat:** On unseen Turanza T005 in LOCPO Fold 3, `tyre_m03_view2` (Moderate → Worn, `P(Worn)=0.780`) is pushed toward Worn by narrow-rib `shape_area_ratio (+0.138)`, `hu_moment_1 (+0.123)`, and `shape_equiv_diameter (+0.075)` overriding `texture_homogeneity (-0.022)`. Always note: **TreeSHAP quantifies feature contributions to RF tree votes, not physical causation.**

### Slide 11: Limitations and Future AI Work (~0:45)
- **Key Points to Explain:**
  - Summarize the four core limitations honestly:
    1. **Synthetic Domain Shift:** `N=36` CAD renders show severe distribution shift against `3,999` real public images (`KS D = 0.945` on `hu_moment_1`, `0.857` on `edge_orient_mean`).
    2. **Unresolved Shortcut Learning:** Procedural sipe disappearance gives `66.67%` 1-D Canny accuracy (`ρ = -0.9461`); synthetic cues have not been fully eliminated.
    3. **Preprocessing Success vs Classification Invariance** (Figure 11.1): Clearly distinguish **preprocessing and feature extraction success** (`18/18 = 100.0%` across optical perturbations; `4,035/4,035 = 100.0%` batch corpus) from **classification invariance under perturbations**, which was **`16/18 (88.9%)`** unchanged predictions on Primacy 4—with **2 boundary flips** (`Moderate` under `-30%` brightness → `Worn`; `Worn` under `σ=15` Gaussian noise → `Moderate`).
    4. **Calibration & Physical Ground Truth Gaps:** RF vote fractions are uncalibrated; no real-world photos with physical millimeter depth-gauge ground truth or physical cast MAP benchmarks exist yet.
  - Outline the **Future AI Roadmap**: collect a calibrated smartphone + depth-gauge corpus, fine-tune domain-adapted vision backbones (`ViT / DINOv2` with `CORAL/MMD`), add Platt/Isotonic probability calibration + monocular 3D depth estimation, and introduce polarity-invariant forensic descriptors (inverted CLAHE + RANSAC).

### Slide 12: Conclusion (~0:40)
- **Key Points to Explain:**
  - Tie together all four pillars of the AI evaluation story:
    1. **Unified Computer Vision & Feature Pipeline:** Deterministic 10-stage OpenCV pipeline (`100.0%` valid extraction across `4,035` images; `37.4 ms` mean single-thread on `512×512` unbiased CAD) producing 31-D descriptors including **6 engineered wear-related image descriptors** (image-based grading, not direct millimetre depth measurement).
    2. **Honest, Audited Evaluation:** Group-aware CV (`87.78% ± 17.53%`), stronger LOCPO (`94.44%`, CI `81.86%–98.46%`), explicit 25-D vs 31-D RF parity, runtime blocking of legacy SVM/KNN, and full disclosure of the `66.67%` sipe-removal shortcut.
    3. **Forensic Triage, Verified TreeSHAP & Supporting Fitment:** Dynamic-renormalized L1+ORB retrieval (leads only), provenance-verified TreeSHAP (`4.44e-16` recon error on `N=36`), and supporting OEM fitment advisory.
    4. **Next-Generation Direction:** Transitioning from synthetic CAD renders to physically gauge-measured field imagery, probability calibration, and domain-adapted vision transformers.
  - Close cleanly and invite questions from the evaluation panel.

---

## Likely Technical Q&A (Evaluator Prep)

1. **Q: Why use Random Forest on 31 engineered features instead of training a CNN or ResNet?**
   - **A:** Our calibrated wear dataset has only `36` synthetic CAD images across `12` simulated tyres and `4` patterns. A deep CNN would severely overfit on `N=36`, whereas deterministic 31-D OpenCV descriptors are sample-efficient, fast (`37.4 ms` single-thread on `512×512`), and allow exact `TreeExplainer` SHAP attribution. Moving to ViT/DINOv2 is planned once we collect a large millimeter-calibrated real-world dataset.

2. **Q: Why did adding the 6 engineered wear-related descriptors not improve Random Forest LOCPO (`94.44%`) or repeated CV (`87.78%` vs `88.89%`)?**
   - **A:** Verified TreeSHAP on `tyre_wear_unbiased` shows the 6 wear-related descriptors account for only `4.52%` of RF attribution mass—the trees already separate the 4 synthetic CAD patterns using shape (`shape_area_ratio`, `shape_equiv_diameter`), Hu moments, GLCM texture, and edge density. We report this parity openly rather than overclaiming a gain.

3. **Q: Why is `9/9 (100%)` on the primary holdout split not sufficient proof of generalization?**
   - **A:** Because `n=9` is very small (Wilson 95% CI `70.09%–100%`) and, more importantly, all three test pattern families (Bridgestone, Continental, Goodyear) also occur in the 27-image training split. That is why we treat **LOCPO (`94.44%`, CI `81.86%–98.46%`)**—which holds out entire unseen tread pattern families—as the stronger unseen-pattern evaluation alongside **repeated 4-fold `StratifiedGroupKFold` (`87.78% ± 17.53%`)**.

4. **Q: What did your shortcut investigation find, and why wasn't it completely fixed?**
   - **A:** Even after decoupling brightness and noise biases in `tyre_wear_unbiased`, a 1-D decision tree on raw Canny `(50, 150)` edge density alone still achieves `66.67%` accuracy (`group Spearman ρ = -0.9461`, permutation `p = 0.0002`). Our ablation showed that procedural sipe disappearance (`sipe_alpha -> 0` at high wear) causes the edge collapse (`0.0664 -> 0.0156`), while groove-width wear alone leaves raw Canny flat (`0.0664 -> 0.0683`). Because real worn tyres retain road scuffing and irregular edges, fully eliminating this shortcut requires real photographed tyres rather than synthetic CAD tuning.

5. **Q: Why are SVM and KNN unavailable in the live application if they appear in benchmarks?**
   - **A:** The saved `models/wear_classifier_svm.joblib` and `knn.joblib` files were trained on the legacy biased dataset before Phase 1 replaced `models/scaler.joblib` with the unbiased scaler. `WearInferenceEngine` detects this provenance mismatch via `models/artifact_manifest.json`, marks them `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH`, and refuses to load or silently substitute them. Unbiased experimental SVM (`91.67%` LOCPO) and KNN (`94.44%` LOCPO) models are isolated in `models/experimental/` for offline research comparison only.

6. **Q: How reliable are the confidence percentages output by the Random Forest, and how stable is it under image perturbations?**
   - **A:** They are **uncalibrated tree-vote fractions** (tree votes divided by 150), not calibrated posterior probabilities. Furthermore, while preprocessing and 31-D feature extraction succeeded in `18/18 (100%)` of perturbation checks on Primacy 4, classification invariance was `16/18 (88.9%)`, with `-30%` brightness flipping `Moderate -> Worn` and `σ=15` noise flipping `Worn -> Moderate`.
