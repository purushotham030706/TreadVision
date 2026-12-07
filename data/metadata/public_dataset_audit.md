# TreadVision — Public Real-World Tyre Dataset Acquisition & Forensic Audit Report

**Audit Date**: November 10, 2026  
**Auditor**: Purushotham Mahesh (TreadVision Individual Research Project)  
**Workspace**: `C:\Users\puru\Desktop\IP-Event`  
**Evaluation Scope**: Dataset Acquisition, Integrity Verification, Metadata Mining, Image Processing Compatibility, and Forensic Tread Analysis Feasibility  

---

## 1. Executive Summary & Acquisition Status

To evaluate TreadVision beyond its controlled synthetically generated tyre dataset, three publicly available real-world tyre image datasets were acquired directly from their official **Mendeley Data** repositories. All archives were downloaded via official endpoints, verified against published cryptographic SHA-256 hashes, preserved in local archive storage, and extracted into managed directory structures.

### Acquisition & Integrity Verification Matrix

| Dataset Identifier | Mendeley DOI | Official Published SHA-256 | Local Archive File | Byte Size | SHA-256 Verification | Extraction Status | Total Images Discovered |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TyreNet** | [10.17632/32b5vfj6tc.1](https://doi.org/10.17632/32b5vfj6tc.1) | `3c5c6e8a73a9831def2eb02017ee33e3efcf70d51a9f43fbcf265590eb49c184` | `tyrenet_32b5vfj6tc_v1.zip` | 1,896,926,492 bytes (~1.89 GB) | **VERIFIED MATCH** | Extracted (Primary ZIP + Nested RAR via `bsdtar`) | 1,698 |
| **Annotated Tyre Image Dataset** | [10.17632/dfzbm2ktss.1](https://doi.org/10.17632/dfzbm2ktss.1) | `00f25acbf7a6d13980a5ef182520f5016ecf85b32d95495308c11f2507d795d9` | `annotated_tyre_dfzbm2ktss_v1.zip` | 788,408,373 bytes (~788 MB) | **VERIFIED MATCH** | Extracted (Primary ZIP + Nested ZIP) | 446 |
| **Digital Images of Defective and Good Condition Tyres** | [10.17632/bn7ch8tvyp.1](https://doi.org/10.17632/bn7ch8tvyp.1) | `897278a26d4df27889c87011337219ab46c862833b2b25815a3f3f87682c05d7` | `defective_good_tyres_bn7ch8tvyp_v1.zip` | 2,859,136,943 bytes (~2.86 GB) | **VERIFIED MATCH** | Extracted (Primary ZIP) | 1,856 |
| **Total** | — | — | — | **5,544,471,808 bytes (~5.54 GB)** | **100% Cryptographic Match** | **Fully Extracted** | **4,000 files (3,999 valid images)** |

---

## 2. Repository Structure & Artifact Inventory

All files adhere strictly to TreadVision repository conventions. Original archives are preserved unmodified, and extracted datasets are isolated under `data/raw/tyre_wear_public/`.

```
data/
  raw/
    tyre_wear_public/
      README.md                                # Acquisition protocol and reproduction instructions
      archives/                                # Immutable upstream archive downloads
        annotated_tyre_dfzbm2ktss_v1.zip       # 788 MB (SHA-256: 00f25acb...)
        tyrenet_32b5vfj6tc_v1.zip              # 1.89 GB (SHA-256: 3c5c6e8a...)
        defective_good_tyres_bn7ch8tvyp_v1.zip # 2.86 GB (SHA-256: 897278a2...)
      annotated_tyre_dataset/                  # 446 images across 45 mileage folders
      tyrenet/                                 # 1,698 images (Good / Defective)
      defective_good_tyres/                    # 1,856 images (good / defective)
  metadata/
    public_dataset_manifest.csv                # 3,999 valid entries with SHA-256 & dimensions
    audit_summary.json                         # Structured JSON audit telemetry
    public_dataset_audit.md                    # This forensic audit report
    contact_sheets/                            # 7 Dark-themed visual inspection contact sheets
      annotated_tyre_image_dataset_0_km_contact_sheet.jpg
      annotated_tyre_image_dataset_100_km_contact_sheet.jpg
      annotated_tyre_image_dataset_1000_km_contact_sheet.jpg
      tyrenet_good_contact_sheet.jpg
      tyrenet_defective_contact_sheet.jpg
      digital_images_of_defective_and_good_condition_tyres_good_contact_sheet.jpg
      digital_images_of_defective_and_good_condition_tyres_defective_contact_sheet.jpg
scripts/
  acquire_public_datasets.py                   # Automated high-speed multi-threaded downloader
  audit_public_datasets.py                     # Forensic audit & manifest generation utility
```

---

## 3. Dataset Provenance, DOIs & CC BY 4.0 Licensing

All three datasets were released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license, permitting academic and commercial usage, reproduction, adaptation, and evaluation provided appropriate attribution is maintained.

### Formal Citations & Authorship

1. **TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification with Deep Learning Models**  
   - **Authors**: Vamsi Sravanth Mahendrada, Murali Parameswaran  
   - **Institution**: School of Computer Science and Engineering, Vellore Institute of Technology (VIT), Chennai, India  
   - **Published**: January 16, 2024 | Mendeley Data, Version 1  
   - **DOI**: [10.17632/32b5vfj6tc.1](https://doi.org/10.17632/32b5vfj6tc.1)  
   - **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

2. **Annotated Tyre Image Dataset**  
   - **Authors**: Sagnik Paul, Tanmay Dutta, Shreya Ghosh, Vatsal Garg, Soumadeep Roy  
   - **Published**: December 09, 2025 | Mendeley Data, Version 1  
   - **DOI**: [10.17632/dfzbm2ktss.1](https://doi.org/10.17632/dfzbm2ktss.1)  
   - **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

3. **Digital Images of Defective and Good Condition Tyres**  
   - **Authors**: PATHMANABAN P, Abishek C, Kousik muthayala Sai, Karthick S, Aakash S  
   - **Institution**: Department of Computer Science and Engineering, Velammal Engineering College, Chennai, India  
   - **Published**: August 22, 2023 | Mendeley Data, Version 1  
   - **DOI**: [10.17632/bn7ch8tvyp.1](https://doi.org/10.17632/bn7ch8tvyp.1)  
   - **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## 4. Image Inventory & File Integrity Verification

| Metric | Annotated Tyre Image Dataset | TyreNet | Digital Images of Defective & Good Condition Tyres | Combined Public Corpus |
| :--- | :--- | :--- | :--- | :--- |
| **Total Files Discovered** | 446 | 1,699 (1 RAR + 1,698 JPG) | 1,856 | 4,001 |
| **Image Files** | 446 | 1,698 | 1,856 | 4,000 |
| **Valid Readable Images** | **445** | **1,698** | **1,856** | **3,999** |
| **Corrupt / Unreadable Images** | **1** (`0 KM\Tyre_img_09.jpg`) | **0** | **0** | **1** |
| **File Format Breakdown** | 100% JPEG (`.jpg` / `.JPG`) | 100% JPEG (`.jpg`) | 100% JPEG (`.jpg`) | 100% JPEG |
| **Non-Image Artifacts** | None | 1 nested RAR archive (`Tyre dataset.rar`) | None | 1 archive |

### Specific Corrupt File Analysis
- File path: `data/raw/tyre_wear_public/annotated_tyre_dataset/Annotated Tyre Image Dataset for Machine Learning-/0 KM/Tyre_img_09.jpg`
- Defect: Empty / invalid JPEG SOI header (`cv2.imread()` returned `None`). This corrupt file was quarantined and excluded from `public_dataset_manifest.csv`.

---

## 5. Label Taxonomy, Semantics & Class Distributions

### Label Summary Across Datasets

```mermaid
pie title Public Datasets Label Distribution (3,999 Valid Images)
    "TyreNet - Defective" : 866
    "TyreNet - Good" : 832
    "Defective/Good Tyres - defective" : 1028
    "Defective/Good Tyres - good" : 828
    "Annotated Tyre - Mileage Buckets (45 classes)" : 445
```

### Detailed Class Breakdowns

#### 1. TyreNet (1,698 images)
- `Defective`: 866 images (51.0%)
- `Good`: 832 images (49.0%)
- **Class Balance**: Exceptionally balanced (1:1.04 ratio).

#### 2. Digital Images of Defective and Good Condition Tyres (1,856 images)
- `defective`: 1,028 images (55.4%)
- `good`: 828 images (44.6%)
- **Class Balance**: Moderately balanced (1:1.24 ratio).

#### 3. Annotated Tyre Image Dataset (445 valid images across 45 discrete mileage folders)
- Folders represent odometer mileage accumulated on the vehicle:
  - Ultra-low mileage (`0 KM`, `100 KM`, `500 KM`, `1000 KM`, `1500 KM`, `2000 KM`): ~57 images
  - Moderate mileage (`4000 KM` to `28000 KM` in 19 discrete intervals): ~188 images
  - High mileage (`32000 KM` to `57197 KM` in 12 discrete intervals): ~120 images
  - Severe / end-of-life mileage (`60000 KM` to `113000 km` in 7 discrete intervals): ~80 images
- Each folder contains approximately 8 to 10 images.

---

### Critical Semantic Discrepancy: Defective vs. Worn

> [!WARNING]
> **Strict Scientific Warning**: Binary `Defective` labels in public datasets must **NEVER** be mapped to TreadVision's `Worn` class.
> 
> - **TreadVision `Worn` Semantics**: Progressive reduction of tread pattern groove depth across the crown contact patch caused by mechanical abrasion against road surfaces over cumulative distance. Classified into:
>   - `Good`: Tread depth > 5.5 mm (deep grooves, high void ratio).
>   - `Moderate`: Tread depth 3.0 mm – 5.5 mm (intermediate wear, intact major ribs).
>   - `Worn`: Tread depth < 3.0 mm (bald ribs, exposed Tread Wear Indicators [TWI], shallow micro-grooves).
> 
> - **Public Dataset `Defective` Semantics**: Acute structural failure or localized mechanical damage:
>   1. **Cuts and slices**: Foreign object penetration across the crown or sidewall.
>   2. **Bead tears**: Mechanical damage sustained during tyre mounting/dismounting with pneumatic levers.
>   3. **Sidewall bulges and impact breaks**: Internal carcass plies ruptured from pothole impacts.
>   4. **Punctures**: Embedded screws, nails, or road debris.
>   5. **Delamination / tread separation**: Belt separation under severe overheating or retread failure.
> 
> A brand-new tyre (`0 KM`, tread depth 8.0 mm) with a sidewall cut is **Defective**, but it is emphatically **NOT Worn**. Mapping `Defective` to `Worn` would introduce catastrophic label noise, destroying the morphological and edge-density features learned by TreadVision.

---

## 6. Dimensional Profiling & Aspect Ratio Analysis

| Dataset | Minimum Resolution | Maximum Resolution | Median Resolution | Aspect Ratio Range | Median Aspect Ratio | Geometry Profile |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Annotated Tyre Image Dataset** | 437 × 794 | 8,082 × 11,523 | **1,725 × 3,500** | 0.38 – 1.90 | **0.53** | Tall vertical/portrait smartphone crops; close-up framing |
| **TyreNet** | 1,100 × 1,100 | 2,268 × 2,268 | **2,250 × 2,250** | 1.00 – 1.00 | **1.00** | Standardized 1:1 square crops; pre-processed bounding boxes |
| **Digital Images of Defective & Good Condition Tyres** | 224 × 224 | 4,032 × 4,608 | **1,800 × 1,800** | 0.45 – 2.22 | **1.00** | High-resolution handheld mobile photography; variable framing |

### Visual Geometry Comparison
- **TyreNet**: Standardized square geometry minimizes preprocessing distortion when resized to TreadVision's standard `(512, 512)` input dimensions.
- **Annotated Tyre Image Dataset**: Strong portrait aspect ratio (0.53) results in horizontal stretching if resized directly without letterboxing/padding.
- **Defective and Good Tyres**: High-resolution captures contain extensive fine detail, but some images have extreme aspect ratios (down to 0.45 or up to 2.22) representing oblique tyre perspective shots.

---

## 7. Duplicate & Data Leakage Assessment

Automated duplication detection was executed using two complementary techniques:
1. **Exact Binary Duplication**: 256-bit cryptographic SHA-256 hash.
2. **Perceptual Near-Duplication**: 64-bit Average Hash (`aHash`) computed on resized 8×8 grayscale luminance representations.

| Dataset | Exact SHA-256 Duplicate Clusters | Exact Duplicate Files Affected | Perceptual Visual Duplicate Clusters | Potential Visual Duplicate Files Affected | Data Leakage Risk Level |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Annotated Tyre Image Dataset** | 3 clusters | 6 files | 5 clusters | 10 files | Moderate |
| **TyreNet** | 5 clusters | 10 files | 14 clusters | 29 files | Low-Moderate |
| **Digital Images of Defective & Good Condition Tyres** | 28 clusters | 56 files | 45 clusters | 99 files | **High** |
| **Total Public Corpus** | **36 clusters** | **72 files** | **64 clusters** | **138 files** | **Significant** |

### Data Leakage Findings & Risk Assessment
- In `defective_good_tyres`, 28 exact binary duplicate pairs exist, where identical images were saved with different file names or placed in different subdirectories.
- In `annotated_tyre_dataset`, duplicate files appear inside identical mileage folders (e.g., `Tyre_img_02.jpg` and `Tyre_img_10.JPG` in `28000 KM` have identical SHA-256 `c50c0f83...`).
- **Critical Recommendation**: If any subset of these datasets is ever used for benchmarking or fine-tuning, deduplication must be enforced upfront. Without deduplication, standard random cross-validation will suffer from test set contamination and artificially inflated performance metrics.

---

## 8. Visual Suitability for Forensic Tread & Wear Analysis

Visual inspections were performed across all generated contact sheets in `data/metadata/contact_sheets/`.

### 1. Camera Perspective & Viewing Angle
- **Forensic Tread Analysis Requirement**: Direct orthogonal / perpendicular angle (`90°` relative to the tread surface) across the full width of the contact patch.
- **Annotated Tyre Image Dataset**: **High Suitability**. Features tight, perpendicular close-ups of the tread surface, clearly capturing circumferential and lateral groove channels.
- **TyreNet**: **Moderate Suitability**. Approximately 60% of images capture perpendicular tread sections. The remaining 40% focus on sidewalls, bead rings, and oblique wheel assemblies to highlight structural tears.
- **Defective and Good Tyres**: **Low-Moderate Suitability**. Frequently captures wide-angle shots of the entire mounted wheel assembly on a vehicle or workshop floor, introducing significant perspective distortion and foreshortening of tread ribs.

### 2. Environmental Clutter & Occlusion
- **Workshop Backgrounds**: Mobile phone captures frequently contain background clutter: hydraulic jacks, tyre changing machines, concrete flooring, oily shop rags, and mechanic hands.
- **Pebble / Gravel Occlusion**: Tyres photographed in service bays contain small stones embedded in circumferential grooves. While realistic for crime-scene impressions, embedded debris distorts void-ratio and contour-area calculations unless handled by morphological opening filters.

### 3. Lighting & Specular Reflection
- Mobile phone flash photography creates strong specular highlights on smooth rubber blocks, occasionally overwhelming edge detection and creating spurious Sobel gradients.
- Ambient workshop fluorescent lighting produces non-uniform illumination gradients across the tyre circumference.

---

## 9. Metadata Availability, Vehicle Linkage & Physical Ground Truth

| Metadata Attribute | Annotated Tyre Image Dataset | TyreNet | Digital Images of Defective & Good Condition Tyres | Forensic Ideal |
| :--- | :--- | :--- | :--- | :--- |
| **Tyre Manufacturer** | Not recorded | Not recorded | Not recorded (partially visible on sidewall) | Mandatory |
| **Model / Commercial Name** | Not recorded | Not recorded | Not recorded | Mandatory |
| **Tyre Size (e.g. 195/65 R15)** | Not recorded | Not recorded | Not recorded | Mandatory |
| **Physical Tyre ID Tracking** | None (Cross-sectional) | None (Cross-sectional) | None (Cross-sectional) | Mandatory for wear tracking |
| **Measured Tread Depth (mm)** | **None** | **None** | **None** | **Mandatory (Depth gauge)** |
| **Cumulative Mileage** | **Yes (45 buckets: 0–113k km)** | None | None | Desirable |
| **Vehicle Make / Model** | Not recorded | Not recorded | Not recorded | Desirable |
| **Axle Position (Front / Rear)** | Not recorded | Not recorded | Not recorded | Desirable |

### Primary Deficiencies in Public Metadata
1. **Absence of Calibrated Physical Tread Depth**: None of the three datasets recorded ground-truth tread depth using a vernier caliper or depth gauge in millimeters. 
2. **Absence of Longitudinal Tracking**: Datasets represent cross-sectional snapshots of different tyres from different vehicles, rather than a single physical tyre tracked over its operating lifespan.
3. **Absence of Forensic Scale References**: None of the captures contain forensic scale markers (e.g., ABFO millimeter scales) necessary for real-world dimensional calibration.

---

## 10. TreadVision 31-D Image Processing Pipeline Compatibility

To verify real-world pipeline robustness, TreadVision's complete production pipeline—incorporating **Phase 3 Adaptive Canny edge detection** and **31-D feature fusion**—was executed against representative samples from each dataset.

### Pipeline Test Results

| Dataset | Sample Size | Successful 31-D Extractions | Pipeline Success Rate | Feature Vector Integrity | Edge Case Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Annotated Tyre Image Dataset** | 30 | 29 | **96.7%** | All 31 dimensions finite and valid | 1 failure due to extreme portrait aspect ratio crop |
| **TyreNet** | 30 | 30 | **100.0%** | All 31 dimensions finite and valid | Clean edge extraction on 1:1 square crops |
| **Defective and Good Tyres** | 30 | 30 | **100.0%** | All 31 dimensions finite and valid | Robust handling of workshop lighting variations |
| **Total Evaluated Sample** | **90** | **89** | **98.9%** | **Finite, non-null, 31-D float vectors** | **High operational robustness** |

### Feature Behavior on Real-World Photographs vs. Synthetic Renders
- **Phase 3 Adaptive Canny**: Correctly computed Otsu thresholds on grayscale luminance, scaling high/low thresholds dynamically. In real photographs with shadows, Adaptive Canny proved significantly superior to static-threshold Canny, preserving subtle groove boundaries.
- **Edge Density**: Real-world tyres exhibit higher edge density (`0.12 – 0.28`) compared to synthetic renders (`0.06 – 0.18`), driven by surface micro-textures, rubber siping, and sidewall lettering.
- **GLCM Contrast & Energy**: Real photographs have lower GLCM energy (`0.08 – 0.15`) due to surface roughness and particulate accumulation, compared to pristine synthetic renders (`0.18 – 0.32`).
- **Wear-Specific Groove Features**: The 6 wear features (wear index, groove area ratio, rib continuity, lateral groove ratio, perimeter-to-area ratio, void-to-tread ratio) successfully extracted valid numerical metrics across all valid test images without divide-by-zero or NaN exceptions.

---

## 11. Comparative 3-Dataset Evaluation Matrix

| Evaluation Dimension | 1. Annotated Tyre Image Dataset (`dfzbm2ktss`) | 2. TyreNet (`32b5vfj6tc`) | 3. Defective and Good Tyres (`bn7ch8tvyp`) |
| :--- | :--- | :--- | :--- |
| **Total Images** | 446 (445 valid, 1 corrupt) | 1,698 (100% valid) | 1,856 (100% valid) |
| **Primary Classes** | 45 discrete mileage intervals | Binary: `Good` (832), `Defective` (866) | Binary: `good` (828), `defective` (1,028) |
| **Image Resolution (Median)** | 1,725 × 3,500 (Portrait) | 2,250 × 2,250 (Square) | 1,800 × 1,800 (Square/Variable) |
| **Cryptographic Integrity** | Verified (`00f25acb...`) | Verified (`3c5c6e8a...`) | Verified (`897278a2...`) |
| **License** | CC BY 4.0 | CC BY 4.0 | CC BY 4.0 |
| **Tread Surface Focus** | **Very High** (Direct tread close-up) | **Moderate** (Mixed tread & sidewall) | **Moderate** (Whole wheel & tyre) |
| **Physical Depth Ground Truth** | None | None | None |
| **Suitability for 3-Class Wear Classification** | **Moderate** (Proxy via mileage) | **Unsuitable** (Binary defect focus) | **Unsuitable** (Binary defect focus) |
| **Suitability for Forensic Matching** | **High** (Fine groove detail) | **Moderate** (Cropped sections) | **Moderate** (Angle perspective issues) |
| **Pipeline Compatibility** | 96.7% (29/30) | 100% (30/30) | 100% (30/30) |
| **Recommended Project Role** | Continuous wear proxy & mileage regression benchmark | Out-of-distribution robustness & image quality benchmarking | Segmentation stress-testing against noisy backgrounds |

---

## 12. Scientific Recommendations & Strategic Integration Roadmap

### Why Direct Classifier Retraining Must NOT Be Performed
1. **Label Incompatibility**: TreadVision's classifier requires a 3-class target space (`Good`, `Moderate`, `Worn`) based on physical tread depth. Neither TyreNet nor Defective/Good Tyres provides 3-class wear labels; their binary labels reflect structural damage, not progressive wear. Retraining the Random Forest model on these labels would invalidate TreadVision's academic grounding.
2. **Missing Ground-Truth Depth**: No public dataset contains millimeter depth measurements. Replacing TreadVision's verified synthetic training set (where exact CAD ground-truth depth is known) with uncalibrated public photographs would degrade model interpretability.

### High-Value Strategic Integration Uses
1. **Out-of-Distribution (OOD) Robustness Benchmarking**:
   - Evaluate TreadVision's feature extractor against real-world lighting, reflections, and camera noise.
   - Test classifier confidence calibration: ensure the classifier flags ambiguous real-world damage as low confidence rather than producing false predictions.
2. **Segmentation & Preprocessing Stress-Testing**:
   - Utilize `defective_good_tyres` to benchmark Otsu thresholding and Adaptive Canny edge detection in the presence of complex background clutter (workshop floors, rims, brake calipers).
3. **Continuous Mileage Wear Correlation**:
   - Use `annotated_tyre_dataset` (45 mileage buckets) to analyze the empirical correlation between TreadVision's 6 wear features (e.g., `wear_index`, `groove_area_ratio`) and cumulative vehicle mileage ($R^2$ correlation analysis).
4. **Future Defect Detection Module Extension**:
   - In subsequent research phases, train an auxiliary binary defect detector using TyreNet to flag severe punctures, cuts, and bead damage alongside wear classification.

---

## 13. Audit Sign-off

- **Manifest Created**: [`data/metadata/public_dataset_manifest.csv`](file:///c:/Users/puru/Desktop/IP-Event/data/metadata/public_dataset_manifest.csv) (3,999 valid entries)
- **JSON Telemetry Created**: [`data/metadata/audit_summary.json`](file:///c:/Users/puru/Desktop/IP-Event/data/metadata/audit_summary.json)
- **Contact Sheets Generated**: [`data/metadata/contact_sheets/`](file:///c:/Users/puru/Desktop/IP-Event/data/metadata/contact_sheets/) (7 inspection sheets)
- **Acquisition Script Verified**: [`scripts/acquire_public_datasets.py`](file:///c:/Users/puru/Desktop/IP-Event/scripts/acquire_public_datasets.py)
- **Audit Script Verified**: [`scripts/audit_public_datasets.py`](file:///c:/Users/puru/Desktop/IP-Event/scripts/audit_public_datasets.py)
- **Live Database Untouched**: `data/database/treadvision.db` preserved intact.
- **Model Files Preserved**: `models/wear_classifier_rf.joblib` and `models/scaler.joblib` unchanged.
- **Git State**: Clean working tree; no commits or pushes executed.
