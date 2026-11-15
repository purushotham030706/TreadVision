# TreadVision — Public Real-World Tyre Datasets Acquisition & Reproduction Guide

This directory manages external, publicly available real-world tyre image datasets acquired to benchmark and evaluate TreadVision beyond synthetically generated tyre images.

---

## 1. Acquired Datasets Overview

| Dataset Key | Dataset Title | Authors / Institutions | Mendeley DOI | Official Licence | Total Images | Primary Classes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tyrenet` | **TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification** | Vamsi Sravanth Mahendrada, Murali Parameswaran | [10.17632/32b5vfj6tc.1](https://doi.org/10.17632/32b5vfj6tc.1) | CC BY 4.0 | 1,698 | `good` (832), `defective` (866) |
| `annotated_tyre_dataset` | **Annotated Tyre Image Dataset** | Sagnik Paul, Tanmay Dutta, Shreya Ghosh, Vatsal Garg, Soumadeep Roy | [10.17632/dfzbm2ktss.1](https://doi.org/10.17632/dfzbm2ktss.1) | CC BY 4.0 | 4,200+ | Defect subcategories & good tyres |
| `defective_good_tyres` | **Digital Images of Defective and Good Condition Tyres** | PATHMANABAN P, Abishek C, Kousik muthayala Sai, Karthick S, Aakash S (Velammal Eng. College) | [10.17632/bn7ch8tvyp.1](https://doi.org/10.17632/bn7ch8tvyp.1) | CC BY 4.0 | 1,854 | `Good` (826), `Defective` (1,028) |

---

## 2. Directory Structure

```
data/
  raw/
    tyre_wear_public/
      README.md                             # This documentation
      archives/                             # Preserved original ZIP/RAR archives
        tyrenet_32b5vfj6tc_v1.zip           # 1.89 GB (SHA-256: 3c5c6e8a...)
        annotated_tyre_dfzbm2ktss_v1.zip    # 788 MB  (SHA-256: 00f25acb...)
        defective_good_tyres_bn7ch8tvyp_v1.zip # 2.86 GB (SHA-256: 897278a2...)
      tyrenet/                              # Extracted TyreNet images & annotations
      annotated_tyre_dataset/               # Extracted Annotated Tyre images & bounding boxes
      defective_good_tyres/                 # Extracted Defective & Good tyre images
  metadata/
    public_dataset_manifest.csv             # Standardized per-image manifest
    public_dataset_audit.md                 # Scientific audit & compatibility report
    contact_sheets/                         # Visual inspection contact sheets
```

---

## 3. Reproduction & Automated Acquisition

To acquire and verify all three datasets directly from their official Mendeley Data endpoints:

```bash
# Execute the automated acquisition script
python scripts/acquire_public_datasets.py
```

To acquire a specific dataset individually:

```bash
python scripts/acquire_public_datasets.py annotated_tyre_dataset
python scripts/acquire_public_datasets.py tyrenet
python scripts/acquire_public_datasets.py defective_good_tyres
```

The script:
1. Resolves Mendeley's public download API (`/public-api/zip/{id}/download/{version}`) to signed storage endpoints.
2. Streams downloads with chunk verification and resume support.
3. Computes SHA-256 hashes and compares them to Mendeley's official published hashes.
4. Unpacks parent and nested archives (ZIP via Python `zipfile`, RAR via `bsdtar`).

---

## 4. Integrity Verification & Checksums

| Dataset Archive | Official Published SHA-256 | Uncompressed Format |
| :--- | :--- | :--- |
| `tyrenet_32b5vfj6tc_v1.zip` | `3c5c6e8a73a9831def2eb02017ee33e3efcf70d51a9f43fbcf265590eb49c184` | Nested RAR (`Tyre dataset.rar`, SHA-256 `d6a6946a...`) |
| `annotated_tyre_dfzbm2ktss_v1.zip` | `00f25acbf7a6d13980a5ef182520f5016ecf85b32d95495308c11f2507d795d9` | Nested ZIP (`Updated Tyre Dataset...zip`, SHA-256 `d4cc6ce7...`) |
| `defective_good_tyres_bn7ch8tvyp_v1.zip` | `897278a26d4df27889c87011337219ab46c862833b2b25815a3f3f87682c05d7` | Directory with 1,854 JPEG images in labeled subfolders |

---

## 5. Licensing and Attribution Requirements

All three datasets are published under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

### Required Citations:

1. **TyreNet**:
   > Mahendrada, Vamsi Sravanth; Parameswaran, Murali (2024), "TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification with Deep Learning Models", Mendeley Data, V1, doi: 10.17632/32b5vfj6tc.1

2. **Annotated Tyre Image Dataset**:
   > Paul, Sagnik; Dutta, Tanmay; Ghosh, Shreya; Garg, Vatsal; Roy, Soumadeep (2025), "Annotated Tyre Image Dataset", Mendeley Data, V1, doi: 10.17632/dfzbm2ktss.1

3. **Digital Images of Defective and Good Condition Tyres**:
   > PATHMANABAN P; Abishek C; Sai, Kousik muthayala; S, Karthick; S, Aakash (2023), "Digital images of defective and good condition tyres", Mendeley Data, V1, doi: 10.17632/bn7ch8tvyp.1

---

## 6. Scientific Suitability Matrix for TreadVision

| Dataset | Tread Visibility | Wear Measurement (Depth mm) | Three-Class Wear Suitability (`Good` / `Moderate` / `Worn`) | Forensic Matcher Suitability | Recommended Use in TreadVision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tyrenet` | Mixed (Tread + Sidewall) | None | **Low / Unsuitable for direct 3-class training** (Binary: `good` vs `defective`) | Moderate (Reference defect samples) | Out-of-distribution robustness & image quality benchmarking |
| `annotated_tyre_dataset` | High (Cropped bounding boxes) | None | **Moderate** (Contains localized tread wear / defect annotations) | High | Feature extraction validation & wear localization benchmarking |
| `defective_good_tyres` | Mixed (Full tyre / Angle shots) | None | **Low / Unsuitable for direct 3-class training** (Binary: `Good` vs `Defective`) | Moderate | Edge detection and Otsu/Canny segmentation stress-testing |

> [!WARNING]
> **Label Mapping Warning**: Under no circumstances should binary `Defective` labels be mapped automatically to TreadVision's `Worn` class. Public datasets catalogue punctures, sidewall bulges, bead tears, and cracks—none of which represent progressive tread depth wear.
