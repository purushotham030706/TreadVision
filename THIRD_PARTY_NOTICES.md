# Third-Party Notices & Open-Source Attribution

TreadVision builds upon established open-source Python packages, web fonts, public research datasets, and factual commercial tyre reference metadata. Original software code authored by Purushotham Mahesh (`Copyright © 2026 Purushotham Mahesh. All Rights Reserved.`) is governed separately by [`LICENSE`](LICENSE). Nothing in [`LICENSE`](LICENSE) overrides the upstream licenses or third-party intellectual property rights documented below.

---

## 1. Python Dependencies (`requirements.txt` & Environment Packages)

All package versions and licenses below were verified directly against installed distribution metadata (`importlib.metadata` and bundled `LICENSE` / `COPYING` files) in the active Python environment on **2026-12-05**.

### Core Application & Test Dependencies (`requirements.txt`)

| Package | Requirement | Verified Installed Version | Verified License | Verified Upstream Author / Copyright Notice | Attribution & Redistribution Obligations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `streamlit` | `>=1.30.0` | `1.64.0` | **Apache-2.0** | Snowflake Inc (`<hello@streamlit.io>`) *(declared in package metadata `License-Expression: Apache-2.0`; wheel metadata did not ship a standalone `LICENSE` text file)* | Retain Apache 2.0 notice and license text on redistribution; state changes if modified. |
| `opencv-python` | `>=4.8.0` | `5.0.0.93` | **Apache-2.0** | OpenCV Team; binary packaging `Copyright (c) Olli-Pekka Heinisuo` (`LICENSE.txt` / `LICENSE-3RD-PARTY.txt`) | Retain Apache 2.0 license and bundled OpenCV third-party notices on redistribution. |
| `numpy` | `>=1.24.0` | `2.5.3` | **BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0** | `Copyright (c) 2005-2025, NumPy Developers` (and bundled library notices such as `libdivide` `Copyright (C) 2010-2019 ridiculous_fish`) | Retain copyright notice, conditions, and disclaimer in source/binary distributions; no endorsement. |
| `pandas` | `>=2.0.0` | `3.0.6` | **BSD-3-Clause** | `Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team`; `Copyright (c) 2011-2026, Open source contributors` | Retain copyright notice, conditions, and disclaimer; no endorsement using copyright holder names. |
| `scikit-learn` | `>=1.3.0` | `1.9.1` | **BSD-3-Clause** | `Copyright (c) 2007-2026 The scikit-learn developers`; `Copyright (c) 2022 Consortium for Python Data API Standards` | Retain copyright notice, conditions, and disclaimer; no endorsement. |
| `scikit-image` | `>=0.21.0` | `0.26.0` | **BSD-3-Clause** *(with specific submodules under **BSD-2-Clause**)* | `Copyright: 2009-2022 the scikit-image team` (plus MIT/Broad Institute, Karel Zuiderveld 1994 CLAHE, Wisconsin-Madison/MPCBG notices in `LICENSE.txt`) | Retain full copyright & dual BSD-3-Clause / BSD-2-Clause attribution notices on redistribution. |
| `scipy` | `>=1.10.0` | `1.18.1` | **BSD-3-Clause** | `Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers` (and bundled notices e.g. Quansight-Labs 2018, Qhull) | Retain copyright notice, conditions, and disclaimer on source/binary redistribution. |
| `SQLAlchemy` | `>=2.0.0` | `2.1.2` | **MIT** | `Copyright 2005-2026 SQLAlchemy authors and contributors` (`Mike Bayer`) | Include copyright notice and MIT permission/disclaimer text in substantial copies. |
| `pillow` | `>=10.0.0` | `12.3.0` | **MIT-CMU** | `Copyright © 1997-2011 by Secret Labs AB`; `Copyright © 1995-2011 by Fredrik Lundh and contributors`; `Copyright © 2010 by Jeffrey 'Alex' Clark and contributors` | Retain MIT-CMU copyright notice and disclaimer in all copies/substantial portions. |
| `joblib` | `>=1.3.0` | `1.6.0` | **BSD-3-Clause** | `Copyright (c) 2008-2021, The joblib developers` (`Gael Varoquaux`) | Retain copyright notice, conditions, and disclaimer; no endorsement. |
| `pytest` | `>=7.0.0` | `9.1.1` | **MIT** | `Copyright (c) 2004 Holger Krekel and others` | Include copyright notice and MIT permission notice in substantial copies. |

### Additional Research, Reporting & Environment Packages Used Outside Core Runtime

| Package | Role in Repository | Verified Installed Version | Verified License | Verified Upstream Author / Copyright Notice | Attribution & Legal Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `shap` | TreeSHAP attribution scripts (`research/`) | `0.54.1` | **MIT** | `Copyright (c) 2018 Scott Lundberg` | Include copyright notice and MIT permission notice in copies. |
| `matplotlib` | Research figure plotting (`research/`, `scripts/`) | `3.11.2` | **Matplotlib License (PSF-based)** | John D. Hunter, Michael Droettboom & Matplotlib Development Team (`LICENSE`, `LICENSE_DEJAVU`, `LICENSE_STIX`) | Retain Matplotlib License notice and summary of any changes if redistributed. |
| `python-docx` | Academic `.docx` report generation (`scripts/`) | `1.2.0` | **MIT** | `Copyright (c) 2013 Steve Canny` | Include copyright notice and MIT permission notice. |
| `pywin32` | Optional Windows Word COM PDF export (`scripts/generate_three_reports.py`) | `312` | **PSF** *(package metadata)* with bundled **LGPL-2.1** (`license.txt`) and Scintilla/MAPI notices in wheel | `Copyright (c) 1994-2008, Mark Hammond`; bundled `LGPL 2.1` (`Free Software Foundation, Inc.`) | Not imported by runtime Streamlit app; optional Windows build helper only. LGPL-2.1 applies if redistributing bundled LGPL components. |
| `pytest-cov` | Mentioned in older README stack notes | *Not installed* | — | — | Do not treat as an active bundled dependency unless explicitly installed. |

---

## 2. Fonts & UI Styling Assets

- **Google Fonts (`IBM Plex Sans`, `IBM Plex Mono`, `Inter`)** loaded via CSS `@import` in [`app/ui/theme.py`](app/ui/theme.py): Released by IBM Corp. (`IBM Plex`) and Rasmus Andersson (`Inter`) under the **SIL Open Font License 1.1 (OFL-1.1)** via Google Fonts. Free for commercial and non-commercial use; font files themselves are not bundled in the repository.

---

## 3. External Datasets & Image Provenance

> [!IMPORTANT]
> Original TreadVision synthetic renders are limited solely to `data/raw/tyre_wear/`, `data/raw/tyre_wear_baseline/`, `data/raw/tyre_wear_unbiased/`, `data/raw/forensic/impressions/`, and `data/raw/forensic/reference_patterns/` (generated programmatically by `scripts/generate_demo_assets.py` and `scripts/legacy_generate_demo_assets.py`). All real-world public tyre image corpora below remain the copyrighted work of their respective dataset authors.

### 3.1 Verified Local Public Datasets (`data/raw/tyre_wear_public/`, gitignored)

| Dataset | Authors & Year | Repository / DOI | License | Commercial Use | Redistribution | Attribution & Adaptation Rules |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification with Deep Learning Models** | Vamsi Sravanth Mahendrada, Murali Parameswaran (2024) | Mendeley Data V1: [`10.17632/32b5vfj6tc.1`](https://doi.org/10.17632/32b5vfj6tc.1) | **CC BY 4.0** | Allowed | Allowed (with credit & license link) | Mandatory author attribution, link to CC BY 4.0 license, and indication of any modifications (`public_features_31d.csv` derives extracted 31-D vectors from these images). |
| **Annotated Tyre Image Dataset** | Sagnik Paul, Tanmay Dutta, Shreya Ghosh, Vatsal Garg, Soumadeep Roy (2025) | Mendeley Data V1: [`10.17632/dfzbm2ktss.1`](https://doi.org/10.17632/dfzbm2ktss.1) | **CC BY 4.0** | Allowed | Allowed (with credit & license link) | Mandatory author attribution, link to CC BY 4.0 license, and indication of modifications. One empty/corrupt file (`0 KM/Tyre_img_09.jpg`) excluded from `public_dataset_manifest.csv`. |
| **Digital Images of Defective and Good Condition Tyres** *(also re-hosted on Kaggle as "Tyre Quality Classification")* | PATHMANABAN P, Abishek C, Kousik muthayala Sai, Karthick S, Aakash S — Velammal Engineering College (2023) | Mendeley Data V1: [`10.17632/bn7ch8tvyp.1`](https://doi.org/10.17632/bn7ch8tvyp.1) | **CC BY 4.0** | Allowed | Allowed (with credit & license link) | Mandatory author attribution (`PATHMANABAN P et al., 2023`), CC BY 4.0 license notice, and indication of changes. Upstream Kaggle re-uploads inherit CC BY 4.0 when properly mirroring this source. |

#### Required Academic Citations for Mendeley Datasets
- Mahendrada, Vamsi Sravanth; Parameswaran, Murali (2024), *"TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification with Deep Learning Models"*, Mendeley Data, V1, DOI: `10.17632/32b5vfj6tc.1`.
- Paul, Sagnik; Dutta, Tanmay; Ghosh, Shreya; Garg, Vatsal; Roy, Soumadeep (2025), *"Annotated Tyre Image Dataset"*, Mendeley Data, V1, DOI: `10.17632/dfzbm2ktss.1`.
- PATHMANABAN P; Abishek C; Sai, Kousik muthayala; S, Karthick; S, Aakash (2023), *"Digital images of defective and good condition tyres"*, Mendeley Data, V1, DOI: `10.17632/bn7ch8tvyp.1`.

### 3.2 Unverified / Excluded External Sources Flagged During Audit

- **Roboflow Universe Tyre Defect Projects**: Older documentation (`README.md`) mentioned `data/raw/public_defect_dataset/` ("Kaggle / Roboflow web imagery"). Audit confirmed **no `data/raw/public_defect_dataset/` folder or Roboflow image archive exists on disk**. Roboflow Universe user uploads vary per workspace (`CC BY 4.0`, `MIT`, or public domain depending on uploader), and upstream photographer clearance is not guaranteed unless a specific Roboflow dataset URL and license are verified.
- **Unmatched Sample Upload (`evidence_uploads/`)**: One interactive upload (`85b8405d1a2b_image_2026-12-05_175929560.jpg`) in gitignored `data/raw/forensic/evidence_uploads/` has no documented upstream origin metadata and is kept strictly outside Git.
- **Official Tyre Manufacturer Websites (`data/catalogue/`)**: Commercial tyre catalogue metadata (`treadvision_india_catalogue.csv`, `verified_sizes.csv`) contains factual product names and dimensions referenced from official manufacturer India pages (`Michelin`, `Bridgestone`, `Continental`, `Goodyear`, `MRF`, `Apollo`) documented in `data/catalogue/source_tracking.csv`. **No manufacturer product images were bundled** (`image_path` left blank; `image_status = not_included` in `data/catalogue/image_manifest.csv`) because image redistribution terms could not be verified.

---

## 4. Third-Party Trademarks & Institutional Assets

- **Commercial Brand & Vehicle Trademarks**: Names such as *Michelin*, *Bridgestone*, *Continental*, *Goodyear*, *Pirelli*, *Hankook*, *MRF*, *Apollo*, and vehicle manufacturer/model names in `seed_data.py`, `data/catalogue/`, and `data/raw/forensic/` belong exclusively to their respective trademark owners and are used solely for academic identification and factual reference. No affiliation or endorsement is implied.
- **Institutional Marks**: JSS Science and Technology University / SJCE institutional logos referenced by private `.gitignore`d report generation templates remain the property of JSS Mahavidyapeetha / JSS STU and are excluded from the public repository.
