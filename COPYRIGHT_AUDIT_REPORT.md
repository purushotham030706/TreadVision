# TreadVision — Ownership, Attribution, Copyright & Licensing Audit Report

**Audit Date:** December 5, 2026  
**Branch:** `audit-fixes` *(no commits, pushes, or Git history rewrites executed)*  
**Subject / Sole Author:** Purushotham Mahesh (`01JST24UCS112`)  
**Verification Run:** `pytest -v` -> **`147 passed, 3 warnings in 52.51s`** (`0` failures, `0` skipped)

---

## 1. Executive Summary & Authorship Verification

1. **Git Authorship Verification (`git shortlog -s -n -e --all`)**:
   - All **14 / 14 commits** in repository history (`bb9ad21` through `34a8071`) were authored exclusively by `Purushotham <purushothambm2006@gmail.com>`.
   - Zero commits, PRs, code comments, or module headers authored by `Gaurang Luthra`, `Aditya G`, `Shaurya Kumar`, or `Sahithya` exist in core application code (`app/`), tests (`tests/`), research scripts (`research/`), or model artifacts (`models/`).
   - Previously listed student collaborator names in README, overview docs, presentation notes, and report-generation scripts were presentation/academic template entries rather than verified code/asset contributors. Those inaccurate team listings have been removed and replaced with individual authorship under **Purushotham Mahesh**, without altering or rewriting Git history.
2. **Licensing Architecture**:
   - Created [`LICENSE`](LICENSE) (`Copyright © 2026 Purushotham Mahesh. All Rights Reserved.`) protecting **Original Materials** authored by Purushotham Mahesh while explicitly excluding third-party open-source packages, external datasets (`CC BY 4.0`), UI web fonts (`SIL OFL-1.1`), and commercial tyre/vehicle trademarks.
   - Created [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) documenting verified versions, upstream licenses, required copyright notices, and external dataset attribution obligations.

---

## 2. Files Created & Modified During This Audit

> **Functional Code Preservation**: Zero modifications were made during this audit to `app/`, `tests/`, `models/`, `models_baseline/`, `models_legacy_25d/`, `results/`, `data/database/treadvision.db`, raw image datasets, ML algorithms, DIP pipelines, or reported metrics. *(Note: Pre-existing uncommitted diffs in `app/` and `tests/test_accuracy_consistency.py` from an earlier accuracy-consistency session prior to this audit were left untouched.)*

### Created Files
- [`LICENSE`](LICENSE) — Proprietary software license (`Copyright © 2026 Purushotham Mahesh. All Rights Reserved.`) with explicit third-party exclusions.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — Verified dependency versions/licenses, copyright notices, web font notice, external dataset DOIs/licenses, and trademark disclaimers.
- [`COPYRIGHT_AUDIT_REPORT.md`](COPYRIGHT_AUDIT_REPORT.md) — This complete audit record.

### Updated Tracked Documentation & Reports
- [`README.md`](README.md) — Replaced `Academic Project` license badge with Proprietary (`All Rights Reserved`) badge linking [`LICENSE`](LICENSE); replaced Section 14 team listing (`Gaurang Luthra`, `Aditya G`, `Shaurya Kumar`) with individual author attribution, copyright notice, and third-party acknowledgements; corrected Section 8 & tree listing from nonexistent `data/raw/public_defect_dataset/` ("Kaggle / Roboflow") to `data/raw/tyre_wear_public/` (Mendeley Data, `CC BY 4.0`).
- [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) — Updated License metadata line; replaced Section 13 5-person team table (including `Sahithya`) with sole author attribution (`Purushotham Mahesh`), factual faculty guidance distinction, and license/notice links.
- [`FINAL_AUDIT_SUMMARY.md`](FINAL_AUDIT_SUMMARY.md) — Removed group allocation / 4-member table (`Gaurang Luthra`, `Aditya G`, `Shaurya Kumar`), updated authorship summary to sole author `Purushotham Mahesh`, and corrected TyreNet reference citation (`Khan et al.` -> `Mahendrada & Parameswaran, 2024`).
- [`data/metadata/public_dataset_audit.md`](data/metadata/public_dataset_audit.md) — Replaced `TreadVision Research & Machine Learning Team` auditor attribution with `Purushotham Mahesh`.
- [`reports/ai_ml/phase3/phase3_1/phase3_1_feature_importance_report.md`](reports/ai_ml/phase3/phase3_1/phase3_1_feature_importance_report.md), [`reports/ai_ml/phase3/phase3_1_audit/phase3_1_interpretability_validation_report.md`](reports/ai_ml/phase3/phase3_1_audit/phase3_1_interpretability_validation_report.md), and [`reports/ai_ml/phase3/phase3_2/phase3_2_shap_explainability_report.md`](reports/ai_ml/phase3/phase3_2/phase3_2_shap_explainability_report.md) — Updated report footer attribution from `TreadVision AI/ML Research Team` to `Purushotham Mahesh`.

### Updated Scripts & Untracked Presentation / Report Deliverables
- [`scripts/acquire_public_datasets.py`](scripts/acquire_public_datasets.py) — Changed header `Author: TreadVision Team` to `Author: Purushotham Mahesh`.
- [`scripts/generate_three_reports.py`](scripts/generate_three_reports.py) & [`scripts/report_common.py`](scripts/report_common.py) — Replaced `TEAM_IP` / `TEAM_AI` / `TEAM_DBMS` multi-student lists (`Gaurang Luthra`, `Aditya G`, `Shaurya Kumar`, `Sahithya`), plural declaration text (`"We..."`), and `"Group Photograph"` / `"Team Member Roles"` sections with individual authorship (`Purushotham Mahesh`, `01JST24UCS112`).
- [`scripts/report_chapters_common.py`](scripts/report_chapters_common.py) — Corrected Reference citation from `Khan, M. A., et al. (2023). TyreNet... IEEE Access` to verified `Mahendrada, V. S., & Parameswaran, M. (2024)... Mendeley Data, V1, DOI: 10.17632/32b5vfj6tc.1`.
- [`scripts/generate_final_report_docx.py`](scripts/generate_final_report_docx.py), [`scripts/generate_presentation_pptx.py`](scripts/generate_presentation_pptx.py), [`scripts/update_toc.py`](scripts/update_toc.py), [`scripts/apply_final_corrections.py`](scripts/apply_final_corrections.py), [`scripts/adjust_team.py`](scripts/adjust_team.py), [`scripts/fit_team_p6.py`](scripts/fit_team_p6.py) — Removed all group/team member lists, misattributed TyreNet citation (`Khan, S. A. et al.`), `"Team-Designed"` wording, and `"open-source"` project claim.
- Regenerated / updated local deliverables (all outside `app/` runtime): [`AI_Presentation_Speaker_Notes.md`](AI_Presentation_Speaker_Notes.md), [`AI_TreadVision_Presentation_Final.pptx`](AI_TreadVision_Presentation_Final.pptx), `AI_TreadVision_Presentation_Final.pdf`, `presentation/TreadVision_Final_Presentation.pptx`, `ip/TreadVision_IP_Report.*`, `ai/TreadVision_AI_Report.*`, `dbms/TreadVision_DBMS_Report.*`, `TreadVision_AI_Project_Report_Final.*`, and `TreadVision_DBMS_Project_Report_Final.*`.

---

## 3. Dependency & Software License Verification

Verified against installed `importlib.metadata` distributions and wheel `LICENSE` / `COPYING` files on **2026-12-05**:

| Package | `requirements.txt` Spec | Installed Version | Verified License | Upstream Copyright / Author Verified |
| :--- | :--- | :--- | :--- | :--- |
| `streamlit` | `>=1.30.0` | `1.64.0` | **Apache-2.0** | `Snowflake Inc <hello@streamlit.io>` *(via `License-Expression: Apache-2.0`; no separate `LICENSE` file in wheel)* |
| `opencv-python` | `>=4.8.0` | `5.0.0.93` | **Apache-2.0** | OpenCV Team; `Copyright (c) Olli-Pekka Heinisuo` |
| `numpy` | `>=1.24.0` | `2.5.3` | **BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0** | `Copyright (c) 2005-2025, NumPy Developers` (+ bundled subcomponents) |
| `pandas` | `>=2.0.0` | `3.0.6` | **BSD-3-Clause** | `AQR Capital Management, LLC / Lambda Foundry / PyData` & `Open source contributors` |
| `scikit-learn` | `>=1.3.0` | `1.9.1` | **BSD-3-Clause** | `Copyright (c) 2007-2026 The scikit-learn developers` |
| `scikit-image` | `>=0.21.0` | `0.26.0` | **BSD-3-Clause** (+ **BSD-2-Clause** submodules) | `Copyright: 2009-2022 the scikit-image team` (+ MIT, Zuiderveld, Wisconsin notices) |
| `scipy` | `>=1.10.0` | `1.18.1` | **BSD-3-Clause** | `Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers` |
| `SQLAlchemy` | `>=2.0.0` | `2.1.2` | **MIT** | `Copyright 2005-2026 SQLAlchemy authors and contributors` |
| `pillow` | `>=10.0.0` | `12.3.0` | **MIT-CMU** | `Secret Labs AB`, `Fredrik Lundh`, `Jeffrey 'Alex' Clark` |
| `joblib` | `>=1.3.0` | `1.6.0` | **BSD-3-Clause** | `Copyright (c) 2008-2021, The joblib developers` |
| `pytest` | `>=7.0.0` | `9.1.1` | **MIT** | `Copyright (c) 2004 Holger Krekel and others` |
| `shap` *(research)* | — | `0.54.1` | **MIT** | `Copyright (c) 2018 Scott Lundberg` |
| `matplotlib` *(research)* | — | `3.11.2` | **Matplotlib License (PSF-based)** | John D. Hunter, Michael Droettboom, Matplotlib Dev Team |
| `python-docx` *(scripts)* | — | `1.2.0` | **MIT** | `Copyright (c) 2013 Steve Canny` |
| `pywin32` *(optional COM)* | — | `312` | **PSF** *(metadata)*; includes bundled **LGPL-2.1** (`license.txt`) | `Mark Hammond`; `Free Software Foundation, Inc.` |
| `pytest-cov` *(listed in README tech stack)* | — | *Not installed* | — | Flagged as optional CLI dev tool not present in active env |

- **UI Web Fonts (`app/ui/theme.py`)**: Google Fonts CSS `@import` loads `IBM Plex Sans`, `IBM Plex Mono`, and `Inter` (licensed upstream under **SIL OFL-1.1**).

---

## 4. Dataset, Catalogue & Asset Licensing Findings

1. **Original Synthetic CAD & Forensic Demo Renders** (`data/raw/tyre_wear/`, `tyre_wear_baseline/`, `tyre_wear_unbiased/`, `forensic/impressions/`, `forensic/reference_patterns/`):
   - Programmatically rendered by custom Python scripts (`scripts/generate_demo_assets.py`, `scripts/legacy_generate_demo_assets.py`). Original code and outputs belong to Purushotham Mahesh, subject to third-party brand/model nomenclature belonging to respective manufacturers.
2. **External Public Tyre Image Datasets (`data/raw/tyre_wear_public/`, gitignored)** + Derived Feature Cache (`data/features/public_features_31d.csv`):
   - **TyreNet** (`10.17632/32b5vfj6tc.1`, 1,698 images) — **Mahendrada & Parameswaran (2024)**, **CC BY 4.0**. Commercial use, redistribution, and adaptation allowed with mandatory attribution and change notice.
   - **Annotated Tyre Image Dataset** (`10.17632/dfzbm2ktss.1`, 446 images) — **Paul, Dutta, Ghosh, Garg, Roy (2025)**, **CC BY 4.0**. Same terms.
   - **Digital Images of Defective and Good Condition Tyres** (`10.17632/bn7ch8tvyp.1`, 1,856 images) — **Pathmanaban P et al. (2023)**, **CC BY 4.0**. Also re-hosted on Kaggle as *"Tyre Quality Classification"* under **CC BY 4.0** (same upstream dataset).
   - **Roboflow "Tyre Defect" & `public_defect_dataset/`**: Earlier `README.md` referenced `data/raw/public_defect_dataset/` ("Kaggle / Roboflow"), which **does not exist** in the workspace. Roboflow Universe user uploads depend on per-project uploader licensing (typically CC BY 4.0 or MIT, sometimes without verified photographer clearance) and are **not** used in this codebase.
3. **Commercial Tyre Catalogue (`data/catalogue/*.csv`, `data/database/treadvision.db`, `app/database/seed_data.py`)**:
   - Product names, dimensions, and URLs are factual metadata collected from official India OEM pages (`source_tracking.csv`); **zero OEM photographs** are redistributed (`image_status = not_included` in `image_manifest.csv`). Brand and vehicle names remain trademarks of their respective owners.

---

## 5. Ownership Uncertainties & Flagged Items

1. **Archived Historical Submission Directory (`_backup_superseded_submissions/`)**: Gitignored legacy backup folder (`21` files) intentionally left unmodified so historical archives are not mutated; it still contains old multi-student submission drafts and should never be published or distributed.
2. **Unmatched Interactive Evidence Upload (`data/raw/forensic/evidence_uploads/85b8405d1a2b_image_2026-12-05_175929560.jpg`)**: One local interactive upload added on `2026-12-05 17:59` has no recorded upstream source/license metadata. It is gitignored and excluded from Git, but should be cleared before sharing any local DB/upload snapshot.
3. **Academic Faculty Advice & Institutional Templates**: Faculty guidance names (`Dr. Trisiladevi C. Nagavi`, `Prof. B. S. Shankara`, `Dr. Srinath S.`, `Dr. C. Nataraju`) and SJCE / JSS STU affiliation remain in academic report/overview headers as factual academic supervision/institution context; faculty members are advisors, not code authors. Any JSS STU logo files inside private local `ip/`/`ai/`/`dbms/` asset folders remain institutional property and are excluded from Git.
4. **Absence of Signed External IP Releases**: Academic reports previously listed student collaborators' USNs for institutional presentation formatting. No written contributor agreements or copyright transfers exist; factual Git commit authorship (`14/14` commits by Purushotham Mahesh) supports sole software authorship, though administrative institutional rules on student coursework vary by university policy.

---

## 6. Remaining Legal & Compliance Risks

1. **CC BY 4.0 Attribution on Derived Feature CSV (`data/features/public_features_31d.csv`)**: Because `public_features_31d.csv` and `data/metadata/public_dataset_manifest.csv` are tracked outputs derived from CC BY 4.0 Mendeley datasets, redistributing the repository **must retain** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) (crediting all three Mendeley dataset author teams and noting feature extraction modifications).
2. **`pywin32` Bundled LGPL-2.1 Components**: If the repository were ever packaged into a standalone binary Windows distribution including `pywin32` instead of core `requirements.txt`, LGPL-2.1 relinking/source-availability obligations would apply to its LGPL components; omitting `pywin32` from `requirements.txt` avoids this in standard runtime deployment.
3. **Trademark Nominative Use**: Manufacturer and vehicle names in UI dropdowns, seed records, and catalogue CSVs must remain strictly factual without implying OEM endorsement or warranty.
4. **Repository Git History**: Per instructions, Git commit history was **not** rewritten (`34a8071` and prior commits on `origin` still reflect earlier historical `README.md` / `PROJECT_OVERVIEW.md` snapshots).

---

## 7. Verification Performed (Post-Edit)

1. **Repository-Wide Text Search**: Scanned all `.py`, `.md`, `.txt`, `.json`, `.csv`, `.yaml`, `.yml`, `.ini`, `.cfg`, `.toml`, `.html` files across the workspace (excluding `.git`, `.venv`, `__pycache__`, `.pytest_cache`, `data/raw/tyre_wear_public/`, and `_backup_superseded_submissions/`) for `Gaurang`, `Luthra`, `Aditya`, `Shaurya`, `Sahithya`, their USNs, `TreadVision Team`, `AI/ML Research Team`, `Team-Designed`, `Team Photograph`, `Group Photograph`, and `Khan, M. A.` / `Khan, S. A.`. Result: **`0` remaining matches**.
2. **Binary Deliverable XML Inspection**: Inspected extracted XML inside `TreadVision_AI_Project_Report_Final.docx`, `TreadVision_DBMS_Project_Report_Final.docx`, `AI_TreadVision_Presentation_Final.pptx`, `presentation/TreadVision_Final_Presentation.pptx`, `ip/TreadVision_IP_Report.docx`, `ai/TreadVision_AI_Report.docx`, and `dbms/TreadVision_DBMS_Report.docx`. Result: **`[]` (`0` occurrences)** of the four non-author names or USNs.
3. **Full Test Suite (`pytest -v`)**: Ran across all 18 test modules -> **`147 passed, 3 warnings in 52.51s`** (no test regressions; the 3 expected `ConstantInputWarning` warnings come from `research/shap_explainability.py:252`).
4. **Git State**: Verified no commits or pushes were executed during this audit.
