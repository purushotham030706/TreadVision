"""
TreadVision: Master Three-Subject Academic Report Generator
Generates three publication-grade academic project reports:
1. Image Processing and Computer Vision (IP) -> ip/TreadVision_IP_Report.docx & .pdf
2. Artificial Intelligence and Machine Learning (AI) -> ai/TreadVision_AI_Report.docx & .pdf
3. Database Management Systems (DBMS) -> dbms/TreadVision_DBMS_Report.docx & .pdf
"""
import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import win32com.client

from scripts.report_common import (
    build_preliminary_pages, add_page_number_to_run, format_paragraph
)
from scripts.report_chapters_common import (
    build_chapter_1, build_chapter_2, build_chapter_3, build_chapter_4,
    build_chapter_5, build_chapter_7, build_chapter_8, build_chapter_9,
    build_references, build_appendices
)
from scripts.report_ip_chapter6 import build_ip_chapter_6
from scripts.report_ai_chapter6 import build_ai_chapter_6
from scripts.report_dbms_chapter6 import build_dbms_chapter_6

BASE_DIR = Path(__file__).resolve().parent.parent

# Individual Author Configurations (Sole Author & Developer: Purushotham Mahesh)
TEAM_IP = [
    {
        "name": "Purushotham Mahesh",
        "usn": "01JST24UCS112",
        "role": "Sole Author & Lead Developer",
        "contrib": (
            "Conceived architecture; designed and implemented 10-stage classical DIP pipeline, 31-D feature extraction "
            "fusion engine, Random Forest wear classifier, multi-criteria forensic similarity matcher, optical robustness checks, and full platform integration."
        ),
    }
]

TEAM_AI = [
    {
        "name": "Purushotham Mahesh",
        "usn": "01JST24UCS112",
        "role": "Sole Author & Lead Developer",
        "contrib": (
            "Conceived architecture; engineered 31-D feature representation, designed StratifiedGroupKFold and LOCPO "
            "cross-validation pipelines, trained Random Forest classifier, executed edge-density shortcut audits, and authored TreeSHAP XAI analysis."
        ),
    }
]

TEAM_DBMS = [
    {
        "name": "Purushotham Mahesh",
        "usn": "01JST24UCS112",
        "role": "Sole Author & Lead Developer",
        "contrib": (
            "Conceived full relational schema and data architecture; implemented SQLAlchemy ORM models, SQLite triggers and analytical view, "
            "forensic evidence tracking, vehicle fitment catalogue integration, CSV deduplication importer, and ACID transaction tests."
        ),
    }
]

REPORTS_CONFIG = [
    {
        "key": "ip",
        "out_dir": BASE_DIR / "ip",
        "docx_name": "TreadVision_IP_Report.docx",
        "pdf_name": "TreadVision_IP_Report.pdf",
        "title": "TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence Using Image Processing and Computer Vision",
        "subject_short": "Computer Vision",
        "subject_long": "Image Processing and Computer Vision",
        "course_name": "Image Processing and Computer Vision",
        "course_code": "24CS551",
        "team": TEAM_IP,
        "abstract_p1": (
            "Tyre tread condition directly dictates vehicle braking distance and aquaplaning susceptibility. "
            "Simultaneously, tyre tread impressions left at crime scenes and traffic collisions provide critical physical trace evidence. "
            "This project presents TreadVision, an automated desktop engineering workstation that integrates classical Digital Image Processing (DIP), "
            "sample-efficient machine learning, and relational database systems to deliver objective tyre tread analysis, forensic pattern matching, "
            "and OEM vehicle fitment intelligence."
        ),
        "abstract_p2": (
            "From the computer vision perspective, the system establishes a deterministic 10-stage image-processing pipeline: "
            "aspect-ratio validation, area-based spatial resizing to 512x512, ITU-R BT.601 grayscale conversion, bilateral edge-preserving smoothing (d=9, sigma=75), "
            "Contrast Limited Adaptive Histogram Equalization (CLAHE), Otsu binarization, morphological closing (3x3), adaptive Canny edge detection, "
            "and second-order Gray-Level Co-occurrence Matrix (GLCM) statistical texture analysis. The vision engine extracts a unified 31-dimensional feature vector "
            "comprising 5 edge densities, 6 GLCM textures, 14 morphological shape/Hu moment descriptors, and 6 engineered wear-related image descriptors."
        ),
        "abstract_p3": (
            "The 31-D feature vector is classified via an ensemble Random Forest model, achieving 87.78% +/- 17.53% 5x4 Repeated Grouped CV accuracy and 94.44% (34/36) "
            "Leave-One-CAD-Pattern-Out (LOCPO) accuracy across 4 unseen CAD geometries, with zero critical safety misclassifications (0/12 Worn tyres classified as Good). "
            "For forensic investigations, a multi-criteria similarity metric fuses edge similarity (0.30), GLCM texture (0.25), contour shape (0.25), "
            "and ORB local keypoint score (0.20) to rank crime-scene impressions against 6 reference manufacturer patterns. The platform is backed by an "
            "ACID-compliant SQLite relational database (12 tables, 1 view, 2 triggers) and verified through 147 automated pytest tests across 18 modules."
        ),
        "keywords": "Digital Image Processing, Adaptive Canny, Bilateral Filtering, CLAHE, GLCM Texture, Hu Moments, Wear Classification, Forensic Tread Matching, Multi-Criteria Similarity.",
        "chapter6_title": "Image Processing and Computer Vision Technical Analysis",
        "fig6_1_title": "Visual Intermediate Representations Across Classical 10-Stage DIP Extraction",
        "fig6_2_title": "Multi-Criteria Forensic Tread Pattern Matching and Feature Distance Decomposition",
        "fig6_3_title": "Optical Perturbation Robustness Testing Under Controlled Environmental Shifts",
        "tbl6_1_title": "Engineered Wear-Related Image Descriptor Mathematical Formulations",
        "tbl6_2_title": "Controlled Optical Perturbation Robustness Testing Results",
        "tbl6_3_title": "Adaptive Canny Parameter Tuning and Dynamic Median Dispersion Metrics",
        "learning_outcomes": (
            "The project imparted rigorous practical competence in: (1) Designing deterministic multi-stage spatial and radiometric filtering pipelines; "
            "(2) Formulating mathematically invariant shape and texture descriptors (GLCM, Hu moments) for low-contrast elastomeric surfaces; "
            "(3) Calibrating adaptive dual-threshold hysteresis bounds for dynamic edge segmentation; and "
            "(4) Synthesizing multi-criteria distance formulations for forensic pattern comparison."
        ),
        "ch6_builder": build_ip_chapter_6
    },
    {
        "key": "ai",
        "out_dir": BASE_DIR / "ai",
        "docx_name": "TreadVision_AI_Report.docx",
        "pdf_name": "TreadVision_AI_Report.pdf",
        "final_copy_stem": "TreadVision_AI_Project_Report_Final",
        "title": "TreadVision: An Intelligent Tyre Tread Analysis, Forensic Matching and Vehicle Fitment System Using Machine Learning and Explainable AI",
        "subject_short": "Machine Learning & XAI",
        "subject_long": "Artificial Intelligence and Machine Learning",
        "course_name": "Artificial Intelligence and Machine Learning",
        "course_code": "24CS552",
        "team": TEAM_AI,
        "abstract_p1": (
            "Automated surface condition analysis in safety-critical automotive systems demands sample-efficient, "
            "auditable machine learning paradigms. Traditional deep convolutional neural networks require tens of thousands of physical samples "
            "and exhibit brittle failure modes under out-of-distribution geometric shifts. This report presents TreadVision, an intelligent "
            "tyre tread analysis and forensic intelligence platform engineered using classical digital image processing, group-aware machine learning, "
            "and game-theoretic Explainable AI (TreeSHAP)."
        ),
        "abstract_p2": (
            "A 31-dimensional engineered feature representation (edge, GLCM texture, shape/Hu moments, and 6 wear-related image descriptors) is classified by an "
            "ensemble Random Forest model (150 trees, max depth 10), outputting uncalibrated tree-vote fractions. To prevent multi-view data leakage, evaluation enforces "
            "physical-tyre-grouped protocols across 36 synthetic CAD renders (12 simulated tyres, 4 pattern families): 100.0% (9/9) primary holdout accuracy (where test pattern families also appear in training), "
            "87.78% +/- 17.53% 5x4 repeated grouped CV accuracy (20 correlated folds), and 94.44% (34/36, Wilson 95% CI [81.86%, 98.46%]) Leave-One-CAD-Pattern-Out (LOCPO) accuracy with 0/12 Worn-as-Good misclassifications. "
            "Direct 25-D vs 31-D benchmarking confirms the six additional descriptors did not improve RF generalization (94.44% LOCPO for both; 88.89% vs 87.78% CV)."
        ),
        "abstract_p3": (
            "Decision transparency on the production 150-tree RF is audited via TreeSHAP, mathematically validating the Efficiency Axiom (max reconstruction error 4.44e-16) "
            "and showing global decisions are dominated by morphological shape (38.32%), edge (21.70%), GLCM texture (19.99%), and Hu moments (15.47%), with 4.51% attributed to the 6 wear descriptors. "
            "An edge-density shortcut investigation shows that while Phase 1 eliminated several nuisance shortcuts, raw Canny(50,150) density still achieves 66.67% 1-D accuracy (group Spearman rho=-0.9461, p=0.0002) due to procedural sipe disappearance. "
            "Across all 4,035 synthetic and public images, the 31-D extractor achieved 100.0% valid extraction reliability, and the system passes 147 automated pytest tests across 18 modules."
        ),
        "keywords": "Machine Learning, Random Forest, StratifiedGroupKFold, Leave-One-CAD-Pattern-Out, TreeSHAP, Explainable AI (XAI), Shortcut Learning Audit, Continuous Learning, Forensic Pattern Retrieval.",
        "chapter6_title": "Artificial Intelligence and Machine Learning Technical Analysis",
        "fig6_1_title": "Production 150-Tree RF Global TreeSHAP Ranking and 5-Group Attribution Share",
        "fig6_2_title": "Directional TreeSHAP Beeswarm Plot Across Good and Worn Classes (Unbiased CAD Renders)",
        "fig6_3_title": "25-D vs 31-D Generalization Comparison (RF + Experimental SVM/KNN) and +6 Descriptor Share",
        "tbl6_1_title": "Leave-One-CAD-Pattern-Out (LOCPO) Pattern Generalization Breakdown",
        "tbl6_2_title": "Comparative Classifier Benchmarking (25-D vs 31-D across RF, SVM, and KNN)",
        "tbl6_3_title": "Edge-Density Shortcut Audit and Procedural Sipe-Removal Ablation Summary",
        "learning_outcomes": (
            "The project developed advanced competencies in: (1) Designing anti-leakage grouping protocols (StratifiedGroupKFold & LOCPO) for multi-view datasets; "
            "(2) Auditing shortcut learning and domain shift honestly across synthetic vs real-world imagery; "
            "(3) Formulating game-theoretic Shapley attributions (TreeSHAP) and separating uncalibrated vote fractions from statistical generalization accuracy; and "
            "(4) Engineering continuous learning ingestion pipelines with cryptographic deduplication and isolated candidate staging."
        ),
        "ch6_builder": build_ai_chapter_6
    },
    {
        "key": "dbms",
        "out_dir": BASE_DIR / "dbms",
        "docx_name": "TreadVision_DBMS_Report.docx",
        "pdf_name": "TreadVision_DBMS_Report.pdf",
        "final_copy_stem": "TreadVision_DBMS_Project_Report_Final",
        "title": "TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence Using Relational Database Management Systems",
        "subject_short": "Relational DBMS",
        "subject_long": "Database Management Systems",
        "course_name": "Database Management Systems",
        "course_code": "24CS553",
        "team": TEAM_DBMS,
        "abstract_p1": (
            "Forensic evidence tracking, commercial automotive component catalogues, and computer vision feature repositories demand strict "
            "transactional guarantees, referential integrity, and rigorous normalisation. This report presents the persistence architecture of TreadVision, "
            "an intelligent tyre tread inspection and forensic intelligence platform powered by an embedded, serverless SQLite 3 relational database "
            "managed through the SQLAlchemy Object-Relational Mapping (ORM) framework."
        ),
        "abstract_p2": (
            "The live relational schema in data/database/treadvision.db comprises 12 relational tables (90 tyres, 6 reference tread patterns, 19 tyre sizes, 7 vehicles, 21 fitments, 6 tread feature records, 10 investigations, 34 evidence images, 34 evidence feature vectors, 34 matching runs, 170 match results, and 36 wear dataset records), "
            "1 analytical reporting view (v_investigation_summaries), and 2 SQLite BEFORE INSERT / BEFORE UPDATE triggers enforcing cross-table run-to-evidence consistency. "
            "Referential integrity is enforced via PRAGMA foreign_keys = ON, utilizing ON DELETE CASCADE across evidentiary hierarchies and "
            "ON DELETE RESTRICT on investigations -> evidence_images and tread_patterns -> match_results."
        ),
        "abstract_p3": (
            "Declarative domain CHECK constraints enforce valid investigation statuses ('Active', 'Under Review', 'Closed', 'Archived'), positive image dimensions, "
            "rank bounds (>= 1), similarity score bounds [0.0, 100.0], and case-tolerant wear classes. SHA-256 checksums track evidence files while unique sample_id and record_hash keys "
            "prevent duplicate dataset ingestion. ACID transaction boundaries, trigger validation, view queries, and schema self-healing are verified across 23 dedicated forensic DBMS tests "
            "and 4 core DB tests within the 147-test automated pytest suite."
        ),
        "keywords": "Relational Database Management, SQLite 3, SQLAlchemy ORM, Normalization & BCNF, Referential Integrity, SQLite Triggers, Domain Constraints, ACID Transactions, Analytical SQL Views.",
        "chapter6_title": "Database Management Systems Technical Analysis",
        "fig6_1_title": "TreadVision Relational Entity-Relationship Diagram (12 Tables, 1 View, 2 Triggers)",
        "fig6_2_title": "Analytical SQL View (v_investigation_summaries) Multi-Table Join and Subquery Path",
        "fig6_3_title": "ACID Transaction Lifecycle, Composite Foreign Keys, and Trigger Rollback Flow",
        "tbl6_1_title": "Comprehensive 12-Table Relational Schema Specifications, Row Counts, and Constraints",
        "tbl6_2_title": "Referential Integrity Policies, Composite Keys, and Trigger Actions",
        "tbl6_3_title": "Formal Database Normalisation Progression Analysis (1NF to BCNF)",
        "learning_outcomes": (
            "The project provided comprehensive mastery of: (1) Designing normalized multi-entity relational schemas verified against live SQLite DDL; "
            "(2) Configuring fine-grained referential integrity policies (CASCADE vs. RESTRICT), composite FKs, triggers, and domain CHECK constraints; "
            "(3) Managing object-relational mapping lifecycles and thread-local session pools via SQLAlchemy; and "
            "(4) Validating ACID transactional atomicity, analytical SQL views, and content-hashed CSV dataset ingestion."
        ),
        "ch6_builder": build_dbms_chapter_6
    }
]

def generate_report(config: dict):
    """Generate a single publication-grade academic report docx."""
    print(f"\n=======================================================")
    print(f"Generating Report: {config['docx_name']}")
    print(f"Output Directory : {config['out_dir']}")
    print(f"Author Profile   : {len(config['team'])} individual author")
    print(f"=======================================================")

    config["out_dir"].mkdir(parents=True, exist_ok=True)
    assets_dir = config["out_dir"] / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    doc = docx.Document()
    
    # Page setup: Margins Top 1.0", Bottom 1.0", Left 1.25", Right 1.0"
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        
        # Configure footer with dynamic page numbering
        footer = section.footer
        p_ftr = footer.paragraphs[0]
        p_ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        format_paragraph(p_ftr, space_before=0, space_after=0)
        r_f1 = p_ftr.add_run(f"TreadVision: {config['subject_short']} Report | Page ")
        r_f1.font.name = "Times New Roman"
        r_f1.font.size = Pt(9)
        r_f1.font.italic = True
        r_f1.font.color.rgb = RGBColor(148, 163, 184)
        add_page_number_to_run(p_ftr.add_run())

    # Build Preliminary Pages
    build_preliminary_pages(doc, config, assets_dir)

    # Build Chapters
    build_chapter_1(doc, config)
    doc.add_page_break()

    build_chapter_2(doc)
    doc.add_page_break()

    build_chapter_3(doc)
    doc.add_page_break()

    build_chapter_4(doc, assets_dir)
    doc.add_page_break()

    build_chapter_5(doc, assets_dir)
    doc.add_page_break()

    # Subject-Specific Chapter 6
    config["ch6_builder"](doc, assets_dir)
    doc.add_page_break()

    build_chapter_7(doc, assets_dir)
    doc.add_page_break()

    build_chapter_8(doc)
    doc.add_page_break()

    build_chapter_9(doc, config)
    doc.add_page_break()

    build_references(doc)
    doc.add_page_break()

    build_appendices(doc)

    docx_path = config["out_dir"] / config["docx_name"]
    doc.save(str(docx_path))
    print(f"Saved DOCX successfully: {docx_path}")

    # Convert to PDF via Word COM Automation
    pdf_path = config["out_dir"] / config["pdf_name"]
    page_count = convert_docx_to_pdf(docx_path, pdf_path)

    # Also copy final deliverables to repository root when configured
    final_stem = config.get("final_copy_stem")
    if final_stem:
        import shutil
        shutil.copy2(docx_path, BASE_DIR / f"{final_stem}.docx")
        shutil.copy2(pdf_path, BASE_DIR / f"{final_stem}.pdf")
        print(f"Copied final deliverable to root: {final_stem}.docx & .pdf")

    return docx_path, pdf_path, page_count

def convert_docx_to_pdf(docx_path: Path, pdf_path: Path) -> int:
    """Convert DOCX to PDF using native Microsoft Word COM automation and return page count."""
    print(f"Exporting to PDF via Word COM: {pdf_path.name}...")
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path.resolve()))
        # wdFormatPDF = 17
        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
        page_count = doc.ComputeStatistics(2)  # wdStatisticPages = 2
        doc.Close(SaveChanges=False)
        print(f"PDF Generated successfully: {pdf_path.name} (Total Pages: {page_count})")
        return page_count
    finally:
        word.Quit()

def main():
    results = []
    for cfg in REPORTS_CONFIG:
        d_p, p_p, pg_cnt = generate_report(cfg)
        results.append((cfg["subject_short"], d_p, p_p, pg_cnt))

    print("\n=======================================================")
    print("ALL THREE ACADEMIC REPORTS GENERATED SUCCESSFULLY!")
    print("=======================================================")
    for subj, d_p, p_p, pg_cnt in results:
        print(f"- {subj}:")
        print(f"  DOCX: {d_p} ({d_p.stat().st_size / 1024 / 1024:.2f} MB)")
        print(f"  PDF : {p_p} ({p_p.stat().st_size / 1024 / 1024:.2f} MB) | Pages: {pg_cnt}")

if __name__ == "__main__":
    main()
