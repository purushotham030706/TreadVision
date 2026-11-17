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

# Team Configurations
TEAM_IP = [
    {
        "name": "Purushotham Mahesh",
        "usn": "01JST24UCS112",
        "role": "Project Lead & Lead Developer",
        "contrib": "Conceived architecture; developed 10-stage classical DIP pipeline, 31-D feature extraction fusion engine, Random Forest wear classification model, TreeSHAP game-theoretic explainability, and full platform integration."
    },
    {
        "name": "Gaurang Luthra",
        "usn": "01JST24UCS039",
        "role": "Computer Vision & Image Processing Engineer",
        "contrib": "Assisted with classical vision pipeline verification, bilateral filter and CLAHE parameter tuning, adaptive Canny edge boundary validation, and image preprocessing robustness testing."
    },
    {
        "name": "Shaurya Kumar",
        "usn": "02JST24UCS101",
        "role": "Database & Backend Developer",
        "contrib": "Assisted with relational schema implementation, vehicle fitment reference catalog population, and forensic pattern retrieval SQL query optimization."
    },
    {
        "name": "Aditya G",
        "usn": "02JST24UCS005",
        "role": "Testing & Quality Assurance Engineer",
        "contrib": "Assisted with comprehensive test suite verification (116 tests), controlled optical perturbation robustness logging, and pipeline edge-case evaluation."
    }
]

TEAM_AI = [
    {
        "name": "Purushotham Mahesh",
        "usn": "01JST24UCS112",
        "role": "Project Lead & Lead Developer",
        "contrib": "Conceived architecture; engineered 31-D feature representation, designed StratifiedGroupKFold and LOCPO cross-validation pipelines, trained Random Forest production classifier, and authored TreeSHAP explainability engine."
    },
    {
        "name": "Gaurang Luthra",
        "usn": "01JST24UCS039",
        "role": "Machine Learning & Evaluation Engineer",
        "contrib": "Assisted with classifier benchmarking (SVM and KNN), confusion matrix analysis, cross-validation metrics auditing, and held-out permutation feature importance verification."
    },
    {
        "name": "Sahithya",
        "usn": "01JST24UCS128",
        "role": "AI Research & Data Systems Engineer",
        "contrib": "Assisted with synthetic CAD dataset structuring, public defect benchmark data audit, feature correlation analysis, and model artifact staging validation."
    }
]

TEAM_DBMS = [
    {
        "name": "Purushotham Mahesh",
        "usn": "01JST24UCS112",
        "role": "Project Lead & Lead Developer",
        "contrib": "Conceived full relational schema and data architecture; implemented SQLAlchemy ORM models, forensic evidence tracking, multi-table vehicle fitment relationships, and ACID transaction workflows."
    },
    {
        "name": "Gaurang Luthra",
        "usn": "01JST24UCS039",
        "role": "Data Architect & Systems Engineer",
        "contrib": "Assisted with relational schema normalization verification (1NF to BCNF), foreign key constraint validation, analytical SQL view construction, and query execution profiling."
    },
    {
        "name": "Sahithya",
        "usn": "01JST24UCS128",
        "role": "Database Developer & Quality Assurance Engineer",
        "contrib": "Assisted with SQLite database integrity testing, transaction atomic rollback verification, CSV dataset ingestion schema checking, and catalogue seeding verification."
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
            "aspect-ratio validation, area-based spatial resizing to 256x256, ITU-R BT.601 grayscale conversion, bilateral edge-preserving smoothing (d=9, sigma=75), "
            "Contrast Limited Adaptive Histogram Equalization (CLAHE), Otsu binarization, morphological closing, adaptive Canny edge detection, "
            "and second-order Gray-Level Co-occurrence Matrix (GLCM) statistical texture analysis. The vision engine extracts a unified 31-dimensional feature vector "
            "comprising 5 edge densities, 6 GLCM textures, 14 morphological shape moments, and 6 bespoke physical wear descriptors."
        ),
        "abstract_p3": (
            "The 31-D feature vector is classified via an ensemble Random Forest model, achieving 91.67% Stratified Group CV accuracy and 94.44% "
            "Leave-One-CAD-Pattern-Out (LOCPO) accuracy across unseen CAD geometries, with zero critical safety misclassifications (0/12 Worn tyres classified as Good). "
            "For forensic investigations, a multi-criteria similarity metric fuses edge correlation (0.50), GLCM texture (0.30), contour shape (0.20), "
            "and ORB keypoint descriptor distance to rank crime-scene impressions against manufacturer reference patterns. The platform is backed by an "
            "ACID-compliant SQLite relational database (11 tables) and verified through 116 automated pytest tests."
        ),
        "keywords": "Digital Image Processing, Adaptive Canny, Bilateral Filtering, CLAHE, GLCM Texture, Hu Moments, Wear Classification, Forensic Tread Matching, Multi-Criteria Similarity.",
        "chapter6_title": "Image Processing and Computer Vision Technical Analysis",
        "fig6_1_title": "Visual Intermediate Representations Across Classical 10-Stage DIP Extraction",
        "fig6_2_title": "Multi-Criteria Forensic Tread Pattern Matching and Feature Distance Decomposition",
        "fig6_3_title": "Optical Perturbation Robustness Testing Under Controlled Environmental Shifts",
        "tbl6_1_title": "Physical Wear-Specific Feature Mathematical Formulations",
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
        "title": "TreadVision: An Intelligent Tyre Tread Analysis, Forensic Matching and Vehicle Fitment System Using Machine Learning and Explainable AI",
        "subject_short": "Machine Learning & XAI",
        "subject_long": "Artificial Intelligence and Machine Learning",
        "course_name": "Artificial Intelligence and Machine Learning",
        "course_code": "24CS552",
        "team": TEAM_AI,
        "abstract_p1": (
            "Automated surface defect and wear classification in safety-critical automotive systems demands sample-efficient, "
            "auditable machine learning paradigms. Traditional deep convolutional neural networks require tens of thousands of physical samples "
            "and exhibit catastrophic failure modes under out-of-distribution geometric shifts. This report presents TreadVision, an intelligent "
            "tyre tread analysis and forensic intelligence platform engineered using classical digital image processing, group-aware machine learning, "
            "and game-theoretic Explainable AI (TreeSHAP)."
        ),
        "abstract_p2": (
            "A calibrated 31-dimensional feature representation (edge, GLCM texture, shape moments, and physical wear metrics) is mapped to an "
            "ensemble Random Forest classifier (150 trees, max depth 10). To prevent multi-view data leakage, evaluation enforces StratifiedGroupKFold "
            "cross-validation (k=3) partitioned strictly by physical tyre entity (train_tyres INTERSECT test_tyres = EMPTY_SET). Out-of-distribution "
            "pattern generalisation is audited via Leave-One-CAD-Pattern-Out (LOCPO) cross-validation holding out complete CAD families, "
            "achieving 94.44% mean generalisation accuracy with zero safety-critical false negatives."
        ),
        "abstract_p3": (
            "Decision transparency is audited via TreeSHAP, mathematically validating the game-theoretic Efficiency Axiom (reconstruction error < 3.2e-16). "
            "Class-specific attributions confirm monotonic physical wear behavior, proving that domain wear features account for 26.3% of global decisions. "
            "An exhaustive architectural analysis demonstrates why classical Random Forest is technically superior to deep neural networks on compact cohorts. "
            "The system includes a continuous learning CSV ingestion pipeline with content-based cryptographic deduplication and candidate model staging, "
            "verified through 116 automated unit and integration tests."
        ),
        "keywords": "Machine Learning, Random Forest, StratifiedGroupKFold, Leave-One-CAD-Pattern-Out, TreeSHAP, Explainable AI (XAI), Efficiency Axiom, Continuous Learning, Forensic Pattern Retrieval.",
        "chapter6_title": "Artificial Intelligence and Machine Learning Technical Analysis",
        "fig6_1_title": "Global SHAP Feature Importance Ranking Across All 31 Features and Three Wear Classes",
        "fig6_2_title": "SHAP Beeswarm Plot Illustrating Feature Value Impact on Model Decision Logic",
        "fig6_3_title": "Comparative Attribution Analysis Proving Mathematical Necessity of 31-D Wear Descriptors",
        "tbl6_1_title": "Leave-One-CAD-Pattern-Out (LOCPO) Pattern Generalization Breakdown",
        "tbl6_2_title": "Comparative Classifier Benchmarking (Random Forest vs. SVM vs. KNN)",
        "tbl6_3_title": "Top 10 Features Ranked by Held-Out Permutation Importance and Mean Absolute SHAP",
        "learning_outcomes": (
            "The project developed advanced competencies in: (1) Designing anti-leakage grouping protocols (StratifiedGroupKFold) for multi-view datasets; "
            "(2) Auditing out-of-distribution generalisation via Leave-One-Group-Out (LOCPO) testing; "
            "(3) Formulating game-theoretic Shapley attributions (TreeSHAP) and verifying axiomatic efficiency; and "
            "(4) Engineering continuous learning ingestion pipelines with cryptographic deduplication and isolated model staging."
        ),
        "ch6_builder": build_ai_chapter_6
    },
    {
        "key": "dbms",
        "out_dir": BASE_DIR / "dbms",
        "docx_name": "TreadVision_DBMS_Report.docx",
        "pdf_name": "TreadVision_DBMS_Report.pdf",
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
            "The relational schema is decomposed into 11 relational tables and 1 analytical reporting view, satisfying Boyce-Codd Normal Form (BCNF). "
            "The schema models tyres, geometric tread patterns, dimensional sizes, OEM vehicle fitments, precomputed 31-D computer vision feature caches, "
            "forensic case dossiers, physical evidence images, extracted descriptors, candidate match results, and dynamic machine learning datasets. "
            "Referential integrity is strictly enforced via PRAGMA foreign_keys = ON, utilizing ON DELETE CASCADE across evidentiary hierarchies and "
            "ON DELETE RESTRICT across commercial catalogue associations to eliminate data loss and orphan records."
        ),
        "abstract_p3": (
            "Declarative domain CHECK constraints enforce valid case statuses and similarity score bounds [0.0, 1.0]. Cryptographic SHA-256 checksums "
            "guarantee evidentiary chain-of-custody permanence. Full ACID compliance is verified through automated transaction rollback unit tests, "
            "proving zero database corruption under unhandled exceptions. The architecture features an analytical view (v_investigation_summaries) "
            "and a CSV Dataset Ingestion pipeline with content-based cryptographic deduplication, fully verified across 25 dedicated DBMS tests and 116 system-wide tests."
        ),
        "keywords": "Relational Database Management, SQLite 3, SQLAlchemy ORM, BCNF Normalisation, Referential Integrity, Cascading Deletes, Domain Constraints, ACID Transactions, Analytical SQL Views.",
        "chapter6_title": "Database Management Systems Technical Analysis",
        "fig6_1_title": "TreadVision Relational Entity-Relationship (ER) Diagram Illustrating All 11 Entities and Relationships",
        "fig6_2_title": "Analytical SQL View Execution Flow and Multi-Table Join Paths",
        "fig6_3_title": "Transaction Lifecycle and Atomic Rollback Workflow Under Constraint Violations",
        "tbl6_1_title": "Comprehensive Relational Table Specifications and Constraints",
        "tbl6_2_title": "Referential Integrity Actions and Foreign Key Cascade Rules",
        "tbl6_3_title": "Formal Database Normalisation Progression Analysis (1NF to BCNF)",
        "learning_outcomes": (
            "The project provided comprehensive mastery of: (1) Designing normalized multi-entity relational schemas (BCNF) for complex engineering domains; "
            "(2) Configuring fine-grained referential integrity policies (CASCADE vs. RESTRICT) and domain CHECK constraints; "
            "(3) Managing object-relational mapping lifecycles and thread-local session pools via SQLAlchemy; and "
            "(4) Validating ACID transactional atomicity, write-ahead logging concurrency, and analytical SQL views."
        ),
        "ch6_builder": build_dbms_chapter_6
    }
]

def generate_report(config: dict):
    """Generate a single publication-grade academic report docx."""
    print(f"\n=======================================================")
    print(f"Generating Report: {config['docx_name']}")
    print(f"Output Directory : {config['out_dir']}")
    print(f"Team Members     : {len(config['team'])} members")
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
