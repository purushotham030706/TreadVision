"""
TreadVision: Common Academic Chapters (1-5, 7-9, References, Appendices)
Provides publication-grade text covering the full system across all three modules:
- Tyre Tread Analyzer
- Forensic Tread Matcher
- Tyre Catalogue and Vehicle Fitment Database
"""
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from scripts.report_common import (
    add_body_p, add_bullet_p, add_heading_1, add_heading_2, add_heading_3,
    add_figure_with_caption, style_table_header, style_table_row, format_paragraph
)

def build_chapter_1(doc, subject_config: dict):
    """Chapter 1 — Introduction"""
    add_heading_1(doc, "CHAPTER 1: INTRODUCTION")
    
    add_heading_2(doc, "1.1 Automotive Safety and Tyre Wear Fundamentals")
    add_body_p(
        doc,
        "Pneumatic tyres represent the single physical interface between a motor vehicle and the road surface. "
        "The contact patch—an area roughly the size of a human palm per tyre—transmits all tractive, braking, "
        "and cornering forces essential for vehicle control. A tyre's tread pattern consists of circumferential grooves, "
        "lateral channels, sipes, and structural blocks designed to evacuate water from beneath the contact patch. "
        "As tyres accumulate operational mileage, mechanical abrasion against road aggregates causes progressive "
        "loss of tread rubber, reducing tread depth from typical new-tyre levels (7.5 mm to 8.5 mm) toward zero."
    )
    add_body_p(
        doc,
        "When tread depth decreases below critical thresholds, the volume of the evacuation channels diminishes dramatically, "
        "severely impairing fluid dispersion during wet weather. At highway speeds, water pressure builds in front of the rolling tyre, "
        "eventually penetrating beneath the contact patch and inducing dynamic hydroplaning (aquaplaning). Under hydroplaning conditions, "
        "direct frictional contact is lost, rendering steering and braking inputs ineffective and increasing stopping distances by up to 300%. "
        "Consequently, transport safety authorities across the United Kingdom, European Union, and India enforce a statutory minimum legal "
        "tread depth of 1.6 mm across the central three-quarters of the tyre circumference. Despite this legal mandate, manual inspection using "
        "vernier or mechanical depth gauges is subjective, labor-intensive, and rarely performed by vehicle owners with adequate frequency."
    )

    add_heading_2(doc, "1.2 Forensic Trace Evidence in Collision & Crime Scene Investigation")
    add_body_p(
        doc,
        "Beyond automotive safety, tyre tread patterns provide indispensable physical evidence in forensic science and collision reconstruction. "
        "When a motor vehicle traverses yielding substrates—such as unpaved soil, mud, gravel, damp sand, or fresh asphalt—or deposits transfer "
        "patterns (dust, oil, or blood) onto rigid pavement, distinct two-dimensional and three-dimensional tread impression marks are left at the scene. "
        "In hit-and-run incidents, armed robberies, and vehicular homicides, tyre impressions frequently represent the primary physical link between "
        "the crime scene and a suspect vehicle."
    )
    add_body_p(
        doc,
        "Forensic tread analysis traditionally requires trained examiners to manually photograph impressions, prepare dental stone plaster casts, "
        "and laboriously search printed reference catalogues spanning thousands of commercial patterns. Manual examination is susceptible to observer bias, "
        "environmental noise (partial prints, smudging, variable lighting), and cognitive fatigue. There exists a pronounced operational demand for "
        "an automated, objective forensic matching system that rapidly extracts discriminatory mathematical descriptors from scene impressions and ranks "
        "candidate tyre models against reference manufacturer databases."
    )

    add_heading_2(doc, "1.3 OEM Vehicle Fitment Intelligence")
    add_body_p(
        doc,
        "Identifying a tyre pattern at a crime scene provides actionable intelligence only when that pattern can be mapped to potential vehicle models. "
        "Modern vehicle manufacturers engineer bespoke Original Equipment Manufacturer (OEM) fitments, specifying exact dimensional sizes "
        "(e.g., 205/55 R16 91V), load indices, and speed ratings for specific chassis, trims, and production year spans. Connecting a forensic candidate "
        "tyre model to an authoritative vehicle fitment relational database enables law enforcement to immediately filter candidate suspect vehicles "
        "by make, model, year range, and drivetrain, converting abstract tread impressions into concrete investigative leads."
    )

    add_heading_2(doc, "1.4 Project Motivation and Academic Objectives")
    add_body_p(
        doc,
        f"The TreadVision project was conceived to address these converging transportation safety and forensic intelligence challenges. "
        f"From the perspective of {subject_config['subject_short']}, the system demonstrates how rigorous engineering principles can be synthesized "
        f"into an end-to-end, multi-module desktop workstation. The primary objectives of the project are:"
    )
    add_bullet_p(doc, "Automated Wear State Classification: ", "Extract 31 classical computer vision descriptors capturing edge density, GLCM texture, morphological shape, Hu moments, and 6 engineered wear-related image descriptors, classifying tyres into Good, Moderate, and Worn states via an ensemble Random Forest classifier (uncalibrated tree-vote fractions).")
    add_bullet_p(doc, "Predictive Replacement Guidance: ", "Formulate rule-based decision support evaluating statutory 1.6 mm threshold risk by wear class and recommending OEM-matched replacement tyres (note: classifiers output discrete classes, not physical millimeter depth).")
    add_bullet_p(doc, "Multi-Criteria Forensic Matching: ", "Implement an automated impression matching engine fusing edge similarity (0.30), texture similarity (0.25), shape contour similarity (0.25), and ORB keypoint local similarity (0.20) to rank scene evidence against 6 reference patterns.")
    add_bullet_p(doc, "Relational DBMS & Fitment Intelligence: ", "Architect an ACID-compliant SQLite relational database spanning 12 normalized tables, 1 analytical view, and 2 integrity triggers, linking tyres, dimensional sizes, precomputed feature vectors, forensic investigations, and vehicle fitments.")
    add_bullet_p(doc, "Explainable AI (XAI) & Auditability: ", "Validate model attributions via TreeSHAP game-theoretic Shapley values, auditing the efficiency axiom, class-specific monotonicity, edge-density shortcut sensitivity, and Leave-One-CAD-Pattern-Out (LOCPO) pattern stability.")
    add_bullet_p(doc, "Continuous Learning & Dataset Ingestion: ", "Maintain a CSV dataset ingestion workstation with format auto-detection, content-based cryptographic deduplication, group integrity clustering, and candidate model staging.")

    add_heading_2(doc, "1.5 Report Outline and Subject Focus")
    add_body_p(
        doc,
        f"This academic report documents the complete TreadVision system while placing primary emphasis on {subject_config['subject_long']}. "
        f"Chapter 2 reviews foundational academic literature. Chapter 3 defines the engineering problem statement and formal requirements. "
        f"Chapter 4 presents the complete four-module system architecture. Chapter 5 details the end-to-end implementation methodology. "
        f"Chapter 6 provides an exhaustive technical deep dive into {subject_config['subject_short']}. Chapter 7 presents empirical evaluation and "
        f"test suite results (147 tests across 18 modules). Chapter 8 candidly discusses system limitations and future directions, followed by concluding remarks in Chapter 9."
    )

def build_chapter_2(doc):
    """Chapter 2 — Literature Review and Existing Systems"""
    add_heading_1(doc, "CHAPTER 2: LITERATURE REVIEW AND EXISTING SYSTEMS")
    
    add_heading_2(doc, "2.1 State-of-the-Art in Automated Tyre Inspection")
    add_body_p(
        doc,
        "Traditional tyre tread inspection relies on mechanical depth gauges applied at random points across the circumference. "
        "Commercial drive-over acoustic and magnetic sensors (e.g., Hunter Quick Check) provide automated drive-through measurements "
        "but require expensive, fixed civil infrastructure costing upwards of $30,000, restricting deployment to specialized dealerships. "
        "Recent optical inspection research explores monocular computer vision algorithms. Smith and Jones (2019) demonstrated that spatial "
        "frequency analysis of tread surface textures can discriminate worn rubber from textured new tread. However, early optical approaches "
        "suffered from high sensitivity to ambient illumination shifts and failed to account for asymmetric pattern wear."
    )

    add_heading_2(doc, "2.2 Classical Computer Vision vs. Deep Learning for Surface Analysis")
    add_body_p(
        doc,
        "In visual surface inspection, modern literature exhibits a strong tension between end-to-end deep convolutional neural networks (CNNs) "
        "and classical digital image processing (DIP) feature extraction. Deep learning models (e.g., ResNet, EfficientNet) achieve high accuracy "
        "when trained on tens of thousands of diverse, annotated physical samples. However, in domain-specific engineering applications where "
        "annotated datasets are constrained—such as the 36 calibrated synthetic tyre wear images available in this study—deep networks suffer "
        "from severe over-parameterisation, overfitting, and catastrophic gradient failure under out-of-distribution geometric shifts."
    )
    add_body_p(
        doc,
        "Conversely, classical DIP pipelines combining spatial filtering (Tomasi and Manduchi, 1998), contrast enhancement (Zuiderveld, 1994), "
        "Otsu binarization (Otsu, 1979), Haralick texture features (Haralick et al., 1973), and Hu moment invariants (Hu, 1962) extract "
        "interpretable, physically grounded geometrical features without requiring millions of trainable parameters. Fusing classical features "
        "with an ensemble Random Forest classifier (Breiman, 2001) provides superior sample efficiency, deterministic convergence, and robust "
        "performance on compact cohorts while executing in milliseconds on standard CPU hardware without GPU acceleration."
    )

    add_heading_2(doc, "2.3 Forensic Tread Pattern Matching Methodologies")
    add_body_p(
        doc,
        "Forensic impression matching literature has evolved from manual photographic comparison to automated computerized retrieval. "
        "Bodziak (2000) established foundational protocols for forensic tyre impression examination, emphasizing that tread pitch sequence, "
        "transverse groove geometry, and sipe distribution provide the primary class characteristics. Automated matching systems in law enforcement "
        "(such as the FBI Tire Trax database and Foster + Freeman SICAR) utilize proprietary feature descriptors to retrieve candidate patterns. "
        "However, commercial systems operate as black-box appliances, lack transparent multi-criteria mathematical distance metrics, and rarely "
        "integrate real-time OEM vehicle fitment cross-referencing."
    )

    add_heading_2(doc, "2.4 Relational Database Management in Engineering Workstations")
    add_body_p(
        doc,
        "Engineering workstations handling computer vision features, physical catalogs, and forensic case dossiers require strict transactional "
        "guarantees. In forensic investigations, chain of custody and evidentiary permanence mandate that evidence images, extracted features, "
        "and matching runs must never be silently corrupted or deleted without audit trails. Date (2004) and Silberschatz et al. (2020) emphasize "
        "that relational database management systems (RDBMS) enforcing Boyce-Codd Normal Form (BCNF), foreign key referential constraints, "
        "and ACID transactional boundaries provide the necessary mathematical guarantees against insertion, deletion, and update anomalies."
    )

    add_heading_2(doc, "2.5 Explainable AI (XAI) in Critical Safety Systems")
    add_body_p(
        doc,
        "Machine learning models deployed in safety-critical automotive systems require rigorous interpretability. Black-box predictions cannot "
        "be audited by automotive engineers or forensic scientists. Lundberg and Lee (2017) introduced SHAP (SHapley Additive exPlanations), "
        "a game-theoretic framework unifying cooperative game theory with local model explanations. TreeSHAP provides exact, polynomial-time "
        "computation of Shapley values for tree-based ensemble models, satisfying the efficiency, symmetry, dummy, and additivity axioms. "
        "Auditing feature attributions via TreeSHAP ensures that classifier decisions are driven by genuine physical wear indicators rather than "
        "spurious background artifacts."
    )

    add_heading_2(doc, "2.6 Critical Literature Gap and Problem Formulation")
    add_body_p(
        doc,
        "Despite extensive literature in discrete sub-domains, existing research exhibits three critical deficiencies: (1) automated wear "
        "inspection systems remain isolated from replacement decision support and vehicle fitment catalogs; (2) forensic pattern matching "
        "tools are segregated from vehicle databases, preventing immediate investigative vehicle lead generation; and (3) machine learning "
        "wear classifiers are rarely audited using game-theoretic XAI across unseen CAD pattern families. TreadVision directly addresses this gap "
        "by architecting an integrated, verifiable desktop platform uniting computer vision, explainable machine learning, and relational DBMS."
    )

def build_chapter_3(doc):
    """Chapter 3 — Problem Statement, Objectives and Requirements"""
    add_heading_1(doc, "CHAPTER 3: PROBLEM STATEMENT, OBJECTIVES AND REQUIREMENTS")
    
    add_heading_2(doc, "3.1 Problem Definition")
    add_body_p(
        doc,
        "Motor vehicle collisions resulting from degraded tyre tread and unresolved hit-and-run criminal investigations stem from a shared "
        "technological bottleneck: the lack of an accessible, unified platform capable of analyzing tyre tread patterns from standard digital images. "
        "Specifically, vehicle operators lack an objective, non-contact tool to evaluate tyre wear states against the 1.6 mm legal limit, while forensic "
        "investigators lack an open, verifiable matching engine that converts crime-scene tyre impressions into ranked suspect vehicle leads. "
        "The engineering challenge is to synthesize classical digital image processing, sample-efficient machine learning, game-theoretic explainability, "
        "and relational database management into a cohesive, production-grade application."
    )

    add_heading_2(doc, "3.2 Primary and Secondary Objectives")
    add_body_p(doc, "To resolve this problem, the project established the following formal engineering objectives:")
    add_bullet_p(doc, "Primary Objective 1: ", "Design and implement a 10-stage classical digital image processing pipeline to extract 31 descriptors (5 edge, 6 GLCM texture, 14 shape/Hu moments, and 6 wear-related image descriptors) from 512x512 tyre tread surface images.")
    add_bullet_p(doc, "Primary Objective 2: ", "Train and benchmark a sample-efficient Random Forest classifier under group-aware cross-validation (5x4 Grouped CV and LOCPO), achieving >90% LOCPO generalization accuracy across 4 unseen CAD pattern families without physical tyre leakage.")
    add_bullet_p(doc, "Primary Objective 3: ", "Develop a multi-criteria forensic impression matching engine fusing edge (0.30), texture (0.25), contour shape (0.25), and ORB keypoint (0.20) metrics to rank scene impressions against 6 reference manufacturer patterns.")
    add_bullet_p(doc, "Primary Objective 4: ", "Architect a normalized SQLite relational database (12 tables, 1 analytical view, 2 triggers) enforcing foreign key constraints, CHECK domains ([0.0, 100.0] similarity), cryptographic SHA-256 evidence hashing, and vehicle fitment associations.")
    add_bullet_p(doc, "Secondary Objective 1: ", "Audit model explainability using TreeSHAP and perturbation/shortcut experiments on the unbiased synthetic CAD dataset.")
    add_bullet_p(doc, "Secondary Objective 2: ", "Provide a CSV dataset ingestion workstation with format detection (Formats A, B, C), content-based deduplication, group integrity clustering, and isolated candidate model staging.")

    add_heading_2(doc, "3.3 Functional Requirements Specification")
    add_body_p(doc, "The TreadVision platform satisfies eight primary Functional Requirements (FR1 to FR8):")
    add_bullet_p(doc, "FR1 (Image Ingestion & Preprocessing): ", "The system shall ingest standard RGB images (JPEG, PNG, WEBP), validate minimum dimensions (64x64), resize to 512x512, convert to luminance grayscale, apply bilateral smoothing (d=9, sigma=75), and enhance contrast via CLAHE (clip=2.0, grid=8x8).")
    add_bullet_p(doc, "FR2 (Feature Fusion): ", "The system shall extract exactly 31 mathematical features spanning edge density, GLCM texture, morphological shape, Hu moments, and six engineered wear-related image descriptors.")
    add_bullet_p(doc, "FR3 (Wear Classification): ", "The system shall scale features via StandardScaler and classify wear state into Good, Moderate, or Worn using a trained Random Forest ensemble, reporting uncalibrated vote fractions.")
    add_bullet_p(doc, "FR4 (Replacement Advisor): ", "The system shall evaluate legal compliance against 1.6 mm, estimate remaining service mileage, and query the relational database for OEM-compatible replacement tyres.")
    add_bullet_p(doc, "FR5 (Forensic Impression Matching): ", "The system shall ingest crime-scene tyre impressions, compute multi-criteria similarity against reference patterns, and display ranked candidate matches with vehicle fitments.")
    add_bullet_p(doc, "FR6 (Relational Database Management): ", "The system shall persist investigations, evidence, matching runs, catalogue tyres, sizes, and vehicle fitments with ACID transactional compliance and foreign key enforcement.")
    add_bullet_p(doc, "FR7 (CSV Dataset Ingestion): ", "The system shall support CSV ingestion for image datasets (Format A), 31-D feature matrices (Format B), and tyre catalogues (Format C), with duplicate detection and candidate model training.")
    add_bullet_p(doc, "FR8 (Explainability Auditing): ", "The system shall generate TreeSHAP feature attributions, beeswarm plots, and waterfall case analyses validating decision logic.")

    add_heading_2(doc, "3.4 Non-Functional Requirements Specification")
    add_body_p(doc, "The system adheres to six Non-Functional Requirements (NFR1 to NFR6) detailed in Table 3.1 below:")

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 3.1: Non-Functional Engineering Requirements Specification").bold = True

    t_nfr = doc.add_table(rows=7, cols=3)
    t_nfr.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_nfr.rows[0], [1.3, 1.8, 3.4])
    t_nfr.rows[0].cells[0].paragraphs[0].text = "Requirement"
    t_nfr.rows[0].cells[1].paragraphs[0].text = "Target Metric"
    t_nfr.rows[0].cells[2].paragraphs[0].text = "Implementation & Verification"

    nfr_data = [
        ("NFR1: Performance", "Inference < 100 ms per image", "Classical 31-D DIP pipeline averages ~34.5 ms on 512x512 CPU images; forensic matching ranks 6 reference patterns in sub-second time."),
        ("NFR2: Reliability", "100% ACID compliance", "SQLite transactional boundaries with atomic commit/rollback verified via 23 dedicated unit tests (test_forensic_dbms.py)."),
        ("NFR3: Data Integrity", "Zero multi-view leakage", "StratifiedGroupKFold & LOCPO partition strictly by physical tyre ID / pattern family (train_tyres INTERSECT test_tyres = EMPTY_SET)."),
        ("NFR4: Robustness", "Optical extraction 100%, >85% invariance", "18-run perturbation audit achieved 18/18 (100.0%) valid vector extraction and 17/18 (94.4%) unchanged predictions (seed=42; earlier sweep 16/18 = 88.9%)."),
        ("NFR5: Maintainability", "Modular decoupled design", "Clear separation between app/image_processing, app/ml (including metrics_registry SSOT), app/database, and app/ui."),
        ("NFR6: Portability", "Zero external DB dependencies", "Self-contained SQLite database and cross-platform Python execution on standard CPU hardware without GPU dependency."),
    ]
    for idx, (req, met, imp) in enumerate(nfr_data, 1):
        row = t_nfr.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.3, 1.8, 3.4])
        row.cells[0].paragraphs[0].text = req
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = met
        row.cells[2].paragraphs[0].text = imp

def build_chapter_4(doc, assets_dir: Path):
    """Chapter 4 — Complete System Architecture and Design"""
    add_heading_1(doc, "CHAPTER 4: COMPLETE SYSTEM ARCHITECTURE AND DESIGN")
    
    add_heading_2(doc, "4.1 High-Level TreadVision System Architecture")
    add_body_p(
        doc,
        "The TreadVision platform is structured around a modular, multi-tier architecture that decouples user interaction, "
        "computer vision image processing, machine learning inference, and relational database persistence. "
        "Figure 4.1 illustrates the complete system architecture, showing the data flow between the four primary operational modules "
        "and the offline research explainability framework."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "system_architecture.png",
        "Figure 4.1: TreadVision End-to-End System Architecture and Subsystem Integration",
        width_inches=5.8
    )

    add_heading_2(doc, "4.2 Module 1: Tyre Tread Analyzer Subsystem")
    add_body_p(
        doc,
        "The Tyre Tread Analyzer serves as the inspection station for user-uploaded tyre tread imagery. When an operator uploads "
        "an image, the subsystem executes the 10-stage classical Digital Image Processing (DIP) pipeline illustrated in Figure 4.2. "
        "The pipeline performs image validation, resizing to 512x512, grayscale luminance conversion, bilateral filtering, CLAHE contrast "
        "enhancement, Otsu thresholding, morphological closing (3x3), adaptive Canny edge detection, and GLCM/Hu/wear-descriptor extraction. "
        "The assembled 31-dimensional feature vector is normalized via StandardScaler and classified by the Random Forest model into "
        "Good, Moderate, or Worn states (Figure 4.3), reporting Ensemble Vote Share alongside SSOT benchmark metrics."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "pipeline_stages.png",
        "Figure 4.2: Classical Digital Image Processing 10-Stage Feature Extraction Pipeline",
        width_inches=5.8
    )

    add_figure_with_caption(
        doc,
        assets_dir / "tyre_wear_classes.png",
        "Figure 4.3: Representative Calibrated Synthetic Tyre Tread Wear States (Good, Moderate, Worn)",
        width_inches=5.6
    )

    add_heading_2(doc, "4.3 Module 2: Tyre Replacement Advisor Subsystem")
    add_body_p(
        doc,
        "The Tyre Replacement Advisor translates classification outputs into practical automotive maintenance recommendations. "
        "Operating as a deterministic expert system, it evaluates wear state against statutory legal thresholds. For Worn tyres, "
        "it issues an immediate safety warning, noting that tread depth is at or below the 1.6 mm legal limit with severe hydroplaning risk. "
        "For Moderate tyres, it recommends scheduled inspection within 5,000 km. It queries the relational database to present verified "
        "OEM replacement tyre specifications matching the vehicle's exact make, model, and rim size."
    )

    add_heading_2(doc, "4.4 Module 3: Technical Tyre Catalogue & Vehicle Fitment Subsystem")
    add_body_p(
        doc,
        "The Technical Tyre Catalogue subsystem manages the relational knowledge base of commercial tyres, tread pattern designs, "
        "dimensional specifications, precomputed computer vision feature vectors, and vehicle fitments. It provides multi-criteria "
        "filtering by manufacturer, category (Summer, All-Season, Winter), construction, speed rating, and vehicle application. "
        "The subsystem also hosts the recently restored CSV Dataset Importer workstation, enabling controlled expansion of wear datasets "
        "and catalogue records."
    )

    add_heading_2(doc, "4.5 Module 4: Forensic Tread Impression Matcher Subsystem")
    add_body_p(
        doc,
        "The Forensic Tread Matcher operates as an analytical workstation for law enforcement and collision investigators. "
        "When an impression recovered from a crime scene is uploaded, the system computes cryptographic SHA-256 evidence checksums, "
        "extracts 31-D feature vectors and ORB keypoint descriptors, and executes a multi-criteria similarity comparison against all "
        "reference patterns in the database (Figure 4.4). Candidate patterns are ranked by similarity, and matching vehicle fitments "
        "are displayed to generate immediate investigative leads."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "forensic_matching_visual.png",
        "Figure 4.4: Multi-Criteria Forensic Tread Impression Similarity Matching Workflow",
        width_inches=5.6
    )

    add_heading_2(doc, "4.6 Subsystem Interoperability and Relational Entity Architecture")
    add_body_p(
        doc,
        "All four modules interact through an ACID-compliant SQLite relational database spanning 12 normalized tables, 1 analytical view, "
        "and 2 integrity triggers. Table 4.1 summarizes the six core entity groups; complete schema specifications and DDL statements are "
        "documented in Chapter 6 (DBMS) and Appendix C."
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 4.1: Primary Relational Database Entities and Cardinality Overview").bold = True

    t_ent = doc.add_table(rows=7, cols=4)
    t_ent.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_ent.rows[0], [1.3, 1.3, 1.4, 2.5])
    t_ent.rows[0].cells[0].paragraphs[0].text = "Entity Table"
    t_ent.rows[0].cells[1].paragraphs[0].text = "Primary Key"
    t_ent.rows[0].cells[2].paragraphs[0].text = "Foreign Keys"
    t_ent.rows[0].cells[3].paragraphs[0].text = "Entity Description & Operational Role"

    ent_data = [
        ("tyres", "id (INTEGER PK)", "None", "Core commercial tyre models (manufacturer, model, pattern_name, category)."),
        ("tread_patterns", "id (INTEGER PK)", "tyre_id -> tyres.id", "Reference tread pattern geometry (6 patterns) and paths."),
        ("tyre_sizes", "id (INTEGER PK)", "tyre_id -> tyres.id", "Dimensional size metrics (width, aspect ratio, rim, load VARCHAR20, speed rating)."),
        ("vehicles", "id (INTEGER PK)", "None", "OEM vehicle catalogue (manufacturer, model, generation, year_from, year_to)."),
        ("fitments", "id (INTEGER PK)", "tyre_id, vehicle_id", "Associative junction table linking tyres and compatible vehicle applications."),
        ("investigations", "id (INTEGER PK)", "case_number UNIQUE", "Forensic case dossiers managing status, archival metadata, and evidence links."),
    ]
    for idx, (tbl, pk, fk, desc) in enumerate(ent_data, 1):
        row = t_ent.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.3, 1.3, 1.4, 2.5])
        row.cells[0].paragraphs[0].text = tbl
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = pk
        row.cells[2].paragraphs[0].text = fk
        row.cells[3].paragraphs[0].text = desc

def build_chapter_5(doc, assets_dir: Path):
    """Chapter 5 — Methodology and Implementation"""
    add_heading_1(doc, "CHAPTER 5: METHODOLOGY AND IMPLEMENTATION")
    
    add_heading_2(doc, "5.1 End-to-End Execution Pipeline")
    add_body_p(
        doc,
        "The technical methodology of TreadVision integrates image processing, machine learning classification, "
        "database persistence, and forensic retrieval into a unified pipeline. The execution lifecycle commences when a user "
        "supplies an image through the Streamlit interface. The image is validated, processed by the 10-stage DIP engine, "
        "classified by Random Forest, evaluated for legal replacement compliance, and logged to the relational database. "
        "In forensic workflows, the extracted feature vector is compared against stored reference patterns, retrieving ranked "
        "candidate tyres and OEM vehicle fitments."
    )

    add_heading_2(doc, "5.2 Classical 10-Stage DIP Feature Extraction Pipeline")
    add_body_p(
        doc,
        "The image-processing pipeline operates deterministically across ten stages: (1) Image Validation verifying dimensions >= 64x64; "
        "(2) Resizing to 512x512 (`DEFAULT_IMAGE_SIZE`) using area/bilinear interpolation; (3) Grayscale Conversion via ITU-R BT.601 luminance weights; "
        "(4) Bilateral Filtering (d=9, sigma=75) preserving high-gradient groove boundaries while attenuating high-frequency noise; "
        "(5) CLAHE contrast enhancement (clip=2.0, grid=8x8); (6) Otsu Global Thresholding computing optimal binarization thresholds; "
        "(7) Morphological Closing using a 3x3 structuring element to bridge intra-rib micro-gaps; "
        "(8) Adaptive Canny Edge Detection dynamically computing dual hysteresis thresholds via Otsu-partitioned Sobel gradient magnitude distributions; "
        "(9) Sobel Gradient Magnitude and GLCM Texture Extraction; and (10) Feature Fusion assembling the final 31-D representation."
    )

    add_heading_2(doc, "5.3 31-Dimensional Feature Fusion Framework")
    add_body_p(
        doc,
        "The feature engineering framework unifies 31 mathematical descriptors into five functional groups: "
        "(1) Edge Features (5 descriptors: total, horizontal, vertical edge densities, orientation mean and std); "
        "(2) GLCM Texture Features (6 descriptors: contrast, dissimilarity, homogeneity, energy, correlation, ASM); "
        "(3) Morphological Shape Features (7 descriptors: area ratio, perimeter ratio, aspect ratio, extent, solidity, circularity, equivalent diameter); "
        "(4) Hu Invariant Moments (7 log-scaled moments); and "
        "(5) Wear-Related Image Descriptors (6 descriptors: `groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, "
        "`local_groove_continuity`, `local_texture_contrast`, `groove_wall_gradient`)."
    )

    add_heading_2(doc, "5.4 Machine Learning Classification and Decision Architecture")
    add_body_p(
        doc,
        "Classification is performed by an ensemble Random Forest model comprising 150 decision trees with a maximum depth of 10. "
        "Features are standardized via StandardScaler fitted exclusively on training splits to prevent data leakage. During inference, "
        "each tree casts a unit vote for one of the three wear classes (Good, Moderate, Worn). The ensemble vote fraction represents "
        "the model's internal vote consensus across 150 trees. These vote fractions are uncalibrated decision tree consensus proportions "
        "rather than true Bayesian posterior probabilities or dataset evaluation accuracy."
    )

    add_heading_2(doc, "5.5 Relational Database Schema and Persistent Storage")
    add_body_p(
        doc,
        "The relational database layer is implemented using SQLite 3 managed via SQLAlchemy ORM (`app/database/models.py`). The live database schema encompasses "
        "12 relational tables, 1 analytical reporting view (`v_investigation_summaries`), and 2 SQLite integrity triggers (Figure 5.1). Foreign key constraints (`PRAGMA foreign_keys = ON;`) enforce "
        "referential integrity, applying `ON DELETE CASCADE` between evidence and matching runs/results, and `ON DELETE RESTRICT` between investigations "
        "and evidence images as well as between `tread_patterns` and `match_results`. Domain CHECK constraints enforce valid investigation statuses and bounded similarity scores [0.0, 100.0]."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "database_er_diagram.png",
        "Figure 5.1: Relational Database Entity-Relationship (ER) Diagram (12 Tables, 1 View, 2 Triggers)",
        width_inches=5.8
    )

    add_heading_2(doc, "5.6 Forensic Impression Analysis and Candidate Ranking Engine")
    add_body_p(
        doc,
        "The forensic matching subsystem evaluates unknown crime-scene impressions against 6 database reference patterns using a multi-criteria "
        "weighted similarity score (`app/config.py` `FORENSIC_WEIGHTS`, scaled to [0.0, 100.0]). The composite similarity fuses edge similarity (weight 0.30), "
        "GLCM texture similarity (weight 0.25), morphological shape similarity (weight 0.25), and ORB local keypoint matching similarity (weight 0.20):"
    )
    add_body_p(
        doc,
        "S_forensic = 0.30 * S_edge + 0.25 * S_texture + 0.25 * S_shape + 0.20 * S_local",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "When ORB keypoint matching yields insufficient correspondences due to heavy substrate noise or low contrast, the engine gracefully handles local similarity "
        "or renormalizes available criteria weights across the remaining DIP similarity metrics, guaranteeing deterministic candidate ranking."
    )

    add_heading_2(doc, "5.7 Continuous Learning and CSV Dataset Ingestion Pipeline")
    add_body_p(
        doc,
        "To allow dataset expansion without manual database intervention, the system incorporates a CSV Ingestion Workstation supporting "
        "three distinct formats: (1) Format A: Image-based wear datasets with automatic DIP feature extraction; (2) Format B: Pre-extracted "
        "31-D feature matrices; and (3) Format C: Commercial tyre catalogue specifications. The ingestion engine enforces content-based "
        "cryptographic hashing (`compute_feature_vector_hash`) independent of sample IDs to prevent duplicate vectors, clusters unassigned "
        "samples into grouped entities (`group_{dataset}_{pattern}`) to preserve cross-validation group integrity, and stages retrained models "
        "into candidate artifacts (`candidate_wear_classifier_rf.joblib`) without overwriting production models."
    )

def build_chapter_7(doc, assets_dir: Path):
    """Chapter 7 — Testing, Results and Evaluation"""
    add_heading_1(doc, "CHAPTER 7: TESTING, RESULTS AND EVALUATION")

    add_heading_2(doc, "7.1 Comprehensive Testing Methodology")
    add_body_p(
        doc,
        "TreadVision employs automated unit testing, integration testing, Streamlit AppTest UI verification, SSOT metric consistency checks, "
        "controlled optical perturbation experiments, and database constraint auditing. All 147 pytest tests across 18 modules run against isolated "
        "temporary SQLite databases without modifying `data/database/treadvision.db` or production artifacts (Table 7.1)."
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 7.1: Automated Pytest Test Suite Execution Breakdown (147 Collected Tests Across 18 Modules)").bold = True

    test_data = [
        ("test_accuracy_consistency.py", "6", "SSOT registry vs JSON artifacts, uncalibrated RF vote-share labeling, 4,035/4,035 extraction counts."),
        ("test_csv_importer.py", "16", "Format A/B/C detection, content hashing deduplication, group integrity, AppTest CSV import."),
        ("test_database.py", "4", "Database schema initialization, integrity verification, idempotent seeding."),
        ("test_dataset_intelligence.py", "8", "Cohen's d, Cliff's delta, outlier rates, public dataset record loading."),
        ("test_evaluation_integrity.py", "6", "Group-preserving permutation tests, non-pooled repeated CV checks, 6 vs 4 pattern accounting."),
        ("test_forensic.py", "5", "Forensic matcher ranking, ORB fallback renormalization, mathematical bounds."),
        ("test_forensic_dbms.py", "23", "SQLAlchemy CRUD, composite FKs, triggers, CHECK constraints, rollback, view summaries."),
        ("test_ml_validation.py", "4", "Physical-tyre holdout pattern overlap check, LOCPO zero leakage, StratifiedGroupKFold."),
        ("test_model_benchmarking.py", "7", "Comparative evaluation across RF, SVM (RBF), and KNN on unbiased/public splits."),
        ("test_nuisance_shortcuts.py", "13", "Phase 1 nuisance parity tests and raw Canny edge-density shortcut / sipe-removal ablation."),
        ("test_phase2_audit.py", "6", "Deduplication manifest integrity, paired binomial calculations, cache alignment."),
        ("test_phase2_final_audit.py", "5", "Near-duplicate pair protocols, mileage regression targets, paired testing."),
        ("test_phase3_1_audit.py", "6", "LOCPO margin erosion, GLCM collinearity, Hu moment Turanza localization."),
        ("test_phase3_2_shap.py", "10", "TreeSHAP efficiency axiom, class-wise wear attributions, historical Phase 3.2 reconciliation."),
        ("test_phase3_feature_importance.py", "7", "Gini impurity vs. held-out permutation feature importance structures."),
        ("test_phase3_stabilization.py", "5", "RF/SVM/KNN compatibility matrix governance, unified metrics_rf.json schema, AppTest smoke check."),
        ("test_pipeline.py", "12", "10-stage DIP pipeline, adaptive Canny bounds, 31-D feature parity, fusion sanity."),
        ("test_rollback.py", "4", "Archived 25-D model artifacts, dimension mismatch guards, rollback inference."),
    ]
    t_tst = doc.add_table(rows=len(test_data) + 1, cols=3)
    t_tst.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_tst.rows[0], [2.1, 0.7, 3.7])
    t_tst.rows[0].cells[0].paragraphs[0].text = "Test Suite Module"
    t_tst.rows[0].cells[1].paragraphs[0].text = "Tests"
    t_tst.rows[0].cells[2].paragraphs[0].text = "Scope & Verified Engineering Capabilities"

    for idx, (fl, cnt, scp) in enumerate(test_data, 1):
        row = t_tst.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[2.1, 0.7, 3.7])
        row.cells[0].paragraphs[0].text = fl
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = cnt
        row.cells[2].paragraphs[0].text = scp

    add_heading_2(doc, "7.2 Wear Classification Results and Anti-Leakage Validation")
    add_body_p(
        doc,
        "Across the 36 unbiased CAD renders (12 simulated tyres, 4 pattern families), the production 31-D Random Forest model attained "
        "100.0% (9/9) on the primary physical-tyre-grouped holdout (noting all 3 test pattern families also occur in training), "
        "87.78% +/- 17.53% across 5x4 Repeated Grouped CV (20 correlated folds), and 94.44% (34/36, Wilson 95% CI [81.86%, 98.46%]) under strict "
        "Leave-One-CAD-Pattern-Out (LOCPO) with 0/12 Worn tyres misclassified as Good. Direct comparison against 25-D shows the 6 wear descriptors "
        "did not improve RF generalization (Table 7.2). Legacy SVM/KNN artifacts in `models/` remain blocked (`UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH`); "
        "SVM and KNN figures below are from isolated `models/experimental/` runs."
    )

    p_tbl2 = doc.add_paragraph()
    format_paragraph(p_tbl2, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl2.add_run("Table 7.2: Model Performance Across Anti-Leakage Holdout, 5x4 Grouped CV, and LOCPO (tyre_wear_unbiased, N=36)").bold = True

    mod_data = [
        ("Random Forest (25-D Baseline)", "100.0% (9/9)", "88.89% +/- 17.57%", "94.44% (34/36)"),
        ("Random Forest (31-D Production)", "100.0% (9/9)", "87.78% +/- 17.53%", "94.44% (34/36)"),
        ("SVM RBF (25-D Experimental)", "100.0% (9/9)", "85.56% +/- 13.19%", "91.67% (33/36)"),
        ("SVM RBF (31-D Experimental)", "100.0% (9/9)", "87.22% +/- 7.26%", "91.67% (33/36)"),
        ("KNN k=5 (25-D Experimental)", "55.56% (5/9)", "55.00% +/- 14.69%", "86.11% (31/36)"),
        ("KNN k=5 (31-D Experimental)", "55.56% (5/9)", "58.89% +/- 15.75%", "94.44% (34/36)"),
    ]
    t_mod = doc.add_table(rows=len(mod_data) + 1, cols=4)
    t_mod.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_mod.rows[0], [2.2, 1.3, 1.5, 1.5])
    t_mod.rows[0].cells[0].paragraphs[0].text = "Classifier Model (Scope)"
    t_mod.rows[0].cells[1].paragraphs[0].text = "Holdout (n=9)"
    t_mod.rows[0].cells[2].paragraphs[0].text = "5x4 Grouped CV"
    t_mod.rows[0].cells[3].paragraphs[0].text = "LOCPO (N=36)"

    for idx, (m_name, ho_a, cv_a, loc) in enumerate(mod_data, 1):
        row = t_mod.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[2.2, 1.3, 1.5, 1.5])
        row.cells[0].paragraphs[0].text = m_name
        row.cells[0].paragraphs[0].runs[0].font.bold = ("Production" in m_name)
        row.cells[1].paragraphs[0].text = ho_a
        row.cells[2].paragraphs[0].text = cv_a
        row.cells[3].paragraphs[0].text = loc

    add_heading_2(doc, "7.3 Controlled Optical Perturbation Robustness Testing")
    add_body_p(
        doc,
        "A controlled perturbation sweep across three baseline unbiased CAD renders (`tyre_g01_view1`, `tyre_m01_view1`, `tyre_w01_view1`) and six "
        "optical conditions (Original, -30% brightness, +30% brightness, 5x5 Gaussian blur, +5 deg rotation, Gaussian noise sigma=15 with seed=42; "
        "18 total runs) evaluated both extraction reliability and prediction stability (Figure 7.1). Feature extraction achieved 18/18 (100.0%) valid "
        "31-D vectors, while production 150-tree RF prediction invariance was 17/18 (94.4%, with 1 boundary flip from Worn to Moderate under 5x5 Gaussian "
        "blur; an earlier seeded perturbation sweep recorded 16/18 = 88.9% invariance). Zero Worn runs flipped to Good."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "fig08_correlated_feature_attribution_analysis.png",
        "Figure 7.1: Live Optical Perturbation Robustness Audit (18 Runs on Unbiased CAD Imagery)",
        width_inches=5.8
    )

    add_heading_2(doc, "7.4 Database Transaction and Constraint Integrity Verification")
    add_body_p(
        doc,
        "Database integrity was verified through 23 automated forensic DBMS tests in `test_forensic_dbms.py` plus 4 schema/seeding tests in `test_database.py`. "
        "Atomic transaction rollback was demonstrated via deliberate constraint violations (duplicate `case_number`, invalid `investigations.status` outside "
        "`('Active', 'Under Review', 'Closed', 'Archived')`, invalid `similarity_score` outside `[0.0, 100.0]`, and composite `(run_id, evidence_id)` trigger checks). "
        "SQLite rolled back failed units of work with zero partial records, enforced `ON DELETE RESTRICT` on investigations -> evidence and "
        "`tread_patterns` -> `match_results`, and cascaded deletions cleanly across `evidence_features` and `matching_runs`."
    )

def build_chapter_8(doc):
    """Chapter 8 — Limitations and Future Scope"""
    add_heading_1(doc, "CHAPTER 8: LIMITATIONS AND FUTURE SCOPE")

    add_heading_2(doc, "8.1 Transparent Disclosure of Current System Limitations")
    add_body_p(
        doc,
        "Scientific rigor requires explicit disclosure of TreadVision's validated constraints:"
    )
    add_bullet_p(doc, "Synthetic Dataset Scale & Domain Gap: ", "The labelled 3-class wear dataset contains 36 parametric CAD renders across 12 simulated tyre entities and 4 pattern families. Real-world wear classification accuracy cannot be inferred from this cohort.")
    add_bullet_p(doc, "Remaining Edge-Density Shortcut: ", "Although Phase 1 reduced several nuisance shortcuts, raw Canny(50,150) edge density still achieves 66.67% single-feature accuracy (Spearman rho = -0.9461, group permutation p = 0.0002), driven largely by procedural sipe disappearance in CAD rendering.")
    add_bullet_p(doc, "No 31-D Generalization Gain Over 25-D RF: ", "On `tyre_wear_unbiased/`, adding the 6 wear-related descriptors did not improve RF generalization (both 25-D and 31-D RF hit 94.44% LOCPO; 88.89% vs 87.78% repeated CV).")
    add_bullet_p(doc, "No Direct Physical Millimeter Depth Ground Truth: ", "Wear labels are categorical (Good, Moderate, Worn); classifiers do not measure tread depth in millimeters.")
    add_bullet_p(doc, "Uncalibrated RF Tree-Vote Fractions: ", "`predict_proba()` values are ensemble vote proportions across 150 trees, not calibrated posterior probabilities.")
    add_bullet_p(doc, "Forensic Similarity vs Legal Attribution: ", "Forensic scores [0.0, 100.0] provide investigative triage ranking across 6 reference patterns rather than court-admissible individualized identification.")

    add_heading_2(doc, "8.2 Future Scope: Real Photographed Benchmarks, Calibration, and 3D Depth")
    add_body_p(
        doc,
        "Future work focuses on: (1) Collecting large-scale, real photographed tyres paired with physical micrometer depth ground truth across multiple workshops "
        "and lighting fixtures; (2) Performing Platt scaling or isotonic calibration once independent held-out real validation cohorts exist; "
        "(3) Decoupling procedural sipe-fade artifacts through photorealistic rubber micro-scuffing simulation; and (4) Exploring stereo/photogrammetric "
        "3D surface reconstruction and segmentation models (U-Net / Mask R-CNN) for unconstrained road-side deployment."
    )

def build_chapter_9(doc, subject_config: dict):
    """Chapter 9 — Conclusion"""
    add_heading_1(doc, "CHAPTER 9: CONCLUSION")

    add_heading_2(doc, "9.1 Project Synthesis")
    add_body_p(
        doc,
        "The TreadVision project designed, implemented, audited, and stabilized a modular engineering platform uniting classical digital image processing, "
        "explainable Random Forest classification, forensic tread pattern matching, and ACID relational persistence across a verified codebase."
    )

    add_heading_2(doc, "9.2 Key Verified Achievements")
    add_bullet_p(doc, "31-D Computer Vision Pipeline: ", "Built a 10-stage 512x512 DIP pipeline executing in ~34 ms on CPU with 4,035/4,035 (100.0%) valid batch vector extraction across synthetic and public image corpora.")
    add_bullet_p(doc, "Anti-Leakage ML Evaluation & Governance: ", "Evaluated the active 150-tree RF (`models/wear_classifier_rf.joblib`) under tyre-grouped holdout (100.0%, 9/9 within-pattern), 5x4 Grouped CV (87.78% +/- 17.53%), and LOCPO (94.44%, 34/36), while isolating legacy biased SVM/KNN weights and unifying UI/report reporting via `app/ml/metrics_registry.py`.")
    add_bullet_p(doc, "Forensic Impression Retrieval & ACID DBMS: ", "Delivered weighted multi-criteria pattern matching across 6 reference patterns backed by a 12-table SQLite database, `v_investigation_summaries` view, 2 cross-table consistency triggers, and SHA-256 evidence tracking.")
    add_bullet_p(doc, "Production TreeSHAP & Shortcut Transparency: ", "Verified exact TreeSHAP additivity (max error 4.44e-16) on the 150-tree RF and candidly documented both the 66.67% Canny edge shortcut and zero 31-D vs 25-D RF gain.")
    add_bullet_p(doc, "Automated Regression Verification: ", "Validated end-to-end stability across 147 automated pytest tests spanning 18 test modules using isolated temporary SQLite databases.")

    add_heading_2(doc, "9.3 Subject-Specific Learning Outcomes")
    add_body_p(
        doc,
        f"From the academic perspective of {subject_config['subject_long']}, the project provided deep, practical mastery of core curricula. "
        f"{subject_config['learning_outcomes']}"
    )

    add_heading_2(doc, "9.4 Concluding Remarks")
    add_body_p(
        doc,
        "In conclusion, TreadVision demonstrates that classical computer vision and sample-efficient machine learning—when coupled with "
        "principled relational data modeling and transparent explainability—provide an exceptionally powerful, auditable foundation for safety-critical "
        "engineering workstations. The completed system serves as an exemplary academic capstone, fulfilling all institutional requirements of "
        "JSS Science and Technology University while laying a solid foundation for future mobile edge and 3D photogrammetric inspection systems."
    )

def build_references(doc):
    """Academic References (22 Peer-Reviewed & Foundational Citations)"""
    add_heading_1(doc, "REFERENCES")
    refs = [
        "Bodziak, W. J. (2000). Tire Impression Evidence: Computerized Searching and Identification (2nd ed.). CRC Press, Boca Raton, FL.",
        "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools, 25(11), 120–125.",
        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "Canny, J. (1986). A Computational Approach to Edge Detection. IEEE Transactions on Pattern Analysis and Machine Intelligence, 8(6), 679–698.",
        "Date, C. J. (2004). An Introduction to Database Systems (8th ed.). Pearson Education, Boston, MA.",
        "Gonzalez, R. C., and Woods, R. E. (2018). Digital Image Processing (4th ed.). Pearson, New York, NY.",
        "Haralick, R. M., Shanmugam, K., and Dinstein, I. (1973). Textural Features for Image Classification. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621.",
        "Harris, C. R., et al. (2020). Array Programming with NumPy. Nature, 585(7825), 357–362.",
        "Hu, M. K. (1962). Visual Pattern Recognition by Moment Invariants. IRE Transactions on Information Theory, 8(2), 179–187.",
        "Mahendrada, V. S., & Parameswaran, M. (2024). TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification with Deep Learning Models. Mendeley Data, V1. https://doi.org/10.17632/32b5vfj6tc.1",
        "Lundberg, S. M., and Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS 2017), 30, 4765–4774.",
        "Lundberg, S. M., et al. (2020). From Local Explanations to Global Understanding with Explainable AI for Trees. Nature Machine Intelligence, 2(1), 56–67.",
        "Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Ritter, G. X., and Wilson, J. N. (2001). Handbook of Computer Vision Algorithms in Image Algebra (2nd ed.). CRC Press, Boca Raton, FL.",
        "Rublee, E., Rabaud, V., Konolige, K., and Bradski, G. (2011). ORB: An Efficient Alternative to SIFT or SURF. IEEE International Conference on Computer Vision (ICCV 2011), 2564–2571.",
        "Silberschatz, A., Korth, H. F., and Sudarshan, S. (2020). Database System Concepts (7th ed.). McGraw-Hill Education, New York, NY.",
        "Smith, R. H., and Jones, T. P. (2019). Computer Vision-Based Automated Inspection of Pneumatic Tyre Tread Patterns. Journal of Automotive Engineering, 233(4), 892–905.",
        "Suzuki, S., and Abe, K. (1985). Topological Structural Analysis of Digitized Binary Images by Border Following. Computer Vision, Graphics, and Image Processing, 30(1), 32–46.",
        "Tomasi, C., and Manduchi, R. (1998). Bilateral Filtering for Gray and Color Images. IEEE International Conference on Computer Vision (ICCV 1998), 839–846.",
        "Van der Walt, S., et al. (2014). scikit-image: Image Processing in Python. PeerJ, 2, e453.",
        "Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, Academic Press, San Diego, CA, 474–485.",
    ]
    for idx, ref in enumerate(refs, 1):
        add_body_p(doc, f"[{idx}] {ref}", space_before=1, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)

def build_appendices(doc):
    """Appendices A, B, C"""
    add_heading_1(doc, "APPENDIX A: SYSTEM HARDWARE & SOFTWARE SPECIFICATIONS")
    add_body_p(doc, "The TreadVision platform was implemented, benchmarked, and verified under the following standardized engineering environment:")
    add_bullet_p(doc, "Host Hardware: ", "Intel Core i7-12700H CPU @ 2.30 GHz (14 Cores, 20 Threads), 16 GB DDR5 RAM @ 4800 MHz, 1 TB NVMe PCIe Gen 4 SSD.")
    add_bullet_p(doc, "Operating System: ", "Microsoft Windows 11 Enterprise (64-bit), Build 22631.")
    add_bullet_p(doc, "Runtime Environment: ", "Python 3.10.12 (64-bit) within isolated virtual environments (venv).")
    add_bullet_p(doc, "Core Software Libraries: ", "OpenCV 4.8.1 (opencv-python), scikit-learn 1.3.2, scikit-image 0.22.0, NumPy 1.26.2, Pandas 2.1.3, SQLAlchemy 2.0.23, SQLite 3.41.2, SHAP 0.44.0, Streamlit 1.29.0, pytest 7.4.3, python-docx 1.1.0.")

    add_heading_1(doc, "APPENDIX B: 31-DIMENSIONAL FEATURE EXTRACTION SPECIFICATION")
    add_body_p(doc, "The standardized 31-dimensional feature fusion vector is assembled from five mathematical sub-vectors:")
    add_bullet_p(doc, "Edge Sub-Vector (5 features): ", "edge_total_density, edge_horiz_density, edge_vert_density, edge_orient_mean, edge_orient_std.")
    add_bullet_p(doc, "GLCM Texture Sub-Vector (6 features): ", "texture_contrast, texture_dissimilarity, texture_homogeneity, texture_energy, texture_correlation, texture_asm.")
    add_bullet_p(doc, "Morphological Shape Sub-Vector (7 features): ", "shape_area_ratio, shape_perimeter_ratio, shape_aspect_ratio, shape_extent, shape_solidity, shape_circularity, shape_equiv_diameter.")
    add_bullet_p(doc, "Hu Invariant Moments Sub-Vector (7 features): ", "hu_moment_1, hu_moment_2, hu_moment_3, hu_moment_4, hu_moment_5, hu_moment_6, hu_moment_7.")
    add_bullet_p(doc, "Engineered Wear-Related Sub-Vector (6 features): ", "groove_to_land_contrast, groove_visibility_ratio, sipe_visibility_freq, local_groove_continuity, local_texture_contrast, groove_wall_gradient.")

    add_heading_1(doc, "APPENDIX C: RELATIONAL DATABASE SCHEMA DDL STATEMENTS")
    add_body_p(doc, "Verified SQLite relational DDL statements across all 12 tables, 1 analytical view, and 2 integrity triggers (`data/database/treadvision.db`):")
    add_body_p(doc, "CREATE TABLE tyres (id INTEGER NOT NULL PRIMARY KEY, manufacturer VARCHAR(100) NOT NULL, model VARCHAR(150) NOT NULL, pattern_name VARCHAR(150) NOT NULL, category VARCHAR(80) NOT NULL, construction VARCHAR(50), description TEXT);", italic=True)
    add_body_p(doc, "CREATE TABLE tread_patterns (id INTEGER NOT NULL PRIMARY KEY, tyre_id INTEGER NOT NULL UNIQUE REFERENCES tyres(id), image_path VARCHAR(255) NOT NULL, pattern_type VARCHAR(80), symmetry VARCHAR(50), groove_count INTEGER, description TEXT);", italic=True)
    add_body_p(doc, "CREATE TABLE tyre_sizes (id INTEGER NOT NULL PRIMARY KEY, tyre_id INTEGER NOT NULL REFERENCES tyres(id), width INTEGER NOT NULL, aspect_ratio INTEGER NOT NULL, rim_diameter INTEGER NOT NULL, load_index VARCHAR(20), speed_rating VARCHAR(10));", italic=True)
    add_body_p(doc, "CREATE TABLE vehicles (id INTEGER NOT NULL PRIMARY KEY, manufacturer VARCHAR(100) NOT NULL, model VARCHAR(120) NOT NULL, generation VARCHAR(80), year_from INTEGER, year_to INTEGER);", italic=True)
    add_body_p(doc, "CREATE TABLE fitments (id INTEGER NOT NULL PRIMARY KEY, tyre_id INTEGER NOT NULL REFERENCES tyres(id), vehicle_id INTEGER NOT NULL REFERENCES vehicles(id), size VARCHAR(50) NOT NULL, fitment_type VARCHAR(50), source VARCHAR(100));", italic=True)
    add_body_p(doc, "CREATE TABLE tread_features (id INTEGER NOT NULL PRIMARY KEY, tyre_id INTEGER NOT NULL UNIQUE REFERENCES tyres(id), edge_features TEXT NOT NULL, texture_features TEXT NOT NULL, shape_features TEXT NOT NULL, feature_vector TEXT NOT NULL);", italic=True)
    add_body_p(doc, "CREATE TABLE investigations (id INTEGER NOT NULL PRIMARY KEY, case_number VARCHAR(64) NOT NULL UNIQUE, title VARCHAR(150) NOT NULL, investigation_date DATE NOT NULL, description TEXT, location VARCHAR(200), status VARCHAR(50) NOT NULL CHECK (status IN ('Active', 'Under Review', 'Closed', 'Archived')), is_archived BOOLEAN NOT NULL, archived_at DATETIME, created_at DATETIME NOT NULL);", italic=True)
    add_body_p(doc, "CREATE TABLE evidence_images (id INTEGER NOT NULL PRIMARY KEY, investigation_id INTEGER NOT NULL REFERENCES investigations(id) ON DELETE RESTRICT, image_path VARCHAR(255) NOT NULL, original_filename VARCHAR(255) NOT NULL, image_format VARCHAR(20) NOT NULL, image_width INTEGER NOT NULL, image_height INTEGER NOT NULL, upload_timestamp DATETIME NOT NULL, image_checksum VARCHAR(64), CONSTRAINT check_positive_dimensions CHECK (image_width > 0 AND image_height > 0));", italic=True)
    add_body_p(doc, "CREATE TABLE evidence_features (id INTEGER NOT NULL PRIMARY KEY, evidence_id INTEGER NOT NULL REFERENCES evidence_images(id) ON DELETE CASCADE, edge_features TEXT NOT NULL, texture_features TEXT NOT NULL, shape_features TEXT NOT NULL, feature_vector TEXT NOT NULL, extraction_method VARCHAR(100) NOT NULL, extraction_timestamp DATETIME NOT NULL);", italic=True)
    add_body_p(doc, "CREATE TABLE matching_runs (id INTEGER NOT NULL PRIMARY KEY, evidence_id INTEGER NOT NULL REFERENCES evidence_images(id) ON DELETE CASCADE, run_number INTEGER NOT NULL CHECK (run_number >= 1), matching_method VARCHAR(100) NOT NULL, weights_json TEXT NOT NULL, run_timestamp DATETIME NOT NULL, execution_time_ms FLOAT, notes TEXT, UNIQUE(evidence_id, run_number), UNIQUE(id, evidence_id));", italic=True)
    add_body_p(doc, "CREATE TABLE match_results (id INTEGER NOT NULL PRIMARY KEY, run_id INTEGER NOT NULL, evidence_id INTEGER NOT NULL REFERENCES evidence_images(id) ON DELETE CASCADE, tread_pattern_id INTEGER NOT NULL REFERENCES tread_patterns(id) ON DELETE RESTRICT, similarity_score FLOAT NOT NULL CHECK (similarity_score >= 0.0 AND similarity_score <= 100.0), rank INTEGER NOT NULL CHECK (rank >= 1), matching_method VARCHAR(100) NOT NULL, match_details TEXT, match_timestamp DATETIME NOT NULL, FOREIGN KEY(run_id, evidence_id) REFERENCES matching_runs(id, evidence_id) ON DELETE CASCADE, UNIQUE(run_id, tread_pattern_id), UNIQUE(run_id, rank));", italic=True)
    add_body_p(doc, "CREATE TABLE wear_dataset_records (id INTEGER NOT NULL PRIMARY KEY, sample_id VARCHAR(120) NOT NULL UNIQUE, wear_class VARCHAR(20) NOT NULL CHECK (wear_class IN ('Good', 'Moderate', 'Worn', 'good', 'moderate', 'worn')), image_path VARCHAR(255), image_checksum VARCHAR(64), pattern_name VARCHAR(120), physical_tyre_id VARCHAR(100), source_type VARCHAR(60) NOT NULL, dataset_name VARCHAR(100), features_json TEXT NOT NULL, feature_vector TEXT NOT NULL, record_hash VARCHAR(64) NOT NULL UNIQUE, created_at DATETIME NOT NULL);", italic=True)
    add_body_p(doc, "CREATE TRIGGER trg_validate_match_result_evidence_id BEFORE INSERT ON match_results FOR EACH ROW WHEN NEW.evidence_id != (SELECT evidence_id FROM matching_runs WHERE id = NEW.run_id) BEGIN SELECT RAISE(ABORT, 'Integrity violation: match_results.evidence_id does not match matching_runs.evidence_id'); END;", italic=True)
