import re
from pathlib import Path

# =========================================================================
# 1. UPDATE scripts/generate_final_report_docx.py
# =========================================================================
docx_script_path = Path("scripts/generate_final_report_docx.py")
docx_content = docx_script_path.read_text(encoding="utf-8")

# Replace team section
old_team_pattern = r'# 50:50 Implementation Breakdown Table\s+add_heading_2\(doc, "Team Member Roles and Implementation Contributions"\).*?contrib_data = \[.*?\]'
new_team_section = '''# Team Member Roles & Functional Allocation Table
    add_heading_2(doc, "Team Member Roles and Functional Contribution Allocation")
    add_body_p(
        doc,
        "Individual student responsibilities and functional designations are delineated below. "
        "Purushotham Mahesh served as Project Lead & Lead Developer, conceiving the system architecture and personally executing "
        "the majority of the technical implementation, mathematical derivations, machine learning modeling, SHAP explainability "
        "research, system integration, and final verification. Gaurang Luthra, Aditya G, and Shaurya Kumar contributed valuable supporting "
        "engineering work in computer vision validation, testing/quality assurance, and database schema assistance respectively:",
        space_before=1, space_after=2, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_contrib = doc.add_table(rows=5, cols=4)
    t_contrib.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_contrib.rows[0], col_widths=[1.4, 1.1, 1.7, 2.0])
    for c in t_contrib.rows[0].cells:
        set_cell_margins(c, top=30, bottom=30, left=30, right=30)
    hdr_cells = t_contrib.rows[0].cells
    hdr_cells[0].paragraphs[0].text = "Student Name"
    hdr_cells[1].paragraphs[0].text = "USN"
    hdr_cells[2].paragraphs[0].text = "Designation / Role"
    hdr_cells[3].paragraphs[0].text = "Core Responsibilities & Deliverables"

    contrib_data = [
        ("Purushotham Mahesh", "01JST24UCS112", "Project Lead & Lead Developer", "Led end-to-end architecture; developed 10-stage vision pipeline, 31-D feature engineering, Random Forest wear classifier, SHAP explainability, and full system integration."),
        ("Gaurang Luthra", "01JST24UCS039", "Computer Vision & Image Processing Engineer", "Assisted with classical vision pipeline verification, edge detection parameter testing, bilateral/CLAHE filter review, and preprocessing documentation."),
        ("Aditya G", "02JST24UCS005", "Testing & Quality Assurance Engineer", "Assisted with unit and integration test suite execution (97 tests), controlled optical perturbation robustness logging, and model evaluation verification."),
        ("Shaurya Kumar", "02JST24UCS101", "Database & Backend Developer", "Assisted with SQLite relational database setup, vehicle fitment reference schema population, and forensic pattern retrieval query verification.")
    ]'''

docx_content = re.sub(old_team_pattern, new_team_section, docx_content, flags=re.DOTALL)

# Replace Section 2.7
old_sec27_pattern = r'add_heading_2\(doc, "2\.7 Architectural Breakdown: 50% Established Tools vs\. 50% Team Implementation"\).*?t_tech\.rows\[0\]\.cells\[2\]\.paragraphs\[0\]\.text = ".*?"'
new_sec27 = '''add_heading_2(doc, "2.7 Departmental Marking Guideline: Established Tools (up to 50%) vs. Team Implementation (50%)")
    add_body_p(
        doc,
        "The departmental evaluation framework allocates marks across two primary technical criteria: up to 50% of the evaluation marks "
        "are awarded for the proficient application of established digital image processing and computer vision libraries, while the "
        "remaining 50% evaluates the team's original source code, mathematical formulations, and engineering implementation. "
        "Table 2.1 delineates how each functional subsystem addresses these evaluation dimensions, explicitly distinguishing third-party "
        "library primitives from team-designed algorithms and integration code:",
        space_before=2, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_tech = doc.add_table(rows=6, cols=3)
    t_tech.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_tech.rows[0], col_widths=[1.5, 2.3, 2.4])
    t_tech.rows[0].cells[0].paragraphs[0].text = "Functional Subsystem"
    t_tech.rows[0].cells[1].paragraphs[0].text = "Established Tools (Criteria <= 50%)"
    t_tech.rows[0].cells[2].paragraphs[0].text = "Team-Designed Code (Criteria 50%)"'''

docx_content = re.sub(old_sec27_pattern, new_sec27, docx_content, flags=re.DOTALL)

# Update vote fraction
docx_content = docx_content.replace(
    'vote fraction confidence calibration',
    'decision-tree voting extraction (non-calibrated)'
)

# Replace Section 4.2 LOCPO text
old_sec42_pattern = r'add_heading_2\(doc, "4\.2 Leave-One-CAD-Pattern-Out \(LOCPO\) Cross-Validation"\)\s+add_body_p\(\s+doc,\s+"To rigorously test whether model features generalize across distinct tyre tread geometries.*?Figure 4\.1 illustrates cross-pattern feature stability:",\s+align=WD_ALIGN_PARAGRAPH\.JUSTIFY\s+\)'
new_sec42 = '''add_heading_2(doc, "4.2 Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation")
    add_body_p(
        doc,
        "To rigorously test whether model features generalize across distinct tyre tread geometries, a 4-fold Leave-One-CAD-Pattern-Out "
        "(LOCPO) cross-validation was implemented. In each fold, one master CAD pattern (9 images) was completely held out for testing, "
        "while training proceeded on the remaining three patterns (27 images). Across all four folds (36 total test samples), the "
        "production 31-D Random Forest classifier achieved a verified out-of-fold generalization accuracy of 94.44% (34 / 36 correct, "
        "Macro F1 = 0.9441). Folds 1 (Primacy 4), 2 (PremiumContact 6), and 4 (EfficientGrip) each achieved 100% accuracy (9/9). In Fold 3 "
        "(Turanza T005), 7 of 9 instances were correctly classified (77.78% accuracy), with two borderline Moderate instances classified as "
        "Worn due to pattern-specific groove relief. Zero Worn instances were misclassified as Good. This experiment demonstrates "
        "exploratory cross-pattern generalization on synthetic CAD archetypes. Figure 4.1 illustrates cross-pattern feature stability:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )'''

docx_content = re.sub(old_sec42_pattern, new_sec42, docx_content, flags=re.DOTALL)

# Replace Section 4.3 Robustness
old_sec43_pattern = r'add_body_p\(\s+doc,\s+"All 18 checks achieved 100% preprocessing and feature extraction success.*?simulate fine tread texture.*?align=WD_ALIGN_PARAGRAPH\.JUSTIFY\s+\)'
new_sec43 = '''add_body_p(
        doc,
        "This evaluation represents a small controlled robustness experiment across 18 targeted condition checks, rather than exhaustive "
        "real-world operational validation. All 18 checks achieved 100% preprocessing and feature extraction success with exactly 31 features "
        "and zero pipeline crashes. Classification invariance was preserved in 16 of 18 cases (88.9%). The two observed class shifts are "
        "transparently disclosed: (1) reducing brightness by 30% dims shallow groove edges on a borderline Moderate tyre, shifting it into Worn "
        "(decision vote share = 0.627); in vehicle roadworthiness auditing, a conservative Worn warning is physically safer than a false Good; "
        "(2) adding Gaussian noise (sigma = 15) injects artificial high-frequency intensity variance onto a smooth bald tyre, artificially simulating "
        "fine tread micro-texture and shifting it into Moderate (vote share = 0.713).",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )'''

docx_content = re.sub(old_sec43_pattern, new_sec43, docx_content, flags=re.DOTALL)

# Update Section 4.5 Forensic Matcher
old_sec45_pattern = r'add_body_p\(\s+doc,\s+"The forensic impression matcher was evaluated by querying crime-scene impressions.*?Candidate rankings accurately reflected human visual ground truth\.",\s+align=WD_ALIGN_PARAGRAPH\.JUSTIFY\s+\)'
new_sec45 = '''add_body_p(
        doc,
        "The forensic impression matcher was evaluated by querying crime-scene impressions against the reference tyre pattern database. "
        "Recovered impressions in mud (e.g. `impression_crime_scene_01_mud_michelin.jpg`) correctly retrieved the Michelin Primacy 4 "
        "reference pattern as the Rank 1 candidate with an 88.5% similarity score (High Similarity Match tier), followed by Continental "
        "PremiumContact 6 (68.2%, Moderate tier). The forensic matcher operates strictly as a comparative pattern similarity and investigative "
        "triage system to assist human examiners; it does not provide legal proof or automated forensic identification certainty.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )'''

docx_content = re.sub(old_sec45_pattern, new_sec45, docx_content, flags=re.DOTALL)

# Update References List
pattern_refs = r"references_list = \[\s*\[1\] Bradski.*?\n\s*\]"
new_refs_code = '''references_list = [
        "[1] Bradski, G., \\"The OpenCV Library,\\" Dr. Dobb's Journal of Software Tools, vol. 25, no. 11, pp. 120-125, 2000.",
        "[2] Breiman, L., \\"Random Forests,\\" Machine Learning, vol. 45, no. 1, pp. 5-32, Oct. 2001.",
        "[3] Canny, J., \\"A Computational Approach to Edge Detection,\\" IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. PAMI-8, no. 6, pp. 679-698, Nov. 1986.",
        "[4] Central Motor Vehicles Rules, \\"Rule 95: Specification of Tyres for Motor Vehicles,\\" Ministry of Road Transport and Highways, Government of India, 1989.",
        "[5] European Commission, \\"Regulation (EC) No 661/2009 concerning type-approval requirements for motor vehicles and tyres,\\" Official Journal of the European Union, L 200, pp. 1-24, 2009.",
        "[6] Haralick, R. M., Shanmugam, K., and Dinstein, I., \\"Textural Features for Image Classification,\\" IEEE Transactions on Systems, Man, and Cybernetics, vol. SMC-3, no. 6, pp. 610-621, Nov. 1973.",
        "[7] Harris, C. R., Millman, K. J., van der Walt, S. J., et al., \\"Array programming with NumPy,\\" Nature, vol. 585, no. 7825, pp. 357-362, Sep. 2020.",
        "[8] Hu, M. K., \\"Visual Pattern Recognition by Moment Invariants,\\" IRE Transactions on Information Theory, vol. 8, no. 2, pp. 179-187, Feb. 1962.",
        "[9] Hunter, J. D., \\"Matplotlib: A 2D Graphics Environment,\\" Computing in Science & Engineering, vol. 9, no. 3, pp. 90-95, 2007.",
        "[10] ISO 4223-1, \\"Definitions of some terms used in the tyre industry -- Part 1: Pneumatic tyres,\\" International Organization for Standardization, Geneva, Switzerland, 2019.",
        "[11] Khan, S. A., Butt, M. A., and Khan, M. U. G., \\"TyreNet: A High-quality Annotated Dataset for Tyre Defect Classification with Deep Learning Models,\\" Data in Brief, vol. 47, p. 108920, 2023.",
        "[12] Lundberg, S. M. and Lee, S.-I., \\"A Unified Approach to Interpreting Model Predictions,\\" in Advances in Neural Information Processing Systems (NeurIPS 2017), vol. 30, pp. 4765-4774, 2017.",
        "[13] Lundberg, S. M., Erion, G. G., and Lee, S.-I., \\"Consistent Individualized Feature Attribution for Tree Ensembles,\\" arXiv preprint arXiv:1802.03888, 2018.",
        "[14] Otsu, N., \\"A Threshold Selection Method from Gray-Level Histograms,\\" IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62-66, Jan. 1979.",
        "[15] Pedregosa, F., Varoquaux, G., Gramfort, A., et al., \\"Scikit-learn: Machine Learning in Python,\\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "[16] Pizer, S. M., Amburn, E. P., Austin, J. D., et al., \\"Adaptive Histogram Equalization and Its Variations,\\" Computer Vision, Graphics, and Image Processing, vol. 39, no. 3, pp. 355-368, Sep. 1987.",
        "[17] Rosten, E. and Drummond, T., \\"Machine Learning for High-Speed Corner Detection,\\" in Computer Vision -- ECCV 2006, LNCS, vol. 3951, pp. 430-443, Springer, 2006.",
        "[18] Rublee, E., Rabaud, V., Konolige, K., and Bradski, G., \\"ORB: An Efficient Alternative to SIFT or SURF,\\" in IEEE International Conference on Computer Vision (ICCV 2011), pp. 2564-2571, Nov. 2011.",
        "[19] Tomasi, C. and Manduchi, R., \\"Bilateral Filtering for Gray and Color Images,\\" in Sixth International Conference on Computer Vision (ICCV 1998), pp. 839-846, Jan. 1998.",
        "[20] Tyre Industry Council, \\"Tyre Safety Information and Tread Depth Regulations Guide,\\" RoSPA Technical Advisory Bulletin, London, UK, 2021.",
        "[21] van der Walt, S., Schonberger, J. L., Nunez-Iglesias, J., et al., \\"scikit-image: Image Processing in Python,\\" PeerJ, vol. 2, p. e453, Jun. 2014.",
        "[22] Virtanen, P., Gommers, R., Oliphant, T. E., et al., \\"SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,\\" Nature Methods, vol. 17, no. 3, pp. 261-272, Mar. 2020."
    ]'''

docx_content = re.sub(pattern_refs, new_refs_code, docx_content, flags=re.DOTALL)
docx_script_path.write_text(docx_content, encoding="utf-8")
print("Updated scripts/generate_final_report_docx.py successfully.")


# =========================================================================
# 2. UPDATE scripts/generate_presentation_pptx.py
# =========================================================================
pptx_script_path = Path("scripts/generate_presentation_pptx.py")
pptx_content = pptx_script_path.read_text(encoding="utf-8")

# Update authors on Slide 1
old_pptx_authors_pattern = r'authors = \[\s*\("Gaurang Luthra".*?\n\s*\]'
new_pptx_authors = '''authors = [
        ("Purushotham Mahesh", "01JST24UCS112", "Project Lead & Lead Developer"),
        ("Gaurang Luthra", "01JST24UCS039", "Computer Vision & Image Processing Engineer"),
        ("Aditya G", "02JST24UCS005", "Testing & Quality Assurance Engineer"),
        ("Shaurya Kumar", "02JST24UCS101", "Database & Backend Developer")
    ]'''

pptx_content = re.sub(old_pptx_authors_pattern, new_pptx_authors, pptx_content, flags=re.DOTALL)

# Update LOCPO on Slide 8
old_pptx_locpo = 'add_bullet_point(tf_s8, "Out-of-Fold Performance: ", "Generalization Accuracy = 83.33%, Macro F1 = 0.830; 100% on within-pattern synthetic cohort.", font_size=11, space_after=10)'
new_pptx_locpo = 'add_bullet_point(tf_s8, "Out-of-Fold Performance: ", "Generalization Accuracy = 94.44% (34/36 correct), Macro F1 = 0.9441; Folds 1, 2, 4 = 100%, Fold 3 = 77.78% (Turanza T005).", font_size=11, space_after=10)'

if old_pptx_locpo in pptx_content:
    pptx_content = pptx_content.replace(old_pptx_locpo, new_pptx_locpo)

# Update Slide 11 Robustness description
pptx_content = pptx_content.replace(
    'title="18-TEST ROBUSTNESS PROTOCOL"',
    'title="18-CHECK CONTROLLED EXPERIMENT"'
)

# Update Slide 13 50:50 marking allocation
old_pptx_s13 = 'add_header(s13, "System Verification & The 50:50 Implementation Breakdown")'
new_pptx_s13 = 'add_header(s13, "System Verification & Departmental 50:50 Marking Guideline")'
if old_pptx_s13 in pptx_content:
    pptx_content = pptx_content.replace(old_pptx_s13, new_pptx_s13)

pptx_content = pptx_content.replace(
    'title="50% ESTABLISHED LIBRARIES"',
    'title="ESTABLISHED TOOLS (<= 50% CRITERIA)"'
)
pptx_content = pptx_content.replace(
    'title="50% TEAM-DESIGNED CODE"',
    'title="TEAM-DESIGNED CODE (50% CRITERIA)"'
)

pptx_script_path.write_text(pptx_content, encoding="utf-8")
print("Updated scripts/generate_presentation_pptx.py successfully.")
