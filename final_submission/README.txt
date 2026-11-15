================================================================================
TREADVISION: FINAL ACADEMIC SUBMISSION DELIVERABLES & VERIFICATION SUMMARY
================================================================================

Department of Computer Science and Engineering
S J College of Engineering (SJCE)
JSS Science and Technology University, Mysuru  570006, Karnataka, India

Course                     : Image Processing and Computer Vision (24CS551)
Academic Semester & Year   : V Semester B.E. (CSE), Academic Year 2026
Project Group & Section    : Group 1, Section D
Evaluation Event           : Mini-Project Evaluation & Viva Voce (2026)

PROJECT TITLE:
TreadVision: Non-Contact Tyre Tread Wear Classification, Forensic Impression
Matching & Vehicle Fitment Intelligence

PROJECT TEAM MEMBERS:
1. Gaurang Luthra      - USN: 01JST24UCS039 (Classical DIP Pipeline & Edge Derivatives)
2. Purushotham Mahesh  - USN: 01JST24UCS112 (31-D Feature Engineering & Explainability)
3. Aditya G            - USN: 02JST24UCS005 (Machine Learning Core & Model Validation)
4. Shaurya Kumar       - USN: 02JST24UCS101 (Forensic DBMS & Vehicle Intelligence UI)

PROJECT GUIDE:
Dr. Trisiladevi C. Nagavi, Ph.D.
Associate Professor, Department of Computer Science and Engineering
S J College of Engineering, JSS Science and Technology University, Mysuru


================================================================================
1. DELIVERABLE INVENTORY (final_submission/)
================================================================================

1. TreadVision_Final_Report.docx (Word Document)
   - Exact Page Count : 29 pages (strictly meets the 25-30 page departmental requirement)
   - Formatting       : Times New Roman, 16 pt Main Headings, 14 pt Subheadings,
                        12 pt Body Text (1.15 line spacing), Top/Bottom/Right: 1.0", Left: 1.25"
   - Cover Page       : Light blue outer cover theme as mandated by JSS STU guidelines
   - Structure        : Outer Title Sheet, College Certificate, Student Declaration,
                        Abstract, Acknowledgement, Project Team Details & Photograph Box,
                        Table of Contents, Chapters 1 to 5, References (20 IEEE/Academic citations)

2. TreadVision_Final_Report.pdf (Compiled Submission Document)
   - Exact Page Count : 29 pages
   - File Size        : ~1.19 MB
   - Status           : Exported directly via Word COM engine; 100% format-faithful rendering

3. TreadVision_Final_Presentation.pptx (PowerPoint Presentation)
   - Slide Count      : 14 slides (strictly meets the 12-15 slide viva/presentation requirement)
   - Layout           : 16:9 Widescreen, Modern Dark Slate Theme (#0B1120 / #1A2438),
                        High-contrast typography (#F8FAFC / #38BDF8 / #2DD4BF),
                        Card-based structured callouts, zero wall-of-text paragraphs
   - Visuals          : Embedded high-resolution diagrams of System Architecture,
                        10-stage DIP pipeline, Wear classes, Forensic matching,
                        Relational DBMS schema, and SHAP beeswarm/importance plots

4. assets/ (High-Resolution Visual Assets)
   - jss_logo.png                                    : Official JSS STU university crest
   - system_architecture.png                         : Multi-module dataflow architecture
   - pipeline_stages.png                             : 10 intermediate vision pipeline stages
   - tyre_wear_classes.png                           : Good (>6mm), Moderate (3-5mm), Worn (<2mm)
   - forensic_matching_visual.png                    : Multi-criteria alignment & triage visual
   - database_er_diagram.png                         : 6-entity normalized relational schema
   - fig01_global_shap_feature_importance.png        : Global E[|SHAP|] across 31 dimensions
   - fig02_shap_beeswarm_plot.png                    : Directional feature impact on wear classes
   - fig03_class_specific_shap_importance.png        : Class-specific attribution distributions
   - fig04_shap_dependence_plots.png                 : Feature dependence & interactions
   - fig05_locpo_cad_generalization_stability.png    : Leave-One-CAD-Pattern-Out stability
   - fig06_wear_specific_feature_attribution.png     : 6 physical wear descriptors impact
   - fig07_feature_group_shap_contribution.png       : Relative mass across 5 feature groups
   - fig08_correlated_feature_attribution_analysis.png: Multicollinearity interventional audit


================================================================================
2. 50:50 IMPLEMENTATION COMPLIANCE BREAKDOWN
================================================================================

In strict compliance with the departmental mini-project evaluation guidelines:

A. 50% Established Scientific Libraries & Platforms:
   - OpenCV (cv2)          : ITU-R BT.601 grayscale conversion, bilateral edge-preserving
                             filtering (sigma_s=75, sigma_r=75), CLAHE, base morphological kernels,
                             and ORB feature detection primitives.
   - scikit-learn          : RandomForestClassifier ensemble, StandardScaler normalization,
                             LabelEncoder, and Stratified / Group-aware cross-validation iterators.
   - scikit-image          : graycomatrix & graycoprops for GLCM texture feature extraction.
   - Core Tooling          : Streamlit web framework, SQLite ACID database, SQLAlchemy ORM,
                             SHAP TreeExplainer, pytest testing harness, python-docx, python-pptx.

B. 50% Team-Designed Algorithms & Source Code:
   - Adaptive Canny Engine : Dynamic contrast-adaptive hysteresis threshold algorithm derived
                             from local contact-patch median intensity (eliminating manual thresholds).
   - 31-D Feature Matrix   : Complete feature engineering pipeline across 5 domains (Texture,
                             Shape, Edges, Hu Invariant Moments, and Physical Wear Metrics).
   - Wear Descriptors      : Mathematical formulations of Void Ratio, Groove Continuity,
                             Rib Count, Rib Height Ratio, Groove Wall Gradient, and Sipe Density.
   - Forensic Matcher      : Fully decoupled multi-criteria composite distance scoring engine
                             (Edge 50%, Texture 30%, Shape 20%) with qualitative retrieval tiers.
   - Relational DBMS Layer : Normalized 6-entity SQLite schema with foreign key integrity,
                             seeding scripts, and reverse tyre-to-vehicle fitment lookup logic.
   - Streamlit Application : Complete 5-tab user interface for interactive wear inspection,
                             forensic triage, database browsing, and operational reporting.


================================================================================
3. SYSTEM VERIFICATION & AUDIT INTEGRITY STATUS
================================================================================

- Automated Test Suite  : 97 / 97 tests passed (100% success rate across 13 test files)
- Codebase Integrity   : ZERO changes made to application source code (src/), trained models
                          (models/), live SQLite database (data/database/), or raw datasets.
- Physical Grounding    : Honest separation maintained between controlled synthetic 3-class
                          wear classification and public real-world binary defect detection.
- Perturbation Testing  : 18 / 18 (100%) preprocessing stability; 16 / 18 (88.9%) classification
                          invariance; boundary flips documented transparently without post-hoc tuning.
- Explainability Axioms : SHAP TreeExplainer efficiency verified with max error < 3.2 x 10^-16.


================================================================================
4. PHYSICAL SIGNATURES & FINAL HARDCOPY SUBMISSION INSTRUCTIONS
================================================================================

Before submitting the hardcopy to the Department of Computer Science and Engineering:

1. Outer Title Cover (Page i):
   - Print on the departmentally prescribed light blue cardstock / bond sheet.

2. Certificate Page (Page ii):
   - Obtain original physical signatures from:
     * Project Guide   : Dr. Trisiladevi C. Nagavi, Associate Professor
     * Head of Dept.   : Dr. Srinath S., Professor and Head, Dept. of CS & E
     * Principal       : Principal, S J College of Engineering, JSS STU

3. Student Declaration (Page iii):
   - All four team members (Gaurang Luthra, Purushotham Mahesh, Aditya G, Shaurya Kumar)
     must physically sign and date above their printed USN designations.

4. Project Team Details & Photograph (Page vi):
   - Affix a 3.5 inch x 5.0 inch formal colour group photograph of the 4 team members
     inside the designated grey placeholder container box.

5. Report Binding:
   - Spiral bind or soft bind with transparent front sheet and light blue back sheet as
     instructed by the departmental examination coordinator.

================================================================================
END OF README
================================================================================
