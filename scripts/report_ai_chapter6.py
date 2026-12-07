"""
TreadVision: Chapter 6 for Artificial Intelligence and Machine Learning (AI)
Provides exhaustive technical treatment of the production 150-tree 31-D Random Forest
pipeline, anti-leakage group evaluation, LOCPO pattern generalization, honest 25-D vs 31-D
benchmarking, edge-density shortcut investigation, live production TreeSHAP auditing,
continuous learning candidate staging, and classical ML vs. deep neural network trade-offs.
"""
from pathlib import Path
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from scripts.report_common import (
    add_body_p, add_bullet_p, add_heading_1, add_heading_2,
    add_figure_with_caption, style_table_header, style_table_row, format_paragraph
)


def build_ai_chapter_6(doc, assets_dir: Path):
    """Chapter 6 — Technical Analysis of Artificial Intelligence and Machine Learning Framework"""
    add_heading_1(doc, "CHAPTER 6: ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING TECHNICAL ANALYSIS")

    add_heading_2(doc, "6.1 Machine Learning Architecture and Uncalibrated Ensemble Scoring")
    add_body_p(
        doc,
        "The machine learning subsystem in TreadVision classifies tyre tread surfaces into three discrete operational categories: "
        "Good, Moderate, and Worn. The verified inference pipeline consists of 31 deterministic digital image processing descriptors, "
        "an in-fold StandardScaler transformation, and a 150-tree Random Forest classifier (max_depth=10, min_samples_split=2, random_state=42) "
        "stored in `models/wear_classifier_rf.joblib` alongside `models/scaler.joblib` and `models/metrics_rf.json` (v3.0). "
        "All per-image output scores from `predict_proba()` represent uncalibrated Random Forest tree-vote shares across 150 decision trees—strictly "
        "distinguished from calibrated Bayesian posterior probabilities and from dataset-level evaluation accuracy. Legacy SVM and KNN weights "
        "trained on the pre-audit biased generator remain blocked under `UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH`."
    )

    add_heading_2(doc, "6.2 Synthetic CAD Dataset Structure and Pattern Accounting")
    add_body_p(
        doc,
        "The supervised wear dataset (`data/raw/tyre_wear_unbiased/`) contains 36 synthetic 512x512 CAD renders representing 12 simulated "
        "tyre entities (`tyre_g01`–`tyre_g04`, `tyre_m01`–`tyre_m04`, `tyre_w01`–`tyre_w04`) across four wear-classification pattern families: "
        "(1) Michelin Primacy 4; (2) Continental PremiumContact 6; (3) Bridgestone Turanza T005; and (4) Goodyear EfficientGrip 2. "
        "Each simulated tyre is rendered across three views (0 deg, +3.5 deg, -3.5 deg) with stratified-quantile nuisance pools across wear classes "
        "(12 Good, 12 Moderate, 12 Worn; 9 images per pattern). By contrast, six reference patterns exist in `data/raw/forensic/reference_patterns/` "
        "solely for forensic similarity retrieval (adding Pirelli Cinturato P7 and Hankook Ventus Prime 4)."
    )
    add_body_p(
        doc,
        "Scientific Disclosure: All 36 wear images are parametric synthetic CAD renders with discrete categorical labels (Good, Moderate, Worn). "
        "They do not represent 36 independent physical tyres or physical millimeter micrometer ground truth, and synthetic benchmarks do not measure "
        "real-world road-wear accuracy."
    )

    add_heading_2(doc, "6.3 External Public Corpus Audit and Extraction Reliability Separation")
    add_body_p(
        doc,
        "TreadVision evaluates pipeline robustness across a combined corpus of 4,035 images: 36 synthetic CAD renders plus 3,999 real-world public "
        "photographs from Annotated Tyre Image Dataset (445 images), TyreNet (1,698 binary Good/Defective images), and Defective & Good Condition "
        "Tyres (1,856 binary Good/Defective images). Batch 31-D feature extraction in `data/features/synthetic_features_31d.csv` and "
        "`data/features/public_features_31d.csv` succeeded on all 4,035/4,035 records (100.0% extraction reliability, 0 NaNs). Because public "
        "datasets encode acute structural defects (cuts, bulges, punctures) or coarse mileage bins rather than calibrated groove wear, defect labels "
        "are never conflated with progressive tread wear."
    )

    add_heading_2(doc, "6.4 Anti-Leakage Holdout and 5x4 Repeated Grouped Cross-Validation")
    add_body_p(
        doc,
        "To prevent multi-view leakage across views of the same simulated tyre, all primary splits partition strictly on `physical_tyre_id`. "
        "On the primary holdout split (27 training images / 9 tyres; 9 test images / 3 tyres), the 31-D Random Forest achieved 100.0% (9/9, "
        "Wilson 95% CI [70.09%, 100.00%], group-preserving permutation p=0.0319). Crucially, the three holdout test pattern families also occur "
        "in the training partition, making the holdout a within-pattern evaluation. Under 5x4 Repeated Grouped CV (20 correlated folds "
        "re-partitioning the same 36 images), 31-D RF achieved 87.78% +/- 17.53% (fold range [44.44%, 100.00%], single-seed CV permutation p=0.0099). "
        "Correlated folds are reported at fold level without pooling pseudo-replicates into an artificial N=180 confidence interval."
    )

    add_heading_2(doc, "6.5 Out-of-Distribution Pattern Generalisation: Leave-One-CAD-Pattern-Out (LOCPO)")
    add_body_p(
        doc,
        "To measure unseen-pattern generalisation without pattern leakage, Leave-One-CAD-Pattern-Out (LOCPO) holds out all 9 renders of one pattern "
        "per fold while training exclusively on the remaining 27 renders across 3 patterns. The 31-D Random Forest attained 94.44% overall LOCPO "
        "accuracy (34/36 correct, Wilson 95% CI [81.86%, 98.46%]) with 0/12 Worn tyres misclassified as Good (Table 6.1)."
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 6.1: Leave-One-CAD-Pattern-Out (LOCPO) Generalisation Breakdown (31-D RF)").bold = True

    t_loc = doc.add_table(rows=6, cols=6)
    t_loc.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_loc.rows[0], [1.65, 0.85, 1.0, 1.3, 0.9, 0.8])
    t_loc.rows[0].cells[0].paragraphs[0].text = "Held-Out Pattern"
    t_loc.rows[0].cells[1].paragraphs[0].text = "Train/Test"
    t_loc.rows[0].cells[2].paragraphs[0].text = "Accuracy"
    t_loc.rows[0].cells[3].paragraphs[0].text = "Wilson 95% CI"
    t_loc.rows[0].cells[4].paragraphs[0].text = "Errors"
    t_loc.rows[0].cells[5].paragraphs[0].text = "Worn->Good"

    loc_data = [
        ("Michelin Primacy 4", "27 / 9", "100.0% (9/9)", "[70.09%, 100.0%]", "0", "0 / 3"),
        ("Continental PremiumContact 6", "27 / 9", "100.0% (9/9)", "[70.09%, 100.0%]", "0", "0 / 3"),
        ("Bridgestone Turanza T005", "27 / 9", "77.78% (7/9)", "[45.26%, 93.68%]", "2 (Mod->Worn)", "0 / 3"),
        ("Goodyear EfficientGrip 2", "27 / 9", "100.0% (9/9)", "[70.09%, 100.0%]", "0", "0 / 3"),
        ("Overall LOCPO Total", "36 / 36", "94.44% (34/36)", "[81.86%, 98.46%]", "2 / 36", "0 / 12"),
    ]
    for idx, (pat, spl, acc, ci, err, uns) in enumerate(loc_data, 1):
        row = t_loc.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.65, 0.85, 1.0, 1.3, 0.9, 0.8])
        row.cells[0].paragraphs[0].text = pat
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = spl
        row.cells[2].paragraphs[0].text = acc
        row.cells[3].paragraphs[0].text = ci
        row.cells[4].paragraphs[0].text = err
        row.cells[5].paragraphs[0].text = uns

    add_heading_2(doc, "6.6 25-D vs 31-D Feature & Model Family Comparison")
    add_body_p(
        doc,
        "Using identical splits, in-fold scaling, and seed=42 (`results/feature_benchmark_25d_vs_31d.json`), we compared 25-D classical features "
        "against 31-D (+6 wear-related descriptors) across production-equivalent RF and isolated experimental SVM/KNN baselines (Table 6.2). "
        "Crucially, adding the 6 descriptors did NOT improve Random Forest generalization: 25-D RF and 31-D RF achieved identical LOCPO (94.44%) "
        "and 5x4 CV slightly favored 25-D (88.89% vs 87.78%). Experimental SVM and KNN artifacts remain segregated in `models/experimental/`."
    )

    p_tbl2 = doc.add_paragraph()
    format_paragraph(p_tbl2, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl2.add_run("Table 6.2: Controlled 25-D vs 31-D Benchmarking Across RF, Experimental SVM, and Experimental KNN").bold = True

    t_b = doc.add_table(rows=7, cols=5)
    t_b.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_b.rows[0], [1.85, 0.7, 1.25, 1.45, 1.25])
    t_b.rows[0].cells[0].paragraphs[0].text = "Model Family (Role)"
    t_b.rows[0].cells[1].paragraphs[0].text = "Dims"
    t_b.rows[0].cells[2].paragraphs[0].text = "Holdout (n=9)"
    t_b.rows[0].cells[3].paragraphs[0].text = "5x4 Grouped CV"
    t_b.rows[0].cells[4].paragraphs[0].text = "LOCPO (N=36)"

    bench_rows = [
        ("Random Forest (Baseline 25-D)", "25-D", "100.0% (9/9)", "88.89% +/- 17.57%", "94.44% (34/36)"),
        ("Random Forest (Production 31-D)", "31-D", "100.0% (9/9)", "87.78% +/- 17.53%", "94.44% (34/36)"),
        ("SVM RBF (Experimental)", "25-D", "100.0% (9/9)", "85.56% +/- 13.19%", "91.67% (33/36)"),
        ("SVM RBF (Experimental)", "31-D", "100.0% (9/9)", "87.22% +/- 7.26%", "91.67% (33/36)"),
        ("KNN k=5 (Experimental)", "25-D", "55.56% (5/9)", "55.00% +/- 14.69%", "86.11% (31/36)"),
        ("KNN k=5 (Experimental)", "31-D", "55.56% (5/9)", "58.89% +/- 15.75%", "94.44% (34/36)"),
    ]
    for idx, (m_n, dm, ho, cv, lo) in enumerate(bench_rows, 1):
        row = t_b.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.85, 0.7, 1.25, 1.45, 1.25])
        row.cells[0].paragraphs[0].text = m_n
        row.cells[0].paragraphs[0].runs[0].font.bold = ("Production" in m_n)
        row.cells[1].paragraphs[0].text = dm
        row.cells[2].paragraphs[0].text = ho
        row.cells[3].paragraphs[0].text = cv
        row.cells[4].paragraphs[0].text = lo

    add_heading_2(doc, "6.7 Edge-Density Shortcut Investigation and Sipe-Removal Ablation")
    add_body_p(
        doc,
        "A dedicated shortcut audit (`scripts/investigate_edge_shortcut.py`, `results/edge_shortcut_analysis.json`) established a two-stage finding "
        "on `tyre_wear_unbiased/` (Table 6.3, Figure 6.4): (1) Phase 1 quantile balancing neutralized several standalone nuisance shortcuts "
        "(raw mean, standard deviation, JPEG file size, brightness); however, (2) a single raw Canny(50,150) edge-density threshold still achieved "
        "66.67% accuracy under both Grouped CV and LOCPO, with group-level Spearman rho = -0.9461 (n=12, group permutation p = 0.0002). "
        "An in-memory rendering ablation proved that while groove wear alone keeps Canny edge density flat (0.0664 -> 0.0683), procedural sipe "
        "disappearance causes almost the entire collapse (0.0664 -> 0.0156). Consequently, shortcut learning has NOT been completely eliminated."
    )

    p_tbl3 = doc.add_paragraph()
    format_paragraph(p_tbl3, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl3.add_run("Table 6.3: Shortcut Audit & Procedural Sipe-Removal Ablation Summary (N=36 CAD Renders)").bold = True

    t_sh = doc.add_table(rows=5, cols=4)
    t_sh.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_sh.rows[0], [1.9, 1.3, 1.4, 1.9])
    t_sh.rows[0].cells[0].paragraphs[0].text = "Audit Experiment"
    t_sh.rows[0].cells[1].paragraphs[0].text = "Metric / Correlation"
    t_sh.rows[0].cells[2].paragraphs[0].text = "Good -> Worn Delta"
    t_sh.rows[0].cells[3].paragraphs[0].text = "Scientific Interpretation"

    sh_rows = [
        ("Raw Canny(50,150) 1-D DT", "66.67% CV & LOCPO", "0.0575 -> 0.0148", "Single-feature edge shortcut persists."),
        ("Group Spearman (n=12 tyres)", "rho = -0.9461", "Perm p = 0.0002", "Strong wear-correlated rendering artifact."),
        ("Groove Wear Only (Fixed Sipes)", "No collapse", "0.0664 -> 0.0683", "Channel narrowing alone does not drop edges."),
        ("Sipe Removal Only (Fixed Grooves)", "Primary driver", "0.0664 -> 0.0156", "Procedural sipe fade drives edge collapse."),
    ]
    for idx, (ex, mt, dl, it) in enumerate(sh_rows, 1):
        row = t_sh.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.9, 1.3, 1.4, 1.9])
        row.cells[0].paragraphs[0].text = ex
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = mt
        row.cells[2].paragraphs[0].text = dl
        row.cells[3].paragraphs[0].text = it

    add_heading_2(doc, "6.8 Production 150-Tree TreeSHAP Attribution & Efficiency Axiom")
    add_body_p(
        doc,
        "Applying `shap.TreeExplainer` directly to the active production 150-tree RF (`models/wear_classifier_rf.joblib` + `models/scaler.joblib`) "
        "on all 36 unbiased CAD renders validates the Efficiency Axiom (`sum(phi) + E[f(x)] = f(x)`) up to machine floating-point precision "
        "(maximum reconstruction discrepancy = 4.44e-16). Global attribution mass is distributed across Morphological Shape (38.32%; `shape_area_ratio` "
        "#1 at 0.0640, `shape_equiv_diameter` #2 at 0.0422), Edge Descriptors (21.70%; `edge_horiz_density` #5 at 0.0230), GLCM Texture (19.99%; "
        "`texture_dissimilarity` #4 at 0.0345), Hu Moments (15.47%; `hu_moment_1` #3 at 0.0410), and the 6 engineered wear-related descriptors (4.51%, "
        "led by `local_texture_contrast` at 0.0117). Figures 6.1–6.4 illustrate these production attributions."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "fig01_global_shap_feature_importance.png",
        "Figure 6.1: Production 150-Tree RF Global TreeSHAP Ranking and 5-Group Attribution Share",
        width_inches=5.8
    )
    add_figure_with_caption(
        doc,
        assets_dir / "fig02_shap_beeswarm_plot.png",
        "Figure 6.2: Directional TreeSHAP Beeswarm Plot Across Good and Worn Classes (Unbiased CAD Renders)",
        width_inches=5.8
    )
    add_figure_with_caption(
        doc,
        assets_dir / "fig05_25d_vs_31d_shap_comparison.png",
        "Figure 6.3: 25-D vs 31-D Generalization Comparison (RF + Experimental SVM/KNN) and +6 Descriptor Share",
        width_inches=5.8
    )
    add_figure_with_caption(
        doc,
        assets_dir / "fig_edge_shortcut_audit.png",
        "Figure 6.4: Phase 1 Shortcut Audit Comparing Nuisance Checks, 1-D Canny Density, and Sipe-Removal Ablation",
        width_inches=5.8
    )

    add_heading_2(doc, "6.9 Continuous Learning: CSV Ingestion and Candidate Model Staging")
    add_body_p(
        doc,
        "TreadVision supports controlled dataset expansion via Format A (image CSV), Format B (31-D feature CSV), and Format C (catalogue CSV). "
        "Cryptographic record hashing (`compute_feature_vector_hash`) rejects identical feature vectors regardless of `sample_id`. "
        "Re-trained candidate models are written strictly to `models/candidate_wear_classifier_rf.joblib` and compared holdout-to-holdout via the "
        "Single Source of Truth registry (`app/ml/metrics_registry.py`) without altering production inference weights."
    )

    add_heading_2(doc, "6.10 Classical ML vs Deep Neural Networks Architectural Rationale")
    add_body_p(
        doc,
        "Deep neural networks were not trained or benchmarked in TreadVision; production relies on deterministic CV + 150-tree Random Forest because: "
        "(1) Only 36 labelled wear renders exist, where CNNs/ViTs severely overfit; (2) Classical Random Forest paired with 31 descriptors executes in "
        "~34 ms on CPU without GPU infrastructure; and (3) TreeSHAP supplies exact axiomatic attribution of uncalibrated vote shares, whereas neural "
        "saliency maps remain heuristic. End-to-end deep segmentation/classification remains future work contingent on real photographed depth-gauged datasets."
    )
