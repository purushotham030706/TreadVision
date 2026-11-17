"""
TreadVision: Chapter 6 for Image Processing and Computer Vision (IP)
Provides exhaustive mathematical formulations, algorithms, and experimental analysis
for the 10-stage classical DIP pipeline, 31-D feature fusion, and forensic matching.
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

def build_ip_chapter_6(doc, assets_dir: Path):
    """Chapter 6 — Technical Analysis of Image Processing & Computer Vision Pipeline"""
    add_heading_1(doc, "CHAPTER 6: IMAGE PROCESSING AND COMPUTER VISION TECHNICAL ANALYSIS")
    
    add_heading_2(doc, "6.1 Mathematical Foundations of Digital Image Processing in Tyre Inspection")
    add_body_p(
        doc,
        "Tyre tread surface analysis poses severe computer vision challenges: tread rubber is an intrinsically low-albedo, "
        "optically diffuse material with minimal chromatic variance. Wear progression alters three fundamental physical properties: "
        "(1) Macro-geometry (loss of channel depth and rib cross-sectional area); (2) Micro-geometry (abrasion of lateral sipes and groove wall sharp boundaries); "
        "and (3) Surface texture (roughening of smooth new rubber into pitted, abraded worn rubber). To quantitatively capture these "
        "phenomena from monocular digital images, TreadVision formulates a deterministic 10-stage digital image processing pipeline "
        "grounded in spatial filtering, statistical texture theory, differential geometry, and moment invariants."
    )

    add_heading_2(doc, "6.2 Preprocessing, Resizing, and Color Space Luminance Transformations")
    add_body_p(
        doc,
        "Raw input images from digital cameras or smartphones exhibit arbitrary resolutions and aspect ratios. The pipeline first validates "
        "that both image width W and height H satisfy W >= 64, H >= 64. Valid images are standardized to a canonical spatial resolution of "
        "256x256 pixels using area-based interpolation (cv2.INTER_AREA) for decimation or bilinear interpolation (cv2.INTER_LINEAR) for magnification. "
        "Area interpolation computes pixel values via continuous pixel area integration, completely avoiding the high-frequency moire artifacts "
        "and edge aliasing that plague nearest-neighbor decimation on fine sipe patterns."
    )
    add_body_p(
        doc,
        "Following spatial standardisation, the 3-channel RGB image I_{RGB}(x, y) is transformed into a single-channel grayscale luminance matrix "
        "Y(x, y) using the standard ITU-R BT.601 perceptual weighting formulation:"
    )
    add_body_p(
        doc,
        "Y(x, y) = 0.299 * R(x, y) + 0.587 * G(x, y) + 0.114 * B(x, y)",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "This weighting reflects human photopic luminous efficiency, allocating 58.7% of total luminance to the green spectral band where optical "
        "contrast across rubber aggregate voids is most sharply differentiated."
    )

    add_heading_2(doc, "6.3 Spatial and Radiometric Domain Filtering: Bilateral Edge-Preserving Denoising")
    add_body_p(
        doc,
        "Standard Gaussian linear filtering smooths high-frequency sensor noise but blurs groove edges, destroying critical boundary gradients. "
        "TreadVision employs non-linear Bilateral Filtering (Tomasi and Manduchi, 1998), which combines a spatial Gaussian domain kernel with "
        "a radiometric intensity-range Gaussian kernel. The filtered intensity at spatial coordinate x is given by:"
    )
    add_body_p(
        doc,
        "I_filtered(x) = (1 / W_p) * SUM_{x_i in Omega} [ I(x_i) * f_r(||I(x_i) - I(x)||) * g_s(||x_i - x||) ]",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "where Omega denotes the spatial neighborhood centered at x, g_s is the spatial domain Gaussian kernel measuring geometric Euclidean distance, "
        "f_r is the range Gaussian kernel measuring intensity difference, and W_p is the normalizing constant:"
    )
    add_body_p(
        doc,
        "W_p = SUM_{x_i in Omega} [ f_r(||I(x_i) - I(x)||) * g_s(||x_i - x||) ]",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "In the production pipeline, the parameters are calibrated to d = 9 (neighborhood diameter), sigma_color = 75, and sigma_space = 75. "
        "When neighboring pixels exhibit similar intensities (within a uniform tread block), f_r approx 1, allowing standard Gaussian smoothing. "
        "Across sharp groove walls where ||I(x_i) - I(x)|| >> sigma_color, f_r drops exponentially toward zero, strictly prohibiting smoothing "
        "across the groove boundary and preserving critical edge transitions."
    )

    add_heading_2(doc, "6.4 Local Contrast Enhancement: CLAHE with Dynamic Clip Limiting")
    add_body_p(
        doc,
        "Tyre grooves naturally suffer from optical self-shadowing, resulting in deep, under-exposed shadow regions alongside brightly illuminated "
        "tread ribs. Global histogram equalization over-amplifies noise in the dark shadow regions. TreadVision incorporates Contrast Limited "
        "Adaptive Histogram Equalization (CLAHE; Zuiderveld, 1994). The image is partitioned into an 8x8 grid of non-overlapping contextual tiles "
        "(each 32x32 pixels). For each tile, the local gray-level histogram is computed. To prevent noise amplification in uniform shadow areas, "
        "histogram bins exceeding a clip limit of beta = 2.0 times the average bin height are clipped, and the excess counts are redistributed "
        "uniformly across all gray levels. Bilinear interpolation across tile boundaries eliminates boundary blocking artifacts, yielding a balanced "
        "local contrast matrix where both shallow sipes and deep circumferential grooves are clearly distinguishable."
    )

    add_heading_2(doc, "6.5 Morphological Operations, Structuring Elements, and Void Infilling")
    add_body_p(
        doc,
        "Following global binarization via Otsu's thresholding (which maximizes inter-class variance sigma_B^2(t)), raw binary masks exhibit "
        "fine salt-and-pepper noise and micro-fractures in solid rubber blocks caused by surface dust. The pipeline applies mathematical "
        "morphological closing (dilation followed by erosion) using structuring element B:"
    )
    add_body_p(
        doc,
        "A . B = (A (+) B) (-) B",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "where (+) denotes Minkowski dilation and (-) denotes Minkowski erosion. A 5x5 rectangular structuring element is utilized to bridge "
        "transverse sipe micro-voids while preserving the continuity of primary longitudinal circumferential evacuation channels."
    )

    add_heading_2(doc, "6.6 Adaptive Canny Edge Detection and Sobel Gradient Operators")
    add_body_p(
        doc,
        "Standard Canny edge detection relies on fixed empirical hysteresis thresholds (e.g., 50 and 150), which fail under non-uniform illumination "
        "and varying rubber reflectance. In underexposed tread regions, fixed thresholds fail to detect faint groove boundaries; in specular regions, "
        "they generate heavy noise artifacts. TreadVision implements a deterministic Otsu-gradient-based adaptive Canny thresholding algorithm "
        "(`compute_adaptive_canny_thresholds`). First, horizontal (S_x) and vertical (S_y) first-order spatial gradients are computed via 3x3 Sobel kernels:"
    )
    add_body_p(
        doc,
        "S_x = Sobel_x(I_{gray}, ksize=3),      S_y = Sobel_y(I_{gray}, ksize=3)",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "The continuous gradient magnitude matrix M is calculated and normalized to an 8-bit unsigned integer distribution M_{u8}:"
    )
    add_body_p(
        doc,
        "M(x, y) = sqrt(S_x(x, y)^2 + S_y(x, y)^2),      M_{u8}(x, y) = clip( (M(x, y) / max(M)) * 255, 0, 255 )",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "Otsu's thresholding algorithm is executed directly on the gradient magnitude distribution M_{u8} to determine the optimal bimodal separation "
        "threshold T_{otsu} that maximizes inter-class gradient variance. The high hysteresis threshold T_{high} is obtained by projecting T_{otsu} "
        "back to the unscaled gradient dynamic range, while the low threshold T_{low} is established at exactly 40% of T_{high}:"
    )
    add_body_p(
        doc,
        "T_{high} = (T_{otsu} / 255.0) * max(M),      T_{low} = 0.40 * T_{high}",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "To guarantee numerical stability and prevent degenerate thresholds on flat or noisy tyres, the final hysteresis bounds are clamped into "
        "rigorous physical operating envelopes: T_{lower} = clamp(T_{low}, 15, 120) and T_{upper} = clamp(T_{high}, 40, 220). "
        "Canny edge tracking with non-maximum suppression is then executed using [T_{lower}, T_{upper}]. Finally, structural edge filtering "
        "via connected components (cv2.connectedComponentsWithStats, min_size=12 px) purges isolated speckle noise while preserving coherent groove walls."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "pipeline_stages.png",
        "Figure 6.1: Visual Intermediate Representations Across Classical 10-Stage DIP Extraction",
        width_inches=5.8
    )

    add_heading_2(doc, "6.7 Second-Order Statistical Texture Extraction: GLCM Descriptors")
    add_body_p(
        doc,
        "While edge operators capture macro-boundaries, surface roughness requires second-order statistical modeling. The Gray-Level "
        "Co-occurrence Matrix (GLCM; Haralick et al., 1973) tabulates the joint conditional probability density P(i, j | d, theta) of gray "
        "levels i and j occurring at spatial displacement d = 1 across four discrete orientations theta in {0 deg, 45 deg, 90 deg, 135 deg}. "
        "From the normalized GLCM, six rotational-average descriptors are computed:"
    )
    add_bullet_p(doc, "Contrast: ", "SUM_{i,j} |i - j|^2 * P(i, j) — measures local intensity variation and tread groove sharpness.")
    add_bullet_p(doc, "Dissimilarity: ", "SUM_{i,j} |i - j| * P(i, j) — linear metric of local structural heterogeneity.")
    add_bullet_p(doc, "Homogeneity: ", "SUM_{i,j} [ P(i, j) / (1 + (i - j)^2) ] — measures smoothness; increases as tread grooves wear down.")
    add_bullet_p(doc, "Energy (ASM): ", "SUM_{i,j} P(i, j)^2 — measures textural uniformity and orderly repeating patterns.")
    add_bullet_p(doc, "Correlation: ", "SUM_{i,j} [ (i - mu_i)(j - mu_j) * P(i, j) / (sigma_i * sigma_j) ] — linear spatial gray-level dependence.")
    add_bullet_p(doc, "Angular Second Moment (ASM): ", "Re-verifies textural order across high-frequency directional siping.")

    add_heading_2(doc, "6.8 Moment Invariants: Hu Algebraic Moments for Shape Invariance")
    add_body_p(
        doc,
        "To characterize tread block geometry independently of camera distance, perspective translation, or tyre angular rotation, "
        "the pipeline computes Hu's seven non-linear moment invariants (Hu, 1962). For a continuous 2D intensity distribution f(x, y), "
        "the central moments mu_{p,q} are defined as:"
    )
    add_body_p(
        doc,
        "mu_{p,q} = SUM_x SUM_y [ (x - x_bar)^p * (y - y_bar)^q * f(x, y) ]",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "The normalized central moments eta_{p,q} = mu_{p,q} / (mu_{0,0})^gamma (where gamma = (p + q)/2 + 1) cancel spatial scaling. "
        "Hu moments h_1 through h_7 represent algebraic combinations of eta_{p,q} invariant under affine translation, scaling, and 2D planar rotation."
    )

    add_heading_2(doc, "6.9 Physical Wear-Specific Feature Engineering (Six Formulations)")
    add_body_p(
        doc,
        "Generic edge and texture features alone cannot fully capture mechanical tyre degradation. TreadVision formulates six bespoke "
        "domain-engineered wear descriptors that map directly to physical tyre wear physics (Table 6.1):"
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 6.1: Physical Wear-Specific Feature Mathematical Formulations").bold = True

    t_feat = doc.add_table(rows=7, cols=3)
    t_feat.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_feat.rows[0], [1.8, 2.2, 2.5])
    t_feat.rows[0].cells[0].paragraphs[0].text = "Wear Descriptor"
    t_feat.rows[0].cells[1].paragraphs[0].text = "Mathematical Formulation"
    t_feat.rows[0].cells[2].paragraphs[0].text = "Physical Degradation Indicator"

    w_data = [
        ("groove_to_land_contrast", "C_Michelson = (I_land - I_groove) / (I_land + I_groove + eps)", "Michelson optical contrast between groove shadow valleys and illuminated land crests; collapses toward zero as grooves wear down."),
        ("groove_visibility_ratio", "R_vis = Delta I_prominence / (I_max - I_min + eps)", "Longitudinal groove valley prominence normalized by dynamic range; measures distinctness of fluid channels."),
        ("sipe_visibility_freq", "F_sipe = N_sipe_pixels / (A_land + eps)", "Spatial density of fine lateral sipe incisions strictly within land blocks; sipes disappear completely in worn tyres."),
        ("local_groove_continuity", "C_groove = L_max_continuous / H_image", "Maximum unbroken vertical continuity of longitudinal evacuation channels; drops when channel integrity is breached."),
        ("local_texture_contrast", "sigma_local = (1/M) * SUM_k std(B_k)", "Mean local standard deviation across 32x32 tread block tiles; captures transition from smooth rubber to pitted worn aggregate."),
        ("groove_wall_gradient", "G_wall = (1/|E_boundary|) * SUM ||grad I||", "Mean boundary gradient slope across groove-land transitions; steep in new tyres, chamfered and shallow in worn tyres."),
    ]
    for idx, (fn, fm, ind) in enumerate(w_data, 1):
        row = t_feat.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.8, 2.2, 2.5])
        row.cells[0].paragraphs[0].text = fn
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = fm
        row.cells[2].paragraphs[0].text = ind

    add_heading_2(doc, "6.10 Unified 31-Dimensional Feature Fusion Assembly")
    add_body_p(
        doc,
        "The complete feature extraction engine unifies these four mathematical sub-vectors into a standardized 31-dimensional vector: "
        "x in R^31 = [ x_edge (5), x_texture (6), x_shape (14), x_wear (6) ]. Specifically, the 31 ordered dimensions comprise: "
        "(1-5) Edge features: `edge_total_density`, `edge_horiz_density`, `edge_vert_density`, `edge_orient_mean`, `edge_orient_std`; "
        "(6-11) GLCM texture features: `texture_contrast`, `texture_dissimilarity`, `texture_homogeneity`, `texture_energy`, `texture_correlation`, `texture_asm`; "
        "(12-18) Morphological shape descriptors: `shape_area_ratio`, `shape_perimeter_ratio`, `shape_aspect_ratio`, `shape_extent`, `shape_solidity`, `shape_circularity`, `shape_equiv_diameter`; "
        "(19-25) Hu moment invariants: `hu_moment_1` through `hu_moment_7`; and "
        "(26-31) Physical wear descriptors: `groove_to_land_contrast`, `groove_visibility_ratio`, `sipe_visibility_freq`, `local_groove_continuity`, `local_texture_contrast`, and `groove_wall_gradient`. "
        "StandardScaler normalizes each dimension z_i = (x_i - mu_i) / sigma_i using training set statistics, preventing magnitude "
        "dominance by large-scale geometric area metrics over subtle GLCM texture energy values."
    )

    add_heading_2(doc, "6.11 Multi-Criteria Forensic Tread Similarity Formulations")
    add_body_p(
        doc,
        "In forensic impression matching, candidate similarity is formulated as a multi-criteria normalized distance metric. "
        "The composite distance D_total between query impression Q and reference pattern R is computed as:"
    )
    add_body_p(
        doc,
        "D_total(Q, R) = w_e * D_edge(Q, R) + w_t * D_texture(Q, R) + w_s * D_shape(Q, R)",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "where weights are calibrated to w_e = 0.50 (edge correlation), w_t = 0.30 (GLCM texture), and w_s = 0.20 (contour shape). "
        "Edge distance D_edge computes normalized cross-correlation distance across adaptive Canny edge masks; D_texture computes "
        "Euclidean distance across normalized GLCM feature vectors; and D_shape computes minimum Hausdorff contour distance. "
        "Composite similarity is defined as S = max(0.0, 1.0 - D_total). When ORB keypoints are detectable, ORB descriptor Hamming distance "
        "is fused; if substrate noise precludes keypoint detection, weights automatically renormalize to 0.50/0.30/0.20, ensuring deterministic ranking."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "forensic_matching_visual.png",
        "Figure 6.2: Multi-Criteria Forensic Tread Pattern Matching and Feature Distance Decomposition",
        width_inches=5.8
    )

    add_heading_2(doc, "6.12 Experimental Image Processing Robustness Under Optical Perturbations")
    add_body_p(
        doc,
        "To validate vision pipeline invariance, 18 controlled experiments were executed across three baseline tyre images subjected to "
        "six optical transformations (Table 6.2). The pipeline achieved 100% extraction stability (18/18 valid 31-D vectors) and 88.9% "
        "classification invariance (16/18 predictions preserved). Two boundary shifts occurred at extreme limits: Moderate at -30% brightness "
        "shifted to Worn, and Worn under heavy additive Gaussian noise (sigma=15) shifted to Moderate. Zero Worn tyres ever shifted to Good."
    )

    p_tbl2 = doc.add_paragraph()
    format_paragraph(p_tbl2, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl2.add_run("Table 6.2: Controlled Optical Perturbation Robustness Testing Results").bold = True

    t_rob = doc.add_table(rows=7, cols=5)
    t_rob.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_rob.rows[0], [1.5, 1.2, 1.2, 1.2, 1.4])
    t_rob.rows[0].cells[0].paragraphs[0].text = "Optical Condition"
    t_rob.rows[0].cells[1].paragraphs[0].text = "Good Baseline"
    t_rob.rows[0].cells[2].paragraphs[0].text = "Moderate Baseline"
    t_rob.rows[0].cells[3].paragraphs[0].text = "Worn Baseline"
    t_rob.rows[0].cells[4].paragraphs[0].text = "Pipeline Stability"

    rob_data = [
        ("Original Baseline", "Good (1.00)", "Moderate (0.95)", "Worn (1.00)", "Invariant (3/3)"),
        ("-30% Brightness", "Good (0.92)", "Worn* (0.58)", "Worn (1.00)", "Shift (2/3)"),
        ("+30% Brightness", "Good (0.98)", "Moderate (0.88)", "Worn (0.94)", "Invariant (3/3)"),
        ("Gaussian Blur (5x5)", "Good (0.95)", "Moderate (0.90)", "Worn (0.92)", "Invariant (3/3)"),
        ("Affine Rotation (+-5 deg)", "Good (0.96)", "Moderate (0.92)", "Worn (0.98)", "Invariant (3/3)"),
        ("Gaussian Noise (sigma=15)", "Good (0.88)", "Moderate (0.82)", "Moderate* (0.54)", "Shift (2/3)"),
    ]
    for idx, (cond, g, m, w, st) in enumerate(rob_data, 1):
        row = t_rob.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.5, 1.2, 1.2, 1.2, 1.4])
        row.cells[0].paragraphs[0].text = cond
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = g
        row.cells[2].paragraphs[0].text = m
        row.cells[3].paragraphs[0].text = w
        row.cells[4].paragraphs[0].text = st
