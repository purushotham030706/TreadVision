"""
TreadVision: Final Academic Presentation Generator (.pptx)
Generates a 14-slide widescreen (16:9) presentation conforming to JSS STU guidelines.
Uses deep dark slate theme (#0B1120 / #0F172A), crisp typography, modular card layouts,
key metric callout badges, and embedded high-resolution diagrams.
"""
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "final_submission"
ASSETS_DIR = OUTPUT_DIR / "assets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Theme Palette (Deep Modern Slate & High-Contrast Tech Accents)
BG_COLOR = RGBColor(11, 17, 32)         # #0B1120 Dark Navy Canvas
CARD_BG = RGBColor(26, 36, 56)          # #1A2438 Slate 850 Card
CARD_BORDER = RGBColor(51, 65, 85)      # #334155 Slate 700 Border
TEXT_LIGHT = RGBColor(248, 250, 252)    # #F8FAFC Pure White
TEXT_MUTED = RGBColor(148, 163, 184)    # #94A3B8 Slate 400
TEXT_SUBTLE = RGBColor(100, 116, 139)   # #64748B Slate 500
ACCENT_BLUE = RGBColor(56, 189, 248)    # #38BDF8 Electric Sky Blue
ACCENT_TEAL = RGBColor(45, 212, 191)    # #2DD4BF Mint Teal
ACCENT_AMBER = RGBColor(251, 191, 36)   # #FBBF24 Amber Warning/Callout
ACCENT_RED = RGBColor(248, 113, 113)    # #F87171 Crimson Accent


def set_slide_background(slide):
    """Set solid dark slate background for slide."""
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = BG_COLOR


def add_header(slide, title_text: str, category_text: str = "TREADVISION  |  MINI-PROJECT 24CS551"):
    """Render top header bar with category and title."""
    # Category breadcrumb
    tx_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
    tf = tx_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p_cat = tf.paragraphs[0]
    p_cat.text = category_text.upper()
    p_cat.font.name = "Calibri"
    p_cat.font.size = Pt(11)
    p_cat.font.bold = True
    p_cat.font.color.rgb = ACCENT_BLUE

    # Slide Title
    p_title = tf.add_paragraph()
    p_title.text = title_text
    p_title.font.name = "Calibri"
    p_title.font.size = Pt(24)
    p_title.font.bold = True
    p_title.font.color.rgb = TEXT_LIGHT
    p_title.space_before = Pt(4)


def add_card(slide, left, top, width, height, title: str = None, border_color=CARD_BORDER):
    """Create a rounded rectangular card container for structured layout."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = border_color
    card.line.width = Pt(1.2)
    
    if title:
        tx_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.18), width - Inches(0.4), Inches(0.4))
        tf = tx_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Calibri"
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = ACCENT_BLUE
    return card


def add_bullet_point(tf, bold_prefix: str, text: str, font_size: int = 12, space_after: int = 8, bullet_char: str = "? "):
    """Add styled bullet point to a text frame."""
    p = tf.add_paragraph()
    p.font.name = "Calibri"
    p.font.size = Pt(font_size)
    p.space_before = Pt(3)
    p.space_after = Pt(space_after)
    
    # Bullet symbol
    r_sym = p.add_run()
    r_sym.text = bullet_char
    r_sym.font.bold = True
    r_sym.font.color.rgb = ACCENT_BLUE
    
    if bold_prefix:
        r_pre = p.add_run()
        r_pre.text = bold_prefix
        r_pre.font.bold = True
        r_pre.font.color.rgb = TEXT_LIGHT
        
    r_txt = p.add_run()
    r_txt.text = text
    r_txt.font.bold = False
    r_txt.font.color.rgb = TEXT_MUTED


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1)

    # University Logo
    logo_path = ASSETS_DIR / "jss_logo.png"
    if logo_path.exists():
        s1.shapes.add_picture(str(logo_path), Inches(0.8), Inches(0.7), width=Inches(3.8))

    # Project Header
    tb_title = s1.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(2.4))
    tf1 = tb_title.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_top = tf1.margin_right = tf1.margin_bottom = 0

    p_badge = tf1.paragraphs[0]
    p_badge.text = "IMAGE PROCESSING & COMPUTER VISION (24CS551)  |  MINI-PROJECT 2026"
    p_badge.font.name = "Calibri"
    p_badge.font.size = Pt(12)
    p_badge.font.bold = True
    p_badge.font.color.rgb = ACCENT_BLUE

    p_main = tf1.add_paragraph()
    p_main.text = "TREADVISION"
    p_main.font.name = "Calibri"
    p_main.font.size = Pt(40)
    p_main.font.bold = True
    p_main.font.color.rgb = TEXT_LIGHT
    p_main.space_before = Pt(4)

    p_sub = tf1.add_paragraph()
    p_sub.text = "Non-Contact Tyre Tread Wear Classification, Forensic Impression Matching & Vehicle Fitment Intelligence"
    p_sub.font.name = "Calibri"
    p_sub.font.size = Pt(17)
    p_sub.font.color.rgb = ACCENT_TEAL
    p_sub.space_before = Pt(6)

    # Cards for Meta & Authors
    c_team = add_card(s1, Inches(0.8), Inches(4.7), Inches(6.8), Inches(2.2), title="PROJECT TEAM (GROUP 1 - SECTION D)")
    tb_t = s1.shapes.add_textbox(Inches(1.0), Inches(5.2), Inches(6.4), Inches(1.6))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0

    authors = [
        ("Purushotham Mahesh", "01JST24UCS112", "Project Lead & Lead Developer"),
        ("Gaurang Luthra", "01JST24UCS039", "Computer Vision & Image Processing Engineer"),
        ("Aditya G", "02JST24UCS005", "Testing & Quality Assurance Engineer"),
        ("Shaurya Kumar", "02JST24UCS101", "Database & Backend Developer")
    ]
    for idx, (nm, usn, role) in enumerate(authors):
        p = tf_t.add_paragraph() if idx > 0 else tf_t.paragraphs[0]
        p.font.name = "Calibri"
        p.font.size = Pt(11)
        p.space_after = Pt(2)
        r0 = p.add_run()
        r0.text = f"• {nm} "
        r0.font.bold = True
        r0.font.color.rgb = TEXT_LIGHT
        r1 = p.add_run()
        r1.text = f"({usn})  "
        r1.font.color.rgb = ACCENT_BLUE
        r2 = p.add_run()
        r2.text = role
        r2.font.color.rgb = TEXT_MUTED

    c_guide = add_card(s1, Inches(7.8), Inches(4.7), Inches(4.7), Inches(2.2), title="PROJECT GUIDE & INSTITUTION")
    tb_g = s1.shapes.add_textbox(Inches(8.0), Inches(5.2), Inches(4.3), Inches(1.6))
    tf_g = tb_g.text_frame
    tf_g.word_wrap = True
    tf_g.margin_left = tf_g.margin_top = tf_g.margin_right = tf_g.margin_bottom = 0

    p_gd = tf_g.paragraphs[0]
    p_gd.text = "Dr. Trisiladevi C. Nagavi, Ph.D."
    p_gd.font.bold = True
    p_gd.font.size = Pt(13)
    p_gd.font.color.rgb = TEXT_LIGHT
    
    p_pos = tf_g.add_paragraph()
    p_pos.text = "Associate Professor, Department of Computer Science & Engineering\nS J College of Engineering, JSS Science & Technology University\nMysuru  570006, Karnataka, India"
    p_pos.font.size = Pt(11)
    p_pos.font.color.rgb = TEXT_MUTED
    p_pos.space_before = Pt(4)

    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT & MOTIVATION
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2)
    add_header(s2, "Problem Statement & Real-World Motivation")

    # Left Column: The Problem
    add_card(s2, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.3), title="THE TRANSPORT SAFETY & FORENSIC CHALLENGE")
    tb_s2_l = s2.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(4.5))
    tf_s2_l = tb_s2_l.text_frame
    tf_s2_l.word_wrap = True
    tf_s2_l.margin_left = tf_s2_l.margin_top = tf_s2_l.margin_right = tf_s2_l.margin_bottom = 0

    add_bullet_point(tf_s2_l, "Subjective & Dangerous Inspection: ", "Manual tyre depth gauges are prone to parallax errors, irregular groove placement, and inspector safety hazards on busy roadways.", font_size=12, space_after=12)
    add_bullet_point(tf_s2_l, "Catastrophic Aquaplaning Risk: ", "Tyres below 1.6 mm legal tread depth experience up to 70% longer wet braking distances and severe loss of directional steering control.", font_size=12, space_after=12)
    add_bullet_point(tf_s2_l, "Prohibitive Specialized Hardware: ", "Commercial optical profiling systems cost over $25,000, limiting automated tyre safety checks at municipal toll gates or checkpoints.", font_size=12, space_after=12)
    add_bullet_point(tf_s2_l, "Investigative Triage Gap: ", "Hit-and-run crime scenes feature tyre impressions in dirt/mud without rapid, automated digital correlation to reference vehicle fitments.", font_size=12, space_after=8)

    # Right Column: The TreadVision Solution
    add_card(s2, Inches(6.8), Inches(1.5), Inches(5.7), Inches(5.3), title="THE TREADVISION VISION-BASED PARADIGM")
    tb_s2_r = s2.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(4.5))
    tf_s2_r = tb_s2_r.text_frame
    tf_s2_r.word_wrap = True
    tf_s2_r.margin_left = tf_s2_r.margin_top = tf_s2_r.margin_right = tf_s2_r.margin_bottom = 0

    add_bullet_point(tf_s2_r, "Non-Contact Optical Inspection: ", "Uses standard digital camera / smartphone imagery to eliminate physical contact, sensor wear, and mechanical alignment errors.", font_size=12, space_after=12)
    add_bullet_point(tf_s2_r, "10-Stage Deterministic Pipeline: ", "Converts raw RGB tyre photos into noise-filtered, contrast-enhanced, edge-detected representations under varying ambient lighting.", font_size=12, space_after=12)
    add_bullet_point(tf_s2_r, "Rigorous 31-D Feature Extraction: ", "Combines GLCM texture, morphological shape, Canny edge descriptors, Hu moments, and 6 physical wear-specific metrics.", font_size=12, space_after=12)
    add_bullet_point(tf_s2_r, "Explainable AI (SHAP): ", "Provides game-theoretic validation ensuring model predictions reflect physical tread degradation, not pattern memorization.", font_size=12, space_after=8)

    # =========================================================================
    # SLIDE 3: OBJECTIVES & SCOPE BOUNDARIES
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3)
    add_header(s3, "Project Objectives & Technical Scope")

    # 3 Column Cards
    col_w = Inches(3.64)
    # Card 1: Classical Vision
    add_card(s3, Inches(0.8), Inches(1.5), col_w, Inches(5.3), title="1. DIGITAL IMAGE PROCESSING")
    tb_c1 = s3.shapes.add_textbox(Inches(1.0), Inches(2.1), col_w - Inches(0.4), Inches(4.5))
    tf_c1 = tb_c1.text_frame
    tf_c1.word_wrap = True
    tf_c1.margin_left = tf_c1.margin_top = tf_c1.margin_right = tf_c1.margin_bottom = 0
    add_bullet_point(tf_c1, "Dimension Normalization: ", "Aspect-preserving scaling to 512  512 pixels with letterbox padding.", font_size=11, space_after=10)
    add_bullet_point(tf_c1, "Denoising & Contrast: ", "Bilateral edge-preserving filter (?s=75, ?r=75) + CLAHE contrast enhancement.", font_size=11, space_after=10)
    add_bullet_point(tf_c1, "Contact Patch Masking: ", "Otsu automated binarization with morphological closing to isolate rubber tread.", font_size=11, space_after=10)
    add_bullet_point(tf_c1, "Adaptive Canny: ", "Median-derived dynamic thresholds eliminating manual trial-and-error.", font_size=11, space_after=6)

    # Card 2: ML & Wear Classification
    add_card(s3, Inches(4.84), Inches(1.5), col_w, Inches(5.3), title="2. 31-D FEATURE ML & SHAP")
    tb_c2 = s3.shapes.add_textbox(Inches(5.04), Inches(2.1), col_w - Inches(0.4), Inches(4.5))
    tf_c2 = tb_c2.text_frame
    tf_c2.word_wrap = True
    tf_c2.margin_left = tf_c2.margin_top = tf_c2.margin_right = tf_c2.margin_bottom = 0
    add_bullet_point(tf_c2, "31-D Feature Vector: ", "Edges (5), GLCM Texture (6), Shape (7), Hu Moments (7), Wear Descriptors (6).", font_size=11, space_after=10)
    add_bullet_point(tf_c2, "Random Forest Ensemble: ", "150 estimators with balanced class weights; Good / Moderate / Worn classification.", font_size=11, space_after=10)
    add_bullet_point(tf_c2, "LOCPO Validation: ", "Leave-One-CAD-Pattern-Out across 4 master tread patterns ensuring zero leakage.", font_size=11, space_after=10)
    add_bullet_point(tf_c2, "SHAP Explainability: ", "Game-theoretic feature attribution decomposing predictions to machine level.", font_size=11, space_after=6)

    # Card 3: Forensic & DBMS
    add_card(s3, Inches(8.88), Inches(1.5), col_w, Inches(5.3), title="3. FORENSICS & VEHICLE DBMS")
    tb_c3 = s3.shapes.add_textbox(Inches(9.08), Inches(2.1), col_w - Inches(0.4), Inches(4.5))
    tf_c3 = tb_c3.text_frame
    tf_c3.word_wrap = True
    tf_c3.margin_left = tf_c3.margin_top = tf_c3.margin_right = tf_c3.margin_bottom = 0
    add_bullet_point(tf_c3, "Decoupled Architecture: ", "Forensic matching operates independently from wear classification models.", font_size=11, space_after=10)
    add_bullet_point(tf_c3, "Bounded L1 Distance: ", "Multi-criteria similarity metric (Edge 50%, Texture 30%, Shape 20%).", font_size=11, space_after=10)
    add_bullet_point(tf_c3, "ORB Keypoint Homography: ", "Scale- and rotation-invariant keypoint alignment against pattern catalogue.", font_size=11, space_after=10)
    add_bullet_point(tf_c3, "ACID Relational DBMS: ", "SQLite/SQLAlchemy schema linking tyre profiles to OEM vehicle fitments.", font_size=11, space_after=6)

    # =========================================================================
    # SLIDE 4: SYSTEM ARCHITECTURE
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4)
    add_header(s4, "Overall System Architecture & Multi-Module Dataflow")

    # Embed Architecture Diagram
    arch_img = ASSETS_DIR / "system_architecture.png"
    if arch_img.exists():
        s4.shapes.add_picture(str(arch_img), Inches(0.8), Inches(1.5), width=Inches(7.2))

    # Right Side Explanatory Card
    add_card(s4, Inches(8.3), Inches(1.5), Inches(4.2), Inches(5.3), title="KEY ARCHITECTURAL HIGHLIGHTS")
    tb_s4 = s4.shapes.add_textbox(Inches(8.5), Inches(2.1), Inches(3.8), Inches(4.5))
    tf_s4 = tb_s4.text_frame
    tf_s4.word_wrap = True
    tf_s4.margin_left = tf_s4.margin_top = tf_s4.margin_right = tf_s4.margin_bottom = 0

    add_bullet_point(tf_s4, "Strict Decoupling: ", "Wear classification and Forensic matching share preprocessing but execute isolated scoring pipelines.", font_size=11, space_after=12)
    add_bullet_point(tf_s4, "Deterministic Pipeline: ", "Zero stochastic components in feature extraction, ensuring 100% bit-exact reproducible feature vectors.", font_size=11, space_after=12)
    add_bullet_point(tf_s4, "ACID Data Layer: ", "Foreign keys enforced; transactional persistence for all tyre, fitment, and vehicle records.", font_size=11, space_after=12)
    add_bullet_point(tf_s4, "Interactive Frontend: ", "Streamlit UI provides real-time wear analysis, forensic triage ranking, and vehicle lookups.", font_size=11, space_after=8)

    # =========================================================================
    # SLIDE 5: CLASSICAL DIP PIPELINE
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5)
    add_header(s5, "10-Stage Classical Digital Image Processing Pipeline")

    # Embed Pipeline Stages Visual
    pipe_img = ASSETS_DIR / "pipeline_stages.png"
    if pipe_img.exists():
        s5.shapes.add_picture(str(pipe_img), Inches(0.8), Inches(1.5), width=Inches(7.6))

    # Right Card: Stage descriptions
    add_card(s5, Inches(8.7), Inches(1.5), Inches(3.8), Inches(5.3), title="10-STAGE BREAKDOWN")
    tb_s5 = s5.shapes.add_textbox(Inches(8.9), Inches(2.1), Inches(3.4), Inches(4.5))
    tf_s5 = tb_s5.text_frame
    tf_s5.word_wrap = True
    tf_s5.margin_left = tf_s5.margin_top = tf_s5.margin_right = tf_s5.margin_bottom = 0

    stages = [
        ("1. Ingestion: ", "Aspect-preserved 512  512 scaling"),
        ("2. Luminance: ", "ITU-R BT.601 grayscale transform"),
        ("3. Bilateral: ", "Edge-preserving spatial smoothing"),
        ("4. CLAHE: ", "Local contrast enhancement (clip 2.0)"),
        ("5. Otsu Mask: ", "Automatic inter-class variance threshold"),
        ("6. Morphology: ", "Closing 55 to seal rubber voids"),
        ("7. Canny: ", "Median-based adaptive edge derivation"),
        ("8. Gradient: ", "High-frequency Sobel directional filter"),
        ("9. Masking: ", "Contact-patch ROI extraction"),
        ("10. Vectors: ", "Extraction of 31-D physical metrics")
    ]
    for pfx, st_txt in stages:
        add_bullet_point(tf_s5, pfx, st_txt, font_size=10, space_after=3)

    # =========================================================================
    # SLIDE 6: ADAPTIVE CANNY DERIVATIONS
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6)
    add_header(s6, "Adaptive Canny Edge Detection & Mathematical Formulations")

    # Left Column: Formulation Card
    add_card(s6, Inches(0.8), Inches(1.5), Inches(5.7), Inches(5.3), title="MATHEMATICAL FORMULATION")
    tb_s6_l = s6.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.3), Inches(4.5))
    tf_s6_l = tb_s6_l.text_frame
    tf_s6_l.word_wrap = True
    tf_s6_l.margin_left = tf_s6_l.margin_top = tf_s6_l.margin_right = tf_s6_l.margin_bottom = 0

    add_bullet_point(tf_s6_l, "Median Intensity Calculation:\n", "v = median(I_CLAHE)\nComputes central tendency of equalized contact patch pixels.", font_size=11, space_after=12)
    add_bullet_point(tf_s6_l, "Dual Dynamic Hysteresis Thresholds:\n", "T_lower = max(0, (1 - ?)  v)\nT_upper = min(255, (1 + ?)  v)\nwhere ? ? [0.25, 0.40] is dynamically tuned to local image variance.", font_size=11, space_after=12)
    add_bullet_point(tf_s6_l, "Gradient Magnitude & Non-Max Suppression:\n", "M(x, y) = sqrt(G_x^2 + G_y^2),  ?(x, y) = arctan(G_y / G_x)\nThins broad ridge responses into 1-pixel wide edge candidates.", font_size=11, space_after=8)

    # Right Column: Comparative Advantage Card
    add_card(s6, Inches(6.8), Inches(1.5), Inches(5.7), Inches(5.3), title="ENGINEERING ADVANTAGES OVER STATIC CANNY")
    tb_s6_r = s6.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(4.5))
    tf_s6_r = tb_s6_r.text_frame
    tf_s6_r.word_wrap = True
    tf_s6_r.margin_left = tf_s6_r.margin_top = tf_s6_r.margin_right = tf_s6_r.margin_bottom = 0

    add_bullet_point(tf_s6_r, "Zero Manual Tuning: ", "Eliminates hardcoded (50, 150) thresholds that fail drastically when ambient sunlight or flash lighting varies.", font_size=12, space_after=14)
    add_bullet_point(tf_s6_r, "Suppression of Rubber Texture Noise: ", "Low-contrast sidewall noise is automatically rejected below T_lower, preventing false edge clutter.", font_size=12, space_after=14)
    add_bullet_point(tf_s6_r, "Preservation of Critical Sipes: ", "Hysteresis tracking retains faint, continuous longitudinal sipes essential for remaining tread lifespan estimation.", font_size=12, space_after=14)
    add_bullet_point(tf_s6_r, "Robustness Validated: ", "Maintained 100% extraction stability across 18 severe optical perturbation tests.", font_size=12, space_after=8)

    # =========================================================================
    # SLIDE 7: 31-D FEATURE REPRESENTATION
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7)
    add_header(s7, "31-Dimensional Feature Representation Across 5 Domains")

    # 5 Sub-Cards
    c_w = Inches(2.18)
    gap = Inches(0.2)
    left_start = Inches(0.8)

    domains = [
        ("EDGE DESCRIPTORS", "5 Features", [
            ("Edge Density: ", "Fraction of edge pixels in patch"),
            ("H-V Ratio: ", "Longitudinal vs lateral groove ratio"),
            ("Orientation Entropy: ", "Disorder of edge angles"),
            ("Edge Variance: ", "Spatial distribution of edges"),
            ("Corner Response: ", "Harris corner feature density")
        ]),
        ("GLCM TEXTURE", "6 Features", [
            ("Contrast: ", "Local intensity variations"),
            ("Dissimilarity: ", "Linear gray-level difference"),
            ("Homogeneity: ", "Closeness of elemental distribution"),
            ("Energy (ASM): ", "Orderliness of tread surface"),
            ("Correlation: ", "Gray-level linear dependency"),
            ("Angular Moment: ", "Texture uniformity metric")
        ]),
        ("MORPHOLOGICAL SHAPE", "7 Features", [
            ("Area Ratio: ", "Contact patch relative area"),
            ("Perimeter: ", "External boundary pixel count"),
            ("Circularity: ", "Isoperimetric quotient"),
            ("Solidity: ", "Convex hull area fraction"),
            ("Eccentricity: ", "Focal distance to major axis"),
            ("Axis Ratio: ", "Major / minor ellipse axes"),
            ("Extent: ", "Bounding box filling ratio")
        ]),
        ("HU INVARIANT MOMENTS", "7 Features", [
            ("?1: ", "Inertia moment (scale/rot inv)"),
            ("?2: ", "Difference moment"),
            ("?3: ", "Skewness moment"),
            ("?4: ", "Higher-order symmetry"),
            ("?5: ", "Skewness / rotation invariant"),
            ("?6: ", "Planar distortion metric"),
            ("?7: ", "Skew invariant moment")
        ]),
        ("WEAR-SPECIFIC METRICS", "6 Features", [
            ("Void Ratio: ", "Inter-tread groove area %"),
            ("Groove Continuity: ", "Longitudinal channel length"),
            ("Rib Count: ", "Detected circumferential ribs"),
            ("Rib Height Ratio: ", "Depth proxy from contrast"),
            ("Wall Gradient: ", "Groove edge slope steepness"),
            ("Sipe Density: ", "Micro-groove frequency")
        ])
    ]

    for d_idx, (d_title, d_sub, d_items) in enumerate(domains):
        x = left_start + d_idx * (c_w + gap)
        add_card(s7, x, Inches(1.5), c_w, Inches(5.3), title=d_title)
        
        # Subtitle
        tx_sub = s7.shapes.add_textbox(x + Inches(0.15), Inches(2.0), c_w - Inches(0.3), Inches(0.3))
        p_sb = tx_sub.text_frame.paragraphs[0]
        p_sb.text = d_sub
        p_sb.font.name = "Calibri"
        p_sb.font.size = Pt(11)
        p_sb.font.bold = True
        p_sb.font.color.rgb = ACCENT_AMBER

        tb = s7.shapes.add_textbox(x + Inches(0.15), Inches(2.4), c_w - Inches(0.3), Inches(4.3))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        for pfx, desc in d_items:
            add_bullet_point(tf, pfx, desc, font_size=9.5, space_after=6)

    # =========================================================================
    # SLIDE 8: MACHINE LEARNING WEAR CLASSIFICATION
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8)
    add_header(s8, "Machine Learning Wear Classification & LOCPO Cross-Validation")

    # Embed Wear Classes Visual
    wear_img = ASSETS_DIR / "tyre_wear_classes.png"
    if wear_img.exists():
        s8.shapes.add_picture(str(wear_img), Inches(0.8), Inches(1.5), width=Inches(7.2))

    # Right Card: Model details & LOCPO
    add_card(s8, Inches(8.3), Inches(1.5), Inches(4.2), Inches(5.3), title="MODEL & EVALUATION PROTOCOL")
    tb_s8 = s8.shapes.add_textbox(Inches(8.5), Inches(2.1), Inches(3.8), Inches(4.5))
    tf_s8 = tb_s8.text_frame
    tf_s8.word_wrap = True
    tf_s8.margin_left = tf_s8.margin_top = tf_s8.margin_right = tf_s8.margin_bottom = 0

    add_bullet_point(tf_s8, "Production Classifier: ", "Random Forest ensemble (150 decision trees, max depth 10, balanced class subsampling).", font_size=11, space_after=10)
    add_bullet_point(tf_s8, "Condition Categories: ", "Good (>6.0 mm legal tread), Moderate (3.0-5.0 mm cautionary), and Worn (<2.0 mm unsafe).", font_size=11, space_after=10)
    add_bullet_point(tf_s8, "LOCPO Cross-Validation: ", "Leave-One-CAD-Pattern-Out across 4 master CAD patterns to prevent pattern memorization.", font_size=11, space_after=10)
    add_bullet_point(tf_s8, "Out-of-Fold Performance: ", "Generalization Accuracy = 94.44% (34/36 correct), Macro F1 = 0.9441; Folds 1, 2, 4 = 100%, Fold 3 = 77.78% (Turanza T005).", font_size=11, space_after=10)
    add_bullet_point(tf_s8, "Zero Unsafe Flips: ", "Zero Worn tyres were misclassified as Good in synthetic validation.", font_size=11, space_after=6)

    # =========================================================================
    # SLIDE 9: FORENSIC TREAD IMPRESSION MATCHER
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9)
    add_header(s9, "Forensic Tread Impression Matcher & Candidate Retrieval")

    # Embed Forensic Visual
    for_img = ASSETS_DIR / "forensic_matching_visual.png"
    if for_img.exists():
        s9.shapes.add_picture(str(for_img), Inches(0.8), Inches(1.5), width=Inches(7.0))

    # Right Card: Forensic Matcher Details
    add_card(s9, Inches(8.1), Inches(1.5), Inches(4.4), Inches(5.3), title="FORENSIC MATCHING ENGINE")
    tb_s9 = s9.shapes.add_textbox(Inches(8.3), Inches(2.1), Inches(4.0), Inches(4.5))
    tf_s9 = tb_s9.text_frame
    tf_s9.word_wrap = True
    tf_s9.margin_left = tf_s9.margin_top = tf_s9.margin_right = tf_s9.margin_bottom = 0

    add_bullet_point(tf_s9, "Fully Decoupled Engine: ", "Independent from wear classification models; evaluates tyre pattern geometry directly.", font_size=11, space_after=10)
    add_bullet_point(tf_s9, "Multi-Criteria Distance Metric:\n", "D_total = 0.50  D_edge + 0.30  D_texture + 0.20  D_shape\nBounded L1 distance normalized in [0, 1].", font_size=11, space_after=10)
    add_bullet_point(tf_s9, "ORB Keypoint Homography: ", "Extracts FAST keypoints with BRIEF descriptors; robust to rotation and scale changes.", font_size=11, space_after=10)
    add_bullet_point(tf_s9, "Qualitative Match Tiers:\n", " High Similarity Match: Score ? 80%\n Moderate Match: 60% - 79%\n Low / Inconclusive: < 60%", font_size=11, space_after=10)
    add_bullet_point(tf_s9, "Zero False Certainty: ", "Operates strictly as an investigative triage tool; no unsupportable probabilistic claims.", font_size=11, space_after=6)

    # =========================================================================
    # SLIDE 10: RELATIONAL DATABASE & VEHICLE FITMENTS
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10)
    add_header(s10, "Relational Database & Vehicle Fitment Intelligence")

    # Embed ER Diagram
    er_img = ASSETS_DIR / "database_er_diagram.png"
    if er_img.exists():
        s10.shapes.add_picture(str(er_img), Inches(0.8), Inches(1.5), width=Inches(7.0))

    # Right Card: Database & Fitment Intelligence
    add_card(s10, Inches(8.1), Inches(1.5), Inches(4.4), Inches(5.3), title="DBMS SCHEMA & VEHICLE LINKAGE")
    tb_s10 = s10.shapes.add_textbox(Inches(8.3), Inches(2.1), Inches(4.0), Inches(4.5))
    tf_s10 = tb_s10.text_frame
    tf_s10.word_wrap = True
    tf_s10.margin_left = tf_s10.margin_top = tf_s10.margin_right = tf_s10.margin_bottom = 0

    add_bullet_point(tf_s10, "ACID-Compliant Architecture: ", "SQLite relational database managed via SQLAlchemy ORM with foreign key cascades.", font_size=11, space_after=10)
    add_bullet_point(tf_s10, "Verified Entity Inventory: ", "6 master tyre models, 6 pattern profiles, 19 standard tyre sizes, 7 benchmark vehicle models.", font_size=11, space_after=10)
    add_bullet_point(tf_s10, "21 Verified OEM Fitments: ", "Maps tyres directly to passenger cars, electric vehicles, and commercial light trucks.", font_size=11, space_after=10)
    add_bullet_point(tf_s10, "Reverse Fitment Lookup: ", "Investigators can input recovered tread width & rim diameter to query matching suspect vehicles.", font_size=11, space_after=10)
    add_bullet_point(tf_s10, "Inspection Audit Trail: ", "Stores timestamped test records, predicted wear classes, and operator notes permanently.", font_size=11, space_after=6)

    # =========================================================================
    # SLIDE 11: CONTROLLED PERTURBATION TESTING
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11)
    add_header(s11, "Controlled Optical Perturbation & Robustness Testing")

    # Left Card: Summary Stats
    add_card(s11, Inches(0.8), Inches(1.5), Inches(4.8), Inches(5.3), title="18-CHECK CONTROLLED EXPERIMENT")
    tb_s11_l = s11.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(4.4), Inches(4.5))
    tf_s11_l = tb_s11_l.text_frame
    tf_s11_l.word_wrap = True
    tf_s11_l.margin_left = tf_s11_l.margin_top = tf_s11_l.margin_right = tf_s11_l.margin_bottom = 0

    add_bullet_point(tf_s11_l, "100% Extraction Stability: ", "18 / 18 physical perturbation checks extracted exactly 31 features with zero pipeline crashes.", font_size=11, space_after=12)
    add_bullet_point(tf_s11_l, "88.9% Classification Invariance: ", "16 / 18 tests maintained perfect label consistency under severe ambient distortions.", font_size=11, space_after=12)
    add_bullet_point(tf_s11_l, "Tested Perturbation Types:\n", " Brightness -30% (underexposure)\n Brightness +30% (overexposure)\n Gaussian Blur (55 smoothing)\n Rotation +5 (perspective tilt)\n Gaussian Noise (? = 15)", font_size=11, space_after=10)

    # Right Card: Boundary Shift Analysis
    add_card(s11, Inches(5.9), Inches(1.5), Inches(6.6), Inches(5.3), title="PHYSICAL BOUNDARY FLIP ROOT-CAUSE ANALYSIS")
    tb_s11_r = s11.shapes.add_textbox(Inches(6.1), Inches(2.1), Inches(6.2), Inches(4.5))
    tf_s11_r = tb_s11_r.text_frame
    tf_s11_r.word_wrap = True
    tf_s11_r.margin_left = tf_s11_r.margin_top = tf_s11_r.margin_right = tf_s11_r.margin_bottom = 0

    add_bullet_point(tf_s11_r, "Case 1: Moderate ? Worn under -30% Brightness: ", "Severe underexposure suppresses faint sipe edges in shadow regions. The model perceives reduced groove density, transitioning across the conservative safety boundary. In automotive safety, a conservative worn classification is physically safer than a false good.", font_size=11, space_after=14)
    add_bullet_point(tf_s11_r, "Case 2: Worn ? Moderate under ? = 15 Gaussian Noise: ", "High-frequency artificial grain injects synthetic texture dissimilarity into bald rubber regions. The model misinterprets high-frequency noise grain as residual tread micro-texture.", font_size=11, space_after=14)
    add_bullet_point(tf_s11_r, "Honest Scientific Reporting: ", "These edge cases are reported transparently without post-hoc threshold tweaking or artificial data manipulation.", font_size=11, space_after=8)

    # =========================================================================
    # SLIDE 12: SHAP EXPLAINABILITY
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12)
    add_header(s12, "Game-Theoretic SHAP Explainability & Physical Wear Grounding")

    # Embed 2 SHAP figures side-by-side or stacked
    f1 = ASSETS_DIR / "fig01_global_shap_feature_importance.png"
    f2 = ASSETS_DIR / "fig02_shap_beeswarm_plot.png"
    if f1.exists() and f2.exists():
        s12.shapes.add_picture(str(f1), Inches(0.8), Inches(1.5), width=Inches(5.7))
        s12.shapes.add_picture(str(f2), Inches(6.8), Inches(1.5), width=Inches(5.7))

    # Bottom Overlay Card
    add_card(s12, Inches(0.8), Inches(5.1), Inches(11.7), Inches(1.9), title="KEY SHAP EXPLAINABILITY DISCOVERIES")
    tb_s12 = s12.shapes.add_textbox(Inches(1.0), Inches(5.5), Inches(11.3), Inches(1.4))
    tf_s12 = tb_s12.text_frame
    tf_s12.word_wrap = True
    tf_s12.margin_left = tf_s12.margin_top = tf_s12.margin_right = tf_s12.margin_bottom = 0

    add_bullet_point(tf_s12, "Top Global Discriminators: ", "GLCM texture_dissimilarity (Rank 1, E[|SHAP|] = 0.0547), texture_homogeneity (Rank 2, 0.0352), shape_area_ratio (Rank 3, 0.0315). Wear descriptor groove_wall_gradient ranked #7 globally (0.0244).", font_size=10.5, space_after=4)
    add_bullet_point(tf_s12, "Directional Physics: ", "High texture_homogeneity pushes strongly toward Worn (+0.0527, ? = +0.82) and away from Good (-0.74). As tread grooves wear smooth, rubber surface homogeneity increases dramatically.", font_size=10.5, space_after=4)
    add_bullet_point(tf_s12, "Efficiency Axiom & Collinearity Audit: ", "Reconstruction error < 3.2  10^-16. Interventional audit confirmed SHAP partitions credit across correlated GLCM features without altering global ranking.", font_size=10.5, space_after=2)

    # =========================================================================
    # SLIDE 13: 50:50 IMPLEMENTATION BREAKDOWN & TESTING
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_background(s13)
    add_header(s13, "System Verification & Departmental 50:50 Marking Guideline")

    # Left Card: 50% Established Libraries
    add_card(s13, Inches(0.8), Inches(1.5), Inches(3.64), Inches(5.3), title="ESTABLISHED TOOLS (<= 50% CRITERIA)")
    tb_s13_l = s13.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(3.24), Inches(4.5))
    tf_s13_l = tb_s13_l.text_frame
    tf_s13_l.word_wrap = True
    tf_s13_l.margin_left = tf_s13_l.margin_top = tf_s13_l.margin_right = tf_s13_l.margin_bottom = 0

    add_bullet_point(tf_s13_l, "OpenCV (cv2): ", "Bilateral filter, grayscale luminance, basic Canny building blocks, morphological kernels, ORB matcher.", font_size=11, space_after=12)
    add_bullet_point(tf_s13_l, "scikit-learn: ", "RandomForestClassifier ensemble, StandardScaler normalization, LabelEncoder, LOCPO cross-validation iterators.", font_size=11, space_after=12)
    add_bullet_point(tf_s13_l, "scikit-image: ", "graycomatrix & graycoprops for Gray-Level Co-occurrence Matrix texture extraction.", font_size=11, space_after=12)
    add_bullet_point(tf_s13_l, "Infrastructure: ", "Streamlit web UI, SQLAlchemy ORM, SQLite DB, SHAP TreeExplainer, pytest testing harness.", font_size=11, space_after=8)

    # Middle Card: 50% Team-Designed Algorithms
    add_card(s13, Inches(4.84), Inches(1.5), Inches(3.64), Inches(5.3), title="TEAM-DESIGNED CODE (50% CRITERIA)")
    tb_s13_m = s13.shapes.add_textbox(Inches(5.04), Inches(2.1), Inches(3.24), Inches(4.5))
    tf_s13_m = tb_s13_m.text_frame
    tf_s13_m.word_wrap = True
    tf_s13_m.margin_left = tf_s13_m.margin_top = tf_s13_m.margin_right = tf_s13_m.margin_bottom = 0

    add_bullet_point(tf_s13_m, "Adaptive Canny Logic: ", "Median-based contrast-adaptive dynamic hysteresis formula algorithm.", font_size=11, space_after=12)
    add_bullet_point(tf_s13_m, "Wear Descriptors: ", "Mathematical formulation of void ratio, groove continuity, rib height ratio, and wall gradient.", font_size=11, space_after=12)
    add_bullet_point(tf_s13_m, "Forensic Matching Engine: ", "Bounded L1 multi-criteria composite distance metric (Edge 50%, Texture 30%, Shape 20%).", font_size=11, space_after=12)
    add_bullet_point(tf_s13_m, "DBMS Schema & App: ", "Relational fitment schema, reverse vehicle lookups, and Streamlit engineering interface.", font_size=11, space_after=8)

    # Right Card: Test Verification Suite
    add_card(s13, Inches(8.88), Inches(1.5), Inches(3.64), Inches(5.3), title="TEST VERIFICATION SUITE")
    tb_s13_r = s13.shapes.add_textbox(Inches(9.08), Inches(2.1), Inches(3.24), Inches(4.5))
    tf_s13_r = tb_s13_r.text_frame
    tf_s13_r.word_wrap = True
    tf_s13_r.margin_left = tf_s13_r.margin_top = tf_s13_r.margin_right = tf_s13_r.margin_bottom = 0

    # Big Badge
    p_stat = tf_s13_r.paragraphs[0]
    p_stat.text = "97 / 97"
    p_stat.font.name = "Calibri"
    p_stat.font.size = Pt(36)
    p_stat.font.bold = True
    p_stat.font.color.rgb = ACCENT_TEAL
    
    p_stat_lbl = tf_s13_r.add_paragraph()
    p_stat_lbl.text = "TESTS PASSED (100% SUCCESS RATE)"
    p_stat_lbl.font.size = Pt(11)
    p_stat_lbl.font.bold = True
    p_stat_lbl.font.color.rgb = TEXT_LIGHT
    p_stat_lbl.space_after = Pt(14)

    add_bullet_point(tf_s13_r, "Unit & Integration: ", "13 dedicated pytest suites verifying preprocessing, feature math, models, database, and UI.", font_size=10.5, space_after=8)
    add_bullet_point(tf_s13_r, "Execution Speed: ", "Full test run completes in ~40 seconds across all 97 automated tests.", font_size=10.5, space_after=8)
    add_bullet_point(tf_s13_r, "Zero Regressions: ", "Complete code stability preserved across Phase 2, Phase 3, and final integration.", font_size=10.5, space_after=6)

    # =========================================================================
    # SLIDE 14: CONCLUSION & FUTURE SCOPE
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_background(s14)
    add_header(s14, "Conclusion, Limitations & Future Scope")

    # Left Column: Summary of Accomplishments & Limitations
    add_card(s14, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.3), title="PROJECT ACCOMPLISHMENTS & LIMITATIONS")
    tb_s14_l = s14.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(4.5))
    tf_s14_l = tb_s14_l.text_frame
    tf_s14_l.word_wrap = True
    tf_s14_l.margin_left = tf_s14_l.margin_top = tf_s14_l.margin_right = tf_s14_l.margin_bottom = 0

    add_bullet_point(tf_s14_l, "Complete End-to-End System: ", "Delivered an operational, non-contact tyre inspection and forensic retrieval framework.", font_size=11, space_after=12)
    add_bullet_point(tf_s14_l, "Rigorous Methodological Integrity: ", "Maintained strict separation between synthetic wear classification and real-world defect detection.", font_size=11, space_after=12)
    add_bullet_point(tf_s14_l, "Known Operational Limitations:\n", " Illumination sensitivity on wet, dirty, or muddy tyres in uncontrolled outdoor settings.\n Public real-world tyre datasets lack continuous millimeter depth ground truth.\n Forensic matching requires partial contact patch visibility to extract keypoints.", font_size=11, space_after=8)

    # Right Column: Future Roadmap & Closing
    add_card(s14, Inches(6.8), Inches(1.5), Inches(5.7), Inches(5.3), title="FUTURE ENHANCEMENTS & DEMO")
    tb_s14_r = s14.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(4.5))
    tf_s14_r = tb_s14_r.text_frame
    tf_s14_r.word_wrap = True
    tf_s14_r.margin_left = tf_s14_r.margin_top = tf_s14_r.margin_right = tf_s14_r.margin_bottom = 0

    add_bullet_point(tf_s14_r, "Edge AI Mobile Deployment: ", "Compile vision pipeline and Random Forest models into ONNX / TFLite for real-time mobile inference by traffic police and safety auditors.", font_size=11, space_after=12)
    add_bullet_point(tf_s14_r, "Deep Metric Learning for Forensics: ", "Implement Siamese neural networks to augment classical ORB for severely deformed or fragmented crime-scene prints.", font_size=11, space_after=12)
    add_bullet_point(tf_s14_r, "Active Illumination Hardware: ", "Design standardized LED strobe rings for automated vehicle drive-over inspection gantries at toll plazas.", font_size=11, space_after=14)

    # Call to Demo Box
    p_demo = tf_s14_r.add_paragraph()
    p_demo.text = "LIVE SYSTEM DEMONSTRATION & Q&A"
    p_demo.font.name = "Calibri"
    p_demo.font.size = Pt(15)
    p_demo.font.bold = True
    p_demo.font.color.rgb = ACCENT_TEAL
    p_demo.space_before = Pt(8)

    p_demo_sub = tf_s14_r.add_paragraph()
    p_demo_sub.text = "Thank you! We welcome questions and feedback from the evaluation committee."
    p_demo_sub.font.size = Pt(12)
    p_demo_sub.font.color.rgb = TEXT_LIGHT
    p_demo_sub.space_before = Pt(4)

    # Save presentation
    pptx_path = OUTPUT_DIR / "TreadVision_Final_Presentation.pptx"
    prs.save(str(pptx_path))
    print(f"Presentation successfully generated at: {pptx_path}")
    return pptx_path


if __name__ == "__main__":
    build_presentation()
