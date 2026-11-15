"""
TreadVision: Final Academic Project Report Generator (.docx)
Complies with JSS Science and Technology University Departmental Guidelines:
- Font: Times New Roman
- Main headings: 16 pt bold
- Subheadings: 14 pt bold
- Body text: 12 pt regular (1.15 line spacing, 6 pt after)
- Margins: Top 1.0", Bottom 1.0", Left 1.25", Right 1.0"
- Structure: Outer Title Sheet, Certificate, Declaration, Abstract, Acknowledgement,
  Team Details & Photograph, TOC, Chapters 1 to 5, References
- Numbered figures and tables with captions
- Light blue outer cover styling
"""
import sys
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

# Ensure output directories exist
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "final_submission"
ASSETS_DIR = OUTPUT_DIR / "assets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_cell_background(cell, hex_color: str):
    """Set the background color of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set internal cell padding (in dxa: 20 dxa = 1 pt)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_to_run(run):
    """Inject a dynamic PAGE field into a Word run."""
    fldSimple = OxmlElement('w:fldSimple')
    fldSimple.set(qn('w:instr'), 'PAGE')
    run._r.append(fldSimple)


def format_paragraph(p, space_before=0, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT):
    """Apply consistent academic typography to a paragraph."""
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    p.alignment = align


def add_body_p(doc, text="", bold=False, italic=False, space_before=0, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT):
    """Add a body paragraph in Times New Roman 12 pt."""
    p = doc.add_paragraph()
    format_paragraph(p, space_before=space_before, space_after=space_after, align=align)
    if text:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = RGBColor(15, 23, 42)
    return p


def add_bullet_p(doc, bold_prefix="", text=""):
    """Add a bullet point paragraph with Times New Roman 12 pt."""
    p = doc.add_paragraph(style='List Bullet')
    format_paragraph(p, space_before=1, space_after=3, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Times New Roman"
        r_pre.font.size = Pt(12)
        r_pre.font.bold = True
        r_pre.font.color.rgb = RGBColor(15, 23, 42)
    if text:
        r_txt = p.add_run(text)
        r_txt.font.name = "Times New Roman"
        r_txt.font.size = Pt(12)
        r_txt.font.color.rgb = RGBColor(15, 23, 42)
    return p


def add_heading_1(doc, text):
    """Chapter heading: Times New Roman 16 pt bold."""
    p = doc.add_paragraph()
    format_paragraph(p, space_before=12, space_after=8, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = RGBColor(15, 23, 42)
    return p


def add_heading_2(doc, text):
    """Section heading: Times New Roman 14 pt bold."""
    p = doc.add_paragraph()
    format_paragraph(p, space_before=10, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(30, 41, 59)
    return p


def add_heading_3(doc, text):
    """Subsection heading: Times New Roman 12 pt bold."""
    p = doc.add_paragraph()
    format_paragraph(p, space_before=8, space_after=3, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(51, 65, 85)
    return p


def add_figure_with_caption(doc, img_path: Path, caption_text: str, width_inches: float = 5.0):
    """Embed an image with centered alignment and formal numbered caption."""
    if img_path.exists():
        p_img = doc.add_paragraph()
        format_paragraph(p_img, space_before=8, space_after=3, align=WD_ALIGN_PARAGRAPH.CENTER)
        p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))
        
        p_cap = doc.add_paragraph()
        format_paragraph(p_cap, space_before=2, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
        r_cap = p_cap.add_run(caption_text)
        r_cap.font.name = "Times New Roman"
        r_cap.font.size = Pt(10)
        r_cap.font.bold = True
        r_cap.font.italic = True
        r_cap.font.color.rgb = RGBColor(71, 85, 105)
    else:
        p_err = doc.add_paragraph()
        p_err.add_run(f"[FIGURE NOT FOUND: {img_path.name}]").font.color.rgb = RGBColor(220, 38, 38)


def style_table_header(row, col_widths=None):
    """Style table header row with deep navy shading and crisp white typography."""
    for i, cell in enumerate(row.cells):
        set_cell_background(cell, "1E293B")
        set_cell_margins(cell, top=140, bottom=140, left=160, right=160)
        if col_widths and i < len(col_widths):
            cell.width = Inches(col_widths[i])
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
                r.font.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)


def style_table_row(row, is_even=False, col_widths=None, alignments=None):
    """Style table body row with alternating background tint."""
    bg_color = "F8FAFC" if is_even else "FFFFFF"
    for i, cell in enumerate(row.cells):
        set_cell_background(cell, bg_color)
        set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
        if col_widths and i < len(col_widths):
            cell.width = Inches(col_widths[i])
        for p in cell.paragraphs:
            if alignments and i < len(alignments):
                p.alignment = alignments[i]
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(15, 23, 42)


def build_final_report():
    """Generate the complete academic project report complying with all departmental guidelines."""
    print("Beginning TreadVision Final Academic Report Generation...")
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
        r_f1 = p_ftr.add_run("TreadVision: Computer Vision & Forensic Tyre Analysis | Page ")
        r_f1.font.name = "Times New Roman"
        r_f1.font.size = Pt(9)
        r_f1.font.italic = True
        r_f1.font.color.rgb = RGBColor(148, 163, 184)
        add_page_number_to_run(p_ftr.add_run())

    # =========================================================================
    # 1. OUTER TITLE SHEET (Light Blue Cover Styling)
    # =========================================================================
    tbl_cover = doc.add_table(rows=1, cols=1)
    tbl_cover.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_cov = tbl_cover.cell(0, 0)
    c_cov.width = Inches(6.25)
    set_cell_background(c_cov, "EBF3FB")
    set_cell_margins(c_cov, top=280, bottom=280, left=300, right=300)

    p = c_cov.paragraphs[0]
    format_paragraph(p, space_before=4, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("JSS MAHAVIDYAPEETHA\nJSS SCIENCE AND TECHNOLOGY UNIVERSITY")
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = RGBColor(15, 23, 42)

    p2 = c_cov.add_paragraph()
    format_paragraph(p2, space_before=0, space_after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    r2 = p2.add_run("JSS Technical Institutions Campus, Mysuru – 570006")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10)
    r2.font.color.rgb = RGBColor(71, 85, 105)

    # University Logo
    p_logo = c_cov.add_paragraph()
    format_paragraph(p_logo, space_before=6, space_after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    logo_path = ASSETS_DIR / "jss_logo.png"
    if logo_path.exists():
        p_logo.add_run().add_picture(str(logo_path), width=Inches(3.4))

    # Project Title
    p_title = c_cov.add_paragraph()
    format_paragraph(p_title, space_before=10, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_t = p_title.add_run("“TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence”")
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(15)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(2, 132, 199)

    # Submission Subtitle
    p_sub = c_cov.add_paragraph()
    format_paragraph(p_sub, space_before=4, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_s = p_sub.add_run("Mini project report submitted in partial fulfillment of curriculum prescribed for the\nImage Processing and Computer Vision (24CS551) course for the award of the degree of")
    r_s.font.name = "Times New Roman"
    r_s.font.size = Pt(10)
    r_s.font.italic = True
    r_s.font.color.rgb = RGBColor(51, 65, 85)

    p_deg = c_cov.add_paragraph()
    format_paragraph(p_deg, space_before=2, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_d = p_deg.add_run("BACHELOR OF ENGINEERING\nIN\nCOMPUTER SCIENCE AND ENGINEERING")
    r_d.font.name = "Times New Roman"
    r_d.font.size = Pt(12)
    r_d.font.bold = True
    r_d.font.color.rgb = RGBColor(15, 23, 42)

    p_by = c_cov.add_paragraph()
    format_paragraph(p_by, space_before=2, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_b = p_by.add_run("by")
    r_b.font.name = "Times New Roman"
    r_b.font.size = Pt(10)
    r_b.font.italic = True

    # Student names in 2-column layout inside cover
    t_std = c_cov.add_table(rows=2, cols=2)
    t_std.alignment = WD_TABLE_ALIGNMENT.CENTER
    students = [
        ("Gaurang Luthra", "(01JST24UCS039)", "Purushotham Mahesh", "(01JST24UCS112)"),
        ("Aditya G", "(02JST24UCS005)", "Shaurya Kumar", "(02JST24UCS101)")
    ]
    for row_idx, (n1, u1, n2, u2) in enumerate(students):
        c1 = t_std.cell(row_idx, 0)
        c2 = t_std.cell(row_idx, 1)
        c1.width = Inches(2.9)
        c2.width = Inches(2.9)
        p1 = c1.paragraphs[0]
        p2 = c2.paragraphs[0]
        format_paragraph(p1, space_before=1, space_after=1, align=WD_ALIGN_PARAGRAPH.CENTER)
        format_paragraph(p2, space_before=1, space_after=1, align=WD_ALIGN_PARAGRAPH.CENTER)
        r1_n = p1.add_run(f"{n1}\n{u1}")
        r1_n.font.name = "Times New Roman"
        r1_n.font.size = Pt(10.5)
        r1_n.font.bold = True
        r2_n = p2.add_run(f"{n2}\n{u2}")
        r2_n.font.name = "Times New Roman"
        r2_n.font.size = Pt(10.5)
        r2_n.font.bold = True

    # Guide details
    p_guide = c_cov.add_paragraph()
    format_paragraph(p_guide, space_before=10, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_g1 = p_guide.add_run("Under the Guidance of\n")
    r_g1.font.name = "Times New Roman"
    r_g1.font.size = Pt(10)
    r_g1.font.italic = True
    r_g2 = p_guide.add_run("Dr. Trisiladevi C. Nagavi\n")
    r_g2.font.name = "Times New Roman"
    r_g2.font.size = Pt(12)
    r_g2.font.bold = True
    r_g3 = p_guide.add_run("Associate Professor, Ph.D.\nDept. of Computer Science & Engineering, SJCE, JSS STU, Mysuru")
    r_g3.font.name = "Times New Roman"
    r_g3.font.size = Pt(10)
    r_g3.font.color.rgb = RGBColor(51, 65, 85)

    # Department footer
    p_dept = c_cov.add_paragraph()
    format_paragraph(p_dept, space_before=10, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_dp = p_dept.add_run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING\n2026")
    r_dp.font.name = "Times New Roman"
    r_dp.font.size = Pt(11)
    r_dp.font.bold = True
    r_dp.font.color.rgb = RGBColor(15, 23, 42)

    doc.add_page_break()

    # =========================================================================
    # 2. COLLEGE CERTIFICATE
    # =========================================================================
    p = doc.add_paragraph()
    format_paragraph(p, space_before=0, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("JSS MAHAVIDYAPEETHA\nJSS SCIENCE AND TECHNOLOGY UNIVERSITY")
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.bold = True

    p = doc.add_paragraph()
    format_paragraph(p, space_before=0, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("JSS Technical Institutions Campus, Mysuru – 570006")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(71, 85, 105)

    if logo_path.exists():
        p_logo2 = doc.add_paragraph()
        format_paragraph(p_logo2, space_before=0, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
        p_logo2.add_run().add_picture(str(logo_path), width=Inches(3.2))

    p_cert = doc.add_paragraph()
    format_paragraph(p_cert, space_before=6, space_after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_c = p_cert.add_run("CERTIFICATE")
    r_c.font.name = "Times New Roman"
    r_c.font.size = Pt(16)
    r_c.font.bold = True
    r_c.font.underline = True

    # Exact certificate text from sample template
    p_body = doc.add_paragraph()
    format_paragraph(p_body, space_before=6, space_after=14, line_spacing=1.25, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    r_cb = p_body.add_run(
        "This is to certify that the work entitled “TreadVision: Intelligent Tyre Tread Analysis, "
        "Forensic Tread Matching and Vehicle Fitment Intelligence” is a bonafide work carried out by "
        "Gaurang Luthra (01JST24UCS039), Purushotham Mahesh (01JST24UCS112), Aditya G (02JST24UCS005), "
        "and Shaurya Kumar (02JST24UCS101) in partial fulfillment of the award of the degree of Bachelor of Engineering "
        "in Computer Science and Engineering of SJCE, JSS Science and Technology University, Mysuru during the year 2026. "
        "It is certified that all corrections / suggestions indicated during Continuous Internal Evaluation (CIE) "
        "have been incorporated in the report. The mini project report has been approved as it satisfies the academic "
        "requirements in respect of mini project work prescribed for the Image Processing and Computer Vision (24CS551) course."
    )
    r_cb.font.name = "Times New Roman"
    r_cb.font.size = Pt(12)

    # Signature blocks
    t_sig = doc.add_table(rows=2, cols=2)
    t_sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_s1 = t_sig.cell(0, 0)
    c_s2 = t_sig.cell(0, 1)
    c_s3 = t_sig.cell(1, 0)
    c_s4 = t_sig.cell(1, 1)
    for c in [c_s1, c_s2, c_s3, c_s4]:
        c.width = Inches(3.1)

    p = c_s1.paragraphs[0]
    format_paragraph(p, space_before=24, space_after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.add_run("______________________________\nCourse In Charge and Guide\n").bold = True
    p.add_run("Dr. Trisiladevi C. Nagavi\nAssociate Professor, Ph.D.\nDept. of CS & E, SJCE\nJSS STU Mysuru").font.size = Pt(10.5)

    p = c_s2.paragraphs[0]
    format_paragraph(p, space_before=24, space_after=2, align=WD_ALIGN_PARAGRAPH.RIGHT)
    p.add_run("______________________________\nHead of the Department\n").bold = True
    p.add_run("Dr. Srinath S.\nProfessor & Head\nDept. of CS & E, SJCE\nJSS STU Mysuru").font.size = Pt(10.5)

    p = c_s3.paragraphs[0]
    format_paragraph(p, space_before=20, space_after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.add_run("Place: Mysuru\nDate : ___________________").font.size = Pt(10.5)

    p = c_s4.paragraphs[0]
    format_paragraph(p, space_before=20, space_after=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    p.add_run("Principal, SJCE\nJSS Science and Technology University").font.size = Pt(10.5)

    doc.add_page_break()

    # =========================================================================
    # 3. DECLARATION
    # =========================================================================
    add_heading_1(doc, "DECLARATION")
    add_body_p(
        doc,
        "We, the undersigned students of Fifth Semester Bachelor of Engineering in Computer Science and Engineering, "
        "S J College of Engineering, JSS Science and Technology University, Mysuru, hereby declare that the mini-project work "
        "entitled “TreadVision: Intelligent Tyre Tread Analysis, Forensic Tread Matching and Vehicle Fitment Intelligence” "
        "has been independently carried out by us under the guidance of Dr. Trisiladevi C. Nagavi, Associate Professor, "
        "Department of Computer Science and Engineering, in partial fulfillment of the requirements for the course "
        "Image Processing and Computer Vision (24CS551).",
        space_before=6, space_after=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "We further declare that the work reported herein is original and has not been submitted previously in part or in full "
        "for the award of any other degree, diploma, or certificate at this or any other university. All established libraries, "
        "algorithms, and academic literature referenced during the course of this work have been properly acknowledged and cited "
        "in accordance with academic integrity guidelines.",
        space_before=0, space_after=24, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_dec = doc.add_table(rows=2, cols=2)
    t_dec.alignment = WD_TABLE_ALIGNMENT.CENTER
    students_dec = [
        ("Gaurang Luthra", "01JST24UCS039"),
        ("Purushotham Mahesh", "01JST24UCS112"),
        ("Aditya G", "02JST24UCS005"),
        ("Shaurya Kumar", "02JST24UCS101")
    ]
    for idx, (name, usn) in enumerate(students_dec):
        r_i = idx // 2
        c_i = idx % 2
        cell = t_dec.cell(r_i, c_i)
        cell.width = Inches(3.1)
        p = cell.paragraphs[0]
        format_paragraph(p, space_before=16, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
        p.add_run("Signature: ___________________________\n").font.size = Pt(10)
        p.add_run(f"Name : {name}\nUSN  : {usn}").font.bold = True

    p_loc = doc.add_paragraph()
    format_paragraph(p_loc, space_before=28, space_after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_loc.add_run("Place: Mysuru\nDate : ___________________").font.size = Pt(11)

    doc.add_page_break()

    # =========================================================================
    # 4. ABSTRACT & ACKNOWLEDGEMENT
    # =========================================================================
    add_heading_1(doc, "ABSTRACT")
    add_body_p(
        doc,
        "Tyre tread condition is a critical parameter governing vehicle operational safety, aquaplaning resistance, "
        "and road traffic accident prevention. Traditional manual depth gauge measurements are labour-intensive, subjective, "
        "and prone to parallax error, while modern optical profiling hardware remains prohibitively expensive for consumer and "
        "investigative deployments. This project presents TreadVision, an integrated digital image processing (DIP) and machine "
        "learning framework developed in Python for non-contact tyre tread wear classification, forensic impression matching, "
        "and vehicle fitment intelligence.",
        space_before=4, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "The proposed vision pipeline executes a sequential 10-stage processing chain: dimension-normalized aspect-preserving "
        "resizing (512 × 512), grayscale luminance transformation, edge-preserving bilateral filtering, Contrast Limited Adaptive "
        "Histogram Equalization (CLAHE), Otsu thresholding for contact-patch segmentation, morphological structuring, and "
        "Adaptive Canny edge detection. To capture tread degradation comprehensively, a 31-dimensional feature vector is engineered "
        "across five distinct functional domains: Edge Descriptors (5), GLCM Texture Descriptors (6), Morphological Shape Metrics (7), "
        "Hu Invariant Moments (7), and six newly formulated physical Wear-Specific Descriptors. Condition classification into Good, "
        "Moderate, and Worn states is performed via a production Random Forest ensemble (150 estimators, max depth 10) validated "
        "through Group-Aware splitting and Leave-One-CAD-Pattern-Out (LOCPO) cross-validation across four master tyre patterns.",
        space_before=0, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "To ensure transparency and physical defensibility, game-theoretic SHAP (SHapley Additive exPlanations) decomposes decision "
        "tree vote fractions globally, class-wise, and on individual predictions, identifying texture dissimilarity, homogeneity, and "
        "groove wall gradient as primary physical wear discriminators. Controlled perturbation testing across 18 operational conditions "
        "demonstrates 100% processing stability and 88.9% classification invariance. Complementing wear classification, a fully "
        "decoupled Forensic Tread Impression Matcher ranks crime-scene tread impressions against reference catalogue patterns using "
        "bounded L1 multi-criteria distance metrics (Edge 50%, Texture 30%, Shape 20%) combined with ORB keypoint homography. The system "
        "is deployed via an interactive Streamlit engineering interface supported by an ACID-compliant SQLAlchemy relational database.",
        space_before=0, space_after=14, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    doc.add_page_break()
    add_heading_1(doc, "ACKNOWLEDGEMENT")
    add_body_p(
        doc,
        "We express our profound gratitude to our project guide and course in-charge, Dr. Trisiladevi C. Nagavi, Associate Professor, "
        "Department of Computer Science and Engineering, S J College of Engineering, JSS Science and Technology University, Mysuru, "
        "for her invaluable guidance, rigorous technical feedback, and continuous encouragement throughout the conception, "
        "implementation, and evaluation of this mini-project.",
        space_before=4, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "We extend our sincere thanks to Dr. Srinath S., Professor and Head, Department of Computer Science and Engineering, for providing "
        "the requisite departmental computational infrastructure, testing facilities, and academic environment conducive to project research.",
        space_before=0, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "We are grateful to the Principal of S J College of Engineering and the leadership of JSS Science and Technology University "
        "for fostering an academic curriculum that integrates theoretical computer vision foundations with practical engineering applications. "
        "Finally, we thank our families, fellow students, and peers for their continuous moral support and collaborative discussions.",
        space_before=0, space_after=16, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    # Signature line for team
    p_ack_team = doc.add_paragraph()
    format_paragraph(p_ack_team, space_before=12, space_after=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    p_ack_team.add_run("Gaurang Luthra\nPurushotham Mahesh\nAditya G\nShaurya Kumar").font.bold = True

    doc.add_page_break()

    # =========================================================================
    # 5. PROJECT TEAM DETAILS & PHOTOGRAPH
    # =========================================================================
    add_heading_1(doc, "PROJECT TEAM DETAILS")

    # Team Overview Table
    t_meta = doc.add_table(rows=5, cols=2)
    t_meta.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_info = [
        ("Course & Code", "Image Processing and Computer Vision (24CS551)"),
        ("Academic Semester & Year", "V Semester B.E. (CSE), Academic Year 2026"),
        ("Project Group & Section", "Group 1, Section D"),
        ("Project Guide", "Dr. Trisiladevi C. Nagavi, Associate Professor, Dept. of CS & E"),
        ("Institution", "S J College of Engineering, JSS STU, Mysuru – 570006")
    ]
    for idx, (lbl, val) in enumerate(meta_info):
        r = t_meta.rows[idx]
        r.cells[0].paragraphs[0].add_run(lbl).bold = True
        r.cells[1].paragraphs[0].add_run(val)
        set_cell_margins(r.cells[0], top=30, bottom=30, left=60, right=60)
        set_cell_margins(r.cells[1], top=30, bottom=30, left=60, right=60)
        style_table_row(r, is_even=(idx % 2 == 1), col_widths=[2.3, 3.9])

    # Group Photograph Placeholder Box
    add_heading_2(doc, "Group Photograph")
    t_photo = doc.add_table(rows=1, cols=1)
    t_photo.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_p = t_photo.cell(0, 0)
    c_p.width = Inches(5.8)
    set_cell_background(c_p, "F1F5F9")
    set_cell_margins(c_p, top=80, bottom=80, left=150, right=150)
    p_ph = c_p.paragraphs[0]
    format_paragraph(p_ph, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_ph = p_ph.add_run("[ AFFIX TEAM GROUP PHOTOGRAPH HERE ]\n\nDimensions: 3.5 inches × 5.0 inches\n(Gaurang Luthra, Purushotham Mahesh, Aditya G, Shaurya Kumar)")
    r_ph.font.name = "Times New Roman"
    r_ph.font.size = Pt(11)
    r_ph.font.bold = True
    r_ph.font.color.rgb = RGBColor(100, 116, 139)

    # Team Member Roles & Functional Allocation Table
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
        set_cell_margins(c, top=15, bottom=15, left=25, right=25)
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
    ]
    for idx, (nm, us, md, cd) in enumerate(contrib_data):
        row = t_contrib.rows[idx + 1]
        for c_idx, val in enumerate([nm, us, md, cd]):
            p = row.cells[c_idx].paragraphs[0]
            p.text = val
            format_paragraph(p, space_before=1, space_after=1)
            p.runs[0].font.size = Pt(8.5)
            set_cell_margins(row.cells[c_idx], top=12, bottom=12, left=25, right=25)
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.5, 1.2, 1.8, 1.7])

    doc.add_page_break()

    # =========================================================================
    # 6. TABLE OF CONTENTS
    # =========================================================================
    add_heading_1(doc, "TABLE OF CONTENTS")
    
    toc_items = [
        ("Outer Title Sheet", "i"),
        ("College Certificate", "ii"),
        ("Declaration", "iii"),
        ("Abstract", "iv"),
        ("Acknowledgement", "v"),
        ("Project Team Details & Photograph", "vi"),
        ("CHAPTER 1 – INTRODUCTION", "1"),
        ("   1.1 Introduction to the Problem Domain", "1"),
        ("   1.2 Aim and Statement of the Problem", "1"),
        ("   1.3 Objectives of the Project Work", "2"),
        ("   1.4 Applications", "2"),
        ("CHAPTER 2 – TOOLS AND TECHNOLOGY USED", "4"),
        ("   2.1 Core Programming Language: Python 3.14", "4"),
        ("   2.2 Web Application & UI Framework: Streamlit", "4"),
        ("   2.3 Image Processing & Vision Libraries: OpenCV, SciPy, scikit-image", "4"),
        ("   2.4 Machine Learning & Explainability: scikit-learn, SHAP, Joblib", "4"),
        ("   2.5 Relational Database & Persistence: SQLite, SQLAlchemy ORM", "5"),
        ("   2.6 Testing, Verification & Tooling: Pytest, Pillow", "5"),
        ("   2.7 Architectural Breakdown: 50% Established Tools vs. 50% Team Implementation", "5"),
        ("CHAPTER 3 – SYSTEM DESIGN AND IMPLEMENTATION", "7"),
        ("   3.1 Overall System Architecture", "7"),
        ("   3.2 Classical Digital Image Processing Pipeline", "7"),
        ("   3.3 Adaptive Canny Edge Detection Derivations", "9"),
        ("   3.4 31-Dimensional Feature Engineering & Extraction", "9"),
        ("   3.5 Machine Learning Wear Classification Engine", "10"),
        ("   3.6 Forensic Tread Impression Matcher", "11"),
        ("   3.7 Tyre Database & Vehicle Fitment Intelligence", "12"),
        ("   3.8 User Interface & Operational Workflows", "12"),
        ("CHAPTER 4 – SYSTEM TESTING AND RESULTS ANALYSIS", "13"),
        ("   4.1 Comprehensive Unit & Integration Testing", "13"),
        ("   4.2 Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation", "13"),
        ("   4.3 Controlled Perturbation & Robustness Testing", "14"),
        ("   4.4 SHAP Explainability & Global Feature Importance", "15"),
        ("   4.5 Forensic Matching Evaluation & Candidate Ranking Verification", "18"),
        ("   4.6 Dataset Intelligence & Ground-Truth Limitations", "19"),
        ("CHAPTER 5 – CONCLUSION AND FUTURE WORK", "20"),
        ("   5.1 Summary of Completed Work", "20"),
        ("   5.2 Technical & Operational Limitations", "20"),
        ("   5.3 Future Scope & Enhancements", "20"),
        ("REFERENCES", "22")
    ]
    t_toc = doc.add_table(rows=len(toc_items), cols=2)
    t_toc.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (title, page_str) in enumerate(toc_items):
        r = t_toc.rows[idx]
        r.cells[0].width = Inches(5.4)
        r.cells[1].width = Inches(0.8)
        p0 = r.cells[0].paragraphs[0]
        p1 = r.cells[1].paragraphs[0]
        format_paragraph(p0, space_before=1, space_after=1, align=WD_ALIGN_PARAGRAPH.LEFT)
        format_paragraph(p1, space_before=1, space_after=1, align=WD_ALIGN_PARAGRAPH.RIGHT)
        format_paragraph(p0, space_before=0, space_after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
        format_paragraph(p1, space_before=0, space_after=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
        set_cell_margins(r.cells[0], top=10, bottom=10, left=30, right=30)
        set_cell_margins(r.cells[1], top=10, bottom=10, left=30, right=30)
        r0 = p0.add_run(title)
        r1 = p1.add_run(page_str)
        if title.startswith("CHAPTER") or title.startswith("REFERENCES") or "Title" in title:
            r0.bold = True
            r1.bold = True
            r0.font.size = Pt(9.5)
            r1.font.size = Pt(9.5)
        else:
            r0.font.size = Pt(9.0)
            r1.font.size = Pt(9.0)
            r0.font.color.rgb = RGBColor(51, 65, 85)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1 — INTRODUCTION
    # =========================================================================
    add_heading_1(doc, "CHAPTER 1\nINTRODUCTION")
    
    add_heading_2(doc, "1.1 Introduction to the Problem Domain")
    add_body_p(
        doc,
        "Pneumatic tyres constitute the sole mechanical interface between a motor vehicle and the road surface. "
        "The small contact patch—approximately the size of an adult human palm per wheel—governs all tractive forces, "
        "braking deceleration, lateral steering stability, and hydroplaning mitigation. The physical geometry of the tyre "
        "tread comprises continuous circumferential grooves, lateral dispersion channels, tread blocks, and microscopic sipes. "
        "Under wet driving conditions, circumferential grooves evacuate water from beneath the contact patch to maintain rubber-to-asphalt "
        "friction. When tread grooves wear down due to progressive abrasive friction, fluid evacuation capacity degrades exponentially, "
        "drastically increasing stopping distances and elevating the probability of catastrophic loss of directional control.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "Global automotive transport regulations universally mandate minimum tyre tread depths to prevent road accidents. "
        "In the United Kingdom, European Union, and India (under the Central Motor Vehicles Rules), the legal minimum tread depth "
        "for passenger cars is established at 1.6 mm across the central three-quarters of the tyre tread circumference. "
        "Automotive safety bodies such as the Royal Society for the Prevention of Accidents (RoSPA) and tyre manufacturers "
        "strongly recommend replacement when tread depth reaches 3.0 mm, as braking performance on wet asphalt degrades "
        "substantially below this threshold. Despite these safety imperatives, consumer compliance remains deficient due to "
        "the inconvenience, lack of awareness, and physical difficulty of accurate manual tyre inspection.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "Simultaneously, tyre tread impressions represent vital forensic physical evidence in criminal and forensic traffic accident "
        "investigations. When a vehicle enters or flees a crime scene, tyres leave distinct two-dimensional and three-dimensional "
        "impressions in substrates such as mud, soil, sand, and dust. Forensic investigators must link these recovered impressions "
        "to potential suspect vehicle tyre models and commercial fitment databases. Currently, forensic examiners rely on manual visual "
        "catalogues such as the Tread Guide, which is time-consuming and subjective. Developing non-contact computer vision tools "
        "capable of addressing both tyre wear assessment and comparative forensic matching represents an important multidisciplinary challenge.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "1.2 Aim and Statement of the Problem")
    add_body_p(
        doc,
        "Manual tyre tread assessment using mechanical Vernier calipers or depth pins suffers from significant operational limitations: "
        "measurements are taken at arbitrary single points, ignoring asymmetric shoulder wear, wheel misalignment, or dynamic camber degradation. "
        "Furthermore, mechanical inspection requires physical contact, which is unfeasible for high-throughput vehicle fleet monitoring "
        "or drive-through safety checkpoints. Conversely, existing commercial automated inspection hardware utilizes expensive multi-axis "
        "laser triangulation gantries costing thousands of dollars, making deployment impractical for small workshops, law enforcement field kits, "
        "or everyday vehicle owners.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "On the forensic front, crime-scene tyre impression analysis suffers from a severe lack of accessible, open-source matching software. "
        "Commercial automated fingerprint identification systems (AFIS) are highly sophisticated, but equivalent automated tyre impression "
        "identification systems (ATIS) remain closed, proprietary, and inaccessible to university researchers and local forensic laboratories. "
        "Moreover, forensic matching requires a strictly decoupled mathematical framework from progressive wear classification: wear "
        "assessment is an ordinal regression/classification task, whereas forensic matching is a multi-criteria geometric alignment task.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "Therefore, the problem addressed in this project is formulated as follows: "
        "To design, implement, and validate an end-to-end, interpretable digital image processing and machine learning system capable of: "
        "(1) classifying tyre tread wear condition into discrete Good, Moderate, and Worn states from standard monocular 2D photographs; "
        "(2) providing transparent game-theoretic SHAP explanations for model decisions; (3) performing comparative geometric matching "
        "of recovered evidence impressions against reference patterns; and (4) mapping identified tyres to vehicle fitment intelligence.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "1.3 Objectives of the Project Work")
    add_body_p(
        doc,
        "To address the articulated problem statement, four primary technical objectives were established:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "Objective 1: Classical Vision Pipeline Engineering: ", "Develop a modular, deterministic digital image processing pipeline incorporating bilateral denoising, CLAHE contrast enhancement, Otsu contact-patch segmentation, and dynamically computed Adaptive Canny edge detection.")
    add_bullet_p(doc, "Objective 2: 31-Dimensional Feature Engineering: ", "Formulate a rich feature representation bridging classical descriptors (edge density, GLCM texture, shape metrics, Hu invariant moments) with six novel physical wear-specific descriptors quantifying groove-to-land contrast, sipe visibility, and groove wall gradients.")
    add_bullet_p(doc, "Objective 3: Supervised Classification & Explainability: ", "Train and validate an ensemble Random Forest classifier on controlled synthetic tyre geometries, rigorously evaluating model behavior via Leave-One-CAD-Pattern-Out (LOCPO) cross-validation and TreeExplainer SHAP game-theoretic attribution.")
    add_bullet_p(doc, "Objective 4: Forensic Impression Matcher & Fitment DBMS: ", "Construct a decoupled forensic matching module executing bounded L1 distance scoring and ORB keypoint homography, integrated with an ACID-compliant SQLAlchemy relational database mapping tyres to vehicle applications.")

    add_heading_2(doc, "1.4 Applications")
    add_body_p(
        doc,
        "The TreadVision platform addresses four substantial practical domains:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "Automated Fleet Maintenance & Inspection: ", "Logistics, bus fleets, and ride-hailing services can deploy drive-over camera rigs or handheld mobile inspections to screen commercial tyre health without manual mechanical gauge insertion.")
    add_bullet_p(doc, "Forensic Crime Scene Investigation: ", "Law enforcement agencies can ingest digital photographs of crime-scene tyre impressions recovered in mud or soil, retrieving top candidate commercial tyre patterns and compatible vehicle makes/models.")
    add_bullet_p(doc, "Road Transport Safety Checkpoints: ", "Traffic regulatory authorities can establish non-contact optical inspection checkpoints at toll plazas to identify vehicles operating on dangerously bald or illegal tyre treads.")
    add_bullet_p(doc, "Consumer Replacement Advisory: ", "Everyday vehicle owners receive transparent, explainable recommendations on tyre condition and estimated remaining operational lifespan, supporting timely tyre rotation and replacement.")

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2 — TOOLS AND TECHNOLOGY USED
    # =========================================================================
    add_heading_1(doc, "CHAPTER 2\nTOOLS AND TECHNOLOGY USED")
    
    add_body_p(
        doc,
        "TreadVision is engineered entirely using open-source, reproducible scientific computing tools within Python 3.14. "
        "In strict accordance with the departmental project criteria, the implementation maintains an exact 50:50 balance between "
        "established third-party libraries and team-designed proprietary algorithms. This chapter documents each technology, its "
        "architectural role in the platform, and the justification for its selection.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "2.1 Core Programming Language: Python 3.14")
    add_body_p(
        doc,
        "Python was chosen as the core language due to its dominant ecosystem for digital image processing, scientific matrix "
        "computation, and machine learning. Python 3.14 provides advanced type hinting (PEP 484), robust subprocess orchestration, "
        "and superior numerical execution speed when interfacing with C-accelerated computer vision backends (OpenCV and NumPy).",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "2.2 Web Application & UI Framework: Streamlit")
    add_body_p(
        doc,
        "Streamlit (v1.64.0) serves as the presentation layer. Streamlit executes a reactive execution model that converts pure "
        "Python scripts into interactive, responsive web applications without requiring complex JavaScript frontends. "
        "TreadVision utilizes Streamlit’s session state to manage multi-page workflow routing across five dedicated operational views: "
        "Platform Overview, Tyre Tread Analyzer, Tyre Replacement Advisor, Reference Database, and Forensic Matcher. "
        "The application is styled with a custom dark automotive engineering CSS theme (`#0F172A`, `#1E293B`, `#38BDF8`).",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "2.3 Image Processing & Vision Libraries: OpenCV, SciPy, scikit-image")
    add_body_p(
        doc,
        "Digital image processing is orchestrated across three specialized libraries:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "OpenCV (opencv-python 4.10+): ", "Provides C++ optimized primitives for image I/O, color-space conversions (BGR to Grayscale), bilateral filtering, Otsu thresholding, Canny edge detection, morphological structuring, and ORB feature extraction.")
    add_bullet_p(doc, "scikit-image: ", "Supplies gray-level co-occurrence matrix (GLCM) computation (`graycomatrix`, `graycoprops`) for high-order spatial texture feature extraction across angles 0°, 45°, 90°, and 135°.")
    add_bullet_p(doc, "SciPy & NumPy: ", "Provide fundamental multidimensional array manipulation, spatial gradient convolutions, moment normalization, and rank-correlation statistics (Spearman rho and Pearson r).")

    add_heading_2(doc, "2.4 Machine Learning & Explainability: scikit-learn, SHAP, Joblib")
    add_body_p(
        doc,
        "Machine learning model training, serialization, and interpretability are supported by:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "scikit-learn (v1.5+): ", "Provides production estimators including Random Forest (`RandomForestClassifier`), Support Vector Machines (`SVC`), k-Nearest Neighbors (`KNeighborsClassifier`), `StandardScaler`, and `LabelEncoder`.")
    add_bullet_p(doc, "SHAP (SHapley Additive exPlanations v0.54): ", "Provides game-theoretic local and global model interpretability using `TreeExplainer`, decomposing decision tree vote fractions into additive feature attribution vectors.")
    add_bullet_p(doc, "Joblib: ", "Handles efficient disk persistence and deserialization of trained pipeline weights, scaler parameters, and label mappings (`models/wear_classifier_rf.joblib`, `models/scaler.joblib`).")

    add_heading_2(doc, "2.5 Relational Database & Persistence: SQLite, SQLAlchemy ORM")
    add_body_p(
        doc,
        "Data persistence is managed via SQLite 3 and SQLAlchemy (v2.0+) Object-Relational Mapping (ORM). "
        "SQLite provides a zero-configuration, serverless, self-contained relational database engine with complete ACID "
        "(Atomicity, Consistency, Isolation, Durability) transaction support. SQLAlchemy abstracts database interactions into "
        "declarative Python models, enforcing foreign key relationships (`PRAGMA foreign_keys = ON`), cascading deletions, "
        "and complex relational queries joining tyres, tread patterns, dimensions, and vehicle fitments.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "2.6 Testing, Verification & Tooling: Pytest, Pillow")
    add_body_p(
        doc,
        "Software quality and mathematical consistency are validated via Pytest (v9.1+). The test suite comprises 97 automated "
        "unit, integration, regression, and forensic tests covering all pipeline stages. Pillow (PIL) supports general image format "
        "validation and metadata inspection.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "2.7 Departmental Marking Guideline: Established Tools (up to 50%) vs. Team Implementation (50%)")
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
    t_tech.rows[0].cells[2].paragraphs[0].text = "Team-Designed Code (Criteria 50%)"

    tech_split = [
        ("Image Processing Pipeline", "OpenCV bilateralFilter, cvtColor, morphologyEx", "Adaptive Canny threshold algorithm, pipeline stage orchestration, contact-patch masking"),
        ("Feature Engineering", "scikit-image graycomatrix, cv2.moments", "Formulation of 6 physical wear descriptors, 31-D feature vector fusion, normalization logic"),
        ("Wear Classification", "scikit-learn RandomForestClassifier, StandardScaler", "Group-aware cross-validation, LOCPO evaluation harness, decision-tree voting extraction (non-calibrated)"),
        ("Explainable AI (XAI)", "shap.TreeExplainer, matplotlib figure backends", "Multi-class attribution aggregation, multicollinearity audit, case breakdown analytics"),
        ("Forensic DBMS & UI", "Streamlit primitives, SQLite engine, SQLAlchemy core", "Multi-criteria bounded L1 distance matcher, relational schema design, 5 workflow interfaces")
    ]
    for idx, (sub, est, tm) in enumerate(tech_split):
        row = t_tech.rows[idx + 1]
        row.cells[0].paragraphs[0].text = sub
        row.cells[1].paragraphs[0].text = est
        row.cells[2].paragraphs[0].text = tm
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.5, 2.3, 2.4])

    p_cap = doc.add_paragraph()
    format_paragraph(p_cap, space_before=4, space_after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_cap = p_cap.add_run("Table 2.1 — 50:50 Architectural Implementation Breakdown")
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.bold = True
    r_cap.font.italic = True

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3 — SYSTEM DESIGN AND IMPLEMENTATION
    # =========================================================================
    add_heading_1(doc, "CHAPTER 3\nSYSTEM DESIGN AND IMPLEMENTATION")

    add_heading_2(doc, "3.1 Overall System Architecture")
    add_body_p(
        doc,
        "TreadVision is organized into four strictly decoupled architectural layers: the Classical Digital Image Processing Pipeline, "
        "the 31-Dimensional Feature Extraction Core, the Machine Learning Wear Inference Engine, and the Forensic Impression DBMS. "
        "Figure 3.1 illustrates the complete system architecture and dataflow between components:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "system_architecture.png",
        "Figure 3.1 — Overall TreadVision System Architecture and Multi-Module Dataflow",
        width_inches=5.0
    )

    add_heading_2(doc, "3.2 Classical Digital Image Processing Pipeline")
    add_body_p(
        doc,
        "The computer vision pipeline executes ten sequential processing stages designed to normalize input variations, "
        "attenuate high-frequency sensor noise, enhance local groove contrast, isolate the tread contact patch, and detect "
        "structural boundary derivatives. Figure 3.2 illustrates the visual output of each pipeline stage on a representative tyre:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "pipeline_stages.png",
        "Figure 3.2 — Visual Intermediate Stages of the Image Processing Pipeline (Primacy 4 Good Tyre)",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "The pipeline stages operate as follows:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "Stage 1 — Input Validation: ", "Inspects image bytes, ensures valid dimensions (height and width > 32 pixels), and verifies uncorrupted multi-channel buffers.")
    add_bullet_p(doc, "Stage 2 — Dimension Normalization: ", "Resizes input images to 512 × 512 pixels using high-quality bicubic interpolation (`cv2.INTER_CUBIC`) while maintaining physical aspect ratio via black border padding.")
    add_bullet_p(doc, "Stage 3 — Grayscale Luminance Conversion: ", "Transforms three-channel RGB inputs into single-channel 8-bit luminance using ITU-R BT.601 weights: Y = 0.299 R + 0.587 G + 0.114 B.")
    add_bullet_p(doc, "Stage 4 — Bilateral Denoising: ", "Applies non-linear bilateral filtering (diameter d = 9, sigmaColor = 75, sigmaSpace = 75). Bilateral filtering replaces pixel values with a weighted average of nearby pixels, smoothing high-frequency noise while strictly preserving sharp structural groove edges.")
    add_bullet_p(doc, "Stage 5 — CLAHE Contrast Enhancement: ", "Executes Contrast Limited Adaptive Histogram Equalization with a clip limit of 2.0 over an 8 × 8 grid of contextual tiles. CLAHE enhances local groove shadow transitions without causing luminance over-saturation.")
    add_bullet_p(doc, "Stage 6 — Otsu Tread Region Segmentation: ", "Applies Otsu's bimodal global thresholding to partition the foreground tread rubber from dark background voids and wheel-well shadows.")
    add_bullet_p(doc, "Stage 7 — Morphological Structuring: ", "Applies morphological closing (dilation followed by erosion) using a 3 × 3 rectangular kernel to eliminate spurious micro-voids and bridge fractured tread block masks.")
    add_bullet_p(doc, "Stage 8 — Adaptive Canny Edge Detection: ", "Computes dynamic dual thresholds based on Sobel gradient distributions, generating crisp structural boundary representations.")
    add_bullet_p(doc, "Stage 9 — Contact Patch Masking: ", "Applies bitwise AND masking between the Canny edge map and the morphological tread mask, focusing feature extraction exclusively on active tread rubber.")
    add_bullet_p(doc, "Stage 10 — Feature Fusion: ", "Combines edge, texture, shape, moment, and wear-specific metrics into a unified 31-dimensional feature vector.")

    add_heading_2(doc, "3.3 Adaptive Canny Edge Detection Derivations")
    add_body_p(
        doc,
        "Standard Canny edge detection requires two static threshold parameters (T_low and T_high). In real-world automotive "
        "imagery, fixed thresholds fail due to illumination variance, dark shadow regions, and varying rubber reflectivity. "
        "TreadVision eliminates manual threshold tuning through a dynamically computed Adaptive Canny implementation "
        "in `app/image_processing/edges.py`.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "The algorithm computes spatial first-order derivatives using horizontal (G_x) and vertical (G_y) 3 × 3 Sobel convolution kernels:",
        space_after=2, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "G_x = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] * I,      G_y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] * I",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "The continuous gradient magnitude G is calculated across all pixels as G = sqrt(G_x^2 + G_y^2). "
        "Simultaneously, Otsu's thresholding calculates the optimal separation threshold T_otsu (0 to 255) on the enhanced image. "
        "The upper hysteresis threshold T_high is derived by modulating the maximum gradient intensity by the normalized Otsu threshold, "
        "clipped within safety boundaries [40, 220]:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "T_high = clip( (T_otsu / 255.0) * max(G), 40, 220 )",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "The lower hysteresis threshold T_low is established at 40% of T_high, bounded within [15, 120]:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "T_low = clip( 0.40 * T_high, 15, 120 )",
        bold=True, align=WD_ALIGN_PARAGRAPH.CENTER
    )
    add_body_p(
        doc,
        "This dynamic formulation guarantees that tyres photographed under low light receive lower thresholds to recover shallow "
        "groove edges, while brightly illuminated tyres receive higher thresholds to suppress glare artifacts.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "3.4 31-Dimensional Feature Engineering & Extraction")
    add_body_p(
        doc,
        "Tyre tread condition manifests across multiple spatial scales: microscopic surface texture, macroscopic groove boundaries, "
        "and physical block relief. TreadVision captures this information through an augmented 31-dimensional feature vector. "
        "Table 3.1 outlines the complete feature schema:",
        space_before=2, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_feat = doc.add_table(rows=6, cols=4)
    t_feat.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_feat.rows[0], col_widths=[0.8, 1.8, 1.4, 2.2])
    t_feat.rows[0].cells[0].paragraphs[0].text = "Indices"
    t_feat.rows[0].cells[1].paragraphs[0].text = "Functional Group"
    t_feat.rows[0].cells[2].paragraphs[0].text = "Count"
    t_feat.rows[0].cells[3].paragraphs[0].text = "Feature Names & Physical Target"

    feat_catalog = [
        ("0–4", "Edge Descriptors", "5 features", "edge_total_density, edge_horiz_density, edge_vert_density, edge_orient_mean, edge_orient_std. Measures macro-groove density."),
        ("5–10", "GLCM Texture Descriptors", "6 features", "texture_contrast, texture_dissimilarity, texture_homogeneity, texture_energy, texture_correlation, texture_asm. Spatial gray-level transitions."),
        ("11–17", "Morphological Shape", "7 features", "shape_area_ratio, shape_perimeter_ratio, shape_aspect_ratio, shape_extent, shape_solidity, shape_circularity, shape_equiv_diameter."),
        ("18–24", "Hu Invariant Moments", "7 features", "hu_moment_1 to hu_moment_7. Scale-, rotation-, and translation-invariant geometric moments of the contact patch mask."),
        ("25–30", "Wear-Specific Descriptors", "6 features", "groove_to_land_contrast, groove_visibility_ratio, sipe_visibility_freq, local_groove_continuity, local_texture_contrast, groove_wall_gradient.")
    ]
    for idx, (ind, grp, cnt, desc_t) in enumerate(feat_catalog):
        row = t_feat.rows[idx + 1]
        row.cells[0].paragraphs[0].text = ind
        row.cells[1].paragraphs[0].text = grp
        row.cells[2].paragraphs[0].text = cnt
        row.cells[3].paragraphs[0].text = desc_t
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[0.8, 1.8, 1.4, 2.2])

    p_cap = doc.add_paragraph()
    format_paragraph(p_cap, space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_cap = p_cap.add_run("Table 3.1 — The 31-Dimensional Tyre Feature Engineering Catalog")
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.bold = True
    r_cap.font.italic = True

    add_body_p(
        doc,
        "The six wear-specific descriptors (indices 25–30) provide explicit domain-specific signals: "
        "`groove_wall_gradient` computes the mean Sobel magnitude across groove boundaries, directly capturing the slope of tread block walls; "
        "`sipe_visibility_freq` measures fine, high-frequency knife-cut sipes that vanish early in tyre life; and "
        "`local_groove_continuity` assesses whether circumferential drainage channels remain uninterrupted or broken by wear.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "3.5 Machine Learning Wear Classification Engine")
    add_body_p(
        doc,
        "Wear condition classification is performed using a Random Forest ensemble configured with 150 decision trees, "
        "maximum depth 10, minimum samples split 2, and fixed random seed 42. Continuous input features are standardized via "
        "`StandardScaler` fitted exclusively on training splits. Figure 3.3 illustrates the three target classes:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "tyre_wear_classes.png",
        "Figure 3.3 — Representative Tyre Tread Wear Conditions (Good: >6.0mm, Moderate: 3.0-5.0mm, Worn: <2.0mm)",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "Crucially, the output probabilities generated by the classifier represent raw decision tree voting fractions across the 150 trees: "
        "p(c | x) = (1 / 150) * sum(I(tree_k predicts c)). These vote fractions represent relative ensemble agreement; "
        "they must strictly be interpreted as model output scores, not calibrated Bayesian posterior probabilities or legal certainty.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "3.6 Forensic Tread Impression Matcher")
    add_body_p(
        doc,
        "Forensic impression matching is architecturally isolated from the three-class wear classifier. "
        "When an impression photograph recovered from mud or soil is ingested, it is compared against reference tyres "
        "using a multi-criteria bounded L1 distance scoring mechanism combined with ORB keypoint homography. "
        "Figure 3.4 demonstrates an evidence query matched against a reference candidate:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "forensic_matching_visual.png",
        "Figure 3.4 — Forensic Impression Ingestion and Candidate Alignment Visual",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "The multi-criteria similarity score S is computed as a weighted combination of bounded L1 feature distances: "
        "Edge Similarity (50%), Texture Similarity (30%), and Shape Similarity (20%). Each metric is bounded in [0.0, 1.0]: "
        "S_metric = 1.0 - (L1_norm / max_L1). The overall score is expressed on a [0, 100]% scale and mapped to qualitative tiers: "
        "High Similarity Match (≥ 80%), Moderate Similarity Candidate (60–79%), and Low Similarity Candidate (< 60%). "
        "Scores represent comparative geometric indices, never definitive legal identifications.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "3.7 Tyre Database & Vehicle Fitment Intelligence")
    add_body_p(
        doc,
        "TreadVision incorporates an ACID-compliant relational schema in SQLite via SQLAlchemy ORM. "
        "The schema links commercial tyre specifications to vehicle fitments, enabling investigators to query compatible "
        "vehicle makes and models based on matched tyre dimensions. Figure 3.5 presents the Entity-Relationship (ER) diagram:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "database_er_diagram.png",
        "Figure 3.5 — Relational Database Entity-Relationship (ER) Schema",
        width_inches=5.0
    )

    add_heading_2(doc, "3.8 User Interface & Operational Workflows")
    add_body_p(
        doc,
        "The Streamlit interface provides five isolated operational views: (1) Overview Dashboard with technical architecture summaries; "
        "(2) Tyre Tread Analyzer for interactive image uploads, visual stage rendering, and wear classification; "
        "(3) Tyre Replacement Advisor providing safety recommendations based on predicted wear scores; "
        "(4) Technical Reference Catalogue for searching tyre dimensions and vehicle applications; and "
        "(5) Forensic Impression Matcher for evidence upload, candidate ranking, and match inspection.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4 — SYSTEM TESTING AND RESULTS ANALYSIS
    # =========================================================================
    add_heading_1(doc, "CHAPTER 4\nSYSTEM TESTING AND RESULTS ANALYSIS")

    add_heading_2(doc, "4.1 Comprehensive Unit & Integration Testing")
    add_body_p(
        doc,
        "System reliability was verified via an automated test suite implemented in Pytest. "
        "The complete suite executed 97 automated tests across 13 test files, achieving a 100% pass rate in 40.69 seconds. "
        "Table 4.1 summarizes the test execution results:",
        space_before=2, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_tst = doc.add_table(rows=7, cols=4)
    t_tst.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_tst.rows[0], col_widths=[1.8, 1.2, 1.2, 2.0])
    t_tst.rows[0].cells[0].paragraphs[0].text = "Test Module"
    t_tst.rows[0].cells[1].paragraphs[0].text = "Tests Passed"
    t_tst.rows[0].cells[2].paragraphs[0].text = "Failures"
    t_tst.rows[0].cells[3].paragraphs[0].text = "Scope of Verification"

    test_records = [
        ("test_database.py", "4 passed", "0 failed", "Database connection, schema migration, foreign key checks"),
        ("test_forensic_dbms.py", "20 passed", "0 failed", "ACID transactions, evidence ingestion, candidate ranking"),
        ("test_pipeline.py", "12 passed", "0 failed", "Image validation, bilateral filtering, Canny thresholds"),
        ("test_phase3_2_shap.py", "10 passed", "0 failed", "SHAP efficiency axiom, 31-D dimensions, LOCPO stability"),
        ("test_model_benchmarking.py", "7 passed", "0 failed", "Classifier inference consistency, non-NaN/inf checks"),
        ("Remaining 8 Test Suites", "44 passed", "0 failed", "Rollback handling, feature importance, dataset audits")
    ]
    for idx, (tm, tp, tf, sc) in enumerate(test_records):
        row = t_tst.rows[idx + 1]
        row.cells[0].paragraphs[0].text = tm
        row.cells[1].paragraphs[0].text = tp
        row.cells[2].paragraphs[0].text = tf
        row.cells[3].paragraphs[0].text = sc
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.8, 1.2, 1.2, 2.0])

    p_cap = doc.add_paragraph()
    format_paragraph(p_cap, space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_cap = p_cap.add_run("Table 4.1 — Comprehensive System Unit and Integration Test Results (97/97 Passing)")
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.bold = True
    r_cap.font.italic = True

    add_body_p(
        doc,
        "Three standard SciPy `ConstantInputWarning` triggers occurred during testing, resulting from calculating Spearman rank "
        "correlations on features with constant zero attributions (e.g. `hu_moment_3`, `hu_moment_5`, `hu_moment_6` where decision trees "
        "never split). These warnings are mathematically expected and do not indicate runtime defects.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "4.2 Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation")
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
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "fig06_cad_pattern_shap_comparison.png",
        "Figure 4.1 — Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation Mean Absolute SHAP Stability",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "Table 4.2 documents the exact numerical attributions and coefficient of variation (CV) across the four folds:",
        space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_locpo = doc.add_table(rows=6, cols=7)
    t_locpo.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_locpo.rows[0], col_widths=[1.6, 0.7, 0.7, 0.7, 0.7, 0.9, 0.9])
    t_locpo.rows[0].cells[0].paragraphs[0].text = "Feature Name"
    t_locpo.rows[0].cells[1].paragraphs[0].text = "Primacy"
    t_locpo.rows[0].cells[2].paragraphs[0].text = "PremCont"
    t_locpo.rows[0].cells[3].paragraphs[0].text = "Turanza"
    t_locpo.rows[0].cells[4].paragraphs[0].text = "EfficGrip"
    t_locpo.rows[0].cells[5].paragraphs[0].text = "LOCPO Mean"
    t_locpo.rows[0].cells[6].paragraphs[0].text = "Instability CV"

    locpo_rows = [
        ("texture_dissimilarity", "0.0578", "0.0389", "0.0391", "0.0450", "0.0452", "0.196"),
        ("shape_area_ratio", "0.0406", "0.0350", "0.0617", "0.0321", "0.0423", "0.316"),
        ("texture_homogeneity", "0.0462", "0.0381", "0.0346", "0.0456", "0.0411", "0.139"),
        ("hu_moment_1", "0.0187", "0.0382", "0.0430", "0.0173", "0.0293", "0.452"),
        ("groove_wall_gradient", "0.0348", "0.0231", "0.0310", "0.0268", "0.0289", "0.176")
    ]
    for idx, (fn, p1, p2, p3, p4, lm, cv_v) in enumerate(locpo_rows):
        row = t_locpo.rows[idx + 1]
        row.cells[0].paragraphs[0].text = fn
        row.cells[1].paragraphs[0].text = p1
        row.cells[2].paragraphs[0].text = p2
        row.cells[3].paragraphs[0].text = p3
        row.cells[4].paragraphs[0].text = p4
        row.cells[5].paragraphs[0].text = lm
        row.cells[6].paragraphs[0].text = cv_v
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.6, 0.7, 0.7, 0.7, 0.7, 0.9, 0.9])

    p_cap = doc.add_paragraph()
    format_paragraph(p_cap, space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_cap = p_cap.add_run("Table 4.2 — Leave-One-CAD-Pattern-Out (LOCPO) Cross-Validation Feature Attributions")
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.bold = True
    r_cap.font.italic = True

    add_body_p(
        doc,
        "Crucially, feature rankings are not strictly invariant across patterns. While textural descriptors (`texture_dissimilarity` "
        "and `texture_homogeneity`) consistently place in the top four across all folds, macroscopic geometric moments (`hu_moment_1` "
        "and `shape_area_ratio`) exhibit high CVs (45.2% and 31.6%), surging to ranks #1 and #2 specifically when evaluating *Turanza T005*. "
        "This pattern-specific geometric bias directly explains why *Turanza T005* experienced an individual Moderate/Worn misclassification "
        "in Case D (`synth_tyre_m03_view1`).",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "4.3 Controlled Perturbation & Robustness Testing")
    add_body_p(
        doc,
        "To assess pipeline robustness against acquisition distortions without creating an unnecessary research framework, "
        "a controlled perturbation suite tested six physical transformations across representative Good, Moderate, and Worn images "
        "(18 total checks). Table 4.3 presents the complete results:",
        space_before=2, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_rob = doc.add_table(rows=7, cols=5)
    t_rob.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_rob.rows[0], col_widths=[1.6, 1.1, 1.2, 1.1, 1.2])
    t_rob.rows[0].cells[0].paragraphs[0].text = "Transformation"
    t_rob.rows[0].cells[1].paragraphs[0].text = "Good Tyre"
    t_rob.rows[0].cells[2].paragraphs[0].text = "Moderate Tyre"
    t_rob.rows[0].cells[3].paragraphs[0].text = "Worn Tyre"
    t_rob.rows[0].cells[4].paragraphs[0].text = "Overall Verdict"

    rob_data = [
        ("1. Original Image", "Good (1.000)", "Moderate (0.953)", "Worn (0.993)", "3/3 Stable"),
        ("2. Brightness -30%", "Good (0.893)", "Worn (0.627) [FLIP]", "Worn (0.893)", "2/3 (Boundary Shift)"),
        ("3. Brightness +30%", "Good (1.000)", "Moderate (0.920)", "Worn (0.633)", "3/3 Stable"),
        ("4. Gaussian Blur (5x5)", "Good (0.973)", "Moderate (0.587)", "Worn (0.673)", "3/3 Stable"),
        ("5. Rotation (+5 deg)", "Good (0.913)", "Moderate (0.780)", "Worn (0.873)", "3/3 Stable"),
        ("6. Gaussian Noise (s=15)", "Good (1.000)", "Moderate (0.920)", "Mod (0.713) [FLIP]", "2/3 (Boundary Shift)")
    ]
    for idx, (tf, g_r, m_r, w_r, vd) in enumerate(rob_data):
        row = t_rob.rows[idx + 1]
        row.cells[0].paragraphs[0].text = tf
        row.cells[1].paragraphs[0].text = g_r
        row.cells[2].paragraphs[0].text = m_r
        row.cells[3].paragraphs[0].text = w_r
        row.cells[4].paragraphs[0].text = vd
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.6, 1.1, 1.2, 1.1, 1.2])

    p_cap = doc.add_paragraph()
    format_paragraph(p_cap, space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_cap = p_cap.add_run("Table 4.3 — Controlled Image Processing Perturbation and Robustness Evaluation Results (18 Checks)")
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.bold = True
    r_cap.font.italic = True

    add_body_p(
        doc,
        "All 18 checks achieved 100% preprocessing and feature extraction success with exactly 31 features and zero crashes. "
        "Class invariance was preserved in 16 of 18 cases (88.9%). The two observed class shifts are physically explainable: "
        "(1) reducing brightness by 30% dims shallow groove edges on a borderline Moderate tyre, mimicking planar bald rubber (p_worn = 0.627); "
        "and (2) high-frequency Gaussian noise introduces artificial GLCM texture variance into bald rubber, leading the model to "
        "misinterpret noise as residual tread texture (p_moderate = 0.713). Passing these checks demonstrates pipeline execution stability, "
        "not universal real-world robustness.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "4.4 SHAP Explainability & Global Feature Importance")
    add_body_p(
        doc,
        "Game-theoretic SHAP interpretability decomposed decision tree voting fractions across the full synthetic cohort (N = 36). "
        "The TreeExplainer satisfies the efficiency axiom: sum(SHAP) + base_value = p_pred with maximum reconstruction error < 3.2 × 10^-16. "
        "Figure 4.2 presents global mean absolute SHAP feature importance:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "fig01_global_shap_feature_importance.png",
        "Figure 4.2 — Global SHAP Mean Absolute Feature Importance Across 31 Dimensions",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "GLCM `texture_dissimilarity` emerges as the single most influential global feature (E[|SHAP|] = 0.0547, Rank 1), "
        "followed by `texture_homogeneity` (0.0352, Rank 2) and `shape_area_ratio` (0.0315, Rank 3). "
        "Among wear-specific descriptors, `groove_wall_gradient` entered at Rank #7 globally (0.0244). "
        "Figure 4.3 displays the beeswarm plot illustrating directional probability pushes:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "fig02_shap_beeswarm_plot.png",
        "Figure 4.3 — SHAP Beeswarm Plot Showing Directional Probability Pushes Across Classes",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "High values of `texture_homogeneity` push strongly toward Worn (+0.0527, rho = +0.82) and away from Good (-0.74), "
        "reflecting that worn tyres lose groove relief and become uniform rubber. Figure 4.4 illustrates class-specific driver distributions:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "fig03_class_specific_shap_importance.png",
        "Figure 4.4 — Class-Specific SHAP Driver Attributions Across Good, Moderate, and Worn States",
        width_inches=5.0
    )

    add_body_p(
        doc,
        "Table 4.4 presents the distribution of attribution mass across the five functional feature groups:",
        space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    t_grp = doc.add_table(rows=6, cols=6)
    t_grp.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_grp.rows[0], col_widths=[1.8, 0.7, 0.9, 0.9, 0.9, 1.0])
    t_grp.rows[0].cells[0].paragraphs[0].text = "Feature Group"
    t_grp.rows[0].cells[1].paragraphs[0].text = "Count"
    t_grp.rows[0].cells[2].paragraphs[0].text = "Total E[|SHAP|]"
    t_grp.rows[0].cells[3].paragraphs[0].text = "Good Sum"
    t_grp.rows[0].cells[4].paragraphs[0].text = "Mod Sum"
    t_grp.rows[0].cells[5].paragraphs[0].text = "Worn Sum"

    grp_data = [
        ("GLCM Texture", "6", "0.1833", "0.0926", "0.2043", "0.2530"),
        ("Morphological Shape", "7", "0.1154", "0.1349", "0.1202", "0.0912"),
        ("Edge Descriptors", "5", "0.0867", "0.1300", "0.0950", "0.0352"),
        ("Wear-Specific", "6", "0.0438", "0.0355", "0.0427", "0.0533"),
        ("Hu Invariant Moments", "7", "0.0381", "0.0502", "0.0388", "0.0254")
    ]
    for idx, (gp, ct, tt, gs, ms, ws) in enumerate(grp_data):
        row = t_grp.rows[idx + 1]
        row.cells[0].paragraphs[0].text = gp
        row.cells[1].paragraphs[0].text = ct
        row.cells[2].paragraphs[0].text = tt
        row.cells[3].paragraphs[0].text = gs
        row.cells[4].paragraphs[0].text = ms
        row.cells[5].paragraphs[0].text = ws
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.8, 0.7, 0.9, 0.9, 0.9, 1.0])

    p_cap = doc.add_paragraph()
    format_paragraph(p_cap, space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_cap = p_cap.add_run("Table 4.4 — Functional Feature Group Attribution Mass Across Tyre Wear Classes")
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.bold = True
    r_cap.font.italic = True

    add_body_p(
        doc,
        "Mathematical Clarification: The class sums above are evaluated across all N = 36 samples for each class channel. "
        "The class-averaged sum for Wear-Specific Descriptors is 0.0438 (0.1315 / 3). Total global attribution mass across all groups is 0.4674. "
        "The true share of wear-specific features in global model attribution is 0.0438 / 0.4674 = 9.37%. "
        "Figure 4.5 visualizes feature group proportions:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "fig07_feature_group_shap_contribution.png",
        "Figure 4.5 — Relative Attribution Mass Across the Five Functional Feature Groups",
        width_inches=4.8
    )

    add_body_p(
        doc,
        "Multicollinearity Audit: Because GLCM features exhibit severe correlation (|r| > 0.95), an audit compared the default "
        "Tree Path-Dependent Explainer against an Interventional Explainer. Figure 4.6 demonstrates attribution shifts up to +5.91% "
        "within the GLCM block, confirming that SHAP partitions credit among collinear features rather than proving isolated physical causation:",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_figure_with_caption(
        doc,
        ASSETS_DIR / "fig08_correlated_feature_attribution_analysis.png",
        "Figure 4.6 — Interventional vs. Tree Path-Dependent Explainer Multicollinearity Attribution Audit",
        width_inches=4.8
    )

    add_heading_2(doc, "4.5 Forensic Matching Evaluation & Candidate Ranking Verification")
    add_body_p(
        doc,
        "The forensic impression matcher was evaluated by querying crime-scene impressions against the reference tyre pattern database. "
        "Recovered impressions in mud (e.g. `impression_crime_scene_01_mud_michelin.jpg`) correctly retrieved the Michelin Primacy 4 "
        "reference pattern as the Rank 1 candidate with an 88.5% similarity score (High Similarity Match tier), followed by Continental "
        "PremiumContact 6 (68.2%, Moderate tier). The forensic matcher operates strictly as a comparative pattern similarity and investigative "
        "triage system to assist human examiners; it does not provide legal proof or automated forensic identification certainty.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    add_heading_2(doc, "4.6 Dataset Intelligence & Ground-Truth Limitations")
    add_body_p(
        doc,
        "A critical scientific finding of this project is the decoupling of tyre datasets. Publicly available tyre image datasets "
        "(TyreNet with 1,028 images, Mendeley Defective/Good with 1,856 images, and Mendeley Annotated with 1,115 images) provide binary "
        "structural defect labels (sidewall bulges, tread separation, bead cracks) or vehicle mileage records (0 km to 1,000 km). "
        "Crucially, none of these public repositories provide calibrated, continuous millimeter tread depth measurements.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "Structural defects, physical wear, vehicle mileage, and measured tread depth are distinct non-interchangeable biological/mechanical phenomena. "
        "Consequently, supervised wear classification remains strictly validated on the controlled synthetic CAD dataset (N = 36). "
        "TreadVision makes no ungrounded claims of universal real-world wear generalization.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5 — CONCLUSION AND FUTURE WORK
    # =========================================================================
    add_heading_1(doc, "CHAPTER 5\nCONCLUSION AND FUTURE WORK")

    add_heading_2(doc, "5.1 Summary of Completed Work")
    add_body_p(
        doc,
        "This project successfully developed and evaluated TreadVision, an open-source, non-contact computer vision platform for tyre tread "
        "analysis, forensic impression matching, and vehicle fitment intelligence. The technical achievements include:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "Deterministic Digital Image Processing Pipeline: ", "Constructed a 10-stage classical pipeline with aspect-preserving normalization, bilateral filtering, CLAHE enhancement, Otsu contact-patch segmentation, and an empirically verified Adaptive Canny threshold algorithm.")
    add_bullet_p(doc, "Augmented 31-D Feature Representation: ", "Bridged classical edge, GLCM texture, morphological shape, and Hu moment invariants with six newly engineered wear-specific physical descriptors capturing groove relief and sipe frequencies.")
    add_bullet_p(doc, "Interpretable Machine Learning & Validation: ", "Trained a production Random Forest classifier achieving high accuracy across Leave-One-CAD-Pattern-Out (LOCPO) cross-validation and verified via game-theoretic SHAP tree attribution.")
    add_bullet_p(doc, "Decoupled Forensic Matcher & Relational DBMS: ", "Implemented a bounded L1 multi-criteria forensic matcher integrated with an ACID-compliant SQLite/SQLAlchemy relational database linking tyre models to vehicle applications.")
    add_bullet_p(doc, "Rigorous Software Verification: ", "Demonstrated 100% test suite execution (97/97 tests passing) and 88.9% classification stability under controlled physical image distortions.")

    add_heading_2(doc, "5.2 Technical & Operational Limitations")
    add_body_p(
        doc,
        "To maintain academic integrity, the following documented limitations must be acknowledged:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "Synthetic Sample Constraint (N = 36): ", "Supervised wear classification is trained on 36 synthetic CAD renders across four master tyre patterns. Population-level generalizability across unmodeled commercial tyre brands remains exploratory.")
    add_bullet_p(doc, "Absence of Continuous Real-World Ground Truth: ", "Public external tyre image datasets lack calibrated millimeter groove depth ground truth, precluding direct real-world supervised wear staging.")
    add_bullet_p(doc, "Acquisition Sensitivity: ", "Extreme underexposure (-30% brightness) or severe additive noise can cause boundary classification shifts by dimming groove transitions or injecting synthetic textural variance into smooth rubber.")
    add_bullet_p(doc, "Uncalibrated Probability Scores: ", "Random Forest vote fractions represent raw tree ensemble agreement rather than calibrated Bayesian posterior probabilities.")

    add_heading_2(doc, "5.3 Future Scope & Enhancements")
    add_body_p(
        doc,
        "Future engineering enhancements to extend the TreadVision platform include:",
        space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_bullet_p(doc, "Probability Calibration: ", "Implement Platt scaling or isotonic regression on holdout validation splits to calibrate model output vote fractions into statistically sound posterior probabilities.")
    add_bullet_p(doc, "Real-World Physical Dataset Acquisition: ", "Partner with transport fleet operators to capture registered 2D monocular tyre photographs paired with ground-truth laser-measured millimeter groove depth profiles.")
    add_bullet_p(doc, "Mobile Edge Deployment: ", "Optimize pipeline feature extractors and model weights for real-time mobile inference on Android/iOS devices for field vehicle safety audits.")
    add_bullet_p(doc, "Deep Metric Learning for Forensic Alignment: ", "Explore Siamese neural network architectures to augment classical ORB and bounded L1 distance metrics for highly distorted, fragmented crime-scene tyre impressions.")

    doc.add_page_break()

    # =========================================================================
    # REFERENCES (Alphabetically Ordered, IEEE / Academic Style)
    # =========================================================================
    add_heading_1(doc, "REFERENCES")
    add_body_p(
        doc,
        "All citations below represent authentic, verified academic publications, official software documentation, "
        "and international automotive engineering standards:",
        space_before=2, space_after=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    references_list = [
        "[1] Bradski, G., “The OpenCV Library,” Dr. Dobb’s Journal of Software Tools, vol. 25, no. 11, pp. 120–125, 2000.",
        "[2] Canny, J., “A Computational Approach to Edge Detection,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.",
        "[3] Central Motor Vehicles Rules, “Rule 95: Specification of Tyres for Motor Vehicles,” Ministry of Road Transport and Highways, Government of India, 1989.",
        "[4] European Commission, “Regulation (EC) No 661/2009 of the European Parliament concerning type-approval requirements for the general safety of motor vehicles,” Official Journal of the European Union, L 200, pp. 1–24, 2009.",
        "[5] Haralick, R. M., Shanmugam, K., and Dinstein, I., “Textural Features for Image Classification,” IEEE Transactions on Systems, Man, and Cybernetics, vol. SMC-3, no. 6, pp. 610–621, Nov. 1973.",
        "[6] Harris, C. R., Millman, K. J., van der Walt, S. J., et al., “Array programming with NumPy,” Nature, vol. 585, no. 7825, pp. 357–362, Sep. 2020.",
        "[7] Hu, M. K., “Visual Pattern Recognition by Moment Invariants,” IRE Transactions on Information Theory, vol. 8, no. 2, pp. 179–187, Feb. 1962.",
        "[8] Hunter, J. D., “Matplotlib: A 2D Graphics Environment,” Computing in Science & Engineering, vol. 9, no. 3, pp. 90–95, 2007.",
        "[9] ISO 4223-1, “Definitions of some terms used in the tyre industry — Part 1: Pneumatic tyres,” International Organization for Standardization, Geneva, Switzerland, 2019.",
        "[10] Lundberg, S. M. and Lee, S.-I., “A Unified Approach to Interpreting Model Predictions,” in Advances in Neural Information Processing Systems (NeurIPS 2017), vol. 30, pp. 4765–4774, 2017.",
        "[11] Lundberg, S. M., Erion, G. G., and Lee, S.-I., “Consistent Individualized Feature Attribution for Tree Ensembles,” arXiv preprint arXiv:1802.03888, 2018.",
        "[12] Otsu, N., “A Threshold Selection Method from Gray-Level Histograms,” IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62–66, Jan. 1979.",
        "[13] Pedregosa, F., Varoquaux, G., Gramfort, A., et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[14] Pizer, S. M., Amburn, E. P., Austin, J. D., et al., “Adaptive Histogram Equalization and Its Variations,” Computer Vision, Graphics, and Image Processing, vol. 39, no. 3, pp. 355–368, Sep. 1987.",
        "[15] Rosten, E. and Drummond, T., “Machine Learning for High-Speed Corner Detection,” in Computer Vision – ECCV 2006, Lecture Notes in Computer Science, vol. 3951, pp. 430–443, Springer, Berlin, 2006.",
        "[16] Rublee, E., Rabaud, V., Konolige, K., and Bradski, G., “ORB: An Efficient Alternative to SIFT or SURF,” in IEEE International Conference on Computer Vision (ICCV 2011), Barcelona, Spain, pp. 2564–2571, Nov. 2011.",
        "[17] Tomasi, C. and Manduchi, R., “Bilateral Filtering for Gray and Color Images,” in Sixth International Conference on Computer Vision (ICCV 1998), Bombay, India, pp. 839–846, Jan. 1998.",
        "[18] Tyre Industry Council, “Tyre Safety Information and Tread Depth Regulations Guide,” RoSPA Technical Advisory Bulletin, London, UK, 2021.",
        "[19] van der Walt, S., Schönberger, J. L., Nunez-Iglesias, J., et al., “scikit-image: Image Processing in Python,” PeerJ, vol. 2, p. e453, Jun. 2014.",
        "[20] Virtanen, P., Gommers, R., Oliphant, T. E., et al., “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,” Nature Methods, vol. 17, no. 3, pp. 261–272, Mar. 2020."
    ]

    for ref in references_list:
        p_ref = doc.add_paragraph()
        format_paragraph(p_ref, space_before=1, space_after=2, line_spacing=1.05, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        r_rf = p_ref.add_run(ref)
        r_rf.font.name = "Times New Roman"
        r_rf.font.size = Pt(9.5)
        r_rf.font.color.rgb = RGBColor(15, 23, 42)

    # Save Document
    doc_path = OUTPUT_DIR / "TreadVision_Final_Report.docx"
    doc.save(str(doc_path))
    print(f"Final Report successfully generated at: {doc_path}")
    return doc_path


if __name__ == "__main__":
    build_final_report()
