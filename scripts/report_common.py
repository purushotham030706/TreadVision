"""
TreadVision: Common Report Formatting, Preliminary Pages & Shared Chapters
Provides publication-grade layout and text adhering strictly to VTU/JSSSTU guidelines.
"""
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = Path(__file__).resolve().parent.parent

def set_cell_background(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def add_page_number_to_run(run):
    fldSimple = OxmlElement('w:fldSimple')
    fldSimple.set(qn('w:instr'), 'PAGE')
    run._r.append(fldSimple)

def format_paragraph(p, space_before=0, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT):
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    p.alignment = align

def add_body_p(doc, text="", bold=False, italic=False, space_before=0, space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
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
    p = doc.add_paragraph()
    format_paragraph(p, space_before=14, space_after=8, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = RGBColor(15, 23, 42)
    return p

def add_heading_2(doc, text):
    p = doc.add_paragraph()
    format_paragraph(p, space_before=10, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(30, 41, 59)
    return p

def add_heading_3(doc, text):
    p = doc.add_paragraph()
    format_paragraph(p, space_before=8, space_after=3, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(51, 65, 85)
    return p

def add_figure_with_caption(doc, img_path: Path, caption_text: str, width_inches: float = 5.2):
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
        p_err.add_run(f"[FIGURE NOT FOUND: {img_path.name}] - {caption_text}").font.color.rgb = RGBColor(220, 38, 38)

def style_table_header(row, col_widths=None):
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

def build_preliminary_pages(doc, subject_config: dict, assets_dir: Path):
    """
    Build Cover, Certificate, Declaration, Abstract, Acknowledgement, Team Details,
    TOC, List of Figures, List of Tables.
    """
    # 1. OUTER TITLE SHEET (Light Blue Cover Styling)
    tbl_cover = doc.add_table(rows=1, cols=1)
    tbl_cover.alignment = WD_TABLE_ALIGNMENT.CENTER
    c_cov = tbl_cover.cell(0, 0)
    c_cov.width = Inches(6.25)
    set_cell_background(c_cov, "EBF3FB")
    set_cell_margins(c_cov, top=260, bottom=260, left=280, right=280)

    p = c_cov.paragraphs[0]
    format_paragraph(p, space_before=4, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("JSS MAHAVIDYAPEETHA\nJSS SCIENCE AND TECHNOLOGY UNIVERSITY")
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = RGBColor(15, 23, 42)

    p2 = c_cov.add_paragraph()
    format_paragraph(p2, space_before=0, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    r2 = p2.add_run("JSS Technical Institutions Campus, Mysuru – 570006")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10)
    r2.font.color.rgb = RGBColor(71, 85, 105)

    logo_path = assets_dir / "jss_logo.png"
    if logo_path.exists():
        p_logo = c_cov.add_paragraph()
        format_paragraph(p_logo, space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
        p_logo.add_run().add_picture(str(logo_path), width=Inches(3.4))

    p_title = c_cov.add_paragraph()
    format_paragraph(p_title, space_before=8, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_t = p_title.add_run(f"“{subject_config['title']}”")
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(14)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(2, 132, 199)

    p_sub = c_cov.add_paragraph()
    format_paragraph(p_sub, space_before=4, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_s = p_sub.add_run(f"Mini project report submitted in partial fulfillment of curriculum prescribed for the\n{subject_config['course_name']} ({subject_config['course_code']}) course for the award of the degree of")
    r_s.font.name = "Times New Roman"
    r_s.font.size = Pt(10)
    r_s.font.italic = True
    r_s.font.color.rgb = RGBColor(51, 65, 85)

    p_deg = c_cov.add_paragraph()
    format_paragraph(p_deg, space_before=2, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)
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

    # Author name layout in cover
    team = subject_config["team"]
    num_students = len(team)
    cols_needed = 1 if num_students == 1 else 2
    rows_needed = 1 if num_students == 1 else (num_students + 1) // 2
    t_std = c_cov.add_table(rows=rows_needed, cols=cols_needed)
    t_std.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, member in enumerate(team):
        r_i = idx // cols_needed
        c_i = idx % cols_needed
        cell = t_std.cell(r_i, c_i)
        cell.width = Inches(5.8 if cols_needed == 1 else 2.9)
        p_c = cell.paragraphs[0]
        format_paragraph(p_c, space_before=1, space_after=1, align=WD_ALIGN_PARAGRAPH.CENTER)
        r_m = p_c.add_run(f"{member['name']}\n({member['usn']})")
        r_m.font.name = "Times New Roman"
        r_m.font.size = Pt(10.5 if cols_needed == 1 else 10)
        r_m.font.bold = True

    # Guide details
    p_guide = c_cov.add_paragraph()
    format_paragraph(p_guide, space_before=8, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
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

    p_dept = c_cov.add_paragraph()
    format_paragraph(p_dept, space_before=8, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_dp = p_dept.add_run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING\n2026")
    r_dp.font.name = "Times New Roman"
    r_dp.font.size = Pt(11)
    r_dp.font.bold = True
    r_dp.font.color.rgb = RGBColor(15, 23, 42)

    doc.add_page_break()

    # 2. COLLEGE CERTIFICATE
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

    team_str = ", ".join([f"{m['name']} ({m['usn']})" for m in team])
    p_body = doc.add_paragraph()
    format_paragraph(p_body, space_before=6, space_after=14, line_spacing=1.25, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    r_cb = p_body.add_run(
        f"This is to certify that the work entitled “{subject_config['title']}” is a bonafide work carried out by "
        f"{team_str} in partial fulfillment of the award of the degree of Bachelor of Engineering "
        f"in Computer Science and Engineering of SJCE, JSS Science and Technology University, Mysuru during the year 2026. "
        f"It is certified that all corrections / suggestions indicated during Continuous Internal Evaluation (CIE) "
        f"have been incorporated in the report. The mini project report has been approved as it satisfies the academic "
        f"requirements in respect of mini project work prescribed for the {subject_config['course_name']} ({subject_config['course_code']}) course."
    )
    r_cb.font.name = "Times New Roman"
    r_cb.font.size = Pt(12)

    t_sig = doc.add_table(rows=2, cols=2)
    t_sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c in [t_sig.cell(0, 0), t_sig.cell(0, 1), t_sig.cell(1, 0), t_sig.cell(1, 1)]:
        c.width = Inches(3.1)

    p = t_sig.cell(0, 0).paragraphs[0]
    format_paragraph(p, space_before=24, space_after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.add_run("______________________________\nCourse In Charge and Guide\n").bold = True
    p.add_run("Dr. Trisiladevi C. Nagavi\nAssociate Professor, Ph.D.\nDept. of CS & E, SJCE\nJSS STU Mysuru").font.size = Pt(10.5)

    p = t_sig.cell(0, 1).paragraphs[0]
    format_paragraph(p, space_before=24, space_after=2, align=WD_ALIGN_PARAGRAPH.RIGHT)
    p.add_run("______________________________\nHead of the Department\n").bold = True
    p.add_run("Dr. Srinath S.\nProfessor & Head\nDept. of CS & E, SJCE\nJSS STU Mysuru").font.size = Pt(10.5)

    p = t_sig.cell(1, 0).paragraphs[0]
    format_paragraph(p, space_before=20, space_after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.add_run("Place: Mysuru\nDate : ___________________").font.size = Pt(10.5)

    p = t_sig.cell(1, 1).paragraphs[0]
    format_paragraph(p, space_before=20, space_after=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    p.add_run("Principal, SJCE\nJSS Science and Technology University").font.size = Pt(10.5)

    doc.add_page_break()

    # 3. DECLARATION
    add_heading_1(doc, "DECLARATION")
    decl_pronoun = "I, " + team_str + "," if num_students == 1 else "We, the undersigned students"
    decl_subj = "have independently carried out" if num_students == 1 else f"hereby declare that the mini-project work entitled “{subject_config['title']}” has been independently carried out by us"
    if num_students == 1:
        decl_text = (
            f"I, {team_str}, a Fifth Semester student of Bachelor of Engineering in Computer Science and Engineering, "
            f"S J College of Engineering, JSS Science and Technology University, Mysuru, hereby declare that the project work "
            f"entitled “{subject_config['title']}” has been independently carried out by me under the guidance of Dr. Trisiladevi C. Nagavi, "
            f"Associate Professor, Department of Computer Science and Engineering, in partial fulfillment of the requirements for the course "
            f"{subject_config['course_name']} ({subject_config['course_code']})."
        )
        orig_text = (
            "I further declare that the work reported herein is original and has not been submitted previously in part or in full "
            "for the award of any other degree, diploma, or certificate at this or any other university. All established libraries, "
            "third-party datasets, algorithms, and academic literature referenced during the course of this work have been properly acknowledged and cited "
            "in accordance with academic integrity guidelines."
        )
    else:
        decl_text = (
            f"We, the undersigned students of Fifth Semester Bachelor of Engineering in Computer Science and Engineering, "
            f"S J College of Engineering, JSS Science and Technology University, Mysuru, hereby declare that the mini-project work "
            f"entitled “{subject_config['title']}” has been independently carried out by us under the guidance of Dr. Trisiladevi C. Nagavi, "
            f"Associate Professor, Department of Computer Science and Engineering, in partial fulfillment of the requirements for the course "
            f"{subject_config['course_name']} ({subject_config['course_code']})."
        )
        orig_text = (
            "We further declare that the work reported herein is original and has not been submitted previously in part or in full "
            "for the award of any other degree, diploma, or certificate at this or any other university. All established libraries, "
            "algorithms, and academic literature referenced during the course of this work have been properly acknowledged and cited "
            "in accordance with academic integrity guidelines."
        )

    add_body_p(doc, decl_text, space_before=6, space_after=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    add_body_p(doc, orig_text, space_before=0, space_after=24, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    t_dec = doc.add_table(rows=rows_needed, cols=cols_needed)
    t_dec.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, member in enumerate(team):
        r_i = idx // cols_needed
        c_i = idx % cols_needed
        cell = t_dec.cell(r_i, c_i)
        cell.width = Inches(6.2 if cols_needed == 1 else 3.1)
        p = cell.paragraphs[0]
        format_paragraph(p, space_before=14, space_after=4, align=WD_ALIGN_PARAGRAPH.RIGHT if cols_needed == 1 else WD_ALIGN_PARAGRAPH.LEFT)
        p.add_run(f"___________________________\n{member['name']}\nUSN: {member['usn']}\n").bold = True

    p_dt = doc.add_paragraph()
    format_paragraph(p_dt, space_before=24, space_after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_dt.add_run("Place: Mysuru\nDate : ___________________").font.size = Pt(11)

    doc.add_page_break()

    # 4. ABSTRACT
    add_heading_1(doc, "ABSTRACT")
    add_body_p(doc, subject_config["abstract_p1"], space_before=6, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    add_body_p(doc, subject_config["abstract_p2"], space_before=0, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    add_body_p(doc, subject_config["abstract_p3"], space_before=0, space_after=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    
    p_kw = doc.add_paragraph()
    format_paragraph(p_kw, space_before=4, space_after=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    r_k1 = p_kw.add_run("Keywords: ")
    r_k1.bold = True
    r_k1.font.size = Pt(11)
    r_k2 = p_kw.add_run(subject_config["keywords"])
    r_k2.font.italic = True
    r_k2.font.size = Pt(11)

    doc.add_page_break()

    # 5. ACKNOWLEDGEMENT
    add_heading_1(doc, "ACKNOWLEDGEMENT")
    add_body_p(
        doc,
        "The successful completion of this academic project has been made possible through the guidance, "
        "support, and encouragement extended to me by my faculty advisors and academic institution. "
        "I wish to express my deep gratitude and heartfelt thanks to all who supported the realization of this endeavor.",
        space_before=6, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "First and foremost, I express my profound gratitude to my project guide and Course In-Charge, "
        "Dr. Trisiladevi C. Nagavi, Associate Professor, Department of Computer Science and Engineering, for her "
        "invaluable guidance, constructive suggestions, and continuous encouragement throughout all phases of this work. "
        "Her rigorous standards of academic integrity, technical depth, and methodical feedback were instrumental in shaping "
        "both the research direction and implementation quality of TreadVision.",
        space_before=0, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "I extend my sincere thanks to Dr. Srinath S., Professor and Head, Department of Computer Science and Engineering, "
        "for providing excellent infrastructural facilities, technical resources, and an encouraging academic environment.",
        space_before=0, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    add_body_p(
        doc,
        "I am also thankful to our respected Principal, Dr. C. Nataraju, for his leadership and administrative support. "
        "Finally, I thank my family, faculty members, and laboratory staff for their unwavering support.",
        space_before=0, space_after=16, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )
    p_sig = doc.add_paragraph()
    format_paragraph(p_sig, space_before=8, space_after=0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    sig_heading = "Project Author\n" if num_students == 1 else "Project Authors\n"
    p_sig.add_run(sig_heading + ", ".join([m['name'] for m in team])).bold = True

    doc.add_page_break()

    # 6. AUTHOR DETAILS & CONTRIBUTION SUMMARY
    add_heading_1(doc, "AUTHOR PROFILE & INDIVIDUAL CONTRIBUTION")
    add_body_p(
        doc,
        f"The TreadVision {subject_config['subject_short']} project was individually designed and developed by Purushotham Mahesh "
        f"in the Department of Computer Science and Engineering, JSS Science and Technology University, Mysuru. "
        f"Verified responsibilities, engineering scope, and deliverables are documented in Table 1 below.",
        space_before=4, space_after=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    r_t = p_tbl.add_run("Table 1: Author Role and Verified Academic Deliverables")
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(10.5)
    r_t.font.bold = True

    t_team = doc.add_table(rows=len(team) + 1, cols=4)
    t_team.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_team.rows[0], [1.3, 1.1, 1.4, 2.45])
    t_team.rows[0].cells[0].paragraphs[0].text = "Author Name"
    t_team.rows[0].cells[1].paragraphs[0].text = "USN"
    t_team.rows[0].cells[2].paragraphs[0].text = "Role"
    t_team.rows[0].cells[3].paragraphs[0].text = "Core Responsibilities & Deliverables"

    for idx, member in enumerate(team, 1):
        row = t_team.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.3, 1.1, 1.4, 2.45])
        row.cells[0].paragraphs[0].text = member["name"]
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = member["usn"]
        row.cells[2].paragraphs[0].text = member["role"]
        row.cells[2].paragraphs[0].runs[0].font.bold = True
        row.cells[3].paragraphs[0].text = member["contrib"]

    # Individual Author Record Note
    p_ph = doc.add_paragraph()
    format_paragraph(p_ph, space_before=16, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    r_ph = p_ph.add_run("Copyright © 2026 Purushotham Mahesh. All Rights Reserved. Third-party libraries and datasets are credited in THIRD_PARTY_NOTICES.md.")
    r_ph.font.name = "Times New Roman"
    r_ph.font.size = Pt(10)
    r_ph.font.italic = True

    doc.add_page_break()

    # 7. TABLE OF CONTENTS
    add_heading_1(doc, "TABLE OF CONTENTS")
    t_toc = doc.add_table(rows=24, cols=2)
    t_toc.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_toc.rows[0], [5.25, 1.0])
    t_toc.rows[0].cells[0].paragraphs[0].text = "Topic / Chapter Heading"
    t_toc.rows[0].cells[1].paragraphs[0].text = "Page"

    toc_items = [
        ("Certificate", "ii"),
        ("Declaration", "iii"),
        ("Abstract", "iv"),
        ("Acknowledgement", "v"),
        ("Author Profile & Individual Contribution", "vi"),
        ("List of Figures", "viii"),
        ("List of Tables", "ix"),
        ("Chapter 1: Introduction", "1"),
        ("Chapter 2: Literature Review and Existing Systems", "3"),
        ("Chapter 3: Problem Statement, Objectives and Requirements", "6"),
        ("Chapter 4: Complete System Architecture and Design", "9"),
        ("Chapter 5: Methodology and Implementation", "13"),
        (f"Chapter 6: {subject_config['chapter6_title']}", "17"),
        ("Chapter 7: Testing, Results and Evaluation", "24"),
        ("Chapter 8: Limitations and Future Scope", "27"),
        ("Chapter 9: Conclusion", "29"),
        ("References", "30"),
        ("Appendix A: Hardware and Software System Configuration", "31"),
        ("Appendix B: 31-Dimensional Feature Dictionary and Formulations", "32"),
        ("Appendix C: Relational Database Schema DDL Statements", "33"),
    ]
    for idx, (title, page) in enumerate(toc_items, 1):
        row = t_toc.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[5.25, 1.0], alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT])
        row.cells[0].paragraphs[0].text = title
        if title.startswith("Chapter") or title in ("References", "Certificate", "Abstract"):
            row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = page
        row.cells[1].paragraphs[0].runs[0].font.bold = True

    doc.add_page_break()

    # 8. LIST OF FIGURES & LIST OF TABLES
    add_heading_1(doc, "LIST OF FIGURES")
    figures_list = [
        ("Figure 4.1", "TreadVision End-to-End System Architecture and Subsystem Integration", "9"),
        ("Figure 4.2", "Classical Digital Image Processing 10-Stage Feature Extraction Pipeline", "10"),
        ("Figure 4.3", "Representative Calibrated Synthetic Tyre Tread Wear States (Good, Moderate, Worn)", "11"),
        ("Figure 4.4", "Multi-Criteria Forensic Tread Impression Similarity Matching Workflow", "12"),
        ("Figure 5.1", "Relational Database Entity-Relationship (ER) Diagram (12 Tables, 1 View, 2 Triggers)", "15"),
        ("Figure 6.1", subject_config["fig6_1_title"], "18"),
        ("Figure 6.2", subject_config["fig6_2_title"], "20"),
        ("Figure 6.3", subject_config["fig6_3_title"], "22"),
        ("Figure 7.1", "Live Optical Perturbation Robustness Audit (18 Runs on Unbiased CAD Imagery)", "25"),
    ]
    t_lof = doc.add_table(rows=len(figures_list) + 1, cols=3)
    t_lof.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_lof.rows[0], [1.2, 4.2, 0.85])
    t_lof.rows[0].cells[0].paragraphs[0].text = "Figure No."
    t_lof.rows[0].cells[1].paragraphs[0].text = "Figure Caption / Title"
    t_lof.rows[0].cells[2].paragraphs[0].text = "Page"
    for idx, (f_num, f_title, f_pg) in enumerate(figures_list, 1):
        row = t_lof.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.2, 4.2, 0.85], alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT])
        row.cells[0].paragraphs[0].text = f_num
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = f_title
        row.cells[2].paragraphs[0].text = f_pg

    add_body_p(doc, "", space_before=12, space_after=4)
    add_heading_1(doc, "LIST OF TABLES")
    tables_list = [
        ("Table 1.1", "Author Role and Verified Academic Deliverables", "vi"),
        ("Table 3.1", "Functional and Non-Functional Engineering Requirements Specification", "7"),
        ("Table 4.1", "Relational Database Schema Entities and Cardinality Specifications", "16"),
        ("Table 6.1", subject_config["tbl6_1_title"], "19"),
        ("Table 6.2", subject_config["tbl6_2_title"], "21"),
        ("Table 6.3", subject_config["tbl6_3_title"], "23"),
        ("Table 7.1", "Automated Pytest Test Suite Execution Breakdown (147 Collected Tests, 18 Modules)", "24"),
        ("Table 7.2", "Model Performance Across Anti-Leakage Cross-Validation and Benchmarks", "26"),
    ]
    t_lot = doc.add_table(rows=len(tables_list) + 1, cols=3)
    t_lot.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_lot.rows[0], [1.2, 4.2, 0.85])
    t_lot.rows[0].cells[0].paragraphs[0].text = "Table No."
    t_lot.rows[0].cells[1].paragraphs[0].text = "Table Caption / Title"
    t_lot.rows[0].cells[2].paragraphs[0].text = "Page"
    for idx, (t_num, t_title, t_pg) in enumerate(tables_list, 1):
        row = t_lot.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.2, 4.2, 0.85], alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT])
        row.cells[0].paragraphs[0].text = t_num
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = t_title
        row.cells[2].paragraphs[0].text = t_pg

    doc.add_page_break()
