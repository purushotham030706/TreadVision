import re
from pathlib import Path

script_path = Path("scripts/generate_final_report_docx.py")
content = script_path.read_text(encoding="utf-8")

# 1. Add page break between Abstract and Acknowledgement
content = content.replace(
    '    add_heading_1(doc, "ACKNOWLEDGEMENT")',
    '    doc.add_page_break()\n    add_heading_1(doc, "ACKNOWLEDGEMENT")'
)

# 2. Adjust Team Details:
# Compact meta table
content = content.replace(
    '        style_table_row(r, is_even=(idx % 2 == 1), col_widths=[2.3, 3.9])',
    '        set_cell_margins(r.cells[0], top=30, bottom=30, left=60, right=60)\n'
    '        set_cell_margins(r.cells[1], top=30, bottom=30, left=60, right=60)\n'
    '        style_table_row(r, is_even=(idx % 2 == 1), col_widths=[2.3, 3.9])'
)

# Compact photo box
content = content.replace(
    '    set_cell_margins(c_p, top=400, bottom=400, left=400, right=400)\n'
    '    p_ph = c_p.paragraphs[0]\n'
    '    format_paragraph(p_ph, space_before=50, space_after=50, align=WD_ALIGN_PARAGRAPH.CENTER)',
    '    set_cell_margins(c_p, top=140, bottom=140, left=200, right=200)\n'
    '    p_ph = c_p.paragraphs[0]\n'
    '    format_paragraph(p_ph, space_before=15, space_after=15, align=WD_ALIGN_PARAGRAPH.CENTER)'
)

# Compact contrib table
old_contrib_loop = '''    for idx, (nm, us, md, cd) in enumerate(contrib_data):
        row = t_contrib.rows[idx + 1]
        row.cells[0].paragraphs[0].text = nm
        row.cells[1].paragraphs[0].text = us
        row.cells[2].paragraphs[0].text = md
        row.cells[3].paragraphs[0].text = cd
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.5, 1.2, 1.8, 1.7])'''

new_contrib_loop = '''    for idx, (nm, us, md, cd) in enumerate(contrib_data):
        row = t_contrib.rows[idx + 1]
        for c_idx, val in enumerate([nm, us, md, cd]):
            p = row.cells[c_idx].paragraphs[0]
            p.text = val
            format_paragraph(p, space_before=1, space_after=1)
            p.runs[0].font.size = Pt(9.5)
            set_cell_margins(row.cells[c_idx], top=20, bottom=20, left=40, right=40)
        style_table_row(row, is_even=(idx % 2 == 1), col_widths=[1.5, 1.2, 1.8, 1.7])'''

content = content.replace(old_contrib_loop, new_contrib_loop)

# 3. Compact TOC table cells
old_toc_loop = '''        r0 = p0.add_run(title)
        r1 = p1.add_run(page_str)
        if title.startswith("CHAPTER") or title.startswith("REFERENCES") or "Title" in title:
            r0.bold = True
            r1.bold = True
            r0.font.size = Pt(10.5)
            r1.font.size = Pt(10.5)
        else:
            r0.font.size = Pt(10)
            r1.font.size = Pt(10)
            r0.font.color.rgb = RGBColor(51, 65, 85)'''

new_toc_loop = '''        format_paragraph(p0, space_before=0, space_after=0, align=WD_ALIGN_PARAGRAPH.LEFT)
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
            r0.font.color.rgb = RGBColor(51, 65, 85)'''

content = content.replace(old_toc_loop, new_toc_loop)

# 4. Tune image widths:
content = content.replace('width_inches: float = 5.3', 'width_inches: float = 5.0')
content = content.replace('width_inches=6.2', 'width_inches=5.0')
content = content.replace('width_inches=6.0', 'width_inches=5.0')
content = content.replace('width_inches=5.8', 'width_inches=4.8')

# 5. References spacing:
content = content.replace(
    '        format_paragraph(p_ref, space_before=2, space_after=5, line_spacing=1.1, align=WD_ALIGN_PARAGRAPH.JUSTIFY)\n'
    '        r_rf = p_ref.add_run(ref)\n'
    '        r_rf.font.name = "Times New Roman"\n'
    '        r_rf.font.size = Pt(10.5)',
    '        format_paragraph(p_ref, space_before=1, space_after=2, line_spacing=1.05, align=WD_ALIGN_PARAGRAPH.JUSTIFY)\n'
    '        r_rf = p_ref.add_run(ref)\n'
    '        r_rf.font.name = "Times New Roman"\n'
    '        r_rf.font.size = Pt(9.5)'
)

script_path.write_text(content, encoding="utf-8")
print("Updated scripts/generate_final_report_docx.py successfully.")
