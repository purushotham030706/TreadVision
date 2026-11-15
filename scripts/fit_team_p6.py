from pathlib import Path

script_path = Path("scripts/generate_final_report_docx.py")
content = script_path.read_text(encoding="utf-8")

# Make photo box more compact
content = content.replace(
    '    set_cell_margins(c_p, top=140, bottom=140, left=200, right=200)\n'
    '    p_ph = c_p.paragraphs[0]\n'
    '    format_paragraph(p_ph, space_before=8, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)',
    '    set_cell_margins(c_p, top=80, bottom=80, left=150, right=150)\n'
    '    p_ph = c_p.paragraphs[0]\n'
    '    format_paragraph(p_ph, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)'
)

# Tighten contrib table row cells
content = content.replace(
    '        set_cell_margins(c, top=30, bottom=30, left=30, right=30)',
    '        set_cell_margins(c, top=15, bottom=15, left=25, right=25)'
)
content = content.replace(
    '            p.runs[0].font.size = Pt(9.5)\n'
    '            set_cell_margins(row.cells[c_idx], top=20, bottom=20, left=40, right=40)',
    '            p.runs[0].font.size = Pt(8.5)\n'
    '            set_cell_margins(row.cells[c_idx], top=12, bottom=12, left=25, right=25)'
)

script_path.write_text(content, encoding="utf-8")
print("Adjusted Page 6 team layout to fit all 4 members on 1 page.")
