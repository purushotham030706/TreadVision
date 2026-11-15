import re
from pathlib import Path

script_path = Path("scripts/generate_final_report_docx.py")
content = script_path.read_text(encoding="utf-8")

# Tighten the meta table paragraphs
content = re.sub(
    r'format_paragraph\(p_ph, space_before=\d+, space_after=\d+, align=WD_ALIGN_PARAGRAPH\.CENTER\)',
    'format_paragraph(p_ph, space_before=8, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)',
    content
)

# Tighten intro to contrib table
content = content.replace(
    'space_before=1, space_after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY',
    'space_before=1, space_after=2, align=WD_ALIGN_PARAGRAPH.JUSTIFY'
)

# Ensure meta table rows have space 0
content = content.replace(
    '        format_paragraph(p0, space_before=1, space_after=1)\n        format_paragraph(p1, space_before=1, space_after=1)',
    '        format_paragraph(p0, space_before=0, space_after=0)\n        format_paragraph(p1, space_before=0, space_after=0)'
)

# Make photo box text 9.5pt
content = content.replace(
    'r_ph.font.size = Pt(10)',
    'r_ph.font.size = Pt(9.5)'
)

script_path.write_text(content, encoding="utf-8")
print("Updated scripts/generate_final_report_docx.py with tighter Page 6 layout.")
