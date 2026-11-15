from pathlib import Path

script_path = Path("scripts/generate_final_report_docx.py")
content = script_path.read_text(encoding="utf-8")

# Remove the empty paragraph before photo
content = content.replace('    add_body_p(doc, "", space_after=6)\n\n    # Group Photograph Placeholder Box', '    # Group Photograph Placeholder Box')

# Remove double newline in photo box
content = content.replace(
    'r_ph = p_ph.add_run("[ AFFIX TEAM GROUP PHOTOGRAPH HERE ]\\n\\nDimensions: 3.5 inches  5.0 inches\\n(Gaurang Luthra, Purushotham Mahesh, Aditya G, Shaurya Kumar)")',
    'r_ph = p_ph.add_run("[ AFFIX TEAM GROUP PHOTOGRAPH HERE ]\\nDimensions: 3.5 inches  5.0 inches | Team: Gaurang Luthra, Purushotham Mahesh, Aditya G, Shaurya Kumar")'
)

# Remove the empty paragraph after photo
content = content.replace('    add_body_p(doc, "", space_after=8)\n\n    # 50:50 Implementation Breakdown Table', '    # 50:50 Implementation Breakdown Table')

# Style header row cells of contrib table with tighter margins
content = content.replace(
    '    style_table_header(t_contrib.rows[0], col_widths=[1.5, 1.2, 1.8, 1.7])',
    '    style_table_header(t_contrib.rows[0], col_widths=[1.5, 1.2, 1.8, 1.7])\n'
    '    for c in t_contrib.rows[0].cells:\n'
    '        set_cell_margins(c, top=40, bottom=40, left=40, right=40)'
)

script_path.write_text(content, encoding="utf-8")
print("Adjusted Team Details spacing.")
