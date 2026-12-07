"""
TreadVision: Chapter 6 for Database Management Systems (DBMS)
Documents the live verified 12-table SQLite 3 schema (data/database/treadvision.db),
SQLAlchemy ORM mappings, composite foreign keys, SQLite consistency triggers,
domain CHECK constraints, BCNF analysis, ACID transactions, and v_investigation_summaries.
"""
from pathlib import Path
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from scripts.report_common import (
    add_body_p, add_bullet_p, add_heading_1, add_heading_2,
    add_figure_with_caption, style_table_header, style_table_row, format_paragraph
)


def build_dbms_chapter_6(doc, assets_dir: Path):
    """Chapter 6 — Technical Analysis of Relational Database Management Systems Framework"""
    add_heading_1(doc, "CHAPTER 6: DATABASE MANAGEMENT SYSTEMS TECHNICAL ANALYSIS")

    add_heading_2(doc, "6.1 Serverless SQLite 3 Architecture and SQLAlchemy ORM")
    add_body_p(
        doc,
        "TreadVision's persistence layer uses an embedded SQLite 3 relational database (`data/database/treadvision.db`) managed via "
        "SQLAlchemy 2.0 Declarative Base ORM (`app/database/models.py`) and thread-scoped sessions (`app/database/connection.py`). "
        "Because SQLite disables foreign key checks by default, SQLAlchemy connection and pool-checkout listeners execute `PRAGMA foreign_keys = ON;` "
        "on every connection, ensuring uniform constraint enforcement across application sessions and temporary pytest fixtures."
    )

    add_heading_2(doc, "6.2 Verified Live Schema: 12 Tables, 1 Analytical View, 2 Consistency Triggers")
    add_body_p(
        doc,
        "Inspection of the live SQLite catalog confirms 12 relational tables across three operational subdomains—commercial catalogue & vehicle fitments "
        "(`tyres`, `tread_patterns`, `tyre_sizes`, `vehicles`, `fitments`, `tread_features`), forensic investigation & similarity retrieval "
        "(`investigations`, `evidence_images`, `evidence_features`, `matching_runs`, `match_results`), and isolated wear dataset staging "
        "(`wear_dataset_records`)—together with 1 analytical view (`v_investigation_summaries`) and 2 cross-table validation triggers (Figure 6.1)."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "database_er_diagram.png",
        "Figure 6.1: TreadVision Relational Entity-Relationship Diagram (12 Tables, 1 View, 2 Triggers)",
        width_inches=5.9
    )

    add_heading_2(doc, "6.3 Live Table Specifications, Row Counts, and Verified Constraints")
    add_body_p(
        doc,
        "Table 6.1 summarizes every table verified directly from `data/database/treadvision.db`, including exact live row counts, keys, and CHECK constraints."
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 6.1: Live 12-Table Relational Schema Specifications (Verified Against treadvision.db)").bold = True

    t_sch = doc.add_table(rows=13, cols=4)
    t_sch.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_sch.rows[0], [1.35, 0.75, 1.9, 2.5])
    t_sch.rows[0].cells[0].paragraphs[0].text = "Table Name"
    t_sch.rows[0].cells[1].paragraphs[0].text = "Rows"
    t_sch.rows[0].cells[2].paragraphs[0].text = "Keys & Foreign Keys"
    t_sch.rows[0].cells[3].paragraphs[0].text = "Columns, Types & Verified Constraints"

    sch_data = [
        ("tyres", "90", "PK id; IX(manufacturer, model, pattern_name, category)", "manufacturer VARCHAR(100), model VARCHAR(150), pattern_name VARCHAR(150), category VARCHAR(80), construction VARCHAR(50), description TEXT."),
        ("tread_patterns", "6", "PK id; FK tyre_id->tyres.id (UNIQUE)", "image_path VARCHAR(255) NOT NULL, pattern_type VARCHAR(80), symmetry VARCHAR(50), groove_count INT, description TEXT."),
        ("tyre_sizes", "19", "PK id; FK tyre_id->tyres.id (IX)", "width INT NOT NULL, aspect_ratio INT NOT NULL, rim_diameter INT NOT NULL, load_index VARCHAR(20), speed_rating VARCHAR(10)."),
        ("vehicles", "7", "PK id; IX(manufacturer, model)", "manufacturer VARCHAR(100), model VARCHAR(120), generation VARCHAR(80), year_from INT, year_to INT."),
        ("fitments", "21", "PK id; FK tyre_id->tyres.id; FK vehicle_id->vehicles.id", "size VARCHAR(50) NOT NULL, fitment_type VARCHAR(50), source VARCHAR(100). Resolves M:N vehicle-tyre mappings."),
        ("tread_features", "6", "PK id; FK tyre_id->tyres.id (UNIQUE)", "edge_features TEXT, texture_features TEXT, shape_features TEXT, feature_vector TEXT (31-D JSON)."),
        ("investigations", "10", "PK id; UNIQUE case_number", "title VARCHAR(150), investigation_date DATE, location VARCHAR(200), status VARCHAR(50) CHECK IN ('Active','Under Review','Closed','Archived'), is_archived BOOL."),
        ("evidence_images", "34", "PK id; FK investigation_id->investigations.id (RESTRICT); IX image_checksum", "image_path VARCHAR(255), original_filename VARCHAR(255), image_format VARCHAR(20), image_width INT, image_height INT, CHECK(width>0 AND height>0), nullable SHA-256 checksum."),
        ("evidence_features", "34", "PK id; FK evidence_id->evidence_images.id (CASCADE, IX)", "edge/texture/shape/feature_vector TEXT JSON, extraction_method VARCHAR(100), extraction_timestamp DATETIME."),
        ("matching_runs", "34", "PK id; FK evidence_id (CASCADE); UNIQUE(evidence_id, run_number), UNIQUE(id, evidence_id)", "run_number INT CHECK(>=1), matching_method VARCHAR(100), weights_json TEXT, run_timestamp DATETIME, execution_time_ms FLOAT."),
        ("match_results", "170", "PK id; Composite FK (run_id, evidence_id) CASCADE; FK evidence_id CASCADE; FK tread_pattern_id RESTRICT; UNIQUE(run_id, pattern/rank)", "similarity_score FLOAT CHECK(>=0.0 AND <=100.0), rank INT CHECK(>=1), matching_method VARCHAR(100), match_details TEXT."),
        ("wear_dataset_records", "36", "PK id; UNIQUE(sample_id, record_hash); IX(wear_class, physical_tyre_id, image_checksum)", "wear_class CHECK IN ('Good','Moderate','Worn','good','moderate','worn'), image_path, pattern_name, physical_tyre_id, features_json, feature_vector."),
    ]
    for idx, (tn, cnt, fk, att) in enumerate(sch_data, 1):
        row = t_sch.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.35, 0.75, 1.9, 2.5])
        row.cells[0].paragraphs[0].text = tn
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = cnt
        row.cells[2].paragraphs[0].text = fk
        row.cells[3].paragraphs[0].text = att

    add_heading_2(doc, "6.4 Referential Integrity, Composite Keys, and SQLite Trigger Enforcement")
    add_body_p(
        doc,
        "Because single-column foreign keys alone would permit a `match_results` row to cite a `run_id` belonging to a different `evidence_id`, "
        "TreadVision combines a composite unique constraint `UNIQUE(id, evidence_id)` on `matching_runs`, a composite foreign key "
        "`FOREIGN KEY(run_id, evidence_id) REFERENCES matching_runs(id, evidence_id) ON DELETE CASCADE` on `match_results`, and two SQLite "
        "triggers (`trg_validate_match_result_evidence_id` on INSERT and `trg_validate_match_result_evidence_id_update` on UPDATE) that invoke "
        "`RAISE(ABORT, ...)` if mismatched `evidence_id` values occur (Table 6.2)."
    )

    p_tbl2 = doc.add_paragraph()
    format_paragraph(p_tbl2, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl2.add_run("Table 6.2: Referential Integrity Policies, Composite Keys, and Trigger Actions").bold = True

    t_ref = doc.add_table(rows=7, cols=4)
    t_ref.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_ref.rows[0], [1.45, 1.55, 1.25, 2.25])
    t_ref.rows[0].cells[0].paragraphs[0].text = "Parent Entity"
    t_ref.rows[0].cells[1].paragraphs[0].text = "Child Entity"
    t_ref.rows[0].cells[2].paragraphs[0].text = "Policy / Trigger"
    t_ref.rows[0].cells[3].paragraphs[0].text = "Relational Integrity Rationale"

    ref_data = [
        ("investigations", "evidence_images", "ON DELETE RESTRICT", "Blocks deleting an investigation that still owns uploaded evidence items."),
        ("evidence_images", "evidence_features", "ON DELETE CASCADE", "Automatically purges cached 31-D features when evidence is deleted."),
        ("evidence_images", "matching_runs", "ON DELETE CASCADE", "Removes historical matching run logs linked to deleted evidence."),
        ("matching_runs", "match_results", "Composite FK CASCADE + Triggers", "Composite FK + INSERT/UPDATE ABORT triggers keep run_id/evidence_id synchronized."),
        ("tread_patterns", "match_results", "ON DELETE RESTRICT", "Prevents deleting a reference pattern cited by forensic match history."),
        ("tyres / vehicles", "fitments", "Schema FK (No Cascade)", "Resolves OEM M:N tyre-vehicle fitments via junction entity."),
    ]
    for idx, (pe, ce, act, rat) in enumerate(ref_data, 1):
        row = t_ref.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.45, 1.55, 1.25, 2.25])
        row.cells[0].paragraphs[0].text = pe
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = ce
        row.cells[2].paragraphs[0].text = act
        row.cells[2].paragraphs[0].runs[0].font.bold = True
        row.cells[3].paragraphs[0].text = rat

    add_heading_2(doc, "6.5 Normalisation Analysis (1NF to BCNF)")
    add_body_p(
        doc,
        "Table 6.3 summarizes normalisation across the schema. Repeating attributes (tyre sizes, vehicle fitments, matching runs) are separated into "
        "dedicated relations with atomic scalar keys. Numerical 31-D arrays are serialized into atomic JSON TEXT columns to avoid 31-column table bloat "
        "while preserving atomic key retrieval. All non-trivial functional dependencies in `tyres`, `tread_patterns`, `tread_features`, `vehicles`, "
        "`investigations`, `matching_runs`, `match_results`, and `wear_dataset_records` depend exclusively on candidate superkeys (`id`, `case_number`, "
        "`(evidence_id, run_number)`, `(run_id, tread_pattern_id)`, `(run_id, rank)`, `sample_id`, `record_hash`). Note that `evidence_images.image_checksum` "
        "is indexed as a nullable non-unique column so duplicate evidence tracking does not throw fatal constraint blocks on legacy NULL uploads."
    )

    p_tbl3 = doc.add_paragraph()
    format_paragraph(p_tbl3, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl3.add_run("Table 6.3: Formal Database Normalisation Progression Analysis (1NF to BCNF)").bold = True

    t_norm = doc.add_table(rows=5, cols=4)
    t_norm.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_norm.rows[0], [0.9, 1.85, 1.85, 1.9])
    t_norm.rows[0].cells[0].paragraphs[0].text = "Form"
    t_norm.rows[0].cells[1].paragraphs[0].text = "Anomaly Addressed"
    t_norm.rows[0].cells[2].paragraphs[0].text = "Schema Design Resolution"
    t_norm.rows[0].cells[3].paragraphs[0].text = "Verified Status"

    norm_data = [
        ("1NF", "Multi-valued sizes & vehicle apps.", "Decomposed into tyre_sizes and fitments.", "Satisfied via atomic columns + JSON scalars."),
        ("2NF", "Partial composite key dependencies.", "Surrogate PK id + UNIQUE composite keys.", "Satisfied across all associative tables."),
        ("3NF", "Transitive tyre->fitment->vehicle.", "Vehicle specs isolated in vehicles table.", "Satisfied: non-key attributes depend on PK."),
        ("BCNF", "Overlapping superkey determinants.", "Composite UNIQUE constraints enforced.", "Satisfied across all primary/candidate keys."),
    ]
    for idx, (nf, vio, res, st) in enumerate(norm_data, 1):
        row = t_norm.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[0.9, 1.85, 1.85, 1.9])
        row.cells[0].paragraphs[0].text = nf
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = vio
        row.cells[2].paragraphs[0].text = res
        row.cells[3].paragraphs[0].text = st

    add_heading_2(doc, "6.6 Analytical SQL View (v_investigation_summaries) & ACID Transactions")
    add_body_p(
        doc,
        "The live database defines `v_investigation_summaries` (Figure 6.2), aggregating distinct evidence items, matching runs, match results, "
        "peak similarity score (`[0.0, 100.0]`), and Rank=1 pattern/manufacturer metadata via LEFT JOINs and correlated subqueries:"
    )
    add_body_p(
        doc,
        "CREATE VIEW v_investigation_summaries AS\n"
        "SELECT i.id AS investigation_id, i.case_number, i.title, i.status, i.is_archived, i.investigation_date,\n"
        "       COUNT(DISTINCT e.id) AS evidence_count,\n"
        "       COUNT(DISTINCT r.id) AS total_matching_runs,\n"
        "       COUNT(DISTINCT m.id) AS total_matches_recorded,\n"
        "       COALESCE(MAX(m.similarity_score), 0.0) AS highest_similarity_score,\n"
        "       (SELECT tp.pattern_type FROM match_results m2 JOIN evidence_images e2 ON m2.evidence_id=e2.id\n"
        "        JOIN tread_patterns tp ON m2.tread_pattern_id=tp.id WHERE e2.investigation_id=i.id AND m2.rank=1\n"
        "        ORDER BY m2.similarity_score DESC LIMIT 1) AS top_pattern_type,\n"
        "       (SELECT t.manufacturer || ' ' || t.model FROM match_results m3 JOIN evidence_images e3 ON m3.evidence_id=e3.id\n"
        "        JOIN tread_patterns tp2 ON m3.tread_pattern_id=tp2.id JOIN tyres t ON tp2.tyre_id=t.id\n"
        "        WHERE e3.investigation_id=i.id AND m3.rank=1 ORDER BY m3.similarity_score DESC LIMIT 1) AS top_candidate_tyre\n"
        "FROM investigations i LEFT JOIN evidence_images e ON i.id=e.investigation_id\n"
        "LEFT JOIN matching_runs r ON e.id=r.evidence_id LEFT JOIN match_results m ON e.id=m.evidence_id\n"
        "GROUP BY i.id, i.case_number, i.title, i.status, i.is_archived, i.investigation_date;",
        bold=False, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT
    )

    add_figure_with_caption(
        doc,
        assets_dir / "fig_dbms_view_join_flow.png",
        "Figure 6.2: Analytical SQL View (v_investigation_summaries) Multi-Table Join and Subquery Path",
        width_inches=5.8
    )

    add_body_p(
        doc,
        "ACID transactional boundaries (`app/database/forensic_repository.py`) wrap evidence storage, feature extraction persistence, "
        "run numbering, and top-k candidate insertions in atomic units of work (Figure 6.3). Constraint, CHECK, or trigger violations immediately "
        "invoke `session.rollback()`, preventing partial matching runs or orphaned feature rows. Startup self-healing (`migrate_schema()` & "
        "`verify_database_integrity()` in `app/database/connection.py`) non-destructively repairs schema columns/triggers and checks `PRAGMA foreign_key_check`."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "fig_dbms_acid_rollback_flow.png",
        "Figure 6.3: ACID Transaction Lifecycle, Composite Foreign Keys, and Trigger Rollback Flow",
        width_inches=5.8
    )
