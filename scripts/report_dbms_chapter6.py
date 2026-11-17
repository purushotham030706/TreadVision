"""
TreadVision: Chapter 6 for Database Management Systems (DBMS)
Provides exhaustive technical treatment of SQLite architecture, SQLAlchemy ORM,
11-table relational schema + 1 analytical view, BCNF normalization, referential integrity,
domain CHECK constraints, ACID transaction workflows, and multi-table analytical SQL queries.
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

def build_dbms_chapter_6(doc, assets_dir: Path):
    """Chapter 6 — Technical Analysis of Relational Database Management Systems Framework"""
    add_heading_1(doc, "CHAPTER 6: DATABASE MANAGEMENT SYSTEMS TECHNICAL ANALYSIS")
    
    add_heading_2(doc, "6.1 Relational Architecture and SQLite 3 Serverless Database Engine")
    add_body_p(
        doc,
        "The persistence layer of TreadVision is architected on an embedded, serverless relational database management system (RDBMS) "
        "powered by SQLite 3. Unlike client-server database architectures (e.g., PostgreSQL, MySQL) that require active background daemon processes, "
        "network socket configurations, and administrative credential management, SQLite operates directly within the host application process space. "
        "The entire database state is stored in a single, compact, cross-platform disk file located at `data/database/treadvision.db`. "
        "To maximize concurrency and read performance, the engine operates in Write-Ahead Logging (WAL) mode (`PRAGMA journal_mode = WAL;`), "
        "allowing concurrent read operations to execute without acquiring exclusive database table locks while writes occur in an append-only log."
    )

    add_heading_2(doc, "6.2 Object-Relational Mapping (ORM) via SQLAlchemy Declarative Base")
    add_body_p(
        doc,
        "To abstract low-level SQL syntax while preserving strict relational constraints, TreadVision employs the SQLAlchemy Object-Relational "
        "Mapping (ORM) framework utilizing the Declarative Base paradigm. Database entities are defined as Python classes inheriting from "
        "`declarative_base()`. Database session lifecycles are managed through a thread-local factory (`sessionmaker(bind=engine)`), "
        "providing scoped sessions (`SessionLocal`) that enforce strict transactional boundaries. The application implements the Context Manager "
        "pattern: transactions automatically commit upon successful execution, while any unhandled exception immediately triggers an atomic rollback "
        "(`session.rollback()`), guaranteeing zero database corruption."
    )

    add_heading_2(doc, "6.3 Comprehensive Entity-Relationship (ER) Model and Entity Specifications")
    add_body_p(
        doc,
        "The TreadVision database schema is rigorously normalized into 11 discrete relational tables and 1 analytical reporting view (Figure 6.1). "
        "The entities map directly to the three core operational domains: commercial tyre catalogue management, OEM vehicle fitments, "
        "and forensic crime-scene investigation tracking."
    )

    add_figure_with_caption(
        doc,
        assets_dir / "database_er_diagram.png",
        "Figure 6.1: TreadVision Relational Entity-Relationship (ER) Diagram Illustrating All 11 Entities and Relationships",
        width_inches=5.8
    )

    add_heading_2(doc, "6.4 Relational Schema Tables, Attribute Domains, and PK/FK Annotations")
    add_body_p(
        doc,
        "Table 6.1 delineates the complete 12-table relational schema specification, documenting entity attributes, data types, primary keys (PK), "
        "foreign keys (FK), and unique business constraints across the entire persistence architecture."
    )

    p_tbl = doc.add_paragraph()
    format_paragraph(p_tbl, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl.add_run("Table 6.1: Comprehensive Relational Table Specifications and Constraints").bold = True

    t_sch = doc.add_table(rows=13, cols=4)
    t_sch.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_sch.rows[0], [1.3, 1.4, 1.4, 2.4])
    t_sch.rows[0].cells[0].paragraphs[0].text = "Table Name"
    t_sch.rows[0].cells[1].paragraphs[0].text = "Primary Key"
    t_sch.rows[0].cells[2].paragraphs[0].text = "Foreign Keys & Constraints"
    t_sch.rows[0].cells[3].paragraphs[0].text = "Attributes & Domain Descriptions"

    sch_data = [
        ("tyres", "id (INTEGER PK)", "None", "manufacturer (TEXT NOT NULL), model (TEXT NOT NULL), pattern_name (TEXT), category (TEXT), construction (TEXT), description (TEXT). Commercial tyre catalogue entities."),
        ("tread_patterns", "id (INTEGER PK)", "tyre_id -> tyres.id (RESTRICT, UNIQUE)", "image_path (TEXT NOT NULL), pattern_type (TEXT), symmetry (TEXT), groove_count (INT), description (TEXT). Reference tread pattern geometry."),
        ("tyre_sizes", "id (INTEGER PK)", "tyre_id -> tyres.id (RESTRICT)", "width (INT NOT NULL), aspect_ratio (INT NOT NULL), rim_diameter (INT NOT NULL), load_index (INT), speed_rating (TEXT). Dimension specifications."),
        ("vehicles", "id (INTEGER PK)", "None", "manufacturer (TEXT NOT NULL), model (TEXT NOT NULL), generation (TEXT), year_from (INT), year_to (INT). OEM vehicle profiles."),
        ("fitments", "id (INTEGER PK)", "tyre_id -> tyres.id, vehicle_id -> vehicles.id (RESTRICT)", "size (TEXT NOT NULL), fitment_type (TEXT), source (TEXT). Associative junction entity linking vehicles and compatible tyres."),
        ("tread_features", "id (INTEGER PK)", "tyre_id -> tyres.id (CASCADE, UNIQUE)", "edge_features (TEXT JSON), texture_features (TEXT JSON), shape_features (TEXT JSON), feature_vector (TEXT JSON). Precomputed 31-D baseline features."),
        ("investigations", "id (INTEGER PK)", "case_number (UNIQUE NOT NULL)", "title (TEXT NOT NULL), investigation_date (DATE), description (TEXT), location (TEXT), status (TEXT CHECK IN ('Active','Archived','Closed')), is_archived (BOOL), archived_at (TIMESTAMP), created_at (TIMESTAMP)."),
        ("evidence_images", "id (INTEGER PK)", "investigation_id -> investigations.id (RESTRICT)", "image_path (TEXT NOT NULL), original_filename (TEXT), image_format (TEXT), image_width (INT), image_height (INT), upload_timestamp (TIMESTAMP), image_checksum (TEXT UNIQUE NOT NULL)."),
        ("evidence_features", "id (INTEGER PK)", "evidence_id -> evidence_images.id (CASCADE, UNIQUE)", "edge_features (TEXT JSON), texture_features (TEXT JSON), shape_features (TEXT JSON), feature_vector (TEXT JSON), extraction_method (TEXT), extraction_timestamp (TIMESTAMP)."),
        ("matching_runs", "id (INTEGER PK)", "evidence_id -> evidence_images.id (CASCADE)", "run_number (INT CHECK >= 1), matching_method (TEXT), weights_json (TEXT JSON), run_timestamp (TIMESTAMP), execution_time_ms (REAL), notes (TEXT). UNIQUE(evidence_id, run_number), UNIQUE(id, evidence_id)."),
        ("match_results", "id (INTEGER PK)", "evidence_id -> evidence_images.id (CASCADE), (run_id, evidence_id) -> matching_runs (CASCADE), tread_pattern_id -> tread_patterns.id (RESTRICT)", "similarity_score (REAL CHECK BETWEEN 0.0 AND 1.0), rank (INT CHECK >= 1), matching_method (TEXT), match_details (TEXT JSON), match_timestamp (TIMESTAMP). UNIQUE(run_id, tread_pattern_id), UNIQUE(run_id, rank)."),
        ("wear_dataset_records", "id (INTEGER PK)", "sample_id (UNIQUE NOT NULL), record_hash (UNIQUE NOT NULL)", "wear_class (TEXT CHECK IN ('Good','Moderate','Worn')), image_path (TEXT NOT NULL), image_checksum (TEXT), pattern_name (TEXT), physical_tyre_id (TEXT), source_type (TEXT), dataset_name (TEXT), features_json (TEXT JSON), feature_vector (TEXT JSON), created_at (TIMESTAMP)."),
    ]
    for idx, (tn, pk, fk, att) in enumerate(sch_data, 1):
        row = t_sch.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.3, 1.4, 1.4, 2.4])
        row.cells[0].paragraphs[0].text = tn
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = pk
        row.cells[2].paragraphs[0].text = fk
        row.cells[3].paragraphs[0].text = att

    add_heading_2(doc, "6.5 Referential Integrity Enforcement and Cascading Delete Rules")
    add_body_p(
        doc,
        "By default, SQLite disables foreign key constraint enforcement for legacy compatibility. TreadVision explicitly enables foreign key "
        "checking on every connection establishing `PRAGMA foreign_keys = ON;`. The schema enforces dual-directional referential policies (Table 6.2):"
    )
    add_bullet_p(doc, "Restricted Evidentiary Parent Deletion: ", "In the forensic subsystem, `evidence_images` references `investigations` with `ON DELETE RESTRICT`. An active investigation dossier containing uploaded impression evidence cannot be deleted, preserving forensic chain-of-custody.")
    add_bullet_p(doc, "Cascading Match Child Deletion: ", "When an evidence image is purged, child records in `evidence_features`, `matching_runs`, and `match_results` are removed via `ON DELETE CASCADE`, eliminating orphaned feature caches.")
    add_bullet_p(doc, "Restricted Reference Pattern Deletion: ", "In `match_results`, foreign key `tread_pattern_id` enforces `ON DELETE RESTRICT`. A reference catalogue pattern cannot be deleted if historical forensic candidate match logs reference it.")
    add_bullet_p(doc, "Restricted Catalogue Deletion: ", "In the commercial catalogue subsystem, `fitments` references `tyres` and `vehicles` with `ON DELETE RESTRICT`. A tyre model or vehicle profile cannot be deleted if active fitment mappings reference it.")

    p_tbl2 = doc.add_paragraph()
    format_paragraph(p_tbl2, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl2.add_run("Table 6.2: Referential Integrity Actions and Foreign Key Cascade Rules").bold = True

    t_ref = doc.add_table(rows=7, cols=4)
    t_ref.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_ref.rows[0], [1.5, 1.5, 1.2, 2.3])
    t_ref.rows[0].cells[0].paragraphs[0].text = "Parent Entity"
    t_ref.rows[0].cells[1].paragraphs[0].text = "Child Entity"
    t_ref.rows[0].cells[2].paragraphs[0].text = "Action Policy"
    t_ref.rows[0].cells[3].paragraphs[0].text = "Relational Integrity Rationale"

    ref_data = [
        ("investigations", "evidence_images", "RESTRICT", "Prohibits deleting an investigation dossier if active physical evidence images exist."),
        ("evidence_images", "evidence_features", "CASCADE", "Deleting an evidence image automatically purges extracted 31-D and ORB feature caches."),
        ("evidence_images", "matching_runs", "CASCADE", "Deleting an evidence image purges all executed forensic matching run logs."),
        ("matching_runs", "match_results", "CASCADE", "Deleting a matching run automatically purges its ranked candidate match rows."),
        ("tread_patterns", "match_results", "RESTRICT", "Prohibits deleting a reference pattern if forensic match history depends on it."),
        ("tyres", "fitments", "RESTRICT", "Prohibits deleting a tyre model if active vehicle fitment associations reference it."),
    ]
    for idx, (pe, ce, act, rat) in enumerate(ref_data, 1):
        row = t_ref.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.5, 1.5, 1.2, 2.3])
        row.cells[0].paragraphs[0].text = pe
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = ce
        row.cells[2].paragraphs[0].text = act
        row.cells[2].paragraphs[0].runs[0].font.bold = True
        row.cells[3].paragraphs[0].text = rat

    add_heading_2(doc, "6.6 Domain CHECK Constraints, Composite Uniqueness, and Cryptographic Checksums")
    add_body_p(
        doc,
        "To ensure absolute domain consistency, the schema defines declarative SQL `CHECK` constraints and composite `UNIQUE` keys directly at the database engine level: "
        "(1) `investigations.status` enforces `CHECK(status IN ('Active', 'Archived', 'Closed'))`; "
        "(2) `matching_runs.run_number` enforces `CHECK(run_number >= 1)` with `UNIQUE(evidence_id, run_number)`; "
        "(3) `match_results.similarity_score` enforces `CHECK(similarity_score >= 0.0 AND similarity_score <= 1.0)`; "
        "(4) `match_results.rank` enforces `CHECK(rank >= 1)` with `UNIQUE(run_id, rank)` and `UNIQUE(run_id, tread_pattern_id)`; and "
        "(5) `wear_dataset_records.wear_class` enforces `CHECK(wear_class IN ('Good', 'Moderate', 'Worn'))`. "
        "Furthermore, to guarantee evidentiary chain-of-custody and prevent duplicate ingestion, `evidence_images.image_checksum` and "
        "`wear_dataset_records.record_hash` store unique 64-character SHA-256 cryptographic hashes, rejecting duplicate uploads and detecting tampering."
    )

    add_heading_2(doc, "6.7 Database Normalisation Walk-Through and BCNF Formal Demonstration")
    add_body_p(
        doc,
        "The relational schema was designed through rigorous formal normalisation, eliminating update, insertion, and deletion anomalies (Table 6.3):"
    )
    add_bullet_p(doc, "First Normal Form (1NF) & Pragmatic JSON Storage: ", "All basic relational attributes are atomic scalar values. Repeating groups (tyre sizes, fitments, matching runs) are decomposed into independent tables with distinct primary keys. For complex numerical descriptors (`feature_vector`, `features_json`), values are stored as serialized JSON text strings. Physically, SQLite stores these as atomic TEXT scalars, strictly satisfying physical 1NF. Logically, embedding 31-D vectors eliminates the massive join overhead of 31 separate float columns while allowing atomic retrieval for ML inference.")
    add_bullet_p(doc, "Second Normal Form (2NF): ", "Every non-prime attribute is fully functionally dependent on the complete primary key. In compound-key relationships such as `fitments` and `match_results`, surrogate primary keys (`id`) are utilized, and functional dependencies depend on the entire candidate superkey composite.")
    add_bullet_p(doc, "Third Normal Form (3NF): ", "All transitive dependencies are eliminated. Vehicle attributes (`manufacturer`, `model`, `generation`, `year_from`, `year_to`) are isolated into `vehicles`, and dimension attributes into `tyre_sizes`. Non-key attributes depend strictly and directly on candidate keys.")
    add_bullet_p(doc, "Boyce-Codd Normal Form (BCNF) Demonstration: ", "A relation R is in BCNF if, for every non-trivial functional dependency X -> Y, X is a superkey. In our schema: in `tyres`, {id} is the unique superkey determinant; in `tread_patterns`, {id} and {tyre_id} are both superkeys; in `investigations`, {id} and {case_number} are candidate superkeys; in `evidence_images`, {id} and {image_checksum} are superkeys; in `matching_runs`, {id} and {evidence_id, run_number} are superkeys; in `match_results`, {id}, {run_id, tread_pattern_id}, and {run_id, rank} are superkeys; and in `wear_dataset_records`, {id}, {sample_id}, and {record_hash} are candidate superkeys. Because every determinant across all non-trivial functional dependencies is a candidate superkey, the entire schema strictly satisfies BCNF.")

    p_tbl3 = doc.add_paragraph()
    format_paragraph(p_tbl3, space_before=4, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    p_tbl3.add_run("Table 6.3: Formal Database Normalisation Progression Analysis").bold = True

    t_norm = doc.add_table(rows=5, cols=4)
    t_norm.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_header(t_norm.rows[0], [1.1, 1.8, 1.8, 1.8])
    t_norm.rows[0].cells[0].paragraphs[0].text = "Form"
    t_norm.rows[0].cells[1].paragraphs[0].text = "Relational Violation"
    t_norm.rows[0].cells[2].paragraphs[0].text = "Decomposition Resolution"
    t_norm.rows[0].cells[3].paragraphs[0].text = "Verification State"

    norm_data = [
        ("1NF", "Multi-valued tyre sizes and vehicle names.", "Decomposed into separate tyre_sizes and vehicles tables.", "Satisfied: all fields atomic."),
        ("2NF", "Partial key dependence in early multi-attribute keys.", "Created dedicated surrogate keys with composite unique checks.", "Satisfied: zero partial dependency."),
        ("3NF", "Transitive dependency: tyre -> fitment -> vehicle.", "Isolated fitments as independent junction entity.", "Satisfied: non-key -> PK strictly."),
        ("BCNF", "Overlapping candidate key anomalies.", "All determinants verified as formal candidate superkeys.", "Satisfied: verified BCNF design."),
    ]
    for idx, (nf, vio, res, st) in enumerate(norm_data, 1):
        row = t_norm.rows[idx]
        style_table_row(row, is_even=(idx % 2 == 0), col_widths=[1.1, 1.8, 1.8, 1.8])
        row.cells[0].paragraphs[0].text = nf
        row.cells[0].paragraphs[0].runs[0].font.bold = True
        row.cells[1].paragraphs[0].text = vio
        row.cells[2].paragraphs[0].text = res
        row.cells[3].paragraphs[0].text = st

    add_heading_2(doc, "6.8 Transaction Management, Concurrency Control, and ACID Compliance")
    add_body_p(
        doc,
        "TreadVision guarantees full ACID transactional compliance across all data mutation workflows: "
        "(1) Atomicity: Unit-of-work transactions execute all-or-nothing. If a forensic matching run fails midway through writing rank 3, "
        "SQLAlchemy triggers `session.rollback()`, ensuring zero partial match rows persist; "
        "(2) Consistency: Engine-level CHECK constraints and foreign keys prohibit corrupt states; "
        "(3) Isolation: In SQLite WAL mode, readers do not block writers, and writers do not block readers. Read transactions observe "
        "a consistent point-in-time database snapshot; and "
        "(4) Durability: SQLite issues `fsync()` system calls upon transaction commit, guaranteeing data survives sudden OS or application crashes."
    )

    add_heading_2(doc, "6.9 Advanced Multi-Table SQL Joins and Analytical Reporting Views")
    add_body_p(
        doc,
        "The schema implements the analytical database view `v_investigation_summaries`, which aggregates active investigations, "
        "evidence counts, completed matching runs, and the highest-ranked candidate tyre manufacturer via an optimized multi-table join:"
    )
    add_body_p(
        doc,
        "CREATE VIEW v_investigation_summaries AS\n"
        "SELECT inv.id, inv.case_number, inv.title, inv.status,\n"
        "       COUNT(DISTINCT ev.id) AS evidence_count,\n"
        "       COUNT(DISTINCT mr.id) AS match_result_count,\n"
        "       (SELECT t.manufacturer FROM match_results mr2\n"
        "        JOIN tread_patterns tp ON mr2.tread_pattern_id = tp.id\n"
        "        JOIN tyres t ON tp.tyre_id = t.id\n"
        "        JOIN evidence_images ev2 ON mr2.evidence_id = ev2.id\n"
        "        WHERE ev2.investigation_id = inv.id\n"
        "        ORDER BY mr2.similarity_score DESC LIMIT 1) AS top_matched_manufacturer\n"
        "FROM investigations inv\n"
        "LEFT JOIN evidence_images ev ON ev.investigation_id = inv.id\n"
        "LEFT JOIN match_results mr ON mr.evidence_id = ev.id\n"
        "GROUP BY inv.id;",
        bold=True, italic=True
    )

    add_heading_2(doc, "6.10 Schema Self-Healing, Initialization, and Dynamic Dataset Persistence")
    add_body_p(
        doc,
        "To ensure robust zero-configuration deployment, the database layer implements self-healing initialization (`ensure_system_initialized()`). "
        "On startup, `verify_database_integrity()` queries SQLite `PRAGMA quick_check;` and verifies that all 12 tables and baseline catalogue records "
        "exist. If the database file is missing or corrupted, the system automatically rebuilds the schema, precomputes 31-D feature vectors, "
        "and seeds baseline records. Furthermore, the recently restored CSV Ingestion engine dynamically inserts validated wear records into "
        "`wear_dataset_records` within an atomic transaction, persisting new dataset samples for candidate model retraining."
    )
