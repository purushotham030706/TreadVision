"""
TreadVision: Comprehensive CSV Importer and Dataset Ingestion Engine
Supports:
1. Format A (Image-based wear dataset): Image paths + ground truth labels + physical tyre metadata
   -> Image validation -> 10-stage DIP feature extraction -> 31-D storage with SHA-256 fingerprinting.
2. Format B (Pre-extracted 31-D feature dataset): 31 numeric features + labels + group metadata
   -> Boundary validation -> Non-finite checking -> Atomic storage.
3. Format C (Tyre reference catalogue): Reference tyres, patterns, dimensions, and fitments.
Features:
- Automatic schema & format auto-detection
- Row-level validation and actionable error diagnostics
- Cryptographic duplicate prevention (record hashing & image checksums)
- ACID transaction safety (full rollback on unexpected errors, zero partial writes)
- Downloadable error report generation
- Full preservation of existing records
"""
from typing import Dict, Any, List, Tuple, Optional, Union
from pathlib import Path
import csv
import io
import json
import hashlib
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image

from app.config import BASE_DIR, WEAR_CLASSES
from app.database.connection import SessionLocal, get_db_session
from app.database.models import Tyre, TreadPattern, TyreSize, Vehicle, Fitment, WearDatasetRecord
from app.image_processing.pipeline import ImageProcessingPipeline, PipelineResult
from app.image_processing.feature_fusion import FEATURE_NAMES

REQUIRED_TYRE_FIELDS = ["manufacturer", "model", "pattern_name", "category"]
VALID_WEAR_CLASSES = set(WEAR_CLASSES) | {"good", "moderate", "worn", "Good", "Moderate", "Worn"}

# Column aliases for flexible CSV ingestion
IMAGE_PATH_ALIASES = ["image_path", "relative_image_path", "file_path", "image", "filepath", "path"]
LABEL_ALIASES = ["label", "wear_class", "original_label", "class", "wear_state", "target"]
TYRE_ID_ALIASES = ["physical_tyre_id", "tyre_id", "group_id", "group", "tyre", "physical_id"]
PATTERN_ALIASES = ["pattern_name", "tread_pattern", "pattern", "pattern_type", "model_pattern"]
SAMPLE_ID_ALIASES = ["sample_id", "image_id", "id", "sample", "record_id"]


def _find_column(df_columns: List[str], aliases: List[str]) -> Optional[str]:
    """Find the first matching column name from aliases (case-insensitive)."""
    norm_cols = {c.strip().lower(): c for c in df_columns}
    for alias in aliases:
        if alias.lower() in norm_cols:
            return norm_cols[alias.lower()]
    return None


def detect_csv_format(csv_input: Union[str, Path, io.StringIO, io.BytesIO, pd.DataFrame]) -> Dict[str, Any]:
    """
    Automatically detect the CSV format, validate schema structure, and return preview.
    Returns:
        Dict containing:
        - format_type: 'wear_features' | 'wear_images' | 'tyre_catalogue' | 'unknown'
        - format_name: Human-readable format title
        - confidence: float between 0.0 and 1.0
        - column_mapping: Dict of resolved column aliases
        - missing_required: List of missing mandatory columns
        - row_count: int
        - preview_df: pd.DataFrame (first 5 rows)
        - message: Diagnostic status message
    """
    try:
        if isinstance(csv_input, pd.DataFrame):
            df = csv_input.copy()
        elif isinstance(csv_input, (str, Path)):
            path = Path(csv_input)
            if not path.exists():
                return {
                    "format_type": "unknown",
                    "format_name": "File Not Found",
                    "confidence": 0.0,
                    "column_mapping": {},
                    "missing_required": [],
                    "row_count": 0,
                    "preview_df": pd.DataFrame(),
                    "message": f"CSV file not found at: {csv_input}"
                }
            df = pd.read_csv(path)
        elif isinstance(csv_input, (io.StringIO, io.BytesIO)):
            df = pd.read_csv(csv_input)
            csv_input.seek(0)
        else:
            return {
                "format_type": "unknown",
                "format_name": "Unsupported Input",
                "confidence": 0.0,
                "column_mapping": {},
                "missing_required": [],
                "row_count": 0,
                "preview_df": pd.DataFrame(),
                "message": f"Unsupported CSV input type: {type(csv_input)}"
            }
    except Exception as e:
        return {
            "format_type": "unknown",
            "format_name": "Malformed CSV",
            "confidence": 0.0,
            "column_mapping": {},
            "missing_required": [],
            "row_count": 0,
            "preview_df": pd.DataFrame(),
            "message": f"Error parsing CSV content: {str(e)}"
        }

    raw_cols = [str(c).strip() for c in df.columns]
    lower_cols = set(c.lower() for c in raw_cols)

    # 1. Test for Pre-extracted 31-D Feature Dataset (Format B)
    matched_features = [f for f in FEATURE_NAMES if f.lower() in lower_cols]
    label_col = _find_column(raw_cols, LABEL_ALIASES)
    if len(matched_features) == len(FEATURE_NAMES) and label_col is not None:
        return {
            "format_type": "wear_features",
            "format_name": "Pre-Extracted 31-D Feature Dataset (Format B)",
            "confidence": 1.0,
            "column_mapping": {
                "label": label_col,
                "sample_id": _find_column(raw_cols, SAMPLE_ID_ALIASES) or "image_id",
                "physical_tyre_id": _find_column(raw_cols, TYRE_ID_ALIASES) or "physical_tyre_id",
                "pattern_name": _find_column(raw_cols, PATTERN_ALIASES) or "pattern_name",
                "image_path": _find_column(raw_cols, IMAGE_PATH_ALIASES),
            },
            "missing_required": [],
            "row_count": len(df),
            "preview_df": df.head(5),
            "message": f"Detected pre-extracted feature dataset containing all 31 features and label column '{label_col}'."
        }

    # 2. Test for Image-based Wear Dataset (Format A)
    img_col = _find_column(raw_cols, IMAGE_PATH_ALIASES)
    if img_col is not None and label_col is not None:
        return {
            "format_type": "wear_images",
            "format_name": "Image-Based Wear Dataset (Format A)",
            "confidence": 0.95,
            "column_mapping": {
                "image_path": img_col,
                "label": label_col,
                "sample_id": _find_column(raw_cols, SAMPLE_ID_ALIASES),
                "physical_tyre_id": _find_column(raw_cols, TYRE_ID_ALIASES),
                "pattern_name": _find_column(raw_cols, PATTERN_ALIASES),
            },
            "missing_required": [],
            "row_count": len(df),
            "preview_df": df.head(5),
            "message": f"Detected image-based wear dataset: image column '{img_col}', label column '{label_col}'."
        }

    # 3. Test for Tyre Catalogue Reference Dataset (Format C)
    mfg_col = _find_column(raw_cols, ["manufacturer", "mfg", "brand"])
    model_col = _find_column(raw_cols, ["model", "tyre_model"])
    pat_col = _find_column(raw_cols, ["pattern_name", "pattern"])
    cat_col = _find_column(raw_cols, ["category", "type"])
    if mfg_col and model_col and pat_col and cat_col:
        return {
            "format_type": "tyre_catalogue",
            "format_name": "Reference Tyre Catalogue (Format C)",
            "confidence": 0.90,
            "column_mapping": {
                "manufacturer": mfg_col,
                "model": model_col,
                "pattern_name": pat_col,
                "category": cat_col,
                "construction": _find_column(raw_cols, ["construction"]),
                "description": _find_column(raw_cols, ["description"]),
                "image_path": _find_column(raw_cols, ["image_path"]),
                "sizes": _find_column(raw_cols, ["sizes"])
            },
            "missing_required": [],
            "row_count": len(df),
            "preview_df": df.head(5),
            "message": f"Detected tyre catalogue reference records with mandatory manufacturer, model, and pattern columns."
        }

    # 4. Unknown or Partial Schema
    missing = []
    if len(matched_features) > 0 and len(matched_features) < len(FEATURE_NAMES):
        missing_feats = [f for f in FEATURE_NAMES if f.lower() not in lower_cols]
        missing.append(f"Missing {len(missing_feats)}/31 31-D feature columns (e.g. {missing_feats[:3]})")
    if not label_col and not mfg_col:
        missing.append("Missing target label column ('label', 'wear_class', or 'original_label')")
    if not img_col and not mfg_col and len(matched_features) == 0:
        missing.append("Missing image path column ('image_path', 'relative_image_path', or 'file_path')")

    return {
        "format_type": "unknown",
        "format_name": "Unrecognized CSV Schema",
        "confidence": 0.0,
        "column_mapping": {},
        "missing_required": missing,
        "row_count": len(df),
        "preview_df": df.head(5),
        "message": (
            "CSV schema does not match any supported TreadVision format. "
            "Supported formats: Format A (image_path, label), Format B (31 feature columns + label), "
            "or Format C (manufacturer, model, pattern_name, category)."
        )
    }


def validate_wear_feature_values(row_dict: Dict[str, Any]) -> Tuple[bool, str, List[float]]:
    """
    Validate numeric validity, finiteness, and boundaries for all 31 features.
    Returns: (is_valid: bool, error_message: str, feature_vector: List[float])
    """
    vec: List[float] = []
    for feat in FEATURE_NAMES:
        val = row_dict.get(feat)
        if val is None or (isinstance(val, str) and not val.strip()):
            return False, f"Missing value for feature '{feat}'", []
        try:
            f_val = float(val)
        except (ValueError, TypeError):
            return False, f"Non-numeric value '{val}' for feature '{feat}'", []

        if not np.isfinite(f_val):
            return False, f"Non-finite value (NaN/Inf) for feature '{feat}'", []

        # Domain boundary checks
        if "density" in feat and (f_val < 0.0 or f_val > 1.0):
            return False, f"Density feature '{feat}' out of bounds [0, 1]: {f_val}", []
        if feat in ("shape_solidity", "shape_circularity", "texture_homogeneity", "texture_energy", "texture_asm") and (f_val < 0.0 or f_val > 1.0):
            return False, f"Normalized feature '{feat}' out of bounds [0, 1]: {f_val}", []
        if "contrast" in feat and f_val < -1e-6:
            return False, f"Contrast feature '{feat}' cannot be negative: {f_val}", []

        vec.append(round(f_val, 6))

    return True, "", vec


def resolve_image_path(raw_path: str) -> Optional[Path]:
    """Resolve image path either as absolute or relative to workspace root."""
    p = Path(raw_path.strip())
    if p.is_absolute() and p.exists():
        return p
    rel = BASE_DIR / p
    if rel.exists():
        return rel
    # Try data/ prefix if omitted
    data_rel = BASE_DIR / "data" / p
    if data_rel.exists():
        return data_rel
    return None


def calculate_file_checksum(file_path: Path) -> str:
    """Compute SHA-256 cryptographic checksum of file contents."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_feature_vector_hash(feature_vector: List[float], wear_class: Optional[str] = None) -> str:
    """
    Compute deterministic SHA-256 fingerprint based strictly on the 31-D feature vector
    content and class label, independently of sample_id.
    Guarantees that identical feature vectors cannot be repeatedly imported by renaming sample_id.
    """
    norm_vec_str = ",".join(f"{round(float(v), 6):.6f}" for v in feature_vector)
    if wear_class:
        content = f"{wear_class.strip().capitalize()}:{norm_vec_str}".encode("utf-8")
    else:
        content = norm_vec_str.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def import_wear_dataset_from_csv(
    csv_input: Union[str, Path, io.StringIO, io.BytesIO, pd.DataFrame],
    format_type: Optional[str] = None,
    session: Optional[Any] = None,
    progress_callback: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Import and validate wear dataset records from CSV.
    Supports Format A (image-based) and Format B (pre-extracted 31-D features).
    Executes within an atomic transaction with duplicate prevention and row-level audit logging.
    """
    det = detect_csv_format(csv_input)
    actual_format = format_type or det["format_type"]

    if actual_format not in ("wear_features", "wear_images"):
        return {
            "success": False,
            "format_detected": actual_format,
            "message": det["message"],
            "total_rows": det["row_count"],
            "imported_count": 0,
            "skipped_duplicates": 0,
            "rejected_count": det["row_count"],
            "rejected_rows": [{"row_number": 0, "sample_id": "N/A", "reason": det["message"]}],
            "class_distribution": {},
            "source_distribution": {}
        }

    # Load dataframe
    if hasattr(csv_input, "seek"):
        try:
            csv_input.seek(0)
        except Exception:
            pass

    if isinstance(csv_input, pd.DataFrame):
        df = csv_input.copy()
    elif isinstance(csv_input, (str, Path)):
        df = pd.read_csv(csv_input)
    else:
        df = pd.read_csv(csv_input)

    col_map = det["column_mapping"]
    label_col = col_map.get("label", "label")
    sample_id_col = col_map.get("sample_id")
    tyre_id_col = col_map.get("physical_tyre_id")
    pat_col = col_map.get("pattern_name")
    img_col = col_map.get("image_path")

    # Session handling
    sess = session or get_db_session()
    should_close = session is None

    pipeline = None
    if actual_format == "wear_images":
        pipeline = ImageProcessingPipeline(use_adaptive_canny=True)

    imported_records: List[WearDatasetRecord] = []
    rejected_rows: List[Dict[str, Any]] = []
    skipped_duplicates = 0
    total_rows = len(df)

    try:
        # Pre-fetch existing record hashes and image checksums to accelerate duplicate checks
        existing_hashes = set(r[0] for r in sess.query(WearDatasetRecord.record_hash).all())
        existing_sample_ids = set(r[0] for r in sess.query(WearDatasetRecord.sample_id).all())
        existing_checksums = set(
            r[0] for r in sess.query(WearDatasetRecord.image_checksum).filter(WearDatasetRecord.image_checksum.isnot(None)).all()
        )

        for idx, row in df.iterrows():
            row_no = int(idx) + 2  # 1-based line number in CSV (accounting for header)
            if progress_callback:
                progress_callback(int(idx) + 1, total_rows)

            # 1. Validate label
            raw_label = str(row.get(label_col, "")).strip()
            if not raw_label or raw_label.lower() not in ("good", "moderate", "worn"):
                rejected_rows.append({
                    "row_number": row_no,
                    "sample_id": str(row.get(sample_id_col or "id", f"row_{row_no}")),
                    "reason": f"Invalid wear class label '{raw_label}'. Must be 'Good', 'Moderate', or 'Worn'."
                })
                continue
            wear_class = raw_label.capitalize()

            # 2. Extract metadata
            sample_id = str(row.get(sample_id_col, "")).strip() if sample_id_col and pd.notnull(row.get(sample_id_col)) else ""
            tyre_id = str(row.get(tyre_id_col, "")).strip() if tyre_id_col and pd.notnull(row.get(tyre_id_col)) else ""
            pattern = str(row.get(pat_col, "")).strip() if pat_col and pd.notnull(row.get(pat_col)) else "Unknown Pattern"

            # 3. Format-specific processing
            if actual_format == "wear_images":
                raw_img = str(row.get(img_col, "")).strip()
                if not raw_img:
                    rejected_rows.append({
                        "row_number": row_no,
                        "sample_id": sample_id or f"row_{row_no}",
                        "reason": f"Missing image path in column '{img_col}'."
                    })
                    continue

                img_path = resolve_image_path(raw_img)
                if img_path is None:
                    rejected_rows.append({
                        "row_number": row_no,
                        "sample_id": sample_id or f"row_{row_no}",
                        "reason": f"Image file not found on disk: '{raw_img}'."
                    })
                    continue

                # Validate image file integrity
                try:
                    with Image.open(img_path) as test_img:
                        w, h = test_img.size
                        if w < 64 or h < 64:
                            rejected_rows.append({
                                "row_number": row_no,
                                "sample_id": sample_id or f"row_{row_no}",
                                "reason": f"Image dimensions too small ({w}x{h}). Minimum required: 64x64."
                            })
                            continue
                except Exception as e:
                    rejected_rows.append({
                        "row_number": row_no,
                        "sample_id": sample_id or f"row_{row_no}",
                        "reason": f"Corrupted or unreadable image file: {str(e)}"
                    })
                    continue

                # Compute image SHA-256 checksum for duplicate prevention
                img_checksum = calculate_file_checksum(img_path)
                if img_checksum in existing_checksums:
                    skipped_duplicates += 1
                    continue

                # Generate sample_id and tyre_id if missing
                if not sample_id:
                    sample_id = f"img_{img_path.stem}"
                if not tyre_id:
                    parts = img_path.stem.split("_")
                    tyre_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else img_path.stem

                # Run classical 10-stage DIP feature extraction
                pipe_res: PipelineResult = pipeline.process(str(img_path))
                if not pipe_res.success or pipe_res.feature_vector is None:
                    rejected_rows.append({
                        "row_number": row_no,
                        "sample_id": sample_id,
                        "reason": f"Feature extraction failed: {pipe_res.error_message or 'Pipeline error'}"
                    })
                    continue

                # Image storage management:
                # If image is outside BASE_DIR, copy into managed application storage
                # in data/raw/tyre_wear/imported/ to guarantee permanence.
                # If inside BASE_DIR, retain relative path to preserve existing records.
                if not img_path.is_relative_to(BASE_DIR):
                    managed_dir = BASE_DIR / "data" / "raw" / "tyre_wear" / "imported"
                    managed_dir.mkdir(parents=True, exist_ok=True)
                    managed_file = managed_dir / f"{img_checksum[:12]}_{img_path.name}"
                    if not managed_file.exists():
                        import shutil
                        shutil.copy2(img_path, managed_file)
                    rel_img_str = str(managed_file.relative_to(BASE_DIR)).replace("\\", "/")
                else:
                    rel_img_str = str(img_path.relative_to(BASE_DIR)).replace("\\", "/")

                vec = [float(v) for v in pipe_res.feature_vector]
                feats = {feat_name: vec[i] for i, feat_name in enumerate(FEATURE_NAMES)}
                rec_hash = compute_feature_vector_hash(vec, wear_class=wear_class)

                if rec_hash in existing_hashes or sample_id in existing_sample_ids:
                    skipped_duplicates += 1
                    continue

                rec = WearDatasetRecord(
                    sample_id=sample_id,
                    wear_class=wear_class,
                    image_path=rel_img_str,
                    image_checksum=img_checksum,
                    pattern_name=pattern,
                    physical_tyre_id=tyre_id or None,
                    source_type="image_csv",
                    dataset_name=str(row.get("dataset_name", "CSV Image Ingestion")).strip(),
                    features_json=json.dumps(feats),
                    feature_vector=json.dumps(vec),
                    record_hash=rec_hash
                )
                imported_records.append(rec)
                existing_hashes.add(rec_hash)
                existing_sample_ids.add(sample_id)
                existing_checksums.add(img_checksum)

            elif actual_format == "wear_features":
                is_valid, err_msg, vec = validate_wear_feature_values(row.to_dict())
                if not is_valid:
                    rejected_rows.append({
                        "row_number": row_no,
                        "sample_id": sample_id or f"row_{row_no}",
                        "reason": err_msg
                    })
                    continue

                if not sample_id:
                    sample_id = f"feat_{row_no}_{wear_class.lower()}"
                if not tyre_id:
                    # Group unassigned samples sharing the same pattern and dataset
                    # together rather than treating each sample as an independent physical tyre.
                    # Prevents intra-batch sample leakage across StratifiedGroupKFold splits.
                    pat_slug = pattern.lower().replace(" ", "_").replace("/", "_")
                    dset_slug = str(row.get("dataset_name", "unassigned")).lower().replace(" ", "_")
                    tyre_id = f"group_{dset_slug}_{pat_slug}"

                rec_hash = compute_feature_vector_hash(vec, wear_class=wear_class)
                if rec_hash in existing_hashes or sample_id in existing_sample_ids:
                    skipped_duplicates += 1
                    continue

                feats = {feat_name: vec[i] for i, feat_name in enumerate(FEATURE_NAMES)}
                rec = WearDatasetRecord(
                    sample_id=sample_id,
                    wear_class=wear_class,
                    image_path=str(row.get(img_col, "")).strip() or None if img_col else None,
                    image_checksum=None,
                    pattern_name=pattern,
                    physical_tyre_id=tyre_id or None,
                    source_type="features_csv",
                    dataset_name=str(row.get("dataset_name", "CSV Feature Ingestion")).strip(),
                    features_json=json.dumps(feats),
                    feature_vector=json.dumps(vec),
                    record_hash=rec_hash
                )
                imported_records.append(rec)
                existing_hashes.add(rec_hash)
                existing_sample_ids.add(sample_id)

        # Atomic database insertion
        if imported_records:
            sess.add_all(imported_records)
            sess.commit()

        # Compute post-import distributions
        class_dist: Dict[str, int] = {}
        source_dist: Dict[str, int] = {}
        for r in sess.query(WearDatasetRecord.wear_class).all():
            c = r[0].capitalize()
            class_dist[c] = class_dist.get(c, 0) + 1
        for r in sess.query(WearDatasetRecord.source_type).all():
            s = r[0]
            source_dist[s] = source_dist.get(s, 0) + 1

        total_db_count = sess.query(WearDatasetRecord).count()

        return {
            "success": True,
            "format_detected": actual_format,
            "message": f"Import complete: {len(imported_records)} records successfully added, {skipped_duplicates} duplicates skipped, {len(rejected_rows)} rejected.",
            "total_rows": total_rows,
            "imported_count": len(imported_records),
            "skipped_duplicates": skipped_duplicates,
            "rejected_count": len(rejected_rows),
            "rejected_rows": rejected_rows,
            "total_dataset_records": total_db_count,
            "class_distribution": class_dist,
            "source_distribution": source_dist
        }
    except Exception as e:
        sess.rollback()
        return {
            "success": False,
            "format_detected": actual_format,
            "message": f"Database transaction failed: {str(e)}. Transaction rolled back.",
            "total_rows": total_rows,
            "imported_count": 0,
            "skipped_duplicates": skipped_duplicates,
            "rejected_count": len(rejected_rows),
            "rejected_rows": rejected_rows,
            "total_dataset_records": sess.query(WearDatasetRecord).count() if not should_close else 0,
            "class_distribution": {},
            "source_distribution": {}
        }
    finally:
        if should_close:
            sess.close()


def get_wear_dataset_summary(session: Optional[Any] = None) -> Dict[str, Any]:
    """Retrieve comprehensive statistics and class distributions of the wear dataset."""
    sess = session or get_db_session()
    should_close = session is None
    try:
        total = sess.query(WearDatasetRecord).count()
        class_dist: Dict[str, int] = {"Good": 0, "Moderate": 0, "Worn": 0}
        for r in sess.query(WearDatasetRecord.wear_class).all():
            c = r[0].capitalize()
            class_dist[c] = class_dist.get(c, 0) + 1

        source_dist: Dict[str, int] = {}
        for r in sess.query(WearDatasetRecord.source_type).all():
            s = r[0]
            source_dist[s] = source_dist.get(s, 0) + 1

        pattern_dist: Dict[str, int] = {}
        for r in sess.query(WearDatasetRecord.pattern_name).all():
            p = r[0] or "Unknown"
            pattern_dist[p] = pattern_dist.get(p, 0) + 1

        unique_tyres = sess.query(WearDatasetRecord.physical_tyre_id).distinct().count()

        recent_records = [
            r.to_dict()
            for r in sess.query(WearDatasetRecord).order_by(WearDatasetRecord.id.desc()).limit(15).all()
        ]

        return {
            "total_records": total,
            "class_distribution": class_dist,
            "source_distribution": source_dist,
            "pattern_distribution": pattern_dist,
            "unique_physical_tyres": unique_tyres,
            "recent_records": recent_records
        }
    finally:
        if should_close:
            sess.close()


def export_rejected_rows_csv(rejected_rows: List[Dict[str, Any]]) -> str:
    """Generate a downloadable CSV report string of rejected import rows."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Row Number", "Sample Identifier", "Rejection Reason"])
    for r in rejected_rows:
        writer.writerow([r.get("row_number", "N/A"), r.get("sample_id", "N/A"), r.get("reason", "Validation failure")])
    return output.getvalue()


def generate_sample_csv_template(template_type: str) -> str:
    """Generate authentic, RFC 4180-compliant CSV template content for user download."""
    output = io.StringIO()
    writer = csv.writer(output)

    if template_type == "wear_images":
        writer.writerow(["image_path", "label", "physical_tyre_id", "pattern_name", "dataset_name"])
        writer.writerow(["data/raw/tyre_wear/good/tyre_g01_view1.jpg", "Good", "tyre_g01", "Michelin Primacy 4", "Fleet Inspection 2026"])
        writer.writerow(["data/raw/tyre_wear/moderate/tyre_m01_view1.jpg", "Moderate", "tyre_m01", "Continental PremiumContact 6", "Fleet Inspection 2026"])
        writer.writerow(["data/raw/tyre_wear/worn/tyre_w01_view1.jpg", "Worn", "tyre_w01", "Bridgestone Turanza T005", "Fleet Inspection 2026"])

    elif template_type == "wear_features":
        headers = ["sample_id", "label", "physical_tyre_id", "pattern_name"] + FEATURE_NAMES
        writer.writerow(headers)
        # Sample row with representative 31-D values
        sample_good = ["sample_good_01", "Good", "tyre_synth_01", "Michelin Primacy 4"] + [
            0.185, 0.092, 0.045, 88.5, 34.2, 0.42, 0.38, 0.82, 0.45, 0.78, 0.20,
            0.76, 0.68, 1.25, 0.71, 0.88, 0.64, 0.52, 2.85, 4.12, 5.80, 6.20, 11.4, 8.2, 12.1,
            0.55, 0.82, 0.35, 0.92, 24.5, 45.2
        ]
        sample_mod = ["sample_mod_01", "Moderate", "tyre_synth_02", "Continental PremiumContact 6"] + [
            0.142, 0.071, 0.038, 85.1, 32.1, 0.35, 0.32, 0.85, 0.51, 0.81, 0.26,
            0.74, 0.65, 1.22, 0.69, 0.86, 0.62, 0.50, 2.90, 4.25, 5.95, 6.40, 11.8, 8.5, 12.5,
            0.38, 0.58, 0.22, 0.65, 18.2, 32.1
        ]
        sample_worn = ["sample_worn_01", "Worn", "tyre_synth_03", "Goodyear EfficientGrip"] + [
            0.085, 0.038, 0.021, 82.0, 28.5, 0.22, 0.21, 0.91, 0.62, 0.87, 0.38,
            0.71, 0.60, 1.18, 0.66, 0.84, 0.59, 0.48, 3.10, 4.45, 6.20, 6.80, 12.5, 9.1, 13.2,
            0.18, 0.28, 0.08, 0.35, 11.5, 18.4
        ]
        writer.writerow(sample_good)
        writer.writerow(sample_mod)
        writer.writerow(sample_worn)

    elif template_type == "tyre_catalogue":
        writer.writerow(["manufacturer", "model", "pattern_name", "category", "construction", "description", "image_path", "pattern_type", "sizes"])
        writer.writerow([
            "Pirelli", "Cinturato P7", "Cinturato P7 Eco", "Touring Summer", "Radial",
            "High-performance environmentally friendly tyre.", "reference_patterns/pirelli_p7.jpg", "Asymmetric",
            "205/55 R16, 225/45 R17, 245/40 R18"
        ])

    return output.getvalue()


# Preserved reference catalogue importer for backwards compatibility
def validate_tyre_row(row: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate mandatory fields in CSV/dict row."""
    for f in REQUIRED_TYRE_FIELDS:
        val = row.get(f)
        if not val or not str(val).strip():
            return False, f"Missing required field: '{f}'"
    return True, "Valid"


def import_tyres_from_csv(csv_path: str) -> Dict[str, Any]:
    """
    Import and validate tyre catalogue records from a CSV file.
    Expected CSV columns:
    manufacturer,model,pattern_name,category,construction,description,image_path,pattern_type,sizes
    """
    path = Path(csv_path)
    if not path.exists():
        return {"success": False, "message": f"CSV file not found: {csv_path}", "imported_count": 0}

    session = SessionLocal()
    imported_count = 0
    errors = []

    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for line_no, row in enumerate(reader, start=2):
                is_valid, err = validate_tyre_row(row)
                if not is_valid:
                    errors.append(f"Line {line_no}: {err}")
                    continue

                # Check for existing duplicate
                existing = session.query(Tyre).filter(
                    Tyre.manufacturer == row["manufacturer"].strip(),
                    Tyre.model == row["model"].strip()
                ).first()

                if existing:
                    errors.append(f"Line {line_no}: {row['manufacturer']} {row['model']} already exists in database.")
                    continue

                tyre = Tyre(
                    manufacturer=row["manufacturer"].strip(),
                    model=row["model"].strip(),
                    pattern_name=row["pattern_name"].strip(),
                    category=row.get("category", "Touring").strip(),
                    construction=row.get("construction", "Radial").strip(),
                    description=row.get("description", "").strip()
                )
                session.add(tyre)
                session.flush()

                # Optional pattern
                img_path = row.get("image_path", "").strip()
                if img_path:
                    pattern = TreadPattern(
                        tyre_id=tyre.id,
                        image_path=img_path,
                        pattern_type=row.get("pattern_type", "Asymmetric").strip(),
                        symmetry=row.get("symmetry", "Asymmetric").strip(),
                        groove_count=int(row.get("groove_count", 4)),
                        description=row.get("pattern_description", "")
                    )
                    session.add(pattern)

                # Optional sizes (comma-separated, e.g. "205/55R16,225/45R17")
                sizes_raw = row.get("sizes", "").strip()
                if sizes_raw:
                    for s in sizes_raw.split(","):
                        s = s.strip()
                        try:
                            clean_s = s.replace(" ", "").upper()
                            parts = clean_s.split("/")
                            width = int(parts[0])
                            rem = parts[1].split("R")
                            aspect = int(rem[0])
                            rim = int(rem[1][:2])
                            ts = TyreSize(tyre_id=tyre.id, width=width, aspect_ratio=aspect, rim_diameter=rim)
                            session.add(ts)
                        except Exception:
                            continue

                imported_count += 1

        session.commit()
        return {
            "success": True,
            "imported_count": imported_count,
            "errors": errors,
            "message": f"Successfully imported {imported_count} tyre catalogue records."
        }
    except Exception as e:
        session.rollback()
        return {"success": False, "message": f"Import error: {str(e)}", "imported_count": 0}
    finally:
        session.close()
