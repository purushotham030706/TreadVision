"""
TreadVision Public Dataset Inspection and Audit Utility.

Performs:
1. Recursive image discovery & format detection.
2. Image integrity verification (unreadable/corrupt check).
3. Duplicate identification via SHA-256 and perceptual average hash.
4. Dimensional and aspect ratio profiling.
5. Contact sheet generation for visual inspection.
6. TreadVision pipeline compatibility testing (31-D feature extraction & validation).
7. Manifest generation (public_dataset_manifest.csv).
"""
import os
import sys
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict, Counter
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Import TreadVision feature extraction pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.image_processing.pipeline import ImageProcessingPipeline

CONTACT_SHEETS_DIR = Path("data/metadata/contact_sheets")
CONTACT_SHEETS_DIR.mkdir(parents=True, exist_ok=True)


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compute_ahash(img: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit average hash of an image for near-duplicate detection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    resized = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    avg = resized.mean()
    diff = resized > avg
    # Convert bool array to 64-bit integer
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])


def create_contact_sheet(
    image_paths: List[Path],
    title: str,
    output_path: Path,
    cols: int = 6,
    rows: int = 4,
    thumb_size: Tuple[int, int] = (160, 160)
):
    """Generate a clean contact sheet grid with labels and borders."""
    count = min(len(image_paths), cols * rows)
    if count == 0:
        return
        
    grid_w = cols * thumb_size[0]
    grid_h = rows * thumb_size[1] + 40  # 40px for header
    sheet = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    sheet[:] = (26, 27, 33)  # Dark background #1A1B21
    
    # Header title
    cv2.putText(sheet, title.upper(), (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (242, 242, 244), 2)
    
    for idx in range(count):
        p = image_paths[idx]
        r = idx // cols
        c = idx % cols
        x = c * thumb_size[0]
        y = r * thumb_size[1] + 40
        
        try:
            img = cv2.imread(str(p))
            if img is not None:
                thumb = cv2.resize(img, thumb_size, interpolation=cv2.INTER_AREA)
                sheet[y:y+thumb_size[1], x:x+thumb_size[0]] = thumb
                # Border
                cv2.rectangle(sheet, (x, y), (x+thumb_size[0]-1, y+thumb_size[1]-1), (65, 67, 78), 1)
                # Label overlay
                label_text = p.parent.name[:14]
                cv2.rectangle(sheet, (x, y+thumb_size[1]-20), (x+thumb_size[0], y+thumb_size[1]), (26, 27, 33), -1)
                cv2.putText(sheet, label_text, (x+4, y+thumb_size[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (216, 18, 91), 1)
        except Exception:
            pass
            
    cv2.imwrite(str(output_path), sheet)
    print(f"Contact sheet saved: {output_path}")


def audit_single_dataset(dataset_dir: Path, dataset_name: str) -> Dict[str, Any]:
    """Audit all images in a dataset directory."""
    print(f"\n{'='*70}\nAuditing Dataset: {dataset_name} at {dataset_dir}\n{'='*70}")
    
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    all_files = [p for p in dataset_dir.rglob("*") if p.is_file()]
    image_files = [p for p in all_files if p.suffix.lower() in extensions]
    other_files = [p for p in all_files if p.suffix.lower() not in extensions]
    
    print(f"Total files: {len(all_files)}")
    print(f"Image files: {len(image_files)}")
    print(f"Non-image metadata/other files: {len(other_files)}")
    for of in other_files[:10]:
        print(f"  Non-image: {of.relative_to(dataset_dir)}")
        
    records = []
    sha_map = defaultdict(list)
    ahash_map = defaultdict(list)
    format_counter = Counter()
    label_counter = Counter()
    corrupt_files = []
    
    widths = []
    heights = []
    aspect_ratios = []
    
    # TreadVision Pipeline test sample (up to 30 images)
    pipeline = ImageProcessingPipeline(target_size=(512, 512), use_adaptive_canny=True)
    pipeline_passes = 0
    pipeline_failures = []
    
    for idx, img_path in enumerate(image_files):
        rel_path = img_path.relative_to(dataset_dir)
        fmt = img_path.suffix.lower().lstrip(".")
        format_counter[fmt] += 1
        
        # Determine label from immediate parent directory or name
        # Exclude technical folder names like 'train', 'test', 'val' if higher level has class
        parts = rel_path.parts
        label = "Unknown"
        for part in reversed(parts[:-1]):
            clean_part = part.strip()
            if clean_part.lower() not in {"train", "test", "val", "validation", "images", "dataset", "data"}:
                label = clean_part
                break
        if label == "Unknown" and len(parts) > 1:
            label = parts[0]
            
        label_counter[label] += 1
        
        # Read image
        try:
            cv_img = cv2.imread(str(img_path))
            if cv_img is None:
                corrupt_files.append((str(rel_path), "cv2.imread returned None"))
                continue
            h, w = cv_img.shape[:2]
            widths.append(w)
            heights.append(h)
            aspect_ratios.append(round(w / h, 3))
        except Exception as e:
            corrupt_files.append((str(rel_path), str(e)))
            continue
            
        # SHA-256
        sha = compute_sha256(img_path)
        sha_map[sha].append(str(rel_path))
        
        # aHash for visual duplicates
        try:
            ah = compute_ahash(cv_img)
            ahash_map[ah].append(str(rel_path))
        except Exception:
            ah = None
            
        # Test pipeline on a representative sample (up to 30 images)
        if idx < 30:
            try:
                pipe_res = pipeline.process(str(img_path))
                if pipe_res.success and pipe_res.feature_vector is not None and len(pipe_res.feature_vector) == 31 and np.all(np.isfinite(pipe_res.feature_vector)):
                    pipeline_passes += 1
                else:
                    pipeline_failures.append((str(rel_path), pipe_res.error_message or "Invalid feature vector"))
            except Exception as pe:
                pipeline_failures.append((str(rel_path), str(pe)))
                
        proj_rel_path = img_path.relative_to(Path(".")).as_posix()
        hierarchy_str = "/".join(parts[:-1]) if len(parts) > 1 else label
        records.append({
            "image_id": f"{dataset_name.lower().replace(' ', '_')}_{idx+1:05d}",
            "relative_image_path": proj_rel_path,
            "dataset_name": dataset_name,
            "original_label": label,
            "source_type": "Real Photograph (Public Dataset)",
            "manufacturer": "",
            "tyre_model": "",
            "physical_tyre_id": "",
            "tread_pattern_id": "",
            "image_width": w,
            "image_height": h,
            "file_format": fmt.upper(),
            "sha256": sha,
            "capture_environment": "Workshop / Service Bay / Studio / Handheld Mobile",
            "annotation_notes": f"Folder classification: {label}; Hierarchy: {hierarchy_str}"
        })
        
    exact_duplicates = {k: v for k, v in sha_map.items() if len(v) > 1}
    visual_duplicates = {k: v for k, v in ahash_map.items() if len(v) > 1}
    
    print(f"Format distribution: {dict(format_counter)}")
    print(f"Label distribution: {dict(label_counter)}")
    print(f"Corrupt/unreadable images: {len(corrupt_files)}")
    print(f"Exact duplicate hashes: {len(exact_duplicates)} (affecting {sum(len(v) for v in exact_duplicates.values())} files)")
    print(f"Potential visual duplicate clusters: {len(visual_duplicates)} (affecting {sum(len(v) for v in visual_duplicates.values())} files)")
    if widths:
        print(f"Dimension range: {min(widths)}x{min(heights)} to {max(widths)}x{max(heights)}")
        print(f"Median dimensions: {int(np.median(widths))}x{int(np.median(heights))}")
        print(f"Aspect ratio range: {min(aspect_ratios):.2f} to {max(aspect_ratios):.2f} (median: {np.median(aspect_ratios):.2f})")
    print(f"Pipeline sample test: {pipeline_passes} / {min(30, len(records))} passed 31-D feature extraction")
    if pipeline_failures:
        print(f"  Failures: {pipeline_failures[:3]}")
        
    # Generate Contact Sheets
    # One for each top label
    for lbl in list(label_counter.keys())[:3]:
        lbl_imgs = [p for p in image_files if lbl.lower() in str(p).lower()]
        sheet_path = CONTACT_SHEETS_DIR / f"{dataset_name.lower().replace(' ', '_')}_{lbl.lower().replace(' ', '_')}_contact_sheet.jpg"
        create_contact_sheet(lbl_imgs, f"{dataset_name} - Class: {lbl}", sheet_path)
        
    return {
        "dataset_name": dataset_name,
        "total_images": len(image_files),
        "valid_images": len(records),
        "corrupt_files": corrupt_files,
        "format_counter": dict(format_counter),
        "label_counter": dict(label_counter),
        "exact_duplicates": exact_duplicates,
        "visual_duplicates": visual_duplicates,
        "widths": widths,
        "heights": heights,
        "aspect_ratios": aspect_ratios,
        "pipeline_passes": pipeline_passes,
        "pipeline_sample_size": min(30, len(records)),
        "pipeline_failures": pipeline_failures,
        "records": records
    }


def main():
    datasets = [
        ("Annotated Tyre Image Dataset", Path("data/raw/tyre_wear_public/annotated_tyre_dataset")),
        ("TyreNet", Path("data/raw/tyre_wear_public/tyrenet")),
        ("Digital Images of Defective and Good Condition Tyres", Path("data/raw/tyre_wear_public/defective_good_tyres"))
    ]
    
    all_records = []
    audit_results = {}
    
    for name, path in datasets:
        if path.exists() and any(path.rglob("*")):
            res = audit_single_dataset(path, name)
            all_records.extend(res["records"])
            # Remove raw records from summary dict for cleaner json
            summary = {k: v for k, v in res.items() if k != "records"}
            audit_results[name] = summary
        else:
            print(f"Skipping {name}: directory does not exist or is empty ({path})")
            
    # Write manifest CSV
    manifest_cols = [
        "image_id",
        "relative_image_path",
        "dataset_name",
        "original_label",
        "source_type",
        "manufacturer",
        "tyre_model",
        "physical_tyre_id",
        "tread_pattern_id",
        "image_width",
        "image_height",
        "file_format",
        "sha256",
        "capture_environment",
        "annotation_notes"
    ]
    
    manifest_path = Path("data/metadata/public_dataset_manifest.csv")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    
    if all_records:
        df = pd.DataFrame(all_records)
        for col in manifest_cols:
            if col not in df.columns:
                df[col] = ""
        df = df[manifest_cols]
        df.to_csv(manifest_path, index=False)
        print(f"\nManifest successfully written: {manifest_path} ({len(df)} entries)")
    else:
        df = pd.DataFrame(columns=manifest_cols)
        df.to_csv(manifest_path, index=False)
        print(f"\nEmpty manifest written: {manifest_path}")
        
    summary_path = Path("data/metadata/audit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2, default=str)
    print(f"Audit summary written: {summary_path}")


if __name__ == "__main__":
    main()
