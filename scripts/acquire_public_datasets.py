"""
TreadVision Public Dataset Acquisition and Verification Script.

Downloads and verifies the three official Mendeley Data tyre datasets:
1. TyreNet (Mendeley DOI: 10.17632/32b5vfj6tc.1)
2. Annotated Tyre Image Dataset (Mendeley DOI: 10.17632/dfzbm2ktss.1)
3. Digital Images of Defective and Good Condition Tyres (Mendeley DOI: 10.17632/bn7ch8tvyp.1)

Author: Purushotham Mahesh
Date: November 2026
"""
import sys
import os
import time
import hashlib
import urllib.request
import zipfile
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

DATASETS_METADATA = {
    "annotated_tyre_dataset": {
        "name": "Annotated Tyre Image Dataset",
        "dataset_id": "dfzbm2ktss",
        "version": "1",
        "official_page": "https://data.mendeley.com/datasets/dfzbm2ktss/1",
        "doi": "10.17632/dfzbm2ktss.1",
        "download_url": "https://data.mendeley.com/public-api/zip/dfzbm2ktss/download/1",
        "archive_filename": "annotated_tyre_dfzbm2ktss_v1.zip",
        "expected_sha256": "00f25acbf7a6d13980a5ef182520f5016ecf85b32d95495308c11f2507d795d9",
        "expected_size": 788408373,
        "target_dir": Path("data/raw/tyre_wear_public/annotated_tyre_dataset"),
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)"
    },
    "tyrenet": {
        "name": "TyreNet",
        "dataset_id": "32b5vfj6tc",
        "version": "1",
        "official_page": "https://data.mendeley.com/datasets/32b5vfj6tc/1",
        "doi": "10.17632/32b5vfj6tc.1",
        "download_url": "https://data.mendeley.com/public-api/zip/32b5vfj6tc/download/1",
        "archive_filename": "tyrenet_32b5vfj6tc_v1.zip",
        "expected_sha256": "3c5c6e8a73a9831def2eb02017ee33e3efcf70d51a9f43fbcf265590eb49c184",
        "expected_size": 1896926492,
        "target_dir": Path("data/raw/tyre_wear_public/tyrenet"),
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)"
    },
    "defective_good_tyres": {
        "name": "Digital Images of Defective and Good Condition Tyres",
        "dataset_id": "bn7ch8tvyp",
        "version": "1",
        "official_page": "https://data.mendeley.com/datasets/bn7ch8tvyp/1",
        "doi": "10.17632/bn7ch8tvyp.1",
        "download_url": "https://data.mendeley.com/public-api/zip/bn7ch8tvyp/download/1",
        "archive_filename": "defective_good_tyres_bn7ch8tvyp_v1.zip",
        "expected_sha256": "897278a26d4df27889c87011337219ab46c862833b2b25815a3f3f87682c05d7",
        "expected_size": 2859136943,
        "target_dir": Path("data/raw/tyre_wear_public/defective_good_tyres"),
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)"
    }
}

ARCHIVES_DIR = Path("data/raw/tyre_wear_public/archives")


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_s3_url(mendeley_url: str) -> str:
    """Resolve Mendeley public API redirect to direct AWS S3 presigned URL."""
    opener = urllib.request.build_opener(NoRedirectHandler)
    req = urllib.request.Request(mendeley_url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    })
    try:
        resp = opener.open(req)
        return mendeley_url
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307):
            loc = e.headers.get("Location")
            if loc:
                return loc
        raise


class UrlManager:
    """Thread-safe URL manager that refreshes S3 presigned URLs before expiry."""
    def __init__(self, mendeley_url: str):
        self.mendeley_url = mendeley_url
        self._s3_url = None
        self._fetched_at = 0.0
        self._lock = threading.Lock()

    def get_url(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.time()
            if force_refresh or self._s3_url is None or (now - self._fetched_at > 200):
                new_url = resolve_s3_url(self.mendeley_url)
                self._s3_url = new_url
                self._fetched_at = now
            return self._s3_url


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file efficiently using 1MB chunks."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    mendeley_url: str,
    dest_path: Path,
    expected_size: Optional[int] = None,
    num_workers: int = 8,
    chunk_size: int = 8 * 1024 * 1024
) -> bool:
    """Download a file with multi-threaded chunking, resume support, and progress tracking."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    prog_file = dest_path.with_suffix(dest_path.suffix + ".prog")
    
    if expected_size is None:
        raise ValueError("expected_size must be provided for chunked download")

    # If partial file exists without a prog file, seed prog file with valid contiguous chunks
    if part_path.exists() and not prog_file.exists():
        existing_len = part_path.stat().st_size
        full_chunks = existing_len // chunk_size
        if full_chunks > 0:
            print(f"Seeding progress file with {full_chunks} existing consecutive chunks ({full_chunks * chunk_size / (1024*1024):.1f} MB)...")
            with open(prog_file, "w") as pf:
                for i in range(full_chunks):
                    pf.write(f"{i}\n")

    # Pre-allocate or resize part file to exact expected size
    if not part_path.exists():
        with open(part_path, "wb") as f:
            f.truncate(expected_size)
    elif part_path.stat().st_size != expected_size:
        with open(part_path, "a+b") as f:
            f.truncate(expected_size)
            
    completed_chunks = set()
    if prog_file.exists():
        try:
            with open(prog_file, "r") as f:
                completed_chunks = set(int(line.strip()) for line in f if line.strip().isdigit())
        except Exception:
            completed_chunks = set()
            
    num_chunks = (expected_size + chunk_size - 1) // chunk_size
    missing_chunks = [i for i in range(num_chunks) if i not in completed_chunks]
    
    print(f"Chunks: {len(completed_chunks)} already completed, {len(missing_chunks)} remaining of {num_chunks}")
    if not missing_chunks:
        if dest_path.exists():
            dest_path.unlink()
        part_path.rename(dest_path)
        if prog_file.exists():
            prog_file.unlink()
        print(f"All chunks complete: {dest_path.name}")
        return True
        
    s3_url = resolve_s3_url(mendeley_url)
    print(f"Connecting to S3: {dest_path.name} (Total: {expected_size / (1024*1024):.1f} MB, {num_workers} workers)")
    
    start_time = time.time()
    last_log = start_time
    downloaded_this_session = 0
    total_downloaded = len(completed_chunks) * chunk_size
    
    def fetch_chunk(chunk_idx):
        start = chunk_idx * chunk_size
        end = min(expected_size - 1, start + chunk_size - 1)
        req = urllib.request.Request(s3_url, headers={
            "User-Agent": "Mozilla/5.0",
            "Range": f"bytes={start}-{end}"
        })
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                    if len(data) != (end - start + 1):
                        raise IOError(f"Incomplete chunk {chunk_idx}: got {len(data)}, expected {end - start + 1}")
                    with open(part_path, "r+b") as out_f:
                        out_f.seek(start)
                        out_f.write(data)
                    return chunk_idx, len(data)
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(1.0 + attempt)
                
    with open(prog_file, "a") as pf:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(fetch_chunk, c): c for c in missing_chunks}
            for fut in as_completed(futures):
                c_idx, c_len = fut.result()
                pf.write(f"{c_idx}\n")
                pf.flush()
                downloaded_this_session += c_len
                total_downloaded += c_len
                
                now = time.time()
                if now - last_log >= 5.0:
                    speed = downloaded_this_session / (now - start_time) / (1024 * 1024)
                    pct = (total_downloaded / expected_size) * 100
                    print(f"  {total_downloaded / (1024*1024):.1f} MB / {expected_size / (1024*1024):.1f} MB ({pct:.1f}%) @ {speed:.2f} MB/s", flush=True)
                    last_log = now
                    
    if dest_path.exists():
        dest_path.unlink()
    part_path.rename(dest_path)
    if prog_file.exists():
        prog_file.unlink()
    print(f"Download complete: {dest_path.name} ({dest_path.stat().st_size:,} bytes)", flush=True)
    return True


def verify_archive(archive_path: Path, expected_sha256: str) -> bool:
    """Verify SHA-256 hash of downloaded archive against expected hash."""
    print(f"Verifying SHA-256 for {archive_path.name}...")
    actual_sha = compute_sha256(archive_path)
    print(f"  Expected: {expected_sha256}")
    print(f"  Actual:   {actual_sha}")
    if actual_sha.lower() == expected_sha256.lower():
        print("  SHA-256 Checksum: VERIFIED MATCH")
        return True
    else:
        print("  SHA-256 Checksum: MISMATCH / CORRUPTED")
        return False


def extract_archive(archive_path: Path, dest_dir: Path) -> bool:
    """Extract zip archive into destination directory, and unpack any nested archives."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive_path.name} to {dest_dir}...")
    
    # 1. Primary extraction of the main zip
    try:
        with zipfile.ZipFile(archive_path, 'r') as z:
            z.extractall(dest_dir)
        print(f"Primary zip extraction successful.")
    except Exception as e:
        print(f"Zip extraction failed: {e}. Attempting tar.exe extraction...")
        cmd = ["tar", "-xf", str(archive_path), "-C", str(dest_dir)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"tar.exe extraction failed: {res.stderr}")
            return False
            
    # 2. Check for nested archives inside dest_dir
    nested_zips = [p for p in dest_dir.rglob("*.zip") if p != archive_path]
    for nz in nested_zips:
        print(f"Unpacking nested zip: {nz.name}...")
        nested_dest = nz.parent / nz.stem
        nested_dest.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(nz, 'r') as z:
                z.extractall(nested_dest)
        except Exception:
            subprocess.run(["tar", "-xf", str(nz), "-C", str(nested_dest)])
                
    nested_rars = list(dest_dir.rglob("*.rar"))
    for nr in nested_rars:
        print(f"Unpacking nested rar: {nr.name}...")
        nested_dest = nr.parent / nr.stem
        nested_dest.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(["tar", "-xf", str(nr), "-C", str(nested_dest)], capture_output=True, text=True)
        if res.returncode == 0:
            print(f"Extracted {nr.name} using bsdtar.")
        else:
            print(f"bsdtar returned code {res.returncode}: {res.stderr}")
            
    return True


if __name__ == "__main__":
    target_key = sys.argv[1] if len(sys.argv) > 1 else None
    
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    
    keys_to_process = [target_key] if target_key else list(DATASETS_METADATA.keys())
    
    for k in keys_to_process:
        if k not in DATASETS_METADATA:
            print(f"Unknown dataset key: {k}")
            continue
            
        info = DATASETS_METADATA[k]
        print(f"\n{'='*70}\nProcessing {info['name']} ({k})\n{'='*70}")
        
        archive_path = ARCHIVES_DIR / info["archive_filename"]
        
        # Clean up any bad small archive file if present
        if archive_path.exists() and archive_path.stat().st_size < 100 * 1024:
            archive_path.unlink()
            
        if archive_path.exists() and archive_path.stat().st_size == info["expected_size"]:
            print(f"Archive already exists ({archive_path.stat().st_size:,} bytes). Verifying checksum...")
            if not verify_archive(archive_path, info["expected_sha256"]):
                print("Existing archive corrupted. Re-downloading...")
                download_file(info["download_url"], archive_path, info["expected_size"])
        else:
            download_file(info["download_url"], archive_path, info["expected_size"])
            verify_archive(archive_path, info["expected_sha256"])
            
        extract_archive(archive_path, info["target_dir"])
