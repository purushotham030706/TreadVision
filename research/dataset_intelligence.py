"""
TreadVision: AI/ML Research & Experimentation Module
Phase 1: Dataset Intelligence and Statistical Analysis Engine

Provides reproducible analytical capabilities for:
1. Multi-dataset loading, scanning, and manifest integration.
2. Parallel 31-D feature extraction with failure diagnostic capture and caching.
3. Rigorous synthetic vs real distribution comparison (KS-test, Mann-Whitney U, Cohen's d, Cliff's delta).
4. Continuous mileage proxy correlation and regression analysis.
5. Independent binary defect dataset evaluation.
"""
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import os
import json
import time
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import scipy.stats as stats

from app.config import WEAR_DATA_DIR, WEAR_CLASSES
from app.image_processing.pipeline import ImageProcessingPipeline, PipelineResult
from app.image_processing.feature_fusion import FEATURE_NAMES

DATA_DIR = Path("data")
FEATURES_DIR = DATA_DIR / "features"
METADATA_DIR = DATA_DIR / "metadata"
PUBLIC_MANIFEST_PATH = METADATA_DIR / "public_dataset_manifest.csv"
AUDIT_SUMMARY_PATH = METADATA_DIR / "audit_summary.json"


def scan_synthetic_dataset(data_dir: Path = WEAR_DATA_DIR) -> List[Dict[str, Any]]:
    """Scan the controlled synthetic 3-class dataset records."""
    records = []
    for wear_class in WEAR_CLASSES:
        class_folder = data_dir / wear_class
        if not class_folder.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            for file_path in sorted(class_folder.glob(ext)):
                filename = file_path.stem
                parts = filename.split("_")
                tyre_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else filename
                records.append({
                    "image_id": f"synth_{file_path.stem}",
                    "dataset_name": "Synthetic Dataset",
                    "relative_image_path": str(Path(file_path).resolve().relative_to(Path.cwd().resolve())).replace("\\", "/"),
                    "file_path": str(file_path),
                    "original_label": wear_class,
                    "physical_tyre_id": tyre_id,
                    "source_type": "Synthetic Render (Controlled Ground Truth)"
                })
    return records


def load_public_dataset_records(manifest_path: Path = PUBLIC_MANIFEST_PATH) -> List[Dict[str, Any]]:
    """Load public dataset records from the verified manifest."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Public manifest not found at: {manifest_path}")
    
    df = pd.read_csv(manifest_path)
    records = []
    for _, row in df.iterrows():
        rel_p = str(row["relative_image_path"])
        full_p = Path(rel_p)
        records.append({
            "image_id": str(row["image_id"]),
            "dataset_name": str(row["dataset_name"]),
            "relative_image_path": rel_p,
            "file_path": str(full_p),
            "original_label": str(row["original_label"]),
            "physical_tyre_id": str(row.get("physical_tyre_id", "")),
            "source_type": str(row.get("source_type", "Real Photograph (Public Dataset)")),
            "image_width": int(row["image_width"]) if pd.notnull(row.get("image_width")) else None,
            "image_height": int(row["image_height"]) if pd.notnull(row.get("image_height")) else None
        })
    return records


def extract_features_single(
    record: Dict[str, Any],
    pipeline: ImageProcessingPipeline
) -> Dict[str, Any]:
    """Process a single image through the production pipeline and return row dict."""
    file_path = record["file_path"]
    row = {
        "image_id": record["image_id"],
        "dataset_name": record["dataset_name"],
        "relative_image_path": record["relative_image_path"],
        "original_label": record["original_label"],
        "physical_tyre_id": record.get("physical_tyre_id", ""),
        "source_type": record.get("source_type", ""),
        "success": False,
        "error_reason": "",
        "execution_time_ms": 0.0
    }
    
    try:
        t0 = time.perf_counter()
        res: PipelineResult = pipeline.process(file_path)
        elapsed = (time.perf_counter() - t0) * 1000.0
        row["execution_time_ms"] = round(elapsed, 2)
        
        if res.success and res.feature_vector is not None and len(res.feature_vector) == len(FEATURE_NAMES):
            # Check for non-finite values (NaN / Inf)
            if np.all(np.isfinite(res.feature_vector)):
                row["success"] = True
                for idx, feat_name in enumerate(FEATURE_NAMES):
                    row[feat_name] = float(res.feature_vector[idx])
            else:
                row["error_reason"] = "Non-finite values (NaN/Inf) detected in feature vector"
        else:
            row["error_reason"] = res.error_message or "Pipeline returned null or incomplete feature vector"
    except Exception as e:
        row["error_reason"] = f"Unhandled exception: {str(e)}"
        
    if not row["success"]:
        for feat_name in FEATURE_NAMES:
            row[feat_name] = np.nan
            
    return row


def extract_dataset_features(
    records: List[Dict[str, Any]],
    dataset_name: str,
    pipeline: Optional[ImageProcessingPipeline] = None,
    max_workers: int = 8,
    cache_path: Optional[Path] = None,
    force_recompute: bool = False
) -> pd.DataFrame:
    """
    Extract 31-D feature vectors across a list of image records with caching.
    """
    if cache_path and cache_path.exists() and not force_recompute:
        print(f"Loading cached features for '{dataset_name}' from: {cache_path}")
        df = pd.read_csv(cache_path)
        return df

    pipeline = pipeline or ImageProcessingPipeline(use_adaptive_canny=True)
    print(f"Extracting 31-D features for '{dataset_name}' ({len(records)} images, {max_workers} threads)...")
    
    results = []
    t_start = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(extract_features_single, rec, pipeline): rec for rec in records}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            
    df = pd.DataFrame(results)
    # Ensure ordered columns
    meta_cols = [
        "image_id", "dataset_name", "relative_image_path", "original_label",
        "physical_tyre_id", "source_type", "success", "error_reason", "execution_time_ms"
    ]
    cols = meta_cols + FEATURE_NAMES
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[cols]
    
    success_count = int(df["success"].sum())
    fail_count = len(df) - success_count
    elapsed_total = time.time() - t_start
    print(f"Extraction complete for '{dataset_name}': {success_count}/{len(df)} successful ({fail_count} failed) in {elapsed_total:.1f}s ({len(df)/elapsed_total:.1f} img/s)")
    
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        print(f"Cached features saved to: {cache_path}")
        
    return df


def compute_cohens_d(x1: np.ndarray, x2: np.ndarray) -> float:
    """Calculate Cohen's d effect size between two independent distributions."""
    n1, n2 = len(x1), len(x2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1 = np.var(x1, ddof=1)
    var2 = np.var(x2, ddof=1)
    pooled_se = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_se == 0.0 or math.isnan(pooled_se):
        return 0.0
    return float((np.mean(x1) - np.mean(x2)) / pooled_se)


def compute_cliffs_delta(x1: np.ndarray, x2: np.ndarray) -> float:
    """Calculate Cliff's delta non-parametric effect size."""
    n1, n2 = len(x1), len(x2)
    if n1 == 0 or n2 == 0:
        return 0.0
    # Use mannwhitneyu relation: U = count(x1 > x2) + 0.5 * count(x1 == x2)
    # Cliff's delta d = 2 * U / (n1 * n2) - 1
    u_stat, _ = stats.mannwhitneyu(x1, x2, alternative='two-sided')
    return float((2.0 * u_stat / (n1 * n2)) - 1.0)


def compute_outlier_rate(arr: np.ndarray) -> float:
    """Calculate percentage of outliers based on Tukey's IQR rule."""
    if len(arr) < 4:
        return 0.0
    q25, q75 = np.percentile(arr, [25, 75])
    iqr = q75 - q25
    if iqr == 0.0:
        return 0.0
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    outliers = np.sum((arr < lower) | (arr > upper))
    return float(outliers / len(arr) * 100.0)


def compare_feature_distributions(
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Perform rigorous parametric and non-parametric comparison between
    synthetic and real-world feature distributions.
    """
    synth_valid = synthetic_df[synthetic_df["success"] == True]
    real_valid = real_df[real_df["success"] == True]
    
    comparisons = []
    
    for feat in FEATURE_NAMES:
        s_vals = synth_valid[feat].dropna().values
        r_vals = real_valid[feat].dropna().values
        
        if len(s_vals) == 0 or len(r_vals) == 0:
            continue
            
        s_mean = float(np.mean(s_vals))
        s_std = float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0
        s_med = float(np.median(s_vals))
        s_iqr = float(np.percentile(s_vals, 75) - np.percentile(s_vals, 25))
        s_min = float(np.min(s_vals))
        s_max = float(np.max(s_vals))
        s_outlier_pct = compute_outlier_rate(s_vals)
        
        r_mean = float(np.mean(r_vals))
        r_std = float(np.std(r_vals, ddof=1)) if len(r_vals) > 1 else 0.0
        r_med = float(np.median(r_vals))
        r_iqr = float(np.percentile(r_vals, 75) - np.percentile(r_vals, 25))
        r_min = float(np.min(r_vals))
        r_max = float(np.max(r_vals))
        r_outlier_pct = compute_outlier_rate(r_vals)
        
        # Two-sample Kolmogorov-Smirnov test (distribution shape)
        ks_stat, ks_p = stats.ks_2samp(s_vals, r_vals)
        
        # Mann-Whitney U test (stochastic dominance / median shifts)
        mwu_stat, mwu_p = stats.mannwhitneyu(s_vals, r_vals, alternative='two-sided')
        
        # Welch's t-test (unequal variances)
        ttest_stat, ttest_p = stats.ttest_ind(s_vals, r_vals, equal_var=False)
        
        # Effect sizes
        cohen_d = compute_cohens_d(s_vals, r_vals)
        cliff_d = compute_cliffs_delta(s_vals, r_vals)
        
        # Effect magnitude classification
        abs_d = abs(cohen_d)
        if abs_d < 0.2:
            effect_class = "Negligible"
        elif abs_d < 0.5:
            effect_class = "Small"
        elif abs_d < 0.8:
            effect_class = "Medium"
        else:
            effect_class = "Large"
            
        comparisons.append({
            "feature_name": feat,
            "synthetic_mean": s_mean,
            "synthetic_std": s_std,
            "synthetic_median": s_med,
            "synthetic_iqr": s_iqr,
            "synthetic_min": s_min,
            "synthetic_max": s_max,
            "synthetic_outlier_pct": s_outlier_pct,
            "real_mean": r_mean,
            "real_std": r_std,
            "real_median": r_med,
            "real_iqr": r_iqr,
            "real_min": r_min,
            "real_max": r_max,
            "real_outlier_pct": r_outlier_pct,
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "mwu_pvalue": float(mwu_p),
            "welch_t_pvalue": float(ttest_p),
            "cohens_d": cohen_d,
            "cliffs_delta": cliff_d,
            "effect_size_magnitude": effect_class
        })
        
    return pd.DataFrame(comparisons)


def analyze_mileage_correlations(annotated_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Exploratory correlation and regression analysis on the continuous
    odometer mileage proxy from the Annotated Tyre Image Dataset.
    """
    valid_df = annotated_df[annotated_df["success"] == True].copy()
    
    # Parse mileage integer from original_label (e.g. '10500 KM' -> 10500)
    mileage_list = []
    for lbl in valid_df["original_label"]:
        m = re.search(r"(\d+)\s*km", str(lbl), re.IGNORECASE)
        mileage_list.append(int(m.group(1)) if m else np.nan)
        
    valid_df["mileage_km"] = mileage_list
    mileage_df = valid_df.dropna(subset=["mileage_km"])
    
    mileage_vals = mileage_df["mileage_km"].values
    
    mileage_stats = {
        "count": len(mileage_df),
        "min_km": int(np.min(mileage_vals)),
        "max_km": int(np.max(mileage_vals)),
        "median_km": float(np.median(mileage_vals)),
        "mean_km": float(np.mean(mileage_vals)),
        "std_km": float(np.std(mileage_vals, ddof=1)),
        "unique_mileage_brackets": int(len(np.unique(mileage_vals)))
    }
    
    results = []
    for feat in FEATURE_NAMES:
        f_vals = mileage_df[feat].values
        if len(f_vals) < 5 or np.all(f_vals == f_vals[0]):
            continue
            
        pearson_r, pearson_p = stats.pearsonr(mileage_vals, f_vals)
        spearman_rho, spearman_p = stats.spearmanr(mileage_vals, f_vals)
        reg = stats.linregress(mileage_vals, f_vals)
        
        results.append({
            "feature_name": feat,
            "pearson_r": float(pearson_r),
            "pearson_pvalue": float(pearson_p),
            "spearman_rho": float(spearman_rho),
            "spearman_pvalue": float(spearman_p),
            "r_squared": float(reg.rvalue ** 2),
            "slope": float(reg.slope),
            "intercept": float(reg.intercept),
            "std_err": float(reg.stderr)
        })
        
    results_df = pd.DataFrame(results).sort_values(by="r_squared", ascending=False)
    
    return {
        "mileage_stats": mileage_stats,
        "correlations": results_df,
        "clean_df": mileage_df
    }


def analyze_binary_defect_datasets(
    tyrenet_df: pd.DataFrame,
    defective_good_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Perform independent within-dataset and cross-dataset statistical analysis
    of binary defect categories without mapping to wear depth classes.
    """
    def _analyze_single(df: pd.DataFrame, name: str, pos_label: str, neg_label: str) -> Dict[str, Any]:
        valid = df[df["success"] == True]
        pos = valid[valid["original_label"].str.lower() == pos_label.lower()]
        neg = valid[valid["original_label"].str.lower() == neg_label.lower()]
        
        feat_diffs = []
        for feat in FEATURE_NAMES:
            p_vals = pos[feat].dropna().values
            n_vals = neg[feat].dropna().values
            if len(p_vals) < 2 or len(n_vals) < 2:
                continue
            ks_stat, ks_p = stats.ks_2samp(p_vals, n_vals)
            cd = compute_cohens_d(p_vals, n_vals)
            feat_diffs.append({
                "feature_name": feat,
                f"{pos_label}_mean": float(np.mean(p_vals)),
                f"{neg_label}_mean": float(np.mean(n_vals)),
                "mean_diff": float(np.mean(p_vals) - np.mean(n_vals)),
                "cohens_d": cd,
                "ks_statistic": float(ks_stat),
                "ks_pvalue": float(ks_p)
            })
        return {
            "dataset_name": name,
            "total_valid": len(valid),
            f"count_{pos_label}": len(pos),
            f"count_{neg_label}": len(neg),
            "feature_differences": pd.DataFrame(feat_diffs).sort_values(by="ks_statistic", ascending=False)
        }
        
    tyrenet_res = _analyze_single(tyrenet_df, "TyreNet", "Defective", "Good")
    defective_good_res = _analyze_single(defective_good_df, "Digital Images of Defective and Good Condition Tyres", "defective", "good")
    
    return {
        "tyrenet": tyrenet_res,
        "defective_good": defective_good_res
    }
