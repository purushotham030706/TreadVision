"""
TreadVision: Nuisance Shortcut & Geometric Confounder Verification Suite (Phase 2)
1. Removes duplicate mean/brightness check and tests genuinely distinct scalar
   nuisance features (pixel intensity mean, std, JPEG file size, Laplacian variance,
   FFT high-frequency power, and image aspect ratio) against majority baseline + 10 pts.
2. Explicitly reproduces and tracks the synthetic edge-density shortcut (~66.67%)
   and verifies that synthetic sipe removal is its primary driver—documenting that
   shortcut learning is NOT completely eliminated.
"""
import glob
from pathlib import Path
import pytest
import cv2
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder

from app.config import WEAR_DATA_UNBIASED_DIR, WEAR_CLASSES
from app.image_processing.pipeline import ImageProcessingPipeline
from scripts.evaluate import extract_pattern_groups
from scripts.investigate_edge_shortcut import _render_primacy_ablation


@pytest.fixture(scope="module")
def unbiased_dataset_diagnostics():
    """Load all 36 images from unbiased dataset and compute nuisance & edge features."""
    img_paths = sorted(glob.glob(str(WEAR_DATA_UNBIASED_DIR / "*" / "*.jpg")))
    assert len(img_paths) == 36, (
        f"Expected 36 images in {WEAR_DATA_UNBIASED_DIR}, found {len(img_paths)}."
    )

    records = []
    for p_str in img_paths:
        p = Path(p_str)
        wear_class = p.parent.name.lower()
        fname = p.stem
        parts = fname.split("_")
        tyre_id = f"{parts[0]}_{parts[1]}"

        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert img is not None, f"Failed to read image at {p}"

        h, w = img.shape
        f = np.fft.fftshift(np.fft.fft2(img))
        mag = 20 * np.log(np.abs(f) + 1e-9)
        y_i, x_i = np.ogrid[:h, :w]
        hf_mask = (x_i - w // 2) ** 2 + (y_i - h // 2) ** 2 > 100 ** 2

        raw_canny = cv2.Canny(img, 50, 150)
        raw_edge_density = float(np.count_nonzero(raw_canny)) / float(raw_canny.size)

        records.append({
            "path": str(p),
            "label": wear_class,
            "tyre_id": tyre_id,
            "mean": float(np.mean(img)),
            "std": float(np.std(img)),
            "size": float(p.stat().st_size),
            "laplacian_var": float(cv2.Laplacian(img, cv2.CV_64F).var()),
            "fft_high_freq": float(np.mean(mag[hf_mask])),
            "aspect_ratio": float(w) / float(h),
            "raw_canny_50_150": raw_edge_density,
        })

    le = LabelEncoder()
    le.fit(WEAR_CLASSES)
    y = le.transform([r["label"] for r in records])
    groups_tyre = np.array([r["tyre_id"] for r in records])
    groups_pattern = extract_pattern_groups(records)

    majority_baseline = float(np.max(np.bincount(y)) / len(y))
    threshold = majority_baseline + 0.10

    return {
        "records": records,
        "y": y,
        "groups_tyre": groups_tyre,
        "groups_pattern": groups_pattern,
        "majority_baseline": majority_baseline,
        "threshold": threshold
    }


@pytest.mark.parametrize(
    "feat_name",
    ["mean", "std", "size", "laplacian_var", "fft_high_freq", "aspect_ratio"]
)
def test_nuisance_feature_grouped_cv(unbiased_dataset_diagnostics, feat_name):
    """
    Assert 1-D classifier on distinct nuisance features scores <= majority baseline + 10 pts
    under 4-fold StratifiedGroupKFold.
    """
    data = unbiased_dataset_diagnostics
    X_feat = np.array([[r[feat_name]] for r in data["records"]])

    sgkf = StratifiedGroupKFold(n_splits=4)
    cv_scores = [
        DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_feat[tr], data["y"][tr]).score(X_feat[te], data["y"][te])
        for tr, te in sgkf.split(X_feat, data["y"], groups=data["groups_tyre"])
    ]

    mean_cv = float(np.mean(cv_scores))
    assert mean_cv <= data["threshold"], (
        f"Nuisance feature '{feat_name}' scored {mean_cv:.4f} under Grouped CV (> {data['threshold']:.4f})."
    )


@pytest.mark.parametrize(
    "feat_name",
    ["mean", "std", "size", "laplacian_var", "fft_high_freq", "aspect_ratio"]
)
def test_nuisance_feature_locpo(unbiased_dataset_diagnostics, feat_name):
    """
    Assert 1-D classifier on distinct nuisance features scores <= majority baseline + 10 pts
    under Leave-One-Pattern-Out (LOCPO).
    """
    data = unbiased_dataset_diagnostics
    X_feat = np.array([[r[feat_name]] for r in data["records"]])

    logo = LeaveOneGroupOut()
    locpo_scores = [
        DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_feat[tr], data["y"][tr]).score(X_feat[te], data["y"][te])
        for tr, te in logo.split(X_feat, data["y"], groups=data["groups_pattern"])
    ]

    mean_locpo = float(np.mean(locpo_scores))
    assert mean_locpo <= data["threshold"], (
        f"Nuisance feature '{feat_name}' scored {mean_locpo:.4f} under LOCPO (> {data['threshold']:.4f})."
    )


def test_edge_density_shortcut_persists_via_sipe_removal(unbiased_dataset_diagnostics):
    """
    Verify and track the unresolved edge-density shortcut:
    1. A 1-D Decision Tree on raw Canny(50,150) edge density exceeds 0.60 under both
       Grouped CV and LOCPO (reproducing 0.6667).
    2. In-memory ablation confirms synthetic sipe removal (not groove depth/width)
       drives the raw Canny edge-density collapse between good and worn renders.
    """
    data = unbiased_dataset_diagnostics
    X_edge = np.array([[r["raw_canny_50_150"]] for r in data["records"]])

    sgkf = StratifiedGroupKFold(n_splits=4)
    cv_acc = float(np.mean([
        DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_edge[tr], data["y"][tr]).score(X_edge[te], data["y"][te])
        for tr, te in sgkf.split(X_edge, data["y"], groups=data["groups_tyre"])
    ]))

    logo = LeaveOneGroupOut()
    locpo_acc = float(np.mean([
        DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_edge[tr], data["y"][tr]).score(X_edge[te], data["y"][te])
        for tr, te in logo.split(X_edge, data["y"], groups=data["groups_pattern"])
    ]))

    assert cv_acc >= 0.60 and locpo_acc >= 0.60

    # Verify in-memory ablation: groove wear alone leaves Canny edge density flat,
    # whereas synthetic sipe removal collapses edge density cleanly.
    g_only_good = _render_primacy_ablation(0.14, 0.14)
    g_only_worn = _render_primacy_ablation(0.86, 0.14)
    s_only_worn = _render_primacy_ablation(0.14, 0.86)

    d_g_good = float(np.count_nonzero(cv2.Canny(g_only_good, 50, 150))) / float(g_only_good.size)
    d_g_worn = float(np.count_nonzero(cv2.Canny(g_only_worn, 50, 150))) / float(g_only_worn.size)
    d_s_worn = float(np.count_nonzero(cv2.Canny(s_only_worn, 50, 150))) / float(s_only_worn.size)

    assert abs(d_g_good - d_g_worn) < 0.01
    assert (d_g_good - d_s_worn) > 0.04
