"""
TreadVision: Nuisance Shortcut and Confounder Verification Suite
Asserts that trivial image-level nuisance features (mean, std, file size, brightness)
cannot be exploited to classify tyre wear classes. Ensures that classifiers cannot
exceed (majority-class baseline + 10 percentage points) under either Grouped CV
or Leave-One-Pattern-Out (LOCPO) cross-validation.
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


@pytest.fixture(scope="module")
def unbiased_dataset_nuisance_data():
    """Load all 36 images from unbiased dataset and compute nuisance features."""
    img_paths = sorted(glob.glob(str(WEAR_DATA_UNBIASED_DIR / "*" / "*.jpg")))
    assert len(img_paths) == 36, (
        f"Expected 36 images in {WEAR_DATA_UNBIASED_DIR}, found {len(img_paths)}. "
        "Run `python scripts/generate_demo_assets.py` to generate the unbiased dataset."
    )

    records = []
    for p_str in img_paths:
        p = Path(p_str)
        wear_class = p.parent.name.lower()
        fname = p.stem
        parts = fname.split("_")
        tyre_id = f"{parts[0]}_{parts[1]}"
        pattern_num = int(parts[1][-2:])
        pattern_name = ["michelin", "continental", "bridgestone", "goodyear"][pattern_num - 1]

        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert img is not None, f"Failed to read image at {p}"

        size_bytes = p.stat().st_size
        mean_val = float(np.mean(img))
        std_val = float(np.std(img))
        brightness_val = float(np.mean(img))

        records.append({
            "path": str(p),
            "label": wear_class,
            "tyre_id": tyre_id,
            "pattern": pattern_name,
            "mean": mean_val,
            "std": std_val,
            "size": float(size_bytes),
            "brightness": brightness_val
        })

    le = LabelEncoder()
    le.fit(WEAR_CLASSES)
    y = le.transform([r["label"] for r in records])
    groups_tyre = np.array([r["tyre_id"] for r in records])
    groups_pattern = np.array([r["pattern"] for r in records])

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


@pytest.mark.parametrize("feat_name", ["mean", "std", "size", "brightness"])
def test_nuisance_feature_grouped_cv(unbiased_dataset_nuisance_data, feat_name):
    """
    Assert 1-D classifier on nuisance feature scores <= majority baseline + 10 points
    under StratifiedGroupKFold.
    """
    data = unbiased_dataset_nuisance_data
    records = data["records"]
    y = data["y"]
    groups_tyre = data["groups_tyre"]
    threshold = data["threshold"]

    X_feat = np.array([[r[feat_name]] for r in records])

    sgkf = StratifiedGroupKFold(n_splits=4)
    cv_scores = []
    for tr, te in sgkf.split(X_feat, y, groups=groups_tyre):
        clf = DecisionTreeClassifier(max_depth=1, random_state=42)
        clf.fit(X_feat[tr], y[tr])
        cv_scores.append(clf.score(X_feat[te], y[te]))

    mean_cv = float(np.mean(cv_scores))
    assert mean_cv <= threshold, (
        f"Nuisance feature '{feat_name}' scored {mean_cv:.4f} under Grouped CV, "
        f"exceeding the threshold of {threshold:.4f} (baseline {data['majority_baseline']:.4f} + 0.10). "
        "Shortcut learning detected!"
    )


@pytest.mark.parametrize("feat_name", ["mean", "std", "size", "brightness"])
def test_nuisance_feature_locpo(unbiased_dataset_nuisance_data, feat_name):
    """
    Assert 1-D classifier on nuisance feature scores <= majority baseline + 10 points
    under Leave-One-Pattern-Out (LOCPO).
    """
    data = unbiased_dataset_nuisance_data
    records = data["records"]
    y = data["y"]
    groups_pattern = data["groups_pattern"]
    threshold = data["threshold"]

    X_feat = np.array([[r[feat_name]] for r in records])

    logo = LeaveOneGroupOut()
    locpo_scores = []
    for tr, te in logo.split(X_feat, y, groups=groups_pattern):
        clf = DecisionTreeClassifier(max_depth=1, random_state=42)
        clf.fit(X_feat[tr], y[tr])
        locpo_scores.append(clf.score(X_feat[te], y[te]))

    mean_locpo = float(np.mean(locpo_scores))
    assert mean_locpo <= threshold, (
        f"Nuisance feature '{feat_name}' scored {mean_locpo:.4f} under LOCPO, "
        f"exceeding the threshold of {threshold:.4f} (baseline {data['majority_baseline']:.4f} + 0.10). "
        "Shortcut learning detected!"
    )
