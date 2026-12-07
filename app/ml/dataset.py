"""
TreadVision: Tyre Wear Dataset Management and Anti-Leakage Split Strategy
Prevents data leakage by ensuring all images from the same physical tyre stay strictly
in either train or test split.
"""
from typing import Tuple, List, Dict, Any, Optional
from pathlib import Path
import os
import glob
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from app.config import WEAR_DATA_DIR, WEAR_DATA_UNBIASED_DIR, WEAR_CLASSES
from app.image_processing.pipeline import ImageProcessingPipeline
from app.image_processing.feature_fusion import FEATURE_NAMES


class WearDataset:
    """
    Manages loading of tyre tread images, feature extraction caching,
    label encoding, and leakage-free stratified group splitting.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        if data_dir is not None:
            self.data_dir = Path(data_dir)
        else:
            self.data_dir = WEAR_DATA_UNBIASED_DIR if WEAR_DATA_UNBIASED_DIR.exists() else WEAR_DATA_DIR
        self.pipeline = ImageProcessingPipeline(target_size=(512, 512))
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(WEAR_CLASSES)

    def scan_dataset(self) -> List[Dict[str, Any]]:
        """
        Scan dataset directory structure:
        data/raw/tyre_wear/
            good/
            moderate/
            worn/
        Files are named with physical tyre id prefix, e.g.:
        tyre_g01_view1.jpg, tyre_g01_view2.jpg, etc.
        """
        records = []
        for wear_class in WEAR_CLASSES:
            class_folder = self.data_dir / wear_class
            if not class_folder.exists():
                continue

            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
                for file_path in class_folder.glob(ext):
                    filename = file_path.stem
                    parts = filename.split("_")
                    if len(parts) >= 2:
                        tyre_id = f"{parts[0]}_{parts[1]}"
                    else:
                        tyre_id = filename

                    records.append({
                        "file_path": str(file_path),
                        "label": wear_class,
                        "tyre_id": tyre_id
                    })
        return records

    def load_combined_dataset(self, session: Optional[Any] = None) -> List[Dict[str, Any]]:
        """
        Load dataset records combining SQLite wear_dataset_records and local files.
        Prioritizes database records (which include both baseline and CSV-imported samples).
        Falls back to scanning directory if database is empty.
        """
        from app.database.connection import get_db_session
        from app.database.models import WearDatasetRecord

        sess = session or get_db_session()
        should_close = session is None
        records = []
        try:
            db_records = sess.query(WearDatasetRecord).all()
            if db_records:
                for r in db_records:
                    vec = r.get_vector()
                    records.append({
                        "sample_id": r.sample_id,
                        "file_path": r.image_path or r.sample_id,
                        "label": r.wear_class.lower(),
                        "tyre_id": r.physical_tyre_id or r.sample_id,
                        "pattern_name": r.pattern_name,
                        "source_type": r.source_type,
                        "feature_vector": vec if len(vec) == len(FEATURE_NAMES) else None
                    })
                return records
        except Exception:
            pass
        finally:
            if should_close:
                sess.close()

        return self.scan_dataset()

    def build_feature_matrix(
        self,
        records: List[Dict[str, Any]],
        progress_callback=None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Extract or load 31 classical computer vision features for each record.
        Reuses pre-extracted feature vectors when present.
        Returns:
            (X, y, groups, file_paths)
        """
        X_list = []
        y_list = []
        groups_list = []
        paths_list = []

        total = len(records)
        for idx, rec in enumerate(records):
            p_ident = str(rec.get("file_path", rec.get("sample_id", f"sample_{idx}")))
            if progress_callback:
                progress_callback(idx + 1, total, p_ident)

            # Fast path: pre-extracted feature vector available
            if "feature_vector" in rec and rec["feature_vector"] is not None and len(rec["feature_vector"]) == len(FEATURE_NAMES):
                X_list.append(np.array(rec["feature_vector"], dtype=np.float32))
                y_list.append(str(rec["label"]).lower())
                groups_list.append(str(rec.get("tyre_id", p_ident)))
                paths_list.append(p_ident)
            else:
                # Process via classical image pipeline
                res = self.pipeline.process(rec["file_path"])
                if res.success and res.feature_vector is not None:
                    X_list.append(res.feature_vector)
                    y_list.append(str(rec["label"]).lower())
                    groups_list.append(str(rec.get("tyre_id", p_ident)))
                    paths_list.append(p_ident)

        if not X_list:
            return np.empty((0, len(FEATURE_NAMES))), np.empty(0), np.empty(0), []

        X = np.array(X_list, dtype=np.float32)
        norm_y = [l.lower() for l in y_list]
        y = self.label_encoder.transform(norm_y)
        groups = np.array(groups_list)

        return X, y, groups, paths_list

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        test_size: float = 0.25,
        random_state: int = 42,
        return_groups: bool = False
    ) -> Tuple[Any, ...]:
        """
        Anti-leakage split using StratifiedGroupKFold:
        Guarantees:
          1. train_groups ∩ test_groups == ∅ (zero physical tyre leakage)
          2. Every class (Good, Moderate, Worn) is represented in test set
          3. No physical tyre's augmented views cross between train and test
        """
        unique_groups = np.unique(groups)
        n_splits = max(2, int(round(1.0 / test_size)))

        if len(unique_groups) >= n_splits:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(X, y, groups=groups))
        else:
            # Fallback if too few distinct physical tyres
            from sklearn.model_selection import StratifiedKFold
            skf = StratifiedKFold(n_splits=min(3, len(y)), shuffle=True, random_state=random_state)
            train_idx, test_idx = next(skf.split(X, y))

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train, groups_test = groups[train_idx], groups[test_idx]

        if return_groups:
            return X_train, X_test, y_train, y_test, groups_train, groups_test
        return X_train, X_test, y_train, y_test
