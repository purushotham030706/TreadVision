"""
TreadVision: Machine Learning Wear Inference Engine
Enforces strict end-to-end compatibility verification across feature extractor (31-D),
StandardScaler dimensions/provenance, LabelEncoder classes, and classifier artifacts.
Legacy biased-dataset models (SVM, KNN) are explicitly marked unavailable for current
inference while preserving access to their historical benchmark metadata.
"""
from typing import Dict, Any, Optional, List
from pathlib import Path
import json
import joblib
import numpy as np

from app.config import MODELS_DIR, WEAR_CLASSES, WEAR_LABELS
from app.image_processing.feature_fusion import FEATURE_NAMES
from app.ml.metrics_registry import get_score_interpretation


class WearInferenceEngine:
    """
    Handles strict compatibility verification, model loading, feature scaling,
    and wear condition classification.
    """

    def __init__(self, models_dir: Path = MODELS_DIR, preferred_model: Optional[str] = None):
        self.models_dir = Path(models_dir)
        self.preferred_model = preferred_model.lower() if preferred_model else None
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.model_type = "none"
        self.metrics: Optional[Dict[str, Any]] = None
        self.compatibility_matrix: Dict[str, Dict[str, Any]] = {}
        self._load_best_available_model()

    def _load_manifest(self) -> Optional[Dict[str, Any]]:
        manifest_path = self.models_dir / "artifact_manifest.json"
        if manifest_path.exists():
            try:
                return json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def inspect_model_compatibility(self, m_type: str) -> Dict[str, Any]:
        """
        Audit end-to-end compatibility for a specific model family ('rf', 'svm', 'knn')
        checking extractor dimension, scaler dimension, feature ordering, label encoder,
        and training-provenance alignment. Never silently substitutes mismatched parts.
        """
        m_path = self.models_dir / f"wear_classifier_{m_type}.joblib"
        s_path = self.models_dir / "scaler.joblib"
        e_path = self.models_dir / "label_encoder.joblib"
        met_path = self.models_dir / f"metrics_{m_type}.json"
        manifest = self._load_manifest()

        extractor_dim = len(FEATURE_NAMES)
        record: Dict[str, Any] = {
            "model_type": m_type.upper(),
            "model_path": str(m_path),
            "model_exists": m_path.exists(),
            "scaler_exists": s_path.exists(),
            "extractor_feature_count": extractor_dim,
            "expected_input_features": None,
            "scaler_feature_count": None,
            "feature_ordering_match": None,
            "label_encoder_compatible": None,
            "model_provenance": "untracked",
            "scaler_provenance": "untracked",
            "provenance_compatible": True,
            "usable": False,
            "status": "MISSING_ARTIFACTS",
            "reason": "",
            "historical_metrics": None,
        }

        # Load associated metrics (always retained for historical/diagnostic reference)
        metrics_data = None
        if met_path.exists():
            try:
                metrics_data = json.loads(met_path.read_text(encoding="utf-8"))
                record["historical_metrics"] = metrics_data
            except Exception:
                pass

        if not m_path.exists() or not s_path.exists():
            record["reason"] = "Model or scaler artifact file missing on disk."
            return record

        try:
            model = joblib.load(m_path)
            scaler = joblib.load(s_path)
            encoder = joblib.load(e_path) if e_path.exists() else None
        except Exception as exc:
            record["status"] = "LOAD_ERROR"
            record["reason"] = f"Failed to deserialize artifact: {exc}"
            return record

        model_dim = getattr(model, "n_features_in_", None)
        scaler_dim = getattr(scaler, "n_features_in_", None)
        record["expected_input_features"] = int(model_dim) if model_dim is not None else None
        record["scaler_feature_count"] = int(scaler_dim) if scaler_dim is not None else None

        # Verify label encoder classes
        if encoder is not None:
            enc_classes = [str(c).lower() for c in getattr(encoder, "classes_", [])]
            record["label_encoder_compatible"] = (set(enc_classes) == set(WEAR_CLASSES))
        else:
            record["label_encoder_compatible"] = True

        # Check feature ordering when metrics record feature_names
        if metrics_data:
            f_names = (
                metrics_data.get("feature_names")
                or metrics_data.get("model_configuration", {}).get("feature_names")
            )
            if f_names is not None:
                if model_dim == extractor_dim:
                    record["feature_ordering_match"] = (list(f_names) == FEATURE_NAMES)
                elif model_dim is not None and len(f_names) == model_dim:
                    record["feature_ordering_match"] = (list(f_names) == FEATURE_NAMES[:model_dim])
                else:
                    record["feature_ordering_match"] = False
            else:
                record["feature_ordering_match"] = True
        else:
            record["feature_ordering_match"] = True

        # Provenance alignment check via manifest when operating on production models/
        if manifest is not None:
            prod_entries = manifest.get("production_and_legacy_artifacts", {})
            m_rel = f"models/wear_classifier_{m_type}.joblib"
            s_rel = "models/scaler.joblib"
            m_prov = prod_entries.get(m_rel, {}).get("provenance", "unknown")
            s_prov = prod_entries.get(s_rel, {}).get("provenance", "unknown")
            record["model_provenance"] = m_prov
            record["scaler_provenance"] = s_prov

            if "legacy_biased" in m_prov and "phase1" in s_prov:
                record["provenance_compatible"] = False
                record["status"] = "UNAVAILABLE_LEGACY_PROVENANCE_MISMATCH"
                record["reason"] = (
                    f"{m_type.upper()} model was trained on the legacy biased dataset ({m_prov}), "
                    f"whereas active scaler.joblib was fitted on the Phase 1 unbiased dataset ({s_prov}). "
                    "Marked unavailable for current inference; historical metrics preserved."
                )
                return record

        # Dimension consistency check (model <-> scaler)
        if model_dim is None or scaler_dim is None or model_dim != scaler_dim:
            record["status"] = "UNAVAILABLE_SCHEMA_MISMATCH"
            record["reason"] = (
                f"Model input dimension ({model_dim}) does not match scaler dimension ({scaler_dim})."
            )
            return record

        if not record["feature_ordering_match"]:
            record["status"] = "UNAVAILABLE_FEATURE_ORDER_MISMATCH"
            record["reason"] = "Recorded model feature ordering diverges from FEATURE_NAMES."
            return record

        if not record["label_encoder_compatible"]:
            record["status"] = "UNAVAILABLE_LABEL_ENCODER_MISMATCH"
            record["reason"] = "LabelEncoder classes do not match WEAR_CLASSES."
            return record

        record["usable"] = True
        record["status"] = "AVAILABLE"
        record["reason"] = (
            f"Verified {model_dim}-D model, scaler, and label encoder share compatible schema and provenance."
        )
        return record

    def get_compatibility_matrix(self) -> Dict[str, Dict[str, Any]]:
        """Return full compatibility matrix across RF, SVM, and KNN."""
        if not self.compatibility_matrix:
            for m_type in ("rf", "svm", "knn"):
                self.compatibility_matrix[m_type] = self.inspect_model_compatibility(m_type)
        return self.compatibility_matrix

    def _load_best_available_model(self):
        """
        Inspect RF, SVM, and KNN compatibility and load ONLY a verified compatible model.
        When preferred_model is specified, only that model family is eligible (never silently
        substituting another model if it fails compatibility or provenance verification).
        """
        for m_type in ("rf", "svm", "knn"):
            self.compatibility_matrix[m_type] = self.inspect_model_compatibility(m_type)

        candidates = (self.preferred_model,) if self.preferred_model in ("rf", "svm", "knn") else ("rf", "svm", "knn")
        for m_type in candidates:
            compat = self.compatibility_matrix[m_type]
            if not compat["usable"]:
                continue

            m_path = self.models_dir / f"wear_classifier_{m_type}.joblib"
            s_path = self.models_dir / "scaler.joblib"
            e_path = self.models_dir / "label_encoder.joblib"
            met_path = self.models_dir / f"metrics_{m_type}.json"
            try:
                self.model = joblib.load(m_path)
                self.scaler = joblib.load(s_path)
                self.label_encoder = joblib.load(e_path) if e_path.exists() else None
                self.model_type = m_type
                if met_path.exists():
                    with open(met_path, "r", encoding="utf-8") as f:
                        self.metrics = json.load(f)
                return
            except Exception:
                continue

    def is_model_trained(self) -> bool:
        """Check if a verified compatible trained ML model and scaler are loaded."""
        return self.model is not None and self.scaler is not None

    def predict(self, feature_vector: np.ndarray, feature_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Predict tyre wear class ('good', 'moderate', 'worn') with confidence score.
        Rejects vector-dimension mismatches cleanly rather than forcing invalid transforms.
        """
        fallback_reason = None
        if self.is_model_trained():
            try:
                feat_2d = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
                expected_dim = getattr(self.scaler, "n_features_in_", 31)
                model_dim = getattr(self.model, "n_features_in_", expected_dim)
                if expected_dim != model_dim:
                    raise ValueError(
                        f"Scaler ({expected_dim}-D) and model ({model_dim}-D) dimension mismatch."
                    )
                if feat_2d.shape[1] != expected_dim:
                    raise ValueError(
                        f"Feature vector dimension mismatch: model expects {expected_dim} features, "
                        f"but received {feat_2d.shape[1]} features."
                    )

                feat_scaled = self.scaler.transform(feat_2d)

                pred_idx = self.model.predict(feat_scaled)[0]
                if self.label_encoder:
                    pred_class = str(self.label_encoder.inverse_transform([pred_idx])[0])
                else:
                    pred_class = str(WEAR_CLASSES[pred_idx])

                probabilities = {}
                confidence = 0.85
                if hasattr(self.model, "predict_proba"):
                    probs = self.model.predict_proba(feat_scaled)[0]
                    classes = list(self.label_encoder.classes_) if self.label_encoder else WEAR_CLASSES
                    for idx, c_name in enumerate(classes):
                        probabilities[str(c_name)] = round(float(probs[idx]), 3)
                    confidence = float(np.max(probs))

                return {
                    "predicted_class": pred_class,
                    "label": WEAR_LABELS.get(pred_class, pred_class.title()),
                    "confidence": round(confidence, 3),
                    "score_type": (
                        "Uncalibrated RF Tree-Vote Share"
                        if self.model_type == "rf"
                        else f"{self.model_type.upper()} Output Score"
                    ),
                    "score_interpretation": get_score_interpretation(self.model_type),
                    "probabilities": probabilities,
                    "engine": f"Trained ML Model ({self.model_type.upper()} - {feat_2d.shape[1]}D)",
                    "model_metrics": self.metrics,
                    "compatibility_status": "AVAILABLE",
                    "is_fallback": False
                }
            except Exception as e:
                fallback_reason = str(e)

        # Deterministic Computer Vision Feature Rule Engine fallback
        edge_density = 0.05
        glcm_contrast = 2.0
        glcm_homogeneity = 0.5
        if feature_dict:
            edge_density = feature_dict.get("edge", {}).get("total_edge_density", 0.05)
            glcm_contrast = feature_dict.get("texture", {}).get("contrast", 2.0)
            glcm_homogeneity = feature_dict.get("texture", {}).get("homogeneity", 0.5)

        edge_norm = min(1.0, edge_density / 0.025)
        contrast_norm = min(1.0, max(0.0, (glcm_contrast - 2.0) / 18.0))
        texture_norm = min(1.0, max(0.0, (1.0 - glcm_homogeneity - 0.20) / 0.30))
        wear_score = 0.45 * edge_norm + 0.40 * contrast_norm + 0.15 * texture_norm

        if wear_score >= 0.55:
            pred_class = "good"
            conf = min(0.95, 0.75 + (wear_score - 0.55) * 0.4)
            probs = {"good": round(conf, 2), "moderate": round(max(0.01, 1.0 - conf - 0.04), 2), "worn": 0.04}
        elif wear_score >= 0.24:
            pred_class = "moderate"
            conf = 0.80
            probs = {"good": 0.12, "moderate": 0.80, "worn": 0.08}
        else:
            pred_class = "worn"
            conf = min(0.95, 0.78 + (0.24 - wear_score) * 0.7)
            probs = {"good": 0.03, "moderate": round(max(0.01, 1.0 - conf - 0.03), 2), "worn": round(conf, 2)}

        return {
            "predicted_class": pred_class,
            "label": WEAR_LABELS.get(pred_class, pred_class.title()),
            "confidence": round(conf, 3),
            "score_type": "Heuristic CV Rule Score",
            "score_interpretation": get_score_interpretation("fallback"),
            "probabilities": probs,
            "engine": "Deterministic CV Feature Engine (No compatible ML weights loaded)",
            "model_metrics": None,
            "compatibility_status": "FALLBACK",
            "fallback_reason": fallback_reason,
            "is_fallback": True
        }
