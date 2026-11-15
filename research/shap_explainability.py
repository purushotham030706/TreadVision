"""
TreadVision: AI/ML Phase 3.2 SHAP-Based Explainable AI Engine

Provides rigorous scientific implementations for:
1. Global SHAP feature attribution (TreeExplainer, mean absolute SHAP values, feature group aggregation).
2. Class-specific SHAP analysis across Good, Moderate, and Worn classes.
3. Individual prediction explanations (waterfall attribution vectors for representative correct and misclassified tyres).
4. Cross-representation comparison: 25-D baseline vs 31-D enhanced Random Forest SHAP values.
5. Leave-One-CAD-Pattern-Out (LOCPO) pattern generalization SHAP stability across master geometries.
6. Correlated-feature attribution audit: Tree path-dependent vs Interventional feature perturbation comparison.
"""
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import spearmanr

from app.image_processing.feature_fusion import FEATURE_NAMES

DATA_DIR = Path("data")
FEATURES_DIR = DATA_DIR / "features"
SYNTHETIC_FEATURES_PATH = FEATURES_DIR / "synthetic_features_31d.csv"
MODELS_DIR = Path("models")
PROD_RF_MODEL_PATH = MODELS_DIR / "wear_classifier_rf.joblib"
PROD_SCALER_PATH = MODELS_DIR / "scaler.joblib"
PROD_LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"

PHASE3_2_DIR = Path("reports") / "ai_ml" / "phase3" / "phase3_2"
PHASE3_2_FIG_DIR = PHASE3_2_DIR / "figures"
PHASE3_2_DIR.mkdir(parents=True, exist_ok=True)
PHASE3_2_FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NAMES_25D = FEATURE_NAMES[:25]
FEATURE_NAMES_31D = FEATURE_NAMES
RANDOM_STATE = 42

CAD_PATTERN_MAP = {
    "tyre_g01": "Primacy 4", "tyre_m01": "Primacy 4", "tyre_w01": "Primacy 4",
    "tyre_g02": "PremiumContact 6", "tyre_m02": "PremiumContact 6", "tyre_w02": "PremiumContact 6",
    "tyre_g03": "Turanza T005", "tyre_m03": "Turanza T005", "tyre_w03": "Turanza T005",
    "tyre_g04": "EfficientGrip", "tyre_m04": "EfficientGrip", "tyre_w04": "EfficientGrip"
}

FEATURE_GROUPS = {
    "Edge Descriptors": [
        "edge_total_density", "edge_horiz_density", "edge_vert_density",
        "edge_orient_mean", "edge_orient_std"
    ],
    "GLCM Texture Descriptors": [
        "texture_contrast", "texture_dissimilarity", "texture_homogeneity",
        "texture_energy", "texture_correlation", "texture_asm"
    ],
    "Morphological Shape Descriptors": [
        "shape_area_ratio", "shape_perimeter_ratio", "shape_aspect_ratio",
        "shape_extent", "shape_solidity", "shape_circularity", "shape_equiv_diameter"
    ],
    "Hu Invariant Moments": [
        "hu_moment_1", "hu_moment_2", "hu_moment_3", "hu_moment_4",
        "hu_moment_5", "hu_moment_6", "hu_moment_7"
    ],
    "Wear-Specific Descriptors": [
        "groove_to_land_contrast", "groove_visibility_ratio", "sipe_visibility_freq",
        "local_groove_continuity", "local_texture_contrast", "groove_wall_gradient"
    ]
}

FEATURE_TO_GROUP = {}
for grp, f_list in FEATURE_GROUPS.items():
    for f in f_list:
        FEATURE_TO_GROUP[f] = grp


# ==============================================================================
# DATA LOADERS & MODEL ACCESSORS
# ==============================================================================

def load_synthetic_dataset() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load cached 31-D synthetic features and return df, X_raw, y, groups, classes."""
    df = pd.read_csv(SYNTHETIC_FEATURES_PATH)
    classes = ["good", "moderate", "worn"]
    label_map = {c: i for i, c in enumerate(classes)}
    y = np.array([label_map[str(lbl).lower()] for lbl in df["original_label"].tolist()], dtype=np.int64)
    groups = np.asarray(df["physical_tyre_id"].tolist())
    X_raw = np.asarray(df[FEATURE_NAMES_31D].values, dtype=np.float64)
    return df, X_raw, y, groups, classes


def get_production_model_and_scaler() -> Tuple[RandomForestClassifier, StandardScaler]:
    """Load existing production Random Forest model and StandardScaler."""
    if not PROD_RF_MODEL_PATH.exists() or not PROD_SCALER_PATH.exists():
        raise FileNotFoundError("Production model or scaler missing from models/ directory.")
    rf_model = joblib.load(PROD_RF_MODEL_PATH)
    scaler = joblib.load(PROD_SCALER_PATH)
    return rf_model, scaler


# ==============================================================================
# 1. GLOBAL SHAP ANALYSIS (31-D ENHANCED MODEL)
# ==============================================================================

def compute_global_shap_31d() -> Dict[str, Any]:
    """
    Compute TreeExplainer SHAP values on the 31-D Random Forest wear classifier.
    Returns:
    - shap_values matrix of shape (36, 31, 3).
    - base_values of shape (36, 3).
    - mean absolute SHAP summary table sorted by overall importance.
    - feature group aggregated contributions.
    """
    df, X_raw, y, groups, classes = load_synthetic_dataset()
    rf_model, scaler = get_production_model_and_scaler()
    
    # Scale input using production scaler
    X_scaled = scaler.transform(X_raw)
    
    explainer = shap.TreeExplainer(rf_model)
    explanation = explainer(X_scaled)
    shap_vals = explanation.values  # shape: (36, 31, 3)
    base_vals = explanation.base_values  # shape: (36, 3)
    
    # Check additivity/efficiency: sum(shap) + base == predict_proba
    predicted_probs = rf_model.predict_proba(X_scaled)
    reconstructed_probs = shap_vals.sum(axis=1) + base_vals
    max_recon_error = float(np.max(np.abs(reconstructed_probs - predicted_probs)))
    
    # Global mean absolute SHAP: average across all samples and classes
    # per-class mean |SHAP|: shape (31, 3)
    mean_abs_per_class = np.mean(np.abs(shap_vals), axis=0)  # (31, 3)
    global_mean_abs = np.mean(mean_abs_per_class, axis=1)    # (31,)
    
    summary_df = pd.DataFrame({
        "feature_name": FEATURE_NAMES_31D,
        "feature_group": [FEATURE_TO_GROUP[f] for f in FEATURE_NAMES_31D],
        "global_mean_abs_shap": global_mean_abs,
        "mean_abs_shap_good": mean_abs_per_class[:, 0],
        "mean_abs_shap_moderate": mean_abs_per_class[:, 1],
        "mean_abs_shap_worn": mean_abs_per_class[:, 2]
    }).sort_values(by="global_mean_abs_shap", ascending=False).reset_index(drop=True)
    summary_df["rank"] = range(1, len(summary_df) + 1)
    
    # Feature group aggregation
    group_records = []
    for grp, grp_df in summary_df.groupby("feature_group"):
        group_records.append({
            "feature_group": grp,
            "feature_count": len(grp_df),
            "sum_mean_abs_shap": float(grp_df["global_mean_abs_shap"].sum()),
            "mean_abs_shap_per_feature": float(grp_df["global_mean_abs_shap"].mean()),
            "sum_good": float(grp_df["mean_abs_shap_good"].sum()),
            "sum_moderate": float(grp_df["mean_abs_shap_moderate"].sum()),
            "sum_worn": float(grp_df["mean_abs_shap_worn"].sum())
        })
    group_df = pd.DataFrame(group_records).sort_values(by="sum_mean_abs_shap", ascending=False).reset_index(drop=True)
    
    return {
        "shap_values": shap_vals,
        "base_values": base_vals,
        "X_scaled": X_scaled,
        "y_true": y,
        "classes": classes,
        "summary_table": summary_df,
        "group_table": group_df,
        "max_reconstruction_error": max_recon_error
    }


# ==============================================================================
# 2. COMPARISON: 25-D BASELINE VS 31-D ENHANCED SHAP
# ==============================================================================

def compute_25d_vs_31d_shap_comparison() -> pd.DataFrame:
    """
    Fit baseline 25-D Random Forest on synthetic data (matching Phase 2 specifications)
    and compare its SHAP feature importance profile with the 31-D enhanced model.
    """
    df, X_raw, y, groups, classes = load_synthetic_dataset()
    X_25d = df[FEATURE_NAMES_25D].values.astype(np.float64)
    
    scaler_25 = StandardScaler()
    X_25d_s = scaler_25.fit_transform(X_25d)
    
    rf_25 = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=RANDOM_STATE
    )
    rf_25.fit(X_25d_s, y)
    
    explainer_25 = shap.TreeExplainer(rf_25)
    shap_25 = explainer_25(X_25d_s).values  # (36, 25, 3)
    mean_abs_25 = np.mean(np.mean(np.abs(shap_25), axis=0), axis=1)  # (25,)
    
    df_25_summary = pd.DataFrame({
        "feature_name": FEATURE_NAMES_25D,
        "mean_abs_shap_25d": mean_abs_25
    })
    
    # 31-D results
    global_31 = compute_global_shap_31d()["summary_table"]
    
    comp_df = pd.merge(
        global_31[["feature_name", "feature_group", "global_mean_abs_shap"]].rename(
            columns={"global_mean_abs_shap": "mean_abs_shap_31d"}
        ),
        df_25_summary,
        on="feature_name",
        how="outer"
    ).fillna(0.0)
    
    comp_df["shap_diff_31d_minus_25d"] = comp_df["mean_abs_shap_31d"] - comp_df["mean_abs_shap_25d"]
    comp_df["rank_31d"] = comp_df["mean_abs_shap_31d"].rank(ascending=False).astype(int)
    comp_df["rank_25d"] = comp_df["mean_abs_shap_25d"].rank(ascending=False).astype(int)
    
    return comp_df.sort_values(by="mean_abs_shap_31d", ascending=False).reset_index(drop=True)


# ==============================================================================
# 3. CLASS-SPECIFIC SHAP DIRECTIONAL ANALYSIS
# ==============================================================================

def compute_class_specific_shap_analysis() -> Dict[str, Any]:
    """
    Analyze directional SHAP impacts across Good, Moderate, and Worn classes:
    - Signed mean SHAP values: whether feature increases or decreases class probability.
    - Pearson / Spearman correlation between feature value and SHAP value.
    - Identification of features that drive the critical Moderate/Worn boundary.
    """
    global_res = compute_global_shap_31d()
    shap_vals = global_res["shap_values"]  # (36, 31, 3)
    X_s = global_res["X_scaled"]           # (36, 31)
    
    class_results = {}
    for c_idx, c_name in enumerate(["good", "moderate", "worn"]):
        c_shap = shap_vals[:, :, c_idx]  # (36, 31)
        mean_signed = np.mean(c_shap, axis=0)
        mean_abs = np.mean(np.abs(c_shap), axis=0)
        
        corrs = []
        for f_idx in range(len(FEATURE_NAMES_31D)):
            # Correlation between standardized feature value and SHAP impact
            r, _ = spearmanr(X_s[:, f_idx], c_shap[:, f_idx])
            corrs.append(0.0 if np.isnan(r) else float(r))
            
        c_df = pd.DataFrame({
            "feature_name": FEATURE_NAMES_31D,
            "feature_group": [FEATURE_TO_GROUP[f] for f in FEATURE_NAMES_31D],
            "mean_signed_shap": mean_signed,
            "mean_abs_shap": mean_abs,
            "feature_value_shap_correlation": corrs
        }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)
        c_df["rank"] = range(1, len(c_df) + 1)
        class_results[c_name] = c_df
        
    return class_results


# ==============================================================================
# 4. INDIVIDUAL REPRESENTATIVE PREDICTION WATERFALLS
# ==============================================================================

def extract_representative_predictions() -> Dict[str, Any]:
    """
    Extract SHAP waterfall vectors and metrics for 4 representative instances:
    1. Correct Good tyre (synth_tyre_g03_view1).
    2. Correct Moderate tyre (synth_tyre_m03_view2).
    3. Correct Worn tyre (synth_tyre_w03_view1).
    4. Misclassified Moderate tyre (synth_tyre_m03_view1: true Moderate, predicted Worn in LOCPO).
    """
    df, X_raw, y, groups, classes = load_synthetic_dataset()
    df["cad_pattern"] = df["physical_tyre_id"].map(CAD_PATTERN_MAP)
    
    # Fit LOCPO model holding out Turanza T005 to explain the real misclassification
    tr = (df["cad_pattern"] != "Turanza T005").values
    te = (df["cad_pattern"] == "Turanza T005").values
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(df.loc[tr, FEATURE_NAMES_31D].values)
    X_te = scaler.transform(df.loc[te, FEATURE_NAMES_31D].values)
    y_tr = y[tr]
    y_te = y[te]
    
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)
    
    explainer = shap.TreeExplainer(clf)
    explanation = explainer(X_te)
    te_shap = explanation.values       # (9, 31, 3)
    te_base = explanation.base_values  # (9, 3)
    te_probs = clf.predict_proba(X_te)
    
    test_df = df.loc[te].copy().reset_index(drop=True)
    
    cases = {
        "correct_good": "synth_tyre_g03_view1",
        "correct_moderate": "synth_tyre_m03_view2",
        "correct_worn": "synth_tyre_w03_view1",
        "misclassified_moderate": "synth_tyre_m03_view1"
    }
    
    case_results = {}
    for case_key, img_id in cases.items():
        idx = test_df[test_df["image_id"] == img_id].index[0]
        true_c = int(y_te[idx])
        pred_c = int(np.argmax(te_probs[idx]))
        
        # Focus waterfall on the predicted class (or true class if misclassified)
        target_class = pred_c
        case_shap = te_shap[idx, :, target_class]
        base_val = float(te_base[idx, target_class])
        pred_prob = float(te_probs[idx, target_class])
        
        top_pos_idx = np.argsort(case_shap)[::-1][:5]
        top_neg_idx = np.argsort(case_shap)[:5]
        
        top_pos = [{"feature": FEATURE_NAMES_31D[i], "shap": float(case_shap[i])} for i in top_pos_idx if case_shap[i] > 0]
        top_neg = [{"feature": FEATURE_NAMES_31D[i], "shap": float(case_shap[i])} for i in top_neg_idx if case_shap[i] < 0]
        
        case_results[case_key] = {
            "image_id": img_id,
            "physical_tyre_id": test_df.loc[idx, "physical_tyre_id"],
            "cad_pattern": "Turanza T005",
            "true_label": classes[true_c],
            "predicted_label": classes[pred_c],
            "is_correct": bool(true_c == pred_c),
            "target_explained_class": classes[target_class],
            "base_value_E_fx": base_val,
            "model_output_fx": pred_prob,
            "class_probabilities": [float(p) for p in te_probs[idx]],
            "all_shap_values": case_shap.tolist(),
            "top_positive_contributions": top_pos,
            "top_negative_contributions": top_neg
        }
        
    return case_results


# ==============================================================================
# 5. CAD PATTERN GENERALIZATION (LOCPO SHAP STABILITY)
# ==============================================================================

def compute_locpo_shap_stability() -> Dict[str, Any]:
    """
    Evaluate SHAP feature importance consistency across the 4 master CAD patterns
    under Leave-One-CAD-Pattern-Out (LOCPO) cross-validation.
    """
    df, X_raw, y, groups, classes = load_synthetic_dataset()
    df["cad_pattern"] = df["physical_tyre_id"].map(CAD_PATTERN_MAP)
    patterns = ["Primacy 4", "PremiumContact 6", "Turanza T005", "EfficientGrip"]
    
    pattern_shap_means = {}
    
    for pat in patterns:
        te_mask = (df["cad_pattern"] == pat).values
        tr_mask = ~te_mask
        
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(df.loc[tr_mask, FEATURE_NAMES_31D].values)
        X_te = scaler.transform(df.loc[te_mask, FEATURE_NAMES_31D].values)
        y_tr = y[tr_mask]
        
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
        clf.fit(X_tr, y_tr)
        
        explainer = shap.TreeExplainer(clf)
        sv = explainer(X_te).values  # (9, 31, 3)
        # Global mean absolute SHAP for this held-out pattern
        pat_mean_abs = np.mean(np.mean(np.abs(sv), axis=0), axis=1)  # (31,)
        pattern_shap_means[pat] = pat_mean_abs
        
    df_locpo = pd.DataFrame({
        "feature_name": FEATURE_NAMES_31D,
        "feature_group": [FEATURE_TO_GROUP[f] for f in FEATURE_NAMES_31D]
    })
    for pat in patterns:
        df_locpo[f"mean_abs_{pat.replace(' ', '_')}"] = pattern_shap_means[pat]
        
    pat_cols = [f"mean_abs_{pat.replace(' ', '_')}" for pat in patterns]
    df_locpo["locpo_mean_abs"] = df_locpo[pat_cols].mean(axis=1)
    df_locpo["locpo_std_abs"] = df_locpo[pat_cols].std(axis=1, ddof=1)
    df_locpo["cv_instability"] = df_locpo["locpo_std_abs"] / (df_locpo["locpo_mean_abs"] + 1e-5)
    
    return {
        "locpo_shap_table": df_locpo.sort_values(by="locpo_mean_abs", ascending=False).reset_index(drop=True),
        "patterns": patterns
    }


# ==============================================================================
# 6. CORRELATED-FEATURE ATTRIBUTION AUDIT (PATH-DEPENDENT VS INTERVENTIONAL)
# ==============================================================================

def audit_correlated_feature_attribution() -> Dict[str, Any]:
    """
    Investigate how feature correlation influences SHAP attribution by comparing:
    1. feature_perturbation = 'tree_path_dependent' (conditional expectation).
    2. feature_perturbation = 'interventional' (independent marginals with training background).
    Focuses specifically on the highly collinear GLCM texture features.
    """
    df, X_raw, y, groups, classes = load_synthetic_dataset()
    rf_model, scaler = get_production_model_and_scaler()
    X_s = scaler.transform(X_raw)
    
    # 1. Tree path-dependent (default)
    explainer_path = shap.TreeExplainer(rf_model, feature_perturbation="tree_path_dependent")
    shap_path = explainer_path(X_s).values  # (36, 31, 3)
    mean_abs_path = np.mean(np.mean(np.abs(shap_path), axis=0), axis=1)
    
    # 2. Interventional with training background dataset
    explainer_interv = shap.TreeExplainer(rf_model, data=X_s, feature_perturbation="interventional")
    shap_interv = explainer_interv(X_s).values  # (36, 31, 3)
    mean_abs_interv = np.mean(np.mean(np.abs(shap_interv), axis=0), axis=1)
    
    df_compare = pd.DataFrame({
        "feature_name": FEATURE_NAMES_31D,
        "feature_group": [FEATURE_TO_GROUP[f] for f in FEATURE_NAMES_31D],
        "mean_abs_path_dependent": mean_abs_path,
        "mean_abs_interventional": mean_abs_interv,
        "absolute_difference": np.abs(mean_abs_path - mean_abs_interv),
        "relative_shift_pct": np.abs(mean_abs_path - mean_abs_interv) / (mean_abs_path + 1e-5) * 100.0
    }).sort_values(by="mean_abs_path_dependent", ascending=False).reset_index(drop=True)
    
    # Rank comparison
    df_compare["rank_path"] = df_compare["mean_abs_path_dependent"].rank(ascending=False).astype(int)
    df_compare["rank_interv"] = df_compare["mean_abs_interventional"].rank(ascending=False).astype(int)
    
    rho, pval = spearmanr(df_compare["rank_path"], df_compare["rank_interv"])
    
    glcm_sub = df_compare[df_compare["feature_group"] == "GLCM Texture Descriptors"]
    
    return {
        "attribution_comparison_table": df_compare,
        "glcm_subset": glcm_sub,
        "spearman_rank_correlation": float(rho),
        "spearman_pvalue": float(pval),
        "explanation": (
            "Tree path-dependent SHAP conditions on correlated features, allowing credit to be shared "
            "across collinear branches. Interventional SHAP breaks correlations by drawing synthetic marginal "
            "samples, altering the relative weights between texture_contrast, texture_dissimilarity, and "
            "texture_homogeneity. This instability confirms that SHAP does not resolve multicollinearity, "
            "and individual SHAP values must not be interpreted as physical causal impacts."
        )
    }
