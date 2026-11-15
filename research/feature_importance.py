"""
TreadVision: AI/ML Phase 3.1 Feature Importance & Model Interpretability Engine

Provides rigorous scientific implementations for:
1. Random Forest Mean Decrease in Impurity (MDI) across 25-D and 31-D representations.
2. Cross-validated held-out Permutation Importance on StratifiedGroupKFold splits.
3. Grouped Permutation Importance to quantify multi-feature group contributions and collinear redundancy.
4. Cross-model importance comparisons across Random Forest, Linear SVM, and KNN.
5. Leave-One-CAD-Pattern-Out (LOCPO) pattern-level importance stability analysis.
6. Pairwise and One-vs-Rest class-specific feature contribution analysis (Good vs Mod, Mod vs Worn, Good vs Worn).
7. External canonical real-world validation on Defective & Good Tyres (N = 1,828).
"""
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

from app.image_processing.feature_fusion import FEATURE_NAMES

DATA_DIR = Path("data")
FEATURES_DIR = DATA_DIR / "features"
SYNTHETIC_FEATURES_PATH = FEATURES_DIR / "synthetic_features_31d.csv"
PUBLIC_FEATURES_PATH = FEATURES_DIR / "public_features_31d.csv"
CANONICAL_MANIFEST_PATH = Path("reports/ai_ml/phase2_audit/canonical_public_manifest.csv")

PHASE3_DIR = Path("reports") / "ai_ml" / "phase3" / "phase3_1"
PHASE3_FIG_DIR = PHASE3_DIR / "figures"
PHASE3_DIR.mkdir(parents=True, exist_ok=True)
PHASE3_FIG_DIR.mkdir(parents=True, exist_ok=True)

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
        "edge_total_density",
        "edge_horiz_density",
        "edge_vert_density",
        "edge_orient_mean",
        "edge_orient_std"
    ],
    "GLCM Texture Descriptors": [
        "texture_contrast",
        "texture_dissimilarity",
        "texture_homogeneity",
        "texture_energy",
        "texture_correlation",
        "texture_asm"
    ],
    "Morphological Shape Descriptors": [
        "shape_area_ratio",
        "shape_perimeter_ratio",
        "shape_aspect_ratio",
        "shape_extent",
        "shape_solidity",
        "shape_circularity",
        "shape_equiv_diameter"
    ],
    "Hu Invariant Moments": [
        "hu_moment_1",
        "hu_moment_2",
        "hu_moment_3",
        "hu_moment_4",
        "hu_moment_5",
        "hu_moment_6",
        "hu_moment_7"
    ],
    "Wear-Specific Descriptors": [
        "groove_to_land_contrast",
        "groove_visibility_ratio",
        "sipe_visibility_freq",
        "local_groove_continuity",
        "local_texture_contrast",
        "groove_wall_gradient"
    ]
}

FEATURE_TO_GROUP = {}
for grp, f_list in FEATURE_GROUPS.items():
    for f in f_list:
        FEATURE_TO_GROUP[f] = grp


# ==============================================================================
# DATA LOADERS
# ==============================================================================

def load_synthetic_data() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load cached 31-D synthetic features and return df, X_31d, y, groups, classes."""
    df = pd.read_csv(SYNTHETIC_FEATURES_PATH)
    classes = ["good", "moderate", "worn"]
    label_map = {c: i for i, c in enumerate(classes)}
    y = np.array([label_map[str(lbl).lower()] for lbl in df["original_label"].tolist()], dtype=np.int64)
    groups = np.asarray(df["physical_tyre_id"].tolist())
    X_31d = np.asarray(df[FEATURE_NAMES_31D].values, dtype=np.float64)
    return df, X_31d, y, groups, classes


def load_canonical_defective_good_data() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load canonical real-world Defective & Good Tyres dataset (N = 1,828)."""
    df_canon = pd.read_csv(CANONICAL_MANIFEST_PATH)
    canon_ids = set(df_canon["image_id"])
    df_feat = pd.read_csv(PUBLIC_FEATURES_PATH)
    
    sub = df_feat[
        df_feat["image_id"].isin(canon_ids) &
        (df_feat["dataset_name"] == "Digital Images of Defective and Good Condition Tyres")
    ].copy().reset_index(drop=True)
    
    label_map = {"good": 0, "defective": 1}
    y = np.array([label_map[str(lbl).lower()] for lbl in sub["original_label"]], dtype=np.int64)
    X_31d = np.asarray(sub[FEATURE_NAMES_31D].values, dtype=np.float64)
    return sub, X_31d, y


# ==============================================================================
# EXPERIMENT A: RANDOM FOREST IMPURITY IMPORTANCE (MDI)
# ==============================================================================

def compute_rf_impurity_importance(
    n_splits: int = 4,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Compute Random Forest Mean Decrease in Impurity (MDI) across 4-fold StratifiedGroupKFold.
    Evaluates both 25-D baseline and 31-D enhanced representations.
    Returns per-feature and per-group summary metrics.
    """
    df, X_all, y, groups, classes = load_synthetic_data()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    results = {}
    for cfg_name, feat_cols in [("25-D Baseline", FEATURE_NAMES_25D), ("31-D Enhanced", FEATURE_NAMES_31D)]:
        X = df[feat_cols].values.astype(np.float64)
        fold_importances = []
        
        for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups=groups)):
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features="sqrt",
                random_state=random_state + fold
            )
            rf.fit(X[tr_idx], y[tr_idx])
            fold_importances.append(rf.feature_importances_)
            
        fold_importances = np.array(fold_importances)  # (n_splits, n_features)
        mean_imp = np.mean(fold_importances, axis=0)
        std_imp = np.std(fold_importances, axis=0, ddof=1)
        
        feature_df = pd.DataFrame({
            "feature_name": feat_cols,
            "feature_group": [FEATURE_TO_GROUP[f] for f in feat_cols],
            "importance_mean": mean_imp,
            "importance_std": std_imp
        }).sort_values(by="importance_mean", ascending=False).reset_index(drop=True)
        feature_df["rank"] = range(1, len(feature_df) + 1)
        
        # Aggregate by feature group
        group_records = []
        for grp, grp_df in feature_df.groupby("feature_group"):
            group_records.append({
                "feature_group": grp,
                "feature_count": len(grp_df),
                "sum_importance": float(grp_df["importance_mean"].sum()),
                "mean_importance_per_feature": float(grp_df["importance_mean"].mean())
            })
        group_df = pd.DataFrame(group_records).sort_values(by="sum_importance", ascending=False).reset_index(drop=True)
        
        results[cfg_name] = {
            "feature_importance": feature_df,
            "group_importance": group_df,
            "fold_matrix": fold_importances
        }
        
    return results


# ==============================================================================
# EXPERIMENT B: HELD-OUT PERMUTATION IMPORTANCE
# ==============================================================================

def compute_heldout_permutation_importance(
    n_splits: int = 4,
    n_repeats: int = 20,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Compute strictly held-out permutation importance using 4-fold StratifiedGroupKFold.
    Pipeline: StandardScaler -> RandomForestClassifier (trained on fold train, permuted on fold test).
    Evaluates both 25-D and 31-D representations. Preserves negative importance values.
    """
    df, X_all, y, groups, classes = load_synthetic_data()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    results = {}
    for cfg_name, feat_cols in [("25-D Baseline", FEATURE_NAMES_25D), ("31-D Enhanced", FEATURE_NAMES_31D)]:
        X = df[feat_cols].values.astype(np.float64)
        n_features = len(feat_cols)
        fold_perm_means = []  # shape: (n_splits, n_features)
        
        for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups=groups)):
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X[tr_idx])
            X_te_scaled = scaler.transform(X[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]
            
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features="sqrt",
                random_state=random_state + fold
            )
            clf.fit(X_tr_scaled, y_tr)
            
            baseline_score = float(f1_score(y_te, clf.predict(X_te_scaled), average="macro"))
            
            feature_drops = np.zeros((n_features, n_repeats), dtype=np.float64)
            rng = np.random.RandomState(random_state + fold * 100)
            
            for f_idx in range(n_features):
                for r in range(n_repeats):
                    X_perm = X_te_scaled.copy()
                    perm_order = rng.permutation(len(X_te_scaled))
                    X_perm[:, f_idx] = X_perm[perm_order, f_idx]
                    perm_score = float(f1_score(y_te, clf.predict(X_perm), average="macro"))
                    feature_drops[f_idx, r] = baseline_score - perm_score
                    
            fold_perm_means.append(np.mean(feature_drops, axis=1))
            
        fold_perm_means = np.array(fold_perm_means)  # (n_splits, n_features)
        mean_drops = np.mean(fold_perm_means, axis=0)
        std_drops = np.std(fold_perm_means, axis=0, ddof=1)
        
        feature_df = pd.DataFrame({
            "feature_name": feat_cols,
            "feature_group": [FEATURE_TO_GROUP[f] for f in feat_cols],
            "perm_importance_mean": mean_drops,
            "perm_importance_std": std_drops
        }).sort_values(by="perm_importance_mean", ascending=False).reset_index(drop=True)
        feature_df["rank"] = range(1, len(feature_df) + 1)
        
        results[cfg_name] = {
            "feature_importance": feature_df,
            "fold_matrix": fold_perm_means
        }
        
    return results


# ==============================================================================
# EXPERIMENT C: FEATURE-GROUP CONTRIBUTION (GROUPED PERMUTATION IMPORTANCE)
# ==============================================================================

def compute_grouped_permutation_importance(
    n_splits: int = 4,
    n_repeats: int = 20,
    random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """
    Calculate aggregate contribution of each feature group by JOINTLY permuting
    all features within that group on held-out test data.
    Compares joint group permutation drop against sum of individual feature drops.
    """
    df, X_all, y, groups, classes = load_synthetic_data()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    feat_cols = FEATURE_NAMES_31D
    X = df[feat_cols].values.astype(np.float64)
    
    group_names = list(FEATURE_GROUPS.keys())
    group_indices = {
        grp: [feat_cols.index(f) for f in f_list]
        for grp, f_list in FEATURE_GROUPS.items()
    }
    
    fold_group_drops = {grp: [] for grp in group_names}
    fold_sum_individual_drops = {grp: [] for grp in group_names}
    
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=random_state + fold
        )
        clf.fit(X_tr, y_tr)
        baseline_score = float(f1_score(y_te, clf.predict(X_te), average="macro"))
        
        rng = np.random.RandomState(random_state + fold * 200)
        
        # 1. Joint group permutation
        for grp in group_names:
            cols = group_indices[grp]
            drops = []
            for r in range(n_repeats):
                X_perm = X_te.copy()
                perm_order = rng.permutation(len(X_te))
                X_perm[:, cols] = X_perm[perm_order][:, cols]
                p_score = float(f1_score(y_te, clf.predict(X_perm), average="macro"))
                drops.append(baseline_score - p_score)
            fold_group_drops[grp].append(np.mean(drops))
            
        # 2. Individual feature permutation within each group
        for grp in group_names:
            cols = group_indices[grp]
            indiv_sum = 0.0
            for c in cols:
                drops = []
                for r in range(n_repeats):
                    X_perm = X_te.copy()
                    perm_order = rng.permutation(len(X_te))
                    X_perm[:, c] = X_perm[perm_order, c]
                    p_score = float(f1_score(y_te, clf.predict(X_perm), average="macro"))
                    drops.append(baseline_score - p_score)
                indiv_sum += np.mean(drops)
            fold_sum_individual_drops[grp].append(indiv_sum)
            
    summary_rows = []
    for grp in group_names:
        grp_mean = float(np.mean(fold_group_drops[grp]))
        grp_std = float(np.std(fold_group_drops[grp], ddof=1))
        indiv_sum_mean = float(np.mean(fold_sum_individual_drops[grp]))
        indiv_sum_std = float(np.std(fold_sum_individual_drops[grp], ddof=1))
        # Redundancy / synergy ratio: grouped drop vs sum of individual drops
        # If grouped drop > sum of individual drops -> synergy
        # If grouped drop < sum of individual drops -> redundancy / feature masking
        ratio = grp_mean / indiv_sum_mean if indiv_sum_mean > 1e-6 else 1.0
        
        summary_rows.append({
            "feature_group": grp,
            "feature_count": len(group_indices[grp]),
            "grouped_perm_importance_mean": grp_mean,
            "grouped_perm_importance_std": grp_std,
            "sum_individual_perm_mean": indiv_sum_mean,
            "sum_individual_perm_std": indiv_sum_std,
            "redundancy_ratio": ratio,
            "group_nature": "Synergistic" if ratio > 1.15 else ("Redundant / Collinear" if ratio < 0.85 else "Additive")
        })
        
    return pd.DataFrame(summary_rows).sort_values(by="grouped_perm_importance_mean", ascending=False).reset_index(drop=True)


# ==============================================================================
# EXPERIMENT D: CROSS-MODEL IMPORTANCE COMPARISON (RF, SVM, KNN)
# ==============================================================================

def compute_cross_model_comparison(
    n_splits: int = 4,
    n_repeats: int = 20,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Compare feature importance profiles across Random Forest, Linear SVM, and KNN.
    - RF: Impurity importance and held-out permutation importance.
    - Linear SVM: Standardized coefficient magnitudes (|w_c|) and held-out permutation importance.
    - KNN: Held-out permutation importance only.
    Calculates Spearman rank correlations across all metrics.
    """
    df, X_all, y, groups, classes = load_synthetic_data()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    feat_cols = FEATURE_NAMES_31D
    X = df[feat_cols].values.astype(np.float64)
    n_features = len(feat_cols)
    
    models = {
        "rf": RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", random_state=random_state),
        "svm": SVC(kernel="linear", C=1.0, random_state=random_state),
        "knn": KNeighborsClassifier(n_neighbors=3, metric="manhattan")
    }
    
    perm_drops_by_model = {m: [] for m in models}
    rf_mdi_folds = []
    svm_coef_folds = []
    
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        # 1. Fit RF
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=random_state + fold)
        rf.fit(X_tr, y_tr)
        rf_mdi_folds.append(rf.feature_importances_)
        
        # 2. Fit Linear SVM
        svm = SVC(kernel="linear", C=1.0, random_state=random_state + fold)
        svm.fit(X_tr, y_tr)
        # Average absolute standardized weight across the 3 classes
        mean_abs_coef = np.mean(np.abs(svm.coef_), axis=0)  # shape: (n_features,)
        svm_coef_folds.append(mean_abs_coef)
        
        # 3. Fit KNN
        knn = KNeighborsClassifier(n_neighbors=3, metric="manhattan")
        knn.fit(X_tr, y_tr)
        
        fitted_models = {"rf": rf, "svm": svm, "knn": knn}
        rng = np.random.RandomState(random_state + fold * 300)
        
        for m_name, clf in fitted_models.items():
            baseline_score = float(f1_score(y_te, clf.predict(X_te), average="macro"))
            drops = np.zeros((n_features, n_repeats), dtype=np.float64)
            for f_idx in range(n_features):
                for r in range(n_repeats):
                    X_p = X_te.copy()
                    perm_idx = rng.permutation(len(X_te))
                    X_p[:, f_idx] = X_p[perm_idx, f_idx]
                    p_score = float(f1_score(y_te, clf.predict(X_p), average="macro"))
                    drops[f_idx, r] = baseline_score - p_score
            perm_drops_by_model[m_name].append(np.mean(drops, axis=1))
            
    # Compile summary table
    df_comp = pd.DataFrame({"feature_name": feat_cols, "feature_group": [FEATURE_TO_GROUP[f] for f in feat_cols]})
    df_comp["rf_mdi_mean"] = np.mean(rf_mdi_folds, axis=0)
    df_comp["rf_perm_mean"] = np.mean(perm_drops_by_model["rf"], axis=0)
    df_comp["svm_coef_mean"] = np.mean(svm_coef_folds, axis=0)
    df_comp["svm_perm_mean"] = np.mean(perm_drops_by_model["svm"], axis=0)
    df_comp["knn_perm_mean"] = np.mean(perm_drops_by_model["knn"], axis=0)
    
    # Ranks (1 = highest importance)
    df_comp["rf_mdi_rank"] = df_comp["rf_mdi_mean"].rank(ascending=False).astype(int)
    df_comp["rf_perm_rank"] = df_comp["rf_perm_mean"].rank(ascending=False).astype(int)
    df_comp["svm_coef_rank"] = df_comp["svm_coef_mean"].rank(ascending=False).astype(int)
    df_comp["svm_perm_rank"] = df_comp["svm_perm_mean"].rank(ascending=False).astype(int)
    df_comp["knn_perm_rank"] = df_comp["knn_perm_mean"].rank(ascending=False).astype(int)
    
    # Spearman rank correlation matrix
    rank_cols = ["rf_mdi_rank", "rf_perm_rank", "svm_coef_rank", "svm_perm_rank", "knn_perm_rank"]
    corr_matrix = pd.DataFrame(index=rank_cols, columns=rank_cols, dtype=float)
    p_matrix = pd.DataFrame(index=rank_cols, columns=rank_cols, dtype=float)
    
    for c1 in rank_cols:
        for c2 in rank_cols:
            rho, pval = spearmanr(df_comp[c1], df_comp[c2])
            corr_matrix.loc[c1, c2] = float(rho)
            p_matrix.loc[c1, c2] = float(pval)
            
    return {
        "comparison_table": df_comp.sort_values(by="rf_perm_mean", ascending=False).reset_index(drop=True),
        "rank_correlation_matrix": corr_matrix,
        "rank_pvalue_matrix": p_matrix
    }


# ==============================================================================
# EXPERIMENT E: LOCPO PATTERN-LEVEL IMPORTANCE STABILITY
# ==============================================================================

def compute_locpo_importance_stability(
    n_repeats: int = 20,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Evaluate feature permutation importance under Leave-One-CAD-Pattern-Out (LOCPO).
    4 Folds corresponding to the 4 master CAD patterns:
    Primacy 4, PremiumContact 6, Turanza T005, EfficientGrip.
    Evaluates whether feature rankings shift when testing on an unseen geometric pattern.
    """
    df, X_all, y, groups, classes = load_synthetic_data()
    df["cad_pattern"] = df["physical_tyre_id"].map(CAD_PATTERN_MAP)
    patterns = ["Primacy 4", "PremiumContact 6", "Turanza T005", "EfficientGrip"]
    feat_cols = FEATURE_NAMES_31D
    n_features = len(feat_cols)
    
    locpo_drops_by_pattern = {}
    
    for pat_held_out in patterns:
        te_mask = (df["cad_pattern"] == pat_held_out).values
        tr_mask = ~te_mask
        
        X_tr = df.loc[tr_mask, feat_cols].values.astype(np.float64)
        y_tr = y[tr_mask]
        X_te = df.loc[te_mask, feat_cols].values.astype(np.float64)
        y_te = y[te_mask]
        
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=random_state)
        clf.fit(X_tr_s, y_tr)
        
        base_score = float(f1_score(y_te, clf.predict(X_te_s), average="macro"))
        rng = np.random.RandomState(random_state + len(pat_held_out))
        
        drops = np.zeros(n_features, dtype=np.float64)
        for f_idx in range(n_features):
            rep_drops = []
            for r in range(n_repeats):
                X_p = X_te_s.copy()
                perm = rng.permutation(len(X_te_s))
                X_p[:, f_idx] = X_p[perm, f_idx]
                p_score = float(f1_score(y_te, clf.predict(X_p), average="macro"))
                rep_drops.append(base_score - p_score)
            drops[f_idx] = np.mean(rep_drops)
            
        locpo_drops_by_pattern[pat_held_out] = drops
        
    df_locpo = pd.DataFrame({"feature_name": feat_cols, "feature_group": [FEATURE_TO_GROUP[f] for f in feat_cols]})
    for pat in patterns:
        df_locpo[f"drop_{pat.replace(' ', '_')}"] = locpo_drops_by_pattern[pat]
        
    pattern_cols = [f"drop_{pat.replace(' ', '_')}" for pat in patterns]
    df_locpo["locpo_mean"] = df_locpo[pattern_cols].mean(axis=1)
    df_locpo["locpo_std"] = df_locpo[pattern_cols].std(axis=1, ddof=1)
    df_locpo["stability_cv"] = df_locpo["locpo_std"] / (np.abs(df_locpo["locpo_mean"]) + 1e-5)
    
    return {
        "locpo_table": df_locpo.sort_values(by="locpo_mean", ascending=False).reset_index(drop=True),
        "patterns": patterns
    }


# ==============================================================================
# EXPERIMENT F: CLASS-SPECIFIC FEATURE CONTRIBUTION (GOOD, MODERATE, WORN)
# ==============================================================================

def compute_class_specific_importance(
    n_splits: int = 4,
    n_repeats: int = 20,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Investigate feature contributions for pairwise boundaries:
    - Good vs Moderate (Wear onset)
    - Moderate vs Worn (Critical safety threshold)
    - Good vs Worn (Extreme divergence)
    Also computes Linear SVM class-specific OvR weights.
    """
    df, X_all, y, groups, classes = load_synthetic_data()
    feat_cols = FEATURE_NAMES_31D
    
    pairwise_contrasts = [
        ("Good vs Moderate", [0, 1]),
        ("Moderate vs Worn", [1, 2]),
        ("Good vs Worn", [0, 2])
    ]
    
    pairwise_results = {}
    
    for contrast_name, class_pair in pairwise_contrasts:
        mask = np.isin(y, class_pair)
        sub_df = df[mask].reset_index(drop=True)
        sub_X = sub_df[feat_cols].values.astype(np.float64)
        sub_y_raw = y[mask]
        sub_y = (sub_y_raw == class_pair[1]).astype(np.int64)  # binary: 0 vs 1
        sub_groups = groups[mask]
        
        # 4-fold group CV
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        fold_drops = []
        
        for fold, (tr_idx, te_idx) in enumerate(sgkf.split(sub_X, sub_y, groups=sub_groups)):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(sub_X[tr_idx])
            X_te = scaler.transform(sub_X[te_idx])
            y_tr, y_te = sub_y[tr_idx], sub_y[te_idx]
            
            clf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=random_state + fold)
            clf.fit(X_tr, y_tr)
            base_acc = float(balanced_accuracy_score(y_te, clf.predict(X_te)))
            
            rng = np.random.RandomState(random_state + fold * 400)
            drops = np.zeros(len(feat_cols), dtype=np.float64)
            for f_idx in range(len(feat_cols)):
                r_drops = []
                for r in range(n_repeats):
                    X_p = X_te.copy()
                    perm = rng.permutation(len(X_te))
                    X_p[:, f_idx] = X_p[perm, f_idx]
                    p_acc = float(balanced_accuracy_score(y_te, clf.predict(X_p)))
                    r_drops.append(base_acc - p_acc)
                drops[f_idx] = np.mean(r_drops)
            fold_drops.append(drops)
            
        mean_drops = np.mean(fold_drops, axis=0)
        pairwise_results[contrast_name] = mean_drops
        
    df_pairwise = pd.DataFrame({
        "feature_name": feat_cols,
        "feature_group": [FEATURE_TO_GROUP[f] for f in feat_cols],
        "drop_good_vs_moderate": pairwise_results["Good vs Moderate"],
        "drop_moderate_vs_worn": pairwise_results["Moderate vs Worn"],
        "drop_good_vs_worn": pairwise_results["Good vs Worn"]
    })
    
    # Also fit multiclass Linear SVM on scaled full synthetic dataset to extract OvR coefficients
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)
    svm = SVC(kernel="linear", C=1.0, random_state=random_state)
    svm.fit(X_scaled, y)
    
    # svm.coef_ has shape (3, 31) for 3-class One-vs-Rest / One-vs-One
    df_pairwise["svm_coef_good"] = svm.coef_[0]
    df_pairwise["svm_coef_moderate"] = svm.coef_[1]
    df_pairwise["svm_coef_worn"] = svm.coef_[2]
    
    return {
        "pairwise_table": df_pairwise.sort_values(by="drop_moderate_vs_worn", ascending=False).reset_index(drop=True)
    }


# ==============================================================================
# EXPERIMENT G: CANONICAL REAL-WORLD DATASET VALIDATION (N = 1,828)
# ==============================================================================

def compute_canonical_real_world_importance(
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Validate feature importance on the real-world canonical dataset
    Digital Images of Defective and Good Condition Tyres (N = 1,828).
    Evaluates 25-D vs 31-D held-out permutation drops and RF MDI.
    """
    sub_df, X_31d, y = load_canonical_defective_good_data()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    results = {}
    for cfg_name, feat_cols in [("25-D Baseline", FEATURE_NAMES_25D), ("31-D Enhanced", FEATURE_NAMES_31D)]:
        X = sub_df[feat_cols].values.astype(np.float64)
        n_features = len(feat_cols)
        
        fold_mdi = []
        fold_perm = []
        
        for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_te = scaler.transform(X[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]
            
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features="sqrt",
                random_state=random_state + fold
            )
            clf.fit(X_tr, y_tr)
            fold_mdi.append(clf.feature_importances_)
            
            base_score = float(f1_score(y_te, clf.predict(X_te), average="macro"))
            rng = np.random.RandomState(random_state + fold * 500)
            drops = np.zeros(n_features, dtype=np.float64)
            for f_idx in range(n_features):
                r_drops = []
                for r in range(n_repeats):
                    X_p = X_te.copy()
                    perm = rng.permutation(len(X_te))
                    X_p[:, f_idx] = X_p[perm, f_idx]
                    p_score = float(f1_score(y_te, clf.predict(X_p), average="macro"))
                    r_drops.append(base_score - p_score)
                drops[f_idx] = np.mean(r_drops)
            fold_perm.append(drops)
            
        feature_df = pd.DataFrame({
            "feature_name": feat_cols,
            "feature_group": [FEATURE_TO_GROUP[f] for f in feat_cols],
            "real_mdi_mean": np.mean(fold_mdi, axis=0),
            "real_mdi_std": np.std(fold_mdi, axis=0, ddof=1),
            "real_perm_mean": np.mean(fold_perm, axis=0),
            "real_perm_std": np.std(fold_perm, axis=0, ddof=1)
        }).sort_values(by="real_perm_mean", ascending=False).reset_index(drop=True)
        feature_df["rank"] = range(1, len(feature_df) + 1)
        
        results[cfg_name] = feature_df
        
    return results
