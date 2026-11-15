"""
TreadVision: AI/ML Research & Experimentation Module
Phase 2: Model Benchmarking and Experimental Evaluation Engine

Provides rigorous, scientifically defensible benchmarking:
1. Controlled 25-D baseline vs 31-D enhanced feature comparison.
2. Group-stratified nested cross-validation (StratifiedGroupKFold).
3. Zero-leakage in-fold scaling and hyperparameter tuning using sklearn Pipeline.
4. Comprehensive multi-metric evaluation (Accuracy, Balanced Acc, Macro P/R/F1, Per-Class P/R/F1, Confusion Matrix, 95% CIs).
5. Algorithm comparison across Random Forest, Support Vector Machine, and K-Nearest Neighbours.
6. Decoupled real-world evaluation on TyreNet, Defective & Good Tyres, and Annotated Tyre datasets.
"""
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import os
import json
import time
import math
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, KFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score,
    mean_absolute_error, root_mean_squared_error, r2_score
)

from app.image_processing.feature_fusion import FEATURE_NAMES

DATA_DIR = Path("data")
FEATURES_DIR = DATA_DIR / "features"
SYNTHETIC_FEATURES_PATH = FEATURES_DIR / "synthetic_features_31d.csv"
PUBLIC_FEATURES_PATH = FEATURES_DIR / "public_features_31d.csv"
PUBLIC_MANIFEST_PATH = DATA_DIR / "metadata" / "public_dataset_manifest.csv"

REPORTS_DIR = Path("reports") / "ai_ml" / "phase2"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 25-D baseline features correspond to the first 25 features of FEATURE_NAMES
FEATURE_NAMES_25D = FEATURE_NAMES[:25]
FEATURE_NAMES_31D = FEATURE_NAMES

RANDOM_STATE = 42


def compute_confidence_interval_t(scores: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Compute mean, lower, and upper confidence limits using Student's t-distribution.
    Returns: (mean, ci_lower, ci_upper)
    """
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, mean, mean
    std_err = float(stats.sem(arr))
    t_val = float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1))
    ci_margin = t_val * std_err
    return mean, max(0.0, mean - ci_margin), min(1.0, mean + ci_margin)


def compute_wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Compute Wilson score interval for binomial proportion (e.g. classification accuracy).
    Returns: (proportion, ci_lower, ci_upper)
    """
    if total == 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z = float(stats.norm.ppf((1 + confidence) / 2.0))
    z2 = z ** 2
    denom = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    margin = (z * math.sqrt((p * (1 - p) / total) + (z2 / (4 * total ** 2)))) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def get_search_spaces() -> Dict[str, Dict[str, Any]]:
    """Define hyperparameter grids for RF, SVM, and KNN inside Pipeline."""
    return {
        "rf": {
            "clf__n_estimators": [50, 100, 200],
            "clf__max_depth": [None, 5, 10],
            "clf__min_samples_split": [2, 4],
            "clf__min_samples_leaf": [1, 2],
            "clf__max_features": ["sqrt", "log2"]
        },
        "svm": {
            "clf__C": [0.1, 1.0, 10.0, 100.0],
            "clf__kernel": ["rbf", "linear", "poly"],
            "clf__gamma": ["scale", "auto", 0.01, 0.1]
        },
        "knn": {
            "clf__n_neighbors": [1, 3, 5, 7],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan", "minkowski"]
        }
    }


def get_base_estimator(model_name: str, random_state: int = RANDOM_STATE):
    """Instantiate base classifier with reproducible seed."""
    if model_name == "rf":
        return RandomForestClassifier(random_state=random_state)
    elif model_name == "svm":
        return SVC(probability=True, random_state=random_state)
    elif model_name == "knn":
        return KNeighborsClassifier()
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def load_synthetic_data() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load cached 31-D synthetic features and return metadata, X, y, groups, classes."""
    if not SYNTHETIC_FEATURES_PATH.exists():
        raise FileNotFoundError(f"Synthetic features not found at {SYNTHETIC_FEATURES_PATH}")
    df = pd.read_csv(SYNTHETIC_FEATURES_PATH)
    classes = ["good", "moderate", "worn"]
    label_map = {c: i for i, c in enumerate(classes)}
    y = np.array([label_map[str(lbl).lower()] for lbl in df["original_label"].tolist()], dtype=np.int64)
    groups = np.asarray(df["physical_tyre_id"].tolist())
    X_31d = np.asarray(df[FEATURE_NAMES_31D].values, dtype=np.float64)
    return df, X_31d, y, groups, classes


def run_nested_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    feature_config_name: str,
    n_outer_splits: int = 4,
    n_inner_splits: int = 3,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Execute nested StratifiedGroupKFold cross-validation.
    Outer loop: 4 folds grouped by tyre_id.
    Inner loop: 3 folds for hyperparameter tuning.
    Pipeline: StandardScaler -> Classifier (strictly inside folds).
    """
    param_grid = get_search_spaces()[model_name]
    outer_sgkf = StratifiedGroupKFold(n_splits=n_outer_splits, shuffle=True, random_state=random_state)
    
    outer_fold_metrics = []
    y_true_all = []
    y_pred_all = []
    best_params_list = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(outer_sgkf.split(X, y, groups=groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]
        
        # Verify zero group leakage
        assert len(set(groups_train).intersection(set(groups[test_idx]))) == 0
        
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", get_base_estimator(model_name, random_state=random_state))
        ])
        
        inner_sgkf = StratifiedGroupKFold(n_splits=n_inner_splits, shuffle=True, random_state=random_state)
        grid_search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=inner_sgkf,
            scoring="f1_macro",
            n_jobs=1
        )
        grid_search.fit(X_train, y_train, groups=groups_train)
        best_model = grid_search.best_estimator_
        best_params_list.append(grid_search.best_params_)
        
        y_pred = best_model.predict(X_test)
        
        acc = float(accuracy_score(y_test, y_pred))
        bal_acc = float(balanced_accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        
        outer_fold_metrics.append({
            "fold": fold_idx + 1,
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "precision_macro": prec_macro,
            "recall_macro": rec_macro,
            "f1_macro": f1_macro,
            "best_params": json.dumps(grid_search.best_params_),
            "inner_cv_best_score": float(grid_search.best_score_)
        })
        
        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(y_pred.tolist())
    
    y_true_arr = np.array(y_true_all)
    y_pred_arr = np.array(y_pred_all)
    
    # Overall pooled out-of-fold metrics
    overall_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    overall_bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    overall_prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    overall_rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    overall_f1_macro = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    
    # Per-class metrics
    per_class_f1 = f1_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
    per_class_prec = precision_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
    per_class_rec = recall_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
    cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()
    
    # Fold statistics and Confidence Intervals
    acc_scores = [m["accuracy"] for m in outer_fold_metrics]
    f1_scores = [m["f1_macro"] for m in outer_fold_metrics]
    bal_acc_scores = [m["balanced_accuracy"] for m in outer_fold_metrics]
    
    mean_acc, ci_acc_l, ci_acc_u = compute_confidence_interval_t(acc_scores)
    mean_f1, ci_f1_l, ci_f1_u = compute_confidence_interval_t(f1_scores)
    mean_bal_acc, ci_bal_l, ci_bal_u = compute_confidence_interval_t(bal_acc_scores)
    
    correct_count = int(np.sum(y_true_arr == y_pred_arr))
    wilson_p, wilson_l, wilson_u = compute_wilson_score_interval(correct_count, len(y_true_arr))
    
    return {
        "model_name": model_name,
        "feature_config": feature_config_name,
        "n_features": X.shape[1],
        "outer_fold_metrics": outer_fold_metrics,
        "cv_accuracy_mean": mean_acc,
        "cv_accuracy_std": float(np.std(acc_scores, ddof=1)),
        "cv_accuracy_ci_95": (ci_acc_l, ci_acc_u),
        "cv_f1_macro_mean": mean_f1,
        "cv_f1_macro_std": float(np.std(f1_scores, ddof=1)),
        "cv_f1_macro_ci_95": (ci_f1_l, ci_f1_u),
        "cv_balanced_accuracy_mean": mean_bal_acc,
        "cv_balanced_accuracy_std": float(np.std(bal_acc_scores, ddof=1)),
        "cv_balanced_accuracy_ci_95": (ci_bal_l, ci_bal_u),
        "oof_accuracy": overall_acc,
        "oof_wilson_ci_95": (wilson_l, wilson_u),
        "oof_balanced_accuracy": overall_bal_acc,
        "oof_precision_macro": overall_prec_macro,
        "oof_recall_macro": overall_rec_macro,
        "oof_f1_macro": overall_f1_macro,
        "per_class_f1": {
            "good": float(per_class_f1[0]),
            "moderate": float(per_class_f1[1]),
            "worn": float(per_class_f1[2])
        },
        "per_class_precision": {
            "good": float(per_class_prec[0]),
            "moderate": float(per_class_prec[1]),
            "worn": float(per_class_prec[2])
        },
        "per_class_recall": {
            "good": float(per_class_rec[0]),
            "moderate": float(per_class_rec[1]),
            "worn": float(per_class_rec[2])
        },
        "confusion_matrix": cm,
        "y_true": y_true_arr.tolist(),
        "y_pred": y_pred_arr.tolist(),
        "best_hyperparameters_per_fold": best_params_list
    }


def evaluate_fixed_heldout_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    feature_config_name: str,
    held_out_tyres: List[str] = ["tyre_g04", "tyre_m02", "tyre_w03"]
) -> Dict[str, Any]:
    """
    Evaluate model on the exact historical held-out test split (tyre_g04, tyre_m02, tyre_w03).
    Trains on remaining 27 samples with hyperparameter search, tests on 9 held-out samples.
    """
    test_mask = np.isin(groups, held_out_tyres)
    train_mask = ~test_mask
    
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    groups_train = groups[train_mask]
    
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", get_base_estimator(model_name, random_state=RANDOM_STATE))
    ])
    
    inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    param_grid = get_search_spaces()[model_name]
    grid = GridSearchCV(pipe, param_grid, cv=inner_sgkf, scoring="f1_macro", n_jobs=1)
    grid.fit(X_train, y_train, groups=groups_train)
    
    best_pipe = grid.best_estimator_
    y_pred = best_pipe.predict(X_test)
    
    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()
    
    correct_count = int(np.sum(y_test == y_pred))
    wilson_p, wilson_l, wilson_u = compute_wilson_score_interval(correct_count, len(y_test))
    
    return {
        "model_name": model_name,
        "feature_config": feature_config_name,
        "heldout_accuracy": acc,
        "heldout_wilson_ci_95": (wilson_l, wilson_u),
        "heldout_balanced_accuracy": bal_acc,
        "heldout_precision_macro": prec_macro,
        "heldout_recall_macro": rec_macro,
        "heldout_f1_macro": f1_macro,
        "confusion_matrix": cm,
        "best_params": grid.best_params_,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test))
    }


def run_synthetic_benchmarks() -> Dict[str, Any]:
    """Execute complete 25-D vs 31-D comparison across RF, SVM, and KNN."""
    df, X_31d, y, groups, classes = load_synthetic_data()
    X_25d = X_31d[:, :25]
    
    configs = [
        ("25-D Baseline", X_25d),
        ("31-D Enhanced", X_31d)
    ]
    models = ["rf", "svm", "knn"]
    
    nested_results = []
    heldout_results = []
    cv_fold_rows = []
    hyperparam_rows = []
    
    for cfg_name, X_mat in configs:
        for m_name in models:
            print(f"Running nested CV for {m_name.upper()} under {cfg_name}...")
            res_nested = run_nested_group_cv(X_mat, y, groups, m_name, cfg_name)
            nested_results.append(res_nested)
            
            for f_metric in res_nested["outer_fold_metrics"]:
                cv_fold_rows.append({
                    "model": m_name,
                    "feature_config": cfg_name,
                    "fold": f_metric["fold"],
                    "accuracy": f_metric["accuracy"],
                    "balanced_accuracy": f_metric["balanced_accuracy"],
                    "precision_macro": f_metric["precision_macro"],
                    "recall_macro": f_metric["recall_macro"],
                    "f1_macro": f_metric["f1_macro"],
                    "inner_cv_best_score": f_metric["inner_cv_best_score"],
                    "best_params": f_metric["best_params"]
                })
            
            for f_idx, params in enumerate(res_nested["best_hyperparameters_per_fold"]):
                hyperparam_rows.append({
                    "model": m_name,
                    "feature_config": cfg_name,
                    "fold": f_idx + 1,
                    **params
                })
            
            print(f"Running held-out evaluation for {m_name.upper()} under {cfg_name}...")
            res_heldout = evaluate_fixed_heldout_split(X_mat, y, groups, m_name, cfg_name)
            heldout_results.append(res_heldout)
            
    return {
        "nested_results": nested_results,
        "heldout_results": heldout_results,
        "cv_fold_rows": cv_fold_rows,
        "hyperparam_rows": hyperparam_rows,
        "classes": classes
    }


def run_real_world_binary_defect_benchmark(
    dataset_name: str,
    feature_config: str = "31-D",
    random_state: int = RANDOM_STATE
) -> List[Dict[str, Any]]:
    """
    Run decoupled binary defect evaluation on public datasets (TyreNet or Defective & Good Tyres).
    Uses 5-Fold StratifiedKFold inside Pipeline (StandardScaler -> Classifier).
    """
    if not PUBLIC_FEATURES_PATH.exists():
        raise FileNotFoundError(f"Public features not found at {PUBLIC_FEATURES_PATH}")
    df_pub = pd.read_csv(PUBLIC_FEATURES_PATH)
    sub = df_pub[df_pub["dataset_name"] == dataset_name].copy()
    
    if len(sub) == 0:
        raise ValueError(f"No records found for dataset: {dataset_name}")
        
    labels = sub["original_label"].astype(str).str.lower().tolist()
    y = np.array([1 if "defect" in lbl else 0 for lbl in labels], dtype=np.int64)
    
    feat_cols = FEATURE_NAMES_25D if feature_config == "25-D" else FEATURE_NAMES_31D
    X = np.asarray(sub[feat_cols].values, dtype=np.float64)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    models = {
        "rf": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state),
        "svm": SVC(C=10.0, kernel="rbf", probability=True, random_state=random_state),
        "knn": KNeighborsClassifier(n_neighbors=5, weights="distance")
    }
    
    results = []
    for m_name, clf in models.items():
        acc_list, bal_acc_list, f1_list, auc_list = [], [], [], []
        y_true_all, y_pred_all = [], []
        
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
            pipe.fit(X_tr, y_tr)
            
            y_pred = pipe.predict(X_te)
            y_proba = pipe.predict_proba(X_te)[:, 1] if hasattr(pipe, "predict_proba") else y_pred
            
            acc_list.append(float(accuracy_score(y_te, y_pred)))
            bal_acc_list.append(float(balanced_accuracy_score(y_te, y_pred)))
            f1_list.append(float(f1_score(y_te, y_pred, average="macro", zero_division=0)))
            try:
                auc_list.append(float(roc_auc_score(y_te, y_proba)))
            except Exception:
                auc_list.append(0.5)
                
            y_true_all.extend(y_te.tolist())
            y_pred_all.extend(y_pred.tolist())
            
        results.append({
            "dataset_name": dataset_name,
            "feature_config": feature_config,
            "model": m_name,
            "samples": len(y),
            "accuracy_mean": float(np.mean(acc_list)),
            "accuracy_std": float(np.std(acc_list, ddof=1)),
            "balanced_accuracy_mean": float(np.mean(bal_acc_list)),
            "balanced_accuracy_std": float(np.std(bal_acc_list, ddof=1)),
            "f1_macro_mean": float(np.mean(f1_list)),
            "f1_macro_std": float(np.std(f1_list, ddof=1)),
            "roc_auc_mean": float(np.mean(auc_list)),
            "roc_auc_std": float(np.std(auc_list, ddof=1)),
            "confusion_matrix": confusion_matrix(y_true_all, y_pred_all).tolist()
        })
    return results


def run_real_world_mileage_regression(
    feature_config: str = "31-D",
    random_state: int = RANDOM_STATE
) -> List[Dict[str, Any]]:
    """
    Run continuous mileage prediction on Annotated Tyre Image Dataset (N = 445).
    Evaluates Ridge, Random Forest Regressor, and SVR under 5-fold cross-validation.
    """
    if not PUBLIC_FEATURES_PATH.exists():
        raise FileNotFoundError(f"Public features not found at {PUBLIC_FEATURES_PATH}")
    df_pub = pd.read_csv(PUBLIC_FEATURES_PATH)
    sub = df_pub[df_pub["dataset_name"] == "Annotated Tyre Image Dataset"].copy()
    
    # Extract mileage from original_label
    mileages = []
    for lbl in sub["original_label"].tolist():
        # Match digits in label
        clean_digits = "".join([c for c in str(lbl) if c.isdigit()])
        mileages.append(float(clean_digits) if clean_digits else np.nan)
        
    sub["mileage"] = mileages
    sub = sub.dropna(subset=["mileage"])
    y = np.asarray(sub["mileage"].values, dtype=np.float64)
    
    feat_cols = FEATURE_NAMES_25D if feature_config == "25-D" else FEATURE_NAMES_31D
    X = np.asarray(sub[feat_cols].values, dtype=np.float64)
    
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    regressors = {
        "ridge": Ridge(alpha=10.0),
        "rf_regressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state),
        "svr": SVR(C=1000.0, epsilon=1000.0)
    }
    
    results = []
    for reg_name, reg in regressors.items():
        r2_list, mae_list, rmse_list = [], [], []
        y_true_all, y_pred_all = [], []
        
        for train_idx, test_idx in kf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            
            pipe = Pipeline([("scaler", StandardScaler()), ("reg", reg)])
            pipe.fit(X_tr, y_tr)
            
            y_pred = pipe.predict(X_te)
            
            r2_list.append(float(r2_score(y_te, y_pred)))
            mae_list.append(float(mean_absolute_error(y_te, y_pred)))
            rmse_list.append(float(root_mean_squared_error(y_te, y_pred)))
            
            y_true_all.extend(y_te.tolist())
            y_pred_all.extend(y_pred.tolist())
            
        results.append({
            "dataset_name": "Annotated Tyre Image Dataset",
            "feature_config": feature_config,
            "model": reg_name,
            "samples": len(y),
            "r2_mean": float(np.mean(r2_list)),
            "r2_std": float(np.std(r2_list, ddof=1)),
            "mae_km_mean": float(np.mean(mae_list)),
            "mae_km_std": float(np.std(mae_list, ddof=1)),
            "rmse_km_mean": float(np.mean(rmse_list)),
            "rmse_km_std": float(np.std(rmse_list, ddof=1)),
            "y_true": y_true_all,
            "y_pred": y_pred_all
        })
    return results
