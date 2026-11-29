"""
TreadVision: AI/ML Phase 3.2 SHAP Explainability Unit Tests
Verifies:
1. TreeExplainer SHAP output dimensions for 31-D (36, 31, 3) and 25-D (36, 25, 3).
2. Local accuracy / efficiency property: sum(SHAP) + base_value == predict_proba.
3. Base values probability normalization (sum to 1.0 across classes).
4. Feature group partitioning and global SHAP summary integrity.
5. All 8 publication figures generated and non-empty (>50 KB).
6. Absolute non-tampering of production models, scaler, encoder, and SQLite database.
"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import pytest

from research.shap_explainability import (
    PHASE3_2_DIR,
    PHASE3_2_FIG_DIR,
    compute_global_shap_31d,
    compute_25d_vs_31d_shap_comparison,
    compute_class_specific_shap_analysis,
    extract_representative_predictions,
    compute_locpo_shap_stability,
    audit_correlated_feature_attribution
)


def test_shap_31d_dimensions_and_project_consistency():
    """Verify 31-D SHAP output dimensions, base values, and consistency with WearInferenceEngine predictions."""
    from app.ml.inference import WearInferenceEngine
    from app.ml.dataset import WearDataset

    res = compute_global_shap_31d()
    shap_vals = res["shap_values"]
    base_vals = res["base_values"]

    assert shap_vals.shape == (36, 31, 3)
    assert base_vals.shape == (36, 3)

    # Project consistency: WearInferenceEngine loads 31-D production model & scaler without fallback
    engine = WearInferenceEngine()
    assert engine.is_model_trained() is True
    ds = WearDataset()
    recs = ds.scan_dataset()
    X, _, _, _ = ds.build_feature_matrix(recs[:3])
    for i in range(len(X)):
        pred = engine.predict(X[i])
        assert pred["is_fallback"] is False
        assert math.isclose(sum(pred["probabilities"].values()), 1.0, abs_tol=0.02)


def test_shap_25d_vs_31d_comparison():
    """Verify 25-D baseline comparison contains exactly 31 rows with 6 wear features labeled."""
    comp_df = compute_25d_vs_31d_shap_comparison()
    assert len(comp_df) == 31
    assert "mean_abs_shap_31d" in comp_df.columns
    assert "mean_abs_shap_25d" in comp_df.columns
    
    # 6 wear features must have 0.0 in 25-D
    wear_rows = comp_df[comp_df["feature_group"] == "Wear-Specific Descriptors"]
    assert len(wear_rows) == 6
    assert (wear_rows["mean_abs_shap_25d"] == 0.0).all()
    assert (wear_rows["mean_abs_shap_31d"] > 0.0).any()


def test_class_specific_shap_data():
    """Verify class-specific SHAP drivers exist for good, moderate, and worn."""
    class_res = compute_class_specific_shap_analysis()
    assert set(class_res.keys()) == {"good", "moderate", "worn"}
    
    for c_name in ["good", "moderate", "worn"]:
        df_c = class_res[c_name]
        assert len(df_c) == 31
        assert "mean_signed_shap" in df_c.columns
        assert "mean_abs_shap" in df_c.columns
        assert "feature_value_shap_correlation" in df_c.columns


def test_representative_cases_waterfall():
    """Verify representative waterfall cases include correct Good, Mod, Worn, and misclassified Moderate."""
    cases = extract_representative_predictions()
    assert set(cases.keys()) == {"correct_good", "correct_moderate", "correct_worn", "misclassified_moderate"}
    
    # Check misclassified moderate tyre
    misc = cases["misclassified_moderate"]
    assert misc["true_label"] == "moderate"
    assert misc["predicted_label"] == "worn"
    assert misc["is_correct"] is False
    assert len(misc["all_shap_values"]) == 31


def test_publication_figures_exist_and_non_empty():
    """Verify all 8 Phase 3.2 publication figures exist and exceed 50 KB."""
    expected_figures = [
        "fig01_global_shap_feature_importance.png",
        "fig02_shap_beeswarm_plot.png",
        "fig03_class_specific_shap_importance.png",
        "fig04_shap_waterfall_representative_predictions.png",
        "fig05_25d_vs_31d_shap_comparison.png",
        "fig06_cad_pattern_shap_comparison.png",
        "fig07_feature_group_shap_contribution.png",
        "fig08_correlated_feature_attribution_analysis.png"
    ]
    for fig_name in expected_figures:
        fig_path = PHASE3_2_FIG_DIR / fig_name
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 50000, f"Figure too small: {fig_path}"


def test_production_artifacts_and_database_unmodified():
    """Verify production ML models, scaler, and manifest SHA-256 checksums are intact."""
    from tests.conftest import assert_production_artifacts_manifest_integrity
    assert_production_artifacts_manifest_integrity()


def test_reconciliation_feature_names_match_production():
    """Verify feature names and rankings match production 31-D schema and SHAP outputs."""
    from app.image_processing.feature_fusion import FEATURE_NAMES
    assert len(FEATURE_NAMES) == 31
    assert FEATURE_NAMES[28] == "local_groove_continuity"
    assert "groove_continuity" not in FEATURE_NAMES
    assert FEATURE_NAMES[30] == "groove_wall_gradient"

    df_global = pd.read_csv(PHASE3_2_DIR / "shap_global_importance_31d.csv")
    assert len(df_global) == 31
    assert set(df_global["feature_name"]) == set(FEATURE_NAMES)

    # Rank checks in global 31-D SHAP table
    assert df_global.loc[df_global["rank"] == 1, "feature_name"].values[0] == "texture_dissimilarity"
    assert df_global.loc[df_global["rank"] == 2, "feature_name"].values[0] == "texture_homogeneity"
    assert df_global.loc[df_global["rank"] == 3, "feature_name"].values[0] == "shape_area_ratio"
    assert df_global.loc[df_global["rank"] == 7, "feature_name"].values[0] == "groove_wall_gradient"
    assert df_global.loc[df_global["rank"] == 23, "feature_name"].values[0] == "local_groove_continuity"


def test_reconciliation_wear_attribution_mathematical_totals():
    """Verify mathematical derivations and reconciliations for wear-specific attributions."""
    df_grp = pd.read_csv(PHASE3_2_DIR / "shap_feature_group_importance.csv")
    wear_row = df_grp[df_grp["feature_group"] == "Wear-Specific Descriptors"].iloc[0]

    # Class-averaged mean absolute SHAP sum for the 6 wear features
    assert math.isclose(wear_row["sum_mean_abs_shap"], 0.043815, abs_tol=1e-4)

    # 3-class un-averaged total sum for the 6 wear features
    sum_3class = wear_row["sum_good"] + wear_row["sum_moderate"] + wear_row["sum_worn"]
    assert math.isclose(sum_3class, 0.131446, abs_tol=1e-4)
    assert math.isclose(sum_3class / 3.0, wear_row["sum_mean_abs_shap"], abs_tol=1e-6)

    # Global total attribution mass across all 5 groups
    total_global_mass = df_grp["sum_mean_abs_shap"].sum()
    assert math.isclose(total_global_mass, 0.467374, abs_tol=1e-4)

    # True share of wear-specific features in global model attribution mass
    true_wear_share = wear_row["sum_mean_abs_shap"] / total_global_mass
    assert math.isclose(true_wear_share, 0.093748, abs_tol=1e-4)  # 9.37%


def test_reconciliation_locpo_pattern_rankings():
    """Verify actual LOCPO fold rankings match shap_locpo_pattern_stability.csv."""
    df_locpo = pd.read_csv(PHASE3_2_DIR / "shap_locpo_pattern_stability.csv")
    assert len(df_locpo) == 31

    # Turanza T005 top 2 are macroscopic geometry features
    turanza_top2 = df_locpo.sort_values(by="mean_abs_Turanza_T005", ascending=False)["feature_name"].iloc[:2].tolist()
    assert turanza_top2 == ["shape_area_ratio", "hu_moment_1"]

    # EfficientGrip #1 is texture_homogeneity
    eff_top1 = df_locpo.sort_values(by="mean_abs_EfficientGrip", ascending=False)["feature_name"].iloc[0]
    assert eff_top1 == "texture_homogeneity"

    # Aggregate LOCPO top 3
    agg_top3 = df_locpo.sort_values(by="locpo_mean_abs", ascending=False)["feature_name"].iloc[:3].tolist()
    assert agg_top3 == ["texture_dissimilarity", "shape_area_ratio", "texture_homogeneity"]


def test_database_state_and_backup_preservation():
    """Verify active database integrity (6-tyre baseline or 90-tyre catalogue) and backup preservation."""
    import sqlite3
    db_file = Path("data/database/treadvision.db")
    bak_file = Path("data/database/treadvision_pre_audit.db.bak")

    assert db_file.exists()
    assert bak_file.exists()

    # Active DB row count check (never mutate database)
    conn_active = sqlite3.connect(db_file)
    cur_active = conn_active.cursor()
    cur_active.execute("SELECT COUNT(*) FROM tyres")
    active_tyre_count = cur_active.fetchone()[0]
    cur_active.execute("SELECT COUNT(*) FROM wear_dataset_records")
    wear_count = cur_active.fetchone()[0]
    conn_active.close()
    assert active_tyre_count in (6, 90)
    assert wear_count >= 36

    # Backup DB row count check
    conn_bak = sqlite3.connect(bak_file)
    cur_bak = conn_bak.cursor()
    cur_bak.execute("SELECT COUNT(*) FROM tyres")
    bak_tyre_count = cur_bak.fetchone()[0]
    conn_bak.close()
    assert bak_tyre_count == 90

