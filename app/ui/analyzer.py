"""
TreadVision: Module 1 — Tyre Tread Analyzer
Workstation interface for digital image processing inspection, feature analysis, and wear evaluation.
"""
from pathlib import Path
import streamlit as st
import numpy as np
import cv2
from PIL import Image

from app.config import (
    WEAR_DATA_DIR,
    WEAR_DATA_UNBIASED_DIR,
    CANNY_LOW_THRESHOLD,
    CANNY_HIGH_THRESHOLD,
)
from app.image_processing.pipeline import ImageProcessingPipeline
from app.ml.inference import WearInferenceEngine
from app.ml.metrics_registry import get_production_evaluation_summary
from app.ui.components import render_header, render_feature_table


def render_analyzer():
    """Render the Tyre Tread Analyzer workstation."""
    render_header(
        "TREAD ANALYZER",
        "Assess the condition, physical relief, and structural characteristics of a tyre tread from an image."
    )

    # Workstation Two-Column Input Layout
    col_input, col_ctrl = st.columns([1.5, 1], gap="large")

    with col_input:
        st.markdown("""
        <div style="font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 8px;">
            TREAD IMAGE INPUT
        </div>
        """, unsafe_allow_html=True)

        source_type = st.radio(
            "Input Mode:",
            ["Upload Photograph", "Select Calibrated Sample"],
            horizontal=True,
            label_visibility="collapsed"
        )

        image_to_process = None
        image_label = ""

        if source_type == "Upload Photograph":
            uploaded = st.file_uploader(
                "Upload a close-up photograph of the tyre tread contact patch:",
                type=["jpg", "jpeg", "png", "bmp", "webp"]
            )
            if uploaded is not None:
                image_to_process = Image.open(uploaded)
                image_label = uploaded.name
        else:
            sample_dir = WEAR_DATA_UNBIASED_DIR if WEAR_DATA_UNBIASED_DIR.exists() else WEAR_DATA_DIR
            sample_options = {
                "Good / Low Wear — Synthetic Unbiased CAD (tyre_g01)": sample_dir / "good" / "tyre_g01_view1.jpg",
                "Moderately Worn — Synthetic Unbiased CAD (tyre_m01)": sample_dir / "moderate" / "tyre_m01_view1.jpg",
                "Heavily Worn — Synthetic Unbiased CAD (tyre_w01)": sample_dir / "worn" / "tyre_w01_view1.jpg",
            }
            selected_name = st.selectbox(
                "Reference Sample:",
                list(sample_options.keys()),
                label_visibility="collapsed"
            )
            sample_path = sample_options[selected_name]
            if sample_path.exists():
                image_to_process = str(sample_path)
                image_label = selected_name

    with col_ctrl:
        st.markdown("""
        <div style="font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 8px;">
            PIPELINE CONTROLS
        </div>
        """, unsafe_allow_html=True)

        noise_filter = st.selectbox("Noise Reduction Filter:", ["bilateral", "gaussian", "median"], index=0)
        contrast_opt = st.selectbox("Contrast Enhancement:", ["clahe", "histeq"], index=0)
        seg_method = st.selectbox("Tread Segmentation:", ["otsu", "adaptive"], index=0)
        canny_low = st.slider("Canny Low Threshold:", 10, 100, CANNY_LOW_THRESHOLD, step=5)
        canny_high = st.slider("Canny High Threshold:", 50, 200, CANNY_HIGH_THRESHOLD, step=5)

    if image_to_process is None:
        st.markdown("""
        <div class="tv-notice" style="margin-top: 24px;">
            <div class="tv-notice-title">AWAITING IMAGE INPUT</div>
            Upload a tyre tread photograph or select a calibrated reference sample from the controls above to execute analysis.
        </div>
        """, unsafe_allow_html=True)
        return

    # Execute Processing Pipeline
    pipeline = ImageProcessingPipeline(
        target_size=(512, 512),
        noise_method=noise_filter,
        contrast_method=contrast_opt,
        segmentation_method=seg_method,
        canny_low=canny_low,
        canny_high=canny_high
    )

    with st.spinner("Executing digital image processing pipeline..."):
        result = pipeline.process(image_to_process)

    if not result.success:
        st.markdown(f"""
        <div class="tv-notice" style="border-left-color: #D8125B;">
            <div class="tv-notice-title">ANALYSIS UNAVAILABLE</div>
            {result.error_message}. Ensure the input contains an unobstructed tread surface.
        </div>
        """, unsafe_allow_html=True)
        return

    # Machine Learning Inference
    inference_engine = WearInferenceEngine()
    prediction = inference_engine.predict(result.feature_vector, result.features)

    # Cache into session_state for Module 2
    st.session_state["latest_analysis"] = {
        "image_label": image_label,
        "metrics": result.metrics,
        "features": result.features,
        "prediction": prediction,
        "result_stages": result.stages
    }

    # Technical Report Style Analysis Result
    pred_class = prediction["predicted_class"]
    pred_label = prediction["label"].upper()
    confidence_pct = prediction["confidence"] * 100.0
    score_heading = "HEURISTIC RULE SCORE" if prediction.get("is_fallback") else "ENSEMBLE VOTE SHARE"
    score_sublabel = (
        "Deterministic CV heuristic score (fallback)"
        if prediction.get("is_fallback")
        else "Uncalibrated RF tree-vote fraction (150 trees — not model accuracy)"
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background: #23252E; border: 1px solid #41434E; border-radius: 4px; padding: 24px; margin-bottom: 24px;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; border-bottom: 1px solid #41434E; padding-bottom: 14px; margin-bottom: 16px;">
            <div>
                <div style="font-size: 0.74rem; letter-spacing: 0.1em; text-transform: uppercase; color: #D8125B; font-weight: 700;">
                    ANALYSIS RESULT
                </div>
                <div style="font-size: 1.6rem; font-weight: 700; color: #F2F2F4; margin-top: 4px;">
                    {pred_label}
                </div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600;">
                    {score_heading}
                </div>
                <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; font-weight: 600; color: #F2F2F4; margin-top: 2px;">
                    {confidence_pct:.1f}%
                </div>
                <div style="font-size: 0.7rem; color: #858792; margin-bottom: 2px;">
                    {score_sublabel}
                </div>
                <div style="font-size: 0.74rem; color: #B4B5BC;">
                    Execution Time: <span class="tv-mono">{result.execution_time_ms} ms</span>
                </div>
            </div>
        </div>

        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px;">
            <div>
                <div style="font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600;">
                    PATTERN INTEGRITY
                </div>
                <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.35rem; font-weight: 600; color: #F2F2F4; margin-top: 4px;">
                    {result.metrics['pattern_integrity_pct']:.1f}%
                </div>
            </div>
            <div>
                <div style="font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600;">
                    GROOVE VISIBILITY
                </div>
                <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.35rem; font-weight: 600; color: #F2F2F4; margin-top: 4px;">
                    {result.metrics['groove_visibility_pct']:.1f}%
                </div>
            </div>
            <div>
                <div style="font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600;">
                    EDGE DEFINITION
                </div>
                <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.35rem; font-weight: 600; color: #F2F2F4; margin-top: 4px;">
                    {result.metrics['edge_definition_pct']:.1f}%
                </div>
            </div>
            <div>
                <div style="font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600;">
                    TEXTURE CONDITION
                </div>
                <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.35rem; font-weight: 600; color: #F2F2F4; margin-top: 4px;">
                    {result.metrics['texture_condition_pct']:.1f}%
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Image Processing Pipeline Stages Grid
    st.markdown("""
    <div style="font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 12px;">
        IMAGE PROCESSING PIPELINE
    </div>
    """, unsafe_allow_html=True)

    stage_descriptions = {
        "Original": ("01", "ORIGINAL IMAGE", "Normalized 512x512 spatial input format"),
        "Grayscale": ("02", "GRAYSCALE CONVERSION", "Luminance weighting (0.299R + 0.587G + 0.114B)"),
        "Denoised": ("03", "NOISE REDUCTION", "Bilateral edge-preserving smoothing filter"),
        "Enhanced (CLAHE)": ("04", "CONTRAST ENHANCEMENT", "Adaptive histogram equalization with tile limiting"),
        "Segmentation Mask": ("05", "TREAD SEGMENTATION", "Otsu bi-level threshold with component area filtering"),
        "Segmented Tread": ("06", "SEGMENTED TREAD", "Isolated contact patch excluding background noise"),
        "Canny Edges": ("07", "CANNY EDGE MAP", "Hysteresis gradient tracing of groove boundaries"),
        "Sobel Magnitude": ("08", "SOBEL GRADIENT", "First-order horizontal and vertical spatial derivatives"),
        "Laplacian": ("09", "LAPLACIAN OPERATOR", "Second-order derivative edge inflection highlights")
    }

    stage_keys = list(result.stages.keys())

    # Render structured comparison grid (3 stages per row)
    for row_idx in range(0, len(stage_keys), 3):
        cols = st.columns(3, gap="medium")
        for col_idx in range(3):
            k_idx = row_idx + col_idx
            if k_idx < len(stage_keys):
                s_key = stage_keys[k_idx]
                s_num, s_title, s_desc = stage_descriptions.get(s_key, (f"0{k_idx+1}", s_key.upper(), ""))
                with cols[col_idx]:
                    st.markdown(f"""
                    <div style="background: #23252E; border: 1px solid #41434E; border-radius: 4px; padding: 12px; margin-bottom: 16px;">
                        <div style="font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #D8125B; font-weight: 600;">
                            STAGE {s_num}
                        </div>
                        <div style="font-size: 0.85rem; font-weight: 600; color: #F2F2F4; margin-bottom: 4px;">
                            {s_title}
                        </div>
                        <div style="font-size: 0.74rem; color: #B4B5BC; margin-bottom: 8px; line-height: 1.4;">
                            {s_desc}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.image(result.stages[s_key], use_container_width=True)

    # Feature Analysis Section
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 12px;">
        FEATURE ANALYSIS
    </div>
    """, unsafe_allow_html=True)
    render_feature_table(result.features)

    # Machine Learning Wear Classification Section
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 12px;">
        WEAR CLASSIFICATION
    </div>
    """, unsafe_allow_html=True)

    # Explicit Prototype / Synthetic Validation Limitation Callout
    st.markdown("""
    <div style="background: #282A34; border: 1px solid #41434E; border-left: 3px solid #D8125B; border-radius: 4px; padding: 14px 18px; margin-bottom: 20px;">
        <div style="font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; font-weight: 600; color: #D8125B; letter-spacing: 0.08em; margin-bottom: 4px;">
            MODEL STATUS: Synthetic CAD prototype validation (unbiased lighting/noise generator)
        </div>
        <div style="font-size: 0.82rem; color: #B4B5BC; line-height: 1.5;">
            DATASET LIMITATION: Current classifier validation is based on 36 controlled synthetic CAD images (12 simulated physical tyres across 4 tread patterns in <code>data/raw/tyre_wear_unbiased</code>), NOT real-world tyre photographs. Phase 2 ablation also identified high group-level Spearman correlation between Canny edge density and synthetic wear (&rho; = -0.9461 on raw images), so real-world generalization requires independent photographed tyres.
        </div>
    </div>
    """, unsafe_allow_html=True)

    ml_col1, ml_col2 = st.columns([1.5, 1], gap="large")
    eval_ssot = get_production_evaluation_summary()
    model_metrics = prediction.get("model_metrics") or {}
    holdout_info = model_metrics.get("primary_holdout") or eval_ssot.get("primary_holdout", {})
    rep_cv_info = model_metrics.get("repeated_grouped_cv") or eval_ssot.get("repeated_grouped_cv", {})
    locpo_info = model_metrics.get("locpo") or eval_ssot.get("locpo", {})

    holdout_acc = holdout_info.get("accuracy", model_metrics.get("test_accuracy"))
    holdout_ci = holdout_info.get("wilson_ci_95")
    cv_mean = rep_cv_info.get("fold_mean_accuracy", model_metrics.get("cv_mean"))
    cv_std = rep_cv_info.get("fold_std_accuracy")
    locpo_acc = locpo_info.get("accuracy")
    locpo_ci = locpo_info.get("wilson_ci_95")
    ext_rel = eval_ssot.get("extraction_reliability", {})

    metrics_summary_html = ""
    if holdout_acc is not None and cv_mean is not None and locpo_acc is not None:
        holdout_ci_str = f"[{holdout_ci[0]*100:.1f}%, {holdout_ci[1]*100:.1f}%]" if holdout_ci else "N/A"
        cv_std_str = f"&plusmn; {cv_std*100:.2f}%" if cv_std is not None else ""
        locpo_ci_str = f"[{locpo_ci[0]*100:.1f}%, {locpo_ci[1]*100:.1f}%]" if locpo_ci else "N/A"
        metrics_summary_html = (
            f"<div style='margin-top: 10px; font-family: \"IBM Plex Mono\", monospace; font-size: 0.74rem; color: #F2F2F4;'>"
            f"Holdout (n={holdout_info.get('n_test', 9)}, same patterns in train): {holdout_acc*100:.1f}% (95% Wilson CI {holdout_ci_str}) &nbsp;|&nbsp; "
            f"5x4 Grouped CV: {cv_mean*100:.2f}% {cv_std_str} &nbsp;|&nbsp; "
            f"LOCPO (4 unseen patterns): {locpo_acc*100:.2f}% ({locpo_ci_str})"
            f"</div>"
            f"<div style='margin-top: 4px; font-family: \"IBM Plex Mono\", monospace; font-size: 0.7rem; color: #B4B5BC;'>"
            f"Batch Feature Extraction Reliability (separate from classification accuracy): "
            f"{ext_rel.get('valid_vectors', 4035):,}/{ext_rel.get('total_images', 4035):,} ({ext_rel.get('success_rate', 1.0)*100:.1f}%)"
            f"</div>"
        )

    with ml_col1:
        st.markdown(f"""
        <div style="background: #23252E; border: 1px solid #41434E; border-radius: 4px; padding: 18px 20px;">
            <div style="font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600;">
                ACTIVE CLASSIFICATION ENGINE
            </div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #F2F2F4; margin: 4px 0 10px 0;">
                {prediction['engine']}
            </div>
            <div style="font-size: 0.82rem; color: #B4B5BC; line-height: 1.5;">
                Model evaluated via group-preserving holdout, repeated StratifiedGroupKFold (5&times;4 folds), and Leave-One-Pattern-Out (LOCPO) on physical tyre units.
                Input feature vector comprises 31 normalized spatial, texture, shape, Hu moment, and wear-relief coefficients.
            </div>
            {metrics_summary_html}
            <div style="margin-top: 12px; font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; color: #D8125B;">
                VALIDATION TYPE: SYNTHETIC CAD PROTOTYPE (CURRENT UNBIASED ENGINE: RF ONLY; LEGACY SVM/KNN UNAVAILABLE)
            </div>
        </div>
        """, unsafe_allow_html=True)

        compat_matrix = inference_engine.get_compatibility_matrix()
        if compat_matrix:
            with st.expander("Model Compatibility & Provenance Matrix (31-D Inference Governance)", expanded=False):
                compat_rows = [
                    {
                        "Model": entry.get("model_type"),
                        "Status": entry.get("status"),
                        "Usable": "Yes" if entry.get("usable") else "No",
                        "Model Dim": entry.get("expected_input_features"),
                        "Scaler Dim": entry.get("scaler_feature_count"),
                        "Extractor Dim": entry.get("extractor_feature_count"),
                        "Order Match": entry.get("feature_ordering_match"),
                        "Provenance Compatible": entry.get("provenance_compatible"),
                        "Details": entry.get("reason"),
                    }
                    for entry in compat_matrix.values()
                ]
                st.dataframe(compat_rows, use_container_width=True, hide_index=True)

    with ml_col2:
        probs = prediction.get("probabilities")
        if probs:
            st.markdown("""
            <div style="font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600; margin-bottom: 4px;">
                CLASS VOTE DISTRIBUTION (UNCALIBRATED)
            </div>
            <div style="font-size: 0.68rem; color: #858792; margin-bottom: 8px;">
                Raw ensemble tree-vote fractions (not Bayesian posteriors)
            </div>
            """, unsafe_allow_html=True)
            p_good = probs.get("good", 0.0)
            p_mod = probs.get("moderate", 0.0)
            p_worn = probs.get("worn", 0.0)

            st.write(f"GOOD / LOW WEAR: **{p_good*100:.1f}%**")
            st.progress(p_good)
            st.write(f"MODERATELY WORN: **{p_mod*100:.1f}%**")
            st.progress(p_mod)
            st.write(f"HEAVILY WORN: **{p_worn*100:.1f}%**")
            st.progress(p_worn)

    # Workflow Action Link to Module 2
    st.markdown("---")
    act_col1, act_col2 = st.columns([2.5, 1])
    with act_col1:
        st.markdown("""
        <div style="font-size: 0.9rem; color: #F2F2F4; font-weight: 500;">
            Continue to Tyre Replacement Advisor
        </div>
        <div style="font-size: 0.82rem; color: #B4B5BC;">
            Evaluate tread depth safety thresholds, inspect legal minimum benchmarks, and review database replacement options.
        </div>
        """, unsafe_allow_html=True)
    with act_col2:
        if st.button("VIEW REPLACEMENT", key="btn_analyzer_to_replacement", use_container_width=True, type="primary"):
            st.session_state["nav_selection"] = "replacement"
            st.rerun()
