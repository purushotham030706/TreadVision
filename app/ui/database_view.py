"""
TreadVision: Module 3 — Tyre Tread Database & Technical Reference Catalogue
"""
from pathlib import Path
import io
import streamlit as st
import pandas as pd
from app.database.connection import get_db_session
from app.database.models import Tyre, Vehicle, Fitment, TreadPattern, WearDatasetRecord
from app.database.importer import (
    import_tyres_from_csv,
    detect_csv_format,
    import_wear_dataset_from_csv,
    get_wear_dataset_summary,
    export_rejected_rows_csv,
    generate_sample_csv_template
)
from app.ml.train import ModelTrainer
from app.ui.components import render_header


def render_database():
    """Render the Tyre Database & Technical Reference Catalogue."""
    render_header(
        "TREAD DATABASE",
        "Reference library of tyre tread patterns, specifications and vehicle applications."
    )

    # Forensic Matcher Shortcut Panel (Restrained Engineering Callout)
    f_c1, f_c2 = st.columns([3, 1], gap="medium")
    with f_c1:
        st.markdown("""
        <div style="background: #23252E; border: 1px solid #41434E; border-left: 3px solid #D8125B; border-radius: 4px; padding: 14px 18px;">
            <div style="font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: #D8125B; font-weight: 700; margin-bottom: 2px;">
                FORENSIC CAPABILITY
            </div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #F2F2F4; margin-bottom: 2px;">
                Forensic Tread Impression Matcher
            </div>
            <div style="font-size: 0.84rem; color: #B4B5BC;">
                Query an unknown crime-scene tyre impression against reference patterns to retrieve candidate tyre models and vehicle applications.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with f_c2:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        if st.button("ANALYZE IMPRESSION", key="btn_db_forensic", use_container_width=True, type="primary"):
            st.session_state["nav_selection"] = "forensic"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    tab_catalog, tab_vehicles, tab_import = st.tabs(["REFERENCE PATTERNS", "VEHICLE APPLICATIONS", "IMPORT RECORDS"])

    session = get_db_session()
    try:
        # TAB 1: Technical Catalogue
        with tab_catalog:
            # Search & Multi-Filters
            st.markdown("""
            <div style="font-size: 0.74rem; letter-spacing: 0.08em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 6px;">
                SEARCH REFERENCE CATALOGUE
            </div>
            """, unsafe_allow_html=True)

            col_search, col_mfg, col_cat, col_view = st.columns([2, 1, 1, 1], gap="small")
            with col_search:
                search_query = st.text_input("Search model or pattern:", "", placeholder="e.g. Michelin Primacy 4", label_visibility="collapsed")
            with col_mfg:
                mfgs = sorted(list({t.manufacturer for t in session.query(Tyre.manufacturer).all()}))
                selected_mfg = st.selectbox("Manufacturer:", ["All Manufacturers"] + mfgs, label_visibility="collapsed")
            with col_cat:
                cats = sorted(list({t.category for t in session.query(Tyre.category).all()}))
                selected_cat = st.selectbox("Category:", ["All Categories"] + cats, label_visibility="collapsed")
            with col_view:
                view_mode = st.selectbox("Display Mode:", ["Catalogue Table", "Technical Cards"], label_visibility="collapsed")

            # Database Query Filter
            query = session.query(Tyre)
            if search_query:
                query = query.filter(Tyre.model.ilike(f"%{search_query}%") | Tyre.pattern_name.ilike(f"%{search_query}%") | Tyre.manufacturer.ilike(f"%{search_query}%"))
            if selected_mfg != "All Manufacturers":
                query = query.filter(Tyre.manufacturer == selected_mfg)
            if selected_cat != "All Categories":
                query = query.filter(Tyre.category == selected_cat)

            tyres = query.all()

            st.markdown(f"<div style='font-size: 0.78rem; color: #B4B5BC; margin-top: 8px; margin-bottom: 16px;'>INDEXED RECORDS: <span class='tv-mono' style='color:#F2F2F4; font-weight:600;'>{len(tyres)}</span> TYRE MODELS</div>", unsafe_allow_html=True)

            if view_mode == "Catalogue Table":
                # Structured Catalogue List
                table_rows = []
                for t in tyres:
                    vehicles = [f"{f.vehicle.manufacturer} {f.vehicle.model}" for f in t.fitments if f.vehicle]
                    app_count = len(set(vehicles))
                    grooves = t.tread_pattern.groove_count if t.tread_pattern else 4
                    p_type = t.tread_pattern.pattern_type if t.tread_pattern else "Asymmetric"
                    table_rows.append({
                        "MANUFACTURER": t.manufacturer.upper(),
                        "MODEL": t.model,
                        "PATTERN": t.pattern_name,
                        "CATEGORY": t.category,
                        "GEOMETRY": p_type,
                        "GROOVES": grooves,
                        "APPLICATIONS": app_count
                    })
                df_cat = pd.DataFrame(table_rows)
                st.dataframe(df_cat, use_container_width=True, hide_index=True)

            # Technical Specification Cards / Expanded View
            st.markdown("<div style='margin-top: 20px; font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #F2F2F4; margin-bottom: 10px;'>TECHNICAL SPECIFICATIONS & PROFILES</div>", unsafe_allow_html=True)

            for t in tyres:
                with st.expander(f"{t.manufacturer.upper()} — {t.model} ({t.category})", expanded=False):
                    spec_col_img, spec_col_details = st.columns([1.2, 2.5], gap="large")

                    with spec_col_img:
                        if t.tread_pattern and Path(t.tread_pattern.image_path).exists():
                            st.image(t.tread_pattern.image_path, caption=f"Pattern: {t.pattern_name}", use_container_width=True)
                        else:
                            st.markdown("<div style='background:#282A34; height:200px; display:flex; align-items:center; justify-content:center; color:#B4B5BC; font-size:0.8rem; border:1px solid #41434E;'>Reference image unavailable</div>", unsafe_allow_html=True)

                    with spec_col_details:
                        st.markdown(f"""
                        <div style="font-size: 0.74rem; letter-spacing: 0.1em; text-transform: uppercase; color: #D8125B; font-weight: 700;">
                            {t.category.upper()} &nbsp;|&nbsp; {t.construction.upper()}
                        </div>
                        <h2 style="margin: 2px 0 10px 0; color: #F2F2F4;">{t.manufacturer} {t.model}</h2>
                        <div style="font-size: 0.88rem; color: #B4B5BC; margin-bottom: 14px; line-height: 1.5;">
                            {t.description}
                        </div>
                        """, unsafe_allow_html=True)

                        # Specification Grid
                        p_type = t.tread_pattern.pattern_type if t.tread_pattern else "Asymmetric"
                        grooves = t.tread_pattern.groove_count if t.tread_pattern else 4
                        symmetry = t.tread_pattern.symmetry if t.tread_pattern else "Asymmetric"

                        st.markdown(f"""
                        <div style="background: #23252E; border: 1px solid #41434E; border-radius: 4px; padding: 14px; margin-bottom: 12px;">
                            <div style="font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #B4B5BC; font-weight: 600; margin-bottom: 6px;">
                                SPECIFICATIONS
                            </div>
                            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; font-size: 0.82rem; color: #F2F2F4;">
                                <div><strong>Pattern:</strong> {t.pattern_name}</div>
                                <div><strong>Geometry:</strong> {p_type}</div>
                                <div><strong>Symmetry:</strong> {symmetry}</div>
                                <div><strong>Drainage Grooves:</strong> {grooves}</div>
                                <div><strong>Construction:</strong> {t.construction}</div>
                                <div><strong>Category:</strong> {t.category}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # Available Sizes
                        sizes_list = [s.formatted_size for s in t.sizes]
                        st.markdown(f"**Available OEM Sizes:** `{', '.join(sizes_list) if sizes_list else 'Standard Sizes'}`")

                        # Mapped Vehicle Applications
                        vehicles = [f"{f.vehicle.manufacturer} {f.vehicle.model}" for f in t.fitments if f.vehicle]
                        if vehicles:
                            st.markdown(f"**Common Vehicle Applications:** {', '.join(sorted(list(set(vehicles))))}")

        # TAB 2: Vehicle Fitments Index
        with tab_vehicles:
            st.markdown("""
            <div style="font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 8px;">
                VEHICLE FITMENT INDEX
            </div>
            <div style="font-size: 0.82rem; color: #B4B5BC; margin-bottom: 12px;">
                Reference specifications from catalog seed data representing potential applications.
            </div>
            """, unsafe_allow_html=True)

            vehicles = session.query(Vehicle).all()
            for v in vehicles:
                v_fits = [f for f in v.fitments]
                with st.expander(f"{v.manufacturer.upper()} {v.model.upper()} {v.generation or ''} — ({len(v_fits)} Fitment Records)", expanded=False):
                    st.markdown(f"**Production Era:** {v.year_from or 'N/A'} - {v.year_to or 'Present'}")
                    if v_fits:
                        fit_rows = []
                        for f in v_fits:
                            fit_rows.append({
                                "TYRE MANUFACTURER": f.tyre.manufacturer.upper(),
                                "MODEL": f.tyre.model,
                                "SIZE": f.size,
                                "FITMENT TYPE": f.fitment_type,
                                "SOURCE": f.source
                            })
                        df_fits = pd.DataFrame(fit_rows)
                        st.dataframe(df_fits, use_container_width=True, hide_index=True)
                    else:
                        st.markdown("<div style='font-size:0.82rem; color:#B4B5BC;'>No direct tyre fitments mapped in current database slice.</div>", unsafe_allow_html=True)

        # TAB 3: CSV Batch Dataset & Catalogue Importer
        with tab_import:
            st.markdown("""
            <div style="font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 6px;">
                CSV DATASET & CATALOGUE IMPORT WORKSTATION
            </div>
            <div style="font-size: 0.84rem; color: #B4B5BC; margin-bottom: 16px; line-height: 1.5;">
                Expand the TreadVision tyre wear classification dataset or reference catalogue via CSV.
                The system automatically detects whether your file contains <strong>image paths + labels (Format A)</strong>,
                <strong>pre-extracted 31-D feature vectors (Format B)</strong>, or <strong>tyre catalogue records (Format C)</strong>.
            </div>
            """, unsafe_allow_html=True)

            # 1. Dataset Status Metrics
            summary = get_wear_dataset_summary(session)
            col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
            with col_m1:
                st.metric("Total Wear Records", summary["total_records"])
            with col_m2:
                st.metric("Good Tyres", summary["class_distribution"].get("Good", 0))
            with col_m3:
                st.metric("Moderate Tyres", summary["class_distribution"].get("Moderate", 0))
            with col_m4:
                st.metric("Worn Tyres", summary["class_distribution"].get("Worn", 0))
            with col_m5:
                st.metric("Physical Groups", summary["unique_physical_tyres"])

            # 2. Template Downloads Center
            with st.expander("CSV FORMAT SPECIFICATIONS & DOWNLOADABLE TEMPLATES", expanded=False):
                st.markdown("""
                Select a template below to download RFC 4180-compliant CSV files pre-configured for TreadVision ingestion:
                - <strong>Format A (Image-based Wear Dataset)</strong>: Requires <code>image_path</code> and <code>label</code> (Good/Moderate/Worn). Optional: <code>physical_tyre_id</code>, <code>pattern_name</code>. Images are processed via the 10-stage classical DIP pipeline to extract 31-D features.
                - <strong>Format B (Pre-extracted 31-D Features)</strong>: Requires 31 feature columns (5 Edge, 6 Texture, 14 Shape/Moments, 6 Physical Wear) and <code>label</code>. Bypasses image rendering for instant ingestion.
                - <strong>Format C (Tyre Catalogue)</strong>: Requires <code>manufacturer</code>, <code>model</code>, <code>pattern_name</code>, <code>category</code>, <code>construction</code>, <code>sizes</code>.
                """, unsafe_allow_html=True)

                t_col1, t_col2, t_col3 = st.columns(3)
                with t_col1:
                    tmpl_img = generate_sample_csv_template("wear_images")
                    st.download_button(
                        "Download Format A (Images)",
                        data=tmpl_img,
                        file_name="treadvision_template_wear_images.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                with t_col2:
                    tmpl_feat = generate_sample_csv_template("wear_features")
                    st.download_button(
                        "Download Format B (31-D Features)",
                        data=tmpl_feat,
                        file_name="treadvision_template_wear_features_31d.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                with t_col3:
                    tmpl_cat = generate_sample_csv_template("tyre_catalogue")
                    st.download_button(
                        "Download Format C (Catalogue)",
                        data=tmpl_cat,
                        file_name="treadvision_template_tyre_catalogue.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            st.markdown("<hr style='border: none; border-top: 1px solid #282A34; margin: 16px 0 20px 0;'>", unsafe_allow_html=True)

            # 3. CSV File Upload and Live Schema Detection
            uploaded_file = st.file_uploader(
                "Upload Dataset or Catalogue CSV File:",
                type=["csv"],
                key="db_csv_uploader"
            )

            if uploaded_file is not None:
                # Read into buffer for preview and format detection
                content_bytes = uploaded_file.getvalue()
                csv_io = io.BytesIO(content_bytes)

                det = detect_csv_format(csv_io)
                csv_io.seek(0)

                # Format Detection Status Banner
                badge_color = "#38B000" if det["confidence"] >= 0.9 else "#E0A800" if det["confidence"] > 0 else "#D8125B"
                st.markdown(f"""
                <div style="background: #23252E; border: 1px solid #41434E; border-left: 4px solid {badge_color}; border-radius: 4px; padding: 12px 16px; margin: 12px 0 16px 0;">
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; font-weight: 700; color: {badge_color}; letter-spacing: 0.08em; text-transform: uppercase;">
                        DETECTED FORMAT: {det['format_name']}
                    </div>
                    <div style="font-size: 0.82rem; color: #F2F2F4; margin-top: 4px;">
                        {det['message']}
                    </div>
                    <div style="font-size: 0.76rem; color: #B4B5BC; margin-top: 4px;">
                        Rows detected: <span style="color:#FFF; font-weight:600;">{det['row_count']}</span> &nbsp;|&nbsp;
                        Schema Detection Score: <span style="color:#FFF; font-weight:600;">{det['confidence'] * 100:.0f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Preview Dataframe
                if not det["preview_df"].empty:
                    st.markdown("<div style='font-size:0.76rem; font-weight:600; color:#B4B5BC; margin-bottom:4px;'>PREVIEW (FIRST 5 ROWS):</div>", unsafe_allow_html=True)
                    st.dataframe(det["preview_df"], use_container_width=True, hide_index=True)

                if det["missing_required"]:
                    with st.expander("Missing Required Columns for Known Formats", expanded=True):
                        for m in det["missing_required"]:
                            st.warning(m)

                # Action Button: Execute Import
                if det["format_type"] in ("wear_images", "wear_features", "tyre_catalogue"):
                    if st.button("EXECUTE DATASET IMPORT", type="primary", use_container_width=True):
                        csv_io.seek(0)
                        progress_bar = st.progress(0.0)
                        status_text = st.empty()

                        def update_progress(curr, total):
                            pct = min(1.0, max(0.0, float(curr) / float(total)))
                            progress_bar.progress(pct)
                            status_text.text(f"Processing row {curr} of {total}...")

                        # Route to appropriate importer
                        if det["format_type"] in ("wear_images", "wear_features"):
                            res = import_wear_dataset_from_csv(
                                csv_input=csv_io,
                                format_type=det["format_type"],
                                session=session,
                                progress_callback=update_progress
                            )
                        else:
                            # Tyre Catalogue format
                            temp_csv = Path("data") / "temp_catalogue_import.csv"
                            with open(temp_csv, "wb") as f:
                                f.write(content_bytes)
                            res = import_tyres_from_csv(str(temp_csv))
                            res["format_detected"] = "tyre_catalogue"
                            res["skipped_duplicates"] = 0
                            res["rejected_count"] = len(res.get("errors", []))
                            res["rejected_rows"] = [{"row_number": i + 2, "sample_id": "cat_row", "reason": e} for i, e in enumerate(res.get("errors", []))]
                            res["total_dataset_records"] = session.query(Tyre).count()

                        progress_bar.progress(1.0)
                        status_text.empty()

                        # Result Reporting
                        if res.get("success"):
                            st.success(res["message"])
                            r_c1, r_c2, r_c3, r_c4 = st.columns(4)
                            with r_c1:
                                st.metric("Imported Rows", res.get("imported_count", 0))
                            with r_c2:
                                st.metric("Skipped Duplicates", res.get("skipped_duplicates", 0))
                            with r_c3:
                                st.metric("Rejected Rows", res.get("rejected_count", 0))
                            with r_c4:
                                st.metric("Total Records", res.get("total_dataset_records", 0))

                            if res.get("class_distribution"):
                                st.markdown("<div style='font-size:0.78rem; font-weight:700; color:#F2F2F4; margin-top:14px; margin-bottom:6px;'>POST-IMPORT CLASS DISTRIBUTION:</div>", unsafe_allow_html=True)
                                dist_df = pd.DataFrame([
                                    {"Wear Class": k, "Sample Count": v}
                                    for k, v in res["class_distribution"].items()
                                ])
                                st.dataframe(dist_df, use_container_width=True, hide_index=True)

                            # Download Error Report if rejections occurred
                            if res.get("rejected_rows"):
                                with st.expander(f"Rejected Rows ({len(res['rejected_rows'])})", expanded=True):
                                    err_csv = export_rejected_rows_csv(res["rejected_rows"])
                                    st.download_button(
                                        "Download Rejection Error Report (CSV)",
                                        data=err_csv,
                                        file_name="treadvision_import_errors.csv",
                                        mime="text/csv"
                                    )
                                    for rej in res["rejected_rows"][:10]:
                                        st.warning(f"Line {rej.get('row_number')}: {rej.get('reason')}")
                        else:
                            st.error(res.get("message", "Import failed."))
                            if res.get("rejected_rows"):
                                err_csv = export_rejected_rows_csv(res["rejected_rows"])
                                st.download_button(
                                    "Download Rejection Error Report (CSV)",
                                    data=err_csv,
                                    file_name="treadvision_import_errors.csv",
                                    mime="text/csv"
                                )

            # 4. Controlled Model Retraining & Staged Evaluation
            st.markdown("<br><hr style='border: none; border-top: 1px solid #282A34; margin: 16px 0 20px 0;'>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; color: #F2F2F4; font-weight: 700; margin-bottom: 6px;">
                CONTROLLED MODEL RETRAINING & STAGED EVALUATION (OPTIONAL)
            </div>
            <div style="font-size: 0.84rem; color: #B4B5BC; margin-bottom: 12px; line-height: 1.5;">
                Incorporate newly imported wear records into a candidate model training run.
                The existing production model (<code class="tv-mono">models/wear_classifier_rf.joblib</code>) remains strictly preserved.
                Candidate models are saved to <code class="tv-mono">models/candidate_wear_classifier_rf.joblib</code> and evaluated
                using group-aware StratifiedGroupKFold validation to prevent tread pattern leakage.
            </div>
            """, unsafe_allow_html=True)

            from app.ml.metrics_registry import get_production_evaluation_summary
            _ssot = get_production_evaluation_summary()
            _holdout = _ssot.get("primary_holdout", {})
            _rep_cv = _ssot.get("repeated_grouped_cv", {})
            _locpo = _ssot.get("locpo", {})
            _ext_rel = _ssot.get("extraction_reliability", {})

            _holdout_acc = _holdout.get("accuracy") or 0.0
            _holdout_n = _holdout.get("n_test", 9)
            _holdout_correct = _holdout.get("test_correct", 9)
            _holdout_ci = _holdout.get("wilson_ci_95") or [0.0, 1.0]
            _cv_mean = _rep_cv.get("fold_mean_accuracy") or 0.0
            _cv_std = _rep_cv.get("fold_std_accuracy") or 0.0
            _locpo_acc = _locpo.get("accuracy") or 0.0
            _locpo_correct = _locpo.get("total_correct", 34)
            _locpo_total = _locpo.get("total_samples", 36)
            _total_samples = _ssot.get("total_samples", 36)
            _dataset_name = _ssot.get("dataset_name", "tyre_wear_unbiased")

            cand_col1, cand_col2 = st.columns([1, 2], gap="large")
            with cand_col1:
                st.markdown(f"""
                <div style="background: #23252E; border: 1px solid #41434E; border-radius: 4px; padding: 14px; font-size: 0.8rem;">
                    <div style="font-family: 'IBM Plex Mono', monospace; color: #D8125B; font-weight: 700; margin-bottom: 6px;">ACTIVE PRODUCTION MODEL (31-D RF &mdash; SSOT: models/metrics_rf.json)</div>
                    <div>Algorithm: <strong>Random Forest (150 Trees, max_depth=10)</strong></div>
                    <div>Dataset: <strong>{_dataset_name} ({_total_samples} synthetic CAD renders)</strong></div>
                    <div>Primary Holdout (patterns also in train): <strong>{_holdout_acc * 100:.1f}%</strong> ({_holdout_correct}/{_holdout_n}, 95% CI [{_holdout_ci[0]*100:.1f}%, {_holdout_ci[1]*100:.1f}%])</div>
                    <div>Repeated Grouped CV (5&times;4): <strong>{_cv_mean * 100:.2f}% &plusmn; {_cv_std * 100:.2f}%</strong></div>
                    <div>LOCPO (4 unseen patterns): <strong>{_locpo_acc * 100:.2f}%</strong> ({_locpo_correct}/{_locpo_total})</div>
                    <div>Batch 31-D Extraction Reliability: <strong>{_ext_rel.get('valid_vectors', 4035):,}/{_ext_rel.get('total_images', 4035):,} ({_ext_rel.get('success_rate', 1.0)*100:.1f}%)</strong></div>
                    <div style="margin-top: 6px; color: #B4B5BC; font-size: 0.72rem;">{_ssot.get('legacy_pre_audit_note')}</div>
                </div>
                """, unsafe_allow_html=True)

                if st.button("EVALUATE CANDIDATE MODEL", key="btn_train_candidate", use_container_width=True):
                    with st.spinner("Training candidate model across expanded dataset..."):
                        trainer = ModelTrainer()
                        cand_res = trainer.train_candidate_model("rf")
                        if cand_res.get("success"):
                            st.session_state["candidate_metrics"] = cand_res
                            st.success("Candidate model trained and staged successfully!")
                        else:
                            st.error(cand_res.get("message", "Training failed."))

            with cand_col2:
                if "candidate_metrics" in st.session_state:
                    cm = st.session_state["candidate_metrics"]
                    st.markdown("""
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; font-weight: 700; color: #38B000; margin-bottom: 6px;">
                        CANDIDATE MODEL EVALUATION SUMMARY
                    </div>
                    """, unsafe_allow_html=True)
                    _base_acc = cm.get("baseline_accuracy")
                    st.json({
                        "Total Combined Samples": cm.get("total_samples"),
                        "Candidate Holdout Accuracy": f"{cm.get('candidate_test_accuracy') * 100:.2f}%",
                        "Baseline Holdout Accuracy (metrics_rf.json)": f"{_base_acc * 100:.2f}%" if _base_acc is not None else "N/A",
                        "Holdout Delta": f"{cm.get('accuracy_delta') * 100:+.2f}%",
                        "Candidate Mean Group CV": f"{(cm.get('candidate_cv_mean') or 0.0) * 100:.2f}%",
                        "Baseline Protocol": cm.get("baseline_protocol"),
                        "Artifact Status": cm.get("status")
                    })
                    st.caption(cm.get("generalization_note"))
                else:
                    st.info("Click 'EVALUATE CANDIDATE MODEL' to benchmark performance on the current dataset without affecting production inference.")

    finally:
        session.close()
