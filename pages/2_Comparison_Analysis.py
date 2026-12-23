"""
Comparative Document Integrity Analysis Page
Compares a trusted reference document against a submitted suspect document.
Performs SIFT RANSAC geometric alignment, pixel differences, SSIM maps,
field-by-field cross-matching, and changed-region bounding box inspection.
"""

import os
import sys
import datetime
import streamlit as st
import numpy as np

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.preprocessing import validate_file, load_document, compute_image_quality
from modules.ocr_engine import extract_text_and_boxes, extract_structured_fields
from modules.document_alignment import align_documents
from modules.document_comparison import run_document_comparison
from modules.bounding_boxes import draw_bounding_boxes, extract_inspection_patch
from modules.evidence_fusion import fuse_comparison_evidence
from modules.report_generator import generate_json_report, generate_pdf_report

st.set_page_config(page_title="Comparative Analysis", page_icon="⚖️", layout="wide")

st.title("⚖️ Comparative Document Integrity Analysis")
st.markdown("Cross-compare a **Trusted Reference Document** against a **Submitted Document** to detect geometric alterations, numerical fraud, modified line items, and pixel-level tampering.")

# Session history init
if "history" not in st.session_state:
    st.session_state["history"] = []

dataset_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")

# Sidebar Controls
with st.sidebar:
    st.header("💡 Quick Preloaded Pair")
    st.caption("Test comparison analysis instantly with a reference receipt and an altered copy.")
    if st.button("Load Comparison Test Pair", use_container_width=True):
        st.session_state["preloaded_ref"] = os.path.join(dataset_dir, "sample_reference_receipt.png")
        st.session_state["preloaded_sub"] = os.path.join(dataset_dir, "sample_submitted_altered_receipt.png")
        st.rerun()

    st.markdown("---")
    st.subheader("⚙️ Alignment Config")
    allow_low_inliers = st.checkbox("Strict Inlier Validation", value=True, help="Rejects alignment if geometric inlier consensus is low, preventing misleading false alarms.")

# 1. Dual Document Ingestion
st.subheader("1. Ingestion: Reference vs Submitted Document")
col_up_ref, col_up_sub = st.columns(2)

ref_bytes = None
ref_filename = "reference_doc"
sub_bytes = None
sub_filename = "submitted_doc"

with col_up_ref:
    st.markdown("#### 📁 Trusted Reference Document")
    ref_file = st.file_uploader("Upload Original / Reference Scan (PDF or Image)", type=["png", "jpg", "jpeg", "pdf", "tiff", "bmp"], key="ref_uploader")
    if ref_file:
        ref_bytes = ref_file.getvalue()
        ref_filename = ref_file.name
    elif "preloaded_ref" in st.session_state and os.path.exists(st.session_state["preloaded_ref"]):
        ref_filename = os.path.basename(st.session_state["preloaded_ref"])
        with open(st.session_state["preloaded_ref"], "rb") as f:
            ref_bytes = f.read()
        st.caption(f"Loaded preset: `{ref_filename}`")

with col_up_sub:
    st.markdown("#### 📁 Submitted Suspect Document")
    sub_file = st.file_uploader("Upload Submitted / Claim Scan (PDF or Image)", type=["png", "jpg", "jpeg", "pdf", "tiff", "bmp"], key="sub_uploader")
    if sub_file:
        sub_bytes = sub_file.getvalue()
        sub_filename = sub_file.name
    elif "preloaded_sub" in st.session_state and os.path.exists(st.session_state["preloaded_sub"]):
        sub_filename = os.path.basename(st.session_state["preloaded_sub"])
        with open(st.session_state["preloaded_sub"], "rb") as f:
            sub_bytes = f.read()
        st.caption(f"Loaded preset: `{sub_filename}`")

if not ref_bytes or not sub_bytes:
    st.info("👆 Please provide both the **Trusted Reference Document** and the **Submitted Document** (or load the test pair from sidebar).")
    st.stop()

# Validate both documents
val_ref, err_ref, type_ref = validate_file(ref_bytes, ref_filename)
val_sub, err_sub, type_sub = validate_file(sub_bytes, sub_filename)

if not val_ref:
    st.error(f"❌ Reference Document Validation Error: {err_ref}")
    st.stop()
if not val_sub:
    st.error(f"❌ Submitted Document Validation Error: {err_sub}")
    st.stop()

# Load Images
try:
    with st.spinner("Decoding document images..."):
        ref_img_rgb, _, _ = load_document(ref_bytes, is_pdf=(type_ref == "pdf"))
        sub_img_rgb, _, _ = load_document(sub_bytes, is_pdf=(type_sub == "pdf"))
except Exception as e:
    st.error(f"❌ Document loading error: {str(e)}")
    st.stop()

# Physical Quality Assessment
q_ref = compute_image_quality(ref_img_rgb)
q_sub = compute_image_quality(sub_img_rgb)

# Pre-Alignment Side-by-Side Preview
with st.expander("🖼️ Pre-Alignment Document Previews", expanded=False):
    pv_c1, pv_c2 = st.columns(2)
    with pv_c1:
        st.image(ref_img_rgb, caption=f"Reference: {ref_filename} ({q_ref['width']}x{q_ref['height']} px, Quality: {q_ref['quality_score']})", use_container_width=True)
    with pv_c2:
        st.image(sub_img_rgb, caption=f"Submitted: {sub_filename} ({q_sub['width']}x{q_sub['height']} px, Quality: {q_sub['quality_score']})", use_container_width=True)

st.markdown("---")

# Execution Button
btn_run_comparison = st.button("⚖️ Execute SIFT Alignment & Comparative Analysis", type="primary", use_container_width=True)

if not btn_run_comparison and "last_comp_result" not in st.session_state:
    st.stop()

# Execute or Retrieve Comparison
if btn_run_comparison or "last_comp_result" in st.session_state:
    if btn_run_comparison or st.session_state.get("last_comp_ref_file") != ref_filename or st.session_state.get("last_comp_sub_file") != sub_filename:
        prog = st.progress(0, text="Initializing comparative pipeline...")

        # Step 1: Geometric Feature Alignment
        prog.progress(20, text="Computing SIFT keypoints & RANSAC Homography alignment...")
        align_res = align_documents(ref_img_rgb, sub_img_rgb)

        if align_res["status"] != "SUCCESS":
            prog.empty()
            st.error(f"🚨 **ALIGNMENT FAILED**: {align_res['reason']}")
            st.warning("⚠️ **Safety Guard Active**: Difference maps and SSIM comparisons were withheld because structural alignment failed. Presenting misaligned differences would produce false alteration claims.")
            if align_res.get("matches_visualization") is not None:
                st.image(align_res["matches_visualization"], caption="Sparse / Inconsistent Feature Matches", use_container_width=True)
            st.stop()

        aligned_sub_rgb = align_res["aligned_image"]

        # Step 2: OCR Extraction on Both Documents
        prog.progress(45, text="Extracting text and financial fields from Reference Document...")
        ref_ocr = extract_text_and_boxes(ref_img_rgb)
        ref_fields = extract_structured_fields(ref_ocr)
        ref_ocr["fields"] = ref_fields

        prog.progress(65, text="Extracting text and financial fields from Submitted Document...")
        sub_ocr = extract_text_and_boxes(aligned_sub_rgb)
        sub_fields = extract_structured_fields(sub_ocr)
        sub_ocr["fields"] = sub_fields

        # Step 3: Comparative Analysis (Pixel diff, SSIM, Field matrix, Changed zones)
        prog.progress(85, text="Computing SSIM Dissimilarity, Pixel-Diff heatmaps, and altered zones...")
        comp_res = run_document_comparison(ref_img_rgb, aligned_sub_rgb, ref_fields, sub_fields)

        # Step 4: Evidence Fusion
        prog.progress(95, text="Fusing comparative evidence...")
        fusion_res = fuse_comparison_evidence(align_res, comp_res, q_ref, q_sub)

        comp_payload = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "ref_filename": ref_filename,
            "sub_filename": sub_filename,
            "align_res": align_res,
            "comp_res": comp_res,
            "fusion": fusion_res,
            "ref_ocr": ref_ocr,
            "sub_ocr": sub_ocr,
            "quality": q_sub,
            "risk_score": fusion_res["risk_score"],
            "risk_level": fusion_res["risk_level"],
            "verdict": fusion_res["verdict"],
            "recommended_action": fusion_res["recommended_action"],
            "uncertainty_index": fusion_res["uncertainty_index"],
            "findings": fusion_res["findings"],
            "field_comparisons": comp_res["field_comparisons"]
        }

        st.session_state["last_comp_result"] = comp_payload
        st.session_state["last_comp_ref_file"] = ref_filename
        st.session_state["last_comp_sub_file"] = sub_filename
        st.session_state["last_ref_img"] = ref_img_rgb
        st.session_state["last_aligned_sub"] = aligned_sub_rgb

        st.session_state["history"].append(comp_payload)
        prog.progress(100, text="Comparison Complete!")
        prog.empty()

    # Load from cache
    c_res = st.session_state["last_comp_result"]
    ref_img_rgb = st.session_state["last_ref_img"]
    aligned_sub_rgb = st.session_state["last_aligned_sub"]
    align_res = c_res["align_res"]
    comp_res = c_res["comp_res"]
    fusion = c_res["fusion"]
    field_diffs = comp_res["field_comparisons"]
    changed_regions = comp_res["changed_regions"]

    st.subheader("2. Comparative Audit Results & Integrity Verdict")

    # Verdict Banner
    risk_level = fusion["risk_level"]
    risk_score = fusion["risk_score"]

    if risk_level in ["CRITICAL", "HIGH"]:
        st.error(f"🚨 **VERDICT: {fusion['verdict']} (Alteration Risk: {risk_score:.1f}/100)**\n\n{fusion['recommended_action']}")
    elif risk_level == "MODERATE":
        st.warning(f"🟡 **VERDICT: {fusion['verdict']} (Risk: {risk_score:.1f}/100)**\n\n{fusion['recommended_action']}")
    else:
        st.info(f"ℹ️ **VERDICT: {fusion['verdict']} (Risk: {risk_score:.1f}/100)**\n\n{fusion['recommended_action']}")

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Alteration Risk Score", f"{risk_score:.1f}/100")
    with m2:
        st.metric("Alignment Quality", f"{align_res['alignment_quality_score']:.1f}/100", f"{align_res['inlier_count']} inliers")
    with m3:
        st.metric("Structural Similarity (SSIM)", f"{comp_res['ssim_score']:.1f}%")
    with m4:
        st.metric("Changed Regions", f"{len(changed_regions)} located")

    # Tabbed Comparative Views
    tab_side_by_side, tab_maps, tab_fields, tab_inspect_changes, tab_evidence = st.tabs([
        "👥 Side-by-Side Aligned View",
        "🔥 Difference & SSIM Heatmaps",
        "📊 Field-by-Field Matrix",
        "🔍 Changed Regions Inspector",
        "📋 Comparative Findings"
    ])

    # Tab 1: Side by side
    with tab_side_by_side:
        s_c1, s_c2 = st.columns(2)
        with s_c1:
            st.markdown("#### Reference Document")
            st.image(ref_img_rgb, caption=f"Original Reference ({ref_filename})", use_container_width=True)
        with s_c2:
            st.markdown("#### Aligned Submitted Document")
            changed_overlay = draw_bounding_boxes(aligned_sub_rgb, changed_regions)
            st.image(changed_overlay, caption=f"Submitted Document (Aligned to Reference with Changed Region Boxes)", use_container_width=True)

    # Tab 2: Difference & SSIM Heatmaps
    with tab_maps:
        st.markdown("### Pixel & Structural Alteration Heatmaps")
        m_c1, m_c2 = st.columns(2)
        with m_c1:
            st.markdown("#### Pixel Difference Heatmap (JET)")
            st.caption(f"Absolute pixel differences after homography registration ({comp_res['pixel_diff_pct']:.2f}% variance).")
            st.image(comp_res["diff_heatmap"], caption="Pixel Difference Heatmap", use_container_width=True)
        with m_c2:
            st.markdown("#### Structural Dissimilarity Map (INFERNO)")
            st.caption(f"SSIM dissimilarity index (Global SSIM: {comp_res['ssim_score']:.1f}%). Hot spots indicate altered content.")
            st.image(comp_res["ssim_heatmap"], caption="SSIM Dissimilarity Heatmap", use_container_width=True)

        with st.expander("🔬 View SIFT Keypoint Matches Visualization"):
            if align_res.get("matches_visualization") is not None:
                st.image(align_res["matches_visualization"], caption="Feature Inliers Used for RANSAC Homography Registration", use_container_width=True)

    # Tab 3: Field-by-Field Matrix
    with tab_fields:
        st.markdown("### Field-by-Field Comparative Cross-Check")
        import pandas as pd
        field_rows = []
        for fc in field_diffs:
            field_rows.append({
                "Field": fc["field"],
                "Reference Value": fc["reference_value"] if fc["reference_value"] is not None else "—",
                "Submitted Value": fc["submitted_value"] if fc["submitted_value"] is not None else "—",
                "Status": fc["status"],
                "Severity": fc["severity"],
                "Details": fc["details"]
            })
        df_fields = pd.DataFrame(field_rows)
        st.dataframe(df_fields, use_container_width=True)

        # Highlight mismatches
        mismatches = [fc for fc in field_diffs if fc["status"] == "MISMATCH"]
        if mismatches:
            st.markdown("#### 🚨 Identified Discrepancies")
            for m in mismatches:
                if m["severity"] == "CRITICAL":
                    st.error(f"**{m['field']}**: {m['details']}")
                else:
                    st.warning(f"**{m['field']}**: {m['details']}")

    # Tab 4: Changed Regions Inspector
    with tab_inspect_changes:
        st.markdown("### Changed Region Inspector")
        if not changed_regions:
            st.info("✅ No distinct localized modifications found between the two documents.")
        else:
            sel_chg_idx = st.selectbox(
                "Select Changed Region to Inspect",
                options=range(len(changed_regions)),
                format_func=lambda i: f"Region #{changed_regions[i]['id']}: {changed_regions[i]['type']} ({changed_regions[i]['severity']})"
            )
            sel_chg = changed_regions[sel_chg_idx]

            ci_c1, ci_c2, ci_c3 = st.columns([1, 1, 1.5])
            with ci_c1:
                patch_ref = extract_inspection_patch(ref_img_rgb, sel_chg["bbox"], padding=20)
                st.image(patch_ref, caption=f"Reference Region #{sel_chg['id']}", use_container_width=True)
            with ci_c2:
                patch_sub = extract_inspection_patch(aligned_sub_rgb, sel_chg["bbox"], padding=20)
                st.image(patch_sub, caption=f"Submitted Region #{sel_chg['id']}", use_container_width=True)
            with ci_c3:
                st.markdown(f"**Change Classification:** `{sel_chg['type']}`")
                st.markdown(f"**Severity:** `{sel_chg['severity']}`")
                st.markdown(f"**Confidence:** `{sel_chg['confidence']:.1f}%`")
                st.markdown(f"**Coordinates:** `[X:{sel_chg['bbox'][0]}, Y:{sel_chg['bbox'][1]}, W:{sel_chg['bbox'][2]}, H:{sel_chg['bbox'][3]}]`")
                if sel_chg.get("field"):
                    st.warning(f"Intersects with OCR field: **{sel_chg['field'].upper()}**")

    # Tab 5: Evidence Summary
    with tab_evidence:
        st.markdown("### Comparative Evidence Summary")
        for f in fusion.get("findings", []):
            sev = f.get("severity", "LOW")
            if sev in ["CRITICAL", "HIGH"]:
                st.error(f"**[{f['category']}] {f['title']}**\n\n{f['details']}")
            elif sev == "MEDIUM":
                st.warning(f"**[{f['category']}] {f['title']}**\n\n{f['details']}")
            else:
                st.success(f"**[{f['category']}] {f['title']}**\n\n{f['details']}")

    st.markdown("---")

    # Export Dossier
    st.subheader("3. Download Comparative Audit Dossier")
    dcol1, dcol2 = st.columns(2)

    with dcol1:
        json_report_str = generate_json_report(c_res)
        st.download_button(
            label="📥 Download Comparative JSON Report",
            data=json_report_str,
            file_name=f"comparison_report_{ref_filename}_vs_{sub_filename}_{datetime.date.today()}.json",
            mime="application/json",
            use_container_width=True
        )

    with dcol2:
        with st.spinner("Compiling publication-ready PDF audit report..."):
            pdf_bytes = generate_pdf_report(
                c_res,
                aligned_sub_rgb,
                forensic_maps={
                    "Pixel Difference Map": comp_res["diff_heatmap"],
                    "SSIM Dissimilarity Map": comp_res["ssim_heatmap"]
                },
                mode="COMPARISON"
            )
        st.download_button(
            label="📄 Download Comparative PDF Report",
            data=pdf_bytes,
            file_name=f"comparison_audit_{ref_filename}_vs_{sub_filename}_{datetime.date.today()}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )
