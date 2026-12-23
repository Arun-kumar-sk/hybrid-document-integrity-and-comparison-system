"""
Single Document Forensics & Integrity Analysis Page
"""

import os
import sys
import datetime
import numpy as np
import streamlit as st
import cv2

# Ensure workspace root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.preprocessing import validate_file, load_document, compute_image_quality, normalize_document
from modules.ocr_engine import extract_text_and_boxes, extract_structured_fields, is_tesseract_ready
from modules.image_forensics import run_full_forensics
from modules.bounding_boxes import draw_bounding_boxes, extract_inspection_patch
from modules.evidence_fusion import (
    fuse_single_document_evidence,
    VERDICT_NO_ANOMALIES,
    VERDICT_REVIEW_REQUIRED,
    VERDICT_STRONG_EVIDENCE
)
from modules.record_verification import verify_against_ledger, cross_verify_qr_with_ocr
from modules.segmentation import detect_and_decode_codes
from modules.report_generator import generate_json_report, generate_pdf_report

st.set_page_config(page_title="Single Document Analysis", page_icon="🔍", layout="wide")

st.title("🔍 Single Document Integrity Analysis")
st.markdown("Perform comprehensive forensic inspection: Error Level Analysis (ELA), sensor noise profiling, OCR parsing, arithmetic consistency, and localized suspicious region detection.")

# Session state initialization
if "history" not in st.session_state:
    st.session_state["history"] = []

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Analysis Settings")
    do_deskew = st.checkbox("Auto Deskew & Alignment", value=True, help="Corrects slight document tilt using Hough/contour moments.")
    pdf_dpi = st.slider("PDF Rendering DPI", min_value=150, max_value=300, value=200, step=25, help="Higher DPI improves OCR and forensics on small fonts.")
    st.markdown("---")
    st.subheader("💡 Preloaded Test Samples")
    dataset_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    
    if st.button("Load Authentic Receipt", use_container_width=True):
        st.session_state["preloaded_file"] = os.path.join(dataset_dir, "sample_authentic_receipt.png")
        st.session_state["preloaded_mode"] = "SINGLE"
        st.rerun()

    if st.button("Load Forged Receipt ($85.50)", use_container_width=True):
        st.session_state["preloaded_file"] = os.path.join(dataset_dir, "sample_forged_amount_receipt.png")
        st.session_state["preloaded_mode"] = "SINGLE"
        st.rerun()

    if st.button("Load Corporate Invoice", use_container_width=True):
        st.session_state["preloaded_file"] = os.path.join(dataset_dir, "sample_authentic_invoice.png")
        st.session_state["preloaded_mode"] = "SINGLE"
        st.rerun()

# Document Ingestion Area
st.subheader("1. Document Ingestion")

uploaded_file = st.file_uploader(
    "Upload Document (Image or PDF)",
    type=["png", "jpg", "jpeg", "pdf", "tiff"],
    help="Supports high-resolution scans, smartphone captures, and multi-page PDFs up to 25 MB."
)

file_bytes = None
filename = "document"

# Handle uploaded file or preloaded sample
if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name
    # Clear any previous preloaded file
    if "preloaded_file" in st.session_state:
        del st.session_state["preloaded_file"]
elif "preloaded_file" in st.session_state and os.path.exists(st.session_state["preloaded_file"]):
    filename = os.path.basename(st.session_state["preloaded_file"])
    with open(st.session_state["preloaded_file"], "rb") as f:
        file_bytes = f.read()
    st.info(f"Loaded sample file: **{filename}** (To upload your own, use the uploader above).")

if file_bytes is None:
    st.info("👆 Please upload a document or select a preloaded sample from the sidebar to begin analysis.")
    st.stop()

# Validate File
is_valid, err_msg, file_type = validate_file(file_bytes, filename)
if not is_valid:
    st.error(f"❌ Document Validation Failed: {err_msg}")
    st.stop()

# Load Document
is_pdf = file_type == "pdf"
try:
    with st.spinner("Decoding document contents..."):
        image_rgb, num_pages, meta = load_document(file_bytes, is_pdf=is_pdf, page_num=0, dpi=pdf_dpi)
except Exception as e:
    st.error(f"❌ Failed to load document: {str(e)}")
    st.stop()

# If PDF, provide page selector if multiple pages
if is_pdf and num_pages > 1:
    selected_page = st.selectbox(
        f"Select PDF Page (Total: {num_pages} pages)",
        options=list(range(num_pages)),
        format_func=lambda x: f"Page {x + 1}"
    )
    if selected_page != 0:
        image_rgb, _, _ = load_document(file_bytes, is_pdf=True, page_num=selected_page, dpi=pdf_dpi)

# Document Preview & Quality Check
st.subheader("2. Physical Document Quality Assessment")
quality = compute_image_quality(image_rgb)

qc1, qc2, qc3, qc4, qc5 = st.columns(5)
with qc1:
    st.metric("Quality Score", f"{quality['quality_score']}/100", quality["status"])
with qc2:
    st.metric("Resolution", f"{quality['width']}x{quality['height']}", f"{quality['megapixels']} MP")
with qc3:
    st.metric("Sharpness (Laplacian)", f"{quality['blur_variance']:.1f}", "Sharp" if quality['blur_variance'] > 150 else "Blurry")
with qc4:
    st.metric("Mean Luminance", f"{quality['mean_brightness']:.1f}", "Standard" if 80 <= quality['mean_brightness'] <= 220 else "Extreme")
with qc5:
    st.metric("Sensor Noise Level", f"{quality['noise_estimate']:.2f}")

# Quality Warnings
if quality["warnings"]:
    for w in quality["warnings"]:
        st.warning(f"⚠️ {w}")

# Preprocessing: Optional Deskew
if do_deskew:
    norm_res = normalize_document(image_rgb, do_deskew=True)
    working_rgb = norm_res["normalized_rgb"]
    if norm_res["deskew_angle"] != 0:
        st.caption(f"ℹ️ Document deskewed by {norm_res['deskew_angle']}°.")
else:
    working_rgb = image_rgb

st.markdown("---")

# Execution Button
run_analysis = st.button("🔬 Execute Full Forensic & Integrity Analysis", type="primary", use_container_width=True)

if not run_analysis and "last_single_result" not in st.session_state:
    # Preview image
    st.image(working_rgb, caption=f"Document Preview ({filename})", use_container_width=True)
    st.stop()

# Run or Retrieve Analysis
if run_analysis or "last_single_result" in st.session_state:
    if run_analysis or st.session_state.get("last_analyzed_file") != filename:
        progress_bar = st.progress(0, text="Initializing forensic pipeline...")

        # Step 1: OCR Extraction
        progress_bar.progress(25, text="Executing OCR & Financial Field Extraction...")
        ocr_res = extract_text_and_boxes(working_rgb)
        fields = extract_structured_fields(ocr_res)
        ocr_res["fields"] = fields

        # Step 2: Barcode / QR Detection
        progress_bar.progress(45, text="Detecting Barcodes and Embedded QR Codes...")
        codes = detect_and_decode_codes(working_rgb)
        qr_verification = None
        if codes:
            qr_verification = cross_verify_qr_with_ocr(codes[0]["data"], fields)

        # Step 3: Ledger Verification
        progress_bar.progress(60, text="Cross-referencing Transaction Ledger Database...")
        ledger_res = verify_against_ledger(
            fields.get("receipt_number"),
            fields.get("merchant"),
            fields.get("date"),
            fields.get("total")
        )

        # Step 4: Full Forensics (ELA, Noise, Copy-Move, Visual Anomalies)
        progress_bar.progress(80, text="Running ELA, Noise, and Visual Document Anomaly Analysis...")
        forensic_res = run_full_forensics(working_rgb, ocr_result=ocr_res)

        # Step 5: Multi-Modal Evidence Fusion
        progress_bar.progress(95, text="Fusing Evidence & Computing Calibrated Risk Score...")
        fusion_res = fuse_single_document_evidence(quality, ocr_res, forensic_res, ledger_res)

        # Cache results in session state
        analysis_payload = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "filename": filename,
            "quality": quality,
            "ocr": ocr_res,
            "codes": codes,
            "qr_verification": qr_verification,
            "ledger_res": ledger_res,
            "forensics": forensic_res,
            "fusion": fusion_res,
            "risk_score": fusion_res["risk_score"],
            "risk_level": fusion_res["risk_level"],
            "verdict": fusion_res["verdict"],
            "recommended_action": fusion_res["recommended_action"],
            "uncertainty_index": fusion_res["uncertainty_index"],
            "findings": fusion_res["findings"],
        }
        st.session_state["last_single_result"] = analysis_payload
        st.session_state["last_analyzed_file"] = filename
        st.session_state["last_working_img"] = working_rgb

        # Append to session history (avoid duplicates of same timestamp)
        st.session_state["history"].append(analysis_payload)

        progress_bar.progress(100, text="Analysis Complete!")
        progress_bar.empty()

    # Load from session cache
    res = st.session_state["last_single_result"]
    working_rgb = st.session_state["last_working_img"]
    fusion = res["fusion"]
    forensics = res["forensics"]
    ocr = res["ocr"]
    fields = ocr.get("fields", {})
    suspicious_regions = forensics.get("suspicious_regions", [])

    st.subheader("3. Forensic Integrity Results & Risk Determination")

    # Banner Verdict
    risk_level = fusion.get("risk_level", "LOW")
    risk_score = fusion.get("risk_score", 0.0)
    verdict = fusion.get("verdict", VERDICT_NO_ANOMALIES)

    if verdict == VERDICT_STRONG_EVIDENCE:
        st.error(f"🚨 **VERDICT: {verdict}** (Integrity Risk Score: {risk_score:.1f}/100)\n\n{fusion['recommended_action']}")
        if fusion.get("contributing_signals"):
            st.markdown("**Corroborating Tampering Signals:**")
            for sig in fusion["contributing_signals"]:
                st.markdown(f"- **{sig.get('signal', 'Signal')}**: {sig.get('details', '')}")
    elif verdict == VERDICT_REVIEW_REQUIRED:
        st.warning(f"🟡 **VERDICT: {verdict}** (Integrity Risk Score: {risk_score:.1f}/100)\n\n{fusion['recommended_action']}")
        if fusion.get("contributing_signals"):
            st.markdown("**Flagged Single Signal (Uncorroborated):**")
            for sig in fusion["contributing_signals"]:
                st.markdown(f"- **{sig.get('signal', 'Signal')}**: {sig.get('details', '')}")
        if fusion.get("limitations"):
            st.markdown("**Evaluation Limitations & Incomplete Coverage:**")
            for lim in fusion["limitations"]:
                st.markdown(f"- **{lim.get('type', 'Limitation')}**: {lim.get('details', '')}")
    else:
        st.info(f"ℹ️ **VERDICT: {verdict}** (Integrity Risk Score: {risk_score:.1f}/100)\n\n{fusion['recommended_action']}")

    # Missing Reference Document Indicator
    st.caption("ℹ️ **Reference Baseline:** Not Provided (Single Document Analysis). Text alterations or high-grade forgery cannot be excluded without an original baseline document or official institutional record match.")

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Integrity Risk Score", f"{risk_score:.1f}/100")
    with m2:
        st.metric("Uncertainty Metric", f"{fusion['uncertainty_index']}%", help="Uncertainty derived from blur, resolution, and OCR legibility.")
    with m3:
        st.metric("Forensic Anomaly Score", f"{forensics['forensic_score']:.1f}/100")
    with m4:
        st.metric("Suspicious Regions", f"{len(suspicious_regions)} located")

    # Tabbed Detailed Breakdown (Note: "🗄️ Ledger & QR Verification" tab temporarily hidden from UI)
    tab_vis, tab_ocr, tab_inspector, tab_findings = st.tabs([
        "🖼️ Visual Forensics",
        "📝 OCR & Financial Fields",
        "🔍 Suspicious Region Inspector",
        # "🗄️ Ledger & QR Verification",  # Temporarily hidden from UI
        "📋 Evidence Findings"
    ])

    # Tab 1: Visual Forensics
    with tab_vis:
        st.markdown("### Multi-Modal Forensic Maps")
        sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs([
            "Bounding Boxes Overlay",
            "Error Level Analysis (ELA)",
            "Sensor Noise Variance Map",
            "Copy-Move Feature Matches"
        ])

        with sub_tab1:
            overlay_img = draw_bounding_boxes(working_rgb, suspicious_regions)
            st.image(overlay_img, caption="Document with Suspicious Region Bounding Boxes", use_container_width=True)

        with sub_tab2:
            st.markdown("**Error Level Analysis (ELA)** reveals compression artifact anomalies. Spliced digital text pasted onto an existing JPEG shows distinctly higher or lower error levels.")
            st.image(forensics["ela"]["ela_image"], caption="Scaled ELA Compression Error Map", use_container_width=True)

        with sub_tab3:
            st.markdown("**High-Frequency Sensor Noise Map**: Detects inconsistent sensor PRNU/noise variances across sliding blocks.")
            # Colorize noise map with INFERNO colormap for visual clarity
            noise_uint8 = np.clip(forensics["noise"]["noise_map"] * 255.0, 0, 255).astype(np.uint8)
            colored_noise = cv2.applyColorMap(noise_uint8, cv2.COLORMAP_INFERNO)
            colored_noise_rgb = cv2.cvtColor(colored_noise, cv2.COLOR_BGR2RGB)
            st.image(colored_noise_rgb, caption="High-Frequency Noise Discrepancy Heatmap", use_container_width=True)

        with sub_tab4:
            st.markdown("**Copy-Move Forgery Detection (CMFD)**: Detects duplicated or cloned elements (stamps, signatures, duplicate digits).")
            st.image(forensics["cmfd"]["visualization"], caption="Cloned Feature Matches & Translation Vectors", use_container_width=True)

    # Tab 2: OCR & Financial Fields
    with tab_ocr:
        st.markdown("### Extracted Financial Fields & Math Verification")
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            st.markdown(f"**Merchant / Vendor:** `{fields.get('merchant', 'Not Detected')}`")
            st.markdown(f"**Receipt / Invoice #:** `{fields.get('receipt_number', 'Not Detected')}`")
            st.markdown(f"**Transaction Date:** `{fields.get('date', 'Not Detected')}`")
        with fcol2:
            subtotal_display = f"${fields['subtotal']:.2f}" if fields.get("subtotal") is not None else "N/A"
            tax_display = f"${fields['tax']:.2f}" if fields.get("tax") is not None else "N/A"
            total_display = f"${fields['total']:.2f}" if fields.get("total") is not None else "N/A"
            st.markdown(f"**Subtotal Amount:** `{subtotal_display}`")
            st.markdown(f"**Tax / VAT Amount:** `{tax_display}`")
            st.markdown(f"**Extracted Total:** `{total_display}`")

        st.markdown("---")
        math_chk = fields.get("math_check", {})
        if not math_chk.get("is_consistent", True):
            st.error(f"🚨 **{math_chk.get('message')}**")
        else:
            st.success(f"✅ **{math_chk.get('message')}**")

        # Line items table
        if fields.get("line_items"):
            st.markdown("#### Parsed Line Items")
            import pandas as pd
            df_items = pd.DataFrame([
                {"Description": it["description"], "Amount": f"${it['amount']:.2f}"}
                for it in fields["line_items"]
            ])
            st.dataframe(df_items, use_container_width=True)

        with st.expander("📄 View Full Raw OCR Extracted Text"):
            st.text(ocr.get("full_text", "No text extracted."))

    # Tab 3: Suspicious Region Inspector
    with tab_inspector:
        st.markdown("### Localized Suspicious Region Inspector")
        if not suspicious_regions:
            st.info("ℹ️ No statistically significant localized anomalies were detected on this document.")
        else:
            st.caption("Inspect cropped high-resolution patches for each flagged anomaly:")
            selected_idx = st.selectbox(
                "Select Region to Inspect",
                options=range(len(suspicious_regions)),
                format_func=lambda i: f"Region #{suspicious_regions[i]['id']}: {suspicious_regions[i]['type']} ({suspicious_regions[i]['severity']})"
            )
            sel_region = suspicious_regions[selected_idx]

            rcol1, rcol2 = st.columns([1, 2])
            with rcol1:
                patch = extract_inspection_patch(working_rgb, sel_region["bbox"], padding=25)
                st.image(patch, caption=f"Cropped Patch #{sel_region['id']}", use_container_width=True)
            with rcol2:
                st.markdown(f"**Region ID:** `#{sel_region['id']}`")
                st.markdown(f"**Anomaly Classification:** `{sel_region['type']}`")
                st.markdown(f"**Confidence Level:** `{sel_region['confidence']:.1f}%`")
                st.markdown(f"**Severity Rating:** `{sel_region['severity']}`")
                st.markdown(f"**Bounding Box Coordinates:** `[X:{sel_region['bbox'][0]}, Y:{sel_region['bbox'][1]}, W:{sel_region['bbox'][2]}, H:{sel_region['bbox'][3]}]`")
                st.info(f"**Forensic Note:** {sel_region['details']}")

    # Tab 4: Ledger & QR Verification (Temporarily hidden from UI - preserved for future implementation)
    # with tab_ledger:
    #     st.markdown("### Cross-Verification with External Ledger & QR Barcodes")
    #     lcol1, lcol2 = st.columns(2)
    #
    #     with lcol1:
    #         st.markdown("#### Transaction Ledger Check")
    #         ledger_res = res.get("ledger_res", {})
    #         l_status = ledger_res.get("status")
    #         if l_status == "RECORD_MATCHED_EXACT":
    #             st.success(f"✅ {ledger_res.get('message')}")
    #         elif l_status == "RECORD_MISMATCH_TOTAL":
    #             st.error(f"🚨 {ledger_res.get('message')}")
    #         elif l_status == "RECORD_MISMATCH_DATE":
    #             st.warning(f"⚠️ {ledger_res.get('message')}")
    #         else:
    #             st.info(f"ℹ️ {ledger_res.get('message')}")
    #
    #         if ledger_res.get("record"):
    #             st.json(ledger_res["record"])
    #
    #     with lcol2:
    #         st.markdown("#### Embedded Barcode / QR Code Verification")
    #         codes = res.get("codes", [])
    #         qr_res = res.get("qr_verification")
    #         if not codes:
    #             st.info("No optical barcodes or QR codes detected on document.")
    #         else:
    #             for c in codes:
    #                 st.markdown(f"**Detected Code Type:** `{c['type']}`")
    #                 st.code(c["data"], language="text")
    #
    #             if qr_res:
    #                 if qr_res.get("is_consistent"):
    #                     st.success(f"✅ {qr_res.get('message')}")
    #                 else:
    #                     st.error(f"🚨 {qr_res.get('message')}")
    #                     for d in qr_res.get("discrepancies", []):
    #                         st.write(f"- {d}")

    # Tab 5: Evidence Findings
    with tab_findings:
        st.markdown("### Multi-Modal Audit Evidence Summary")
        for f in fusion.get("findings", []):
            sev = f.get("severity", "LOW")
            if sev in ["CRITICAL", "HIGH"]:
                st.error(f"**[{f['category']}] {f['title']}**\n\n{f['details']}")
            elif sev == "MEDIUM":
                st.warning(f"**[{f['category']}] {f['title']}**\n\n{f['details']}")
            else:
                st.info(f"**[{f['category']}] {f['title']}**\n\n{f['details']}")

    st.markdown("---")

    # Export Dossier
    st.subheader("4. Download Forensic Audit Dossier")
    dcol1, dcol2 = st.columns(2)

    with dcol1:
        json_report_str = generate_json_report(res)
        st.download_button(
            label="📥 Download Structured JSON Report",
            data=json_report_str,
            file_name=f"forensic_report_{filename}_{datetime.date.today()}.json",
            mime="application/json",
            use_container_width=True
        )

    with dcol2:
        with st.spinner("Compiling publication-ready PDF audit report..."):
            pdf_bytes = generate_pdf_report(
                res,
                working_rgb,
                forensic_maps={
                    "Error Level Analysis": forensics["ela"]["ela_image"],
                    "Sensor Noise Map": colored_noise_rgb if "colored_noise_rgb" in locals() else working_rgb
                },
                mode="SINGLE"
            )
        st.download_button(
            label="📄 Download Forensic Audit PDF Report",
            data=pdf_bytes,
            file_name=f"forensic_audit_{filename}_{datetime.date.today()}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )
