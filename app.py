"""
Hybrid Document Integrity Analysis & Comparison System
Main Dashboard Application
"""

import os
import sys
import streamlit as st

# Add workspace root to Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from modules.ocr_engine import is_tesseract_ready
from modules.preprocessing import compute_image_quality, load_document

# Page Configuration
st.set_page_config(
    page_title="Document Integrity Forensic Suite",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .main-subtitle {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .status-badge-ok {
        background-color: #DCFCE7;
        color: #15803D;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-badge-warn {
        background-color: #FEF3C7;
        color: #B45309;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "history" not in st.session_state:
    st.session_state["history"] = []

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.title("Forensic Suite")
    st.markdown("**Hybrid Document Integrity & Comparison Engine**")
    st.markdown("---")

    st.subheader("System Health")
    tess_ok = is_tesseract_ready()
    if tess_ok:
        st.markdown("🟢 **Tesseract OCR:** Active (v5.4)")
    else:
        st.markdown("🟡 **Tesseract OCR:** Warning (Binary Missing)")

    try:
        import pymupdf
        st.markdown("🟢 **PyMuPDF Engine:** Active")
    except ImportError:
        st.markdown("🔴 **PyMuPDF Engine:** Not Found")


# Main Dashboard Header
st.markdown('<div class="main-title">🛡️ Hybrid Document Integrity Analysis System</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">Multi-modal forensic analysis, Error Level Analysis (ELA), sensor noise profiling, and geometric document comparison for fraud detection.</div>', unsafe_allow_html=True)

# Top Metrics Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Total Analyses Executed", value=len(st.session_state["history"]))
with col2:
    high_risks = sum(1 for h in st.session_state["history"] if h.get("risk_level") in ["HIGH", "CRITICAL"])
    st.metric(label="Tampering / Alterations Flagged", value=high_risks, delta=f"{high_risks} alerts" if high_risks > 0 else "0 alerts")
with col3:
    st.metric(label="Forensic Methods", value="4 Pipelines", delta="ELA, Noise, CMFD, SSIM")
with col4:
    st.metric(label="Supported Inputs", value="PDF & Images", delta="Multi-page & High-DPI")

st.markdown("---")

# Feature Highlights & Quick Navigation
st.subheader("Core Forensic Capabilities")
c1, c2 = st.columns(2)

with c1:
    st.markdown("""
    ### 🔍 1. Single Document Analysis
    Perform deep multi-modal inspection on an individual receipt, invoice, or PDF document:
    - **Physical Image Quality**: Laplacian blur detection, luminance clipping, resolution checks.
    - **OCR & Field Extraction**: Optical character recognition, line item parsing, financial figures.
    - **Error Level Analysis (ELA)**: Resaving JPEG compression artifacts to isolate spliced text.
    - **Noise Variance Profiling**: High-pass filtering to identify inconsistent sensor noise.
    - **Copy-Move Cloned Features**: SIFT/ORB keypoint displacement clustering.
    - **Mathematical Consistency**: Verifies whether Subtotal + Tax balances with Total.
    - **Interactive Bounding Box Inspector**: Zoom in and inspect localized suspect regions.
    - **Export**: Audit-grade JSON and PDF reports.
    """)
    if st.button("🚀 Launch Single Document Analysis", type="primary", use_container_width=True):
        st.switch_page("pages/1_Single_Analysis.py")

with c2:
    st.markdown("""
    ### ⚖️ 2. Original vs Submitted Comparison
    Cross-compare a trusted reference document against a submitted scan:
    - **Feature Homography Alignment**: SIFT RANSAC alignment with inlier verification.
    - **Failure Protection**: Rejects unreliable alignments if documents are dissimilar.
    - **Pixel Difference Heatmap**: High-contrast overlay of altered pixels.
    - **Structural Similarity (SSIM)**: Localized dissimilarity heatmaps.
    - **Field-by-Field Matrix**: Pinpoints changed totals, dates, or vendor names.
    - **Changed-Region Bounding Boxes**: Automatically tagged modified regions.
    - **Audit Reports**: Download comparative forensic PDF and JSON dossiers.
    """)
    if st.button("⚖️ Launch Comparison Analysis", use_container_width=True):
        st.switch_page("pages/2_Comparison_Analysis.py")

st.markdown("---")

# Quick Test / Preloaded Samples
st.subheader("⚡ Quick Test Datasets (1-Click Evaluation)")
st.caption("Evaluate system capabilities immediately using pre-generated realistic receipts and invoices.")

qcol1, qcol2, qcol3 = st.columns(3)
dataset_dir = os.path.join(os.path.dirname(__file__), "dataset")

with qcol1:
    st.info("**Sample Authentic Receipt**\n\nClean coffee shop receipt ($15.50) with balanced subtotal and tax.")
    if st.button("Load Authentic Sample", use_container_width=True):
        st.session_state["preloaded_file"] = os.path.join(dataset_dir, "sample_authentic_receipt.png")
        st.session_state["preloaded_mode"] = "SINGLE"
        st.switch_page("pages/1_Single_Analysis.py")

with qcol2:
    st.warning("**Sample Forged Amount Receipt**\n\nCoffee receipt digitally spliced from $15.50 to $85.50 with detectable ELA artifacts and arithmetic mismatch.")
    if st.button("Load Forged Sample", use_container_width=True):
        st.session_state["preloaded_file"] = os.path.join(dataset_dir, "sample_forged_amount_receipt.png")
        st.session_state["preloaded_mode"] = "SINGLE"
        st.switch_page("pages/1_Single_Analysis.py")

with qcol3:
    st.error("**Sample Comparison Pair**\n\nAuthentic Reference vs Spliced & Rotated Submitted Receipt for full comparative analysis.")
    if st.button("Load Comparison Pair", use_container_width=True):
        st.session_state["preloaded_ref"] = os.path.join(dataset_dir, "sample_reference_receipt.png")
        st.session_state["preloaded_sub"] = os.path.join(dataset_dir, "sample_submitted_altered_receipt.png")
        st.switch_page("pages/2_Comparison_Analysis.py")

st.markdown("---")

# Architecture Overview Expander
with st.expander("📐 Technical System Architecture & Verification Workflow"):
    st.markdown("""
    ```mermaid
    graph TD
        A[Uploaded Document / PDF] --> B[Preprocessing & Quality Validation]
        B --> C[Tesseract OCR & Field Parser]
        B --> D[Forensic Analysis Suite]
        D --> D1[Error Level Analysis - ELA]
        D --> D2[Sensor Noise Inconsistency]
        D --> D3[Copy-Move Keypoint Matching]
        C --> E[Mathematical Consistency Check]
        C --> F[Ledger & QR Cross-Verification]
        D1 & D2 & D3 & E & F --> G[Multi-Modal Evidence Fusion Engine]
        G --> H[Calibrated Risk Score & Verdict]
        G --> I[Localized Bounding Boxes Overlay]
        G --> J[Audit PDF & JSON Report Generator]
    ```
    """)
