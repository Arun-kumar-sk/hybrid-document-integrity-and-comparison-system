# Hybrid Document Integrity Analysis & Comparison System

[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](https://python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0+-5C3EE8.svg)](https://opencv.org/)
[![PyMuPDF](https://img.shields.io/badge/PyMuPDF-1.24+-brightgreen.svg)](https://pymupdf.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An enterprise-grade, multi-modal digital forensics and integrity verification suite for financial receipts, invoices, and documents. Built entirely in Python and Streamlit, the system integrates Error Level Analysis (ELA), sensor noise profiling, optical character recognition (OCR), projective feature alignment (SIFT + RANSAC), structural similarity (SSIM), and mathematical consistency verification.

---

## 🌟 Key Capabilities

### 1. Single Document Forensics
- **Physical Quality Metrics**: Laplacian blur variance, dynamic range clipping (highlights/shadows), resolution estimation, and noise baseline.
- **Error Level Analysis (ELA)**: Resaves documents at known JPEG quantization quality factors, computing difference maps to detect spliced or digitally overwritten text.
- **Sensor Noise Profiling**: Applies high-pass Laplacian filters and local sliding window variance to detect spliced regions from different camera sensors or digital vector fonts.
- **Copy-Move Feature Exploration (CMFD)**: Keypoint matches remain exploratory only and are excluded from the risk score because repeated printed glyphs can create false matches; do not treat CMFD visualization as a confirmed cloned region.
- **OCR & Field Extraction**: Optical character recognition (Tesseract v5) extracting Merchant, Invoice/Receipt #, Date, Subtotal, Tax, and Total.
- **Mathematical Consistency Verification**: Verifies if $\text{Subtotal} + \text{Tax} = \text{Total}$. Flags arithmetic inflation or manipulation.
- **Interactive Bounding Box Inspector**: High-contrast, stylized bounding boxes with zoom-in patch inspection.
- **Ledger & QR Cross-Verification**: Cross-checks fields against a transaction ledger and decodes embedded QR barcodes.

### 2. Comparative Analysis (Original vs Submitted)
- **SIFT RANSAC Feature Alignment**: Registers submitted documents against a trusted reference with sub-pixel precision.
- **Failure-Safe Alignment**: Automatically aborts comparison if geometric consensus is low, preventing deceptive difference maps.
- **Pixel Difference Heatmap**: High-contrast JET colormap overlay revealing altered ink and added/deleted characters.
- **Structural Similarity (SSIM)**: Localized INFERNO dissimilarity map with structural degradation scoring.
- **Field-by-Field Comparative Matrix**: Explicit delta calculations across Merchant, Date, Receipt #, and Financial Totals.
- **Tagged Changed Regions**: Bounding boxes automatically categorizing modifications (e.g., *Altered Total Amount*, *Modified Date*).

### 3. Reporting & Audit Trail
- **JSON Audit Dossiers**: Full machine-readable export including cryptographic SHA-256 digests, timestamps, coordinates, and forensic metrics.
- **Publication-Ready PDF Reports**: Generated via ReportLab with executive risk banners, metadata tables, embedded forensic heatmaps, and evidence rationale.
- **Session History & Search**: Filter past analyses by risk category, search by filename or vendor, and re-download past dossiers.

---

## 📁 Project Directory Structure

```text
├── app.py                            # Streamlit Main Dashboard & Diagnostics
├── pages/
│   ├── 1_Single_Analysis.py          # Single Document Forensic Pipeline
│   ├── 2_Comparison_Analysis.py      # Reference vs Submitted Comparison
│   ├── 3_Analysis_History.py         # Persistent Audit Log & Report Downloader
│   └── 4_Project_Information.py      # Methodology, Algorithms & Disclaimers
├── modules/
│   ├── preprocessing.py              # Validation, PDF rendering, deskewing & quality
│   ├── ocr_engine.py                 # Tesseract OCR wrapper & financial parser
│   ├── image_forensics.py            # ELA, sensor noise profiling & copy-move
│   ├── segmentation.py               # Document corner detection, QR/barcode decode
│   ├── document_alignment.py         # SIFT homography & RANSAC registration
│   ├── document_comparison.py        # Pixel diff, SSIM maps & field comparison
│   ├── bounding_boxes.py             # Coordinate mapping, overlays & patch cropping
│   ├── evidence_fusion.py            # Multi-modal risk scoring & uncertainty
│   ├── record_verification.py        # Transaction ledger & QR cross-validation
│   └── report_generator.py           # ReportLab PDF & JSON report generation
├── tests/
│   └── test_pipeline.py              # Automated pytest suite (11 passing tests)
├── dataset/
│   ├── generate_samples.py           # Synthetic document generator
│   ├── sample_authentic_receipt.png  # Genuine coffee receipt ($15.50)
│   ├── sample_forged_amount_receipt.png # Forged receipt ($85.50)
│   ├── sample_reference_receipt.png  # Reference comparison receipt
│   ├── sample_submitted_altered_receipt.png # Rotated & altered submitted receipt
│   └── sample_authentic_invoice.png  # Corporate consulting invoice
├── models/
│   ├── README.md                     # Model checkpoints guide
│   └── record_database.json          # Mock transaction ledger
├── requirements.txt                  # Dependencies
└── README.md                         # Documentation
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

*Note: Ensure Tesseract OCR is installed on your system. On Windows, the system automatically detects standard paths like `C:\Program Files\Tesseract-OCR\tesseract.exe`.*

### 2. Launch Streamlit Application

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### 3. Instant 1-Click Evaluation

The system comes with preloaded test receipts in the `dataset/` directory:
- Click **"Load Authentic Sample"** on the home dashboard or sidebar to test clean documents.
- Click **"Load Forged Sample"** to observe real Error Level Analysis (ELA) anomalies and arithmetic discrepancy alerts.
- Click **"Load Comparison Pair"** to test SIFT alignment and SSIM difference heatmaps.

### 4. Running Automated Tests

Verify all algorithms with the automated test suite:

```bash
PYTHONPATH=. python -m pytest tests/test_pipeline.py
```

---

## 🔬 Scientific Methodology

### Error Level Analysis (ELA)
$$E(x, y) = |I_{\text{orig}}(x, y) - I_{\text{resaved}}(x, y)| \times S$$
Measures discrete cosine transform (DCT) quantization variance. Digitally spliced pixels display distinct error distributions from genuine camera backgrounds.

### High-Pass Sensor Noise Profiling
Isolates sensor Photo-Response Non-Uniformity (PRNU) via high-pass Laplacian filtration:
$$\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$$
Computes localized standard deviation across $32 \times 32$ sliding blocks, flagging $Z$-score outliers as spliced artifacts.

### SIFT RANSAC Homography Alignment
Registers skewed or photographed receipts against reference templates:
$$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} \sim H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$
Enforces inlier ratio $\ge 20\%$ to guarantee geometric truth before computing difference heatmaps.

---

## Localization Fix Notes (October 2026)

- Single-image region extraction now requires overlapping ELA and residual-noise evidence, uses robust high-variance scoring, merges overlapping candidates, and no longer creates high-confidence boxes from isolated SIFT keypoints.
- The old CMFD self-matching score saturated at 1.0 on clean sample documents. It is excluded from the aggregate forensic risk score until a spatially verified copy-move detector is implemented.
- Comparison localization now prioritizes spatial OCR token changes, suppresses nearby pixel-difference fragments, and limits box spam. In the included synthetic checks, the altered receipt total localizes to one box (`$15.50` → `$85.50`), and the altered marksheet localizes to two boxes (`45` → `85`; `360` → `400`).
- Validation on this included synthetic dataset is not a universal 80% accuracy claim. Single-image localization remains a screening heuristic and needs a labelled real-world test set to estimate precision/recall reliably. Comparison mode is preferred when a trusted original is available.

## ⚖️ License & Ethical Use

Distributed under the MIT License. This software is designed as a forensic decision-support screening tool for fraud auditors and compliance professionals. Automated risk ratings should be corroborated by certified forensic document examiners before formal legal proceedings.
