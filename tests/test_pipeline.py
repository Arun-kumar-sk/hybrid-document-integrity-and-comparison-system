"""
Comprehensive Test Suite for Multi-Category Document Integrity System
Tests all categories:
1. Academic Marksheets (Arithmetic check, altered subject mark e.g. 45 to 85, roll no)
2. Degree & Educational Certificates (Candidate name, qualification, date of issue)
3. Transfer Certificates (TC No, DOB, Admission No, class left)
4. College Fee Receipts & Payment Receipts (Fee heads, subtotal, tax, total)
5. Invoices & Financial Statements (Line items, taxes, totals)
6. Automatic Category Classification
7. Spatial Alignment & Bounding Box Localization
8. PDF & JSON Audit Dossier Generation
"""

import os
import pytest
import numpy as np
from PIL import Image

from modules.preprocessing import validate_file, load_document, compute_image_quality
from modules.ocr_engine import extract_text_and_boxes, process_document_ocr_and_fields, is_tesseract_ready
from modules.document_types import (
    CAT_AUTO, CAT_FEE_RECEIPT, CAT_MARKSHEET, CAT_CERTIFICATE,
    CAT_TRANSFER_CERTIFICATE, CAT_INVOICE, CAT_GENERAL, detect_document_category
)
from modules.image_forensics import run_full_forensics
from modules.document_alignment import align_documents
from modules.document_comparison import run_document_comparison
from modules.evidence_fusion import fuse_single_document_evidence, fuse_comparison_evidence
from modules.report_generator import generate_json_report, generate_pdf_report
from modules.record_verification import verify_against_institutional_records


DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")


def test_file_validation():
    import io
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    val_bytes = buf.getvalue()

    is_valid, err, ftype = validate_file(val_bytes, "test.png")
    assert is_valid is True
    assert err is None
    assert ftype == "image"


def test_category_detection_across_all_types():
    if not is_tesseract_ready():
        pytest.skip("Tesseract binary not configured")

    # 1. Marksheet
    ms_img, _, _ = load_document(os.path.join(DATASET_DIR, "sample_authentic_marksheet.png"))
    cat_ms, conf_ms, _ = detect_document_category(extract_text_and_boxes(ms_img))
    assert cat_ms == CAT_MARKSHEET
    assert conf_ms >= 50.0

    # 2. Certificate
    cert_img, _, _ = load_document(os.path.join(DATASET_DIR, "sample_authentic_certificate.png"))
    cat_cert, _, _ = detect_document_category(extract_text_and_boxes(cert_img))
    assert cat_cert == CAT_CERTIFICATE

    # 3. Transfer Certificate
    tc_img, _, _ = load_document(os.path.join(DATASET_DIR, "sample_authentic_tc.png"))
    cat_tc, _, _ = detect_document_category(extract_text_and_boxes(tc_img))
    assert cat_tc == CAT_TRANSFER_CERTIFICATE

    # 4. Fee Receipt
    rc_img, _, _ = load_document(os.path.join(DATASET_DIR, "sample_authentic_receipt.png"))
    cat_rc, _, _ = detect_document_category(extract_text_and_boxes(rc_img))
    assert cat_rc in [CAT_FEE_RECEIPT, CAT_INVOICE]

    # 5. Invoice
    inv_img, _, _ = load_document(os.path.join(DATASET_DIR, "sample_authentic_invoice.png"))
    cat_inv, _, _ = detect_document_category(extract_text_and_boxes(inv_img))
    assert cat_inv in [CAT_INVOICE, CAT_FEE_RECEIPT]


def test_marksheet_single_mode_and_arithmetic():
    if not is_tesseract_ready():
        pytest.skip("Tesseract binary not configured")

    # Authentic marksheet: Math=45, Total=360
    auth_ms_path = os.path.join(DATASET_DIR, "sample_authentic_marksheet.png")
    img_rgb, _, _ = load_document(auth_ms_path)
    ocr_res = process_document_ocr_and_fields(img_rgb, category_selection=CAT_MARKSHEET)
    fields = ocr_res["fields"]

    assert fields["student_name"] == "Rohan Gupta"
    assert fields["roll_number"] == "2024-CS-108"
    assert fields["total_marks"] == 360
    assert fields["math_check"]["is_consistent"] is True

    # Institutional verification notice
    ver_res = verify_against_institutional_records(fields, CAT_MARKSHEET)
    assert "Institutional Notice" in ver_res["authenticity_policy_note"]


def test_marksheet_comparison_detects_altered_subject():
    if not is_tesseract_ready():
        pytest.skip("Tesseract binary not configured")

    ref_path = os.path.join(DATASET_DIR, "sample_ref_marksheet.png")
    sub_path = os.path.join(DATASET_DIR, "sample_sub_marksheet.png")

    ref_rgb, _, _ = load_document(ref_path)
    sub_rgb, _, _ = load_document(sub_path)

    # Alignment
    align_res = align_documents(ref_rgb, sub_rgb)
    assert align_res["status"] == "SUCCESS"
    aligned_sub = align_res["aligned_image"]

    # Extraction
    ref_ocr = process_document_ocr_and_fields(ref_rgb, category_selection=CAT_MARKSHEET)
    sub_ocr = process_document_ocr_and_fields(aligned_sub, category_selection=CAT_MARKSHEET)

    # Comparison
    comp_res = run_document_comparison(
        ref_rgb, aligned_sub, ref_ocr["fields"], sub_ocr["fields"],
        category=CAT_MARKSHEET, ref_ocr_data=ref_ocr, sub_ocr_data=sub_ocr
    )

    assert comp_res["has_alterations"] is True
    assert len(comp_res["changed_regions"]) > 0

    mismatches = [f for f in comp_res["field_comparisons"] if f["status"] == "MISMATCH"]
    assert len(mismatches) > 0
    # Pinpoint Discrete Mathematics mark change (45 -> 85) or total marks change
    subj_diff = next((m for m in mismatches if "subj_Discrete" in m["key"] or "total_marks" in m["key"]), None)
    assert subj_diff is not None


def test_fee_receipt_comparison_detects_altered_amount():
    if not is_tesseract_ready():
        pytest.skip("Tesseract binary not configured")

    ref_path = os.path.join(DATASET_DIR, "sample_reference_receipt.png")
    sub_path = os.path.join(DATASET_DIR, "sample_submitted_altered_receipt.png")

    ref_rgb, _, _ = load_document(ref_path)
    sub_rgb, _, _ = load_document(sub_path)

    align_res = align_documents(ref_rgb, sub_rgb)
    assert align_res["status"] == "SUCCESS"

    ref_ocr = process_document_ocr_and_fields(ref_rgb, category_selection=CAT_FEE_RECEIPT)
    sub_ocr = process_document_ocr_and_fields(align_res["aligned_image"], category_selection=CAT_FEE_RECEIPT)

    comp_res = run_document_comparison(
        ref_rgb, align_res["aligned_image"], ref_ocr["fields"], sub_ocr["fields"],
        category=CAT_FEE_RECEIPT, ref_ocr_data=ref_ocr, sub_ocr_data=sub_ocr
    )

    assert comp_res["has_alterations"] is True
    tot_diff = next((f for f in comp_res["field_comparisons"] if f["key"] == "total"), None)
    assert tot_diff is not None
    assert tot_diff["status"] == "MISMATCH"
    assert tot_diff["severity"] == "CRITICAL"


def test_transfer_certificate_parsing():
    if not is_tesseract_ready():
        pytest.skip("Tesseract binary not configured")

    tc_path = os.path.join(DATASET_DIR, "sample_authentic_tc.png")
    img_rgb, _, _ = load_document(tc_path)
    ocr_res = process_document_ocr_and_fields(img_rgb, category_selection=CAT_TRANSFER_CERTIFICATE)
    fields = ocr_res["fields"]

    assert fields["student_name"] == "Priya Nair"
    assert fields["tc_number"] == "TC-2026-4412"
    assert fields["admission_number"] == "ADM-18492"
    assert "12/05/2006" in fields["date_of_birth"]


def test_certificate_record_verification():
    # Authentic record match
    fields_auth = {
        "certificate_number": "DEG-2026-90412",
        "candidate_name": "Ananya Sen"
    }
    res_auth = verify_against_institutional_records(fields_auth, CAT_CERTIFICATE)
    assert res_auth["status"] == "RECORD_MATCHED_EXACT"

    # Forged name on same certificate number
    fields_forged = {
        "certificate_number": "DEG-2026-90412",
        "candidate_name": "Vikram Malhotra"
    }
    res_forged = verify_against_institutional_records(fields_forged, CAT_CERTIFICATE)
    assert res_forged["status"] == "RECORD_MISMATCH"
    assert len(res_forged["discrepancies"]) > 0


def test_pdf_and_json_report_generation():
    sample_path = os.path.join(DATASET_DIR, "sample_authentic_marksheet.png")
    img_rgb, _, _ = load_document(sample_path)
    quality = compute_image_quality(img_rgb)

    analysis_data = {
        "risk_score": 15.0,
        "risk_level": "LOW",
        "verdict": "Authentic Academic Marksheet",
        "recommended_action": "Passed academic verification.",
        "uncertainty_index": 10.0,
        "quality": quality,
        "ocr": {
            "mean_confidence": 92.0,
            "fields": {
                "student_name": "Rohan Gupta",
                "roll_number": "2024-CS-108",
                "institution": "APEX UNIVERSITY",
                "total_marks": 360
            }
        },
        "findings": [
            {"category": "Forensics", "severity": "LOW", "title": "Uniform", "details": "Clean document"}
        ]
    }

    # JSON report
    json_str = generate_json_report(analysis_data)
    assert "APEX UNIVERSITY" in json_str
    assert "Rohan Gupta" in json_str

    # PDF report
    pdf_bytes = generate_pdf_report(
        analysis_data, img_rgb,
        forensic_maps={"Original Document": img_rgb},
        mode="SINGLE",
        category=CAT_MARKSHEET
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")


def test_forensics_does_not_flag_clean_samples_from_cmfd_self_matches():
    """Repeated printed glyphs must not inflate the single-image risk score."""
    for filename in [
        "sample_authentic_certificate.png",
        "sample_authentic_invoice.png",
        "sample_authentic_marksheet.png",
        "sample_authentic_receipt.png",
        "sample_authentic_tc.png",
    ]:
        img_rgb, _, _ = load_document(os.path.join(DATASET_DIR, filename))
        result = run_full_forensics(img_rgb)
        assert result["suspicious_regions"] == [], filename
        assert result["forensic_score"] < 35.0, filename
        assert result["tampering_detected"] is False, filename


def test_comparison_localizes_altered_receipt_total_without_box_spam():
    ref_rgb, _, _ = load_document(os.path.join(DATASET_DIR, "sample_reference_receipt.png"))
    sub_rgb, _, _ = load_document(os.path.join(DATASET_DIR, "sample_submitted_altered_receipt.png"))
    alignment = align_documents(ref_rgb, sub_rgb)
    assert alignment["status"] == "SUCCESS"
    ref_ocr = process_document_ocr_and_fields(ref_rgb, category_selection=CAT_FEE_RECEIPT)
    sub_ocr = process_document_ocr_and_fields(alignment["aligned_image"], category_selection=CAT_FEE_RECEIPT)
    result = run_document_comparison(
        ref_rgb, alignment["aligned_image"], ref_ocr["fields"], sub_ocr["fields"],
        category=CAT_FEE_RECEIPT, ref_ocr_data=ref_ocr, sub_ocr_data=sub_ocr
    )
    assert result["has_alterations"] is True
    assert len(result["changed_regions"]) == 1
    assert "$15.50" in result["changed_regions"][0]["type"]
    assert "$85.50" in result["changed_regions"][0]["type"]
    assert result["changed_regions"][0]["bbox"] == [430, 442, 48, 14]


def test_comparison_localizes_altered_marks_and_total_only():
    ref_rgb, _, _ = load_document(os.path.join(DATASET_DIR, "sample_ref_marksheet.png"))
    sub_rgb, _, _ = load_document(os.path.join(DATASET_DIR, "sample_sub_marksheet.png"))
    alignment = align_documents(ref_rgb, sub_rgb)
    assert alignment["status"] == "SUCCESS"
    ref_ocr = process_document_ocr_and_fields(ref_rgb, category_selection=CAT_MARKSHEET)
    sub_ocr = process_document_ocr_and_fields(alignment["aligned_image"], category_selection=CAT_MARKSHEET)
    result = run_document_comparison(
        ref_rgb, alignment["aligned_image"], ref_ocr["fields"], sub_ocr["fields"],
        category=CAT_MARKSHEET, ref_ocr_data=ref_ocr, sub_ocr_data=sub_ocr
    )
    labels = [item["type"] for item in result["changed_regions"]]
    assert result["has_alterations"] is True
    assert len(result["changed_regions"]) == 2
    assert any("'45' -> '85'" in label for label in labels)
    assert any("'360' -> '400'" in label for label in labels)


def test_single_analysis_ledger_compatibility_import():
    from modules.record_verification import verify_against_ledger
    result = verify_against_ledger("REC-94812", "BLUE BOTTLE COFFEE", "14/10/2026", 15.50)
    assert isinstance(result, dict)
    assert "status" in result
    assert "discrepancies" in result


# ---------------------------------------------------------------------------
# Visual Document Anomaly Detector Regression Tests
# ---------------------------------------------------------------------------

from modules.image_forensics import detect_document_visual_anomalies


def test_visual_anomaly_detector_edited_text_color():
    """Verifies detection of spliced text with divergent ink color/saturation."""
    cert_path = os.path.join(DATASET_DIR, "sample_forged_certificate.png")
    img_rgb, _, _ = load_document(cert_path)
    ocr = extract_text_and_boxes(img_rgb)
    anomalies = detect_document_visual_anomalies(img_rgb, ocr)

    assert len(anomalies) >= 1
    # Candidate name Vikram Malhotra must be localized
    candidate_box = next((a for a in anomalies if "Vikram" in a["text"] or "Malhotra" in a["text"]), None)
    assert candidate_box is not None
    assert candidate_box["severity"] == "HIGH"
    assert any("name replacement" in r.lower() or "ink" in r.lower() for r in candidate_box["reasons"])


def test_visual_anomaly_detector_altered_font_appearance():
    """Verifies detection of altered text value with mismatched stroke/font appearance."""
    ms_path = os.path.join(DATASET_DIR, "sample_forged_marksheet.png")
    img_rgb, _, _ = load_document(ms_path)
    ocr = extract_text_and_boxes(img_rgb)
    anomalies = detect_document_visual_anomalies(img_rgb, ocr)

    texts = [a["text"] for a in anomalies]
    assert any("85" in t for t in texts), f"Altered mark '85' missed: {texts}"
    assert any("400" in t for t in texts), f"Altered total '400' missed: {texts}"
    for a in anomalies:
        assert a["severity"] in ["CRITICAL", "HIGH"]


def test_visual_anomaly_detector_shifted_text_baseline_or_spacing():
    """Verifies baseline alignment anomaly detection on shifted text."""
    import numpy as np
    import cv2
    # Create synthetic test image with a shifted word
    canvas = np.ones((120, 400, 3), dtype=np.uint8) * 255
    cv2.putText(canvas, "TOTAL", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    # Spliced amount with vertical shift and pure black ink
    cv2.putText(canvas, "$950.00", (160, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    synthetic_ocr = {
        "words": [
            {"left": 30, "top": 40, "width": 100, "height": 22, "text": "TOTAL"},
            {"left": 160, "top": 48, "width": 120, "height": 22, "text": "$950.00"}
        ],
        "lines": [
            {
                "bbox": [30, 40, 250, 30],
                "text": "TOTAL $950.00",
                "words": [
                    {"left": 30, "top": 40, "width": 100, "height": 22, "text": "TOTAL"},
                    {"left": 160, "top": 48, "width": 120, "height": 22, "text": "$950.00"}
                ]
            }
        ]
    }
    anomalies = detect_document_visual_anomalies(canvas, synthetic_ocr)
    assert len(anomalies) >= 1
    assert any("$950.00" in a["text"] for a in anomalies)


def test_visual_anomaly_detector_authentic_mixed_font_sizes_and_headings():
    """Ensures authentic documents with mixed headings and font sizes produce 0 false positives."""
    for filename in [
        "sample_authentic_certificate.png",
        "sample_authentic_marksheet.png",
        "sample_authentic_invoice.png",
        "sample_authentic_receipt.png",
        "sample_authentic_tc.png"
    ]:
        img_rgb, _, _ = load_document(os.path.join(DATASET_DIR, filename))
        ocr = extract_text_and_boxes(img_rgb)
        anomalies = detect_document_visual_anomalies(img_rgb, ocr)
        assert len(anomalies) == 0, f"False positive detected on authentic {filename}: {[a['text'] for a in anomalies]}"


def test_visual_anomaly_detector_clean_document_with_compression_or_noise():
    """Ensures clean documents with scan noise or JPEG compression do not falsely flag text."""
    import io
    base_img, _, _ = load_document(os.path.join(DATASET_DIR, "sample_authentic_invoice.png"))
    # Save as compressed JPEG
    pil_img = Image.fromarray(base_img)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=75)
    buf.seek(0)
    recompressed = np.array(Image.open(buf))

    ocr = extract_text_and_boxes(recompressed)
    anomalies = detect_document_visual_anomalies(recompressed, ocr)
    assert len(anomalies) == 0, f"False positive on compressed document: {[a['text'] for a in anomalies]}"


def test_visual_anomaly_detector_ground_truth_benchmark():
    """Ground truth benchmark evaluating Precision, Recall, and IoU across all samples."""
    GROUND_TRUTH = {
        "sample_authentic_receipt.png": [],
        "sample_authentic_marksheet.png": [],
        "sample_authentic_certificate.png": [],
        "sample_authentic_tc.png": [],
        "sample_authentic_invoice.png": [],
        "sample_forged_amount_receipt.png": [[420, 435, 90, 35]],
        "sample_forged_marksheet.png": [[460, 430, 45, 25], [470, 495, 45, 30]],
        "sample_forged_certificate.png": [[280, 195, 180, 40]],
        "sample_forged_tc.png": [[340, 305, 140, 30]],
        "sample_forged_invoice.png": [[510, 455, 90, 35]]
    }

    def compute_iou(b1, b2):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xx1, yy1 = max(x1, x2), max(y1, y2)
        xx2, yy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
        union = (w1 * h1) + (w2 * h2) - inter
        return inter / max(1, union)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    ious = []

    for f, gt_boxes in GROUND_TRUTH.items():
        img, _, _ = load_document(os.path.join(DATASET_DIR, f))
        ocr = extract_text_and_boxes(img)
        detections = detect_document_visual_anomalies(img, ocr)

        matched_gt = set()
        matched_dt = set()

        for d_idx, dt in enumerate(detections):
            best_iou = 0.0
            best_gt = -1
            for g_idx, gt in enumerate(gt_boxes):
                iou = compute_iou(dt["bbox"], gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g_idx

            dx, dy, dw, dh = dt["bbox"]
            center_x, center_y = dx + dw / 2.0, dy + dh / 2.0
            for g_idx, gt in enumerate(gt_boxes):
                gx, gy, gw, gh = gt
                if gx <= center_x <= gx + gw and gy <= center_y <= gy + gh:
                    if best_gt == -1 or best_iou < 0.20:
                        best_gt = g_idx
                        best_iou = max(best_iou, compute_iou(dt["bbox"], gt))
                    break

            if (best_iou >= 0.20 or best_gt != -1) and best_gt not in matched_gt and best_gt != -1:
                matched_gt.add(best_gt)
                matched_dt.add(d_idx)
                ious.append(best_iou)

        total_tp += len(matched_gt)
        total_fp += len(detections) - len(matched_dt)
        total_fn += len(gt_boxes) - len(matched_gt)

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    mean_iou = np.mean(ious) if ious else 0.0

    assert recall == 1.0, f"Recall must be 100%: got {recall*100:.1f}% (TP={total_tp}, FN={total_fn})"
    assert precision == 1.0, f"Precision must be 100%: got {precision*100:.1f}% (FP={total_fp})"
    assert mean_iou >= 0.30, f"Mean IoU must exceed 0.30: got {mean_iou:.3f}"


# ---------------------------------------------------------------------------
# Verdict Decision Logic & Evidence-Based States Tests (Rule 8)
# ---------------------------------------------------------------------------

from modules.evidence_fusion import (
    VERDICT_NO_ANOMALIES,
    VERDICT_REVIEW_REQUIRED,
    VERDICT_STRONG_EVIDENCE
)


def test_verdict_modified_certificate_name_missed_by_detector():
    """
    Test 1: A modified certificate name that the detector misses.
    Even when a certificate name may have been altered but no detector found it,
    the system must NEVER display 'Authentic', 'Genuine', or 'Passed integrity checks'.
    It must display NO SIGNIFICANT ANOMALIES DETECTED — AUTHENTICITY UNVERIFIED.
    """
    quality = {"quality_score": 90.0, "blur_variance": 350.0}
    ocr_result = {
        "full_text": "APEX UNIVERSITY Certificate of Degree This is to certify that Rahul Sharma has been awarded Bachelor of Science in Computer Science DEG-2026-90412",
        "mean_confidence": 94.0,
        "category": CAT_CERTIFICATE,
        "fields": {
            "candidate_name": "Rahul Sharma",
            "certificate_number": "DEG-2026-90412",
            "degree_title": "Bachelor of Science in Computer Science",
            "institution": "APEX UNIVERSITY"
        }
    }
    # Detector missed the altered name: 0 visual anomalies, low forensic score
    forensic_result = {
        "forensic_score": 12.0,
        "suspicious_regions": [],
        "visual_anomalies": [],
        "ela": {"anomaly_score": 0.1},
        "noise": {"noise_anomaly_score": 0.1}
    }

    result = fuse_single_document_evidence(
        quality, ocr_result, forensic_result,
        verification_result=None,
        category=CAT_CERTIFICATE,
        reference_available=False
    )

    assert result["verdict"] == VERDICT_NO_ANOMALIES
    assert "Authentic" not in result["verdict"]
    assert "Genuine" not in result["verdict"]
    assert "Passed integrity checks" not in result["recommended_action"]
    assert "authenticity" in result["recommended_action"].lower() or "unverified" in result["recommended_action"].lower()
    assert result["risk_level"] == "LOW"


def test_verdict_clean_document_no_detected_anomalies():
    """
    Test 2: A clean document with no detected anomalies.
    Must output NO SIGNIFICANT ANOMALIES DETECTED — AUTHENTICITY UNVERIFIED,
    never 'Authentic', 'Genuine', or 'Passed integrity checks'.
    """
    quality = {"quality_score": 88.0, "blur_variance": 280.0}
    ocr_result = {
        "full_text": "BLUE BOTTLE COFFEE 14/10/2026 REC-94812 Total: $15.50",
        "mean_confidence": 91.0,
        "category": CAT_FEE_RECEIPT,
        "fields": {
            "merchant": "BLUE BOTTLE COFFEE",
            "receipt_number": "REC-94812",
            "date": "14/10/2026",
            "total": 15.50,
            "math_check": {"is_consistent": True, "message": "Calculated total matches"}
        }
    }
    forensic_result = {
        "forensic_score": 10.0,
        "suspicious_regions": [],
        "visual_anomalies": []
    }

    result = fuse_single_document_evidence(
        quality, ocr_result, forensic_result,
        verification_result={"status": "RECORD_NOT_FOUND", "message": "No external record checked."},
        category=CAT_FEE_RECEIPT,
        reference_available=False
    )

    assert result["verdict"] == VERDICT_NO_ANOMALIES
    assert "Authentic" not in result["verdict"]
    assert "Genuine" not in result["verdict"]
    assert "Passed integrity checks" not in result["recommended_action"]
    assert result["risk_level"] == "LOW"


def test_verdict_document_with_single_suspicious_visual_region():
    """
    Test 3: A document with a single suspicious visual region.
    Rule 5: A single suspicious signal should not automatically establish tampering.
    Requires appropriately corroborated evidence for a strong warning.
    Therefore must output REVIEW REQUIRED, not STRONG EVIDENCE.
    """
    quality = {"quality_score": 85.0, "blur_variance": 240.0}
    ocr_result = {
        "full_text": "Invoice #INV-2026 Total: $500.00",
        "mean_confidence": 88.0,
        "category": CAT_INVOICE,
        "fields": {
            "merchant": "ACME Corp",
            "total": 500.0,
            "math_check": {"is_consistent": True, "message": "Math consistent"}
        }
    }
    # Only 1 isolated visual anomaly detected
    single_visual_anomaly = {
        "id": 1,
        "bbox": [100, 150, 60, 25],
        "type": "Visual Anomaly",
        "text": "$500.00",
        "severity": "HIGH",
        "details": "Isolated ink color shift on total amount"
    }
    forensic_result = {
        "forensic_score": 28.0,
        "suspicious_regions": [single_visual_anomaly],
        "visual_anomalies": [single_visual_anomaly]
    }

    result = fuse_single_document_evidence(
        quality, ocr_result, forensic_result,
        verification_result=None,
        category=CAT_INVOICE,
        reference_available=False
    )

    # Must be REVIEW REQUIRED, NOT STRONG EVIDENCE OF POSSIBLE TAMPERING
    assert result["verdict"] == VERDICT_REVIEW_REQUIRED
    assert result["verdict"] != VERDICT_STRONG_EVIDENCE
    assert len(result["contributing_signals"]) == 1
    assert result["contributing_signals"][0]["signal"] == "Visual Document Anomaly"
    assert "single" in result["recommended_action"].lower() or "review" in result["recommended_action"].lower()


def test_verdict_ocr_failure_and_incomplete_coverage():
    """
    Test 4: OCR failure and incomplete detector coverage.
    Rule 4: If OCR fails, important fields cannot be checked, detector coverage is incomplete,
    or uncertainty is high, show REVIEW REQUIRED or an explicit limitation.
    Do not silently convert missing evidence to zero risk.
    """
    quality = {"quality_score": 35.0, "blur_variance": 40.0}  # Blurry image
    ocr_result = {
        "full_text": "",
        "mean_confidence": 0.0,
        "error": "Tesseract engine failed to extract text from blurry input",
        "incomplete_coverage": True,
        "fields": {}
    }
    forensic_result = {
        "forensic_score": 10.0,
        "suspicious_regions": [],
        "visual_anomalies": []
    }

    result = fuse_single_document_evidence(
        quality, ocr_result, forensic_result,
        verification_result=None,
        category=CAT_CERTIFICATE,
        reference_available=False
    )

    assert result["verdict"] == VERDICT_REVIEW_REQUIRED
    assert result["risk_score"] > 0.0, "Missing evidence must not silently convert to zero risk"
    assert len(result["limitations"]) > 0
    assert any("OCR" in lim["type"] for lim in result["limitations"])


def test_verdict_comparison_with_known_original_and_changed_name():
    """
    Test 5: Comparison with a known original and a changed name.
    Rule 6: When a reference document is available, use aligned local image differences
    and OCR field differences. Highlight the changed field region when supported by evidence.
    This provides corroborated evidence -> STRONG EVIDENCE OF POSSIBLE TAMPERING.
    """
    align_res = {
        "status": "SUCCESS",
        "alignment_quality_score": 95.0,
        "inlier_count": 120
    }
    comparison_res = {
        "has_alterations": True,
        "ssim_score": 76.5,
        "pixel_diff_pct": 2.8,
        "field_comparisons": [
            {
                "field": "Candidate Name",
                "key": "candidate_name",
                "status": "MISMATCH",
                "ref_val": "Ananya Sen",
                "sub_val": "Vikram Malhotra",
                "severity": "CRITICAL",
                "details": "Candidate Name altered from 'Ananya Sen' to 'Vikram Malhotra'."
            }
        ],
        "changed_regions": [
            {
                "id": 1,
                "bbox": [280, 195, 180, 40],
                "type": "Candidate Name: 'Ananya Sen' -> 'Vikram Malhotra'",
                "severity": "CRITICAL"
            }
        ]
    }
    ref_quality = {"quality_score": 92.0}
    sub_quality = {"quality_score": 91.0}

    result = fuse_comparison_evidence(
        align_res, comparison_res, ref_quality, sub_quality,
        category=CAT_CERTIFICATE, is_reference_verified=True
    )

    assert result["verdict"] == VERDICT_STRONG_EVIDENCE
    assert result["risk_level"] in ["CRITICAL", "HIGH"]
    assert len(result["contributing_signals"]) >= 2
    assert any("Field" in s["signal"] for s in result["contributing_signals"])
    assert any("Structural" in s["signal"] or "Pixel" in s["signal"] for s in result["contributing_signals"])
    assert len(comparison_res["changed_regions"]) == 1
    assert comparison_res["changed_regions"][0]["bbox"] == [280, 195, 180, 40]


