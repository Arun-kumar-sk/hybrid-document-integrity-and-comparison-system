"""
Document Comparison Module (Enhanced Multi-Category Engine)
Supports field-by-field cross-matching across all document categories:
- Fee receipts & Invoices (totals, subtotals, tax, date)
- Academic marksheets (subject marks e.g. 45 to 85, roll no, total marks, GPA)
- Educational certificates (candidate name, qualification, issue date, cert #)
- Transfer certificates (student name, TC #, admission #, DOB)
- General documents

Features edge-tolerant pixel difference, SSIM dissimilarity maps,
spatial OCR token differential, and ground-truth bounding box localization.
"""

import re
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim

from modules.document_types import (
    CAT_FEE_RECEIPT, CAT_MARKSHEET, CAT_CERTIFICATE,
    CAT_TRANSFER_CERTIFICATE, CAT_INVOICE, CAT_GENERAL
)


def compute_edge_tolerant_pixel_difference(
    ref_gray: np.ndarray,
    sub_gray: np.ndarray,
    threshold: int = 28
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Computes absolute pixel difference with edge-artifact suppression.
    Suppresses 1-pixel boundary shifts along sharp document borders and lines
    so that only genuine content changes (characters, ink, stamps) are highlighted.
    """
    # 1. Raw absolute difference
    diff = cv2.absdiff(ref_gray, sub_gray)

    # 2. Extract structural edges from reference document
    ref_edges = cv2.Canny(ref_gray, 80, 200)
    # Dilate edges slightly (1px radius) to capture sub-pixel registration fringe
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_edges = cv2.dilate(ref_edges, edge_kernel, iterations=1)

    # 3. Suppress slight edge shifts (if diff is close to threshold along an edge, dampen it)
    edge_dampened_diff = diff.copy().astype(np.float32)
    edge_mask = dilated_edges > 0
    # Dampen edge diffs by 30% unless it's a huge divergence
    edge_dampened_diff[edge_mask] = np.maximum(0, edge_dampened_diff[edge_mask] - 15)
    edge_dampened_diff = np.clip(edge_dampened_diff, 0, 255).astype(np.uint8)

    # 4. Threshold to binary mask
    _, binary_mask = cv2.threshold(edge_dampened_diff, threshold, 255, cv2.THRESH_BINARY)

    # Clean morphological speckles
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))

    # Diff percentage in document area
    diff_pixels = np.count_nonzero(cleaned_mask)
    total_pixels = ref_gray.shape[0] * ref_gray.shape[1]
    diff_pct = round((diff_pixels / max(1, total_pixels)) * 100.0, 2)

    # Colorized difference heatmap (JET colormap)
    heatmap_colored = cv2.applyColorMap(edge_dampened_diff, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    return heatmap_rgb, cleaned_mask, diff_pct


def compute_ssim_difference(ref_gray: np.ndarray, sub_gray: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Computes Structural Similarity Index (SSIM) and SSIM dissimilarity map.
    Returns:
        (ssim_score: float, ssim_dissimilarity_rgb: np.ndarray, ssim_raw_map: np.ndarray)
    """
    score, ssim_map = ssim(ref_gray, sub_gray, full=True)
    ssim_score = round(float(score) * 100.0, 2)

    # Dissimilarity: 1.0 - ssim_map normalized to [0, 1]
    dissimilarity = (1.0 - ssim_map) / 2.0
    dissimilarity_uint8 = np.clip(dissimilarity * 255.0, 0, 255).astype(np.uint8)

    # Apply INFERNO colormap
    colored_ssim = cv2.applyColorMap(dissimilarity_uint8, cv2.COLORMAP_INFERNO)
    ssim_rgb = cv2.cvtColor(colored_ssim, cv2.COLOR_BGR2RGB)

    return ssim_score, ssim_rgb, dissimilarity


# ---------------------------------------------------------------------------
# Category-Specific Field Comparators
# ---------------------------------------------------------------------------

def compare_marksheet_fields(ref_fields: dict, sub_fields: dict) -> list[dict]:
    """Compares academic marksheet fields, total marks, and subject-level scores."""
    comparisons = []

    # Standard header fields
    header_fields = [
        ("Student Name", "student_name", "string"),
        ("Roll Number", "roll_number", "string"),
        ("Institution Name", "institution", "string"),
        ("Semester", "semester", "string"),
        ("Total Marks", "total_marks", "number"),
        ("CGPA / SGPA", "cgpa", "number"),
        ("Result Status", "result_status", "status")
    ]

    for label, key, vtype in header_fields:
        r_val = ref_fields.get(key)
        s_val = sub_fields.get(key)
        
        status = "MATCH"
        severity = "LOW"
        details = ""

        if r_val is None and s_val is None:
            status = "NOT_DETECTED"
            details = "Field not extracted on either marksheet."
        elif r_val is not None and s_val is None:
            status = "MISSING_IN_SUBMITTED"
            severity = "HIGH"
            details = f"Expected '{r_val}', but absent in submitted document."
        elif r_val is None and s_val is not None:
            status = "NEW_IN_SUBMITTED"
            severity = "MEDIUM"
            details = f"Detected only in submitted marksheet: '{s_val}'."
        else:
            if vtype == "number":
                if r_val != s_val:
                    status = "MISMATCH"
                    severity = "CRITICAL"
                    delta = round(s_val - r_val, 2)
                    sign = "+" if delta > 0 else ""
                    details = f"Value altered from {r_val} to {s_val} (Change: {sign}{delta})."
                else:
                    details = f"Score matches ({r_val})."
            else:
                if str(r_val).strip().lower() != str(s_val).strip().lower():
                    status = "MISMATCH"
                    severity = "CRITICAL" if key in ["roll_number", "student_name", "result_status"] else "HIGH"
                    details = f"Altered from '{r_val}' to '{s_val}'."
                else:
                    details = f"Values match ('{r_val}')."

        comparisons.append({
            "field": label,
            "key": key,
            "reference_value": r_val,
            "submitted_value": s_val,
            "status": status,
            "severity": severity,
            "details": details
        })

    # Subject-by-Subject comparisons (e.g. Mathematics 45 vs 85)
    ref_subjs = {s["subject"].lower(): s for s in ref_fields.get("subjects", [])}
    sub_subjs = {s["subject"].lower(): s for s in sub_fields.get("subjects", [])}

    for s_name_lower, r_s in ref_subjs.items():
        disp_name = r_s["subject"]
        r_obt = r_s["marks_obtained"]
        if s_name_lower in sub_subjs:
            s_obt = sub_subjs[s_name_lower]["marks_obtained"]
            if r_obt != s_obt:
                delta = s_obt - r_obt
                sign = "+" if delta > 0 else ""
                comparisons.append({
                    "field": f"Subject Score: {disp_name}",
                    "key": f"subj_{disp_name}",
                    "reference_value": r_obt,
                    "submitted_value": s_obt,
                    "status": "MISMATCH",
                    "severity": "CRITICAL",
                    "details": f"Subject mark changed from {r_obt} to {s_obt} ({sign}{delta} marks difference)!"
                })
            else:
                comparisons.append({
                    "field": f"Subject Score: {disp_name}",
                    "key": f"subj_{disp_name}",
                    "reference_value": r_obt,
                    "submitted_value": s_obt,
                    "status": "MATCH",
                    "severity": "LOW",
                    "details": f"Marks match ({r_obt})."
                })

    return comparisons


def compare_certificate_fields(ref_fields: dict, sub_fields: dict) -> list[dict]:
    """Compares educational certificate and degree fields."""
    comparisons = []
    keys = [
        ("Candidate Name", "candidate_name"),
        ("Certificate / Serial #", "certificate_number"),
        ("Degree / Certificate Title", "certificate_title"),
        ("Institution Name", "institution"),
        ("Issue Date", "issue_date"),
        ("Division / Honours", "division")
    ]

    for label, key in keys:
        r_val = ref_fields.get(key)
        s_val = sub_fields.get(key)

        status = "MATCH"
        severity = "LOW"
        details = ""

        if r_val is None and s_val is None:
            status = "NOT_DETECTED"
            details = "Field not extracted on either certificate."
        elif r_val is not None and s_val is None:
            status = "MISSING_IN_SUBMITTED"
            severity = "HIGH"
            details = f"Expected '{r_val}', but missing in submitted certificate."
        elif r_val is None and s_val is not None:
            status = "NEW_IN_SUBMITTED"
            severity = "MEDIUM"
            details = f"Field detected only in submitted certificate: '{s_val}'."
        else:
            if str(r_val).strip().lower() != str(s_val).strip().lower():
                status = "MISMATCH"
                severity = "CRITICAL" if key in ["candidate_name", "certificate_number", "certificate_title"] else "HIGH"
                details = f"Altered from '{r_val}' to '{s_val}'."
            else:
                details = f"Values match ('{r_val}')."

        comparisons.append({
            "field": label,
            "key": key,
            "reference_value": r_val,
            "submitted_value": s_val,
            "status": status,
            "severity": severity,
            "details": details
        })

    return comparisons


def compare_tc_fields(ref_fields: dict, sub_fields: dict) -> list[dict]:
    """Compares School / College Transfer Certificate fields."""
    comparisons = []
    keys = [
        ("Student Name", "student_name"),
        ("TC Number", "tc_number"),
        ("Admission / Enrollment #", "admission_number"),
        ("Parent / Guardian Name", "parent_name"),
        ("Date of Birth", "date_of_birth"),
        ("Class Left", "class_left"),
        ("Conduct / Character", "conduct"),
        ("Issue Date", "issue_date")
    ]

    for label, key in keys:
        r_val = ref_fields.get(key)
        s_val = sub_fields.get(key)

        status = "MATCH"
        severity = "LOW"
        details = ""

        if r_val is None and s_val is None:
            status = "NOT_DETECTED"
            details = "Field not extracted on either document."
        elif r_val is not None and s_val is None:
            status = "MISSING_IN_SUBMITTED"
            severity = "HIGH"
            details = f"Expected '{r_val}', but absent in submitted TC."
        elif r_val is None and s_val is not None:
            status = "NEW_IN_SUBMITTED"
            severity = "MEDIUM"
            details = f"Detected only in submitted TC: '{s_val}'."
        else:
            if str(r_val).strip().lower() != str(s_val).strip().lower():
                status = "MISMATCH"
                severity = "CRITICAL" if key in ["student_name", "admission_number", "date_of_birth"] else "HIGH"
                details = f"Altered from '{r_val}' to '{s_val}'."
            else:
                details = f"Values match ('{r_val}')."

        comparisons.append({
            "field": label,
            "key": key,
            "reference_value": r_val,
            "submitted_value": s_val,
            "status": status,
            "severity": severity,
            "details": details
        })

    return comparisons


def compare_fee_and_invoice_fields(ref_fields: dict, sub_fields: dict) -> list[dict]:
    """Compares fee receipts and commercial/educational invoices."""
    comparisons = []
    keys = [
        ("Institution / Vendor", "institution", "string"),
        ("Receipt / Invoice #", "receipt_number", "string"),
        ("Student / Payer", "student_name", "string"),
        ("Date", "date", "string"),
        ("Subtotal Amount", "subtotal", "currency"),
        ("Tax / VAT Amount", "tax", "currency"),
        ("Total Amount", "total", "currency"),
    ]

    for label, key, vtype in keys:
        r_val = ref_fields.get(key)
        s_val = sub_fields.get(key)

        status = "MATCH"
        severity = "LOW"
        details = ""

        if r_val is None and s_val is None:
            status = "NOT_DETECTED"
            details = "Field not extracted on either document."
        elif r_val is not None and s_val is None:
            status = "MISSING_IN_SUBMITTED"
            severity = "HIGH" if key in ["total", "date", "receipt_number"] else "MEDIUM"
            details = f"Expected '{r_val}', but missing in submitted document."
        elif r_val is None and s_val is not None:
            status = "NEW_IN_SUBMITTED"
            severity = "MEDIUM"
            details = f"Detected only in submitted document: '{s_val}'."
        else:
            if vtype == "currency":
                delta = round(s_val - r_val, 2)
                if abs(delta) < 0.02:
                    details = f"Values match exactly ({r_val:.2f})."
                else:
                    status = "MISMATCH"
                    severity = "CRITICAL" if key == "total" else "HIGH"
                    sign = "+" if delta > 0 else ""
                    details = f"Amount altered from {r_val:.2f} to {s_val:.2f} (Difference: {sign}{delta:.2f})."
            else:
                if str(r_val).strip().lower() != str(s_val).strip().lower():
                    status = "MISMATCH"
                    severity = "CRITICAL" if key in ["institution", "receipt_number"] else "HIGH"
                    details = f"Value altered from '{r_val}' to '{s_val}'."
                else:
                    details = f"Values match ('{r_val}')."

        comparisons.append({
            "field": label,
            "key": key,
            "reference_value": r_val,
            "submitted_value": s_val,
            "status": status,
            "severity": severity,
            "details": details
        })

    return comparisons


def compare_fields_by_category(ref_fields: dict, sub_fields: dict, category: str) -> list[dict]:
    """Dispatches comparison according to document category."""
    if category == CAT_MARKSHEET:
        return compare_marksheet_fields(ref_fields, sub_fields)
    elif category == CAT_CERTIFICATE:
        return compare_certificate_fields(ref_fields, sub_fields)
    elif category == CAT_TRANSFER_CERTIFICATE:
        return compare_tc_fields(ref_fields, sub_fields)
    elif category in [CAT_FEE_RECEIPT, CAT_INVOICE]:
        return compare_fee_and_invoice_fields(ref_fields, sub_fields)
    else:
        # General document
        comparisons = []
        for k in ["document_title", "date", "reference_number"]:
            r_val = ref_fields.get(k)
            s_val = sub_fields.get(k)
            if r_val or s_val:
                is_match = (str(r_val).strip().lower() == str(s_val).strip().lower())
                comparisons.append({
                    "field": k.replace("_", " ").title(),
                    "key": k,
                    "reference_value": r_val,
                    "submitted_value": s_val,
                    "status": "MATCH" if is_match else "MISMATCH",
                    "severity": "HIGH" if not is_match else "LOW",
                    "details": "Values match." if is_match else f"Altered from '{r_val}' to '{s_val}'."
                })
        return comparisons


# ---------------------------------------------------------------------------
# Accurate Changed Region Extraction
# ---------------------------------------------------------------------------

def extract_changed_regions(
    binary_diff_mask: np.ndarray,
    ssim_dissimilarity: np.ndarray,
    ref_ocr_data: dict | None = None,
    sub_ocr_data: dict | None = None,
    field_diffs: list[dict] | None = None
) -> list[dict]:
    """
    Localizes changed regions with pixel-level and OCR-token precision.
    Combines:
    1. OCR Word-Level Differential: Spatially matches reference words against submitted words;
       if recognized text diverges, emits exact word bounding box.
    2. Contour-based differences: Extracts localized patches of high SSIM dissimilarity & pixel diff.
    """
    h, w = binary_diff_mask.shape[:2]
    changed_boxes = []
    box_id = 1
    added_box_coords = []

    def _is_overlapping(b1, b2, iou_thresh=0.3):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xx1 = max(x1, x2)
        yy1 = max(y1, y2)
        xx2 = min(x1 + w1, x2 + w2)
        yy2 = min(y1 + h1, y2 + h2)
        inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
        union = (w1 * h1) + (w2 * h2) - inter
        return (inter / max(1, union)) > iou_thresh

    # 1. OCR Token Differential (High Precision)
    if ref_ocr_data and sub_ocr_data:
        ref_words = ref_ocr_data.get("words", [])
        sub_words = sub_ocr_data.get("words", [])

        # For each word in submitted image, find closest corresponding word in reference
        for sw in sub_words:
            sx, sy, sw_w, sw_h = sw["left"], sw["top"], sw["width"], sw["height"]
            s_text = sw["text"].strip().lower()

            # Search in small radius for matching spatial position
            closest_ref = None
            min_dist = float("inf")
            for rw in ref_words:
                rx, ry = rw["left"], rw["top"]
                dist = ((sx - rx) ** 2 + (sy - ry) ** 2) ** 0.5
                if dist < 25.0 and dist < min_dist:
                    min_dist = dist
                    closest_ref = rw

            if closest_ref:
                r_text = closest_ref["text"].strip().lower()
                # If text changed at the exact same spatial slot
                if s_text != r_text and s_text and r_text:
                    # Verify that pixel difference or SSIM is non-zero in this region
                    roi_diff = binary_diff_mask[max(0, sy-2):min(h, sy+sw_h+2), max(0, sx-2):min(w, sx+sw_w+2)]
                    roi_ssim = ssim_dissimilarity[max(0, sy):min(h, sy+sw_h), max(0, sx):min(w, sx+sw_w)]
                    diff_ratio = float(np.count_nonzero(roi_diff)) / max(1, roi_diff.size)
                    mean_roi_ssim = float(np.mean(roi_ssim)) if roi_ssim.size else 0.0
                    # A handful of shifted pixels is common after homography warping;
                    # require meaningful local change, not merely OCR disagreement.
                    if (diff_ratio >= 0.10 and mean_roi_ssim >= 0.075) or mean_roi_ssim >= 0.15:
                        bbox = [int(sx), int(sy), int(sw_w), int(sw_h)]
                        
                        # Determine label
                        label = f"Altered Text: '{closest_ref['text']}' -> '{sw['text']}'"
                        severity = "CRITICAL" if any(c.isdigit() for c in sw['text']) else "HIGH"

                        changed_boxes.append({
                            "id": box_id,
                            "bbox": bbox,
                            "type": label,
                            "severity": severity,
                            "confidence": 95.0,
                            "area": sw_w * sw_h,
                            "source": "OCR Word Differential"
                        })
                        added_box_coords.append(bbox)
                        box_id += 1

    # 2. Contour-based differences (Catches modified lines, stamps, or unread digits)
    ssim_thresh = (ssim_dissimilarity > 0.35).astype(np.uint8) * 255
    combined = cv2.bitwise_or(binary_diff_mask, ssim_thresh)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    merged = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Keep pixel-only regions large enough to be meaningful. Tiny components
        # around normal glyph edges create dozens of boxes on aligned documents.
        if area < 80 or area > (0.30 * h * w):
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        new_b = [int(x), int(y), int(bw), int(bh)]

        # Suppress contour boxes that touch/approach a high-precision OCR-change
        # box. The OCR token box is the better localization for changed text.
        near_ocr = False
        for eb in added_box_coords:
            ex, ey, ew, eh = eb
            pad_x = max(6, int(ew * 0.18))
            pad_y = max(5, int(eh * 0.35))
            if not (x+bw < ex-pad_x or ex+ew+pad_x < x or y+bh < ey-pad_y or ey+eh+pad_y < y):
                near_ocr = True
                break
        if near_ocr or any(_is_overlapping(new_b, eb, iou_thresh=0.15) for eb in added_box_coords):
            continue

        sub_dissim = ssim_dissimilarity[y:y+bh, x:x+bw]
        mean_dissim = float(np.mean(sub_dissim)) if sub_dissim.size else 0.0
        if mean_dissim < 0.22:
            continue

        changed_boxes.append({
            "id": box_id,
            "bbox": new_b,
            "type": "Localized Document Modification",
            "severity": "HIGH" if mean_dissim > 0.4 else "MEDIUM",
            "confidence": min(92.0, 65.0 + mean_dissim * 50.0),
            "area": int(area),
            "source": "Pixel/SSIM Dissimilarity"
        })
        added_box_coords.append(new_b)
        box_id += 1

    # Keep the highest-value localized findings; exact OCR token differences
    # come first, followed by strongest pixel/SSIM regions. IDs remain unique.
    changed_boxes.sort(key=lambda item: (
        0 if item.get("source") == "OCR Word Differential" else 1,
        -float(item.get("confidence", 0)),
        -int(item.get("area", 0))
    ))
    changed_boxes = changed_boxes[:6]
    for idx, item in enumerate(changed_boxes, 1):
        item["id"] = idx
    return changed_boxes


def run_document_comparison(
    reference_img_rgb: np.ndarray,
    aligned_submitted_img_rgb: np.ndarray,
    ref_fields: dict,
    sub_fields: dict,
    category: str = CAT_GENERAL,
    ref_ocr_data: dict | None = None,
    sub_ocr_data: dict | None = None
) -> dict:
    """
    Full comparison pipeline between reference and aligned submitted document.
    """
    ref_gray = cv2.cvtColor(reference_img_rgb, cv2.COLOR_RGB2GRAY)
    sub_gray = cv2.cvtColor(aligned_submitted_img_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Edge-tolerant pixel difference
    diff_heatmap_rgb, binary_diff_mask, diff_pct = compute_edge_tolerant_pixel_difference(ref_gray, sub_gray)

    # 2. SSIM Analysis
    ssim_score, ssim_heatmap_rgb, ssim_dissim = compute_ssim_difference(ref_gray, sub_gray)

    # 3. Category-specific Field Comparisons
    field_diffs = compare_fields_by_category(ref_fields, sub_fields, category)

    # 4. Changed-Region Bounding Boxes
    changed_regions = extract_changed_regions(
        binary_diff_mask, ssim_dissim, ref_ocr_data, sub_ocr_data, field_diffs
    )

    # OCR field parsers can miss a value after alteration (e.g. 15.50 -> 85.50).
    # If a spatially verified OCR token changed and a matching reference field is
    # known, recover the submitted numeric value from that token for comparison.
    for finding in changed_regions:
        if finding.get("source") != "OCR Word Differential":
            continue
        match = re.search(r"""Altered Text: ['"]([^'"]+)['"] -> ['"]([^'"]+)['"]""", finding.get("type", ""))
        if not match:
            continue
        old_token, new_token = match.group(1), match.group(2)
        old_nums = re.findall(r"\d+(?:[.,]\d{1,2})?", old_token.replace(",", ""))
        new_nums = re.findall(r"\d+(?:[.,]\d{1,2})?", new_token.replace(",", ""))
        if not old_nums or not new_nums:
            continue
        try:
            old_value = float(old_nums[-1].replace(",", "."))
            new_value = float(new_nums[-1].replace(",", "."))
        except ValueError:
            continue
        for field in field_diffs:
            ref_val = field.get("reference_value")
            sub_val = field.get("submitted_value")
            key = str(field.get("key", "")).lower()
            if sub_val is None and ref_val is not None and any(k in key for k in ("total", "mark", "amount")):
                try:
                    ref_num = float(ref_val)
                except (TypeError, ValueError):
                    continue
                if abs(ref_num - old_value) < 0.02 and abs(new_value - old_value) > 0.02:
                    field["submitted_value"] = int(new_value) if new_value.is_integer() else new_value
                    field["status"] = "MISMATCH"
                    field["severity"] = "CRITICAL"
                    field["details"] = f"Spatial OCR evidence indicates value changed from {old_value:g} to {new_value:g}."

    # 5. Composite Comparison Risk Score (0 - 100)
    mismatches = [f for f in field_diffs if f["status"] == "MISMATCH"]
    critical_mismatches = [f for f in mismatches if f["severity"] == "CRITICAL"]

    diff_penalty = min(35.0, diff_pct * 3.5)
    ssim_penalty = max(0.0, (100.0 - ssim_score) * 0.45)
    fields_penalty = (len(critical_mismatches) * 35.0) + (len(mismatches) * 15.0)
    regions_penalty = min(20.0, len(changed_regions) * 5.0)

    alteration_risk = round(min(100.0, diff_penalty + ssim_penalty + fields_penalty + regions_penalty), 1)

    return {
        "alteration_risk": alteration_risk,
        "ssim_score": ssim_score,
        "pixel_diff_pct": diff_pct,
        "diff_heatmap": diff_heatmap_rgb,
        "ssim_heatmap": ssim_heatmap_rgb,
        "binary_diff_mask": binary_diff_mask,
        "field_comparisons": field_diffs,
        "changed_regions": changed_regions,
        "has_alterations": bool(
            alteration_risk >= 35.0
            or len(critical_mismatches) > 0
            or any(r.get("source") == "OCR Word Differential" and r.get("severity") == "CRITICAL" for r in changed_regions)
        )
    }
