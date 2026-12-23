"""
OCR Engine & Field Extraction Module
Wraps Tesseract OCR, parses word/line bounding boxes with confidence,
extracts key receipt/invoice fields, and verifies mathematical consistency.
"""

import os
import re
import shutil
import numpy as np
import pytesseract

# Configure Tesseract binary path on Windows or Linux
DEFAULT_WIN_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")
]

TESSERACT_AVAILABLE = False

if shutil.which("tesseract"):
    TESSERACT_AVAILABLE = True
else:
    for win_path in DEFAULT_WIN_PATHS:
        if os.path.exists(win_path):
            pytesseract.pytesseract.tesseract_cmd = win_path
            TESSERACT_AVAILABLE = True
            break


def is_tesseract_ready() -> bool:
    """Checks if Tesseract binary is executable."""
    try:
        ver = pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def extract_text_and_boxes(image_rgb: np.ndarray, psm: int = 3) -> dict:
    """
    Executes Tesseract OCR on the input RGB image.
    Extracts word-level bounding boxes, confidence scores, and line grouping.
    Returns:
        dict containing words list, lines list, full_text, mean_confidence, and status.
    """
    if not is_tesseract_ready():
        return {
            "status": "ERROR",
            "error": "Tesseract OCR engine not found or not configured in system PATH.",
            "words": [],
            "lines": [],
            "full_text": "",
            "mean_confidence": 0.0
        }

    try:
        config = f"--psm {psm}"
        raw_data = pytesseract.image_to_data(image_rgb, output_type=pytesseract.Output.DICT, config=config)
        
        words = []
        confidences = []
        line_dict = {}

        n_boxes = len(raw_data["text"])
        for i in range(n_boxes):
            text = raw_data["text"][i].strip()
            conf = float(raw_data["conf"][i])

            # Filter out empty or whitespace-only tokens
            if not text:
                continue

            box = {
                "id": len(words),
                "text": text,
                "confidence": conf if conf >= 0 else 0.0,
                "left": int(raw_data["left"][i]),
                "top": int(raw_data["top"][i]),
                "width": int(raw_data["width"][i]),
                "height": int(raw_data["height"][i]),
                "line_num": int(raw_data["line_num"][i]),
                "block_num": int(raw_data["block_num"][i]),
                "par_num": int(raw_data["par_num"][i])
            }
            words.append(box)
            if conf >= 0:
                confidences.append(conf)

            # Group into lines
            key = (box["block_num"], box["par_num"], box["line_num"])
            if key not in line_dict:
                line_dict[key] = []
            line_dict[key].append(box)

        # Assemble lines in reading order
        sorted_keys = sorted(line_dict.keys(), key=lambda k: (k[0], k[1], k[2]))
        lines = []
        full_text_lines = []

        for k in sorted_keys:
            w_list = sorted(line_dict[k], key=lambda w: w["left"])
            line_str = " ".join([w["text"] for w in w_list])
            if line_str.strip():
                x_min = min(w["left"] for w in w_list)
                y_min = min(w["top"] for w in w_list)
                x_max = max(w["left"] + w["width"] for w in w_list)
                y_max = max(w["top"] + w["height"] for w in w_list)
                lines.append({
                    "text": line_str,
                    "words": w_list,
                    "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
                    "mean_conf": float(np.mean([w["confidence"] for w in w_list]))
                })
                full_text_lines.append(line_str)

        mean_confidence = float(np.mean(confidences)) if confidences else 0.0
        full_text = "\n".join(full_text_lines)

        return {
            "status": "SUCCESS",
            "words": words,
            "lines": lines,
            "full_text": full_text,
            "mean_confidence": round(mean_confidence, 1),
            "word_count": len(words),
            "line_count": len(lines)
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "error": str(e),
            "words": [],
            "lines": [],
            "full_text": "",
            "mean_confidence": 0.0
        }


def _parse_amount(text: str) -> float | None:
    """Helper to parse currency numbers such as '$12.50', '1,234.50', '45.00'."""
    clean = re.sub(r"[^\d.,]", "", text)
    if not clean:
        return None
    # Handle European format 1.234,50 vs standard 1,234.50
    if "," in clean and "." in clean:
        if clean.find(",") < clean.find("."):
            clean = clean.replace(",", "")
        else:
            clean = clean.replace(".", "").replace(",", ".")
    elif "," in clean and "." not in clean:
        # Check if comma is decimal (e.g. 12,50)
        parts = clean.split(",")
        if len(parts) == 2 and len(parts[1]) == 2:
            clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")
    try:
        return float(clean)
    except ValueError:
        return None


def extract_structured_fields(ocr_result: dict) -> dict:
    """
    Extracts key financial document fields:
    - Merchant Name
    - Invoice / Receipt Number
    - Date & Time
    - Subtotal, Tax/VAT, Tip, Total Amount
    - Line Items
    - Mathematical Consistency Check (Subtotal + Tax == Total)
    - Field Bounding Boxes mapping
    """
    if ocr_result.get("status") != "SUCCESS" or not ocr_result.get("lines"):
        return {
            "merchant": None,
            "receipt_number": None,
            "date": None,
            "subtotal": None,
            "tax": None,
            "tip": None,
            "total": None,
            "line_items": [],
            "math_check": {
                "is_consistent": True,
                "message": "Insufficient data to verify arithmetic consistency."
            },
            "field_bboxes": {}
        }

    lines = ocr_result["lines"]
    full_text = ocr_result["full_text"]
    field_bboxes = {}

    merchant = None
    receipt_num = None
    date_val = None
    subtotal_val = None
    tax_val = None
    tip_val = None
    total_val = None
    line_items = []

    # 1. Merchant Name Heuristic: First 1-3 non-empty lines that don't look like dates or amounts
    for line in lines[:3]:
        lt = line["text"].strip()
        # Skip if line contains numbers only or keywords
        if re.search(r"\b(receipt|invoice|bill|tax|date|tel|phone|store #)\b", lt, re.IGNORECASE):
            continue
        if len(lt) > 2 and any(c.isalpha() for c in lt):
            merchant = lt
            field_bboxes["merchant"] = line["bbox"]
            break

    # 2. Date Regex
    date_patterns = [
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
        r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b"
    ]
    for line in lines:
        for pat in date_patterns:
            m = re.search(pat, line["text"], re.IGNORECASE)
            if m and not date_val:
                date_val = m.group(0)
                field_bboxes["date"] = line["bbox"]
                break
        if date_val:
            break

    # 3. Receipt / Invoice Number Regex
    inv_pat = r"\b(?:Invoice|Receipt|Bill|Order|Trans|Ref|Ticket)\s*(?:#|No|Num|Number|ID)?[:.\s]*([A-Za-z0-9\-_]{3,})\b"
    for line in lines:
        m = re.search(inv_pat, line["text"], re.IGNORECASE)
        if m and not receipt_num:
            receipt_num = m.group(1)
            field_bboxes["receipt_number"] = line["bbox"]
            break

    # 4. Total Amount Regex (Prioritized)
    total_patterns = [
        r"\b(?:Grand\s+Total|Total\s+Due|Amount\s+Due|Balance\s+Due|Total\s+Amount)[\s:]*[$€£₹]?\s*([0-9]+[.,][0-9]{2})\b",
        r"\bTotal[\s:]*[$€£₹]?\s*([0-9]+[.,][0-9]{2})\b"
    ]
    for pat in total_patterns:
        for line in reversed(lines):  # Search from bottom up for Total
            m = re.search(pat, line["text"], re.IGNORECASE)
            if m and total_val is None:
                amt = _parse_amount(m.group(1))
                if amt is not None:
                    total_val = amt
                    field_bboxes["total"] = line["bbox"]
                    break
        if total_val is not None:
            break

    # 5. Subtotal Regex
    subtotal_pat = r"\b(?:Subtotal|Sub\s+Total|Net\s+Amount)[\s:]*[$€£₹]?\s*([0-9]+[.,][0-9]{2})\b"
    for line in lines:
        m = re.search(subtotal_pat, line["text"], re.IGNORECASE)
        if m and subtotal_val is None:
            amt = _parse_amount(m.group(1))
            if amt is not None:
                subtotal_val = amt
                field_bboxes["subtotal"] = line["bbox"]
                break

    # 6. Tax / VAT Regex (handles optional rate e.g. TAX (9.0%) $1.28)
    tax_pat = r"\b(?:Tax|VAT|GST|HST)\b.*?(?:[$€£₹]\s*)?([0-9]+[.,][0-9]{2})\b"
    for line in lines:
        m = re.search(tax_pat, line["text"], re.IGNORECASE)
        if m and tax_val is None:
            amt = _parse_amount(m.group(1))
            if amt is not None:
                tax_val = amt
                field_bboxes["tax"] = line["bbox"]
                break

    # 7. Line Items Parser Heuristic (Item name ... Qty ... Price)
    for line in lines:
        lt = line["text"].strip()
        # Skip totals/headers
        if re.search(r"\b(total|subtotal|tax|vat|gst|balance|due|cash|change|visa|mastercard)\b", lt, re.IGNORECASE):
            continue
        # Look for line ending in an amount
        m_item = re.search(r"^(.*?)\s+[$€£₹]?\s*([0-9]+[.,][0-9]{2})$", lt)
        if m_item:
            desc = m_item.group(1).strip()
            item_price = _parse_amount(m_item.group(2))
            if desc and item_price is not None and item_price > 0:
                line_items.append({
                    "description": desc,
                    "amount": item_price,
                    "bbox": line["bbox"]
                })

    # 8. Mathematical Consistency Verification
    math_check = {
        "is_consistent": True,
        "subtotal": subtotal_val,
        "tax": tax_val,
        "total": total_val,
        "expected_total": None,
        "discrepancy": 0.0,
        "severity": "LOW",
        "message": "Mathematical verification complete."
    }

    if total_val is not None and subtotal_val is not None:
        calc_tax = tax_val if tax_val is not None else 0.0
        expected = round(subtotal_val + calc_tax, 2)
        diff = round(abs(total_val - expected), 2)
        math_check["expected_total"] = expected
        math_check["discrepancy"] = diff

        # If difference exceeds standard rounding tolerance (e.g. 0.05)
        if diff > 0.05:
            math_check["is_consistent"] = False
            math_check["severity"] = "CRITICAL" if diff > 1.0 else "MEDIUM"
            math_check["message"] = (
                f"ARITHMETIC DISCREPANCY DETECTED: Extracted Total ({total_val:.2f}) does not match "
                f"Subtotal ({subtotal_val:.2f}) + Tax ({calc_tax:.2f}) = {expected:.2f} (Discrepancy: ${diff:.2f}). "
                f"Strong indicator of altered total or modified line items!"
            )
        else:
            math_check["message"] = f"Valid: Subtotal ({subtotal_val:.2f}) + Tax ({calc_tax:.2f}) matches Total ({total_val:.2f})."
    elif total_val is not None and line_items:
        items_sum = round(sum(it["amount"] for it in line_items), 2)
        # Check against subtotal or total
        target = subtotal_val if subtotal_val is not None else total_val
        diff = round(abs(target - items_sum), 2)
        if diff > 0.10:
            math_check["message"] = (
                f"Notice: Sum of detected line items ({items_sum:.2f}) differs from stated amount ({target:.2f}) "
                f"by ${diff:.2f}. May indicate missing line items or tampered figures."
            )

    return {
        "merchant": merchant,
        "receipt_number": receipt_num,
        "date": date_val,
        "subtotal": subtotal_val,
        "tax": tax_val,
        "tip": tip_val,
        "total": total_val,
        "line_items": line_items,
        "math_check": math_check,
        "field_bboxes": field_bboxes
    }


def process_document_ocr_and_fields(
    image_rgb: np.ndarray,
    category_selection: str = "AUTO",
    psm: int = 3
) -> dict:
    """
    Executes OCR and runs multi-category field extraction based on either
    automatic classification or explicit user selection.
    """
    from modules.document_types import (
        CAT_AUTO, detect_document_category, extract_category_fields
    )

    ocr_res = extract_text_and_boxes(image_rgb, psm=psm)
    if ocr_res.get("status") != "SUCCESS":
        ocr_res["category"] = category_selection
        ocr_res["fields"] = {}
        return ocr_res

    full_text = ocr_res.get("full_text", "")

    # Automatic detection if selected or default
    inferred_cat, conf, reasons = detect_document_category(ocr_res, full_text)

    chosen_category = inferred_cat if category_selection == CAT_AUTO or not category_selection else category_selection

    # Extract fields tailored to chosen category
    fields = extract_category_fields(ocr_res, chosen_category)

    ocr_res["category"] = chosen_category
    ocr_res["inferred_category"] = inferred_cat
    ocr_res["category_confidence"] = conf
    ocr_res["category_reasons"] = reasons
    ocr_res["fields"] = fields

    return ocr_res
