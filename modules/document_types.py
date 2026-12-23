"""
Document Types & Category Schemas Module
Defines schemas, field configurations, automatic category classification,
and specialized validation rules for:
1. College Fee Receipts & Payment Receipts
2. Academic Marksheets & Semester Grade Sheets
3. Educational Certificates & Degrees
4. School / College Transfer Certificates (TC)
5. Educational & Commercial Invoices
6. General Documents
"""

import re
from typing import Any

# Supported Document Category Identifiers
CAT_AUTO = "AUTO"
CAT_FEE_RECEIPT = "FEE_RECEIPT"
CAT_MARKSHEET = "MARKSHEET"
CAT_CERTIFICATE = "EDUCATIONAL_CERTIFICATE"
CAT_TRANSFER_CERTIFICATE = "TRANSFER_CERTIFICATE"
CAT_INVOICE = "INVOICE"
CAT_GENERAL = "GENERAL_DOCUMENT"

DOCUMENT_CATEGORIES = {
    CAT_AUTO: {
        "label": "Automatic Detection",
        "description": "Automatically infers category from OCR text, layout cues, and keyword densities."
    },
    CAT_FEE_RECEIPT: {
        "label": "College Fee / Payment Receipt",
        "description": "Tuition, hostel, examination, and college admission fee payment vouchers."
    },
    CAT_MARKSHEET: {
        "label": "Academic Marksheet / Grade Sheet",
        "description": "Semester grade cards, university marks statements, GPA, and subject lists."
    },
    CAT_CERTIFICATE: {
        "label": "Educational Certificate / Degree",
        "description": "Degree diplomas, provisional certificates, and course completion certificates."
    },
    CAT_TRANSFER_CERTIFICATE: {
        "label": "Transfer Certificate (TC)",
        "description": "School/college leaving certificates, migration certificates, and conduct records."
    },
    CAT_INVOICE: {
        "label": "Invoice / Financial Document",
        "description": "Educational supply invoices, corporate billing, procurement, and fee invoices."
    },
    CAT_GENERAL: {
        "label": "General Document",
        "description": "Generic documents, letters, agreements, and standard scanned texts."
    }
}


# Category Detection Keywords & Heuristics
CATEGORY_KEYWORDS = {
    CAT_MARKSHEET: [
        r"\b(?:mark\s*sheet|marks\s*statement|statement\s*of\s*marks|grade\s*sheet|grade\s*card|semester|examination|cgpa|sgpa|gpa|credits|roll\s*no|reg(?:istration)?\s*no|subject\s*code|maximum\s*marks|marks\s*obtained|result\s*status)\b"
    ],
    CAT_CERTIFICATE: [
        r"\b(?:certificate\s*of|degree\s*of|this\s*is\s*to\s*certify|has\s*been\s*conferred|admitted\s*to\s*the\s*degree|bachelor\s*of|master\s*of|diploma|provisional\s*certificate|convocation|division|honours|honors|course\s*completion)\b"
    ],
    CAT_TRANSFER_CERTIFICATE: [
        r"\b(?:transfer\s*certificate|school\s*leaving|college\s*leaving|migration\s*certificate|date\s*of\s*birth|class\s*in\s*which|reason\s*for\s*leaving|character\s*and\s*conduct|admission\s*number|tc\s*no|general\s*conduct)\b"
    ],
    CAT_FEE_RECEIPT: [
        r"\b(?:fee\s*receipt|tuition\s*fee|college\s*fee|hostel\s*fee|admission\s*fee|exam\s*fee|payment\s*receipt|receipt\s*no|fee\s*structure|challan|received\s*with\s*thanks|balance\s*due)\b"
    ],
    CAT_INVOICE: [
        r"\b(?:tax\s*invoice|commercial\s*invoice|invoice\s*(?:no|#)|billed?\s*to|ship\s*to|subtotal|gstin|vat\s*no|hsn|unit\s*price|quantity|po\s*number)\b"
    ]
}


def detect_document_category(ocr_data: dict, full_text: str = None) -> tuple[str, float, list[str]]:
    """
    Infers document category using OCR text patterns and keyword densities.
    Returns: (predicted_category, confidence_score, reasons)
    """
    if not full_text:
        full_text = ocr_data.get("full_text", "")

    if not full_text.strip():
        return CAT_GENERAL, 10.0, ["Empty or unreadable text; defaulted to General Document forensics."]

    full_lower = full_text.lower()
    scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    match_evidence = {cat: [] for cat in CATEGORY_KEYWORDS}

    for cat, patterns in CATEGORY_KEYWORDS.items():
        for pat in patterns:
            matches = re.findall(pat, full_lower)
            if matches:
                scores[cat] += len(matches) * 20
                match_evidence[cat].extend(matches[:4])

    # Contextual boosters
    # Marksheet booster: presence of numbers looking like marks/grades or subject codes
    if re.search(r"\b(?:sub|subject|course)\b", full_lower) and re.search(r"\b(?:pass|fail|distinction|first\s*class)\b", full_lower):
        scores[CAT_MARKSHEET] += 40
        match_evidence[CAT_MARKSHEET].append("Pass/Fail grading markers")

    # Certificate booster: presence of ceremonial phrasing
    if "certify that" in full_lower or "conferred upon" in full_lower:
        scores[CAT_CERTIFICATE] += 50
        match_evidence[CAT_CERTIFICATE].append("Ceremonial award phrase")

    # TC booster:
    if "transfer certificate" in full_lower or "leaving certificate" in full_lower:
        scores[CAT_TRANSFER_CERTIFICATE] += 60

    # Fee receipt booster: presence of fees heads and currency
    if "fee" in full_lower and any(w in full_lower for w in ["receipt", "challan", "paid", "balance"]):
        scores[CAT_FEE_RECEIPT] += 40

    best_cat = max(scores, key=scores.get)
    best_score = scores[best_cat]

    if best_score < 30:
        return CAT_GENERAL, 35.0, ["Generic document structure without strong category-specific keywords."]

    confidence = min(98.0, 45.0 + (best_score * 0.7))
    reasons = [f"Detected keywords: {', '.join(set(match_evidence[best_cat]))}"]

    return best_cat, round(confidence, 1), reasons


# Helper parsers
def _clean_amount(text: str) -> float | None:
    clean = re.sub(r"[^\d.,]", "", text)
    if not clean:
        return None
    if "," in clean and "." in clean:
        if clean.find(",") < clean.find("."):
            clean = clean.replace(",", "")
        else:
            clean = clean.replace(".", "").replace(",", ".")
    elif "," in clean:
        parts = clean.split(",")
        if len(parts) == 2 and len(parts[1]) == 2:
            clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")
    try:
        return float(clean)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Specialized Field Extractors for Each Document Category
# ---------------------------------------------------------------------------

def extract_fee_receipt_fields(ocr_data: dict) -> dict:
    """Extracts college fee payment receipt fields and validates arithmetic."""
    lines = ocr_data.get("lines", [])
    full_text = ocr_data.get("full_text", "")
    bboxes = {}

    receipt_no = None
    student_name = None
    enrollment_no = None
    institution = None
    date_val = None
    subtotal_val = None
    discount_val = None
    tax_val = None
    total_val = None
    fee_heads = []

    # Institution name: top 1-3 lines
    for line in lines[:3]:
        lt = line["text"].strip()
        if len(lt) > 3 and not re.search(r"\b(receipt|date|tel|phone|no)\b", lt, re.IGNORECASE):
            institution = lt
            bboxes["institution"] = line["bbox"]
            break

    # Receipt #
    m_rc = re.search(r"\b(?:Receipt|Voucher|Challan)\s*(?:#|No|Number)?[:.\s]*([A-Za-z0-9\-_/]+)\b", full_text, re.IGNORECASE)
    if m_rc:
        receipt_no = m_rc.group(1)

    # Student Name / Payer
    m_st = re.search(r"\b(?:Student\s*Name|Student|Payer|Name|Received\s*From)[:.\s]*([A-Za-z\s.]{3,35})\b", full_text, re.IGNORECASE)
    if m_st:
        student_name = m_st.group(1).strip()

    # Roll / Enrollment #
    m_en = re.search(r"\b(?:Roll|Enrollment|Reg(?:istration)?|Adm(?:ission)?)\s*(?:#|No|Number)?[:.\s]*([A-Za-z0-9\-_]+)\b", full_text, re.IGNORECASE)
    if m_en:
        enrollment_no = m_en.group(1)

    # Date
    m_dt = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", full_text)
    if m_dt:
        date_val = m_dt.group(1)

    # Totals and Subtotals
    for line in reversed(lines):
        lt = line["text"]
        if total_val is None:
            m_tot = re.search(r"\b(?:Total\s*Paid|Total\s*Amount|Grand\s*Total|Total)[:.\s]*[$€£₹]?\s*([0-9]+[.,][0-9]{2})\b", lt, re.IGNORECASE)
            if m_tot:
                total_val = _clean_amount(m_tot.group(1))
                bboxes["total"] = line["bbox"]
        if subtotal_val is None:
            m_sub = re.search(r"\b(?:Subtotal|Tuition\s*Fee|Total\s*Fee)[:.\s]*[$€£₹]?\s*([0-9]+[.,][0-9]{2})\b", lt, re.IGNORECASE)
            if m_sub:
                subtotal_val = _clean_amount(m_sub.group(1))
                bboxes["subtotal"] = line["bbox"]

    # Line Items (Tuition, Library, Lab, Sports, Hostel)
    fee_patterns = [
        r"(Tuition\s*Fee.*?[$€£₹]?\s*[0-9]+[.,][0-9]{2})",
        r"(Library\s*Fee.*?[$€£₹]?\s*[0-9]+[.,][0-9]{2})",
        r"(Laboratory|Lab\s*Fee.*?[$€£₹]?\s*[0-9]+[.,][0-9]{2})",
        r"(Examination|Exam\s*Fee.*?[$€£₹]?\s*[0-9]+[.,][0-9]{2})",
        r"(Hostel|Mess\s*Fee.*?[$€£₹]?\s*[0-9]+[.,][0-9]{2})",
        r"(Sports|Activity\s*Fee.*?[$€£₹]?\s*[0-9]+[.,][0-9]{2})",
    ]
    for line in lines:
        for pat in fee_patterns:
            m_f = re.search(pat, line["text"], re.IGNORECASE)
            if m_f:
                fee_heads.append(line["text"].strip())
                break

    # Arithmetic Consistency
    math_check = {
        "is_consistent": True,
        "message": "Fee arithmetic verification completed.",
        "discrepancy": 0.0,
        "severity": "LOW"
    }

    if total_val is not None and subtotal_val is not None:
        calc_tax = tax_val if tax_val is not None else 0.0
        expected = round(subtotal_val + calc_tax, 2)
        diff = round(abs(total_val - expected), 2)
        if diff > 0.05:
            math_check["is_consistent"] = False
            math_check["discrepancy"] = diff
            math_check["severity"] = "CRITICAL" if diff > 1.0 else "MEDIUM"
            math_check["message"] = (
                f"ARITHMETIC MISMATCH: Extracted Total ({total_val:.2f}) does not match "
                f"Subtotal ({subtotal_val:.2f}) + Tax ({calc_tax:.2f}) = {expected:.2f} (Discrepancy: ${diff:.2f})."
            )

    return {
        "category": CAT_FEE_RECEIPT,
        "institution": institution,
        "receipt_number": receipt_no,
        "student_name": student_name,
        "enrollment_number": enrollment_no,
        "date": date_val,
        "subtotal": subtotal_val,
        "tax": tax_val,
        "total": total_val,
        "fee_heads": fee_heads,
        "math_check": math_check,
        "field_bboxes": bboxes
    }


def extract_marksheet_fields(ocr_data: dict) -> dict:
    """Extracts student marksheet fields, subject-wise scores, and total marks."""
    lines = ocr_data.get("lines", [])
    full_text = ocr_data.get("full_text", "")
    bboxes = {}

    student_name = None
    roll_no = None
    reg_no = None
    institution = None
    exam_name = None
    semester = None
    total_marks = None
    max_marks = None
    cgpa_val = None
    result_status = None
    subjects = []

    # Institution
    for line in lines[:3]:
        lt = line["text"].strip()
        if len(lt) > 4 and not re.search(r"\b(name|roll|reg|date|semester)\b", lt, re.IGNORECASE):
            institution = lt
            bboxes["institution"] = line["bbox"]
            break

    # Student Name (bounded so it doesn't bleed into adjacent columns like ROLL NO)
    m_name = re.search(
        r"\b(?:Student\s*Name|Candidate\s*Name|Name)[:.\s]*([A-Za-z\s.]{2,30}?)(?=\s*(?:\b(?:Roll|Reg|Enrollment|Father|Mother|Adm|Date|Year|Sem)\b|\n|\r|$))",
        full_text, re.IGNORECASE
    )
    if m_name:
        student_name = m_name.group(1).strip()

    # Roll / Registration
    m_roll = re.search(r"\b(?:Roll\s*No|Roll\s*Number)[:.\s]*([A-Za-z0-9\-_]+)\b", full_text, re.IGNORECASE)
    if m_roll:
        roll_no = m_roll.group(1)
        bboxes["roll_number"] = [0, 0, 0, 0]

    m_reg = re.search(r"\b(?:Reg(?:istration)?\s*No|Enrollment\s*No)[:.\s]*([A-Za-z0-9\-_]+)\b", full_text, re.IGNORECASE)
    if m_reg:
        reg_no = m_reg.group(1)

    # Examination / Semester
    m_sem = re.search(r"\b(?:Semester|Sem|Year)[:.\s]*([0-9IVX]+)\b", full_text, re.IGNORECASE)
    if m_sem:
        semester = m_sem.group(1)

    # Result Status (PASS / FAIL / PROMOTED)
    m_res = re.search(r"\b(?:Result|Status)[:.\s]*([A-Za-z\s]+)\b", full_text, re.IGNORECASE)
    if m_res:
        candidate = m_res.group(1).strip().upper()
        for valid_s in ["PASS", "FAIL", "PROMOTED", "DISTINCTION", "FIRST CLASS", "SECOND CLASS"]:
            if valid_s in candidate:
                result_status = valid_s
                break

    # CGPA / SGPA
    m_gpa = re.search(r"\b(?:CGPA|SGPA|GPA)[:.\s]*([0-9]{1,2}[.,][0-9]{1,2})\b", full_text, re.IGNORECASE)
    if m_gpa:
        try:
            cgpa_val = float(m_gpa.group(1).replace(",", "."))
        except ValueError:
            pass

    # Total Marks Obtained vs Max Marks
    m_obt = re.search(r"\b(?:Marks\s*Obtained|Total\s*Obtained|Grand\s*Total|Aggregate)[:.\s]*([0-9]{2,4})\b", full_text, re.IGNORECASE)
    if m_obt:
        try:
            total_marks = int(m_obt.group(1))
        except ValueError:
            pass

    m_max = re.search(r"\b(?:Max\s*Marks|Maximum\s*Marks|Total\s*Marks)[:.\s]*([0-9]{2,4})\b", full_text, re.IGNORECASE)
    if m_max:
        try:
            max_marks = int(m_max.group(1))
        except ValueError:
            pass

    # Fallback for single "Total: 360/500" format
    if total_marks is None and max_marks is None:
        m_tot_slash = re.search(r"\bTotal[:.\s]*([0-9]{2,4})\s*/\s*([0-9]{2,4})\b", full_text, re.IGNORECASE)
        if m_tot_slash:
            try:
                total_marks = int(m_tot_slash.group(1))
                max_marks = int(m_tot_slash.group(2))
            except ValueError:
                pass

    # Extract Subject Rows (supports subject codes like C8401, MA405 followed by subject name, max, obtained, status)
    for line in lines:
        lt = line["text"].strip()
        m_subj = re.search(
            r"^(?:[A-Za-z0-9\-]+\s+)?([A-Za-z\s\-]{3,35}?)\s+([0-9]{2,3})\s+([0-9]{2,3})\s*(?:PASS|FAIL)?\b",
            lt, re.IGNORECASE
        )
        if m_subj:
            s_name = m_subj.group(1).strip()
            # Filter headers
            if not re.search(r"\b(subject|maximum|minimum|obtained|total|marks|grade|code|result)\b", s_name, re.IGNORECASE):
                try:
                    s_max = int(m_subj.group(2))
                    s_obt = int(m_subj.group(3))
                    subjects.append({
                        "subject": s_name,
                        "max_marks": s_max,
                        "marks_obtained": s_obt,
                        "bbox": line["bbox"]
                    })
                except ValueError:
                    pass

    # Arithmetic Consistency for Marksheet
    math_check = {
        "is_consistent": True,
        "message": "Marksheet scores consistent.",
        "discrepancy": 0.0,
        "severity": "LOW"
    }

    if subjects and total_marks is not None:
        computed_sum = sum(s["marks_obtained"] for s in subjects)
        if computed_sum != total_marks:
            diff = abs(total_marks - computed_sum)
            # Only flag if more than 2 subjects were parsed
            if len(subjects) >= 2:
                math_check["is_consistent"] = False
                math_check["discrepancy"] = float(diff)
                math_check["severity"] = "CRITICAL" if diff > 5 else "MEDIUM"
                math_check["message"] = (
                    f"SCORE DISCREPANCY: Sum of extracted subject marks ({computed_sum}) does not match "
                    f"declared Total Marks ({total_marks}) (Discrepancy: {diff} marks)!"
                )

    return {
        "category": CAT_MARKSHEET,
        "institution": institution,
        "student_name": student_name,
        "roll_number": roll_no,
        "registration_number": reg_no,
        "semester": semester,
        "total_marks": total_marks,
        "max_marks": max_marks,
        "cgpa": cgpa_val,
        "result_status": result_status,
        "subjects": subjects,
        "math_check": math_check,
        "field_bboxes": bboxes
    }


def extract_certificate_fields(ocr_data: dict) -> dict:
    """Extracts educational degree and completion certificate fields."""
    lines = ocr_data.get("lines", [])
    full_text = ocr_data.get("full_text", "")
    bboxes = {}

    institution = None
    certificate_title = None
    candidate_name = None
    qualification = None
    division = None
    issue_date = None
    certificate_no = None

    # Institution name: top lines
    for line in lines[:3]:
        lt = line["text"].strip()
        if len(lt) > 4 and not re.search(r"\b(certificate|certify|date|no|roll)\b", lt, re.IGNORECASE):
            institution = lt
            bboxes["institution"] = line["bbox"]
            break

    # Certificate Title
    for pat in [
        r"(Bachelor\s*of\s*[A-Za-z\s]+)",
        r"(Master\s*of\s*[A-Za-z\s]+)",
        r"(Doctor\s*of\s*[A-Za-z\s]+)",
        r"(Diploma\s*in\s*[A-Za-z\s]+)",
        r"(Certificate\s*of\s*[A-Za-z\s]+)",
        r"(Degree\s*of\s*[A-Za-z\s]+)"
    ]:
        m = re.search(pat, full_text, re.IGNORECASE)
        if m:
            certificate_title = m.group(1).strip()
            break

    # Candidate Name (e.g. "This is to certify that [Name] has been conferred...")
    m_cand = re.search(r"(?:certify\s*that|conferred\s*upon|awarded\s*to)\s*([A-Za-z\s.]{3,35})\b", full_text, re.IGNORECASE)
    if m_cand:
        candidate_name = m_cand.group(1).strip()
    else:
        m_name2 = re.search(r"\b(?:Name)[:.\s]*([A-Za-z\s.]{3,35})\b", full_text, re.IGNORECASE)
        if m_name2:
            candidate_name = m_name2.group(1).strip()

    # Division / Honors
    m_div = re.search(r"\b(?:Division|Class|Grade)[:.\s]*([A-Za-z\s]+(?:Class|Division|Distinction|Honou?rs))\b", full_text, re.IGNORECASE)
    if m_div:
        division = m_div.group(1).strip()

    # Certificate / Serial #
    m_cert = re.search(r"\b(?:Certificate\s*No|Cert\s*No|Serial\s*No|Reg(?:istration)?\s*No)[:.\s]*([A-Za-z0-9\-_/]+)\b", full_text, re.IGNORECASE)
    if m_cert:
        certificate_no = m_cert.group(1)

    # Date
    m_dt = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", full_text)
    if m_dt:
        issue_date = m_dt.group(1)

    return {
        "category": CAT_CERTIFICATE,
        "institution": institution,
        "certificate_title": certificate_title,
        "candidate_name": candidate_name,
        "division": division,
        "issue_date": issue_date,
        "certificate_number": certificate_no,
        "field_bboxes": bboxes
    }


def extract_transfer_certificate_fields(ocr_data: dict) -> dict:
    """Extracts School / College Transfer Certificate (TC) details."""
    full_text = ocr_data.get("full_text", "")
    lines = ocr_data.get("lines", [])
    bboxes = {}

    institution = None
    tc_number = None
    student_name = None
    admission_no = None
    parent_name = None
    dob = None
    class_left = None
    conduct = None
    issue_date = None

    # Institution
    for line in lines[:3]:
        lt = line["text"].strip()
        if len(lt) > 4 and not re.search(r"\b(transfer|certificate|tc|no|date)\b", lt, re.IGNORECASE):
            institution = lt
            bboxes["institution"] = line["bbox"]
            break

    # TC #
    m_tc = re.search(r"\b(?:TC\s*No|Transfer\s*Cert(?:ificate)?\s*No|Serial\s*No)[:.\s]*([A-Za-z0-9\-_/]+)\b", full_text, re.IGNORECASE)
    if m_tc:
        tc_number = m_tc.group(1)

    # Student Name
    m_name = re.search(r"\b(?:Name\s*of\s*Pupil|Student\s*Name|Name)[:.\s]*([A-Za-z\s.]{3,35})\b", full_text, re.IGNORECASE)
    if m_name:
        student_name = m_name.group(1).strip()

    # Many school TCs print all numbered labels first and all values in a
    # separate column. In that layout, regex can mistakenly capture "of Pupil"
    # as the name. Recover the first plausible person-name line after Admission No.
    if not student_name or re.search(r"\b(of pupil|student|name)\b", student_name, re.IGNORECASE):
        line_texts = [str(line.get("text", "")).strip() for line in lines]
        adm_idx = next((i for i, text in enumerate(line_texts) if re.search(r"admission\s*no", text, re.IGNORECASE)), -1)
        candidates = line_texts[adm_idx + 1:] if adm_idx >= 0 else line_texts
        for candidate in candidates:
            if re.fullmatch(r"[A-Za-z][A-Za-z.'-]+\s+[A-Za-z][A-Za-z.'-]+", candidate):
                if not re.search(r"(class|passed|indian|good|principal|teacher|signature|school|certificate)", candidate, re.IGNORECASE):
                    student_name = candidate
                    break

    # Admission / Enrollment #
    m_adm = re.search(r"\b(?:Admission\s*No|Enrollment\s*No|Scholar\s*No)[:.\s]*([A-Za-z0-9\-_/]+)\b", full_text, re.IGNORECASE)
    if m_adm:
        admission_no = m_adm.group(1)

    # Parent / Guardian Name
    m_par = re.search(r"\b(?:Father(?:'s)?\s*Name|Mother(?:'s)?\s*Name|Guardian)[:.\s]*([A-Za-z\s.]{3,35})\b", full_text, re.IGNORECASE)
    if m_par:
        parent_name = m_par.group(1).strip()

    # Date of Birth
    m_dob = re.search(r"\b(?:Date\s*of\s*Birth|DOB)[:.\s]*([A-Za-z0-9\s/-]+?)(?=\b(?:Class|Father|Admission|$))\b", full_text, re.IGNORECASE)
    if m_dob:
        dob = m_dob.group(1).strip()
    if not dob:
        # On tabular TCs, labels and values may be printed in separate columns;
        # the DOB label is then not adjacent to its value in OCR reading order.
        date_match = re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", full_text)
        if date_match:
            dob = date_match.group(0)

    # Class Left
    m_cl = re.search(r"\b(?:Class\s*in\s*which\s*the\s*pupil\s*last\s*studied|Class\s*Left)[:.\s]*([A-Za-z0-9\s\-]+)\b", full_text, re.IGNORECASE)
    if m_cl:
        class_left = m_cl.group(1).strip()

    # Conduct / Character
    m_cond = re.search(r"\b(?:General\s*Conduct|Character)[:.\s]*([A-Za-z\s]+)\b", full_text, re.IGNORECASE)
    if m_cond:
        conduct = m_cond.group(1).strip()

    # Date of Issue
    m_dt = re.search(r"\b(?:Date\s*of\s*Issue|Date)[:.\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", full_text, re.IGNORECASE)
    if m_dt:
        issue_date = m_dt.group(1)

    return {
        "category": CAT_TRANSFER_CERTIFICATE,
        "institution": institution,
        "tc_number": tc_number,
        "student_name": student_name,
        "admission_number": admission_no,
        "parent_name": parent_name,
        "date_of_birth": dob,
        "class_left": class_left,
        "conduct": conduct,
        "issue_date": issue_date,
        "field_bboxes": bboxes
    }


def extract_invoice_fields(ocr_data: dict) -> dict:
    """Extracts commercial and educational invoice fields and verifies line items and taxes."""
    from modules.ocr_engine import extract_structured_fields
    base = extract_structured_fields(ocr_data)
    base["category"] = CAT_INVOICE
    return base


def extract_general_document_fields(ocr_data: dict) -> dict:
    """Extracts general document metadata without forcing domain-specific constraints."""
    lines = ocr_data.get("lines", [])
    full_text = ocr_data.get("full_text", "")

    title = lines[0]["text"].strip() if lines else None
    
    # Generic date search
    m_dt = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", full_text)
    doc_date = m_dt.group(1) if m_dt else None

    # Reference or ID
    m_ref = re.search(r"\b(?:Ref|Doc|File|ID|Number)\s*(?:#|No|Number)?[:.\s]*([A-Za-z0-9\-_/]+)\b", full_text, re.IGNORECASE)
    ref_no = m_ref.group(1) if m_ref else None

    return {
        "category": CAT_GENERAL,
        "document_title": title,
        "date": doc_date,
        "reference_number": ref_no,
        "line_count": len(lines),
        "word_count": ocr_data.get("word_count", 0),
        "field_bboxes": {}
    }


def extract_category_fields(ocr_data: dict, category_id: str) -> dict:
    """Dispatcher to extract fields according to chosen or detected document category."""
    if category_id == CAT_MARKSHEET:
        return extract_marksheet_fields(ocr_data)
    elif category_id == CAT_CERTIFICATE:
        return extract_certificate_fields(ocr_data)
    elif category_id == CAT_TRANSFER_CERTIFICATE:
        return extract_transfer_certificate_fields(ocr_data)
    elif category_id == CAT_FEE_RECEIPT:
        return extract_fee_receipt_fields(ocr_data)
    elif category_id == CAT_INVOICE:
        return extract_invoice_fields(ocr_data)
    else:
        return extract_general_document_fields(ocr_data)
