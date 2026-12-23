"""
Record Verification Module (Institutional Verification Layer)
Cross-verifies extracted fields against authorized institutional records
across all document categories:
- Marksheets & Semester Grade Cards
- Educational Certificates & Degree Awards
- Transfer Certificates (TC)
- College Fee Receipts & Payments
- Financial Invoices

Explicitly observes safety rules:
- Does not pretend to have access to unintegrated official databases.
- Does not treat unverified QR codes, logos, seals, or signatures as definitive proof of authenticity.
"""

import os
import json
import re

from modules.document_types import (
    CAT_FEE_RECEIPT, CAT_MARKSHEET, CAT_CERTIFICATE,
    CAT_TRANSFER_CERTIFICATE, CAT_INVOICE, CAT_GENERAL
)

DEFAULT_LEDGER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "record_database.json")


def load_institutional_database() -> dict:
    """Loads the authorized institutional reference database from local storage."""
    if os.path.exists(DEFAULT_LEDGER_PATH):
        try:
            with open(DEFAULT_LEDGER_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "fee_receipts": [],
        "marksheets": [],
        "certificates": [],
        "transfer_certificates": [],
        "invoices": []
    }


def verify_marksheet_record(fields: dict, db: dict) -> dict:
    """Cross-verifies marksheet fields against institutional academic database."""
    roll_no = fields.get("roll_number") or fields.get("registration_number")
    if not roll_no:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": "No Roll/Registration Number detected to query institutional records.",
            "record": None,
            "discrepancies": []
        }

    clean_roll = re.sub(r"[^\w\-]", "", roll_no.upper())
    records = db.get("marksheets", [])

    matched = None
    for rec in records:
        rec_roll = re.sub(r"[^\w\-]", "", rec.get("roll_number", "").upper())
        if clean_roll == rec_roll or clean_roll in rec_roll or rec_roll in clean_roll:
            matched = rec
            break

    if not matched:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": f"No institutional academic record found for Roll/Reg Number '{roll_no}'. (Unverified reference).",
            "record": None,
            "discrepancies": []
        }

    discrepancies = []
    # Check Student Name
    s_name = fields.get("student_name")
    if s_name and matched.get("student_name"):
        if s_name.strip().lower() != matched["student_name"].strip().lower():
            discrepancies.append(f"Student Name mismatch: Record has '{matched['student_name']}', document states '{s_name}'.")

    # Check Total Marks
    t_marks = fields.get("total_marks")
    if t_marks is not None and matched.get("total_marks") is not None:
        if t_marks != matched["total_marks"]:
            discrepancies.append(f"Total Marks mismatch: Institutional record has {matched['total_marks']}, document states {t_marks}!")

    # Check Result Status
    r_stat = fields.get("result_status")
    if r_stat and matched.get("result_status"):
        if r_stat.strip().upper() != matched["result_status"].strip().upper():
            discrepancies.append(f"Result Status mismatch: Official status is '{matched['result_status']}', document displays '{r_stat}'.")

    if discrepancies:
        return {
            "status": "RECORD_MISMATCH",
            "message": f"CRITICAL: Discrepancies found against institutional academic ledger for Roll No '{roll_no}'.",
            "record": matched,
            "discrepancies": discrepancies
        }

    return {
        "status": "RECORD_MATCHED_EXACT",
        "message": f"Verified: Marksheet matches institutional records for {matched['student_name']} ({matched['institution']}).",
        "record": matched,
        "discrepancies": []
    }


def verify_certificate_record(fields: dict, db: dict) -> dict:
    """Cross-verifies educational certificate/degree against institutional award ledger."""
    cert_no = fields.get("certificate_number")
    if not cert_no:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": "No certificate or registration number detected to query institutional records.",
            "record": None,
            "discrepancies": []
        }

    clean_cert = re.sub(r"[^\w\-]", "", cert_no.upper())
    records = db.get("certificates", [])

    matched = None
    for rec in records:
        rec_c = re.sub(r"[^\w\-]", "", rec.get("certificate_number", "").upper())
        if clean_cert == rec_c or clean_cert in rec_c or rec_c in clean_cert:
            matched = rec
            break

    if not matched:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": f"Certificate '{cert_no}' not found in institutional award repository.",
            "record": None,
            "discrepancies": []
        }

    discrepancies = []
    c_name = fields.get("candidate_name")
    if c_name and matched.get("candidate_name"):
        if c_name.strip().lower() != matched["candidate_name"].strip().lower():
            discrepancies.append(f"Candidate Name mismatch: Official record has '{matched['candidate_name']}', document displays '{c_name}'.")

    if discrepancies:
        return {
            "status": "RECORD_MISMATCH",
            "message": f"CRITICAL: Certificate details do not match institutional award records for #{cert_no}!",
            "record": matched,
            "discrepancies": discrepancies
        }

    return {
        "status": "RECORD_MATCHED_EXACT",
        "message": f"Verified: Degree certificate #{cert_no} authenticated for {matched['candidate_name']} ({matched['qualification']}).",
        "record": matched,
        "discrepancies": []
    }


def verify_tc_record(fields: dict, db: dict) -> dict:
    """Cross-verifies Transfer Certificate details against school/college issuance records."""
    tc_no = fields.get("tc_number")
    if not tc_no:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": "No TC number detected to query issuance records.",
            "record": None,
            "discrepancies": []
        }

    clean_tc = re.sub(r"[^\w\-]", "", tc_no.upper())
    records = db.get("transfer_certificates", [])

    matched = None
    for rec in records:
        rec_t = re.sub(r"[^\w\-]", "", rec.get("tc_number", "").upper())
        if clean_tc == rec_t or clean_tc in rec_t or rec_t in clean_tc:
            matched = rec
            break

    if not matched:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": f"TC #{tc_no} not found in institutional records.",
            "record": None,
            "discrepancies": []
        }

    discrepancies = []
    st_name = fields.get("student_name")
    if st_name and matched.get("student_name"):
        if st_name.strip().lower() != matched["student_name"].strip().lower():
            discrepancies.append(f"Student Name mismatch: Record has '{matched['student_name']}', document displays '{st_name}'.")

    if discrepancies:
        return {
            "status": "RECORD_MISMATCH",
            "message": f"Discrepancy detected against institutional TC ledger for #{tc_no}.",
            "record": matched,
            "discrepancies": discrepancies
        }

    return {
        "status": "RECORD_MATCHED_EXACT",
        "message": f"Verified: Transfer Certificate #{tc_no} confirmed for {matched['student_name']} ({matched['institution']}).",
        "record": matched,
        "discrepancies": []
    }


def verify_fee_or_invoice_record(fields: dict, db: dict, is_invoice: bool = False) -> dict:
    """Cross-verifies fee receipts or commercial invoices against transaction ledger."""
    rec_num = fields.get("receipt_number")
    if not rec_num:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": "No receipt or invoice number detected to query transaction records.",
            "record": None,
            "discrepancies": []
        }

    clean_rn = re.sub(r"[^\w\-]", "", rec_num.upper())
    key = "invoices" if is_invoice else "fee_receipts"
    records = db.get(key, [])

    matched = None
    for rec in records:
        rec_id = re.sub(r"[^\w\-]", "", rec.get("receipt_number", "").upper())
        if clean_rn == rec_id or clean_rn in rec_id or rec_id in clean_rn:
            matched = rec
            break

    if not matched:
        return {
            "status": "RECORD_NOT_FOUND",
            "message": f"Transaction '{rec_num}' not found in registered records.",
            "record": None,
            "discrepancies": []
        }

    discrepancies = []
    doc_tot = fields.get("total")
    if doc_tot is not None and matched.get("total") is not None:
        rec_tot = float(matched["total"])
        if abs(doc_tot - rec_tot) > 0.05:
            discrepancies.append(f"Total Amount discrepancy: Ledger shows ${rec_tot:.2f}, document displays ${doc_tot:.2f}.")

    if discrepancies:
        return {
            "status": "RECORD_MISMATCH",
            "message": f"CRITICAL: Transaction discrepancy detected for #{rec_num}.",
            "record": matched,
            "discrepancies": discrepancies
        }

    return {
        "status": "RECORD_MATCHED_EXACT",
        "message": f"Verified: Document matches authorized payment record for #{rec_num} (${matched['total']:.2f}).",
        "record": matched,
        "discrepancies": []
    }


def verify_against_institutional_records(fields: dict, category: str) -> dict:
    """
    Main verification dispatcher for authorized institutional records.
    Explicitly clarifies that visual seals or QR codes are not treated as proof of authenticity
    without authorized institutional verification.
    """
    db = load_institutional_database()

    if category == CAT_MARKSHEET:
        res = verify_marksheet_record(fields, db)
    elif category == CAT_CERTIFICATE:
        res = verify_certificate_record(fields, db)
    elif category == CAT_TRANSFER_CERTIFICATE:
        res = verify_tc_record(fields, db)
    elif category == CAT_FEE_RECEIPT:
        res = verify_fee_or_invoice_record(fields, db, is_invoice=False)
    elif category == CAT_INVOICE:
        res = verify_fee_or_invoice_record(fields, db, is_invoice=True)
    else:
        res = {
            "status": "RECORD_NOT_FOUND",
            "message": "Generic document mode: No institutional schema mapped for external database check.",
            "record": None,
            "discrepancies": []
        }

    # Add authenticity policy note
    res["authenticity_policy_note"] = (
        "Institutional Notice: Printed logos, decorative seals, stamps, and QR codes alone do not constitute "
        "proof of authenticity. Absolute verification requires matching records in the institution's official registry."
    )
    return res


def verify_against_ledger(receipt_number=None, merchant=None, date=None, total=None) -> dict:
    """Backward-compatible receipt-ledger verification API used by Single Analysis.

    This adapter maps the legacy positional arguments to the current institutional
    record verification API. It checks only the locally configured sample ledger;
    it does not imply access to an external institution database.
    """
    fields = {
        "receipt_number": receipt_number,
        "merchant": merchant,
        "date": date,
        "total": total,
    }
    result = verify_against_institutional_records(fields, CAT_FEE_RECEIPT)

    # Keep a stable, explicit shape for the single-analysis evidence-fusion layer.
    result.setdefault("status", "RECORD_NOT_FOUND")
    result.setdefault("message", "No matching local ledger record was found.")
    result.setdefault("record", None)
    result.setdefault("discrepancies", [])
    return result


def cross_verify_qr_with_ocr(qr_data_string: str, fields: dict) -> dict:
    """Cross-verifies QR code payload against OCR-extracted document fields."""
    if not qr_data_string:
        return {"is_consistent": True, "discrepancies": [], "message": "No QR payload detected."}

    discrepancies = []
    # Search for total or amount in QR text
    m_amt = re.search(r"\b(?:tot|total|amt|amount|fee)[:=]?\s*([0-9]+[.,][0-9]{2})\b", qr_data_string, re.IGNORECASE)
    doc_tot = fields.get("total")
    if m_amt and doc_tot is not None:
        try:
            qr_amt = float(m_amt.group(1).replace(",", "."))
            if abs(qr_amt - doc_tot) > 0.05:
                discrepancies.append(f"QR payload specifies ${qr_amt:.2f}, while document text displays ${doc_tot:.2f}.")
        except ValueError:
            pass

    return {
        "is_consistent": len(discrepancies) == 0,
        "discrepancies": discrepancies,
        "message": "QR payload verified with document fields." if not discrepancies else "Discrepancy detected between QR payload and document text!"
    }
