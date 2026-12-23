"""
Evidence Fusion & Multi-Category Risk Assessment Module
Fuses physical forensic signals (ELA, noise, copy-move),
document-category specific field validation, arithmetic consistency,
and comparative deltas into a calibrated risk determination.
"""

from modules.document_types import (
    CAT_FEE_RECEIPT, CAT_MARKSHEET, CAT_CERTIFICATE,
    CAT_TRANSFER_CERTIFICATE, CAT_INVOICE, CAT_GENERAL
)


VERDICT_NO_ANOMALIES = "NO SIGNIFICANT ANOMALIES DETECTED — AUTHENTICITY UNVERIFIED"
VERDICT_REVIEW_REQUIRED = "REVIEW REQUIRED"
VERDICT_STRONG_EVIDENCE = "STRONG EVIDENCE OF POSSIBLE TAMPERING"

__all__ = [
    "VERDICT_NO_ANOMALIES",
    "VERDICT_REVIEW_REQUIRED",
    "VERDICT_STRONG_EVIDENCE",
    "fuse_single_document_evidence",
    "fuse_comparison_evidence",
]


def fuse_single_document_evidence(
    quality_result: dict,
    ocr_result: dict,
    forensic_result: dict,
    verification_result: dict | None = None,
    category: str = CAT_GENERAL,
    reference_available: bool = False
) -> dict:
    """
    Fuses evidence for Single Document Analysis according to document category.
    Implements evidence-based verdict determination:
    - NO SIGNIFICANT ANOMALIES DETECTED — AUTHENTICITY UNVERIFIED
    - REVIEW REQUIRED
    - STRONG EVIDENCE OF POSSIBLE TAMPERING
    """
    findings = []
    risk_points = 0.0
    suspicious_signals = []
    limitations = []

    # 1. Forensic Factor (ELA, Noise, Copy-Move, Visual Anomalies)
    forensic_score = forensic_result.get("forensic_score", 0.0)
    suspicious_boxes = forensic_result.get("suspicious_regions", [])
    visual_anomalies = forensic_result.get("visual_anomalies", [])
    forensic_pts = (forensic_score / 100.0) * 45.0
    risk_points += forensic_pts

    if visual_anomalies:
        texts = [a.get("text", "") for a in visual_anomalies if a.get("text")]
        summary_text = f"Visual anomaly on text: {', '.join(texts[:3])}" if texts else f"{len(visual_anomalies)} localized visual anomal(ies)"
        suspicious_signals.append({
            "signal": "Visual Document Anomaly",
            "severity": "HIGH",
            "details": summary_text,
            "count": len(visual_anomalies)
        })
        findings.append({
            "category": "Visual Forensics",
            "severity": "HIGH",
            "title": f"Visual Text Anomaly ({len(visual_anomalies)} region(s))",
            "details": f"Detected {len(visual_anomalies)} visual formatting/ink anomaly zone(s): {summary_text}."
        })
    elif len(suspicious_boxes) > 0:
        types_summary = ", ".join(list(set(b.get("type", "Anomaly") for b in suspicious_boxes[:3])))
        suspicious_signals.append({
            "signal": "Localized Forensic Anomaly",
            "severity": "MEDIUM",
            "details": f"{len(suspicious_boxes)} suspicious region(s) showing {types_summary}",
            "count": len(suspicious_boxes)
        })
        findings.append({
            "category": "Image Forensics",
            "severity": "MEDIUM",
            "title": f"Forensic Texture Anomaly ({forensic_score:.1f}/100)",
            "details": f"Detected {len(suspicious_boxes)} suspicious localized region(s) showing {types_summary}. Diverges from expected uniform scanner/camera capture."
        })
    else:
        findings.append({
            "category": "Image Forensics",
            "severity": "LOW",
            "title": "Physical Forensics Uniform",
            "details": "Error Level Analysis and high-frequency sensor noise baseline are consistent across the document surface."
        })

    # High physical texture anomaly independent of OCR visual anomalies
    if forensic_score >= 55.0 and len(visual_anomalies) == 0 and len(suspicious_boxes) == 0:
        suspicious_signals.append({
            "signal": "Physical Forensic Texture Discrepancy",
            "severity": "HIGH" if forensic_score >= 65.0 else "MEDIUM",
            "details": f"Elevated compression/noise inconsistency ({forensic_score:.1f}/100)"
        })

    # 2. Category-Specific Validation & Arithmetic Checks
    fields = ocr_result.get("fields", {})
    detected_cat = category or ocr_result.get("category") or CAT_GENERAL

    math_check = fields.get("math_check", {})
    if math_check and not math_check.get("is_consistent", True):
        disc = math_check.get("discrepancy", 0.0)
        math_pts = 35.0 if disc > 1.0 else 20.0
        risk_points += math_pts
        suspicious_signals.append({
            "signal": "Arithmetic Inconsistency",
            "severity": "CRITICAL" if disc > 1.0 else "HIGH",
            "details": math_check.get("message", f"Numerical discrepancy of {disc:.2f} detected.")
        })
        findings.append({
            "category": "Arithmetic Verification",
            "severity": "CRITICAL" if disc > 1.0 else "HIGH",
            "title": f"Numerical Discrepancy Detected ({disc:.2f})",
            "details": math_check.get("message", "Calculated values do not match declared document totals.")
        })
    elif math_check and math_check.get("message"):
        findings.append({
            "category": "Arithmetic Verification",
            "severity": "LOW",
            "title": "Numerical Verification Consistent",
            "details": math_check.get("message")
        })

    # Category completeness & missing field evaluation
    if detected_cat == CAT_CERTIFICATE:
        if not fields.get("candidate_name") or not fields.get("certificate_number"):
            limitations.append({
                "type": "Missing Identifier Fields (Certificate)",
                "details": "Candidate name or certificate serial number was not clearly localized in standard certificate regions."
            })
            findings.append({
                "category": "Certificate Layout",
                "severity": "MEDIUM",
                "title": "Missing Standard Identifier",
                "details": "Candidate name or certificate serial number was not clearly localized in standard certificate regions."
            })
    elif detected_cat == CAT_MARKSHEET:
        if not fields.get("student_name") or fields.get("total_marks") is None:
            limitations.append({
                "type": "Missing Marksheet Fields",
                "details": "Student identifier or marks total could not be extracted for verification."
            })
            findings.append({
                "category": "Marksheet Layout",
                "severity": "MEDIUM",
                "title": "Missing Marksheet Fields",
                "details": "Student identifier or marks total could not be extracted for verification."
            })
    elif detected_cat == CAT_TRANSFER_CERTIFICATE:
        if not fields.get("student_name") or not fields.get("tc_number"):
            limitations.append({
                "type": "Missing Transfer Certificate Fields",
                "details": "Student name or TC number was not detected."
            })
            findings.append({
                "category": "Transfer Certificate Layout",
                "severity": "MEDIUM",
                "title": "Missing Transfer Certificate Fields",
                "details": "Student name or TC number was not detected."
            })
    elif detected_cat in [CAT_FEE_RECEIPT, CAT_INVOICE]:
        if fields.get("total") is None or not fields.get("merchant"):
            limitations.append({
                "type": "Missing Financial Fields",
                "details": "Financial total or merchant identification could not be extracted."
            })
            findings.append({
                "category": "Financial Extraction",
                "severity": "MEDIUM",
                "title": "Missing Financial Fields",
                "details": "Financial total or merchant identification could not be extracted."
            })
    elif detected_cat == CAT_GENERAL:
        findings.append({
            "category": "Document Mode Notice",
            "severity": "LOW",
            "title": "Generic Document Mode Active",
            "details": "General document analysis applied. Domain-specific academic/financial arithmetic rules were intentionally omitted."
        })

    # 3. Authorized Institutional Record Verification
    if verification_result:
        v_status = verification_result.get("status")
        if v_status in ["RECORD_MISMATCH", "RECORD_MISMATCH_TOTAL", "RECORD_MISMATCH_DATE"]:
            risk_points += 25.0
            suspicious_signals.append({
                "signal": "Institutional Record Mismatch",
                "severity": "CRITICAL",
                "details": verification_result.get("message", "Document contents diverge from official institutional records.")
            })
            findings.append({
                "category": "Institutional Verification",
                "severity": "CRITICAL",
                "title": "Institutional Record Mismatch",
                "details": verification_result.get("message", "Document contents diverge from official institutional records.")
            })
            for d in verification_result.get("discrepancies", []):
                findings.append({
                    "category": "Institutional Discrepancy",
                    "severity": "CRITICAL",
                    "title": "Field Divergence",
                    "details": d
                })
        elif v_status == "RECORD_MATCHED_EXACT":
            risk_points = max(0.0, risk_points - 15.0)
            findings.append({
                "category": "Institutional Verification",
                "severity": "LOW",
                "title": "Institutional Record Matched",
                "details": verification_result.get("message")
            })
        elif v_status == "RECORD_NOT_FOUND":
            findings.append({
                "category": "Institutional Verification",
                "severity": "LOW",
                "title": "Unverified Against External Records",
                "details": verification_result.get("message", "No external institutional record verified.")
            })

    # 4. OCR Quality & Uncertainty Index
    q_score = quality_result.get("quality_score", 75.0)
    blur_var = quality_result.get("blur_variance", 200.0)
    ocr_conf = ocr_result.get("mean_confidence", 85.0)
    full_text = ocr_result.get("full_text", "")
    ocr_error = ocr_result.get("error") or ocr_result.get("status") == "FAILED"
    ocr_incomplete = ocr_result.get("incomplete_coverage", False)

    uncertainty = round(max(5.0, min(95.0, (100.0 - q_score) * 0.5 + (100.0 - ocr_conf) * 0.4 + (30.0 if blur_var < 100 else 0.0))), 1)

    # Detect OCR failure or degradation
    if ocr_error or not full_text or len(full_text.strip()) < 10 or ocr_conf < 45.0 or ocr_incomplete:
        limitations.append({
            "type": "OCR Extraction Limitation",
            "details": "OCR text extraction failed, is severely degraded, or has incomplete coverage. Document text could not be reliably verified."
        })

    # High uncertainty check
    if uncertainty >= 50.0 or blur_var < 80.0 or q_score < 45.0:
        limitations.append({
            "type": "High Quality Uncertainty",
            "details": f"High uncertainty index ({uncertainty}%) due to blur variance ({blur_var:.1f}) or degraded scan resolution."
        })

    # Indicate missing reference document in single mode
    if not reference_available:
        findings.append({
            "category": "Reference Status",
            "severity": "LOW",
            "title": "Reference Document Not Provided",
            "details": "Single-document forensic analysis was performed without a trusted reference document. Conclusive verification of unrecorded alterations requires an official registry match or baseline reference."
        })

    # If limitations exist, do not silently convert missing evidence to zero risk
    if limitations:
        for lim in limitations:
            if "OCR" in lim["type"]:
                risk_points += 30.0
            elif "Missing" in lim["type"]:
                risk_points += 20.0
            elif "Uncertainty" in lim["type"]:
                risk_points += 15.0

    overall_risk = round(min(100.0, max(0.0, risk_points)), 1)

    # 5. Evidence-based state classification (Rule 1 & Rule 5)
    # Corroborated evidence is required for STRONG EVIDENCE OF POSSIBLE TAMPERING:
    # Multiple distinct suspicious signals OR multiple localized visual anomalies with elevated forensics
    has_corroboration = (
        len(suspicious_signals) >= 2
        or (len(visual_anomalies) >= 2 and forensic_score >= 50.0)
        or any("Corroborated by" in a.get("details", "") for a in visual_anomalies)
    )

    if has_corroboration and overall_risk >= 40.0:
        verdict = VERDICT_STRONG_EVIDENCE
        risk_level = "CRITICAL" if overall_risk >= 70.0 else "HIGH"
        sig_summary = "; ".join([f"{s['signal']} ({s['details']})" for s in suspicious_signals])
        action = f"Strong corroborating evidence of tampering detected across multiple signals: {sig_summary}. Independent forensic inspection recommended."
    elif len(suspicious_signals) > 0 or len(limitations) > 0 or overall_risk > 25.0 or uncertainty >= 50.0:
        verdict = VERDICT_REVIEW_REQUIRED
        risk_level = "HIGH" if overall_risk >= 65.0 else "MODERATE"
        if len(suspicious_signals) == 1:
            sig = suspicious_signals[0]
            action = f"Single uncorroborated anomaly detected: {sig['signal']} ({sig['details']}). A single signal does not establish tampering; manual auditor review is required."
        elif limitations:
            lim_summary = "; ".join([l["type"] for l in limitations])
            action = f"Manual auditor review required due to evaluation limitations: {lim_summary}. Missing evidence or detector coverage is not proof of authenticity."
        else:
            action = "Anomalies or ambiguities detected requiring manual auditor verification."
    else:
        verdict = VERDICT_NO_ANOMALIES
        risk_level = "LOW"
        action = "No significant visual, arithmetic, or physical forensic anomalies were detected across analyzed dimensions. Note: Absence of detected anomalies does not prove authenticity. Genuine verification requires cross-checking against official issuing records or an authentic reference document."

    return {
        "risk_score": overall_risk,
        "risk_level": risk_level,
        "verdict": verdict,
        "recommended_action": action,
        "uncertainty_index": uncertainty,
        "category": category,
        "findings": findings,
        "suspicious_signals": suspicious_signals,
        "contributing_signals": suspicious_signals,
        "limitations": limitations
    }


def fuse_comparison_evidence(
    alignment_result: dict,
    comparison_result: dict,
    ref_quality: dict,
    sub_quality: dict,
    category: str = CAT_GENERAL,
    is_reference_verified: bool = True
) -> dict:
    """
    Fuses comparative evidence for document comparison mode.
    Distinguishes between a detected difference and a confirmed unauthorized alteration.
    Implements 3 evidence-based verdict states:
    - NO SIGNIFICANT ANOMALIES DETECTED — AUTHENTICITY UNVERIFIED
    - REVIEW REQUIRED
    - STRONG EVIDENCE OF POSSIBLE TAMPERING
    """
    if alignment_result.get("status") != "SUCCESS":
        return {
            "risk_score": 100.0,
            "risk_level": "CRITICAL",
            "verdict": VERDICT_REVIEW_REQUIRED,
            "recommended_action": f"Documents could not be structurally aligned: {alignment_result.get('reason', 'Geometric alignment failed')}. Reliable comparative analysis cannot proceed; manual auditor review required.",
            "uncertainty_index": 95.0,
            "category": category,
            "findings": [{
                "category": "Document Alignment",
                "severity": "CRITICAL",
                "title": "Alignment Failed",
                "details": alignment_result.get("reason", "Structural match could not be established.")
            }],
            "contributing_signals": [{
                "signal": "Alignment Failure",
                "details": alignment_result.get("reason", "Structural match could not be established.")
            }],
            "limitations": [{
                "type": "Alignment Failed",
                "details": "Geometric inlier consensus was insufficient for automated comparative analysis."
            }]
        }

    findings = []
    risk_points = 0.0

    # Label reference verification status
    if not is_reference_verified:
        findings.append({
            "category": "Reference Status",
            "severity": "MEDIUM",
            "title": "Unverified Reference Document",
            "details": "The reference document was provided without institutional cryptographic verification. Differences alone do not confirm intentional fraud."
        })

    # Field Mismatches
    field_diffs = comparison_result.get("field_comparisons", [])
    mismatches = [f for f in field_diffs if f.get("status") == "MISMATCH"]

    for m in mismatches:
        sev = m.get("severity", "HIGH")
        pts = 40.0 if sev == "CRITICAL" else (25.0 if sev == "HIGH" else 12.0)
        risk_points += pts
        findings.append({
            "category": "Field Discrepancy",
            "severity": sev,
            "title": f"Altered {m['field']}",
            "details": m.get("details", f"Discrepancy detected in {m['field']}.")
        })

    # Structural Discrepancy
    changed_boxes = comparison_result.get("changed_regions", [])
    ssim_score = comparison_result.get("ssim_score", 100.0)
    pixel_diff_pct = comparison_result.get("pixel_diff_pct", 0.0)

    if ssim_score < 85.0 or pixel_diff_pct > 1.2 or len(changed_boxes) > 0:
        risk_points += min(35.0, (100.0 - ssim_score) * 0.45 + pixel_diff_pct * 2.0)
        findings.append({
            "category": "Structural Similarity",
            "severity": "HIGH" if ssim_score < 75.0 else "MEDIUM",
            "title": f"Structural Discrepancy (SSIM: {ssim_score:.1f}%)",
            "details": f"{pixel_diff_pct:.2f}% content variance detected across {len(changed_boxes)} localized changed zone(s)."
        })
    else:
        findings.append({
            "category": "Structural Similarity",
            "severity": "LOW",
            "title": f"High Structural Concordance ({ssim_score:.1f}%)",
            "details": "Document layout and typography match the reference document closely."
        })

    align_score = alignment_result.get("alignment_quality_score", 85.0)
    uncertainty = round(max(5.0, min(80.0, 100.0 - align_score + (15.0 if not is_reference_verified else 0.0))), 1)
    overall_risk = round(min(100.0, max(0.0, risk_points)), 1)

    contributing_signals = []
    if mismatches:
        mismatch_fields = [m.get("field", "Field") for m in mismatches]
        contributing_signals.append({
            "signal": "Field Value Discrepancy",
            "severity": "CRITICAL" if any(m.get("severity") == "CRITICAL" for m in mismatches) else "HIGH",
            "details": f"Discrepancy in field(s): {', '.join(mismatch_fields)}"
        })
    if len(changed_boxes) > 0 or ssim_score < 85.0 or pixel_diff_pct > 1.2:
        contributing_signals.append({
            "signal": "Aligned Structural / Pixel Difference",
            "severity": "HIGH" if ssim_score < 75.0 else "MEDIUM",
            "details": f"{pixel_diff_pct:.2f}% pixel variance across {len(changed_boxes)} changed zone(s) (SSIM: {ssim_score:.1f}%)"
        })

    # Corroboration in comparison mode:
    # Field mismatch corroborated by structural/changed zone difference OR multiple field modifications
    has_corroboration = (
        (len(mismatches) > 0 and (len(changed_boxes) > 0 or ssim_score < 85.0 or pixel_diff_pct > 1.2))
        or len(mismatches) >= 2
    )

    if has_corroboration and overall_risk >= 35.0:
        risk_level = "CRITICAL" if overall_risk >= 75.0 else "HIGH"
        verdict = VERDICT_STRONG_EVIDENCE
        sig_texts = "; ".join([f"{s['signal']} ({s['details']})" for s in contributing_signals])
        action = f"Strong corroborating evidence of tampering detected between submitted and reference documents ({sig_texts})."
    elif len(contributing_signals) > 0 or overall_risk > 25.0 or not is_reference_verified:
        risk_level = "MODERATE"
        verdict = VERDICT_REVIEW_REQUIRED
        action = "Differences or uncorroborated variations detected between submitted document and reference copy. Auditor review required to determine if differences represent unauthorized alterations."
    else:
        risk_level = "LOW"
        verdict = VERDICT_NO_ANOMALIES
        action = "Submitted document matches the reference copy across verified fields and layout. Note: Genuine authenticity requires that the reference document itself is an authenticated record."

    return {
        "risk_score": overall_risk,
        "risk_level": risk_level,
        "verdict": verdict,
        "recommended_action": action,
        "uncertainty_index": uncertainty,
        "category": category,
        "findings": findings,
        "contributing_signals": contributing_signals
    }
