"""
Report Generator Module (Multi-Category Support)
Generates structured JSON reports and publication-grade PDF forensic audit reports
using ReportLab with embedded visualizations, metrics, and multi-category field tables.
"""

import io
import json
import hashlib
from datetime import datetime
import numpy as np
from PIL import Image

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

from modules.document_types import (
    CAT_FEE_RECEIPT, CAT_MARKSHEET, CAT_CERTIFICATE,
    CAT_TRANSFER_CERTIFICATE, CAT_INVOICE, CAT_GENERAL, DOCUMENT_CATEGORIES
)


def generate_json_report(analysis_data: dict, filepath: str | None = None) -> str:
    """
    Serializes full analysis results to structured, formatted JSON.
    Converts non-serializable objects (NumPy arrays, sets) into standard types.
    """
    def _sanitize(obj):
        if isinstance(obj, np.ndarray):
            return f"<ndarray shape={obj.shape} dtype={obj.dtype}>"
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, dict):
            return {
                k: _sanitize(v) for k, v in obj.items()
                if not k.endswith("_raw") and not k.endswith("_rgb") and not k == "aligned_image" and not k == "visualization"
            }
        if isinstance(obj, (list, tuple)):
            return [_sanitize(x) for x in obj]
        return obj

    cleaned = _sanitize(analysis_data)
    cleaned["report_generated_at"] = datetime.utcnow().isoformat() + "Z"
    cleaned["engine_version"] = "2.0.0-multi-document"

    json_str = json.dumps(cleaned, indent=2)
    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(json_str)
    return json_str


def _np_to_rl_image(np_rgb: np.ndarray, max_width_in: float = 2.4, max_height_in: float = 2.4) -> RLImage:
    """Converts NumPy RGB array to an in-memory ReportLab RLImage flowable."""
    pil_img = Image.fromarray(np_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    
    w, h = pil_img.size
    aspect = h / float(w)
    target_w = max_width_in * inch
    target_h = target_w * aspect
    if target_h > max_height_in * inch:
        target_h = max_height_in * inch
        target_w = target_h / aspect

    return RLImage(buf, width=target_w, height=target_h)


def generate_pdf_report(
    analysis_data: dict,
    original_img_rgb: np.ndarray,
    forensic_maps: dict | None = None,
    mode: str = "SINGLE",
    category: str = CAT_GENERAL
) -> bytes:
    """
    Generates an audit PDF report customized for the specific document category.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    header_style = ParagraphStyle(
        'DocHeader', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=18, leading=22, textColor=colors.HexColor('#0F172A')
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle', parent=styles['Normal'],
        fontName='Helvetica', fontSize=9, leading=13, textColor=colors.HexColor('#64748B')
    )
    section_style = ParagraphStyle(
        'SectionHeader', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=12, leading=16, textColor=colors.HexColor('#0F172A'),
        spaceBefore=8, spaceAfter=4
    )
    body_style = ParagraphStyle(
        'BodyDark', parent=styles['Normal'],
        fontName='Helvetica', fontSize=8, leading=11, textColor=colors.HexColor('#334155')
    )

    elements = []

    # Title Banner
    cat_label = DOCUMENT_CATEGORIES.get(category, {}).get("label", "General Document")
    mode_label = f"Single Document Analysis — {cat_label}" if mode == "SINGLE" else f"Comparison Analysis — {cat_label}"
    elements.append(Paragraph("HYBRID DOCUMENT INTEGRITY AUDIT DOSSIER", header_style))
    elements.append(Paragraph(f"Category: {cat_label}  |  Mode: {mode_label}  |  Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}", subtitle_style))
    elements.append(Spacer(1, 6))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563EB'), spaceAfter=10))

    # Risk Banner
    risk_score = analysis_data.get("risk_score", 0.0)
    risk_level = analysis_data.get("risk_level", "LOW")
    verdict = analysis_data.get("verdict", "NO SIGNIFICANT ANOMALIES DETECTED — AUTHENTICITY UNVERIFIED")
    action = analysis_data.get("recommended_action", "Manual inspection recommended.")

    badge_bg = colors.HexColor('#DC2626') if risk_level == "CRITICAL" else (
        colors.HexColor('#EA580C') if risk_level == "HIGH" else (
            colors.HexColor('#D97706') if risk_level == "MODERATE" else colors.HexColor('#2563EB')
        )
    )

    banner_data = [
        [
            Paragraph(f"<b>VERDICT:</b> {verdict} ({risk_score:.1f}/100)", ParagraphStyle('W1', parent=body_style, textColor=colors.white, fontName='Helvetica-Bold', fontSize=10)),
            Paragraph(f"<b>STATUS:</b> {risk_level} RISK", ParagraphStyle('W2', parent=body_style, textColor=colors.white, fontName='Helvetica-Bold', fontSize=10))
        ],
        [
            Paragraph(f"<b>Guidance:</b> {action}", ParagraphStyle('W3', parent=body_style, textColor=colors.white, fontSize=8)),
            Paragraph(f"<b>Uncertainty Index:</b> {analysis_data.get('uncertainty_index', 10.0)}%", ParagraphStyle('W4', parent=body_style, textColor=colors.white, fontSize=8))
        ]
    ]
    banner_table = Table(banner_data, colWidths=[3.8 * inch, 3.8 * inch])
    banner_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), badge_bg),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    elements.append(banner_table)
    elements.append(Spacer(1, 10))

    # Physical Characteristics
    elements.append(Paragraph("1. Physical Document Characteristics", section_style))
    doc_hash = hashlib.sha256(original_img_rgb.tobytes()).hexdigest()[:16]
    h, w = original_img_rgb.shape[:2]
    q_data = analysis_data.get("quality", {})

    meta_rows = [
        ["Resolution", f"{w} x {h} px ({(w*h)/1e6:.2f} MP)", "SHA-256 Digest", doc_hash],
        ["Laplacian Sharpness", f"{q_data.get('blur_variance', 'N/A')}", "Quality Status", q_data.get('status', 'NORMAL')],
        ["Mean Luminance", f"{q_data.get('mean_brightness', 'N/A')}", "Shadow / Highlight Clipping", f"{q_data.get('shadow_clipping_pct', 0)}% / {q_data.get('highlight_clipping_pct', 0)}%"]
    ]
    meta_table = Table(meta_rows, colWidths=[1.8 * inch, 2.0 * inch, 1.8 * inch, 2.0 * inch])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 10))

    # Extracted Fields Table
    elements.append(Paragraph(f"2. Extracted Fields ({cat_label})", section_style))
    
    if mode == "COMPARISON" and "field_comparisons" in analysis_data:
        comp_rows = [["Field", "Reference Value", "Submitted Value", "Status", "Severity"]]
        for fc in analysis_data.get("field_comparisons", []):
            comp_rows.append([
                fc.get("field", ""),
                str(fc.get("reference_value", "—")),
                str(fc.get("submitted_value", "—")),
                fc.get("status", ""),
                fc.get("severity", "")
            ])
        field_table = Table(comp_rows, colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.4 * inch, 1.4 * inch])
        field_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('FONTSIZE', (0, 0), (-1, -1), 7),
            ('PADDING', (0, 0), (-1, -1), 3),
        ]))
        elements.append(field_table)
    else:
        # Single mode fields
        fields = analysis_data.get("ocr", {}).get("fields", {})
        display_rows = []
        for k, v in fields.items():
            if k in ["field_bboxes", "category", "math_check", "subjects", "fee_heads"] or v is None:
                continue
            k_disp = k.replace("_", " ").title()
            display_rows.append([k_disp, str(v)])

        if display_rows:
            # Pair them in 4 columns
            paired_rows = []
            for i in range(0, len(display_rows), 2):
                r1 = display_rows[i]
                r2 = display_rows[i+1] if i+1 < len(display_rows) else ["", ""]
                paired_rows.append([r1[0], r1[1], r2[0], r2[1]])
            
            field_table = Table(paired_rows, colWidths=[1.8 * inch, 2.0 * inch, 1.8 * inch, 2.0 * inch])
            field_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 7.5),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(field_table)

    elements.append(Spacer(1, 10))

    # Visual Evidence
    elements.append(Paragraph("3. Forensic Imagery Evidence", section_style))
    vis_cells = []
    orig_rl = _np_to_rl_image(original_img_rgb, 2.3, 2.3)
    vis_cells.append([orig_rl, Paragraph("<b>Document Scan / Overlay</b>", body_style)])

    if forensic_maps:
        for title, img_arr in list(forensic_maps.items())[:2]:
            if isinstance(img_arr, np.ndarray):
                rl_img = _np_to_rl_image(img_arr, 2.3, 2.3)
                vis_cells.append([rl_img, Paragraph(f"<b>{title}</b>", body_style)])

    if len(vis_cells) >= 2:
        img_row = [c[0] for c in vis_cells[:3]]
        lbl_row = [c[1] for c in vis_cells[:3]]
        col_w = 7.6 * inch / len(img_row)
        vis_table = Table([img_row, lbl_row], colWidths=[col_w] * len(img_row))
        vis_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('PADDING', (0, 0), (-1, -1), 2),
        ]))
        elements.append(vis_table)
    elements.append(Spacer(1, 10))

    # Findings
    elements.append(Paragraph("4. Evidence Rationale & Findings", section_style))
    findings = analysis_data.get("findings", [])
    if findings:
        finding_rows = []
        for f in findings:
            sev = f.get("severity", "LOW")
            color_txt = '#DC2626' if sev in ["CRITICAL", "HIGH"] else ('#D97706' if sev == "MEDIUM" else '#16A34A')
            p_title = Paragraph(f"<b>[{f.get('category', 'Audit')}] {f.get('title', '')}</b>", ParagraphStyle('F1', parent=body_style, textColor=colors.HexColor(color_txt), fontName='Helvetica-Bold'))
            p_desc = Paragraph(f.get("details", ""), body_style)
            finding_rows.append([p_title, p_desc])

        findings_table = Table(finding_rows, colWidths=[2.5 * inch, 5.1 * inch])
        findings_table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
            ('PADDING', (0, 0), (-1, -1), 4),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        elements.append(findings_table)
    else:
        elements.append(Paragraph("No anomalies or suspicious modifications detected.", body_style))

    elements.append(Spacer(1, 12))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#CBD5E1'), spaceAfter=6))
    elements.append(Paragraph(
        "<b>OFFICIAL NOTICE:</b> This report is generated algorithmically for forensic decision support. "
        "A detected difference alone does not establish fraud. All findings must be corroborated by certified forensic examiners.",
        ParagraphStyle('Disclaimer', parent=body_style, fontSize=6.5, leading=9, textColor=colors.HexColor('#94A3B8'))
    ))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()
