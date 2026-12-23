"""
Multi-Category Sample Dataset Generator
Generates realistic authentic and deliberately modified test documents
across all required educational and financial document categories:
1. College Fee Receipts & Payment Receipts
2. Academic Marksheets & Semester Grade Sheets
3. Educational Certificates & Degrees
4. Transfer Certificates (TC)
5. Educational & Commercial Invoices
"""

import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


def _get_font(size: int = 18, is_bold: bool = False):
    font_names = ["arial.ttf", "calibri.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    if is_bold:
        font_names = ["arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
    for name in font_names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Fee Receipt
# ---------------------------------------------------------------------------
def generate_coffee_receipt(total_amount: str = "$15.50", is_forged: bool = False) -> Image.Image:
    w, h = 550, 750
    img = Image.new("RGB", (w, h), color=(248, 247, 244))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(22, is_bold=True)
    f_bold = _get_font(16, is_bold=True)
    f_reg = _get_font(15)
    f_mono = _get_font(14)

    draw.text((150, 40), "BLUE BOTTLE COFFEE", fill=(20, 20, 20), font=f_title)
    draw.text((180, 70), "STORE #042 - DOWNTOWN", fill=(60, 60, 60), font=f_reg)
    draw.line([(40, 110), (510, 110)], fill=(180, 180, 180), width=1)

    draw.text((45, 125), "RECEIPT #: REC-94812", fill=(40, 40, 40), font=f_mono)
    draw.text((360, 125), "DATE: 14/10/2026", fill=(40, 40, 40), font=f_mono)
    draw.line([(40, 160), (510, 160)], fill=(180, 180, 180), width=1)

    draw.text((45, 180), "QTY  ITEM", fill=(40, 40, 40), font=f_bold)
    draw.text((430, 180), "AMOUNT", fill=(40, 40, 40), font=f_bold)

    items = [
        ("1   Espresso Single Origin", "$4.75"),
        ("1   Oat Milk Flat White", "$5.50"),
        ("1   Croissant Butter Almond", "$3.97"),
    ]
    y = 215
    for desc, amt in items:
        draw.text((45, y), desc, fill=(30, 30, 30), font=f_reg)
        draw.text((440, y), amt, fill=(30, 30, 30), font=f_reg)
        y += 35

    draw.line([(40, 340), (510, 340)], fill=(180, 180, 180), width=1)
    draw.text((280, 360), "SUBTOTAL:", fill=(40, 40, 40), font=f_reg)
    draw.text((440, 360), "$14.22", fill=(40, 40, 40), font=f_reg)

    draw.text((280, 390), "TAX (9.0%):", fill=(40, 40, 40), font=f_reg)
    draw.text((450, 390), "$1.28", fill=(40, 40, 40), font=f_reg)

    draw.line([(280, 425), (510, 425)], fill=(120, 120, 120), width=2)
    draw.text((280, 440), "TOTAL:", fill=(10, 10, 10), font=f_bold)
    draw.text((430, 440), total_amount, fill=(10, 10, 10), font=f_bold)

    draw.line([(40, 520), (510, 520)], fill=(200, 200, 200), width=1)
    draw.text((170, 540), "THANK YOU FOR YOUR VISIT!", fill=(80, 80, 80), font=f_reg)

    if is_forged:
        np_arr = np.array(img)
        # Apply slight JPEG baseline compression
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        base_rgb = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
        patch = Image.fromarray(base_rgb)
        pdraw = ImageDraw.Draw(patch)
        pdraw.rectangle([(420, 435), (510, 470)], fill=(248, 247, 244))
        pdraw.text((430, 440), "$85.50", fill=(0, 0, 0), font=f_bold)
        return patch

    return img


# ---------------------------------------------------------------------------
# 2. Academic Marksheet (Authentic: Math=45, Total=360 vs Forged: Math=85, Total=400)
# ---------------------------------------------------------------------------
def generate_marksheet(math_marks: int = 45, total_marks: int = 360, is_forged: bool = False) -> Image.Image:
    w, h = 650, 850
    img = Image.new("RGB", (w, h), color=(253, 253, 252))
    draw = ImageDraw.Draw(img)

    f_univ = _get_font(22, is_bold=True)
    f_head = _get_font(18, is_bold=True)
    f_bold = _get_font(14, is_bold=True)
    f_reg = _get_font(14)
    f_mono = _get_font(13)

    # University Header
    draw.text((170, 35), "APEX UNIVERSITY", fill=(15, 23, 42), font=f_univ)
    draw.text((190, 68), "STATEMENT OF MARKS", fill=(71, 85, 105), font=f_head)
    draw.text((215, 95), "B.Tech Examination - Semester IV", fill=(100, 116, 139), font=f_reg)
    draw.line([(40, 125), (610, 125)], fill=(15, 23, 42), width=2)

    # Student Details
    draw.text((50, 140), "STUDENT NAME: Rohan Gupta", fill=(30, 41, 59), font=f_bold)
    draw.text((420, 140), "ROLL NO: 2024-CS-108", fill=(30, 41, 59), font=f_bold)
    draw.text((50, 170), "REGISTRATION NO: 24108849", fill=(71, 85, 105), font=f_reg)
    draw.text((420, 170), "YEAR / SEMESTER: IV", fill=(71, 85, 105), font=f_reg)
    draw.line([(40, 205), (610, 205)], fill=(203, 213, 225), width=1)

    # Table Header
    draw.rectangle([(40, 220), (610, 255)], fill=(241, 245, 249))
    draw.text((55, 230), "SUBJECT CODE & NAME", fill=(15, 23, 42), font=f_bold)
    draw.text((380, 230), "MAX", fill=(15, 23, 42), font=f_bold)
    draw.text((450, 230), "OBTAINED", fill=(15, 23, 42), font=f_bold)
    draw.text((540, 230), "RESULT", fill=(15, 23, 42), font=f_bold)

    subjects = [
        ("CS401 Data Structures", "100", 78, "PASS"),
        ("CS402 Computer Networks", "100", 82, "PASS"),
        ("CS403 Database Systems", "100", 75, "PASS"),
        ("CS404 Operating Systems", "100", 80, "PASS"),
        ("MA405 Discrete Mathematics", "100", math_marks, "PASS" if math_marks >= 40 else "FAIL"),
    ]

    y = 275
    for code_name, mx, obt, res in subjects:
        draw.text((55, y), code_name, fill=(30, 41, 59), font=f_reg)
        draw.text((385, y), mx, fill=(30, 41, 59), font=f_reg)
        draw.text((465, y), str(obt), fill=(30, 41, 59), font=f_bold if "Discrete" in code_name and is_forged else f_reg)
        draw.text((545, y), res, fill=(15, 23, 42), font=f_mono)
        draw.line([(40, y + 25), (610, y + 25)], fill=(241, 245, 249), width=1)
        y += 40

    draw.line([(40, y + 10), (610, y + 10)], fill=(15, 23, 42), width=2)
    y += 25
    draw.text((55, y), "TOTAL MARKS: 500", fill=(15, 23, 42), font=f_bold)
    draw.text((350, y), f"MARKS OBTAINED: {total_marks}", fill=(15, 23, 42), font=f_bold)
    draw.text((520, y), "STATUS: PASS", fill=(15, 23, 42), font=f_bold)

    y += 60
    draw.text((50, y), "Date of Issue: 18/06/2026", fill=(100, 116, 139), font=f_mono)
    draw.text((440, y), "Controller of Examinations", fill=(30, 41, 59), font=f_bold)

    # If forged, we simulate digital text splicing on Mathematics marks (45 -> 85)
    if is_forged:
        np_arr = np.array(img)
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        base_rgb = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
        patch = Image.fromarray(base_rgb)
        pdraw = ImageDraw.Draw(patch)
        # White out math mark
        pdraw.rectangle([(460, 430), (500, 455)], fill=(253, 253, 252))
        pdraw.text((465, 435), "85", fill=(0, 0, 0), font=f_bold)
        # White out marks obtained
        pdraw.rectangle([(470, 495), (510, 525)], fill=(253, 253, 252))
        pdraw.text((475, 500), "400", fill=(0, 0, 0), font=f_bold)
        return patch

    return img


# ---------------------------------------------------------------------------
# 3. Educational Certificate (Degree)
# ---------------------------------------------------------------------------
def generate_degree_certificate(candidate_name: str = "Ananya Sen", issue_date: str = "20/06/2026", is_forged: bool = False) -> Image.Image:
    w, h = 750, 550
    img = Image.new("RGB", (w, h), color=(255, 254, 250))
    draw = ImageDraw.Draw(img)

    # Ornamental border
    draw.rectangle([(20, 20), (w - 20, h - 20)], outline=(180, 140, 50), width=4)
    draw.rectangle([(28, 28), (w - 28, h - 28)], outline=(210, 180, 100), width=1)

    f_inst = _get_font(26, is_bold=True)
    f_tit = _get_font(20, is_bold=True)
    f_cand = _get_font(22, is_bold=True)
    f_body = _get_font(15)
    f_mono = _get_font(13)

    draw.text((190, 60), "METROPOLITAN UNIVERSITY", fill=(15, 23, 42), font=f_inst)
    draw.text((220, 105), "DEGREE OF BACHELOR OF TECHNOLOGY", fill=(140, 100, 20), font=f_tit)

    draw.text((290, 160), "This is to certify that", fill=(71, 85, 105), font=f_body)
    draw.text((310, 200), candidate_name, fill=(15, 23, 42), font=f_cand)
    draw.text((140, 250), "having fulfilled all academic requirements has been admitted to the Degree of", fill=(71, 85, 105), font=f_body)
    draw.text((220, 285), "BACHELOR OF TECHNOLOGY IN COMPUTER SCIENCE", fill=(30, 41, 59), font=_get_font(16, is_bold=True))
    draw.text((260, 325), "with First Class with Distinction.", fill=(71, 85, 105), font=f_body)

    draw.text((50, 440), f"Certificate No: DEG-2026-90412", fill=(100, 116, 139), font=f_mono)
    draw.text((50, 465), f"Date of Issue: {issue_date}", fill=(100, 116, 139), font=f_mono)

    draw.text((530, 440), "Vice-Chancellor", fill=(15, 23, 42), font=_get_font(15, is_bold=True))
    draw.text((545, 465), "Registrar", fill=(71, 85, 105), font=_get_font(14))

    # Embossed Seal
    draw.ellipse([(330, 390), (430, 490)], outline=(180, 140, 50), width=3)
    draw.text((355, 435), "SEAL", fill=(180, 140, 50), font=_get_font(18, is_bold=True))

    if is_forged:
        np_arr = np.array(img)
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        base_rgb = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
        patch = Image.fromarray(base_rgb)
        pdraw = ImageDraw.Draw(patch)
        # Splice candidate name
        pdraw.rectangle([(280, 195), (460, 235)], fill=(255, 254, 250))
        pdraw.text((300, 200), "Vikram Malhotra", fill=(0, 0, 0), font=f_cand)
        return patch

    return img


# ---------------------------------------------------------------------------
# 4. Transfer Certificate (TC)
# ---------------------------------------------------------------------------
def generate_transfer_certificate(dob: str = "12/05/2006", is_forged: bool = False) -> Image.Image:
    w, h = 600, 800
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(20, is_bold=True)
    f_head = _get_font(17, is_bold=True)
    f_reg = _get_font(14)
    f_bold = _get_font(14, is_bold=True)

    draw.text((150, 40), "ST. XAVIER SENIOR SCHOOL", fill=(15, 23, 42), font=f_title)
    draw.text((180, 75), "TRANSFER CERTIFICATE", fill=(71, 85, 105), font=f_head)
    draw.line([(40, 110), (560, 110)], fill=(15, 23, 42), width=2)

    draw.text((45, 130), "TC No: TC-2026-4412", fill=(30, 41, 59), font=f_bold)
    draw.text((380, 130), "Admission No: ADM-18492", fill=(30, 41, 59), font=f_bold)
    draw.line([(40, 160), (560, 160)], fill=(203, 213, 225), width=1)

    fields = [
        ("1. Name of Pupil", "Priya Nair"),
        ("2. Father's / Guardian's Name", "Ramesh Nair"),
        ("3. Nationality", "Indian"),
        ("4. Date of Birth", dob),
        ("5. Class in which the pupil last studied", "Class XII (Science)"),
        ("6. School / Board Annual Examination", "Passed CBSE Class XII"),
        ("7. Whether qualified for promotion", "Yes"),
        ("8. Month up to which dues paid", "March 2026"),
        ("9. General Conduct", "Good"),
        ("10. Date of Application for Certificate", "10/05/2026"),
        ("11. Date of Issue of Certificate", "15/05/2026"),
        ("12. Reason for leaving the school", "Higher Studies")
    ]

    y = 185
    for num_label, val in fields:
        draw.text((45, y), num_label, fill=(71, 85, 105), font=f_reg)
        draw.text((340, y), f": {val}", fill=(15, 23, 42), font=f_bold if "Date of Birth" in num_label and is_forged else f_reg)
        draw.line([(40, y + 28), (560, y + 28)], fill=(241, 245, 249), width=1)
        y += 42

    y += 30
    draw.text((45, y), "Class Teacher", fill=(30, 41, 59), font=f_reg)
    draw.text((430, y), "Principal Signature", fill=(30, 41, 59), font=f_bold)

    if is_forged:
        np_arr = np.array(img)
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        base_rgb = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
        patch = Image.fromarray(base_rgb)
        pdraw = ImageDraw.Draw(patch)
        # Alter DOB from 12/05/2006 to 12/05/2008
        pdraw.rectangle([(340, 305), (480, 335)], fill=(255, 255, 255))
        pdraw.text((340, 310), ": 12/05/2008", fill=(0, 0, 0), font=f_bold)
        return patch

    return img


# ---------------------------------------------------------------------------
# 5. Commercial Invoice
# ---------------------------------------------------------------------------
def generate_invoice(total_amount: str = "$450.00", is_forged: bool = False) -> Image.Image:
    w, h = 650, 850
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(24, is_bold=True)
    f_bold = _get_font(15, is_bold=True)
    f_reg = _get_font(14)
    f_mono = _get_font(13)

    draw.rectangle([(0, 0), (w, 100)], fill=(30, 41, 59))
    draw.text((40, 30), "GLOBAL LOGISTICS CORP", fill=(255, 255, 255), font=f_title)
    draw.text((480, 40), "INVOICE", fill=(148, 163, 184), font=f_bold)

    draw.text((40, 130), "BILLED TO:", fill=(100, 116, 139), font=f_bold)
    draw.text((40, 155), "Apex Holdings Ltd.", fill=(15, 23, 42), font=f_reg)
    draw.text((420, 130), "INVOICE #: INV-2026-881", fill=(15, 23, 42), font=f_mono)
    draw.text((420, 155), "DATE: 08/10/2026", fill=(15, 23, 42), font=f_mono)

    draw.rectangle([(40, 210), (610, 245)], fill=(241, 245, 249))
    draw.text((55, 220), "DESCRIPTION", fill=(30, 41, 59), font=f_bold)
    draw.text((520, 220), "AMOUNT", fill=(30, 41, 59), font=f_bold)

    draw.text((55, 265), "Cloud Security Audit & Inspection", fill=(51, 65, 85), font=f_reg)
    draw.text((520, 265), "$225.00", fill=(51, 65, 85), font=f_reg)

    draw.text((55, 305), "Database Sharding Optimization", fill=(51, 65, 85), font=f_reg)
    draw.text((520, 305), "$225.00", fill=(51, 65, 85), font=f_reg)

    draw.line([(40, 360), (610, 360)], fill=(203, 213, 225), width=1)
    draw.text((380, 380), "SUBTOTAL:", fill=(71, 85, 105), font=f_reg)
    draw.text((520, 380), "$412.84", fill=(15, 23, 42), font=f_reg)

    draw.text((380, 410), "TAX (9.0%):", fill=(71, 85, 105), font=f_reg)
    draw.text((530, 410), "$37.16", fill=(15, 23, 42), font=f_reg)

    draw.line([(380, 445), (610, 445)], fill=(15, 23, 42), width=2)
    draw.text((380, 460), "TOTAL DUE:", fill=(15, 23, 42), font=f_bold)
    draw.text((520, 460), total_amount, fill=(15, 23, 42), font=f_bold)

    if is_forged:
        np_arr = np.array(img)
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        base_rgb = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
        patch = Image.fromarray(base_rgb)
        pdraw = ImageDraw.Draw(patch)
        pdraw.rectangle([(510, 455), (600, 490)], fill=(255, 255, 255))
        pdraw.text((520, 460), "$950.00", fill=(0, 0, 0), font=f_bold)
        return patch

    return img


def generate_all_samples():
    """Generates synthetic dataset across all categories."""
    out_dir = os.path.join(os.path.dirname(__file__))
    os.makedirs(out_dir, exist_ok=True)

    # 1. Fee Receipt
    generate_coffee_receipt(total_amount="$15.50", is_forged=False).save(os.path.join(out_dir, "sample_authentic_receipt.png"))
    generate_coffee_receipt(total_amount="$85.50", is_forged=True).save(os.path.join(out_dir, "sample_forged_amount_receipt.png"))

    # Comparison Receipt Pair
    generate_coffee_receipt(total_amount="$15.50", is_forged=False).save(os.path.join(out_dir, "sample_reference_receipt.png"))
    sub_img = generate_coffee_receipt(total_amount="$85.50", is_forged=True).rotate(1.8, resample=Image.BICUBIC, fillcolor=(248, 247, 244))
    sub_img.save(os.path.join(out_dir, "sample_submitted_altered_receipt.png"))

    # 2. Marksheet (Authentic: Math 45, Total 360 vs Forged: Math 85, Total 400)
    generate_marksheet(math_marks=45, total_marks=360, is_forged=False).save(os.path.join(out_dir, "sample_authentic_marksheet.png"))
    generate_marksheet(math_marks=85, total_marks=400, is_forged=True).save(os.path.join(out_dir, "sample_forged_marksheet.png"))

    # Comparison Marksheet Pair
    generate_marksheet(math_marks=45, total_marks=360, is_forged=False).save(os.path.join(out_dir, "sample_ref_marksheet.png"))
    sub_ms = generate_marksheet(math_marks=85, total_marks=400, is_forged=True).rotate(1.5, resample=Image.BICUBIC, fillcolor=(253, 253, 252))
    sub_ms.save(os.path.join(out_dir, "sample_sub_marksheet.png"))

    # 3. Educational Certificate
    generate_degree_certificate(candidate_name="Ananya Sen", is_forged=False).save(os.path.join(out_dir, "sample_authentic_certificate.png"))
    generate_degree_certificate(candidate_name="Vikram Malhotra", is_forged=True).save(os.path.join(out_dir, "sample_forged_certificate.png"))

    # 4. Transfer Certificate (TC)
    generate_transfer_certificate(dob="12/05/2006", is_forged=False).save(os.path.join(out_dir, "sample_authentic_tc.png"))
    generate_transfer_certificate(dob="12/05/2008", is_forged=True).save(os.path.join(out_dir, "sample_forged_tc.png"))

    # 5. Invoice
    generate_invoice(total_amount="$450.00", is_forged=False).save(os.path.join(out_dir, "sample_authentic_invoice.png"))
    generate_invoice(total_amount="$950.00", is_forged=True).save(os.path.join(out_dir, "sample_forged_invoice.png"))

    print("All multi-category test documents successfully generated in 'dataset/'!")


if __name__ == "__main__":
    generate_all_samples()
