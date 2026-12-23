"""
Segmentation Module
Handles document boundary detection, perspective correction,
semantic layout zoning (header, items, totals), and barcode/QR detection.
"""

import numpy as np
import cv2

try:
    from pyzbar.pyzbar import decode as decode_zbar
    PYZBAR_AVAILABLE = True
except Exception:
    PYZBAR_AVAILABLE = False


def detect_document_corners(image_rgb: np.ndarray) -> np.ndarray | None:
    """
    Finds the 4 corners of the document receipt if placed against a contrasting background.
    Returns array of 4 points [[x, y], ...] or None if no distinct quad found.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Sort by area descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    img_area = image_rgb.shape[0] * image_rgb.shape[1]

    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        # Must occupy at least 15% of frame
        if area < 0.15 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2)

    return None


def four_point_perspective_transform(image_rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Applies perspective transformation to un-warp document quad into a top-down rectangular view.
    """
    # Order points: top-left, top-right, bottom-right, bottom-left
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    (tl, tr, br, bl) = rect

    # Compute width of new image
    width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    max_w = max(int(width_a), int(width_b))

    # Compute height of new image
    height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    max_h = max(int(height_a), int(height_b))

    dst = np.array([
        [0, 0],
        [max_w - 1, 0],
        [max_w - 1, max_h - 1],
        [0, max_h - 1]
    ], dtype="float32")

    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image_rgb, m, (max_w, max_h))
    return warped


def detect_and_decode_codes(image_rgb: np.ndarray) -> list[dict]:
    """
    Detects and decodes QR codes and barcodes present in document.
    Returns:
        list of dicts: [
            {"type": str, "data": str, "bbox": [x, y, w, h]}
        ]
    """
    results = []

    if PYZBAR_AVAILABLE:
        try:
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            decoded = decode_zbar(gray)
            for item in decoded:
                r = item.rect
                raw_data = item.data.decode("utf-8", errors="replace")
                results.append({
                    "type": item.type,
                    "data": raw_data,
                    "bbox": [r.left, r.top, r.width, r.height]
                })
        except Exception:
            pass

    # OpenCV QR Code fallback if no codes found yet
    if not results:
        try:
            detector = cv2.QRCodeDetector()
            val, points, _ = detector.detectAndDecode(image_rgb)
            if val and points is not None:
                pts = points[0].astype(int)
                x_min, y_min = np.min(pts, axis=0)
                x_max, y_max = np.max(pts, axis=0)
                results.append({
                    "type": "QRCODE",
                    "data": val,
                    "bbox": [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)]
                })
        except Exception:
            pass

    return results


def segment_semantic_zones(image_rgb: np.ndarray, ocr_data: dict) -> dict:
    """
    Partitions receipt into vertical semantic zones:
    - Header (Merchant, store info)
    - Metadata (Date, time, order number)
    - Items (Line item descriptions & unit prices)
    - Financial Totals (Subtotal, Tax, Tip, Total)
    - Footer (Payment method, barcode, thank-you notes)
    """
    h, w = image_rgb.shape[:2]
    words = ocr_data.get("words", [])

    if not words:
        # Default vertical thirds
        return {
            "header": [0, 0, w, int(h * 0.25)],
            "items": [0, int(h * 0.25), w, int(h * 0.45)],
            "totals": [0, int(h * 0.70), w, int(h * 0.20)],
            "footer": [0, int(h * 0.90), w, int(h * 0.10)]
        }

    # Group words by Y coordinate
    y_coords = [w["top"] for w in words]
    min_y = min(y_coords)
    max_y = max(w["top"] + w["height"] for w in words)
    doc_span = max(10, max_y - min_y)

    header_bottom = int(min_y + doc_span * 0.25)
    items_bottom = int(min_y + doc_span * 0.65)
    totals_bottom = int(min_y + doc_span * 0.88)

    return {
        "header": [0, max(0, min_y - 10), w, header_bottom - min_y + 10],
        "items": [0, header_bottom, w, items_bottom - header_bottom],
        "totals": [0, items_bottom, w, totals_bottom - items_bottom],
        "footer": [0, totals_bottom, w, max_y - totals_bottom + 20]
    }
