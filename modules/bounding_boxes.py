"""
Bounding Boxes & Visualization Module
Draws high-contrast, professional bounding boxes with tinted fills and labels,
maps coordinates accurately to original resolution, and extracts cropped inspection patches.
"""

import numpy as np
import cv2

COLOR_MAP = {
    "CRITICAL": (230, 25, 45),     # Vivid Red
    "HIGH": (240, 70, 30),         # Orange-Red
    "MEDIUM": (245, 160, 20),      # Amber
    "LOW": (40, 180, 70),          # Green
    "FIELD": (25, 130, 240),       # Blue
    "INFO": (130, 80, 220)         # Purple
}


def draw_bounding_boxes(
    image_rgb: np.ndarray,
    boxes: list[dict],
    selected_id: int | None = None,
    alpha: float = 0.25
) -> np.ndarray:
    """
    Overlays stylized bounding boxes with semi-transparent fills and crisp badges.
    
    Each item in boxes should have:
    - "bbox": [x, y, w, h]
    - "severity": "CRITICAL" | "HIGH" | "MEDIUM" | "LOW" | "FIELD"
    - "id": int or str
    - optional "type" or "label"
    - optional "confidence"
    """
    vis = image_rgb.copy()
    overlay = image_rgb.copy()
    h_img, w_img = image_rgb.shape[:2]

    # First pass: semi-transparent tinted rectangles
    for item in boxes:
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [int(v) for v in bbox]
        x = max(0, min(w_img - 1, x))
        y = max(0, min(h_img - 1, y))
        w = max(1, min(w_img - x, w))
        h = max(1, min(h_img - y, h))

        severity = item.get("severity", "MEDIUM")
        color = COLOR_MAP.get(severity, (200, 200, 200))

        # Fill rectangle
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)

    cv2.addWeighted(overlay, alpha, vis, 1.0 - alpha, 0, vis)

    # Second pass: solid borders, selection highlights, and label tags
    for item in boxes:
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [int(v) for v in bbox]
        x = max(0, min(w_img - 1, x))
        y = max(0, min(h_img - 1, y))
        w = max(1, min(w_img - x, w))
        h = max(1, min(h_img - y, h))

        box_id = item.get("id")
        is_selected = (selected_id is not None and box_id == selected_id)

        severity = item.get("severity", "MEDIUM")
        color = COLOR_MAP.get(severity, (200, 200, 200))
        border_thickness = 3 if is_selected else 2

        # Draw box border
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, border_thickness)

        if is_selected:
            # Outer white glow for selection
            cv2.rectangle(vis, (max(0, x - 2), max(0, y - 2)), (min(w_img, x + w + 2), min(h_img, y + h + 2)), (255, 255, 255), 1)

        # Label tag
        raw_label = str(item.get("type", item.get("field", "Region")))
        # Long forensic explanations belong in the inspector/details panel, not
        # over the document where they obscure neighboring changed fields.
        if item.get("source") == "OCR Word Differential":
            raw_label = "Changed Text"
        elif len(raw_label) > 18:
            raw_label = raw_label[:15].rstrip() + "..."
        label_text = f"#{box_id} {raw_label}"
        if "confidence" in item:
            label_text += f" ({item['confidence']:.0f}%)"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness = 1
        (txt_w, txt_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

        # Tag position (above box, or inside if too close to top)
        tag_y = y - 4 if y - txt_h - 6 > 0 else y + txt_h + 8
        tag_x = x

        # Ensure tag stays within image boundary
        if tag_x + txt_w + 8 > w_img:
            tag_x = max(0, w_img - txt_w - 10)

        # Draw tag background
        cv2.rectangle(
            vis,
            (tag_x, tag_y - txt_h - 4),
            (tag_x + txt_w + 8, tag_y + baseline),
            color,
            -1
        )
        # Tag text in white or dark depending on color
        text_color = (255, 255, 255) if severity != "MEDIUM" else (20, 20, 20)
        cv2.putText(
            vis,
            label_text,
            (tag_x + 4, tag_y - 2),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA
        )

    return vis


def extract_inspection_patch(
    image_rgb: np.ndarray,
    bbox: list[int],
    padding: int = 20
) -> np.ndarray:
    """
    Crops a region from the image with contextual padding for close-up inspection.
    """
    h_img, w_img = image_rgb.shape[:2]
    x, y, w, h = [int(v) for v in bbox]

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w_img, x + w + padding)
    y2 = min(h_img, y + h + padding)

    patch = image_rgb[y1:y2, x1:x2].copy()
    return patch


def scale_bbox(bbox: list[int], src_shape: tuple[int, int], dst_shape: tuple[int, int]) -> list[int]:
    """
    Scales bounding box coordinates from src resolution (H, W) to dst resolution (H, W).
    """
    src_h, src_w = src_shape[:2]
    dst_h, dst_w = dst_shape[:2]

    scale_x = dst_w / float(src_w)
    scale_y = dst_h / float(src_h)

    x, y, w, h = bbox
    return [
        int(round(x * scale_x)),
        int(round(y * scale_y)),
        int(round(w * scale_x)),
        int(round(h * scale_y))
    ]
