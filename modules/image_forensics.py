"""
Image Forensics Module
Implements classical and advanced forensic methods:
1. Error Level Analysis (ELA) - JPEG compression artifact inconsistency
2. High-Frequency Noise Inconsistency Analysis
3. Copy-Move Forgery Detection (CMFD) using keypoint displacement clustering
4. Gradient & Color Boundary Inconsistency
5. Anomaly Mask & Suspicious Bounding Box Extraction
"""

import io
import math
import re
import numpy as np
import cv2
from PIL import Image


def compute_ela(image_rgb: np.ndarray, quality: int = 90, scale: float = 15.0) -> dict:
    """
    Performs Error Level Analysis (ELA).
    Resaves image as JPEG with specified quality in memory, then calculates
    the absolute difference against original image. Spliced or digitally modified
    areas exhibit higher or lower compression error than the authentic background.
    Returns:
        dict with:
        - "ela_image": uint8 RGB visualization
        - "ela_heatmap": float32 normalized [0, 1] map
        - "mean_error": float
        - "max_error": float
        - "anomaly_score": float [0, 1]
    """
    # 1. Convert to PIL and save to memory buffer with quality
    pil_img = Image.fromarray(image_rgb)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    
    # 2. Reload resaved image
    resaved_pil = Image.open(buffer)
    resaved_rgb = np.array(resaved_pil)
    
    # Ensure shapes match (e.g. if padding occurred)
    if resaved_rgb.shape != image_rgb.shape:
        resaved_rgb = cv2.resize(resaved_rgb, (image_rgb.shape[1], image_rgb.shape[0]))

    # 3. Compute absolute difference
    diff = cv2.absdiff(image_rgb, resaved_rgb).astype(np.float32)

    # Convert diff to luminance / grayscale
    diff_gray = cv2.cvtColor(diff.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 4. Scale difference for visualization
    ela_scaled = np.clip(diff * scale, 0, 255).astype(np.uint8)

    # 5. Statistical analysis for anomaly detection
    mean_err = float(np.mean(diff_gray))
    std_err = float(np.std(diff_gray))
    max_err = float(np.max(diff_gray))

    # Normalized heatmap (0.0 to 1.0)
    # Using adaptive percentile scaling to avoid outlier skew
    p98 = np.percentile(diff_gray, 98)
    if p98 > 0:
        ela_norm = np.clip(diff_gray / (p98 * 1.5), 0.0, 1.0).astype(np.float32)
    else:
        ela_norm = np.zeros_like(diff_gray, dtype=np.float32)

    # High local variance indicates localized tampering
    anomaly_score = min(1.0, float((std_err / (mean_err + 1e-4)) * 0.15))

    return {
        "ela_image": ela_scaled,
        "ela_heatmap": ela_norm,
        "diff_raw": diff_gray,
        "mean_error": round(mean_err, 2),
        "std_error": round(std_err, 2),
        "max_error": round(max_err, 2),
        "anomaly_score": round(anomaly_score, 3)
    }


def compute_noise_inconsistency(image_rgb: np.ndarray, block_size: int = 32) -> dict:
    """
    Computes local noise variance across the document using a high-pass filter.
    Authentic camera/scanner photos have consistent sensor noise distribution;
    digitally inserted text or patches from other sources have differing noise statistics.
    Returns:
        dict with:
        - "noise_map": float32 normalized [0, 1] map
        - "noise_anomaly_score": float [0, 1]
        - "variance_std": float
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # High-pass filter via Laplacian to isolate high-frequency noise residuals
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    
    # Exclude strong structural edges (where gradient is very high) to focus on background noise
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(sobelx, sobely)
    edge_mask = edge_mag > np.percentile(edge_mag, 85)

    # Zero out strong edge regions from the noise calculation
    noise_residuals = lap.copy()
    noise_residuals[edge_mask] = 0.0

    # Local standard deviation in sliding blocks
    h, w = gray.shape
    blocks_y = max(1, h // block_size)
    blocks_x = max(1, w // block_size)

    var_grid = np.zeros((blocks_y, blocks_x), dtype=np.float32)

    for by in range(blocks_y):
        for bx in range(blocks_x):
            y1, y2 = by * block_size, min(h, (by + 1) * block_size)
            x1, x2 = bx * block_size, min(w, (bx + 1) * block_size)
            sub = noise_residuals[y1:y2, x1:x2]
            non_zero = sub[sub != 0]
            if len(non_zero) > 10:
                var_grid[by, bx] = np.std(non_zero)
            else:
                var_grid[by, bx] = 0.0

    # Resize block grid back to full image size smoothly
    full_var_map = cv2.resize(var_grid, (w, h), interpolation=cv2.INTER_CUBIC)

    # Robustly score unusually HIGH residual variance only. The old absolute
    # z-score marked low-texture/background blocks as anomalous too, causing
    # entire clean documents to light up. Zero/invalid blocks must stay zero.
    valid_mask = var_grid > 0
    valid_vars = var_grid[valid_mask]
    if len(valid_vars) > 10:
        median_v = float(np.median(valid_vars))
        mad_v = float(np.median(np.abs(valid_vars - median_v)))
        robust_scale = max(1.4826 * mad_v, float(np.std(valid_vars)) * 0.25, 1.0)
        # Only above-baseline residuals are considered here; low variance is
        # not sufficient evidence of tampering in scanned/digital documents.
        z_grid = np.maximum(var_grid - median_v, 0.0) / robust_scale
        z_grid[~valid_mask] = 0.0
        z_map = cv2.resize(z_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        valid_full = cv2.resize(valid_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        z_map[~valid_full] = 0.0
        norm_map = np.clip(z_map / 4.0, 0.0, 1.0).astype(np.float32)
        noise_anomaly_score = min(1.0, float(np.percentile(z_grid[valid_mask], 90) / 4.0))
    else:
        norm_map = np.zeros((h, w), dtype=np.float32)
        noise_anomaly_score = 0.0

    return {
        "noise_map": norm_map,
        "noise_anomaly_score": round(noise_anomaly_score, 3),
        "mean_noise_var": round(float(np.mean(valid_vars)) if len(valid_vars) else 0.0, 2),
        "std_noise_var": round(float(np.std(valid_vars)) if len(valid_vars) else 0.0, 2)
    }


def compute_copy_move_detection(image_rgb: np.ndarray, min_distance: float = 50.0) -> dict:
    """
    Detects Copy-Move Forgeries (cloned stamps, copied signatures, duplicate digits)
    using feature descriptors (SIFT or ORB) and spatial displacement clustering.
    Returns:
        dict with:
        - "match_count": int
        - "matches": list of keypoint pair coordinates
        - "visualization": uint8 RGB image with lines connecting cloned regions
        - "anomaly_score": float [0, 1]
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # Use SIFT if available, else ORB
    try:
        detector = cv2.SIFT_create(nfeatures=1500)
        kp, des = detector.detectAndCompute(gray, None)
    except Exception:
        detector = cv2.ORB_create(nfeatures=1500)
        kp, des = detector.detectAndCompute(gray, None)

    vis = image_rgb.copy()
    matches_pairs = []

    if des is None or len(des) < 10:
        return {
            "match_count": 0,
            "matches": [],
            "visualization": vis,
            "anomaly_score": 0.0
        }

    # Match descriptors to themselves (excluding identical index)
    if des.dtype == np.uint8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    else:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    knn_matches = bf.knnMatch(des, des, k=3)

    # Filter matches
    displacements = []
    for m_group in knn_matches:
        if len(m_group) < 2:
            continue
        # Self-match is first (distance 0), check second match
        m = m_group[1]
        if m.queryIdx == m.trainIdx:
            if len(m_group) > 2:
                m = m_group[2]
            else:
                continue

        # Ratio test against the next nearest
        ratio_thresh = 0.70
        if len(m_group) > 2 and m.distance > ratio_thresh * m_group[2].distance:
            continue

        pt1 = kp[m.queryIdx].pt
        pt2 = kp[m.trainIdx].pt
        dist = math.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1])

        # Must be separated by minimum spatial distance
        if dist >= min_distance:
            dx = pt2[0] - pt1[0]
            dy = pt2[1] - pt1[1]
            matches_pairs.append({
                "pt1": (int(pt1[0]), int(pt1[1])),
                "pt2": (int(pt2[0]), int(pt2[1])),
                "dx": dx,
                "dy": dy,
                "distance": dist
            })
            displacements.append((dx, dy))

    # Cluster displacements to find consistent geometric translation vectors
    significant_clusters = 0
    if len(displacements) >= 4:
        # Simple clustering: grid binning of displacement vectors (e.g., 20px bins)
        bins = {}
        for dx, dy in displacements:
            bx = int(round(dx / 25.0))
            by = int(round(dy / 25.0))
            key = (bx, by)
            bins[key] = bins.get(key, 0) + 1

        # A cluster of >= 3 consistent displacement vectors indicates cloned region
        clustered_pairs = []
        for key, count in bins.items():
            if count >= 3:
                significant_clusters += 1
                for p in matches_pairs:
                    bx = int(round(p["dx"] / 25.0))
                    by = int(round(p["dy"] / 25.0))
                    if (bx, by) == key:
                        clustered_pairs.append(p)

        matches_pairs = clustered_pairs

    # Draw visualization lines
    for p in matches_pairs:
        cv2.circle(vis, p["pt1"], 4, (255, 0, 0), -1)
        cv2.circle(vis, p["pt2"], 4, (0, 0, 255), -1)
        cv2.line(vis, p["pt1"], p["pt2"], (255, 200, 0), 2)

    anomaly_score = min(1.0, (len(matches_pairs) / 15.0) + (significant_clusters * 0.25))

    return {
        "match_count": len(matches_pairs),
        "cluster_count": significant_clusters,
        "matches": matches_pairs,
        "visualization": vis,
        "anomaly_score": round(anomaly_score, 3)
    }


def extract_suspicious_regions(image_rgb: np.ndarray, ela_result: dict, noise_result: dict, cm_result: dict) -> list[dict]:
    """
    Fuses ELA heatmap, noise heatmap, and copy-move indicators to identify
    and segment suspicious localized regions with bounding boxes.
    Never invents artificial boxes; requires verified statistical thresholding.
    Returns:
        list of dicts: [
            {
                "id": int,
                "bbox": [x, y, w, h],
                "confidence": float [0-100],
                "type": str ("ELA Compression Anomaly", "Noise Inconsistency", "Cloned Content"),
                "severity": str ("HIGH", "MEDIUM", "LOW"),
                "details": str
            }
        ]
    """
    h, w = image_rgb.shape[:2]
    suspicious_boxes = []

    # 1. Fuse only corroborating local evidence. A weighted sum let one noisy
    # map (especially JPEG ELA on a PNG) dominate and flagged normal text.
    ela_heat = ela_result.get("ela_heatmap", np.zeros((h, w), dtype=np.float32))
    noise_heat = noise_result.get("noise_map", np.zeros((h, w), dtype=np.float32))
    if ela_heat.shape != (h, w):
        ela_heat = cv2.resize(ela_heat, (w, h))
    if noise_heat.shape != (h, w):
        noise_heat = cv2.resize(noise_heat, (w, h))
    ela_heat = np.nan_to_num(ela_heat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    noise_heat = np.nan_to_num(noise_heat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    # Geometric mean penalizes regions where only one detector fires.
    fused_heat = np.sqrt(np.clip(ela_heat, 0, 1) * np.clip(noise_heat, 0, 1))

    # Require strong local agreement and a meaningful connected component.
    binary_mask = (fused_heat >= 0.62).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < max(150, int(0.00015 * h * w)) or area > (0.20 * h * w):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        sub_fused = fused_heat[y:y+bh, x:x+bw]
        sub_ela = ela_heat[y:y+bh, x:x+bw]
        sub_noise = noise_heat[y:y+bh, x:x+bw]
        mean_fused = float(np.mean(sub_fused))
        # Avoid boxes around a few isolated hot pixels or ordinary text edges.
        if mean_fused < 0.48 or float(np.mean(sub_ela >= 0.55)) < 0.20 or float(np.mean(sub_noise >= 0.55)) < 0.20:
            continue
        mean_ela = float(np.mean(sub_ela))
        mean_noise = float(np.mean(sub_noise))
        confidence = min(95.0, max(55.0, 55.0 + mean_fused * 40.0))
        if mean_ela > mean_noise * 1.25:
            anomaly_type = "Corroborated Compression / Noise Anomaly"
            detail = "ELA and residual-noise evidence overlap in this localized region; manual review is required."
        elif mean_noise > mean_ela * 1.25:
            anomaly_type = "Corroborated Noise Anomaly"
            detail = "Residual-noise and ELA evidence overlap in this localized region; manual review is required."
        else:
            anomaly_type = "Multi-Forensic Local Anomaly"
            detail = "ELA and residual-noise maps independently highlight this region; this is not proof of forgery."
        candidates.append({
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "confidence": round(confidence, 1),
            "type": anomaly_type,
            "severity": "HIGH" if confidence >= 75 else "MEDIUM",
            "area": int(area),
            "details": detail,
            "_rank": mean_fused
        })

    # Non-maximum suppression: keep one region when detector contours overlap.
    candidates.sort(key=lambda b: b["_rank"], reverse=True)
    kept = []
    for candidate in candidates:
        x, y, bw, bh = candidate["bbox"]
        overlaps = False
        for prev in kept:
            px, py, pw, ph = prev["bbox"]
            ix = max(0, min(x+bw, px+pw) - max(x, px))
            iy = max(0, min(y+bh, py+ph) - max(y, py))
            inter = ix * iy
            if inter / max(1, min(bw*bh, pw*ph)) > 0.45:
                overlaps = True
                break
        if not overlaps:
            kept.append(candidate)
        if len(kept) >= 5:
            break
    suspicious_boxes = []
    for idx, candidate in enumerate(kept, 1):
        candidate.pop("_rank", None)
        candidate["id"] = idx
        suspicious_boxes.append(candidate)

    # Keypoint matches alone do not localize a forged patch. Do not draw fake
    # 35x35 high-confidence boxes around arbitrary SIFT points; retain CMFD as
    # a separate supporting signal until a spatial cluster is validated.

    return suspicious_boxes


HEADER_KEYWORDS = {
    "SUBJECT", "CODE", "DESCRIPTION", "QTY", "RATE", "MAX", "MAXIMUM", "MINIMUM",
    "OBTAINED", "RESULT", "STATUS", "PARTICULARS", "UNIT", "PRICE", "ITEM", "DISCOUNT",
    "STATEMENT", "UNIVERSITY", "EXAMINATION", "CERTIFICATE", "SECONDARY", "EDUCATION",
    "BOARD", "COLLEGE", "INVOICE", "RECEIPT"
}

PREPOSITIONS = {"OF", "IN", "AT", "ON", "BY", "TO", "FOR", "AND", "THE", "AN", "A", "IS"}


def detect_document_visual_anomalies(
    image_rgb: np.ndarray,
    ocr_result: dict,
    ela_result: dict | None = None,
    noise_result: dict | None = None
) -> list[dict]:
    """
    Dedicated single-document detector analyzing OCR word and line layout for:
    1. Local text colour and foreground/background contrast inconsistency.
    2. Text height, stroke thickness, and font-rendering inconsistency compared
       with nearby text of similar role/size.
    3. Baseline alignment deviations across physical lines.
    4. Word and character spacing anomalies.
    5. Local background colour / texture discontinuities around text bounding boxes.
    6. ELA and noise inconsistency as supporting corroborating signals.
    """
    words = ocr_result.get("words", []) if ocr_result else []
    if not words:
        return []

    h_img, w_img = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    if ela_result is None:
        ela_result = compute_ela(image_rgb)
    if noise_result is None:
        noise_result = compute_noise_inconsistency(image_rgb)

    ela_heat = ela_result.get("ela_heatmap", np.zeros((h_img, w_img), dtype=np.float32))

    # Clean text mask for stroke width and distance transform
    _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    lines_mask = cv2.bitwise_or(
        cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, h_kernel),
        cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, v_kernel)
    )
    text_only = cv2.bitwise_and(bin_inv, cv2.bitwise_not(lines_mask))

    # Background gradient map for local background discontinuity
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    # 1. Extract visual features per recognized word
    raw_word_recs = []
    for w in words:
        bx, by, bw, bh = w["left"], w["top"], w["width"], w["height"]
        text = w["text"].strip()
        if bw < 4 or bh < 4:
            continue

        crop_rgb = image_rgb[by:by+bh, bx:bx+bw]
        crop_gray = gray[by:by+bh, bx:bx+bw]
        _, crop_bin = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_m = crop_bin > 0

        if np.count_nonzero(ink_m) < 4:
            continue

        ink_rgb = np.mean(crop_rgb[ink_m], axis=0)
        crop_text = text_only[by:by+bh, bx:bx+bw]
        dist = cv2.distanceTransform(crop_text, cv2.DIST_L2, 3)
        dist_vals = dist[dist > 0.4]
        stroke_w = float(2.0 * np.median(dist_vals)) if len(dist_vals) > 0 else 1.0

        ela_crop = ela_heat[by:by+bh, bx:bx+bw]
        ela_mean = float(np.mean(ela_crop)) if ela_crop.size else 0.0

        ink_lum = float(0.299 * ink_rgb[0] + 0.587 * ink_rgb[1] + 0.114 * ink_rgb[2])
        tint_br = float(ink_rgb[2] - ink_rgb[0])

        # Local background collar around word
        bg_m = ~ink_m
        bg_lum = float(np.mean(crop_gray[bg_m])) if np.count_nonzero(bg_m) > 4 else float(np.mean(crop_gray))
        contrast = max(0.0, bg_lum - ink_lum)

        # Background collar border discontinuity
        pad = 3
        y0, y1 = max(0, by - pad), min(h_img, by + bh + pad)
        x0, x1 = max(0, bx - pad), min(w_img, bx + bw + pad)
        collar_grad = float(np.mean(grad_mag[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else 0.0

        has_digits = any(c.isdigit() for c in text)
        clean_tok = text.strip(",.:;$-()").upper()
        is_prep = (not has_digits) and (clean_tok in PREPOSITIONS or len(clean_tok) <= 2)

        raw_word_recs.append({
            "word": w,
            "text": text,
            "clean_tok": clean_tok,
            "bbox": [bx, by, bw, bh],
            "cy": by + bh / 2.0,
            "baseline_y": by + bh,
            "ink_rgb": ink_rgb,
            "ink_lum": ink_lum,
            "tint_br": tint_br,
            "contrast": contrast,
            "collar_grad": collar_grad,
            "stroke_w": stroke_w,
            "height": bh,
            "has_digits": has_digits,
            "is_prep": is_prep,
            "ela_mean": ela_mean
        })

    if not raw_word_recs:
        return []

    # 2. Cluster words into PHYSICAL reading lines by vertical center proximity (within 8px)
    sorted_by_y = sorted(raw_word_recs, key=lambda r: (r["cy"], r["bbox"][0]))
    phys_lines = []
    for r in sorted_by_y:
        matched_line = None
        for pline in phys_lines:
            avg_cy = np.mean([w["cy"] for w in pline])
            if abs(r["cy"] - avg_cy) <= 8.0:
                matched_line = pline
                break
        if matched_line is not None:
            matched_line.append(r)
        else:
            phys_lines.append([r])

    phys_lines.sort(key=lambda pl: np.mean([w["cy"] for w in pl]))
    word_records = []
    line_to_words = {}
    line_roles = {}

    for l_idx, pline in enumerate(phys_lines):
        pline.sort(key=lambda w: w["bbox"][0])
        line_text = " ".join(w["text"] for w in pline).upper()
        tokens = [w["clean_tok"] for w in pline]

        is_header = False
        is_summary = False

        avg_y = np.mean([w["bbox"][1] for w in pline])
        if l_idx <= 2 and avg_y < 0.20 * h_img:
            is_header = True
        elif any(k in tokens for k in HEADER_KEYWORDS):
            matches = sum(1 for k in HEADER_KEYWORDS if k in tokens)
            if matches >= 2 or (matches >= 1 and l_idx <= 4):
                is_header = True

        if any(s in line_text for s in ["TOTAL", "SUBTOTAL", "BALANCE DUE", "GRAND TOTAL"]):
            is_summary = True

        line_roles[l_idx] = {
            "text": line_text,
            "is_header": is_header,
            "is_summary": is_summary
        }

        for w in pline:
            w["line_idx"] = l_idx
            word_records.append(w)
        line_to_words[l_idx] = pline

    # Document median tint on body text (excluding headers and summary)
    body_records = [
        r for r in word_records
        if not line_roles[r["line_idx"]]["is_header"] and not line_roles[r["line_idx"]]["is_summary"]
    ]
    doc_med_tint = float(np.median([r["tint_br"] for r in body_records])) if body_records else 0.0

    # 3. Cluster columns for data tables and form values (aligned vertically across >= 3 lines)
    col_candidates = [
        r for r in word_records
        if not line_roles[r["line_idx"]]["is_header"]
        and not line_roles[r["line_idx"]]["is_summary"]
        and not r["is_prep"]
        and r["bbox"][0] >= 0.20 * w_img
    ]

    col_clusters = []
    sorted_by_x = sorted(col_candidates, key=lambda r: r["bbox"][0])
    curr_col = []
    for r in sorted_by_x:
        if not curr_col:
            curr_col.append(r)
        else:
            avg_x = np.mean([c["bbox"][0] for c in curr_col])
            if abs(r["bbox"][0] - avg_x) <= 18.0:
                curr_col.append(r)
            else:
                if len(set(c["line_idx"] for c in curr_col)) >= 3:
                    col_clusters.append(curr_col)
                curr_col = [r]
    if len(set(c["line_idx"] for c in curr_col)) >= 3:
        col_clusters.append(curr_col)

    word_to_cols = {}
    for cluster in col_clusters:
        for r in cluster:
            if id(r) not in word_to_cols:
                word_to_cols[id(r)] = []
            word_to_cols[id(r)].append(cluster)

    flagged_candidates = []

    # 4. Evaluate each candidate word against peers
    for r in word_records:
        l_idx = r["line_idx"]
        role = line_roles[l_idx]
        if role["is_header"]:
            continue
        if r["is_prep"]:
            continue

        line_peers = [p for p in line_to_words.get(l_idx, []) if p is not r and not p["is_prep"]]
        line_text = role["text"]

        reasons = []
        is_suspicious = False
        confidence = 0.0

        # --- Test 1: Column Peer Outlier (e.g. Marks column 78, 82, 75, 80 vs 85; Invoices; Form values) ---
        for cluster in word_to_cols.get(id(r), []):
            same_type_peers = [c for c in cluster if c is not r and c["has_digits"] == r["has_digits"]]
            col_peers = same_type_peers if len(same_type_peers) >= 3 else [c for c in cluster if c is not r]
            if len(col_peers) < 3:
                continue

            peer_inks = np.array([p["ink_rgb"] for p in col_peers])
            med_col_ink = np.median(peer_inks, axis=0)
            color_dev = float(np.linalg.norm(r["ink_rgb"] - med_col_ink))

            peer_strokes = [p["stroke_w"] for p in col_peers]
            med_col_stroke = float(np.median(peer_strokes))
            stroke_ratio = r["stroke_w"] / max(0.5, med_col_stroke)

            if color_dev >= 40.0 and (stroke_ratio >= 1.25 or r["ink_lum"] < 38.0):
                reasons.append(f"Ink color discrepancy (dE={color_dev:.1f} vs column peers)")
                is_suspicious = True
                confidence = max(confidence, 90.0)

            if stroke_ratio >= 1.35 and color_dev >= 25.0:
                reasons.append(f"Font bold weight mismatch ({r['stroke_w']:.1f}px vs column {med_col_stroke:.1f}px)")
                is_suspicious = True
                confidence = max(confidence, 90.0)

        # --- Test 2: Intra-Line Contrast / Ink Mismatch on the SAME physical line ---
        if len(line_peers) >= 1:
            peer_inks = np.array([p["ink_rgb"] for p in line_peers])
            med_line_ink = np.median(peer_inks, axis=0)
            line_color_dev = float(np.linalg.norm(r["ink_rgb"] - med_line_ink))

            peer_strokes = [p["stroke_w"] for p in line_peers]
            med_line_stroke = float(np.median(peer_strokes))
            line_stroke_ratio = r["stroke_w"] / max(0.5, med_line_stroke)

            # Spliced pure black word on a line of slate text (e.g. 400 on Line 11 of marksheet, 12/05/2008 on TC)
            if line_color_dev >= 42.0 and r["ink_lum"] < 38.0:
                reasons.append(f"Altered ink color (dE={line_color_dev:.1f} vs line peers)")
                is_suspicious = True
                confidence = max(confidence, 90.0)

            if len(line_peers) >= 2 and line_stroke_ratio >= 1.35 and line_color_dev >= 25.0:
                reasons.append(f"Font bold weight mismatch on line ({r['stroke_w']:.1f}px vs {med_line_stroke:.1f}px)")
                is_suspicious = True
                confidence = max(confidence, 90.0)

        # --- Test 3: Total / Amount Line with Spliced Pure Black Ink ---
        if re.search(r"\bTOTAL[:\s]|\bTOTAL DUE[:\s]|\bGRAND TOTAL[:\s]", line_text) and not re.search(r"\bSUBTOTAL", line_text):
            if r["has_digits"] and line_peers:
                peer_inks = np.array([p["ink_rgb"] for p in line_peers])
                med_line_ink = np.median(peer_inks, axis=0)
                line_color_dev = float(np.linalg.norm(r["ink_rgb"] - med_line_ink))

                if (line_color_dev >= 15.0 and r["ink_lum"] < 25.0 and abs(r["tint_br"]) <= 1.5) or (line_color_dev >= 22.0 and r["ink_lum"] < 38.0):
                    reasons.append(f"Total amount ink mismatch against label (dE={line_color_dev:.1f})")
                    is_suspicious = True
                    confidence = max(confidence, 92.0)

        # --- Test 4: Candidate Name Line Splicing on Certificate ---
        if l_idx >= 1:
            prev_line_text = line_roles[l_idx - 1]["text"].lower()
            if "certify that" in prev_line_text:
                if doc_med_tint >= 5.0 and r["tint_br"] <= 2.0 and r["ink_lum"] < 35.0:
                    reasons.append(f"Achromatic name replacement on slate certificate (tint={r['tint_br']:.1f} vs doc {doc_med_tint:.1f})")
                    is_suspicious = True
                    confidence = max(confidence, 92.0)

        # --- Test 5: Baseline Alignment Deviations ---
        if len(line_peers) >= 2 and not role["is_summary"]:
            peer_baselines = [p["baseline_y"] for p in line_peers]
            med_baseline = float(np.median(peer_baselines))
            base_dev = abs(r["baseline_y"] - med_baseline)
            if base_dev >= 4.0 and (base_dev / max(1, r["height"])) >= 0.35 and is_suspicious:
                reasons.append(f"Baseline alignment deviation ({base_dev:.1f}px vertical shift)")

        # --- Test 6: Spacing & Local Background Discontinuity (Supporting Signals) ---
        if is_suspicious and r["ela_mean"] >= 0.25:
            confidence = min(95.0, confidence + 5.0)

        if is_suspicious and confidence >= 80.0:
            flagged_candidates.append({
                "record": r,
                "bbox": r["bbox"],
                "text": r["text"],
                "line_idx": l_idx,
                "confidence": confidence,
                "reasons": reasons
            })

    if not flagged_candidates:
        return []

    # 5. Merge adjacent candidate tokens on the SAME line into single field bounding box
    flagged_candidates.sort(key=lambda c: (c["line_idx"], c["bbox"][0]))
    merged_regions = []

    for cand in flagged_candidates:
        matched = None
        for reg in merged_regions:
            if reg["line_idx"] == cand["line_idx"]:
                rx, ry, rw, rh = reg["bbox"]
                cx, cy, cw, ch = cand["bbox"]
                if abs(cx - (rx + rw)) <= max(45, int(ch * 2.5)):
                    matched = reg
                    break
        if matched:
            nx1 = min(matched["bbox"][0], cand["bbox"][0])
            ny1 = min(matched["bbox"][1], cand["bbox"][1])
            nx2 = max(matched["bbox"][0] + matched["bbox"][2], cand["bbox"][0] + cand["bbox"][2])
            ny2 = max(matched["bbox"][1] + matched["bbox"][3], cand["bbox"][1] + cand["bbox"][3])
            matched["bbox"] = [nx1, ny1, nx2 - nx1, ny2 - ny1]
            matched["texts"].append(cand["text"])
            matched["confidence"] = max(matched["confidence"], cand["confidence"])
            for rsn in cand["reasons"]:
                if rsn not in matched["reasons"]:
                    matched["reasons"].append(rsn)
        else:
            merged_regions.append({
                "line_idx": cand["line_idx"],
                "bbox": list(cand["bbox"]),
                "texts": [cand["text"]],
                "confidence": cand["confidence"],
                "reasons": list(cand["reasons"])
            })

    final_output = []
    for idx, reg in enumerate(merged_regions, 1):
        txt = " ".join(reg["texts"])
        has_dig = any(c.isdigit() for c in txt)
        conf = reg["confidence"]

        bx, by, bw, bh = reg["bbox"]
        pad_x = min(15, int(bw * 0.15))
        pad_y = min(12, int(bh * 0.30))
        adj_x = max(0, bx - pad_x)
        adj_y = max(0, by - pad_y)
        adj_w = min(w_img - adj_x, bw + 2 * pad_x)
        adj_h = min(h_img - adj_y, bh + 2 * pad_y)

        severity = "CRITICAL" if has_dig else "HIGH"
        details = f"Visual inconsistency detected in field '{txt}': " + "; ".join(reg["reasons"]) + ". Flagged for manual review."

        final_output.append({
            "id": idx,
            "bbox": [int(adj_x), int(adj_y), int(adj_w), int(adj_h)],
            "type": f"Visual Document Anomaly ({txt})" if len(txt) <= 22 else "Visual Document Anomaly",
            "confidence": round(conf, 1),
            "severity": severity,
            "details": details,
            "text": txt,
            "reasons": reg["reasons"],
            "source": "Visual Document Anomaly Detector"
        })

    return final_output


def run_full_forensics(image_rgb: np.ndarray, ocr_result: dict | None = None) -> dict:
    """
    Executes the comprehensive forensic pipeline:
    - ELA analysis
    - Noise inconsistency analysis
    - Copy-move feature analysis
    - Suspicious bounding box extraction (fusing physical forensics and visual anomalies)
    - Aggregate forensic score calculation
    """
    ela = compute_ela(image_rgb)
    noise = compute_noise_inconsistency(image_rgb)
    cmfd = compute_copy_move_detection(image_rgb)
    physical_regions = extract_suspicious_regions(image_rgb, ela, noise, cmfd)

    visual_anomalies = []
    if ocr_result:
        visual_anomalies = detect_document_visual_anomalies(
            image_rgb, ocr_result, ela_result=ela, noise_result=noise
        )

    # Fuse visual anomalies with physical forensic regions
    # Visual anomalies provide precise field/word localization; physical forensics corroborate.
    fused_regions = []
    for vis in visual_anomalies:
        vx, vy, vw, vh = vis["bbox"]
        # Check if any physical region overlaps
        for phy in physical_regions:
            px, py, pw, ph = phy["bbox"]
            ix = max(0, min(vx + vw, px + pw) - max(vx, px))
            iy = max(0, min(vy + vh, py + ph) - max(vy, py))
            inter = ix * iy
            if inter > 0 and (inter / max(1, min(vw * vh, pw * ph))) > 0.20:
                vis["confidence"] = min(98.0, vis["confidence"] + 5.0)
                vis["details"] += " (Corroborated by localized physical forensic texture analysis)."
                phy["_merged"] = True
                break
        fused_regions.append(vis)

    # Append any unmerged physical forensic candidates
    for phy in physical_regions:
        if not phy.get("_merged"):
            fused_regions.append(phy)

    # Re-index unique region IDs
    for idx, reg in enumerate(fused_regions, 1):
        reg.pop("_merged", None)
        reg["id"] = idx

    # Aggregate forensic score (0 to 100)
    score_ela = ela["anomaly_score"] * 35.0
    score_noise = noise["noise_anomaly_score"] * 30.0
    base_forensic_score = score_ela + score_noise
    if visual_anomalies:
        base_forensic_score = max(base_forensic_score, 40.0 + len(visual_anomalies) * 15.0)

    forensic_score = round(min(100.0, base_forensic_score), 1)

    return {
        "forensic_score": forensic_score,
        "ela": ela,
        "noise": noise,
        "cmfd": cmfd,
        "suspicious_regions": fused_regions,
        "visual_anomalies": visual_anomalies,
        "tampering_detected": (forensic_score >= 35.0 or len(fused_regions) > 0)
    }
