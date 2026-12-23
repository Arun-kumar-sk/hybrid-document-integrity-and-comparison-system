"""
Document Preprocessing Module
Handles file loading, validation, multi-page PDF rendering,
image quality assessment, deskewing, and illumination normalization.
"""

import io
import math
import numpy as np
import cv2
from PIL import Image

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

SUPPORTED_EXTENSIONS = {
    "image": [".png", ".jpg", ".jpeg", ".tiff"],
    "pdf": [".pdf"]
}

MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


def validate_file(file_bytes: bytes, filename: str, max_size_mb: int = 25):
    """
    Validates uploaded file against size limits and supported MIME/file extensions.
    Returns: (is_valid: bool, error_message: str or None, file_type: str)
    """
    if not file_bytes:
        return False, "Uploaded file is empty (0 bytes).", "unknown"

    if len(file_bytes) > max_size_mb * 1024 * 1024:
        return False, f"File size ({len(file_bytes) / (1024*1024):.1f} MB) exceeds maximum allowed limit of {max_size_mb} MB.", "unknown"

    filename_lower = filename.lower()
    is_pdf = any(filename_lower.endswith(ext) for ext in SUPPORTED_EXTENSIONS["pdf"])
    is_img = any(filename_lower.endswith(ext) for ext in SUPPORTED_EXTENSIONS["image"])

    if not is_pdf and not is_img:
        allowed = ", ".join(SUPPORTED_EXTENSIONS["image"] + SUPPORTED_EXTENSIONS["pdf"])
        return False, f"Unsupported file extension. Allowed formats: {allowed}", "unknown"

    # Deep verification by attempting to read headers
    if is_pdf:
        if fitz is None:
            return False, "PyMuPDF library is not installed to process PDF documents.", "pdf"
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            if len(doc) == 0:
                doc.close()
                return False, "PDF document contains 0 pages.", "pdf"
            doc.close()
            return True, None, "pdf"
        except Exception as e:
            return False, f"Failed to parse PDF document structure: {str(e)}", "pdf"
    else:
        try:
            with Image.open(io.BytesIO(file_bytes)) as pil_img:
                pil_img.verify()
            return True, None, "image"
        except Exception as e:
            return False, f"Corrupted or invalid image file: {str(e)}", "image"


def load_document(file_bytes_or_path, is_pdf: bool = None, page_num: int = 0, dpi: int = 200):
    """
    Loads an image or PDF into a NumPy RGB array.
    Returns: (image_rgb: np.ndarray, num_pages: int, metadata: dict)
    """
    metadata = {
        "page_num": page_num,
        "dpi": dpi,
        "original_format": None,
        "page_count": 1
    }

    # Determine if it's bytes or path
    if isinstance(file_bytes_or_path, str):
        filename_lower = file_bytes_or_path.lower()
        if is_pdf is None:
            is_pdf = filename_lower.endswith(".pdf")
        with open(file_bytes_or_path, "rb") as f:
            file_bytes = f.read()
    else:
        file_bytes = file_bytes_or_path

    if is_pdf:
        if fitz is None:
            raise RuntimeError("PyMuPDF (pymupdf) is required for PDF document loading.")
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        num_pages = len(doc)
        metadata["page_count"] = num_pages
        metadata["original_format"] = "PDF"

        if page_num < 0 or page_num >= num_pages:
            page_num = 0

        page = doc[page_num]
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, 3))
        doc.close()
        return img_np, num_pages, metadata
    else:
        pil_img = Image.open(io.BytesIO(file_bytes))
        metadata["original_format"] = pil_img.format
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        img_np = np.array(pil_img)
        return img_np, 1, metadata


def compute_image_quality(image_rgb: np.ndarray) -> dict:
    """
    Computes rigorous image quality metrics:
    - Blur score using variance of Laplacian.
    - Exposure and contrast distribution.
    - Highlight and shadow clipping ratios.
    - Resolution and aspect ratio.
    - High-frequency noise level.
    - Calibrated quality score (0 - 100) and warning messages.
    """
    height, width = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Blur score (Laplacian variance)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_variance = float(laplacian.var())

    # 2. Exposure & Contrast
    mean_brightness = float(np.mean(gray))
    std_brightness = float(np.std(gray))

    # Clipping
    shadow_clipping = float(np.mean(gray < 10))
    highlight_clipping = float(np.mean(gray > 245))

    # 3. High-frequency noise estimate via median absolute deviation of Laplacian
    noise_estimate = float(np.median(np.abs(laplacian)))

    # Quality score calibration
    # Blur factor (0 to 40 pts)
    blur_factor = min(40.0, (blur_variance / 300.0) * 40.0)

    # Contrast factor (0 to 30 pts)
    contrast_factor = min(30.0, (std_brightness / 60.0) * 30.0)

    # Exposure factor (0 to 20 pts)
    # Ideal mean around 120-180 for document on paper
    exposure_dev = abs(mean_brightness - 150.0) / 150.0
    exposure_factor = max(0.0, 20.0 * (1.0 - exposure_dev))

    # Resolution factor (0 to 10 pts)
    megapixels = (width * height) / 1_000_000.0
    res_factor = min(10.0, (megapixels / 2.0) * 10.0)

    quality_score = round(blur_factor + contrast_factor + exposure_factor + res_factor, 1)
    quality_score = max(0.0, min(100.0, quality_score))

    warnings = []
    if blur_variance < 80.0:
        warnings.append(f"Image exhibits severe blur (Laplacian variance: {blur_variance:.1f} < 80). OCR accuracy and high-frequency forensic reliability may be compromised.")
    elif blur_variance < 150.0:
        warnings.append(f"Moderate blur detected ({blur_variance:.1f}). Fine micro-features may appear smoothed.")

    if mean_brightness < 60.0:
        warnings.append(f"Image is under-exposed / dark (mean luminance: {mean_brightness:.1f}). Text contrast is reduced.")
    elif mean_brightness > 220.0:
        warnings.append(f"Image is over-exposed / washed out (mean luminance: {mean_brightness:.1f}). Bleached regions may obscure ink boundaries.")

    if shadow_clipping > 0.15:
        warnings.append(f"High shadow clipping ({shadow_clipping*100:.1f}% pixels clipped to black).")
    if highlight_clipping > 0.35:
        warnings.append(f"High highlight clipping ({highlight_clipping*100:.1f}% pixels clipped to pure white).")

    if megapixels < 0.4:
        warnings.append(f"Low resolution ({width}x{height}, {megapixels:.2f} MP). Recommend at least 150-300 DPI for reliable forensic analysis.")

    status = "EXCELLENT" if quality_score >= 80 else ("GOOD" if quality_score >= 60 else ("FAIR" if quality_score >= 40 else "POOR"))

    return {
        "quality_score": quality_score,
        "status": status,
        "width": width,
        "height": height,
        "megapixels": round(megapixels, 2),
        "blur_variance": round(blur_variance, 1),
        "mean_brightness": round(mean_brightness, 1),
        "std_brightness": round(std_brightness, 1),
        "shadow_clipping_pct": round(shadow_clipping * 100, 2),
        "highlight_clipping_pct": round(highlight_clipping * 100, 2),
        "noise_estimate": round(noise_estimate, 2),
        "warnings": warnings
    }


def deskew_image(image_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Detects skew angle in document image using thresholding and minAreaRect on text pixels.
    Rotates image to restore horizontal orientation if angle is within [-45, 45] degrees.
    Returns: (deskewed_image_rgb, detected_angle)
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Invert binary threshold to identify text
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    # Find non-zero coordinates
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 100:
        return image_rgb, 0.0

    angle = cv2.minAreaRect(coords)[-1]

    # OpenCV minAreaRect returns angle in range [-90, 0)
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # If angle is negligible (< 0.5 degrees) or extreme (> 45 deg), do not rotate
    if abs(angle) < 0.5 or abs(angle) > 45.0:
        return image_rgb, 0.0

    (h, w) = image_rgb.shape[:2]
    center = (w // 2, h // 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image_rgb, m, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )
    return rotated, round(angle, 2)


def normalize_document(image_rgb: np.ndarray, do_deskew: bool = True, do_denoise: bool = False, do_illumination: bool = False) -> dict:
    """
    Applies standard document normalization pipeline:
    - Deskewing.
    - Illumination correction (morphological division for uneven lighting).
    - Denoising (Bilateral filter).
    - Grayscale and adaptive thresholding (Otsu & Sauvola-like adaptive).
    Returns dictionary with transformed representations.
    """
    processed = image_rgb.copy()
    deskew_angle = 0.0

    if do_deskew:
        processed, deskew_angle = deskew_image(processed)

    if do_denoise:
        processed = cv2.bilateralFilter(processed, d=7, sigmaColor=50, sigmaSpace=50)

    gray = cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY)

    if do_illumination:
        # Background estimation via morphological closing
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        bg = cv2.GaussianBlur(bg, (21, 21), 0)
        # Division normalization
        division = cv2.divide(gray, bg, scale=255)
        gray = division

    # Otsu thresholding
    _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Adaptive thresholding
    binary_adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
    )

    return {
        "normalized_rgb": processed,
        "gray": gray,
        "binary_otsu": binary_otsu,
        "binary_adaptive": binary_adaptive,
        "deskew_angle": deskew_angle,
        "shape": processed.shape
    }
