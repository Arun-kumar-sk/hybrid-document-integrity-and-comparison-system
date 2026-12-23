"""
Document Alignment Module
Performs SIFT/ORB feature matching, RANSAC homography estimation,
geometric warping, and alignment quality verification.
Handles alignment failure gracefully without producing invalid difference maps.
"""

import numpy as np
import cv2


def align_documents(reference_img_rgb: np.ndarray, submitted_img_rgb: np.ndarray) -> dict:
    """
    Aligns the submitted document to the coordinate space of the reference document.
    
    Steps:
    1. Grayscale conversion.
    2. SIFT (or ORB) keypoint detection and descriptor computation.
    3. FLANN or BFMatcher with Lowe's ratio test.
    4. RANSAC Homography estimation.
    5. Matrix validity checks (non-degenerate, positive determinant).
    6. Perspective warp to reference dimensions.
    7. Post-warp alignment quality scoring (Normalized Cross Correlation / SSIM).
    
    Returns:
        dict with status ('SUCCESS' | 'FAILED'), aligned_image, homography,
        inlier_ratio, quality_score, visualization, and reason.
    """
    ref_h, ref_w = reference_img_rgb.shape[:2]
    sub_h, sub_w = submitted_img_rgb.shape[:2]

    ref_gray = cv2.cvtColor(reference_img_rgb, cv2.COLOR_RGB2GRAY)
    sub_gray = cv2.cvtColor(submitted_img_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Feature Detector (SIFT preferred for affine/scale invariance, ORB fallback)
    try:
        detector = cv2.SIFT_create(nfeatures=2500)
        norm_type = cv2.NORM_L2
    except Exception:
        detector = cv2.ORB_create(nfeatures=2500)
        norm_type = cv2.NORM_HAMMING

    kp_ref, des_ref = detector.detectAndCompute(ref_gray, None)
    kp_sub, des_sub = detector.detectAndCompute(sub_gray, None)

    if des_ref is None or des_sub is None or len(kp_ref) < 8 or len(kp_sub) < 8:
        return {
            "status": "FAILED",
            "aligned_image": None,
            "alignment_quality_score": 0.0,
            "inlier_ratio": 0.0,
            "inlier_count": 0,
            "total_matches": 0,
            "matches_visualization": None,
            "reason": "Insufficient detectable keypoints in one or both documents (scans may be too blurry, blank, or low-contrast)."
        }

    # 2. Match descriptors with ratio test
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    raw_matches = matcher.knnMatch(des_sub, des_ref, k=2)

    good_matches = []
    ratio_thresh = 0.75
    for m_pair in raw_matches:
        if len(m_pair) == 2 and m_pair[0].distance < ratio_thresh * m_pair[1].distance:
            good_matches.append(m_pair[0])

    if len(good_matches) < 8:
        return {
            "status": "FAILED",
            "aligned_image": None,
            "alignment_quality_score": 0.0,
            "inlier_ratio": 0.0,
            "inlier_count": 0,
            "total_matches": len(good_matches),
            "matches_visualization": None,
            "reason": f"Only {len(good_matches)} distinctive feature matches found (minimum 8 required). The documents appear structurally dissimilar or non-matching."
        }

    # 3. Extract matching points
    src_pts = np.float32([kp_sub[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 4. RANSAC Homography
    h_matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)

    if h_matrix is None or mask is None:
        return {
            "status": "FAILED",
            "aligned_image": None,
            "alignment_quality_score": 0.0,
            "inlier_ratio": 0.0,
            "inlier_count": 0,
            "total_matches": len(good_matches),
            "matches_visualization": None,
            "reason": "RANSAC failed to compute a stable homography transformation between the documents."
        }

    inliers_count = int(np.sum(mask))
    inlier_ratio = round(inliers_count / max(1, len(good_matches)), 3)

    # 5. Homography Matrix Sanity Checks
    det = np.linalg.det(h_matrix[:2, :2])
    # Determinant must be positive (no mirroring) and reasonable scale
    if det <= 0.05 or det > 25.0:
        return {
            "status": "FAILED",
            "aligned_image": None,
            "alignment_quality_score": 0.0,
            "inlier_ratio": inlier_ratio,
            "inlier_count": inliers_count,
            "total_matches": len(good_matches),
            "matches_visualization": None,
            "reason": f"Computed transformation is geometrically degenerate (determinant: {det:.2f}). Documents may be inverted, upside down, or severely distorted."
        }

    if inliers_count < 6 or inlier_ratio < 0.20:
        return {
            "status": "FAILED",
            "aligned_image": None,
            "alignment_quality_score": 0.0,
            "inlier_ratio": inlier_ratio,
            "inlier_count": inliers_count,
            "total_matches": len(good_matches),
            "matches_visualization": None,
            "reason": f"Poor geometric consensus: only {inliers_count} inliers ({inlier_ratio*100:.1f}% inlier ratio). Alignment rejected to avoid false alteration claims."
        }

    # 6. Warp submitted image
    aligned_sub = cv2.warpPerspective(
        submitted_img_rgb, h_matrix, (ref_w, ref_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    # 7. Post-warp quality verification via Normalized Cross Correlation
    aligned_gray = cv2.cvtColor(aligned_sub, cv2.COLOR_RGB2GRAY)
    # Exclude border regions
    margin_y = int(ref_h * 0.05)
    margin_x = int(ref_w * 0.05)
    crop_ref = ref_gray[margin_y:ref_h-margin_y, margin_x:ref_w-margin_x]
    crop_sub = aligned_gray[margin_y:ref_h-margin_y, margin_x:ref_w-margin_x]

    # Compute correlation
    corr = cv2.matchTemplate(crop_sub, crop_ref, cv2.TM_CCOEFF_NORMED)[0][0]
    corr_score = max(0.0, float(corr))

    alignment_quality_score = round(min(100.0, (inlier_ratio * 40.0) + (corr_score * 60.0)), 1)

    # Generate matches visualization
    matches_mask = mask.ravel().tolist()
    vis_matches = cv2.drawMatches(
        cv2.cvtColor(submitted_img_rgb, cv2.COLOR_RGB2BGR), kp_sub,
        cv2.cvtColor(reference_img_rgb, cv2.COLOR_RGB2BGR), kp_ref,
        good_matches[:50], None,
        matchColor=(0, 255, 0),
        singlePointColor=None,
        matchesMask=matches_mask[:50],
        flags=2
    )
    vis_matches_rgb = cv2.cvtColor(vis_matches, cv2.COLOR_BGR2RGB)

    return {
        "status": "SUCCESS",
        "aligned_image": aligned_sub,
        "homography": h_matrix.tolist(),
        "inlier_count": inliers_count,
        "total_matches": len(good_matches),
        "inlier_ratio": inlier_ratio,
        "alignment_quality_score": alignment_quality_score,
        "correlation": round(corr_score, 3),
        "matches_visualization": vis_matches_rgb,
        "reason": f"Geometric alignment successful. Quality score: {alignment_quality_score}/100 ({inliers_count} verified RANSAC inliers)."
    }
