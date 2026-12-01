"""Number plate detection module using OpenCV contour analysis."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.dip_types import DIPStep


@dataclass
class DetectionResult:
    """Bounding box, annotated image, plate crop, and intermediate DIP steps."""

    bbox: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    annotated_image: np.ndarray
    plate_crop: Optional[np.ndarray]
    steps: List[DIPStep] = field(default_factory=list)


def _count_character_components(gray_roi: np.ndarray) -> int:
    """Count character-like connected components inside a candidate plate ROI."""
    h, w = gray_roi.shape[:2]
    if h < 12 or w < 40:
        return 0

    _, binary_inv = cv2.threshold(
        gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)

    char_count = 0
    for idx in range(1, num_labels):
        cw = stats[idx, cv2.CC_STAT_WIDTH]
        ch = stats[idx, cv2.CC_STAT_HEIGHT]
        carea = stats[idx, cv2.CC_STAT_AREA]
        if carea < 12:
            continue
        if (0.22 * h <= ch <= h) and (0.015 * w <= cw <= 0.28 * w):
            char_count += 1
    return char_count


def _score_plate_candidates(
    contours: List[np.ndarray],
    img_area: int,
    filtered_gray: np.ndarray,
    sobel_x: np.ndarray,
    contour_vis: np.ndarray,
    min_rectangularity: float = 0.40,
) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Score candidate rectangular contours by character components, edge density, and contrast."""
    best_bbox: Optional[Tuple[int, int, int, int]] = None
    best_score = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * 0.0012 or area > img_area * 0.20:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        if w < 50 or h < 12:
            continue

        aspect_ratio = w / float(h)
        if not (1.6 <= aspect_ratio <= 6.5):
            continue

        rect_area = w * h
        rectangularity = area / float(rect_area) if rect_area > 0 else 0.0
        if rectangularity < min_rectangularity:
            continue

        sobel_roi = sobel_x[y : y + h, x : x + w]
        gray_roi = filtered_gray[y : y + h, x : x + w]
        edge_density = float(np.mean(sobel_roi > 45))
        contrast = float(np.std(gray_roi))
        if edge_density < 0.04 or contrast < 18.0:
            continue

        char_count = _count_character_components(gray_roi)
        if char_count < 3:
            continue

        cv2.rectangle(contour_vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
        char_factor = min(char_count, 10) / 10.0
        size_factor = (rect_area / float(img_area)) ** 0.35
        aspect_fit = 1.0 / (1.0 + abs(aspect_ratio - 3.6) * 0.30)
        brightness_bonus = 1.25 if float(np.mean(gray_roi)) > 95.0 else 0.85
        vertex_bonus = 1.15 if len(approx) == 4 else 1.0

        score = (
            char_factor
            * edge_density
            * contrast
            * rectangularity
            * aspect_fit
            * size_factor
            * brightness_bonus
            * vertex_bonus
        )
        if score > best_score:
            best_score = score
            best_bbox = (x, y, w, h)

    return best_bbox, best_score


def detect_plate(image: np.ndarray) -> DetectionResult:
    """Locate the most likely license plate region in a vehicle image.

    Combines Canny contour analysis, Morphological Black-Hat (dark text on bright
    plate), and Sobel vertical-edge region detection, then ranks candidates using
    connected-component character count, edge density, and contrast.
    """
    annotated = image.copy()
    img_h, img_w = image.shape[:2]
    img_area = img_h * img_w

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, d=11, sigmaColor=17, sigmaSpace=17)
    edges = cv2.Canny(filtered, threshold1=30, threshold2=200)
    sobel_x = cv2.convertScaleAbs(cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3))

    # Pass 1: Canny edges + morphological closing.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    canny_contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    canny_contours = sorted(canny_contours, key=cv2.contourArea, reverse=True)[:40]

    # Pass 2: Morphological Black-Hat (highlights dark characters on bright plates).
    blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    blackhat = cv2.morphologyEx(filtered, cv2.MORPH_BLACKHAT, blackhat_kernel)
    _, bh_thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bh_closed = cv2.morphologyEx(
        bh_thresh,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (23, 5)),
    )
    bh_closed = cv2.morphologyEx(
        bh_closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    bh_contours, _ = cv2.findContours(bh_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bh_contours = sorted(bh_contours, key=cv2.contourArea, reverse=True)[:30]

    contour_vis = image.copy()
    cv2.drawContours(contour_vis, canny_contours, -1, (255, 165, 0), 2)

    best_bbox, best_score = _score_plate_candidates(
        canny_contours, img_area, filtered, sobel_x, contour_vis
    )
    bh_bbox, bh_score = _score_plate_candidates(
        bh_contours, img_area, filtered, sobel_x, contour_vis
    )
    if bh_bbox is not None and bh_score > best_score:
        best_bbox = bh_bbox

    steps = [
        DIPStep(
            key="01_grayscale",
            title="1. Grayscale Image",
            lecture="Lecture 01-02",
            description="We changed the color photo into black and white (grayscale) so it is easier to process.",
            image=gray,
        ),
        DIPStep(
            key="02_bilateral_smooth",
            title="2. Noise Removal (Smoothing)",
            lecture="Lecture 05",
            description="We smoothed out tiny dots and background noise while keeping the plate borders clear.",
            image=filtered,
        ),
        DIPStep(
            key="03_canny_edges",
            title="3. Edge Detection",
            lecture="Lecture 08",
            description="We found the sharp lines and edges in the image to spot shapes like the number plate.",
            image=edges,
        ),
        DIPStep(
            key="04_morph_close",
            title="4. Joining Broken Edges",
            lecture="Lecture 07",
            description="We filled small gaps in the edge lines so the number plate forms a complete rectangle.",
            image=closed,
        ),
        DIPStep(
            key="05_candidate_contours",
            title="5. Finding the Number Plate Box",
            lecture="Lecture 07",
            description="We checked the rectangular boxes and picked the one that looks like a number plate with letters inside.",
            image=contour_vis,
        ),
    ]

    if best_bbox is None:
        return DetectionResult(
            bbox=None,
            annotated_image=annotated,
            plate_crop=None,
            steps=steps,
        )

    x, y, w, h = best_bbox
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 100), 3)
    plate_crop = image[y : y + h, x : x + w].copy()
    return DetectionResult(
        bbox=best_bbox,
        annotated_image=annotated,
        plate_crop=plate_crop,
        steps=steps,
    )
