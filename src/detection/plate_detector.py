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


def _find_best_plate_bbox(
    contours: List[np.ndarray],
    img_area: int,
    contour_vis: np.ndarray,
    min_rectangularity: float = 0.45,
) -> Optional[Tuple[int, int, int, int]]:
    """Score candidate rectangular contours and return the best bounding box."""
    best_bbox: Optional[Tuple[int, int, int, int]] = None
    best_score = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * 0.002 or area > img_area * 0.35:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue

        aspect_ratio = w / float(h)
        # Typical license plate aspect ratios range roughly from 1.8 to 6.5.
        if not (1.8 <= aspect_ratio <= 6.5):
            continue

        rect_area = w * h
        rectangularity = area / float(rect_area) if rect_area > 0 else 0.0
        if rectangularity < min_rectangularity:
            continue

        cv2.rectangle(contour_vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
        vertex_bonus = 1.25 if len(approx) == 4 else 1.0
        score = area * rectangularity * vertex_bonus
        if score > best_score:
            best_score = score
            best_bbox = (x, y, w, h)

    return best_bbox


def _sobel_vertical_fallback(
    filtered_gray: np.ndarray,
    img_area: int,
    contour_vis: np.ndarray,
) -> Tuple[Optional[Tuple[int, int, int, int]], np.ndarray]:
    """Fallback detector using Sobel vertical edges and horizontal morphological closing."""
    sobel_x = cv2.Sobel(filtered_gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_abs = cv2.convertScaleAbs(sobel_x)
    _, thresh = cv2.threshold(sobel_abs, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, horiz_kernel)
    cleaned = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]
    best_bbox = _find_best_plate_bbox(
        contours,
        img_area,
        contour_vis,
        min_rectangularity=0.40,
    )
    return best_bbox, cleaned


def detect_plate(image: np.ndarray) -> DetectionResult:
    """Locate the most likely license plate region in a vehicle image.

    Uses grayscale conversion, bilateral noise reduction, Canny edge detection,
    morphological closing, and rectangular contour filtering. Falls back to
    Sobel vertical-edge region detection if Canny finds no valid plate.
    """
    annotated = image.copy()
    img_h, img_w = image.shape[:2]
    img_area = img_h * img_w

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, d=11, sigmaColor=17, sigmaSpace=17)
    edges = cv2.Canny(filtered, threshold1=30, threshold2=200)

    # Close small gaps in plate borders so rectangular contours connect cleanly.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    contour_vis = image.copy()
    cv2.drawContours(contour_vis, contours, -1, (255, 165, 0), 2)

    best_bbox = _find_best_plate_bbox(contours, img_area, contour_vis)
    sobel_mask: Optional[np.ndarray] = None
    if best_bbox is None:
        best_bbox, sobel_mask = _sobel_vertical_fallback(filtered, img_area, contour_vis)

    steps = [
        DIPStep(
            key="01_grayscale",
            title="1. Grayscale Conversion",
            lecture="Lecture 01-02",
            description="Convert BGR vehicle image to single-channel intensity.",
            image=gray,
        ),
        DIPStep(
            key="02_bilateral_smooth",
            title="2. Spatial Smoothing (Bilateral)",
            lecture="Lecture 05",
            description="Reduce background noise while preserving plate edges.",
            image=filtered,
        ),
        DIPStep(
            key="03_canny_edges",
            title="3. Edge Detection (Canny)",
            lecture="Lecture 08",
            description="Extract intensity gradients and boundary edges.",
            image=edges,
        ),
        DIPStep(
            key="04_morph_close",
            title="4. Morphological Closing",
            lecture="Lecture 07",
            description="Bridge small gaps in plate borders to form closed regions.",
            image=closed,
        ),
        DIPStep(
            key="05_candidate_contours",
            title="5. Contour Segmentation",
            lecture="Lecture 07",
            description="Filter rectangular contours by area and aspect ratio.",
            image=contour_vis,
        ),
    ]

    if sobel_mask is not None:
        steps.append(
            DIPStep(
                key="05b_sobel_fallback",
                title="5b. Sobel Vertical-Edge Fallback",
                lecture="Lecture 08 + 07",
                description="Horizontal morphological closure of Sobel vertical edges for low-contrast plates.",
                image=sobel_mask,
            )
        )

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
