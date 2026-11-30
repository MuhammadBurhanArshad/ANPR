"""Image preprocessing module for cropped number plates."""

from typing import List, Tuple

import cv2
import numpy as np

from src.dip_types import DIPStep


def preprocess_plate_with_steps(plate_image: np.ndarray) -> Tuple[np.ndarray, List[DIPStep]]:
    """Prepare a cropped number plate image for OCR and return intermediate DIP steps.

    Steps:
    1. Upscale small crops and convert to grayscale.
    2. Reduce noise while preserving edges via bilateral filtering.
    3. Enhance local contrast using CLAHE (Adaptive Histogram Equalization).
    4. Sharpen character strokes with unsharp masking.
    5. Binarize with Otsu's global thresholding.
    """
    h, w = plate_image.shape[:2]
    if w < 300:
        scale = 300.0 / max(w, 1)
        plate_image = cv2.resize(
            plate_image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    gray = (
        cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        if plate_image.ndim == 3
        else plate_image.copy()
    )
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Unsharp masking (Lecture 06) to crisp character edges before binarization.
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

    _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=4,
    )

    steps = [
        DIPStep(
            key="06_plate_grayscale",
            title="6. Cropped Plate (Grayscale)",
            lecture="Lecture 02",
            description="Upscale cropped number plate and convert to grayscale.",
            image=gray,
        ),
        DIPStep(
            key="07_plate_denoised",
            title="7. Plate Smoothing (Bilateral)",
            lecture="Lecture 05",
            description="Suppress surface noise while keeping character edges sharp.",
            image=denoised,
        ),
        DIPStep(
            key="08_plate_clahe",
            title="8. Contrast Enhancement (CLAHE)",
            lecture="Lecture 03",
            description="Adaptive histogram equalization for uneven lighting.",
            image=enhanced,
        ),
        DIPStep(
            key="09_plate_sharpened",
            title="9. Spatial Sharpening (Unsharp Mask)",
            lecture="Lecture 06",
            description="Boost high-frequency character strokes for cleaner thresholding.",
            image=sharpened,
        ),
        DIPStep(
            key="10_plate_otsu",
            title="10. Otsu Global Thresholding",
            lecture="Lecture 07",
            description="Automatic binarization separating characters from plate background.",
            image=binary,
        ),
        DIPStep(
            key="11_plate_adaptive",
            title="11. Locally Adaptive Thresholding",
            lecture="Lecture 07",
            description="Gaussian local thresholding for uneven shadows or glare.",
            image=adaptive,
        ),
    ]
    return binary, steps


def preprocess_plate(plate_image: np.ndarray) -> np.ndarray:
    """Return only the final binarized plate image for OCR."""
    binary, _ = preprocess_plate_with_steps(plate_image)
    return binary
