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
            title="6. Zoomed-In Plate (Grayscale)",
            lecture="Lecture 02",
            description="We cut out only the number plate, zoomed in if it was small, and kept it in grayscale.",
            image=gray,
        ),
        DIPStep(
            key="07_plate_denoised",
            title="7. Cleaning Plate Noise",
            lecture="Lecture 05",
            description="We removed small grain and dirt marks on the plate without blurring the letters.",
            image=denoised,
        ),
        DIPStep(
            key="08_plate_clahe",
            title="8. Improving Brightness & Contrast",
            lecture="Lecture 03",
            description="We balanced the light and dark areas so faded or shadowy letters stand out clearly.",
            image=enhanced,
        ),
        DIPStep(
            key="09_plate_sharpened",
            title="9. Sharpening the Letters",
            lecture="Lecture 06",
            description="We made the edges of each letter and number sharper so they are easy to read.",
            image=sharpened,
        ),
        DIPStep(
            key="10_plate_otsu",
            title="10. Black & White Conversion (Thresholding)",
            lecture="Lecture 07",
            description="We turned the plate into pure black and white so the text separates cleanly from the background.",
            image=binary,
        ),
        DIPStep(
            key="11_plate_adaptive",
            title="11. Local Black & White (For Shadows)",
            lecture="Lecture 07",
            description="We also converted small areas separately so shadows or bright glare do not hide any letters.",
            image=adaptive,
        ),
    ]
    return binary, steps


def preprocess_plate(plate_image: np.ndarray) -> np.ndarray:
    """Return only the final binarized plate image for OCR."""
    binary, _ = preprocess_plate_with_steps(plate_image)
    return binary
