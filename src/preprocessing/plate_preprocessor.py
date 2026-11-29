"""Image preprocessing module for cropped number plates."""

import cv2
import numpy as np


def preprocess_plate(plate_image: np.ndarray) -> np.ndarray:
    """Prepare a cropped number plate image for OCR.

    Steps:
    1. Upscale small crops for clearer character edges.
    2. Convert to grayscale.
    3. Reduce noise while preserving edges via bilateral filtering.
    4. Enhance contrast using CLAHE and binarize with Otsu's thresholding.
    """
    h, w = plate_image.shape[:2]
    if w < 300:
        scale = 300.0 / max(w, 1)
        plate_image = cv2.resize(
            plate_image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
