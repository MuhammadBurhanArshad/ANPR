"""End-to-end 5-stage ANPR pipeline with mandatory plate detection and DIP step capture."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import cv2

from src.detection.plate_detector import detect_plate
from src.dip_types import DIPStep
from src.ocr.plate_reader import read_plate_text
from src.preprocessing.plate_preprocessor import preprocess_plate_with_steps
from src.storage.record_store import DetectionRecord, save_record


def _save_dip_steps(steps: List[DIPStep], detections_dir: Path, prefix: str) -> List[Dict[str, str]]:
    """Persist intermediate DIP step images and return UI-ready metadata."""
    saved: List[Dict[str, str]] = []
    for step in steps:
        filename = f"{prefix}_{step.key}.jpg"
        cv2.imwrite(str(detections_dir / filename), step.image)
        saved.append(
            {
                "key": step.key,
                "title": step.title,
                "lecture": step.lecture,
                "description": step.description,
                "filename": filename,
            }
        )
    return saved


def run_anpr_pipeline(image_path: Path, output_dir: Path) -> Dict[str, Any]:
    """Run Input -> Mandatory Plate Detection -> Preprocessing -> OCR -> Output."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")

    detections_dir = output_dir / "detections"
    records_dir = output_dir / "records"
    detections_dir.mkdir(parents=True, exist_ok=True)

    timestamp_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = image_path.stem
    prefix = f"{stamp}_{stem}"

    detection = detect_plate(image)

    # Mandatory plate detection gate: never fall back to the full vehicle image.
    if detection.bbox is None or detection.plate_crop is None:
        saved_steps = _save_dip_steps(detection.steps, detections_dir, prefix)
        return {
            "timestamp": timestamp_iso,
            "input_filename": image_path.name,
            "plate_detected": False,
            "plate_number": None,
            "confidence": 0.0,
            "ocr_engine": None,
            "bbox": None,
            "annotated_image": None,
            "cropped_plate": None,
            "preprocessed_plate": None,
            "dip_steps": saved_steps,
            "error": "No number plate detected. Please upload a clearer vehicle image with a visible license plate.",
        }

    preprocessed, prep_steps = preprocess_plate_with_steps(detection.plate_crop)
    all_steps = detection.steps + prep_steps
    saved_steps = _save_dip_steps(all_steps, detections_dir, prefix)

    ocr_result = read_plate_text(preprocessed)

    # Overlay recognized plate text on the annotated output image.
    annotated = detection.annotated_image
    x, y, _, _ = detection.bbox
    label = f"{ocr_result.text} ({ocr_result.confidence:.0%})"
    cv2.putText(
        annotated,
        label,
        (x, max(y - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 220, 100),
        2,
        cv2.LINE_AA,
    )

    annotated_name = f"{prefix}_annotated.jpg"
    crop_name = f"{prefix}_crop.jpg"
    prep_name = f"{prefix}_preprocessed.jpg"

    cv2.imwrite(str(detections_dir / annotated_name), annotated)
    cv2.imwrite(str(detections_dir / crop_name), detection.plate_crop)
    cv2.imwrite(str(detections_dir / prep_name), preprocessed)

    record = DetectionRecord(
        timestamp=timestamp_iso,
        input_filename=image_path.name,
        plate_number=ocr_result.text,
        confidence=ocr_result.confidence,
        ocr_engine=ocr_result.engine,
        annotated_image=annotated_name,
        cropped_plate=crop_name,
        preprocessed_plate=prep_name,
    )
    save_record(record, records_dir)

    return {
        "timestamp": timestamp_iso,
        "input_filename": image_path.name,
        "plate_detected": True,
        "plate_number": ocr_result.text,
        "confidence": ocr_result.confidence,
        "ocr_engine": ocr_result.engine,
        "bbox": detection.bbox,
        "annotated_image": annotated_name,
        "cropped_plate": crop_name,
        "preprocessed_plate": prep_name,
        "dip_steps": saved_steps,
        "error": None,
    }
