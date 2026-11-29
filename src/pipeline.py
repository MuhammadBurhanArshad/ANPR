"""End-to-end 5-stage ANPR pipeline."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import cv2

from src.detection.plate_detector import detect_plate
from src.ocr.plate_reader import read_plate_text
from src.preprocessing.plate_preprocessor import preprocess_plate
from src.storage.record_store import DetectionRecord, save_record


def run_anpr_pipeline(image_path: Path, output_dir: Path) -> Dict[str, Any]:
    """Run Input -> Detection -> Preprocessing -> OCR -> Output on a vehicle image."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")

    detections_dir = output_dir / "detections"
    records_dir = output_dir / "records"
    detections_dir.mkdir(parents=True, exist_ok=True)

    timestamp_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = image_path.stem

    detection = detect_plate(image)
    plate_region = detection.plate_crop if detection.plate_crop is not None else image
    preprocessed = preprocess_plate(plate_region)
    ocr_result = read_plate_text(preprocessed)

    # Overlay recognized plate text on the annotated output image.
    annotated = detection.annotated_image
    if detection.bbox is not None:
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

    annotated_name = f"{stamp}_{stem}_annotated.jpg"
    crop_name = f"{stamp}_{stem}_crop.jpg"
    prep_name = f"{stamp}_{stem}_preprocessed.jpg"

    cv2.imwrite(str(detections_dir / annotated_name), annotated)
    cv2.imwrite(str(detections_dir / crop_name), plate_region)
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
        "plate_number": ocr_result.text,
        "confidence": ocr_result.confidence,
        "ocr_engine": ocr_result.engine,
        "plate_detected": detection.bbox is not None,
        "bbox": detection.bbox,
        "annotated_image": annotated_name,
        "cropped_plate": crop_name,
        "preprocessed_plate": prep_name,
    }
