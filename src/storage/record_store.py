"""Detection record storage module (CSV and JSON)."""

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List


@dataclass
class DetectionRecord:
    """Single ANPR detection entry with timestamp."""

    timestamp: str
    input_filename: str
    plate_number: str
    confidence: float
    ocr_engine: str
    annotated_image: str
    cropped_plate: str
    preprocessed_plate: str


CSV_FIELDS = [
    "timestamp",
    "input_filename",
    "plate_number",
    "confidence",
    "ocr_engine",
    "annotated_image",
    "cropped_plate",
    "preprocessed_plate",
]


def save_record(record: DetectionRecord, records_dir: Path) -> None:
    """Append a detection record to both CSV and JSON files in records_dir."""
    records_dir.mkdir(parents=True, exist_ok=True)
    csv_path = records_dir / "detections.csv"
    json_path = records_dir / "detections.json"

    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(asdict(record))

    existing = load_records(records_dir)
    existing.insert(0, asdict(record))
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def load_records(records_dir: Path) -> List[dict]:
    """Load saved detection records (newest first) from JSON."""
    json_path = records_dir / "detections.json"
    if not json_path.exists():
        return []
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []
