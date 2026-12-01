"""Unit and integration tests for the DIP ANPR pipeline and Flask web app."""

from pathlib import Path
import io

import cv2
import numpy as np

from app import app as flask_app
from src.detection.plate_detector import detect_plate
from src.pipeline import run_anpr_pipeline
from src.preprocessing.plate_preprocessor import preprocess_plate_with_steps

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_detect_plate_positive_sample():
    image = cv2.imread(str(SAMPLES_DIR / "sample_car_plate.jpg"))
    assert image is not None
    result = detect_plate(image)
    assert result.bbox is not None
    assert result.plate_crop is not None
    assert len(result.steps) >= 5


def test_detect_plate_low_contrast_sobel_fallback():
    image = cv2.imread(str(SAMPLES_DIR / "sample_low_contrast_plate.jpg"))
    assert image is not None
    result = detect_plate(image)
    assert result.bbox is not None
    assert result.plate_crop is not None


def test_detect_plate_rejects_no_plate_image():
    image = cv2.imread(str(SAMPLES_DIR / "sample_no_plate.jpg"))
    assert image is not None
    result = detect_plate(image)
    assert result.bbox is None
    assert result.plate_crop is None
    assert len(result.steps) >= 5


def test_preprocess_plate_returns_all_dip_steps():
    plate = np.full((60, 220, 3), 235, dtype=np.uint8)
    cv2.putText(plate, "KHI-99", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 2)
    binary, steps = preprocess_plate_with_steps(plate)
    assert binary.ndim == 2
    assert len(steps) == 6
    keys = [s.key for s in steps]
    assert "08_plate_clahe" in keys
    assert "09_plate_sharpened" in keys
    assert "10_plate_otsu" in keys
    assert "11_plate_adaptive" in keys


def test_pipeline_mandatory_gate_and_outputs(tmp_path: Path):
    neg_res = run_anpr_pipeline(SAMPLES_DIR / "sample_no_plate.jpg", tmp_path / "neg_out")
    assert neg_res["plate_detected"] is False
    assert neg_res["error"] is not None
    assert len(neg_res["dip_steps"]) >= 5

    pos_res = run_anpr_pipeline(SAMPLES_DIR / "sample_car_plate.jpg", tmp_path / "pos_out")
    assert pos_res["plate_detected"] is True
    assert pos_res["cropped_plate"] is not None
    assert len(pos_res["dip_steps"]) >= 11
    for step in pos_res["dip_steps"]:
        assert (tmp_path / "pos_out" / "detections" / step["filename"]).exists()


def test_flask_routes_analyze_and_stateless_cleanup(tmp_path: Path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(app_module, "OUTPUT_DIR", tmp_path / "outputs")

    client = flask_app.test_client()
    assert client.get("/").status_code == 200

    # Negative upload -> HTTP 422 with mandatory plate error
    neg_bytes = (SAMPLES_DIR / "sample_no_plate.jpg").read_bytes()
    resp_neg = client.post(
        "/analyze",
        data={"image": (io.BytesIO(neg_bytes), "sample_no_plate.jpg")},
        content_type="multipart/form-data",
    )
    assert resp_neg.status_code == 422

    # Positive upload -> HTTP 200 with DIP pipeline gallery & old files cleaned
    pos_bytes = (SAMPLES_DIR / "sample_car_plate.jpg").read_bytes()
    resp_pos = client.post(
        "/analyze",
        data={"image": (io.BytesIO(pos_bytes), "sample_car_plate.jpg")},
        content_type="multipart/form-data",
    )
    assert resp_pos.status_code == 200
    assert b"Step-by-Step Digital Image Processing Pipeline" in resp_pos.data
    assert list((tmp_path / "uploads").iterdir()) == []
    det_names = [p.name for p in (tmp_path / "outputs" / "detections").iterdir()]
    assert not any("sample_no_plate" in name for name in det_names)
