"""Flask web application for Automatic Number Plate Recognition (ANPR)."""

from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from src.pipeline import run_anpr_pipeline
from src.storage.record_store import load_records

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "raw" / "images"
OUTPUT_DIR = BASE_DIR / "outputs"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit


def _is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    """Render the ANPR upload form and recent detection history."""
    records = load_records(OUTPUT_DIR / "records")
    return render_template("index.html", result=None, error=None, records=records[:10])


@app.route("/analyze", methods=["POST"])
def analyze():
    """Accept an uploaded vehicle image, run ANPR, and display extracted results."""
    records = load_records(OUTPUT_DIR / "records")
    file = request.files.get("image")

    if file is None or not file.filename:
        return (
            render_template(
                "index.html",
                result=None,
                error="Please select a vehicle image to analyze.",
                records=records[:10],
            ),
            400,
        )

    filename = secure_filename(file.filename)
    if not _is_allowed_file(filename):
        return (
            render_template(
                "index.html",
                result=None,
                error="Unsupported file type. Upload PNG, JPG, JPEG, BMP, or WEBP.",
                records=records[:10],
            ),
            400,
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = UPLOAD_DIR / filename
    file.save(saved_path)

    try:
        result = run_anpr_pipeline(saved_path, OUTPUT_DIR)
    except Exception as exc:
        return (
            render_template(
                "index.html",
                result=None,
                error=f"Analysis failed: {exc}",
                records=records[:10],
            ),
            500,
        )

    records = load_records(OUTPUT_DIR / "records")
    if not result.get("plate_detected"):
        return (
            render_template(
                "index.html",
                result=result,
                error=result.get("error", "No number plate detected."),
                records=records[:10],
            ),
            422,
        )

    return render_template("index.html", result=result, error=None, records=records[:10])


@app.route("/outputs/detections/<path:filename>", methods=["GET"])
def serve_detection(filename: str):
    """Serve generated annotated and preprocessed plate images."""
    return send_from_directory(OUTPUT_DIR / "detections", filename)


@app.route("/api/records", methods=["GET"])
def api_records():
    """Return saved ANPR detection records as JSON."""
    return jsonify(load_records(OUTPUT_DIR / "records"))


@app.route("/api/records/csv", methods=["GET"])
def api_records_csv():
    """Download saved ANPR detection records as CSV."""
    csv_path = OUTPUT_DIR / "records" / "detections.csv"
    if not csv_path.exists():
        return ("timestamp,input_filename,plate_number,confidence,ocr_engine,annotated_image,cropped_plate,preprocessed_plate\n", 200, {"Content-Type": "text/csv; charset=utf-8"})
    return send_from_directory(OUTPUT_DIR / "records", "detections.csv", as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
