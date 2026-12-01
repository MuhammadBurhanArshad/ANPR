"""Flask web application for Automatic Number Plate Recognition (ANPR)."""

from pathlib import Path

from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from src.pipeline import run_anpr_pipeline

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "raw" / "images"
OUTPUT_DIR = BASE_DIR / "outputs"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit


def _is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _clear_uploads() -> None:
    """Remove any leftover uploaded images to save server disk space."""
    if not UPLOAD_DIR.exists():
        return
    for item in UPLOAD_DIR.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink(missing_ok=True)


@app.route("/", methods=["GET"])
def index():
    """Render the ANPR upload form."""
    return render_template("index.html", result=None, error=None)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Accept an uploaded vehicle image, run ANPR, and display extracted results."""
    file = request.files.get("image")

    if file is None or not file.filename:
        return (
            render_template(
                "index.html",
                result=None,
                error="Please select a vehicle image to analyze.",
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
            ),
            400,
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _clear_uploads()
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
            ),
            500,
        )
    finally:
        saved_path.unlink(missing_ok=True)

    if not result.get("plate_detected"):
        return (
            render_template(
                "index.html",
                result=result,
                error=result.get("error", "No number plate detected."),
            ),
            422,
        )

    return render_template("index.html", result=result, error=None)


@app.route("/outputs/detections/<path:filename>", methods=["GET"])
def serve_detection(filename: str):
    """Serve generated annotated and preprocessed plate images."""
    return send_from_directory(OUTPUT_DIR / "detections", filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
