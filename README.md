# Automatic Number Plate Recognition (ANPR) — DIP Project

A Digital Image Processing project that automatically detects a vehicle's number plate from an image or video, preprocesses it, recognizes its characters via OCR, and logs the plate number with a timestamp.

## Group Members
| Name | Roll Number |
|---|---|
| Muhammad Burhan | 2312395 |
| Hina | 2312416 |
| Tasmina Usman | 2312409 |

## Pipeline Overview
1. **Input** — Vehicle image or video from a camera or uploaded file (`data/raw/`).
2. **Plate Detection** — Detect and locate the number plate bounding box (`src/detection/`).
3. **Image Preprocessing** — Crop the plate, convert to grayscale, reduce noise, and enhance contrast/edges (`src/preprocessing/`).
4. **Character Recognition** — Extract letters and numbers using OCR (`src/ocr/`).
5. **Output & Record** — Display the annotated result and save the recognized plate with date and time (`src/storage/` → `outputs/`).

## Technologies
- **Python**
- **OpenCV** (`opencv-python`)
- **OCR** (`easyocr` / `pytesseract`)
- **YOLO** (`ultralytics`, if required for plate detection)

## Directory Structure
```text
05_Project/
├── README.md
├── requirements.txt
├── docs/               # Project proposal, methodology, results, limitations
├── data/
│   ├── raw/
│   │   ├── images/     # Raw vehicle images
│   │   └── videos/     # Raw vehicle videos
│   └── samples/        # Curated test samples for demo
├── models/             # Pretrained or custom detection weights (e.g., YOLO)
├── src/
│   ├── main.py         # End-to-end ANPR pipeline entry point
│   ├── detection/      # Plate localization (OpenCV / YOLO)
│   ├── preprocessing/  # Cropping, grayscale, denoising, thresholding
│   ├── ocr/            # Character recognition
│   └── storage/        # Timestamped detection records (CSV/JSON)
├── outputs/
│   ├── detections/     # Annotated images/videos with bounding boxes
│   └── records/        # Saved plate numbers with date and time
└── tests/              # Unit and integration tests
```

## Setup
```bash
cd 05_Project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Flask Web App
```bash
cd 05_Project
python app.py
```
Then open `http://127.0.0.1:5000` in your browser, upload a vehicle image, and view the annotated plate detection, preprocessed crop, extracted plate number, and timestamped detection history.

### CLI Usage
```bash
python src/main.py --input data/samples/car.jpg
```

## Deliverables
1. Working ANPR software prototype (mandatory number plate detection + step-by-step DIP visualization)
2. Number plate detection with bounding box visualization & Sobel vertical-edge fallback
3. Recognized plate number via OCR
4. Timestamped detection records (CSV & JSON)
5. Project documentation (`docs/`)
6. Final live demonstration

## Git Branches
- `mid-exam` — **Part 1 (70%):** Mandatory number plate detection gate, step-by-step DIP pipeline visualization (`Notes-DIP` Lectures 01–08), and Flask web UI.
- `final-project` — **Part 2 (100%):** Sobel vertical-edge fallback detector, locally adaptive thresholding, CSV export endpoint, curated test samples (`data/samples/`), and `pytest` suite (`tests/`).
