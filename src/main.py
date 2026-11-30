"""CLI entry point for the Automatic Number Plate Recognition (ANPR) pipeline."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_anpr_pipeline


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the ANPR pipeline."""
    parser = argparse.ArgumentParser(description="Automatic Number Plate Recognition (ANPR)")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to an input vehicle image file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory to store annotated detections and timestamped records.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the 5-stage ANPR pipeline (Input -> Detection -> Preprocessing -> OCR -> Output)."""
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    result = run_anpr_pipeline(args.input, args.output_dir)
    if not result["plate_detected"]:
        print(f"[ANPR] {result['error']}")
        print(f"[ANPR] DIP Steps    : {len(result['dip_steps'])} saved in {args.output_dir / 'detections'}")
        return

    print(f"[ANPR] Plate Number : {result['plate_number']}")
    print(f"[ANPR] Confidence   : {result['confidence']:.2%}")
    print(f"[ANPR] Engine       : {result['ocr_engine']}")
    print(f"[ANPR] Annotated    : {args.output_dir / 'detections' / result['annotated_image']}")
    print(f"[ANPR] DIP Steps    : {len(result['dip_steps'])} stages saved")


if __name__ == "__main__":
    main()
