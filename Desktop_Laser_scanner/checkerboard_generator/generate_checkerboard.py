import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def build_checkerboard(
    inner_cols: int,
    inner_rows: int,
    square_mm: float,
    dpi: int,
    margin_mm: float,
) -> tuple[np.ndarray, dict]:
    squares_x = inner_cols + 1
    squares_y = inner_rows + 1

    px_per_mm = dpi / 25.4
    square_px = max(1, int(round(square_mm * px_per_mm)))
    margin_px = max(0, int(round(margin_mm * px_per_mm)))

    board_w = squares_x * square_px
    board_h = squares_y * square_px
    canvas_w = board_w + (2 * margin_px)
    canvas_h = board_h + (2 * margin_px)

    image = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)

    y0 = margin_px
    x0 = margin_px
    for row in range(squares_y):
        for col in range(squares_x):
            if (row + col) % 2 == 0:
                y_start = y0 + (row * square_px)
                x_start = x0 + (col * square_px)
                image[y_start : y_start + square_px, x_start : x_start + square_px] = 0

    meta = {
        "inner_corners": {"cols": inner_cols, "rows": inner_rows},
        "square_size_mm": square_mm,
        "dpi_reference": dpi,
        "pixels_per_mm": px_per_mm,
        "square_size_px": square_px,
        "margin_mm": margin_mm,
        "margin_px": margin_px,
        "board_pixels": {"width": board_w, "height": board_h},
        "canvas_pixels": {"width": canvas_w, "height": canvas_h},
        "board_size_mm": {"width": squares_x * square_mm, "height": squares_y * square_mm},
    }
    return image, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate OpenCV calibration checkerboard image.")
    parser.add_argument("--inner-cols", type=int, default=7, help="Number of inner corners (columns).")
    parser.add_argument("--inner-rows", type=int, default=5, help="Number of inner corners (rows).")
    parser.add_argument("--square-mm", type=float, default=28.0, help="Square size in millimeters.")
    parser.add_argument("--dpi", type=int, default=300, help="Reference print DPI.")
    parser.add_argument("--margin-mm", type=float, default=8.0, help="White margin around board.")
    parser.add_argument(
        "--output",
        type=str,
        default="assets/calibration/checkerboard_7x5_inner_28mm.png",
        help="Output image path.",
    )
    args = parser.parse_args()

    image, meta = build_checkerboard(
        inner_cols=args.inner_cols,
        inner_rows=args.inner_rows,
        square_mm=args.square_mm,
        dpi=args.dpi,
        margin_mm=args.margin_mm,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), image)
    if not ok:
        raise RuntimeError(f"Failed to write checkerboard to {output_path}")

    meta_path = output_path.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    print(f"Generated: {output_path}")
    print(f"Metadata : {meta_path}")
    print("Print at 100% scale (no fit-to-page) to preserve square size.")
    print("Reminder: 8x6 printed squares correspond to 7x5 inner corners.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
