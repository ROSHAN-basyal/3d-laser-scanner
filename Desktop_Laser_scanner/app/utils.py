from typing import Tuple

import cv2
from PySide6.QtGui import QImage


def frame_to_qimage(frame) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    bytes_per_line = channels * width
    image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
    return image.copy()


def resolution_text(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "-"
    return f"{width} x {height}"


def frame_resolution(frame) -> Tuple[int, int]:
    height, width = frame.shape[:2]
    return width, height
