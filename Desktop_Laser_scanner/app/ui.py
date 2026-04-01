import json
import hashlib
import math
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QCursor, QKeySequence, QMouseEvent, QPixmap, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QSlider,
    QSpinBox,
    QStatusBar,
    QStyle,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .full_calibration import CalibrationState, CaptureResult, FullCalibrationManager
from .camera import CameraManager
from .esp import EspResult
from .esp_thread import EspThreadClient
from .point_cloud import (
    PointCloudOptions,
    StripeExtractionConfig,
    _axis_radius_clip,
    _extract_axis,
    _extract_camera,
    _extract_laser_plane,
    _rotate_about_axis_points,
    _stripe_pixels_to_points_cam,
    discover_scan_json,
    extract_stripe_points,
    generate_point_cloud,
    load_scan_data,
    resolve_frame_paths,
)
from .tasks import TaskManager
from .utils import frame_resolution, frame_to_qimage, resolution_text
from .paths import (
    calibration_root,
    datasets_root,
    ensure_base_structure,
    scans_root,
    validate_new_folder_name,
)
from Calibration_Auto_Capture import AUTO_CAPTURE_PROFILE_PATH, load_auto_capture_profile


@dataclass
class ScanResolutionProfile:
    key: str
    label: str
    microstep: int
    pulse_us: int
    settle_ms: int
    motor_steps_per_rev: int = 200

    @property
    def positions_per_revolution(self) -> int:
        return max(1, self.motor_steps_per_rev * self.microstep)

    @property
    def images_per_revolution(self) -> int:
        return self.positions_per_revolution * 2


SCAN_RESOLUTION_PROFILES: dict[str, ScanResolutionProfile] = {
    "low": ScanResolutionProfile("low", "Low (4)", microstep=4, pulse_us=1000, settle_ms=25),
    "medium": ScanResolutionProfile("medium", "Medium (8)", microstep=8, pulse_us=1000, settle_ms=25),
    "high": ScanResolutionProfile("high", "High (16)", microstep=16, pulse_us=1200, settle_ms=30),
}


@dataclass
class ScanConfig:
    resolution_key: str
    resolution_label: str
    microstep: int
    motor_steps_per_rev: int
    pulse_us: int
    settle_ms: int
    step_per_capture: int
    total_rotation_deg: float
    direction: int
    use_laser1: bool
    use_laser2: bool
    capture_laser_off_reference: bool

    @property
    def full_rev_steps(self) -> int:
        return max(1, self.motor_steps_per_rev * self.microstep)

    @property
    def deg_per_step(self) -> float:
        return 360.0 / float(self.full_rev_steps)

    @property
    def deg_per_frame(self) -> float:
        return float(self.step_per_capture) * self.deg_per_step

    @property
    def total_positions(self) -> int:
        total_steps = max(1, int(round((self.total_rotation_deg / 360.0) * self.full_rev_steps)))
        return max(1, int(math.ceil(total_steps / max(1, self.step_per_capture))))

    @property
    def images_per_position(self) -> int:
        return 2 if self.capture_laser_off_reference else 1

    @property
    def expected_images_total(self) -> int:
        return self.total_positions * self.images_per_position

    @property
    def laser_mask(self) -> int:
        return (1 if self.use_laser1 else 0) | (2 if self.use_laser2 else 0)


class CameraPreviewWindow(QMainWindow):
    def __init__(self, owner: "LaserScannerWindow") -> None:
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("Camera Preview")
        self.resize(980, 700)

        self._suppress_updates = False

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        preview_group = QGroupBox("Preview")
        pgl = QVBoxLayout(preview_group)
        pgl.setContentsMargins(8, 8, 8, 8)
        self.preview_label = ClickablePreviewLabel("Preview inactive")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(320)
        pgl.addWidget(self.preview_label, 1)

        controls = QGroupBox("Controls")
        cf = QFormLayout(controls)
        self.af_once_button = QPushButton("AF Once")
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(60, 200)
        self.zoom_slider.setValue(100)
        self.zoom_value_label = QLabel("1.00x")
        zoom_row = QWidget()
        zr = QHBoxLayout(zoom_row)
        zr.setContentsMargins(0, 0, 0, 0)
        zr.addWidget(self.zoom_slider, 1)
        zr.addWidget(self.zoom_value_label)
        self.refresh_status_button = QPushButton("Refresh Status")
        self.focus_test_button = QPushButton("Focus Stability Test")
        cf.addRow(self.af_once_button)
        cf.addRow("Zoom", zoom_row)
        cf.addRow(self.refresh_status_button)
        cf.addRow(self.focus_test_button)

        status = QGroupBox("Status")
        sf = QFormLayout(status)
        self.focus_status_label = QLabel("-")
        self.focus_distance_label = QLabel("-")
        self.zoom_status_label = QLabel("-")
        self.status_timestamp_label = QLabel("-")
        self.focus_test_result_label = QLabel("-")
        sf.addRow("Focus", self.focus_status_label)
        sf.addRow("Focus distance", self.focus_distance_label)
        sf.addRow("Zoom", self.zoom_status_label)
        sf.addRow("Last status", self.status_timestamp_label)
        sf.addRow("Stability test", self.focus_test_result_label)
        log_group = QGroupBox("Logs")
        lgl = QVBoxLayout(log_group)
        lgl.setContentsMargins(8, 8, 8, 8)
        log_header = QHBoxLayout()
        log_header.setContentsMargins(0, 0, 0, 0)
        log_header.addStretch(1)
        self.preview_log_autoscroll_button = QToolButton()
        self.preview_log_autoscroll_button.setCheckable(True)
        self.preview_log_autoscroll_button.setChecked(True)
        self.preview_log_autoscroll_button.setToolTip("Auto-scroll to latest log")
        self._update_log_autoscroll_button(self.preview_log_autoscroll_button)
        self.preview_log_autoscroll_button.toggled.connect(
            lambda checked: self._update_log_autoscroll_button(self.preview_log_autoscroll_button)
        )
        log_header.addWidget(self.preview_log_autoscroll_button)
        self.preview_log = QPlainTextEdit()
        self.preview_log.setReadOnly(True)
        self.preview_log.setPlaceholderText("Camera / calibration log")
        self.preview_log.setMinimumHeight(180)
        lgl.addLayout(log_header)
        lgl.addWidget(self.preview_log)

        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(controls)
        left.addWidget(status)
        bl.addLayout(left, 3)
        bl.addWidget(log_group, 7)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(preview_group)
        splitter.addWidget(bottom)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([490, 210])
        layout.addWidget(splitter, 1)

        self.setCentralWidget(central)

        self.af_once_button.clicked.connect(lambda: self.owner._remote_cmd(self.owner.camera.remote_focus_af_once))
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        self.refresh_status_button.clicked.connect(self.owner._refresh_remote_status)
        self.focus_test_button.clicked.connect(self._run_focus_test)
        self.preview_label.normalizedClicked.connect(self.owner._on_preview_clicked)

    def _on_zoom_changed(self, value: int) -> None:
        if self._suppress_updates:
            return
        zoom = max(0.1, value / 100.0)
        self.zoom_value_label.setText(f"{zoom:.2f}x")
        self.owner._remote_cmd(lambda: self.owner.camera.remote_set_zoom(zoom))

    def _run_focus_test(self) -> None:
        self.focus_test_result_label.setText("Running...")
        self.owner._run_focus_stability_test(self._on_focus_test_done)

    def _on_focus_test_done(self, result: dict[str, Any]) -> None:
        if not result:
            self.focus_test_result_label.setText("Failed")
            return
        status = "PASS" if result.get("passed") else "FAIL"
        detail = result.get("detail", "")
        self.focus_test_result_label.setText(f"{status} {detail}".strip())

    def set_preview(self, pixmap: Optional[QPixmap]) -> None:
        if pixmap is None:
            self.preview_label.setText("Preview inactive")
            self.preview_label.setPixmap(QPixmap())
            return
        target = self.preview_label.contentsRect().size()
        if target.width() <= 1 or target.height() <= 1:
            return
        self.preview_label.setPixmap(
            pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )

    def update_status(self, status: dict[str, Any]) -> None:
        focus = status.get("focus") or {}
        zoom = status.get("zoom") or {}
        focus_state = focus.get("state") or focus.get("mode") or "-"
        focus_locked = bool(focus.get("locked"))
        focus_distance = focus.get("focusDistance") or focus.get("lensPosition")
        if focus_distance is None:
            focus_distance_text = "-"
        else:
            focus_distance_text = f"{float(focus_distance):.4f}"

        self._suppress_updates = True
        zoom_value = float(zoom.get("current", 1.0) or 1.0)
        self.zoom_slider.setValue(int(round(zoom_value * 100.0)))
        self.zoom_value_label.setText(f"{zoom_value:.2f}x")
        self._suppress_updates = False

        self.focus_status_label.setText(f"{focus_state} | {'MANUAL' if focus_locked else 'AUTO'}")
        self.focus_distance_label.setText(focus_distance_text)
        self.zoom_status_label.setText(f"{zoom_value:.2f}x")
        self.status_timestamp_label.setText(time.strftime("%H:%M:%S"))

    def apply_theme(self, palette: dict[str, str]) -> None:
        self.preview_label.setStyleSheet(
            "background:{bg};color:{fg};border:1px solid {border};border-radius:10px;".format(
                bg=palette["preview_bg"],
                fg=palette["preview_fg"],
                border=palette["preview_border"],
            )
        )

    def set_log_text(self, text: str) -> None:
        self.preview_log.setPlainText(text)
        if self.preview_log_autoscroll_button.isChecked():
            self.preview_log.moveCursor(QTextCursor.MoveOperation.End)
            self.preview_log.ensureCursorVisible()
            sb = self.preview_log.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _update_log_autoscroll_button(self, button: QToolButton) -> None:
        icon = self.style().standardIcon(
            button.style().StandardPixmap.SP_ArrowDown if button.isChecked() else button.style().StandardPixmap.SP_TitleBarShadeButton
        )
        button.setIcon(icon)
        button.setText("")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        try:
            self.owner._on_preview_window_closed()
        finally:
            super().closeEvent(event)


class ClickablePreviewLabel(QLabel):
    normalizedClicked = Signal(float, float)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull():
            super().mousePressEvent(event)
            return
        rect = self.contentsRect()
        pix_size = pixmap.size()
        x_off = rect.x() + max(0, int((rect.width() - pix_size.width()) / 2))
        y_off = rect.y() + max(0, int((rect.height() - pix_size.height()) / 2))
        x = float(event.position().x())
        y = float(event.position().y())
        if x < x_off or y < y_off or x > (x_off + pix_size.width()) or y > (y_off + pix_size.height()):
            super().mousePressEvent(event)
            return
        norm_x = (x - x_off) / max(1.0, float(pix_size.width()))
        norm_y = (y - y_off) / max(1.0, float(pix_size.height()))
        norm_x = min(1.0, max(0.0, norm_x))
        norm_y = min(1.0, max(0.0, norm_y))
        self.normalizedClicked.emit(norm_x, norm_y)
        event.accept()


class LaserScannerWindow(QMainWindow):
    camera_log_requested = Signal(str)
    calc_log_requested = Signal(str)
    esp_log_requested = Signal(str)
    scan_log_requested = Signal(str)
    dynamic_log_requested = Signal(str)

    _DARK_THEME_QSS = """
    /* ── Global ──────────────────────────────────────────── */
    QMainWindow, QWidget { background-color: #1a1b26; color: #c0caf5; }
    QMainWindow { font-family: 'Segoe UI', 'Roboto', 'Noto Sans', sans-serif; font-size: 13px; }

    /* ── GroupBox ─────────────────────────────────────────── */
    QGroupBox {
        background-color: #24283b;
        border: 1px solid #3b4261;
        border-radius: 10px;
        margin-top: 16px;
        padding: 14px 10px 10px 10px;
        font-weight: 600;
        font-size: 13px;
        color: #7dcfff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 2px 12px;
        background-color: #24283b;
        border: 1px solid #3b4261;
        border-radius: 6px;
    }

    /* ── Tabs ─────────────────────────────────────────────── */
    QTabWidget::pane { border: 1px solid #3b4261; border-radius: 8px; background: #1a1b26; }
    QTabBar::tab {
        background: #24283b;
        color: #a9b1d6;
        border: 1px solid #3b4261;
        border-bottom: none;
        padding: 7px 18px;
        margin-right: 2px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        font-weight: 500;
    }
    QTabBar::tab:selected {
        background: #1a1b26;
        color: #7dcfff;
        border-bottom: 2px solid #7dcfff;
        font-weight: 600;
    }
    QTabBar::tab:hover { background: #292e42; color: #c0caf5; }

    /* ── Buttons ──────────────────────────────────────────── */
    QPushButton {
        background-color: #3d59a1;
        color: #c0caf5;
        border: none;
        border-radius: 8px;
        padding: 7px 16px;
        font-weight: 500;
        min-height: 22px;
    }
    QPushButton:hover { background-color: #7aa2f7; color: #1a1b26; }
    QPushButton:pressed { background-color: #2ac3de; }
    QPushButton:disabled { background-color: #292e42; color: #565f89; }

    /* ── Inputs ───────────────────────────────────────────── */
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
        background-color: #1f2335;
        color: #c0caf5;
        border: 1px solid #3b4261;
        border-radius: 6px;
        padding: 5px 8px;
        selection-background-color: #3d59a1;
    }
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid #7dcfff; }
    QComboBox::drop-down { border: none; padding-right: 6px; }
    QComboBox QAbstractItemView {
        background-color: #1f2335;
        color: #c0caf5;
        border: 1px solid #3b4261;
        selection-background-color: #3d59a1;
    }

    /* ── CheckBox & Labels ────────────────────────────────── */
    QCheckBox { color: #c0caf5; spacing: 6px; }
    QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #3b4261; background: #1f2335; }
    QCheckBox::indicator:checked { background: #7dcfff; border-color: #7dcfff; }
    QLabel { color: #a9b1d6; }

    /* ── PlainTextEdit (logs) ─────────────────────────────── */
    QPlainTextEdit {
        background-color: #1f2335;
        color: #9ece6a;
        border: 1px solid #3b4261;
        border-radius: 6px;
        font-family: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', monospace;
        font-size: 12px;
        padding: 6px;
    }

    /* ── Slider ───────────────────────────────────────────── */
    QSlider::groove:horizontal { background: #3b4261; height: 4px; border-radius: 2px; }
    QSlider::handle:horizontal { background: #7dcfff; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
    QSlider::sub-page:horizontal { background: #7dcfff; border-radius: 2px; }

    /* ── ScrollArea / ScrollBars ──────────────────────────── */
    QScrollArea { background: transparent; border: none; }
    QScrollBar:vertical {
        background: #1a1b26;
        width: 8px;
        border-radius: 4px;
    }
    QScrollBar::handle:vertical {
        background: #3b4261;
        border-radius: 4px;
        min-height: 30px;
    }
    QScrollBar::handle:vertical:hover { background: #565f89; }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    QScrollBar:horizontal {
        background: #1a1b26;
        height: 8px;
        border-radius: 4px;
    }
    QScrollBar::handle:horizontal {
        background: #3b4261;
        border-radius: 4px;
        min-width: 30px;
    }
    QScrollBar::handle:horizontal:hover { background: #565f89; }
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

    /* ── StatusBar ────────────────────────────────────────── */
    QStatusBar { background: #1f2335; color: #565f89; border-top: 1px solid #3b4261; font-size: 12px; }

    /* ── Splitter ─────────────────────────────────────────── */
    QSplitter::handle { background: #3b4261; width: 2px; }
    QSplitter::handle:hover { background: #7dcfff; }

    /* ── FormLayout labels ────────────────────────────────── */
    QFormLayout { spacing: 6px; }
    """

    _LIGHT_THEME_QSS = """
    QMainWindow, QWidget { background-color: #eef3f8; color: #1f2937; }
    QMainWindow { font-family: 'Segoe UI', 'Roboto', 'Noto Sans', sans-serif; font-size: 13px; }

    QGroupBox {
        background-color: #ffffff;
        border: 1px solid #c9d4e5;
        border-radius: 10px;
        margin-top: 16px;
        padding: 14px 10px 10px 10px;
        font-weight: 600;
        font-size: 13px;
        color: #0f766e;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 2px 12px;
        background-color: #ffffff;
        border: 1px solid #c9d4e5;
        border-radius: 6px;
    }

    QTabWidget::pane { border: 1px solid #c9d4e5; border-radius: 8px; background: #eef3f8; }
    QTabBar::tab {
        background: #dfe8f1;
        color: #475569;
        border: 1px solid #c9d4e5;
        border-bottom: none;
        padding: 7px 18px;
        margin-right: 2px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        font-weight: 500;
    }
    QTabBar::tab:selected {
        background: #eef3f8;
        color: #0f766e;
        border-bottom: 2px solid #0f766e;
        font-weight: 600;
    }
    QTabBar::tab:hover { background: #e7eef6; color: #1f2937; }

    QPushButton {
        background-color: #0f766e;
        color: #f8fafc;
        border: none;
        border-radius: 8px;
        padding: 7px 16px;
        font-weight: 600;
        min-height: 22px;
    }
    QPushButton:hover { background-color: #14b8a6; color: #082f2c; }
    QPushButton:pressed { background-color: #0ea5a4; }
    QPushButton:disabled { background-color: #d5dee8; color: #94a3b8; }

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
        background-color: #f8fbfe;
        color: #1f2937;
        border: 1px solid #c9d4e5;
        border-radius: 6px;
        padding: 5px 8px;
        selection-background-color: #99f6e4;
    }
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid #14b8a6; }
    QComboBox::drop-down { border: none; padding-right: 6px; }
    QComboBox QAbstractItemView {
        background-color: #f8fbfe;
        color: #1f2937;
        border: 1px solid #c9d4e5;
        selection-background-color: #ccfbf1;
    }

    QCheckBox { color: #1f2937; spacing: 6px; }
    QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #c9d4e5; background: #ffffff; }
    QCheckBox::indicator:checked { background: #14b8a6; border-color: #14b8a6; }
    QLabel { color: #475569; }

    QPlainTextEdit {
        background-color: #f8fbfe;
        color: #0f766e;
        border: 1px solid #c9d4e5;
        border-radius: 6px;
        font-family: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', monospace;
        font-size: 12px;
        padding: 6px;
    }

    QSlider::groove:horizontal { background: #cbd5e1; height: 4px; border-radius: 2px; }
    QSlider::handle:horizontal { background: #14b8a6; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
    QSlider::sub-page:horizontal { background: #14b8a6; border-radius: 2px; }

    QScrollArea { background: transparent; border: none; }
    QScrollBar:vertical {
        background: #eef3f8;
        width: 8px;
        border-radius: 4px;
    }
    QScrollBar::handle:vertical {
        background: #c9d4e5;
        border-radius: 4px;
        min-height: 30px;
    }
    QScrollBar::handle:vertical:hover { background: #94a3b8; }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    QScrollBar:horizontal {
        background: #eef3f8;
        height: 8px;
        border-radius: 4px;
    }
    QScrollBar::handle:horizontal {
        background: #c9d4e5;
        border-radius: 4px;
        min-width: 30px;
    }
    QScrollBar::handle:horizontal:hover { background: #94a3b8; }
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

    QStatusBar { background: #ffffff; color: #64748b; border-top: 1px solid #c9d4e5; font-size: 12px; }
    QSplitter::handle { background: #c9d4e5; width: 2px; }
    QSplitter::handle:hover { background: #14b8a6; }
    QFormLayout { spacing: 6px; }
    """

    _THEME_ACCENTS: dict[str, dict[str, str]] = {
        "dark": {
            "title": "#7dcfff",
            "muted": "#565f89",
            "connected": "#9ece6a",
            "disconnected": "#f7768e",
            "ready": "#e0af68",
            "preview_bg": "#11131a",
            "preview_fg": "#d7dae3",
            "preview_border": "#2a2f3c",
        },
        "light": {
            "title": "#0f766e",
            "muted": "#64748b",
            "connected": "#15803d",
            "disconnected": "#dc2626",
            "ready": "#b7791f",
            "preview_bg": "#f8fbfe",
            "preview_fg": "#334155",
            "preview_border": "#c9d4e5",
        },
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Thape Laser Scanner")
        self.resize(1460, 900)
        self._theme_name = "dark"

        ensure_base_structure()

        self.camera = CameraManager()
        self.calibration = FullCalibrationManager()
        self.esp = EspThreadClient()
        self.task_manager = TaskManager(self)
        self.settings = QSettings("LaserScannerControl", "LaserScannerControl")
        self.camera_access_lock = threading.RLock()
        self._loading_prefs = False

        self.last_frame = None
        self.remote_status: dict[str, Any] = {}
        self.preview_window: Optional["CameraPreviewWindow"] = None
        self.loaded_full_bundle: Optional[dict[str, Any]] = None
        self.loaded_full_bundle_path: Optional[Path] = None
        self.loaded_full_bundle_dir: Optional[Path] = None
        self.loaded_full_bundle_valid = False
        self.loaded_full_bundle_block_reason = ""
        self.loaded_full_bundle_warnings: list[str] = []
        self.pending_scan_camera_preset: Optional[dict[str, Any]] = None
        self.calibration_lock_state: Optional[dict[str, Any]] = None
        self.scan_lock_state: Optional[dict[str, Any]] = None
        self.calibration_auto_profile = load_auto_capture_profile()
        self._calibration_alignment_overlay = False
        self._calibration_automation_running = False
        self._awaiting_calibration_focus_point = False
        self._calibration_preset_pending = False
        self._calibration_locking = False
        self._scan_locking = False
        self._calibration_lock_ready = False
        self._scan_lock_ready = False
        self.current_camera_part: Optional[dict[str, Any]] = None
        self.current_laser_part: Optional[dict[str, Any]] = None
        self.laser_calib_active_mask = 0
        self._suppress_remote = False

        self._last_fps_time: Optional[float] = None
        self._smoothed_fps = 0.0

        self.frame_timer = QTimer(self)
        self.frame_timer.setInterval(45)
        self.frame_timer.timeout.connect(self._update_preview)

        self.auto_capture_timer = QTimer(self)
        self.auto_capture_timer.timeout.connect(self._auto_capture_tick)
        self._auto_capture_remaining = 0

        self._esp_queue: list[tuple[str, Callable[[], EspResult], Optional[Callable[[EspResult], None]]]] = []
        self._esp_running = False
        self.esp_log_lines: list[str] = []
        self._suppress_esp_toggle_events = False

        self.scan_mode = "idle"
        self.scan_abort_event = threading.Event()
        self.scan_cfg: Optional[ScanConfig] = None
        self.scan_log_lines: list[str] = []
        self.scan_manifest: dict[str, Any] = {}
        self.scan_manifest_path: Optional[Path] = None
        self.scan_session_dir: Optional[Path] = None
        self.scan_session_name: str = ""
        self._scan_start_pending = False
        self._calibration_task_seq = 0
        self._calibration_capture_tasks: set[str] = set()
        self._calibration_validate_tasks: set[str] = set()
        self._calibration_pipeline_limit = max(2, min(6, (os.cpu_count() or 4)))
        self.manual_capture_count = 0
        self.camera_log_lines: list[str] = []
        self.calibration_session_dir: Optional[Path] = None
        self.calibration_raw_session_dir: Optional[Path] = None
        self.calc_scan_json_path: Optional[Path] = None
        self.calc_scan_data: Optional[dict[str, Any]] = None
        self.calc_calibration_path: Optional[Path] = None
        self.calc_calibration_payload: Optional[dict[str, Any]] = None
        self.calc_log_lines: list[str] = []
        self._pointcloud_partial_save_requested = threading.Event()
        self.dynamic_abort_event = threading.Event()
        self.dynamic_session_dir: Optional[Path] = None
        self.dynamic_session_name: str = ""
        self.dynamic_manifest: dict[str, Any] = {}
        self.dynamic_manifest_path: Optional[Path] = None
        self.dynamic_log_lines: list[str] = []
        self.dynamic_lock_state: Optional[dict[str, Any]] = None
        self._ui_heartbeat_last = time.monotonic()
        self._ui_heartbeat_timer = QTimer(self)
        self._ui_heartbeat_timer.setInterval(500)
        self._ui_heartbeat_timer.timeout.connect(self._ui_heartbeat_tick)
        self._ui_heartbeat_timer.start()
        self.camera_log_requested.connect(self._append_camera_log_ui, Qt.ConnectionType.QueuedConnection)
        self.calc_log_requested.connect(self._append_calc_log_ui, Qt.ConnectionType.QueuedConnection)
        self.esp_log_requested.connect(self._append_esp_log_ui, Qt.ConnectionType.QueuedConnection)
        self.scan_log_requested.connect(self._append_scan_log_ui, Qt.ConnectionType.QueuedConnection)
        self.dynamic_log_requested.connect(self._append_dynamic_log_ui, Qt.ConnectionType.QueuedConnection)
        self.esp_ports_timer = QTimer(self)
        self.esp_ports_timer.setInterval(1500)
        self.esp_ports_timer.timeout.connect(self._refresh_esp_ports)

        self._build_ui()
        self._bind_events()
        self._load_prefs()
        self._reload_spectrum_dial(silent=True)
        self._refresh_esp_ports()
        self._refresh_controls()

    def _build_ui(self) -> None:
        central = QWidget(self)
        page = QVBoxLayout(central)
        page.setContentsMargins(10, 10, 10, 10)
        page.setSpacing(10)

        header = QHBoxLayout()
        self.connection_badge = QLabel("⚫ Disconnected")
        self.mode_badge = QLabel("Mode: —")
        self.ready_badge = QLabel("● READY: NO")
        self.title_label = QLabel("Thape Laser Scanner")
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Dark", "dark")
        self.theme_combo.addItem("Light", "light")
        self.theme_combo.setMinimumWidth(110)
        header.addWidget(self.title_label, 1)
        header.addWidget(self.connection_badge)
        header.addWidget(self.mode_badge)
        header.addWidget(self.ready_badge)
        header.addWidget(QLabel("Theme"))
        header.addWidget(self.theme_combo)
        page.addLayout(header)

        preview_panel = QGroupBox("Live Preview")
        preview_layout = QVBoxLayout(preview_panel)
        self.main_preview_label = ClickablePreviewLabel("Preview inactive")
        self.main_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_preview_label.setMinimumHeight(420)
        preview_layout.addWidget(self.main_preview_label, 1)

        logs_panel = QGroupBox("Logs")
        logs_layout = QVBoxLayout(logs_panel)
        logs_layout.setContentsMargins(8, 8, 8, 8)
        logs_header = QHBoxLayout()
        logs_header.setContentsMargins(0, 0, 0, 0)
        logs_header.addStretch(1)
        self.camera_log_autoscroll_button = QToolButton()
        self.camera_log_autoscroll_button.setCheckable(True)
        self.camera_log_autoscroll_button.setChecked(True)
        self.camera_log_autoscroll_button.setToolTip("Auto-scroll to latest log")
        self._update_camera_log_autoscroll_button()
        self.camera_log_autoscroll_button.toggled.connect(lambda checked: self._update_camera_log_autoscroll_button())
        logs_header.addWidget(self.camera_log_autoscroll_button)
        self.camera_command_log = QPlainTextEdit()
        self.camera_command_log.setReadOnly(True)
        self.camera_command_log.setPlaceholderText("Camera and calibration command log")
        self.camera_command_log.setMinimumHeight(180)
        logs_layout.addLayout(logs_header)
        logs_layout.addWidget(self.camera_command_log, 1)

        preview_logs = QSplitter(Qt.Orientation.Vertical)
        preview_logs.addWidget(preview_panel)
        preview_logs.addWidget(logs_panel)
        preview_logs.setStretchFactor(0, 7)
        preview_logs.setStretchFactor(1, 3)
        preview_logs.setChildrenCollapsible(False)
        preview_logs.setSizes([700, 300])

        self.tabs = QTabWidget()
        self.tabs.addTab(self._as_scroll_tab(self._build_camera_tab()), "Camera")
        self.tabs.addTab(self._as_scroll_tab(self._build_calibration_tab()), "Calibration")
        self.tabs.addTab(self._as_scroll_tab(self._build_esp_tab()), "ESP settings")
        self.tabs.addTab(self._as_scroll_tab(self._build_scan_tab()), "3D Scan")
        self.tabs.addTab(self._as_scroll_tab(self._build_dynamic_scan_tab()), "Dynamic Scan")
        self.tabs.addTab(self._as_scroll_tab(self._build_calculation_tab()), "3D Calculation")

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(preview_logs)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        page.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar(self))
        self.capture_shortcut = QShortcut(QKeySequence("Space"), self)

    @staticmethod
    def _as_scroll_tab(content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        area.setWidget(content)
        return area

    @staticmethod
    def _make_collapsible_group(title: str, content: QWidget, *, checked: bool = False) -> QGroupBox:
        group = QGroupBox(title)
        group.setCheckable(True)
        group.setChecked(checked)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(10, 14, 10, 10)
        layout.addWidget(content)
        content.setVisible(checked)
        group.toggled.connect(content.setVisible)
        return group

    def _build_camera_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        src = QGroupBox("Camera Source")
        sf = QFormLayout(src)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Local Webcam", "IP Camera URL"])
        self.ip_url_input = QLineEdit("http://192.168.1.64:8088")
        self.connect_button = QPushButton("Connect")
        self.disconnect_button = QPushButton("Disconnect")
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.connect_button)
        rl.addWidget(self.disconnect_button)
        sf.addRow("Source", self.source_combo)
        sf.addRow("URL / Stream", self.ip_url_input)
        sf.addRow(row)

        cap = QGroupBox("Capture")
        cf = QFormLayout(cap)
        self.image_format_combo = QComboBox()
        self.image_format_combo.addItems(["png", "jpg"])
        self.auto_increment_checkbox = QCheckBox("Auto-increment filename")
        self.auto_increment_checkbox.setChecked(True)
        self.rotate_capture_checkbox = QCheckBox("Rotate 90deg CCW")
        self.rotate_capture_checkbox.setChecked(True)
        self.capture_button = QPushButton("Capture Frame")
        self.captured_count_label = QLabel("Captured: 0")
        cf.addRow("Image Format", self.image_format_combo)
        cf.addRow(self.auto_increment_checkbox)
        cf.addRow(self.rotate_capture_checkbox)
        cf.addRow(self.capture_button)
        cf.addRow(self.captured_count_label)

        stats = QGroupBox("Stats")
        st = QFormLayout(stats)
        self.remote_refresh_button = QPushButton("Refresh Remote Status")
        self.server_status_label = QLabel("-")
        self.fps_label = QLabel("0.0")
        self.resolution_label = QLabel("-")
        st.addRow(self.remote_refresh_button)
        st.addRow("Server", self.server_status_label)
        st.addRow("FPS", self.fps_label)
        st.addRow("Resolution", self.resolution_label)

        preview = QGroupBox("Live Preview")
        pf = QFormLayout(preview)
        self.open_preview_button = QPushButton("Open Live Preview")
        self.preview_status_label = QLabel("Closed")
        pf.addRow(self.open_preview_button)
        pf.addRow("Status", self.preview_status_label)

        remote = QGroupBox("Remote Controls (HTTP camera)")
        rf = QFormLayout(remote)
        self.remote_zoom_slider = QSpinBox()
        self.remote_zoom_slider.setRange(60, 200)
        self.remote_zoom_slider.setValue(100)
        self.remote_zoom_apply = QPushButton("Apply Zoom")
        self.remote_zoom_06_button = QPushButton("0.6x")
        self.remote_zoom_10_button = QPushButton("1.0x")
        self.remote_zoom_20_button = QPushButton("2.0x")
        zoom_btn = QWidget()
        zbl = QHBoxLayout(zoom_btn)
        zbl.setContentsMargins(0, 0, 0, 0)
        zbl.addWidget(self.remote_zoom_06_button)
        zbl.addWidget(self.remote_zoom_10_button)
        zbl.addWidget(self.remote_zoom_20_button)
        self.remote_af_once_button = QPushButton("AF Once")
        self.remote_exposure_offset_spin = QDoubleSpinBox()
        self.remote_exposure_offset_spin.setRange(-5.0, 5.0)
        self.remote_exposure_offset_spin.setSingleStep(0.1)
        self.remote_exposure_apply = QPushButton("Apply Exposure Offset")
        self.remote_capture_quality_spin = QSpinBox()
        self.remote_capture_quality_spin.setRange(50, 100)
        self.remote_capture_quality_spin.setValue(95)
        self.remote_capture_quality_apply = QPushButton("Apply Capture Quality")
        self.remote_apply_preset_button = QPushButton("Apply Laser Scan Preset")
        rf.addRow("Zoom x100", self.remote_zoom_slider)
        rf.addRow(self.remote_zoom_apply)
        rf.addRow(zoom_btn)
        rf.addRow(self.remote_af_once_button)
        rf.addRow("Exposure Offset", self.remote_exposure_offset_spin)
        rf.addRow(self.remote_exposure_apply)
        rf.addRow("Capture Quality (JPEG)", self.remote_capture_quality_spin)
        rf.addRow(self.remote_capture_quality_apply)
        rf.addRow(self.remote_apply_preset_button)

        layout.addWidget(src)
        layout.addWidget(cap)
        layout.addWidget(stats)
        layout.addWidget(preview)
        layout.addWidget(remote)
        layout.addStretch(1)
        return tab

    def _build_calibration_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        board = QGroupBox("Board Settings")
        bf = QFormLayout(board)
        self.calibration_inner_cols_spin = QSpinBox()
        self.calibration_inner_cols_spin.setRange(3, 20)
        self.calibration_inner_cols_spin.setValue(7)
        self.calibration_inner_rows_spin = QSpinBox()
        self.calibration_inner_rows_spin.setRange(3, 20)
        self.calibration_inner_rows_spin.setValue(5)
        self.calibration_square_mm_spin = QDoubleSpinBox()
        self.calibration_square_mm_spin.setRange(1.0, 200.0)
        self.calibration_square_mm_spin.setValue(28.0)
        self.calibration_square_mm_spin.setSuffix(" mm")
        self.calibration_settle_delay_spin = QSpinBox()
        self.calibration_settle_delay_spin.setRange(0, 5000)
        self.calibration_settle_delay_spin.setValue(200)
        self.calibration_output_name_input = QLineEdit("my_full_calibration")
        bf.addRow("Inner corners (cols)", self.calibration_inner_cols_spin)
        bf.addRow("Inner corners (rows)", self.calibration_inner_rows_spin)
        bf.addRow("Square size", self.calibration_square_mm_spin)
        bf.addRow("Settle delay", self.calibration_settle_delay_spin)
        bf.addRow("Calibration Name", self.calibration_output_name_input)

        capture_group = QGroupBox("Capture")
        cf = QFormLayout(capture_group)
        self.calibration_start_session_button = QPushButton("Start Calibration")
        self.calibration_abort_button = QPushButton("Abort Current Phase")
        self.calibration_lock_status_label = QLabel("Optics profile: -")
        self.calibration_capture_button = QPushButton("Start Capture")
        self.calibration_required_samples_spin = QSpinBox()
        self.calibration_required_samples_spin.setRange(5, 200)
        self.calibration_required_samples_spin.setValue(self.calibration_auto_profile.total_pose_count)
        self.calibration_required_samples_spin.setReadOnly(True)
        self.calibration_required_samples_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.calibration_run_camera_button = QPushButton("Process Calibration")
        self.calibration_reload_auto_capture_profile_button = QPushButton("Reload Auto-Capture Profile")
        self.calibration_auto_profile_label = QLabel(self._format_calibration_auto_profile())
        self.calibration_auto_profile_label.setWordWrap(True)

        self.laser_calib_capture_button = QPushButton("Capture Laser Frame")
        self.laser_calib_abort_button = QPushButton("Abort Laser Capture")
        self.laser_calib_required_samples_spin = QSpinBox()
        self.laser_calib_required_samples_spin.setRange(3, 300)
        self.laser_calib_required_samples_spin.setValue(20)
        self.laser_calib_use_l1_checkbox = QCheckBox("Use Laser 1")
        self.laser_calib_use_l2_checkbox = QCheckBox("Use Laser 2")
        self.laser_calib_use_l1_checkbox.setChecked(True)
        self.calibration_run_laser_button = QPushButton("Run Laser Plane Calibration")

        self.axis_calib_capture_button = QPushButton("Capture Axis Frame")
        self.axis_calib_abort_button = QPushButton("Abort Axis Capture")
        self.axis_calib_required_samples_spin = QSpinBox()
        self.axis_calib_required_samples_spin.setRange(8, 300)
        self.axis_calib_required_samples_spin.setValue(12)
        self.calibration_run_axis_button = QPushButton("Run Turntable Axis Calibration")

        self.calibration_validate_button = QPushButton("Validate / Report")
        self.calibration_save_button = QPushButton("Save Full Calibration Bundle")
        self.calibration_camera_count_label = QLabel("Captured shared poses: 0 / 20")
        self.calibration_laser_count_label = QLabel("Last processed valid: checkerboard 0 / 20, laser 0 / 20")
        self.calibration_axis_count_label = QLabel("Last processed axis-valid poses: 0 / 20")
        self.calibration_valid_count_label = QLabel("Validation status: no shared poses captured yet.")
        self.calibration_invalid_count_label = QLabel("Invalid from last process: camera 0, laser 0, axis 0")
        self.calibration_reprojection_label = QLabel("Reprojection error: -")
        self.calibration_stage_label = QLabel("Stage: idle")
        self.calibration_instructions_label = QLabel("")
        self.calibration_instructions_label.setWordWrap(True)

        laser_capture_row = QWidget()
        laser_capture_layout = QHBoxLayout(laser_capture_row)
        laser_capture_layout.setContentsMargins(0, 0, 0, 0)
        laser_capture_layout.addWidget(self.laser_calib_capture_button)
        laser_capture_layout.addWidget(self.calibration_run_laser_button)

        laser_controls_row = QWidget()
        laser_controls_layout = QHBoxLayout(laser_controls_row)
        laser_controls_layout.setContentsMargins(0, 0, 0, 0)
        laser_controls_layout.addWidget(self.laser_calib_use_l1_checkbox)
        laser_controls_layout.addWidget(self.laser_calib_use_l2_checkbox)
        laser_controls_layout.addWidget(self.laser_calib_abort_button)

        axis_capture_row = QWidget()
        axis_capture_layout = QHBoxLayout(axis_capture_row)
        axis_capture_layout.setContentsMargins(0, 0, 0, 0)
        axis_capture_layout.addWidget(self.axis_calib_capture_button)
        axis_capture_layout.addWidget(self.calibration_run_axis_button)
        axis_capture_layout.addWidget(self.axis_calib_abort_button)

        capture_buttons_row = QWidget()
        capture_buttons_layout = QHBoxLayout(capture_buttons_row)
        capture_buttons_layout.setContentsMargins(0, 0, 0, 0)
        capture_buttons_layout.addWidget(self.calibration_start_session_button)
        capture_buttons_layout.addWidget(self.calibration_capture_button)
        capture_buttons_layout.addWidget(self.calibration_abort_button)

        cf.addRow(capture_buttons_row)
        cf.addRow("Optics lock", self.calibration_lock_status_label)
        cf.addRow("Auto-capture profile", self.calibration_auto_profile_label)
        cf.addRow(self.calibration_reload_auto_capture_profile_button)
        cf.addRow("Automated pose target", self.calibration_required_samples_spin)
        cf.addRow("Lasers for paired capture", laser_controls_row)
        cf.addRow(self.calibration_camera_count_label)
        cf.addRow(self.calibration_valid_count_label)
        cf.addRow(self.calibration_laser_count_label)
        cf.addRow(self.calibration_axis_count_label)
        cf.addRow(self.calibration_stage_label)
        cf.addRow(self.calibration_instructions_label)

        calculate_group = QGroupBox("Calculate")
        calc_form = QFormLayout(calculate_group)
        calculate_buttons_row = QWidget()
        calculate_buttons_layout = QHBoxLayout(calculate_buttons_row)
        calculate_buttons_layout.setContentsMargins(0, 0, 0, 0)
        calculate_buttons_layout.addWidget(self.calibration_run_camera_button)
        calculate_buttons_layout.addWidget(self.calibration_validate_button)
        calculate_buttons_layout.addWidget(self.calibration_save_button)
        calc_form.addRow(calculate_buttons_row)
        calc_form.addRow(self.calibration_invalid_count_label)
        calc_form.addRow(self.calibration_reprojection_label)
        calc_form.addRow(laser_capture_row)
        calc_form.addRow(axis_capture_row)

        self.laser_calib_capture_button.setVisible(False)
        self.laser_calib_abort_button.setVisible(False)
        self.laser_calib_required_samples_spin.setVisible(False)
        self.calibration_run_laser_button.setVisible(False)
        laser_capture_row.setVisible(False)
        self.axis_calib_capture_button.setVisible(False)
        self.axis_calib_abort_button.setVisible(False)
        self.axis_calib_required_samples_spin.setVisible(False)
        self.calibration_run_axis_button.setVisible(False)
        axis_capture_row.setVisible(False)

        self.calibration_view_mode_combo = QComboBox()
        self.calibration_view_mode_combo.addItems(["Simple", "Advanced"])
        self.calibration_simple_label = QLabel("-")
        self.calibration_simple_label.setWordWrap(True)
        self.calibration_advanced_text = QPlainTextEdit()
        self.calibration_advanced_text.setReadOnly(True)
        self.calibration_report_text = QPlainTextEdit()
        self.calibration_report_text.setReadOnly(True)

        recompute = QGroupBox("Recompute From Raw Images")
        rf = QFormLayout(recompute)
        self.calibration_reload_spectrum_button = QPushButton("Reload Spectrum_dial")
        self.calibration_spectrum_status_label = QLabel("Spectrum_dial: -")
        self.calibration_load_raw_button = QPushButton("Load Calibration Raw Images")
        self.calibration_recompute_button = QPushButton("Recompute Calibration")
        self.calibration_raw_info_label = QLabel("Raw images: -")
        self.calibration_recompute_status_label = QLabel("-")
        self.calibration_recompute_button.setEnabled(False)
        rf.addRow(self.calibration_reload_spectrum_button)
        rf.addRow(self.calibration_spectrum_status_label)
        rf.addRow(self.calibration_load_raw_button)
        rf.addRow(self.calibration_recompute_button)
        rf.addRow(self.calibration_raw_info_label)
        rf.addRow(self.calibration_recompute_status_label)

        layout.addWidget(board)
        layout.addWidget(capture_group)
        layout.addWidget(calculate_group)
        layout.addWidget(recompute)
        layout.addWidget(self.calibration_view_mode_combo)
        layout.addWidget(self.calibration_simple_label)
        layout.addWidget(self.calibration_advanced_text)
        layout.addWidget(self.calibration_report_text, 1)
        return tab

    def _build_esp_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        serial = QGroupBox("Serial")
        sf = QFormLayout(serial)
        self.esp_port_combo = QComboBox()
        self.esp_refresh_ports_button = QPushButton("Refresh")
        self.esp_connect_button = QPushButton("Connect ESP")
        self.esp_disconnect_button = QPushButton("Disconnect ESP")
        self.esp_status_button = QPushButton("STATUS")
        self.esp_status_label = QLabel("Disconnected")
        port_row = QWidget()
        pl = QHBoxLayout(port_row)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.esp_port_combo)
        pl.addWidget(self.esp_refresh_ports_button)
        conn_row = QWidget()
        cl = QHBoxLayout(conn_row)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.esp_connect_button)
        cl.addWidget(self.esp_disconnect_button)
        cl.addWidget(self.esp_status_button)
        sf.addRow("Port", port_row)
        sf.addRow(conn_row)
        sf.addRow("ESP", self.esp_status_label)

        motor = QGroupBox("Motor Test Bench")
        mf = QFormLayout(motor)
        self.esp_microstep_combo = QComboBox()
        self.esp_microstep_combo.addItems(["1", "2", "4", "8", "16"])
        self.esp_microstep_combo.setCurrentText("16")
        self.esp_direction_combo = QComboBox()
        self.esp_direction_combo.addItems(["CW (1)", "CCW (0)"])
        self.esp_pulse_us_spin = QSpinBox()
        self.esp_pulse_us_spin.setRange(10, 5000)
        self.esp_pulse_us_spin.setValue(700)
        self.esp_settle_ms_spin = QSpinBox()
        self.esp_settle_ms_spin.setRange(0, 5000)
        self.esp_settle_ms_spin.setValue(200)
        self.esp_motor_steps_rev_spin = QSpinBox()
        self.esp_motor_steps_rev_spin.setRange(50, 10000)
        self.esp_motor_steps_rev_spin.setValue(200)
        self.esp_step_n_spin = QSpinBox()
        self.esp_step_n_spin.setRange(1, 500000)
        self.esp_step_n_spin.setValue(25)
        self.esp_apply_motor_button = QPushButton("Apply Microstep + Direction")
        self.esp_step_n_button = QPushButton("STEP N")
        self.esp_1rev_cw_button = QPushButton("1 rev CW")
        self.esp_1rev_ccw_button = QPushButton("1 rev CCW")
        self.esp_motor_enable_button = QPushButton("Enable motor")
        self.esp_motor_disable_button = QPushButton("Disable motor")
        self.esp_sleep_on_button = QPushButton("Sleep ON")
        self.esp_sleep_off_button = QPushButton("Sleep OFF")
        self.esp_reset_driver_button = QPushButton("Reset driver")
        row1 = QWidget()
        r1 = QHBoxLayout(row1); r1.setContentsMargins(0, 0, 0, 0)
        r1.addWidget(self.esp_step_n_button); r1.addWidget(self.esp_1rev_cw_button); r1.addWidget(self.esp_1rev_ccw_button)
        row2 = QWidget()
        r2 = QHBoxLayout(row2); r2.setContentsMargins(0, 0, 0, 0)
        r2.addWidget(self.esp_motor_enable_button); r2.addWidget(self.esp_motor_disable_button)
        r2.addWidget(self.esp_sleep_on_button); r2.addWidget(self.esp_sleep_off_button); r2.addWidget(self.esp_reset_driver_button)
        mf.addRow("Microstep", self.esp_microstep_combo)
        mf.addRow("Direction", self.esp_direction_combo)
        mf.addRow("Pulse us", self.esp_pulse_us_spin)
        mf.addRow("Settle ms", self.esp_settle_ms_spin)
        mf.addRow("Steps/rev", self.esp_motor_steps_rev_spin)
        mf.addRow("Step N", self.esp_step_n_spin)
        mf.addRow(self.esp_apply_motor_button)
        mf.addRow(row1)
        advanced_motor_group = self._make_collapsible_group("Advanced Motor Controls", row2, checked=False)

        laser = QGroupBox("Lasers")
        lf = QFormLayout(laser)
        self.esp_lasers_master_toggle = QCheckBox("Both Lasers (priority)")
        self.esp_l1_toggle = QCheckBox("Laser 1")
        self.esp_l2_toggle = QCheckBox("Laser 2")
        self.esp_blink_count_spin = QSpinBox()
        self.esp_blink_count_spin.setRange(1, 20)
        self.esp_blink_count_spin.setValue(3)
        self.esp_blink_delay_spin = QSpinBox()
        self.esp_blink_delay_spin.setRange(50, 2000)
        self.esp_blink_delay_spin.setValue(200)
        self.esp_blink_l1_checkbox = QCheckBox("Blink L1")
        self.esp_blink_l1_checkbox.setChecked(True)
        self.esp_blink_l2_checkbox = QCheckBox("Blink L2")
        self.esp_blink_l2_checkbox.setChecked(True)
        self.esp_blink_button = QPushButton("Blink Test")
        self.esp_buzz_ms_spin = QSpinBox()
        self.esp_buzz_ms_spin.setRange(10, 5000)
        self.esp_buzz_ms_spin.setValue(150)
        self.esp_buzz_button = QPushButton("Buzzer Test")
        self.esp_led_toggle = QCheckBox("LED")
        self.esp_full_test_button = QPushButton("Full Test")
        lrow = QWidget()
        ll = QHBoxLayout(lrow); ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.esp_lasers_master_toggle)
        ll.addWidget(self.esp_l1_toggle)
        ll.addWidget(self.esp_l2_toggle)
        brow = QWidget()
        bl = QHBoxLayout(brow); bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.esp_blink_l1_checkbox); bl.addWidget(self.esp_blink_l2_checkbox)
        bl.addWidget(QLabel("Count")); bl.addWidget(self.esp_blink_count_spin)
        bl.addWidget(QLabel("Delay")); bl.addWidget(self.esp_blink_delay_spin); bl.addWidget(self.esp_blink_button)
        mrow = QWidget()
        ml = QHBoxLayout(mrow); ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(self.esp_buzz_button)
        ml.addWidget(self.esp_led_toggle)
        ml.addWidget(self.esp_full_test_button)
        lf.addRow(lrow)

        advanced_utilities_content = QWidget()
        aul = QFormLayout(advanced_utilities_content)
        aul.setContentsMargins(0, 0, 0, 0)
        aul.addRow(brow)
        aul.addRow("Buzzer ms", self.esp_buzz_ms_spin)
        aul.addRow(mrow)
        advanced_utilities_group = self._make_collapsible_group("Advanced Utilities", advanced_utilities_content, checked=False)

        self.esp_log = QPlainTextEdit()
        self.esp_log.setReadOnly(True)
        self.esp_log.setPlaceholderText("ESP test bench log")

        layout.addWidget(serial)
        layout.addWidget(motor)
        layout.addWidget(advanced_motor_group)
        layout.addWidget(laser)
        layout.addWidget(advanced_utilities_group)
        layout.addWidget(self.esp_log, 1)
        return tab

    def _build_scan_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        load = QGroupBox("Full Calibration Required")
        lf = QFormLayout(load)
        self.scan_load_bundle_button = QPushButton("Load Full Calibration Output")
        self.scan_bundle_status_banner = QLabel("No calibration loaded.")
        self.scan_bundle_status_banner.setWordWrap(True)
        self.scan_bundle_label = QLabel("Loaded calibration: -")
        self.scan_bundle_label.setWordWrap(True)
        self.scan_bundle_cam_label = QLabel("Camera: -")
        self.scan_bundle_laser_label = QLabel("Laser: -")
        self.scan_bundle_axis_label = QLabel("Axis: -")
        self.scan_bundle_meta_label = QLabel("Meta: -")
        self.scan_bundle_meta_label.setWordWrap(True)
        self.scan_bundle_laser_label.setWordWrap(True)
        lf.addRow(self.scan_load_bundle_button)
        lf.addRow(self.scan_bundle_status_banner)
        lf.addRow(self.scan_bundle_label)
        lf.addRow(self.scan_bundle_cam_label)
        lf.addRow(self.scan_bundle_laser_label)
        lf.addRow(self.scan_bundle_axis_label)
        lf.addRow(self.scan_bundle_meta_label)

        setup = QGroupBox("Scan Setup")
        sf = QFormLayout(setup)
        self.scan_resolution_combo = QComboBox()
        for key in ("low", "medium", "high"):
            profile = SCAN_RESOLUTION_PROFILES[key]
            self.scan_resolution_combo.addItem(profile.label, key)
        self.scan_step_test_button = QPushButton("Test 1 Motor Step")
        for btn in (self.scan_step_test_button,):
            btn.setFixedWidth(130)
        self.scan_rotation_deg_spin = QDoubleSpinBox()
        self.scan_rotation_deg_spin.setRange(1.0, 3600.0)
        self.scan_rotation_deg_spin.setValue(360.0)
        self.scan_rotation_deg_spin.setSuffix(" deg")
        self.scan_step_info_label = QLabel("Scan geometry: -")
        self.scan_step_info_label.setWordWrap(True)
        self.scan_step_limit_label = QLabel("Capture plan: -")
        self.scan_step_limit_label.setWordWrap(True)
        self.scan_direction_combo = QComboBox()
        self.scan_direction_combo.addItems(["CW (1)", "CCW (0)"])
        self.scan_use_l1_checkbox = QCheckBox("Use Laser 1")
        self.scan_use_l1_checkbox.setChecked(True)
        self.scan_use_l2_checkbox = QCheckBox("Use Laser 2")
        self.scan_capture_plan_label = QLabel(
            "Every motor position captures two images in order: laser OFF reference, then laser ON."
        )
        self.scan_capture_plan_label.setWordWrap(True)
        test_row = QWidget()
        test_layout = QHBoxLayout(test_row)
        test_layout.setContentsMargins(0, 0, 0, 0)
        test_layout.setSpacing(8)
        test_layout.addWidget(self.scan_step_test_button)
        test_layout.addStretch(1)
        sf.addRow("Scan resolution", self.scan_resolution_combo)
        sf.addRow("Total rotation to capture", self.scan_rotation_deg_spin)
        sf.addRow("Motor direction", self.scan_direction_combo)
        sf.addRow(self.scan_capture_plan_label)
        sf.addRow(self.scan_step_info_label)
        sf.addRow(self.scan_step_limit_label)
        sf.addRow("Motor step test", test_row)
        sf.addRow(self.scan_use_l1_checkbox)
        sf.addRow(self.scan_use_l2_checkbox)

        run = QGroupBox("3D Scan Workflow")
        rf = QFormLayout(run)
        self.scan_lock_status_label = QLabel("Optics profile: -")
        self.scan_start_button = QPushButton("Start Scan")
        self.scan_abort_button = QPushButton("Stop / Abort")
        for btn in (self.scan_start_button, self.scan_abort_button):
            btn.setFixedWidth(140)
        row = QWidget()
        rl = QHBoxLayout(row); rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.scan_start_button); rl.addWidget(self.scan_abort_button)
        rl.addStretch(1)
        self.scan_progress_label = QLabel("Progress: 0%")
        self.scan_step_label = QLabel("Step: 0/0")
        self.scan_status_label = QLabel("Idle")
        rf.addRow(self.scan_lock_status_label)
        rf.addRow(row)
        rf.addRow(self.scan_progress_label)
        rf.addRow(self.scan_step_label)
        rf.addRow(self.scan_status_label)

        self.scan_log = QPlainTextEdit()
        self.scan_log.setReadOnly(True)
        self.scan_log.setPlaceholderText("Pre-flight and scan log")

        layout.addWidget(load)
        layout.addWidget(setup)
        layout.addWidget(run)
        layout.addWidget(self.scan_log, 1)
        return tab

    def _build_dynamic_scan_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        load = QGroupBox("Full Calibration Required")
        lf = QFormLayout(load)
        self.dynamic_load_bundle_button = QPushButton("Load Full Calibration Output")
        self.dynamic_bundle_status_banner = QLabel("No calibration loaded.")
        self.dynamic_bundle_status_banner.setWordWrap(True)
        self.dynamic_bundle_meta_label = QLabel("Dynamic scan uses the same FULL calibration bundle as 3D Scan.")
        self.dynamic_bundle_meta_label.setWordWrap(True)
        lf.addRow(self.dynamic_load_bundle_button)
        lf.addRow(self.dynamic_bundle_status_banner)
        lf.addRow(self.dynamic_bundle_meta_label)

        setup = QGroupBox("Dynamic Scan Setup")
        sf = QFormLayout(setup)
        self.dynamic_total_rotation_deg_spin = QDoubleSpinBox()
        self.dynamic_total_rotation_deg_spin.setRange(1.0, 3600.0)
        self.dynamic_total_rotation_deg_spin.setValue(360.0)
        self.dynamic_total_rotation_deg_spin.setSuffix(" deg")
        self.dynamic_direction_combo = QComboBox()
        self.dynamic_direction_combo.addItems(["CW (1)", "CCW (0)"])
        self.dynamic_use_l1_checkbox = QCheckBox("Use Laser 1")
        self.dynamic_use_l1_checkbox.setChecked(True)
        self.dynamic_use_l2_checkbox = QCheckBox("Use Laser 2")
        self.dynamic_stddev_threshold_spin = QSpinBox()
        self.dynamic_stddev_threshold_spin.setRange(1, 50000)
        self.dynamic_stddev_threshold_spin.setValue(80)
        self.dynamic_stddev_threshold_spin.setSuffix(" pts")
        self.dynamic_window_spin = QSpinBox()
        self.dynamic_window_spin.setRange(3, 20)
        self.dynamic_window_spin.setValue(5)
        self.dynamic_medium_promote_spin = QSpinBox()
        self.dynamic_medium_promote_spin.setRange(1, 100)
        self.dynamic_medium_promote_spin.setValue(5)
        self.dynamic_low_promote_spin = QSpinBox()
        self.dynamic_low_promote_spin.setRange(2, 200)
        self.dynamic_low_promote_spin.setValue(12)
        self.dynamic_min_points_spin = QSpinBox()
        self.dynamic_min_points_spin.setRange(1, 10000)
        self.dynamic_min_points_spin.setValue(20)
        self.dynamic_export_xyz_checkbox = QCheckBox("Export XYZ in addition to PLY")
        self.dynamic_save_debug_checkbox = QCheckBox("Save stripe debug images")
        self.dynamic_save_debug_checkbox.setChecked(True)
        self.dynamic_voxel_mm_spin = QDoubleSpinBox()
        self.dynamic_voxel_mm_spin.setRange(0.0, 5.0)
        self.dynamic_voxel_mm_spin.setSingleStep(0.05)
        self.dynamic_voxel_mm_spin.setValue(0.0)
        self.dynamic_voxel_mm_spin.setSuffix(" mm")
        self.dynamic_profile_plan_label = QLabel("Adaptive ladder: -")
        self.dynamic_profile_plan_label.setWordWrap(True)
        self.dynamic_extraction_ref_label = QLabel(
            "Stripe extraction uses the current tuning from the 3D Calculation tab."
        )
        self.dynamic_extraction_ref_label.setWordWrap(True)
        sf.addRow("Total rotation to capture", self.dynamic_total_rotation_deg_spin)
        sf.addRow("Motor direction", self.dynamic_direction_combo)
        sf.addRow(self.dynamic_use_l1_checkbox)
        sf.addRow(self.dynamic_use_l2_checkbox)
        sf.addRow("Stddev threshold", self.dynamic_stddev_threshold_spin)
        sf.addRow("Lookback poses", self.dynamic_window_spin)
        sf.addRow("Promote to medium after", self.dynamic_medium_promote_spin)
        sf.addRow("Promote to low after", self.dynamic_low_promote_spin)
        sf.addRow("Minimum points per pose", self.dynamic_min_points_spin)
        sf.addRow("Voxel size", self.dynamic_voxel_mm_spin)
        sf.addRow(self.dynamic_export_xyz_checkbox)
        sf.addRow(self.dynamic_save_debug_checkbox)
        sf.addRow(self.dynamic_profile_plan_label)
        sf.addRow(self.dynamic_extraction_ref_label)

        run = QGroupBox("Dynamic Scan Workflow")
        rf = QFormLayout(run)
        self.dynamic_lock_status_label = QLabel("Optics profile: -")
        self.dynamic_start_button = QPushButton("Start Dynamic Scan")
        self.dynamic_abort_button = QPushButton("Stop / Abort")
        for btn in (self.dynamic_start_button, self.dynamic_abort_button):
            btn.setFixedWidth(160)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.dynamic_start_button)
        rl.addWidget(self.dynamic_abort_button)
        rl.addStretch(1)
        self.dynamic_progress_label = QLabel("Progress: 0%")
        self.dynamic_step_label = QLabel("Pose: 0")
        self.dynamic_status_label = QLabel("Idle")
        self.dynamic_profile_label = QLabel("Active profile: high")
        self.dynamic_stats_label = QLabel("Adaptive stats: -")
        self.dynamic_stats_label.setWordWrap(True)
        rf.addRow(self.dynamic_lock_status_label)
        rf.addRow(row)
        rf.addRow(self.dynamic_progress_label)
        rf.addRow(self.dynamic_step_label)
        rf.addRow(self.dynamic_profile_label)
        rf.addRow(self.dynamic_stats_label)
        rf.addRow(self.dynamic_status_label)

        self.dynamic_log = QPlainTextEdit()
        self.dynamic_log.setReadOnly(True)
        self.dynamic_log.setPlaceholderText("Dynamic scan and live point extraction log")

        layout.addWidget(load)
        layout.addWidget(setup)
        layout.addWidget(run)
        layout.addWidget(self.dynamic_log, 1)
        return tab

    def _build_calculation_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        src = QGroupBox("Load Scan Folder")
        sf = QFormLayout(src)
        self.calc_scan_dir_input = QLineEdit(str(scans_root()))
        self.calc_scan_browse_button = QPushButton("Browse Scan Folder")
        self.calc_scan_load_button = QPushButton("Load Scan")
        self.calc_scan_json_label = QLabel("scan.json: -")
        self.calc_scan_summary_label = QLabel("Scan summary: -")
        self.calc_scan_summary_label.setWordWrap(True)
        self.calc_calibration_label = QLabel("Calibration: -")
        self.calc_calibration_label.setWordWrap(True)
        self.calc_status_banner = QLabel("Load scan dataset to start.")
        self.calc_status_banner.setWordWrap(True)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.calc_scan_dir_input)
        rl.addWidget(self.calc_scan_browse_button)
        rl.addWidget(self.calc_scan_load_button)
        sf.addRow("Dataset", row)
        sf.addRow(self.calc_scan_json_label)
        sf.addRow(self.calc_scan_summary_label)
        sf.addRow(self.calc_calibration_label)
        sf.addRow(self.calc_status_banner)

        preview = QGroupBox("Preview Stripe Extraction")
        pf = QFormLayout(preview)
        self.calc_preview_frame_index_spin = QSpinBox()
        self.calc_preview_frame_index_spin.setRange(0, 1000000)
        self.calc_threshold_scale_spin = QDoubleSpinBox()
        self.calc_threshold_scale_spin.setRange(0.2, 2.0)
        self.calc_threshold_scale_spin.setSingleStep(0.05)
        self.calc_threshold_scale_spin.setValue(0.9)
        self.calc_percentile_spin = QDoubleSpinBox()
        self.calc_percentile_spin.setRange(80.0, 99.9)
        self.calc_percentile_spin.setSingleStep(0.1)
        self.calc_percentile_spin.setValue(97.0)
        self.calc_min_area_spin = QSpinBox()
        self.calc_min_area_spin.setRange(5, 5000)
        self.calc_min_area_spin.setValue(90)
        self.calc_bottom_ignore_spin = QDoubleSpinBox()
        self.calc_bottom_ignore_spin.setRange(0.0, 0.8)
        self.calc_bottom_ignore_spin.setSingleStep(0.01)
        self.calc_bottom_ignore_spin.setValue(0.25)
        self.calc_jump_threshold_spin = QDoubleSpinBox()
        self.calc_jump_threshold_spin.setRange(1.0, 80.0)
        self.calc_jump_threshold_spin.setSingleStep(1.0)
        self.calc_jump_threshold_spin.setValue(14.0)
        self.calc_preview_button = QPushButton("Preview Extraction")
        self.calc_apply_config_button = QPushButton("Save Extraction Config to scan.json")
        c_row = QWidget()
        cl = QHBoxLayout(c_row)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.calc_preview_button)
        cl.addWidget(self.calc_apply_config_button)
        self.calc_preview_label = QLabel("Preview: -")
        self.calc_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.calc_preview_label.setMinimumHeight(260)
        self.calc_preview_metrics = QPlainTextEdit()
        self.calc_preview_metrics.setReadOnly(True)
        self.calc_preview_metrics.setMaximumBlockCount(200)
        pf.addRow("Frame index", self.calc_preview_frame_index_spin)
        pf.addRow("Threshold scale", self.calc_threshold_scale_spin)
        pf.addRow("Intensity percentile", self.calc_percentile_spin)
        pf.addRow("Min component area", self.calc_min_area_spin)
        pf.addRow("Bottom ignore fraction", self.calc_bottom_ignore_spin)
        pf.addRow("Jump threshold px", self.calc_jump_threshold_spin)
        pf.addRow(c_row)
        pf.addRow(self.calc_preview_label)
        pf.addRow(self.calc_preview_metrics)

        calc = QGroupBox("Compute Point Cloud")
        cf = QFormLayout(calc)
        self.calc_flip_rotation_checkbox = QCheckBox("Flip rotation direction")
        self.calc_export_xyz_checkbox = QCheckBox("Export XYZ in addition to PLY")
        self.calc_save_debug_checkbox = QCheckBox("Save Debug Stage Images")
        self.calc_save_debug_checkbox.setChecked(True)
        self.calc_delete_raw_checkbox = QCheckBox("Delete raw images after export")
        self.calc_voxel_mm_spin = QDoubleSpinBox()
        self.calc_voxel_mm_spin.setRange(0.0, 5.0)
        self.calc_voxel_mm_spin.setSingleStep(0.05)
        self.calc_voxel_mm_spin.setValue(0.0)
        self.calc_voxel_mm_spin.setSuffix(" mm")
        self.calc_compute_button = QPushButton("Compute Point Cloud")
        self.calc_save_partial_button = QPushButton("Save Partial Output")
        self.calc_progress_label = QLabel("Progress: 0%")
        self.calc_compute_status = QLabel("Status: idle")
        self.calc_compute_status.setWordWrap(True)
        self.calc_log = QPlainTextEdit()
        self.calc_log.setReadOnly(True)
        self.calc_log.setPlaceholderText("Calculation log")
        cf.addRow(self.calc_flip_rotation_checkbox)
        cf.addRow(self.calc_export_xyz_checkbox)
        cf.addRow(self.calc_save_debug_checkbox)
        cf.addRow(self.calc_delete_raw_checkbox)
        cf.addRow("Voxel size", self.calc_voxel_mm_spin)
        cf.addRow(self.calc_compute_button)
        cf.addRow(self.calc_save_partial_button)
        cf.addRow(self.calc_progress_label)
        cf.addRow(self.calc_compute_status)
        cf.addRow(self.calc_log)

        layout.addWidget(src)
        layout.addWidget(preview)
        layout.addWidget(calc, 1)
        return tab

    def _current_theme_palette(self) -> dict[str, str]:
        return self._THEME_ACCENTS.get(self._theme_name, self._THEME_ACCENTS["dark"])

    def _apply_theme(self, theme_name: str) -> None:
        self._theme_name = "light" if str(theme_name).strip().lower() == "light" else "dark"
        self.setStyleSheet(self._LIGHT_THEME_QSS if self._theme_name == "light" else self._DARK_THEME_QSS)
        palette = self._current_theme_palette()
        self.title_label.setStyleSheet(f"font-size:16px; font-weight:700; color:{palette['title']};")
        self.mode_badge.setStyleSheet(f"font-size:12px; color:{palette['muted']};")
        preview_style = (
            "background:{bg};color:{fg};border:1px solid {border};border-radius:10px;".format(
                bg=palette["preview_bg"],
                fg=palette["preview_fg"],
                border=palette["preview_border"],
            )
        )
        self.main_preview_label.setStyleSheet(preview_style)
        self.calc_preview_label.setStyleSheet(preview_style)
        if self.preview_window is not None:
            self.preview_window.apply_theme(palette)
        self._update_header()

    def _on_theme_changed(self, _value: str) -> None:
        theme_name = str(self.theme_combo.currentData() or "dark")
        self._apply_theme(theme_name)
        if not self._loading_prefs:
            self._save_prefs()

    def _bind_events(self) -> None:
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        self.connect_button.clicked.connect(self._connect_camera)
        self.disconnect_button.clicked.connect(self._disconnect_camera)
        self.remote_refresh_button.clicked.connect(self._refresh_remote_status)
        self.capture_button.clicked.connect(self._capture_frame)
        self.capture_shortcut.activated.connect(self._capture_frame)
        self.image_format_combo.currentTextChanged.connect(self._on_image_format_changed)

        self.remote_zoom_apply.clicked.connect(self._apply_remote_zoom)
        self.remote_zoom_06_button.clicked.connect(lambda: self._apply_remote_zoom_value(0.6))
        self.remote_zoom_10_button.clicked.connect(lambda: self._apply_remote_zoom_value(1.0))
        self.remote_zoom_20_button.clicked.connect(lambda: self._apply_remote_zoom_value(2.0))
        self.open_preview_button.clicked.connect(self._open_live_preview)
        self.remote_af_once_button.clicked.connect(lambda: self._remote_cmd(self.camera.remote_focus_af_once))
        self.main_preview_label.normalizedClicked.connect(self._on_preview_clicked)
        self.remote_exposure_apply.clicked.connect(
            lambda: self._remote_cmd(lambda: self.camera.remote_set_exposure_offset(self.remote_exposure_offset_spin.value()))
        )
        self.remote_capture_quality_apply.clicked.connect(
            lambda: self._remote_cmd(
                lambda: self.camera.remote_set_capture_quality(self.remote_capture_quality_spin.value())
            )
        )
        self.remote_apply_preset_button.clicked.connect(lambda: self._remote_cmd(self.camera.remote_apply_laser_preset))

        self.calibration_start_session_button.clicked.connect(self._start_calibration_session)
        self.calibration_abort_button.clicked.connect(self._abort_calibration_phase)
        self.calibration_capture_button.clicked.connect(self._capture_calibration_frame_with_delay)
        self.calibration_run_camera_button.clicked.connect(self._run_shared_calibration)
        self.calibration_validate_button.clicked.connect(self._validate_calibration)
        self.calibration_save_button.clicked.connect(self._save_calibration_bundle)
        self.calibration_reload_spectrum_button.clicked.connect(self._reload_spectrum_dial)
        self.calibration_reload_auto_capture_profile_button.clicked.connect(self._reload_calibration_auto_capture_profile)
        self.calibration_load_raw_button.clicked.connect(self._load_calibration_raw_images)
        self.calibration_recompute_button.clicked.connect(self._recompute_calibration_from_raw)
        self.calibration_view_mode_combo.currentTextChanged.connect(self._update_calib_views)

        self.esp_refresh_ports_button.clicked.connect(self._refresh_esp_ports)
        self.esp_connect_button.clicked.connect(self._connect_esp)
        self.esp_disconnect_button.clicked.connect(self._disconnect_esp)
        self.esp_status_button.clicked.connect(lambda: self._queue_esp("STATUS", self.esp.status))
        self.esp_apply_motor_button.clicked.connect(self._queue_apply_motor)
        self.esp_step_n_button.clicked.connect(self._queue_step_n)
        self.esp_1rev_cw_button.clicked.connect(lambda: self._queue_1rev(1))
        self.esp_1rev_ccw_button.clicked.connect(lambda: self._queue_1rev(0))
        self.esp_motor_enable_button.clicked.connect(lambda: self._queue_esp("Enable motor", lambda: self.esp.enable_motor(True)))
        self.esp_motor_disable_button.clicked.connect(lambda: self._queue_esp("Disable motor", lambda: self.esp.enable_motor(False)))
        self.esp_sleep_on_button.clicked.connect(lambda: self._queue_esp("Sleep on", lambda: self.esp.sleep_motor(True)))
        self.esp_sleep_off_button.clicked.connect(lambda: self._queue_esp("Sleep off", lambda: self.esp.sleep_motor(False)))
        self.esp_reset_driver_button.clicked.connect(lambda: self._queue_esp("Reset driver", self.esp.reset_driver))
        self.esp_lasers_master_toggle.toggled.connect(self._on_lasers_master_toggled)
        self.esp_l1_toggle.toggled.connect(lambda state: self._on_laser_toggle_changed(1, state))
        self.esp_l2_toggle.toggled.connect(lambda state: self._on_laser_toggle_changed(2, state))
        self.esp_blink_button.clicked.connect(self._queue_blink_test)
        self.esp_buzz_button.clicked.connect(lambda: self._queue_esp("Buzzer", lambda: self.esp.buzz(self.esp_buzz_ms_spin.value())))
        self.esp_led_toggle.toggled.connect(self._on_led_toggled)
        self.esp_full_test_button.clicked.connect(self._queue_full_test)

        self.scan_load_bundle_button.clicked.connect(self._load_scan_bundle)
        self.scan_start_button.clicked.connect(self._start_scan)
        self.scan_abort_button.clicked.connect(self._abort_scan)
        self.scan_resolution_combo.currentIndexChanged.connect(lambda _v: self._refresh_scan_setup_info())
        self.scan_rotation_deg_spin.valueChanged.connect(lambda _v: self._refresh_scan_setup_info())
        self.scan_step_test_button.clicked.connect(self._queue_scan_step_test)
        self.dynamic_load_bundle_button.clicked.connect(self._load_scan_bundle)
        self.dynamic_start_button.clicked.connect(self._start_dynamic_scan)
        self.dynamic_abort_button.clicked.connect(self._abort_dynamic_scan)
        self.dynamic_total_rotation_deg_spin.valueChanged.connect(lambda _v: self._refresh_dynamic_scan_setup_info())
        self.dynamic_window_spin.valueChanged.connect(lambda _v: self._refresh_dynamic_scan_setup_info())
        self.dynamic_medium_promote_spin.valueChanged.connect(lambda _v: self._refresh_dynamic_scan_setup_info())
        self.dynamic_low_promote_spin.valueChanged.connect(lambda _v: self._refresh_dynamic_scan_setup_info())

        self.calc_scan_browse_button.clicked.connect(self._choose_calc_scan_dir)
        self.calc_scan_load_button.clicked.connect(self._load_calc_scan_dataset)
        self.calc_preview_button.clicked.connect(self._preview_stripe_extraction)
        self.calc_apply_config_button.clicked.connect(self._save_extraction_config_to_scan)
        self.calc_compute_button.clicked.connect(self._compute_point_cloud_from_loaded_scan)
        self.calc_save_partial_button.clicked.connect(self._save_partial_point_cloud_output)
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _load_prefs(self) -> None:
        self._loading_prefs = True
        theme_name = str(self.settings.value("theme", "dark") or "dark").strip().lower()
        theme_idx = self.theme_combo.findData(theme_name)
        self.theme_combo.setCurrentIndex(theme_idx if theme_idx >= 0 else self.theme_combo.findData("dark"))
        self._apply_theme(theme_name)
        self.source_combo.setCurrentText(str(self.settings.value("source_type", "IP Camera URL")))
        self.ip_url_input.setText(str(self.settings.value("ip_url", "http://192.168.1.64:8088")))
        self.image_format_combo.setCurrentText(str(self.settings.value("image_format", "png")))
        self.auto_increment_checkbox.setChecked(str(self.settings.value("auto_increment", "true")).lower() == "true")
        self.rotate_capture_checkbox.setChecked(str(self.settings.value("rotate_capture", "true")).lower() == "true")
        self.remote_capture_quality_spin.setValue(int(self.settings.value("remote_capture_quality", 95)))
        self.calibration_output_name_input.setText(
            str(self.settings.value("calibration_output_name", "my_full_calibration"))
        )
        self.axis_calib_required_samples_spin.setValue(int(self.settings.value("axis_required_samples", 12)))
        scan_resolution = str(self.settings.value("scan_resolution", "medium") or "medium").strip().lower()
        idx = self.scan_resolution_combo.findData(scan_resolution)
        self.scan_resolution_combo.setCurrentIndex(idx if idx >= 0 else self.scan_resolution_combo.findData("medium"))
        self.dynamic_total_rotation_deg_spin.setValue(float(self.settings.value("dynamic_rotation_deg", 360.0)))
        self.dynamic_stddev_threshold_spin.setValue(int(self.settings.value("dynamic_stddev_threshold", 80)))
        self.dynamic_window_spin.setValue(int(self.settings.value("dynamic_window", 5)))
        self.dynamic_medium_promote_spin.setValue(int(self.settings.value("dynamic_promote_medium", 5)))
        self.dynamic_low_promote_spin.setValue(int(self.settings.value("dynamic_promote_low", 12)))
        self.dynamic_min_points_spin.setValue(int(self.settings.value("dynamic_min_points", 20)))
        self._refresh_scan_setup_info()
        self._refresh_dynamic_scan_setup_info()
        self._loading_prefs = False

    def _save_prefs(self) -> None:
        self.settings.setValue("source_type", self.source_combo.currentText())
        self.settings.setValue("ip_url", self.ip_url_input.text().strip())
        self.settings.setValue("image_format", self.image_format_combo.currentText())
        self.settings.setValue("auto_increment", str(self.auto_increment_checkbox.isChecked()).lower())
        self.settings.setValue("rotate_capture", str(self.rotate_capture_checkbox.isChecked()).lower())
        self.settings.setValue("remote_capture_quality", int(self.remote_capture_quality_spin.value()))
        self.settings.setValue("calibration_output_name", self.calibration_output_name_input.text().strip())
        self.settings.setValue("axis_required_samples", int(self.axis_calib_required_samples_spin.value()))
        self.settings.setValue("scan_resolution", self._selected_scan_resolution_profile().key)
        self.settings.setValue("theme", self._theme_name)
        self.settings.setValue("dynamic_rotation_deg", float(self.dynamic_total_rotation_deg_spin.value()))
        self.settings.setValue("dynamic_stddev_threshold", int(self.dynamic_stddev_threshold_spin.value()))
        self.settings.setValue("dynamic_window", int(self.dynamic_window_spin.value()))
        self.settings.setValue("dynamic_promote_medium", int(self.dynamic_medium_promote_spin.value()))
        self.settings.setValue("dynamic_promote_low", int(self.dynamic_low_promote_spin.value()))
        self.settings.setValue("dynamic_min_points", int(self.dynamic_min_points_spin.value()))
        self.settings.sync()

    def _on_source_changed(self, value: str) -> None:
        self.ip_url_input.setEnabled(value == "IP Camera URL")

    def _append_camera_log(self, text: str) -> None:
        if QThread.currentThread() is not self.thread():
            self.camera_log_requested.emit(text)
            return
        self._append_camera_log_ui(text)

    def _append_camera_log_ui(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.camera_log_lines.append(f"[{stamp}] [CAMERA] {text}")
        self.camera_log_lines = self.camera_log_lines[-1000:]
        joined = "\n".join(self.camera_log_lines)
        self._set_log_text(self.camera_command_log, joined, auto_scroll=self.camera_log_autoscroll_button.isChecked())
        if self.preview_window is not None:
            self.preview_window.set_log_text(joined)

    def _append_calc_log(self, text: str) -> None:
        if QThread.currentThread() is not self.thread():
            self.calc_log_requested.emit(text)
            return
        self._append_calc_log_ui(text)

    def _append_calc_log_ui(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.calc_log_lines.append(f"[{stamp}] {text}")
        self.calc_log_lines = self.calc_log_lines[-300:]
        self._set_log_text(self.calc_log, "\n".join(self.calc_log_lines), auto_scroll=True)
        self._append_master_log_ui("CALC", text)

    def _append_master_log_ui(self, channel: str, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.camera_log_lines.append(f"[{stamp}] [{channel}] {text}")
        self.camera_log_lines = self.camera_log_lines[-1000:]
        joined = "\n".join(self.camera_log_lines)
        self._set_log_text(self.camera_command_log, joined, auto_scroll=self.camera_log_autoscroll_button.isChecked())
        if self.preview_window is not None:
            self.preview_window.set_log_text(joined)

    @staticmethod
    def _set_log_text(widget: QPlainTextEdit, text: str, *, auto_scroll: bool) -> None:
        widget.setPlainText(text)
        if auto_scroll:
            widget.moveCursor(QTextCursor.MoveOperation.End)
            widget.ensureCursorVisible()
            sb = widget.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _update_camera_log_autoscroll_button(self) -> None:
        icon = self.style().standardIcon(
            QStyle.StandardPixmap.SP_ArrowDown
            if self.camera_log_autoscroll_button.isChecked()
            else QStyle.StandardPixmap.SP_TitleBarShadeButton
        )
        self.camera_log_autoscroll_button.setIcon(icon)
        self.camera_log_autoscroll_button.setText("")
        if self.camera_log_autoscroll_button.isChecked() and hasattr(self, "camera_command_log"):
            self._set_log_text(self.camera_command_log, "\n".join(self.camera_log_lines), auto_scroll=True)

    def _choose_calc_scan_dir(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select scan folder", str(scans_root()))
        if not p:
            return
        self.calc_scan_dir_input.setText(p)

    def _load_calibration_payload_file(self, path: Path) -> tuple[Optional[dict[str, Any]], str]:
        if not path.exists():
            return None, f"Calibration file not found: {path}"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return None, f"Failed to parse calibration file: {exc}"
        if not isinstance(payload, dict):
            return None, "Calibration JSON is invalid."
        return payload, ""

    def _detect_calibration_for_scan(self, scan_data: dict[str, Any], scan_json_path: Path) -> tuple[Optional[Path], str]:
        ref = scan_data.get("calibration_ref") or {}
        candidates: list[Path] = []
        ref_json = str(ref.get("calibration_json_path") or "").strip()
        if ref_json:
            p = Path(ref_json)
            if not p.is_absolute():
                p = datasets_root() / p
            candidates.append(p)
        ref_folder = str(ref.get("calibration_folder") or "").strip()
        if ref_folder:
            p = Path(ref_folder)
            if not p.is_absolute():
                p = datasets_root() / p
            candidates.append(p / "calibration.json")
        ref_path = str(ref.get("path") or "").strip()
        if ref_path:
            p = Path(ref_path)
            candidates.append(p if p.name.lower() == "calibration.json" else (p / "calibration.json"))

        for cand in candidates:
            if cand.exists():
                return cand, ""

        # Fallback: search near dataset and project calibration root.
        local_candidates = list(scan_json_path.parent.glob("**/calibration.json"))
        if local_candidates:
            return local_candidates[0], ""
        root_candidates = list(calibration_root().glob("**/calibration.json"))
        if root_candidates:
            return root_candidates[0], ""
        return None, "Calibration auto-detection failed."

    def _load_calc_scan_dataset(self) -> None:
        selected = Path(self.calc_scan_dir_input.text().strip())
        if not str(selected):
            self.calc_status_banner.setText("Pick a scan folder first.")
            return
        scan_json_path = discover_scan_json(selected)
        if scan_json_path is None:
            self.calc_status_banner.setText("Could not find scan.json in selected directory.")
            self.statusBar().showMessage("scan.json not found.", 4000)
            return
        scan_data, err = load_scan_data(scan_json_path)
        if scan_data is None:
            self.calc_status_banner.setText(err)
            self.statusBar().showMessage(err, 5000)
            return
        frame_list = scan_data.get("frame_list") or []
        if not isinstance(frame_list, list) or not frame_list:
            self.calc_status_banner.setText("scan.json has no frame_list.")
            self.statusBar().showMessage("scan.json has no frame_list.", 4000)
            return

        calibration_path, detect_err = self._detect_calibration_for_scan(scan_data, scan_json_path)
        calibration_payload: Optional[dict[str, Any]] = None
        if calibration_path is not None:
            calibration_payload, parse_err = self._load_calibration_payload_file(calibration_path)
            if calibration_payload is None:
                detect_err = parse_err
        if calibration_payload is None:
            picked, _ = QFileDialog.getOpenFileName(
                self,
                "Select calibration.json",
                str(calibration_root()),
                "Calibration JSON (*.json)",
            )
            if not picked:
                self.calc_status_banner.setText(
                    "Calibration not loaded. Point cloud compute is disabled until calibration is selected."
                )
                self.statusBar().showMessage(detect_err or "Calibration not loaded.", 4500)
                self.calc_scan_json_path = scan_json_path
                self.calc_scan_data = scan_data
                self.calc_calibration_path = None
                self.calc_calibration_payload = None
                self._update_calc_controls()
                return
            calibration_path = Path(picked)
            calibration_payload, parse_err = self._load_calibration_payload_file(calibration_path)
            if calibration_payload is None:
                self.statusBar().showMessage(parse_err, 5000)
                self.calc_status_banner.setText(parse_err)
                self._update_calc_controls()
                return

        self.calc_scan_json_path = scan_json_path
        self.calc_scan_data = scan_data
        self.calc_calibration_path = calibration_path
        self.calc_calibration_payload = calibration_payload

        self.calc_scan_json_label.setText(f"scan.json: {scan_json_path}")
        self.calc_scan_summary_label.setText(
            f"frames={len(frame_list)}, completed={bool(scan_data.get('completed', False))}, "
            f"images_dir={(scan_json_path.parent / 'images')}"
        )
        self.calc_preview_frame_index_spin.setMaximum(max(0, len(frame_list) - 1))
        self.calc_preview_frame_index_spin.setValue(0)
        self._apply_extraction_config_to_ui(
            StripeExtractionConfig.from_dict(scan_data.get("extraction_config"))
        )

        if isinstance(calibration_payload, dict):
            valid, reason, warnings = self._validate_loaded_full_bundle(calibration_payload)
            self.calc_calibration_label.setText(
                f"Calibration: {calibration_path}\nvalid_full={valid}, reason={'-' if valid else reason}"
            )
            if valid:
                warning_text = (" warnings: " + "; ".join(warnings)) if warnings else ""
                self.calc_status_banner.setText(f"Dataset ready for calculation.{warning_text}")
            else:
                self.calc_status_banner.setText(f"Calibration invalid: {reason}")
        else:
            self.calc_calibration_label.setText("Calibration: -")
            self.calc_status_banner.setText("Calibration missing.")
        self._append_calc_log(f"Loaded dataset: {scan_json_path}")
        self._update_calc_controls()

    def _build_extraction_config_from_ui(self) -> StripeExtractionConfig:
        return StripeExtractionConfig(
            threshold_scale=float(self.calc_threshold_scale_spin.value()),
            intensity_percentile=float(self.calc_percentile_spin.value()),
            min_component_area=int(self.calc_min_area_spin.value()),
            bottom_ignore_frac=float(self.calc_bottom_ignore_spin.value()),
            jump_threshold_px=float(self.calc_jump_threshold_spin.value()),
        )

    def _apply_extraction_config_to_ui(self, cfg: StripeExtractionConfig) -> None:
        self.calc_threshold_scale_spin.setValue(float(cfg.threshold_scale))
        self.calc_percentile_spin.setValue(float(cfg.intensity_percentile))
        self.calc_min_area_spin.setValue(int(cfg.min_component_area))
        self.calc_bottom_ignore_spin.setValue(float(cfg.bottom_ignore_frac))
        self.calc_jump_threshold_spin.setValue(float(cfg.jump_threshold_px))

    def _preview_stripe_extraction(self) -> None:
        if self.calc_scan_json_path is None or self.calc_scan_data is None:
            self.statusBar().showMessage("Load scan dataset first.", 3500)
            return
        frame_list = self.calc_scan_data.get("frame_list") or []
        if not frame_list:
            self.statusBar().showMessage("No frames found in scan.json.", 3500)
            return
        index = int(np.clip(self.calc_preview_frame_index_spin.value(), 0, len(frame_list) - 1))
        entry = frame_list[index]
        on_path, off_path = resolve_frame_paths(self.calc_scan_json_path, entry)
        if on_path is None or not on_path.exists():
            self.statusBar().showMessage("Selected frame image is missing.", 4000)
            return
        on_img = cv2.imread(str(on_path), cv2.IMREAD_COLOR)
        off_img = cv2.imread(str(off_path), cv2.IMREAD_COLOR) if off_path is not None and off_path.exists() else None
        if on_img is None:
            self.statusBar().showMessage("Failed to decode selected frame image.", 4000)
            return
        points, debug, metrics = extract_stripe_points(on_img, self._build_extraction_config_from_ui(), off_img)
        overlay = debug.get("overlay", on_img)
        self.calc_preview_label.setPixmap(QPixmap.fromImage(frame_to_qimage(overlay)).scaled(
            self.calc_preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))
        self.calc_preview_metrics.setPlainText(json.dumps(metrics, indent=2))
        self._append_calc_log(
            f"Preview frame {index}: points={len(points)}, success={bool(metrics.get('success', False))}, mode={metrics.get('mode')}"
        )

    def _save_extraction_config_to_scan(self) -> None:
        if self.calc_scan_json_path is None or self.calc_scan_data is None:
            self.statusBar().showMessage("Load scan dataset first.", 3500)
            return
        self.calc_scan_data["extraction_config"] = self._build_extraction_config_from_ui().to_dict()
        self.calc_scan_json_path.write_text(json.dumps(self.calc_scan_data, indent=2), encoding="utf-8")
        self.statusBar().showMessage("Saved extraction config into scan.json.", 2500)
        self._append_calc_log("Saved extraction config to scan.json")

    def _compute_point_cloud_from_loaded_scan(self) -> None:
        if self.scan_mode != "idle":
            self.statusBar().showMessage("Wait for current scan/calc job to finish.", 3500)
            return
        if self.calc_scan_json_path is None or self.calc_scan_data is None:
            self.statusBar().showMessage("Load scan dataset first.", 3500)
            return
        if self.calc_calibration_path is not None:
            latest_payload, latest_err = self._load_calibration_payload_file(self.calc_calibration_path)
            if latest_payload is None:
                self.statusBar().showMessage(f"Calibration reload failed: {latest_err}", 4500)
                return
            self.calc_calibration_payload = latest_payload
        if self.calc_calibration_payload is None:
            self.statusBar().showMessage("Load full calibration first.", 3500)
            return

        valid, reason, _ = self._validate_loaded_full_bundle(self.calc_calibration_payload)
        if not valid:
            self.statusBar().showMessage(f"Calibration invalid: {reason}", 4500)
            return

        extraction_cfg = self._build_extraction_config_from_ui()
        self.calc_scan_data["extraction_config"] = extraction_cfg.to_dict()
        self.calc_scan_json_path.write_text(json.dumps(self.calc_scan_data, indent=2), encoding="utf-8")
        self._pointcloud_partial_save_requested.clear()

        options = PointCloudOptions(
            extraction_config=extraction_cfg,
            export_xyz=self.calc_export_xyz_checkbox.isChecked(),
            save_stripe_debug=self.calc_save_debug_checkbox.isChecked(),
            voxel_size_mm=float(self.calc_voxel_mm_spin.value()),
            delete_raw_images_after_export=self.calc_delete_raw_checkbox.isChecked(),
            flip_rotation_direction=self.calc_flip_rotation_checkbox.isChecked(),
        )

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            result = generate_point_cloud(
                scan_json_path=self.calc_scan_json_path or Path("."),
                calibration_payload=self.calc_calibration_payload or {},
                options=options,
                cancel_token=cancel_token,
                partial_save_requested=self._pointcloud_partial_save_requested.is_set,
                progress=lambda done, total, message: (
                    progress_cb({"done": int(done), "total": int(total), "message": str(message)}) if progress_cb else None
                ),
            )
            return {
                "success": result.success,
                "message": result.message,
                "outputs_dir": str(result.outputs_dir) if result.outputs_dir else "",
                "report": result.report or {},
                "partial_saved": bool(getattr(result, "partial_saved", False)),
            }

        self.scan_mode = "pointcloud"
        self.calc_compute_status.setText("Status: running point cloud computation...")
        self.calc_progress_label.setText("Progress: 0%")
        self._append_calc_log("Point cloud compute started.")
        self._refresh_controls()
        self._update_header()

        def _on_progress(payload: Any) -> None:
            if not isinstance(payload, dict):
                return
            done = int(payload.get("done", 0))
            total = int(payload.get("total", 0))
            message = str(payload.get("message", ""))
            pct = int(round((done / max(1, total)) * 100.0))
            self.calc_progress_label.setText(f"Progress: {pct}%")
            self.calc_compute_status.setText(f"Status: processing frame {done}/{max(1, total)}")
            if message:
                self._append_calc_log(message)

        def _on_result(result: Any) -> None:
            if not isinstance(result, dict):
                result = {"success": False, "message": "Invalid point cloud worker result."}
            self._pointcloud_partial_save_requested.clear()
            self.scan_mode = "idle"
            if result.get("partial_saved"):
                self.calc_compute_status.setText("Status: partial output saved")
            else:
                self.calc_compute_status.setText(
                    "Status: complete" if result.get("success") else "Status: failed"
                )
            self.statusBar().showMessage(str(result.get("message", "")), 6000)
            outputs_dir = str(result.get("outputs_dir", "") or "")
            report = result.get("report") if isinstance(result.get("report"), dict) else {}
            if (result.get("success") or result.get("partial_saved")) and outputs_dir:
                self._append_calc_log(
                    f"{'Partial' if result.get('partial_saved') else 'Point cloud'} outputs: {outputs_dir}"
                )
                if isinstance(report, dict):
                    filt = report.get("filtering") if isinstance(report.get("filtering"), dict) else {}
                    gpu = report.get("gpu_runtime") if isinstance(report.get("gpu_runtime"), dict) else {}
                    if gpu:
                        self._append_calc_log(
                            "GPU runtime: "
                            f"backend={gpu.get('backend', 'cpu')}, "
                            f"available={'yes' if bool(gpu.get('available', False)) else 'no'}, "
                            f"reason={gpu.get('reason', '-')}"
                        )
                    reg = report.get("registration_refinement") if isinstance(report.get("registration_refinement"), dict) else {}
                    if reg:
                        self._append_calc_log(
                            "Profile registration refine: "
                            f"status={reg.get('status', '-')}, "
                            f"applied={int(reg.get('applied_frames', 0))}, "
                            f"max_delta={float(reg.get('max_abs_applied_delta_deg', 0.0)):.4f} deg"
                        )
                    axis_diag = report.get("axis_consistency") if isinstance(report.get("axis_consistency"), dict) else {}
                    if axis_diag:
                        self._append_calc_log(
                            "Axis consistency: "
                            f"slope={float(axis_diag.get('radius_vs_axis_slope_mm_per_mm', 0.0)):.4f} mm/mm, "
                            f"corr={float(axis_diag.get('radius_vs_axis_corr', 0.0) or 0.0):.4f}, "
                            f"conical_bias={'yes' if bool(axis_diag.get('suspicious_conical_bias', False)) else 'no'}"
                        )
                        warning = str(axis_diag.get("warning", "") or "").strip()
                        if warning:
                            self._append_calc_log(f"Axis consistency warning: {warning}")
                    axis_clip = filt.get("axis_radius_clip") if isinstance(filt.get("axis_radius_clip"), dict) else {}
                    if axis_clip:
                        self._append_calc_log(
                            "Axis cylinder filter: "
                            f"diameter={float(axis_clip.get('diameter_mm', 0.0)):.1f}mm, "
                            f"removed={int(axis_clip.get('removed', 0))}, "
                            f"kept={int(axis_clip.get('after', 0))}"
                        )
                    turn = filt.get("turntable_plane_filter") if isinstance(filt.get("turntable_plane_filter"), dict) else {}
                    if turn:
                        self._append_calc_log(
                            "Turntable recognition: "
                            f"status={turn.get('status', '-')}, "
                            f"z_axis={float(turn.get('turntable_axis_level_mm', 0.0)):.2f}mm, "
                            f"kept_side={turn.get('kept_side', '-')}, "
                            f"removed={int(turn.get('removed_points', 0))}"
                        )
                    bg = filt.get("background_density_filter") if isinstance(filt.get("background_density_filter"), dict) else {}
                    if bg:
                        self._append_calc_log(
                            "Background density filter: "
                            f"status={bg.get('status', '-')}, "
                            f"removed={int(bg.get('removed_points', 0))}, "
                            f"kept={int(bg.get('kept_points', 0))}"
                        )
                if result.get("partial_saved"):
                    self.calc_compute_status.setText(f"Status: partial saved ({outputs_dir})")
                else:
                    self.calc_compute_status.setText(f"Status: done ({outputs_dir})")
            else:
                self._append_calc_log("Point cloud generation failed")
                self.calc_compute_status.setText("Status: point cloud generation failed")
            self._refresh_controls()
            self._update_header()

        def _on_error(message: str, traceback_text: str) -> None:  # noqa: ARG001
            self._pointcloud_partial_save_requested.clear()
            _on_result({"success": False, "message": f"Point cloud worker failed: {message}"})

        handle = self.task_manager.submit_io(
            key="pointcloud_task",
            fn=_job,
            lock_names=("file",),
            on_progress=_on_progress,
            on_result=_on_result,
            on_error=_on_error,
            on_cancelled=lambda: _on_result(
                {
                    "success": False,
                    "message": (
                        "Partial save request handled."
                        if self._pointcloud_partial_save_requested.is_set()
                        else "Point cloud computation cancelled."
                    ),
                }
            ),
            on_finished=self._refresh_controls,
        )
        if handle is None:
            self._pointcloud_partial_save_requested.clear()
            self.scan_mode = "idle"
            self.statusBar().showMessage("Point cloud task is already running.", 3000)
            self._refresh_controls()
            self._update_header()

    def _save_partial_point_cloud_output(self) -> None:
        if self.scan_mode != "pointcloud":
            self.statusBar().showMessage("Partial output is only available during point cloud computation.", 3000)
            return
        if self._pointcloud_partial_save_requested.is_set():
            self.statusBar().showMessage("Partial output save already requested.", 2500)
            return
        self._pointcloud_partial_save_requested.set()
        self.calc_compute_status.setText("Status: partial save requested...")
        self._append_calc_log("Partial output requested. Finishing current frame batch and saving numbered output folder.")
        self.statusBar().showMessage("Partial output requested. Please wait...", 3500)
        self._refresh_controls()

    def _update_calc_controls(self) -> None:
        loaded_scan = self.calc_scan_json_path is not None and self.calc_scan_data is not None
        has_cal = False
        if isinstance(self.calc_calibration_payload, dict):
            has_cal, _, _ = self._validate_loaded_full_bundle(self.calc_calibration_payload)
        busy = self.scan_mode in {"preflight", "scan", "pointcloud", "dynamicscan"}
        self.calc_preview_button.setEnabled(loaded_scan and not busy)
        self.calc_apply_config_button.setEnabled(loaded_scan and not busy)
        self.calc_compute_button.setEnabled(loaded_scan and has_cal and not busy)
        self.calc_save_partial_button.setEnabled(self.scan_mode == "pointcloud" and not self._pointcloud_partial_save_requested.is_set())

    def _connect_camera(self) -> None:
        source = self.source_combo.currentText()
        value = self.ip_url_input.text() if source == "IP Camera URL" else ""
        if self.task_manager.is_running("camera_connect"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            with self.camera_access_lock:
                return self.camera.connect(source, value)

        def _done(res: Any) -> None:
            if not getattr(res, "success", False):
                self._append_camera_log(f"Connect failed: {getattr(res, 'message', res)}")
                self.statusBar().showMessage(f"Connect failed: {getattr(res, 'message', res)}", 5000)
                self._refresh_controls()
                return
            self._set_preview_active(True)
            self._save_prefs()
            self._append_camera_log(f"Camera connected: {getattr(res, 'message', 'Camera connected.')}")
            self.statusBar().showMessage(str(getattr(res, "message", "Camera connected.")), 2200)
            if self.camera.uses_http_api:
                self._refresh_remote_status()
            self._refresh_controls()
            self._update_header()

        self.task_manager.submit_io(
            key="camera_connect",
            fn=_job,
            lock_names=("camera",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Connect failed: {message}", 5000),
            on_finished=self._refresh_controls,
        )

    def _disconnect_camera(self) -> None:
        if self.task_manager.is_running("camera_disconnect"):
            return
        self._set_preview_active(False)

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            with self.camera_access_lock:
                self.camera.disconnect()
            return True

        def _done(_: Any) -> None:
            self.last_frame = None
            self._clear_preview()
            self._append_camera_log("Camera disconnected.")
            self.statusBar().showMessage("Camera disconnected.", 2000)
            self._refresh_controls()
            self._update_header()

        self.task_manager.submit_io(
            key="camera_disconnect",
            fn=_job,
            lock_names=("camera",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Disconnect failed: {message}", 4000),
            on_finished=self._refresh_controls,
        )

    def _on_image_format_changed(self, value: str) -> None:
        self._save_prefs()

    def _capture_frame(self) -> None:
        if not self.camera.is_connected:
            self.statusBar().showMessage("Connect camera first.", 3000)
            return
        if self.task_manager.is_running("manual_capture"):
            self.statusBar().showMessage("Capture already in progress.", 2000)
            return

        fmt = self.image_format_combo.currentText().lower().strip() or "png"
        suggested_dir = datasets_root()
        suggested_name = f"capture_{time.strftime('%Y%m%d_%H%M%S')}.{fmt}"
        picked, _ = QFileDialog.getSaveFileName(
            self,
            "Save captured frame",
            str(suggested_dir / suggested_name),
            f"Image (*.{fmt})",
        )
        if not picked:
            return
        target_path = Path(picked)

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            ok, frame, msg = self._capture_frame_raw_retry(retries=3, backoff_sec=0.2)
            if not ok or frame is None:
                return {"success": False, "message": msg}
            oriented = self._oriented(frame)
            with self.task_manager.get_lock("file"):
                ok_write = cv2.imwrite(str(target_path), oriented)
            if not ok_write:
                return {"success": False, "message": f"Failed to save: {target_path}"}
            return {"success": True, "message": f"Saved: {target_path.name}", "filename": target_path.name}

        def _done(payload: Any) -> None:
            if not isinstance(payload, dict) or not payload.get("success", False):
                self._append_camera_log(f"Manual capture failed: {str((payload or {}).get('message', 'Capture failed.'))}")
                self.statusBar().showMessage(str((payload or {}).get("message", "Capture failed.")), 4500)
                return
            self.manual_capture_count += 1
            self.captured_count_label.setText(f"Captured: {self.manual_capture_count}")
            self._append_camera_log(str(payload.get("message", "Frame captured.")))
            self.statusBar().showMessage(str(payload.get("message", "Frame captured.")), 1800)
            if self.camera.uses_http_api:
                self._refresh_remote_status()

        self.task_manager.submit_io(
            key="manual_capture",
            fn=_job,
            lock_names=("camera", "file"),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Capture failed: {message}", 4500),
            on_finished=self._refresh_controls,
        )

    def _capture_frame_raw(self) -> tuple[bool, Optional[Any], str]:
        with self.camera_access_lock:
            if self.camera.uses_http_api:
                remote = self.camera.capture_remote_frame()
                if not remote.success or remote.frame is None:
                    return False, None, remote.message
                self.last_frame = remote.frame.copy()
                return True, remote.frame, remote.message
            if self.last_frame is not None:
                return True, self.last_frame.copy(), "frame from preview"
            ok, frame = self.camera.read_frame()
            if not ok or frame is None:
                return False, None, "No local frame available."
            self.last_frame = frame.copy()
            return True, frame, "local frame"

    def _capture_frame_raw_retry(
        self,
        retries: int = 3,
        backoff_sec: float = 0.25,
        *,
        trace_label: str = "",
        trace_cb: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, Optional[Any], str]:
        if self.camera.uses_http_api:
            retries = min(retries, 2)
            backoff_sec = min(backoff_sec, 0.05)
        elif self.last_frame is not None:
            retries = 1
            backoff_sec = min(backoff_sec, 0.02)
        last_message = "Unknown capture error."
        for attempt in range(1, max(1, retries) + 1):
            if trace_cb is not None:
                prefix = trace_label or "Capture"
                trace_cb(f"{prefix}: request attempt {attempt}/{max(1, retries)} started.")
            started = time.monotonic()
            ok, frame, msg = self._capture_frame_raw()
            elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
            if trace_cb is not None:
                prefix = trace_label or "Capture"
                outcome = "completed" if ok and frame is not None else "failed"
                trace_cb(f"{prefix}: attempt {attempt}/{max(1, retries)} {outcome} in {elapsed_ms} ms ({msg})")
            if ok and frame is not None:
                return True, frame, msg
            last_message = msg
            if attempt < retries:
                if trace_cb is not None:
                    prefix = trace_label or "Capture"
                    trace_cb(f"{prefix}: retrying after {int(backoff_sec * attempt * 1000)} ms backoff.")
                time.sleep(backoff_sec * attempt)
        return False, None, f"{last_message} (retried {retries}x)"

    def _refresh_remote_status(self) -> None:
        if not self.camera.uses_http_api:
            self.server_status_label.setText("Unavailable")
            return
        if self.task_manager.is_running("remote_status"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            with self.camera_access_lock:
                return self.camera.get_remote_status()

        def _done(payload: Any) -> None:
            ok, status, msg = payload
            if not ok and status is None:
                self.server_status_label.setText("Unavailable")
                self.statusBar().showMessage(msg, 4000)
                return
            if status is not None:
                self.remote_status = status
                self.server_status_label.setText(
                    f"ready={bool(status.get('ready'))} camera={bool(status.get('cameraInitialized'))} "
                    f"preview={bool(status.get('previewActive'))}"
                )
                exposure = status.get("exposure") or {}
                self._suppress_remote = True
                self.remote_exposure_offset_spin.setValue(float(exposure.get("offset", 0.0) or 0.0))
                zoom = status.get("zoom") or {}
                self.remote_zoom_slider.setValue(int(round(float(zoom.get("current", 1.0) or 1.0) * 100.0)))
                capture = status.get("capture") or {}
                self.remote_capture_quality_spin.setValue(
                    int(capture.get("quality", self.remote_capture_quality_spin.value()) or 95)
                )
                self._suppress_remote = False
                if self.preview_window is not None:
                    self.preview_window.update_status(status)
            self.statusBar().showMessage(msg, 1800)

        self.task_manager.submit_io(
            key="remote_status",
            fn=_job,
            lock_names=("camera",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Status fetch failed: {message}", 3000),
        )

    def _remote_cmd(self, fn: Callable[[], Any]) -> None:
        if self._suppress_remote:
            return
        if not self.camera.uses_http_api:
            self._append_camera_log("Remote command blocked: camera is not using HTTP API.")
            self.statusBar().showMessage("Remote controls need HTTP camera mode.", 3000)
            return
        if self.task_manager.is_running("remote_cmd"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            with self.camera_access_lock:
                if message_cb is not None:
                    message_cb("Running remote camera command...")
                return fn()

        def _done(res: Any) -> None:
            message = getattr(res, "message", str(res))
            self._append_camera_log(f"Remote command result: {message}")
            self.statusBar().showMessage(message, 2400)
            self._refresh_remote_status()

        self.task_manager.submit_io(
            key="remote_cmd",
            fn=_job,
            lock_names=("camera",),
            on_result=_done,
            on_message=self._append_camera_log,
            on_error=lambda message, tb: (self._append_camera_log(f"Remote command failed: {message}"), self.statusBar().showMessage(f"Remote command failed: {message}", 3000)),
        )

    def _compute_sharpness(self, frame: np.ndarray) -> float:
        oriented = self._oriented(frame)
        gray = cv2.cvtColor(oriented, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        x0 = int(w * 0.25)
        x1 = int(w * 0.75)
        y0 = int(h * 0.25)
        y1 = int(h * 0.75)
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return 0.0
        return float(cv2.Laplacian(roi, cv2.CV_64F).var())

    def _run_focus_stability_test(self, done_cb: Optional[Callable[[dict[str, Any]], None]] = None) -> None:
        if not self.camera.uses_http_api:
            if done_cb:
                done_cb({"passed": False, "detail": "HTTP camera not connected"})
            return
        if self.task_manager.is_running("focus_stability_test"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            samples: list[float] = []
            locked_ok = True
            mode = "distance"
            for _ in range(20):
                if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                    break
                with self.camera_access_lock:
                    ok, status, _ = self.camera.get_remote_status()
                if not ok or status is None:
                    time.sleep(0.5)
                    continue
                focus = status.get("focus") or {}
                if not bool(focus.get("locked", False)):
                    locked_ok = False
                value = focus.get("focusDistance")
                if value is None:
                    value = focus.get("lensPosition")
                if value is None:
                    mode = "sharpness"
                    with self.camera_access_lock:
                        ok_frame, frame = self.camera.read_frame()
                    if ok_frame and frame is not None:
                        samples.append(self._compute_sharpness(frame))
                else:
                    samples.append(float(value))
                time.sleep(0.5)
            if not samples:
                return {"passed": False, "detail": "no samples"}
            rng = float(max(samples) - min(samples))
            std = float(np.std(samples))
            if mode == "distance":
                tol = 0.02
            else:
                mean = float(np.mean(samples))
                tol = max(5.0, mean * 0.1)
            passed = locked_ok and rng <= tol
            detail = f"{mode} range={rng:.4f} std={std:.4f} locked={locked_ok}"
            return {"passed": passed, "detail": detail, "range": rng, "std": std, "mode": mode, "locked_ok": locked_ok}

        def _done(result: Any) -> None:
            payload = result if isinstance(result, dict) else {"passed": False, "detail": "invalid result"}
            if done_cb:
                done_cb(payload)
            self.statusBar().showMessage(
                f"Focus stability: {'PASS' if payload.get('passed') else 'FAIL'} ({payload.get('detail', '')})",
                6000,
            )

        self.task_manager.submit_io(
            key="focus_stability_test",
            fn=_job,
            lock_names=("camera",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Focus test failed: {message}", 4000),
        )

    def _apply_remote_zoom(self) -> None:
        if self._suppress_remote:
            return
        self._apply_remote_zoom_value(self.remote_zoom_slider.value() / 100.0)

    def _apply_remote_zoom_value(self, value: float) -> None:
        self._remote_cmd(lambda: self.camera.remote_set_zoom(value))

    def _format_calibration_auto_profile(self) -> str:
        profile = self.calibration_auto_profile
        return (
            f"{profile.summary()} | file={AUTO_CAPTURE_PROFILE_PATH.name}"
        )

    def _reload_calibration_auto_capture_profile(self) -> None:
        try:
            self.calibration_auto_profile = load_auto_capture_profile()
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Auto-capture profile reload failed: {exc}", 5000)
            self._append_camera_log(f"Auto-capture profile reload failed: {exc}")
            return
        self.calibration_required_samples_spin.setValue(self.calibration_auto_profile.total_pose_count)
        self.calibration_auto_profile_label.setText(self._format_calibration_auto_profile())
        self._append_camera_log(f"Auto-capture profile reloaded: {self.calibration_auto_profile.summary()}")
        self.statusBar().showMessage("Auto-capture profile reloaded.", 2500)
        self._update_calibration_labels()
        self._update_calibration_workflow_controls()

    def _update_preview_click_state(self) -> None:
        cursor = QCursor(Qt.CursorShape.CrossCursor if self._awaiting_calibration_focus_point else Qt.CursorShape.ArrowCursor)
        self.main_preview_label.setCursor(cursor)
        if self.preview_window is not None:
            self.preview_window.preview_label.setCursor(cursor)

    def _display_preview_point_to_remote(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        x = min(1.0, max(0.0, float(x_norm)))
        y = min(1.0, max(0.0, float(y_norm)))
        if self.rotate_capture_checkbox.isChecked():
            return min(1.0, max(0.0, 1.0 - y)), min(1.0, max(0.0, x))
        return x, y

    def _arm_calibration_focus_lock(self) -> None:
        if not self.camera.is_connected:
            self.statusBar().showMessage("Connect camera first.", 3500)
            return
        if not self.esp.is_connected:
            self.statusBar().showMessage("Connect ESP first.", 3500)
            return
        selected_mask = (1 if self.laser_calib_use_l1_checkbox.isChecked() else 0) | (
            2 if self.laser_calib_use_l2_checkbox.isChecked() else 0
        )
        if selected_mask == 0:
            self.statusBar().showMessage("Select Laser 1 and/or Laser 2 first.", 3200)
            return
        reply = QMessageBox.information(
            self,
            "Focus Lock",
            (
                "Place the object on the calibration board.\n\n"
                "After you press OK, the laser will turn on. Then click the laser line in the preview to tell the mobile camera where to focus and lock for the rest of this calibration session."
            ),
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Ok,
        )
        if reply != QMessageBox.StandardButton.Ok:
            return
        self.laser_calib_active_mask = selected_mask
        self._append_camera_log(f"Focus lock armed: turning lasers ON with mask={selected_mask}")
        self._set_laser_calibration_lasers(True)
        self._awaiting_calibration_focus_point = True
        self._update_preview_click_state()
        self.calibration_lock_status_label.setText("Optics profile: click the laser line in preview to focus-lock")
        self.statusBar().showMessage("Click the laser line in the preview to focus-lock the calibration session.", 5000)

    def _on_preview_clicked(self, x_norm: float, y_norm: float) -> None:
        if not self._awaiting_calibration_focus_point:
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Calibration is busy. Please wait for the current task to finish.", 2500)
            return
        remote_x, remote_y = self._display_preview_point_to_remote(x_norm, y_norm)
        self._awaiting_calibration_focus_point = False
        self._update_preview_click_state()
        self._append_camera_log(
            f"Focus point selected in preview: display=({x_norm:.3f}, {y_norm:.3f}) -> remote=({remote_x:.3f}, {remote_y:.3f})"
        )
        self._start_calibration_task(
            "capture_focus_reference",
            lambda: self._capture_focus_reference_for_session(remote_focus_point=(remote_x, remote_y)),
            lock_names=("camera", "file", "esp"),
        )

    def _camera_required_samples(self) -> int:
        return max(1, int(self.calibration_required_samples_spin.value()))

    def _laser_required_samples(self) -> int:
        return max(1, int(self.laser_calib_required_samples_spin.value()))

    def _axis_required_samples(self) -> int:
        return max(8, int(self.axis_calib_required_samples_spin.value()))

    def _laser_mode_label(self) -> str:
        if self.laser_calib_use_l1_checkbox.isChecked() and self.laser_calib_use_l2_checkbox.isChecked():
            return "both"
        if self.laser_calib_use_l2_checkbox.isChecked():
            return "laser2"
        return "laser1"

    def _selected_scan_resolution_profile(self) -> ScanResolutionProfile:
        key = str(self.scan_resolution_combo.currentData() or "medium").strip().lower()
        return SCAN_RESOLUTION_PROFILES.get(key, SCAN_RESOLUTION_PROFILES["medium"])

    def _refresh_scan_setup_info(self) -> None:
        profile = self._selected_scan_resolution_profile()
        total_rotation_deg = float(self.scan_rotation_deg_spin.value())
        positions_total = max(1, int(math.ceil((total_rotation_deg / 360.0) * float(profile.positions_per_revolution))))
        images_total = positions_total * 2
        deg_per_step = 360.0 / float(profile.positions_per_revolution)
        self.scan_step_info_label.setText(
            f"{profile.label}: {profile.positions_per_revolution} motor positions/rev, "
            f"{deg_per_step:.4f} deg per motor position, A4988 microstep={profile.microstep}."
        )
        self.scan_step_limit_label.setText(
            f"Capture plan: {profile.images_per_revolution} images/rev "
            f"(2 images x {profile.positions_per_revolution} positions). "
            f"For {total_rotation_deg:.1f} deg, expected captures: {images_total} images."
        )

    def _refresh_dynamic_scan_setup_info(self) -> None:
        high = SCAN_RESOLUTION_PROFILES["high"]
        medium = SCAN_RESOLUTION_PROFILES["medium"]
        low = SCAN_RESOLUTION_PROFILES["low"]
        window = int(self.dynamic_window_spin.value())
        promote_medium = int(self.dynamic_medium_promote_spin.value())
        promote_low = int(self.dynamic_low_promote_spin.value())
        self.dynamic_profile_plan_label.setText(
            "Adaptive ladder: "
            f"{high.label} ({360.0 / high.positions_per_revolution:.4f} deg/pose) -> "
            f"{medium.label} after {promote_medium} stable poses -> "
            f"{low.label} after {promote_low} stable poses. "
            f"Fallback to {high.label} when rolling stddev over {window} poses exceeds "
            f"{int(self.dynamic_stddev_threshold_spin.value())} points."
        )

    def _queue_scan_step_test(self) -> None:
        if self.scan_mode != "idle":
            self.statusBar().showMessage("Cannot run step test while scan/preflight is active.", 4000)
            return
        if not self.esp.is_connected:
            self.statusBar().showMessage("Connect ESP first.", 3500)
            return

        profile = self._selected_scan_resolution_profile()
        direction = 1 if self.scan_direction_combo.currentIndex() == 0 else 0

        def _job() -> EspResult:
            a = self.esp.set_microstep(profile.microstep)
            if not a.success:
                return a
            b = self.esp.set_dir(direction)
            if not b.success:
                return b
            return self.esp.step(1, profile.pulse_us, profile.settle_ms)

        self._append_scan_log(
            f"Scan setup test: {profile.label}, microstep={profile.microstep}, "
            f"step/image=1, pulse={profile.pulse_us}us, settle={profile.settle_ms}ms"
        )
        self._queue_esp("Scan step test", _job)

    @staticmethod
    def _file_sha256(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest()

    def _set_laser_calibration_lasers(self, state: bool) -> None:
        if not self.esp.is_connected:
            self.laser_calib_active_mask = 0
            return
        if state:
            mask = int(self.laser_calib_active_mask or 0)
            if mask <= 0 and QThread.currentThread() is self.thread():
                mask = (1 if self.laser_calib_use_l1_checkbox.isChecked() else 0) | (
                    2 if self.laser_calib_use_l2_checkbox.isChecked() else 0
                )
            self.laser_calib_active_mask = mask
            if mask:
                self._append_camera_log(f"ESP laser command: ON mask={mask}")
                self.esp.lasers(mask, True)
        else:
            mask = int(self.laser_calib_active_mask or 0)
            if mask:
                self._append_camera_log(f"ESP laser command: OFF mask={mask}")
                self.esp.lasers(mask, False)

    def _update_calibration_workflow_controls(self) -> None:
        connected = self.camera.is_connected
        esp_connected = self.esp.is_connected
        scan_running = self.scan_mode in {"preflight", "scan", "pointcloud", "locking", "dynamicscan"}
        pending = self._has_pending_calibration_jobs()
        pose_target = self._camera_required_samples()
        axis_target = max(8, pose_target)

        state = self.calibration.state
        self.calibration_camera_count_label.setText(
            f"Captured shared poses: {self.calibration.shared_pose_count} / {pose_target}"
        )
        self.calibration_laser_count_label.setText(
            f"Last processed valid: checkerboard {self.calibration.camera_valid_count} / {pose_target}, "
            f"laser {self.calibration.laser_valid_count} / {pose_target}"
        )
        self.calibration_axis_count_label.setText(
            f"Last processed axis-valid poses: {self.calibration.axis_valid_count} / {axis_target}"
        )

        self.calibration_start_session_button.setEnabled(
            connected
            and esp_connected
            and not scan_running
            and not pending
            and state in {CalibrationState.IDLE, CalibrationState.SAVED}
        )
        self.calibration_abort_button.setEnabled(
            connected
            and esp_connected
            and not scan_running
            and state
            in {
                CalibrationState.CAPTURE_FOCUS_REFERENCE,
                CalibrationState.CAPTURE_SHARED,
                CalibrationState.RUN_SHARED_CAL,
                CalibrationState.CAPTURE_CAMERA,
                CalibrationState.RUN_CAMERA_CAL,
                CalibrationState.CAPTURE_LASER,
                CalibrationState.RUN_LASER_CAL,
                CalibrationState.CAPTURE_AXIS,
                CalibrationState.RUN_AXIS_CAL,
            }
        )
        # Camera phase
        self.calibration_capture_button.setEnabled(
            connected
            and esp_connected
            and not scan_running
            and not pending
            and not self._calibration_locking
            and state in {CalibrationState.CAPTURE_FOCUS_REFERENCE, CalibrationState.CAPTURE_SHARED}
        )
        self.calibration_run_camera_button.setEnabled(
            connected
            and esp_connected
            and not scan_running
            and not pending
            and self.calibration.shared_pose_count > 0
            and state in {CalibrationState.CAPTURE_SHARED, CalibrationState.RUN_SHARED_CAL}
        )

        self.laser_calib_capture_button.setEnabled(False)
        self.laser_calib_abort_button.setEnabled(False)
        self.calibration_run_laser_button.setEnabled(False)
        self.axis_calib_capture_button.setEnabled(False)
        self.axis_calib_abort_button.setEnabled(False)
        self.calibration_run_axis_button.setEnabled(False)

        self.calibration_validate_button.setEnabled(
            connected and not scan_running and not pending and state in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}
        )
        self.calibration_save_button.setEnabled(
            connected and not scan_running and not pending and state in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}
        )

        setup_enabled = connected and esp_connected and not scan_running and not pending and state in {CalibrationState.IDLE, CalibrationState.SAVED}
        self.calibration_required_samples_spin.setEnabled(False)
        self.laser_calib_required_samples_spin.setEnabled(False)
        self.axis_calib_required_samples_spin.setEnabled(False)
        self.laser_calib_use_l1_checkbox.setEnabled((setup_enabled or state == CalibrationState.CAPTURE_SHARED) and not pending)
        self.laser_calib_use_l2_checkbox.setEnabled((setup_enabled or state == CalibrationState.CAPTURE_SHARED) and not pending)
        self.calibration_reload_auto_capture_profile_button.setEnabled(not scan_running and not pending)
        self.calibration_output_name_input.setEnabled(state in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED})

        self.calibration_load_raw_button.setEnabled(not scan_running and not pending)
        self.calibration_recompute_button.setEnabled(
            self.calibration_raw_session_dir is not None and not scan_running and not pending
        )

        instructions = ""
        if state == CalibrationState.IDLE:
            stage_text = "CAPTURE_FOCUS_REFERENCE"
            instructions = "Press Start Calibration to create a new calibration dataset."
            self.calibration_capture_button.setText("Focus Lock")
            self.calibration_run_camera_button.setText("Process Calibration")
        elif state == CalibrationState.CAPTURE_FOCUS_REFERENCE:
            stage_text = "CAPTURE_FOCUS_REFERENCE"
            self.calibration_capture_button.setText("Focus Lock")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = (
                "Align the preview center divider with the checkerboard center line, press Focus Lock, place the object, "
                "then click the laser line in preview to tell the mobile camera where to focus and lock for the rest of the session."
            )
        elif state == CalibrationState.CAPTURE_SHARED:
            stage_text = "CAPTURE_SHARED"
            self.calibration_capture_button.setText("Start Additional Capture")
            self.calibration_run_camera_button.setText("Process Calibration")
            remaining = max(0, pose_target - self.calibration.shared_pose_count)
            if self.calibration.shared_pose_count < pose_target:
                instructions = (
                    f"Automated sweep capture is ready. Re-align the checkerboard on the center divider if needed, then run another capture sweep. "
                    f"Captured poses remaining before first batch process: {remaining}. "
                    f"Processing still happens only when you press Process Calibration."
                )
            else:
                instructions = (
                    "The automated capture target has been reached. Press Process Calibration to batch-validate all captures, "
                    "or run another automated sweep before processing."
                )
        elif state == CalibrationState.RUN_SHARED_CAL:
            stage_text = "RUN_SHARED_CAL"
            self.calibration_capture_button.setText("Start Additional Capture")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = (
                "Batch-validating the captured OFF/ON pose pairs and solving camera, laser, and axis calibration "
                "from the same raw images."
            )
        elif state == CalibrationState.CAPTURE_CAMERA:
            stage_text = "CAPTURE_CAMERA"
            self.calibration_capture_button.setText("Capture Focus Reference")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Legacy camera-only calibration state is not used in the active workflow."
        elif state == CalibrationState.RUN_CAMERA_CAL:
            stage_text = "RUN_CAMERA_CAL"
            self.calibration_capture_button.setText("Capture Shared Pose (Laser OFF/ON)")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Run camera intrinsics calibration now."
        elif state == CalibrationState.CAPTURE_LASER:
            stage_text = "CAPTURE_LASER"
            self.calibration_capture_button.setText("Capture Shared Pose (Laser OFF/ON)")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Keep laser ON and capture frames with checkerboard + laser stripe."
        elif state == CalibrationState.RUN_LASER_CAL:
            stage_text = "RUN_LASER_CAL"
            self.calibration_capture_button.setText("Capture Shared Pose (Laser OFF/ON)")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Run laser plane fit from captured laser calibration frames."
        elif state == CalibrationState.CAPTURE_AXIS:
            stage_text = "CAPTURE_AXIS"
            self.calibration_capture_button.setText("Capture Shared Pose (Laser OFF/ON)")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = (
                "Fix checkerboard on turntable and rotate ONLY the turntable between shots.\n"
                "Capture axis frames across varied manual rotations."
            )
        elif state == CalibrationState.RUN_AXIS_CAL:
            stage_text = "RUN_AXIS_CAL"
            self.calibration_capture_button.setText("Capture Shared Pose (Laser OFF/ON)")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Run axis fit (best-fit plane + circle of board origin trajectory)."
        elif state == CalibrationState.READY_TO_SAVE:
            stage_text = "READY_TO_SAVE"
            self.calibration_capture_button.setText("Start Additional Capture")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Calibration processed successfully. Review the report and save the full calibration bundle."
        else:
            stage_text = "SAVED"
            self.calibration_capture_button.setText("Start Capture")
            self.calibration_run_camera_button.setText("Process Calibration")
            instructions = "Calibration saved. Start a new session to recalibrate."
        self.calibration_stage_label.setText(f"State: {stage_text}")
        self.calibration_instructions_label.setText(instructions)

    def _start_calibration_session(self) -> None:
        if not self.camera.is_connected:
            self.statusBar().showMessage("Connect camera first.", 3500)
            return
        if not self.esp.is_connected:
            self.statusBar().showMessage("Connect ESP first.", 3500)
            return

        self._reload_calibration_auto_capture_profile()
        pose_target = self.calibration_auto_profile.total_pose_count

        name, ok = QInputDialog.getText(
            self,
            "Calibration Session Name",
            "Enter calibration folder name:",
        )
        if not ok:
            return
        valid, err, safe = validate_new_folder_name(calibration_root(), name, "calibration")
        if not valid:
            QMessageBox.warning(self, "Name already exists", err)
            return
        session_dir = calibration_root() / safe
        session_dir.mkdir(parents=True, exist_ok=False)
        self.calibration_session_dir = session_dir
        if not self.calibration_output_name_input.text().strip():
            self.calibration_output_name_input.setText(safe)

        identity = self._camera_identity()
        self.calibration.start_session(
            session_dir=session_dir,
            calibration_session_name=safe,
            camera_identity=identity,
            capture_mode="flutter_http" if self.camera.uses_http_api else "opencv_stream",
            rotate_90_ccw=self.rotate_capture_checkbox.isChecked(),
            inner_cols=self.calibration_inner_cols_spin.value(),
            inner_rows=self.calibration_inner_rows_spin.value(),
            square_size_mm=float(self.calibration_square_mm_spin.value()),
            camera_target=pose_target,
            laser_target=pose_target,
            axis_target=max(8, pose_target),
            laser_mode=self._laser_mode_label(),
        )
        self.calibration_required_samples_spin.setValue(pose_target)
        self.calibration.set_camera_preset(None)
        self.current_camera_part = None
        self.current_laser_part = None
        self.laser_calib_active_mask = 0
        self.calibration_lock_state = None
        self._calibration_preset_pending = False
        self._calibration_locking = False
        self._calibration_lock_ready = False
        self._calibration_alignment_overlay = True
        self._calibration_automation_running = False
        self._awaiting_calibration_focus_point = False
        self.calibration_lock_status_label.setText("Optics profile: waiting for manual focus lock")
        self.calibration_raw_session_dir = None
        self.calibration_raw_info_label.setText("Raw images: -")
        self.calibration_recompute_button.setEnabled(False)
        self._append_camera_log(f"Calibration session started: {safe}")
        self._append_camera_log(f"Auto-capture profile loaded: {self.calibration_auto_profile.summary()}")
        self._append_camera_log("Workflow step 1/3: align the preview center divider with the checkerboard center line.")
        self._append_camera_log("Workflow step 2/3: press Focus Lock, place the object, then click the laser line in preview to lock optics.")
        self._append_camera_log("Workflow step 3/3: run Process Calibration to batch-validate and solve calibration.")
        self.statusBar().showMessage("Calibration session started.", 2200)
        QMessageBox.information(
            self,
            "Align Board Center",
            (
                "Align the checkerboard center line with the vertical divider shown on the preview.\n\n"
                "Then press Focus Lock. You will place the object, turn the laser on, click the laser line in preview, "
                "and lock the session optics before the automated calibration sweep begins."
            ),
        )
        self._update_calib_views()
        self._update_calibration_labels()
        self._update_calibration_workflow_controls()
        self._update_preview_click_state()
        self._refresh_controls()

    def _finish_calibration_preset(self, preset_snapshot: Any, error_message: Optional[str] = None) -> None:
        self._calibration_preset_pending = False
        snapshot = preset_snapshot if isinstance(preset_snapshot, dict) else None
        self.calibration.set_camera_preset(snapshot)
        if error_message:
            self.statusBar().showMessage(f"Calibration preset fetch failed: {error_message}", 4000)
        elif snapshot is None:
            self.statusBar().showMessage("Calibration preset lock not available on remote camera.", 3200)
        else:
            self.statusBar().showMessage("Calibration camera preset locked and stored.", 2800)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _delete_session_dir_async(self, path: Optional[Path], *, key: str, done_message: str) -> None:
        if path is None or not path.exists():
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            shutil.rmtree(path, ignore_errors=True)
            return True

        def _done(_: Any) -> None:
            self.statusBar().showMessage(done_message, 3500)

        self.task_manager.submit_io(
            key=key,
            fn=_job,
            lock_names=("file",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Delete failed: {message}", 4000),
        )

    def _confirm_abort_calibration(self) -> bool:
        if self.calibration.state == CalibrationState.IDLE:
            return False
        reply = QMessageBox.warning(
            self,
            "Abort Calibration",
            "Abort will delete current session folder and all captured data. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False
        self.task_manager.cancel("calibration_task")
        self.auto_capture_timer.stop()
        self._set_laser_calibration_lasers(False)
        self.calibration.abort_capture()
        self._delete_session_dir_async(
            self.calibration_session_dir,
            key="delete_calibration_session",
            done_message="Calibration session deleted.",
        )
        self.calibration_session_dir = None
        self._calibration_alignment_overlay = False
        self._calibration_automation_running = False
        self._awaiting_calibration_focus_point = False
        self._update_preview_click_state()
        return True

    def _abort_calibration_phase(self) -> None:
        if not self._confirm_abort_calibration():
            return
        self.statusBar().showMessage("Calibration aborted.", 3200)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _auto_capture_tick(self) -> None:
        # Auto-capture workflow intentionally disabled; calibration is manual step-wise.
        self.auto_capture_timer.stop()

    def _capture_calibration_frame_with_delay(self) -> None:
        if self.calibration.state not in {CalibrationState.CAPTURE_FOCUS_REFERENCE, CalibrationState.CAPTURE_SHARED}:
            self.statusBar().showMessage("Start calibration session first.", 3500)
            return
        if not self.esp.is_connected:
            self.statusBar().showMessage("ESP must stay connected for automated calibration capture.", 3500)
            return
        if self.calibration.state == CalibrationState.CAPTURE_FOCUS_REFERENCE:
            self._arm_calibration_focus_lock()
            return
        reply = QMessageBox.question(
            self,
            "Start Automated Capture",
            (
                "Align the preview center divider with the checkerboard center line before continuing.\n\n"
                "The app will lock the optics from the center pose, sweep left, return to center, then sweep right, "
                "capturing paired laser-OFF / laser-ON images at every pose.\n\n"
                "Proceed?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._capture_calibration_frame_now()

    def _capture_calibration_frame_now(self) -> None:
        if self._has_pending_calibration_jobs():
            self._append_camera_log("Calibration capture ignored: another calibration task is still running.")
            self.statusBar().showMessage("Calibration is busy. Please wait for the current step to finish.", 2500)
            return
        if self.calibration.state in {CalibrationState.CAPTURE_FOCUS_REFERENCE, CalibrationState.CAPTURE_SHARED}:
            self.laser_calib_active_mask = (1 if self.laser_calib_use_l1_checkbox.isChecked() else 0) | (
                2 if self.laser_calib_use_l2_checkbox.isChecked() else 0
            )
            if self.laser_calib_active_mask == 0:
                self.statusBar().showMessage("Select Laser 1 and/or Laser 2 before automated calibration capture.", 3200)
                return
            self._append_camera_log("Starting automated calibration capture sweep...")
            self._start_calibration_task(
                "capture_auto_shared",
                self._run_automated_calibration_capture,
                lock_names=("camera", "file", "esp"),
            )
            return
        self._append_camera_log(f"Calibration capture ignored: state={self.calibration.state}")
        self.statusBar().showMessage("Calibration capture is not active.", 2500)

    def _run_automated_calibration_capture(
        self,
        *,
        cancel_token=None,
        progress_cb=None,
        message_cb=None,
    ) -> dict[str, Any]:
        profile = self.calibration_auto_profile
        result_payload: dict[str, Any] = {
            "success": False,
            "message": "",
            "focus_result": None,
            "status": None,
            "preset": None,
            "captures": [],
            "profile_summary": profile.summary(),
        }

        def _msg(text: str) -> None:
            if message_cb is not None:
                message_cb(text)

        def _cancelled() -> bool:
            return bool(cancel_token is not None and getattr(cancel_token, "is_cancelled", False))

        def _sleep_ms(delay_ms: int, label: str) -> bool:
            remaining = max(0, int(delay_ms))
            if remaining <= 0:
                return True
            _msg(f"{label}: settling for {remaining} ms...")
            deadline = time.monotonic() + (remaining / 1000.0)
            while time.monotonic() < deadline:
                if _cancelled():
                    _msg(f"{label}: cancelled during settle.")
                    return False
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
            return True

        def _esp_call(label: str, fn: Callable[[], EspResult]) -> tuple[bool, str]:
            if _cancelled():
                return False, "Cancelled."
            started = time.monotonic()
            res = fn()
            elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
            if res.success:
                _msg(f"{label}: ok in {elapsed_ms} ms ({res.message})")
                return True, res.message
            _msg(f"{label}: failed in {elapsed_ms} ms ({res.message})")
            return False, res.message

        def _move_pose(direction: int, pose_label: str) -> tuple[bool, str]:
            ok_dir, msg_dir = _esp_call(f"{pose_label}: set direction={direction}", lambda: self.esp.set_dir(direction))
            if not ok_dir:
                return False, msg_dir
            ok_step, msg_step = _esp_call(
                f"{pose_label}: move {profile.steps_per_pose} microsteps",
                lambda: self.esp.step(profile.steps_per_pose, profile.pulse_us, profile.settle_ms),
            )
            return ok_step, msg_step

        try:
            self._calibration_automation_running = True
            _msg(f"Automated capture using profile: {profile.summary()}")
            if not self.esp.is_connected:
                result_payload["message"] = "ESP must be connected for automated calibration capture."
                return result_payload
            if not self.camera.is_connected:
                result_payload["message"] = "Camera must be connected for automated calibration capture."
                return result_payload

            ok, msg = _esp_call("Calibration motor: set microstep", lambda: self.esp.set_microstep(profile.microstep))
            if not ok:
                result_payload["message"] = msg
                return result_payload
            ok, msg = _esp_call("Calibration motor: enable", lambda: self.esp.enable_motor(True))
            if not ok:
                result_payload["message"] = msg
                return result_payload
            ok, msg = _esp_call("Calibration motor: wake", lambda: self.esp.sleep_motor(False))
            if not ok:
                result_payload["message"] = msg
                return result_payload
            self._set_laser_calibration_lasers(False)
            if not _sleep_ms(self.calibration_settle_delay_spin.value(), "Initial board settle"):
                result_payload["message"] = "Automated capture cancelled."
                return result_payload

            if self.calibration.state == CalibrationState.CAPTURE_FOCUS_REFERENCE or not self._calibration_lock_ready:
                _msg("Center pose: capturing focus-reference image and locking optics...")
                focus_payload = self._capture_focus_reference_for_session(
                    cancel_token=cancel_token,
                    progress_cb=progress_cb,
                    message_cb=message_cb,
                )
                focus_result = (
                    focus_payload.get("capture_result")
                    if isinstance(focus_payload, dict) and isinstance(focus_payload.get("capture_result"), CaptureResult)
                    else CaptureResult(False, "Focus-reference step failed.", phase="focus_reference")
                )
                result_payload["focus_result"] = focus_result
                if isinstance(focus_payload, dict):
                    result_payload["status"] = focus_payload.get("status")
                    result_payload["preset"] = focus_payload.get("preset")
                if not focus_result.success:
                    result_payload["message"] = focus_result.message
                    return result_payload
                if not _sleep_ms(self.calibration_settle_delay_spin.value(), "Post-focus settle"):
                    result_payload["message"] = "Automated capture cancelled."
                    return result_payload

            for idx in range(1, profile.steps_each_direction + 1):
                ok, move_msg = _move_pose(profile.left_direction, f"Left pose {idx}/{profile.steps_each_direction}")
                if not ok:
                    result_payload["message"] = f"Left sweep failed: {move_msg}"
                    return result_payload
                _msg(f"Left pose {idx}/{profile.steps_each_direction}: capturing paired OFF/ON images...")
                cap_result = self._capture_shared_calibration_pose(
                    cancel_token=cancel_token,
                    progress_cb=progress_cb,
                    message_cb=message_cb,
                )
                result_payload["captures"].append({"label": f"left_{idx}", "result": cap_result})
                if not cap_result.success:
                    result_payload["message"] = f"Left pose {idx} capture failed: {cap_result.message}"
                    return result_payload

            for idx in range(profile.steps_each_direction):
                ok, move_msg = _move_pose(profile.right_direction, f"Return-to-center move {idx + 1}/{profile.steps_each_direction}")
                if not ok:
                    result_payload["message"] = f"Return to center failed: {move_msg}"
                    return result_payload
            _msg("Center pose: capturing paired OFF/ON images...")
            center_result = self._capture_shared_calibration_pose(
                cancel_token=cancel_token,
                progress_cb=progress_cb,
                message_cb=message_cb,
            )
            result_payload["captures"].append({"label": "center", "result": center_result})
            if not center_result.success:
                result_payload["message"] = f"Center pose capture failed: {center_result.message}"
                return result_payload

            for idx in range(1, profile.steps_each_direction + 1):
                ok, move_msg = _move_pose(profile.right_direction, f"Right pose {idx}/{profile.steps_each_direction}")
                if not ok:
                    result_payload["message"] = f"Right sweep failed: {move_msg}"
                    return result_payload
                _msg(f"Right pose {idx}/{profile.steps_each_direction}: capturing paired OFF/ON images...")
                cap_result = self._capture_shared_calibration_pose(
                    cancel_token=cancel_token,
                    progress_cb=progress_cb,
                    message_cb=message_cb,
                )
                result_payload["captures"].append({"label": f"right_{idx}", "result": cap_result})
                if not cap_result.success:
                    result_payload["message"] = f"Right pose {idx} capture failed: {cap_result.message}"
                    return result_payload

            for idx in range(profile.steps_each_direction):
                ok, move_msg = _move_pose(profile.left_direction, f"Return-home move {idx + 1}/{profile.steps_each_direction}")
                if not ok:
                    result_payload["message"] = f"Return to center after right sweep failed: {move_msg}"
                    return result_payload

            result_payload["success"] = True
            result_payload["message"] = (
                f"Automated calibration capture completed. Saved {len(result_payload['captures'])} shared pose(s) and returned to center."
            )
            return result_payload
        finally:
            self._set_laser_calibration_lasers(False)
            if self.esp.is_connected:
                _esp_call("Calibration motor: disable", lambda: self.esp.enable_motor(False))
            self._calibration_automation_running = False

    def _capture_focus_reference_for_session(
        self,
        *,
        cancel_token=None,
        progress_cb=None,
        message_cb=None,
        remote_focus_point: Optional[tuple[float, float]] = None,
    ) -> dict[str, Any]:

        status: Optional[dict[str, Any]] = None
        preset: Optional[dict[str, Any]] = None
        if self.camera.uses_http_api:
            if remote_focus_point is not None:
                if message_cb is not None:
                    message_cb(
                        f"Focus reference: requesting mobile focus lock at point ({remote_focus_point[0]:.3f}, {remote_focus_point[1]:.3f})..."
                    )
                optics_res = self.camera.remote_focus_point_lock(remote_focus_point[0], remote_focus_point[1])
            else:
                if message_cb is not None:
                    message_cb("Focus reference: requesting optics profile from mobile camera...")
                optics_res = self.camera.remote_capture_focus_reference()
            if not optics_res.success:
                if message_cb is not None:
                    message_cb(f"Focus reference: optics profile failed: {optics_res.message}")
                return {
                    "capture_result": CaptureResult(
                        success=False,
                        message=f"Focus reference optics capture failed: {optics_res.message}",
                        accepted=False,
                        phase="focus_reference",
                    )
                }
            if message_cb is not None:
                message_cb("Focus reference: applying session optics on mobile camera...")
            apply_res = self.camera.remote_apply_session_optics(optics_res.data or {})
            if not apply_res.success:
                if message_cb is not None:
                    message_cb(f"Focus reference: applying session optics failed: {apply_res.message}")
                return {
                    "capture_result": CaptureResult(
                        success=False,
                        message=f"Applying session optics failed: {apply_res.message}",
                        accepted=False,
                        phase="focus_reference",
                    )
                }
            status = None
            if isinstance(apply_res.data, dict) and isinstance(apply_res.data.get("status"), dict):
                status = apply_res.data.get("status")
            elif isinstance(optics_res.data, dict) and isinstance(optics_res.data.get("status"), dict):
                status = optics_res.data.get("status")
            if status is None:
                if message_cb is not None:
                    message_cb("Focus reference: session optics applied, fetching remote status...")
                ok_status, fetched_status, status_msg = self.camera.get_remote_status()
                if not ok_status or fetched_status is None:
                    if message_cb is not None:
                        message_cb(f"Focus reference: status fetch failed: {status_msg}")
                    return {
                        "capture_result": CaptureResult(
                            success=False,
                            message=f"Remote status fetch failed: {status_msg}",
                            accepted=False,
                            phase="focus_reference",
                        )
                    }
                status = fetched_status
            preset = self._extract_remote_camera_preset(status)
        else:
            if message_cb is not None:
                message_cb("Focus reference: locking local autofocus...")
            lock_res = self.camera.set_autofocus_lock(True)
            if not lock_res.success:
                if message_cb is not None:
                    message_cb(f"Focus reference: local autofocus lock failed: {lock_res.message}")
                return {
                    "capture_result": CaptureResult(
                        success=False,
                        message=lock_res.message,
                        accepted=False,
                        phase="focus_reference",
                    )
                }
            status = {
                "focus": {"locked": True, "focusDistance": None},
                "zoom": {"current": 1.0},
                "opticsProfile": {"manualFocusEnabled": False, "manualFocusDistance": None},
            }
            preset = {
                "zoom": 1.0,
                "manualFocusEnabled": False,
                "manualFocusDistance": None,
                "captureQuality": int(self.remote_capture_quality_spin.value()),
                "timestampMs": int(time.time() * 1000),
            }

        if self.esp.is_connected and self.laser_calib_active_mask:
            self._append_camera_log(f"ESP laser command: OFF mask={self.laser_calib_active_mask}")
            self.esp.lasers(self.laser_calib_active_mask, False)
        if message_cb is not None:
            message_cb("Focus reference: capturing image from camera...")
        ok, frame, msg = self._capture_frame_raw_retry(
            retries=2,
            backoff_sec=0.05,
            trace_label="Focus reference capture",
            trace_cb=message_cb,
        )
        if not ok or frame is None:
            if message_cb is not None:
                message_cb(f"Focus reference: capture failed: {msg}")
            return {"capture_result": CaptureResult(success=False, message=msg, accepted=False, phase="focus_reference")}
        oriented = self._oriented(frame)
        if message_cb is not None:
            message_cb(f"Focus reference: image captured ({msg}).")

        result = self.calibration.capture_focus_reference(oriented)
        if message_cb is not None:
            message_cb(f"Focus reference: {result.message}")
        return {"capture_result": result, "status": status, "preset": preset}

    def _capture_shared_calibration_pose(self, *, cancel_token=None, progress_cb=None, message_cb=None) -> CaptureResult:
        selected_mask = int(self.laser_calib_active_mask or 0)
        if selected_mask <= 0 and QThread.currentThread() is self.thread():
            selected_mask = (1 if self.laser_calib_use_l1_checkbox.isChecked() else 0) | (
                2 if self.laser_calib_use_l2_checkbox.isChecked() else 0
            )
        if selected_mask <= 0:
            return CaptureResult(
                success=False,
                message="Select Laser 1 and/or Laser 2 before shared calibration capture.",
                accepted=False,
                phase="shared",
            )
        self.laser_calib_active_mask = selected_mask
        if not self.esp.is_connected:
            return CaptureResult(
                success=False,
                message="ESP must be connected for shared calibration captures so laser OFF/ON pairs can be recorded.",
                accepted=False,
                phase="shared",
            )
        if message_cb is not None:
            message_cb("Shared calibration: turning lasers OFF and capturing reference image...")
        if self.esp.is_connected:
            self._append_camera_log(f"ESP laser command: OFF mask={selected_mask}")
            self.esp.lasers(selected_mask, False)
        ok_off, frame_off, msg_off = self._capture_frame_raw_retry(
            retries=2,
            backoff_sec=0.05,
            trace_label="Shared pose laser-OFF capture",
            trace_cb=message_cb,
        )
        if not ok_off or frame_off is None:
            if self.esp.is_connected:
                self._append_camera_log(f"ESP laser command: OFF mask={selected_mask}")
                self.esp.lasers(selected_mask, False)
            if message_cb is not None:
                message_cb(f"Shared calibration: laser-off capture failed: {msg_off}")
            return CaptureResult(success=False, message=msg_off, accepted=False, phase="shared")

        if message_cb is not None:
            message_cb("Shared calibration: turning lasers ON and capturing laser image...")
        self._append_camera_log(f"ESP laser command: ON mask={selected_mask}")
        self.esp.lasers(selected_mask, True)

        ok_on, frame_on, msg_on = self._capture_frame_raw_retry(
            retries=2,
            backoff_sec=0.05,
            trace_label="Shared pose laser-ON capture",
            trace_cb=message_cb,
        )
        self._append_camera_log(f"ESP laser command: OFF mask={selected_mask}")
        self.esp.lasers(selected_mask, False)
        if not ok_on or frame_on is None:
            if message_cb is not None:
                message_cb(f"Shared calibration: laser-on capture failed: {msg_on}")
            return CaptureResult(success=False, message=msg_on, accepted=False, phase="shared")

        result = self.calibration.capture_shared_pose_pair(
            self._oriented(frame_off),
            self._oriented(frame_on),
        )
        if message_cb is not None:
            message_cb(f"Shared calibration: {result.message}")
        return result

    def _capture_and_validate_camera_frame(self):
        ok, frame, msg = self._capture_frame_raw_retry(retries=3, backoff_sec=0.2)
        if not ok or frame is None:
            return CaptureResult(success=False, message=msg, accepted=False, phase="camera")
        return self.calibration.capture_camera_frame(self._oriented(frame))

    def _capture_and_validate_laser_frame(self):
        ok, frame, msg = self._capture_frame_raw_retry(retries=3, backoff_sec=0.2)
        if not ok or frame is None:
            return CaptureResult(success=False, message=msg, accepted=False, phase="laser")
        return self.calibration.capture_laser_frame(self._oriented(frame))

    def _capture_and_validate_axis_frame(self):
        ok, frame, msg = self._capture_frame_raw_retry(retries=3, backoff_sec=0.2)
        if not ok or frame is None:
            return CaptureResult(success=False, message=msg, accepted=False, phase="axis")
        return self.calibration.capture_axis_frame(self._oriented(frame))

    def _has_pending_calibration_jobs(self) -> bool:
        return (
            bool(self._calibration_capture_tasks or self._calibration_validate_tasks)
            or self.task_manager.is_running("calibration_task")
            or self._calibration_preset_pending
            or self._calibration_locking
            or self.task_manager.is_running("calibration_preset")
            or self.task_manager.is_running("calibration_lock")
            or self.task_manager.is_running("calibration_recompute")
        )

    def _calibration_pipeline_depth(self) -> int:
        return len(self._calibration_capture_tasks) + len(self._calibration_validate_tasks)

    def _next_calibration_task_key(self, phase: str) -> str:
        self._calibration_task_seq += 1
        return f"calibration_{phase}_{self._calibration_task_seq}"

    def _capture_frame_for_calibration(self) -> dict[str, Any]:
        ok, frame, msg = self._capture_frame_raw_retry(retries=3, backoff_sec=0.2)
        if not ok or frame is None:
            return {"ok": False, "message": msg}
        return {"ok": True, "frame": self._oriented(frame)}

    def _validate_calibration_frame(self, kind: str, frame: np.ndarray) -> CaptureResult:
        if kind == "capture_camera":
            return self.calibration.capture_camera_frame(frame)
        if kind == "capture_laser":
            return self.calibration.capture_laser_frame(frame)
        if kind == "capture_axis":
            return self.calibration.capture_axis_frame(frame)
        return CaptureResult(success=False, message=f"Unknown calibration capture kind: {kind}", accepted=False)

    def _queue_calibration_capture(self, phase: str) -> None:
        phase_map = {
            "camera": ("capture_camera", "Calibration frame queued."),
            "laser": ("capture_laser", "Laser frame queued."),
            "axis": ("capture_axis", "Axis frame queued."),
        }
        mapped = phase_map.get(phase)
        if mapped is None:
            self.statusBar().showMessage(f"Unknown calibration phase: {phase}", 2500)
            return
        kind, queued_message = mapped
        if self._calibration_preset_pending or self.task_manager.is_running("calibration_preset"):
            self.statusBar().showMessage("Calibration camera preset is still being prepared. Please wait.", 2500)
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Previous calibration capture is still being processed. Please wait.", 2500)
            return
        if phase == "camera" and not self._calibration_lock_ready and self.calibration.camera_valid_count > 0:
            self.statusBar().showMessage("Waiting for optics profile capture from the first accepted image.", 2500)
            return
        if self._calibration_pipeline_depth() >= self._calibration_pipeline_limit:
            self.statusBar().showMessage(
                f"Calibration pipeline is busy ({self._calibration_pipeline_depth()}/{self._calibration_pipeline_limit}).",
                2500,
            )
            return

        capture_key = self._next_calibration_task_key(f"{phase}_capture")
        self._calibration_capture_tasks.add(capture_key)

        def _on_capture_result(payload: Any) -> None:
            if not isinstance(payload, dict) or not payload.get("ok") or not isinstance(payload.get("frame"), np.ndarray):
                message = str((payload or {}).get("message", "Capture failed.")) if isinstance(payload, dict) else "Capture failed."
                self._handle_calibration_result(
                    kind,
                    CaptureResult(success=False, message=message, accepted=False, phase=phase),
                )
                return

            validate_key = self._next_calibration_task_key(f"{phase}_validate")
            self._calibration_validate_tasks.add(validate_key)
            frame = payload["frame"]
            handle = self.task_manager.submit_io(
                key=validate_key,
                fn=lambda frame=frame, kind=kind: self._validate_calibration_frame(kind, frame),
                lock_names=(),
                drop_if_running=False,
                on_result=lambda result: self._handle_calibration_result(kind, result),
                on_error=lambda message, tb: self.statusBar().showMessage(f"Calibration worker failed: {message}", 4500),
                on_finished=lambda key=validate_key: self._on_calibration_pipeline_stage_finished("validate", key),
            )
            if handle is None:
                self._calibration_validate_tasks.discard(validate_key)
                self.statusBar().showMessage("Calibration validation queue failed to start.", 2500)
                self._refresh_controls()
                return
            self._refresh_controls()

        handle = self.task_manager.submit_io(
            key=capture_key,
            fn=self._capture_frame_for_calibration,
            lock_names=("camera",),
            drop_if_running=False,
            on_result=_on_capture_result,
            on_error=lambda message, tb: self.statusBar().showMessage(f"Calibration capture failed: {message}", 4500),
            on_finished=lambda key=capture_key: self._on_calibration_pipeline_stage_finished("capture", key),
        )
        if handle is None:
            self._calibration_capture_tasks.discard(capture_key)
            self.statusBar().showMessage("Calibration capture queue failed to start.", 2500)
            self._refresh_controls()
            return

        self.statusBar().showMessage(queued_message, 1200)
        self._refresh_controls()

    def _on_calibration_pipeline_stage_finished(self, stage: str, key: str) -> None:
        if stage == "capture":
            self._calibration_capture_tasks.discard(key)
        else:
            self._calibration_validate_tasks.discard(key)
        self._on_calibration_task_finished()

    def _start_calibration_task(
        self,
        kind: str,
        fn: Callable[[], Any],
        *,
        lock_names: tuple[str, ...] = ("file",),
    ) -> None:
        handle = self.task_manager.submit_io(
            key="calibration_task",
            fn=fn,
            lock_names=lock_names,
            drop_if_running=True,
            on_message=self._append_camera_log,
            on_result=lambda result: self._handle_calibration_result(kind, result),
            on_error=lambda message, tb: (self._append_camera_log(f"Calibration task failed: {message}"), self.statusBar().showMessage(f"Calibration worker failed: {message}", 4500)),
            on_finished=self._on_calibration_task_finished,
        )
        if handle is None:
            self.statusBar().showMessage("Calibration task already running.", 2200)
            return
        self._refresh_controls()

    def _handle_calibration_result(self, kind: str, result: Any) -> None:
        if kind == "capture_focus_reference":
            self._awaiting_calibration_focus_point = False
            self._update_preview_click_state()
            payload = result if isinstance(result, dict) else {}
            capture_result = payload.get("capture_result") if isinstance(payload.get("capture_result"), CaptureResult) else None
            if capture_result is None:
                capture_result = CaptureResult(False, "Focus reference step failed.", accepted=False, phase="focus_reference")
            if capture_result.success:
                status = payload.get("status") if isinstance(payload.get("status"), dict) else None
                preset = payload.get("preset") if isinstance(payload.get("preset"), dict) else None
                if status is not None:
                    self.calibration_lock_state = status
                    self.calibration.set_camera_lock_state(status)
                    self.calibration_lock_status_label.setText(self._format_lock_state(status))
                else:
                    self.calibration_lock_status_label.setText("Optics profile: locked")
                if preset is not None:
                    self.calibration.set_camera_preset(preset)
                self._calibration_lock_ready = True
                self._append_camera_log("Focus reference accepted. Session optics stored for the rest of calibration.")
            else:
                self.calibration_lock_status_label.setText(f"Optics profile: failed ({capture_result.message})")
                self._append_camera_log(f"Focus reference failed: {capture_result.message}")
                if self.calibration.state == CalibrationState.CAPTURE_FOCUS_REFERENCE:
                    self._awaiting_calibration_focus_point = True
                    self._update_preview_click_state()
            self.statusBar().showMessage(capture_result.message, 2500 if not capture_result.success else 1800)
        elif kind == "capture_auto_shared":
            payload = result if isinstance(result, dict) else {}
            focus_result = payload.get("focus_result") if isinstance(payload.get("focus_result"), CaptureResult) else None
            if focus_result is not None and focus_result.success:
                status = payload.get("status") if isinstance(payload.get("status"), dict) else None
                preset = payload.get("preset") if isinstance(payload.get("preset"), dict) else None
                if status is not None:
                    self.calibration_lock_state = status
                    self.calibration.set_camera_lock_state(status)
                    self.calibration_lock_status_label.setText(self._format_lock_state(status))
                else:
                    self.calibration_lock_status_label.setText("Optics profile: locked")
                if preset is not None:
                    self.calibration.set_camera_preset(preset)
                self._calibration_lock_ready = True
                self._append_camera_log("Automated capture: focus reference accepted and session optics stored.")
            elif focus_result is not None and not focus_result.success:
                self._append_camera_log(f"Automated capture focus-reference failed: {focus_result.message}")
            captures = payload.get("captures") if isinstance(payload.get("captures"), list) else []
            success_count = sum(
                1
                for item in captures
                if isinstance(item, dict) and isinstance(item.get("result"), CaptureResult) and item["result"].success
            )
            if payload.get("success"):
                self._append_camera_log(
                    f"Automated capture complete: {success_count} shared pose(s) saved. Total captured poses={self.calibration.shared_pose_count}."
                )
                self.statusBar().showMessage(str(payload.get("message", "Automated calibration capture completed.")), 3200)
            else:
                self._append_camera_log(f"Automated capture stopped: {str(payload.get('message', 'Capture failed.'))}")
                self.statusBar().showMessage(str(payload.get("message", "Automated capture failed.")), 4500)
        elif kind == "capture_shared":
            self._append_camera_log(f"Shared calibration capture: {result.message}")
            self._append_camera_log(
                "Shared counts: captured=%d/%d, last_valid_checkerboard=%d/%d, last_valid_laser=%d/%d, last_valid_axis=%d/%d, state=%s"
                % (
                    self.calibration.shared_pose_count,
                    self._camera_required_samples(),
                    self.calibration.camera_valid_count,
                    self._camera_required_samples(),
                    self.calibration.laser_valid_count,
                    self._camera_required_samples(),
                    self.calibration.axis_valid_count,
                    max(8, self._camera_required_samples()),
                    self.calibration.state,
                )
            )
            self.statusBar().showMessage(result.message, 2500 if not result.success else 1500)
        elif kind.startswith("capture_"):
            self.statusBar().showMessage(result.message, 2500 if not result.success else 1200)
            if (
                kind == "capture_camera"
                and getattr(result, "accepted", False)
                and self.calibration.camera_valid_count == 1
                and not self._calibration_locking
            ):
                self._lock_camera_for_calibration()
        elif kind == "run_camera":
            self.statusBar().showMessage(result.message, 4500)
            if result.success:
                self.current_camera_part = self.calibration.camera_solution
                if self.esp.is_connected:
                    self._set_laser_calibration_lasers(True)
                else:
                    self.statusBar().showMessage(
                        "ESP not connected. Turn ON laser manually for laser-capture phase.",
                        5000,
                    )
        elif kind == "run_laser":
            self.statusBar().showMessage(result.message, 4500)
            if result.success:
                self.current_laser_part = self.calibration.laser_solution
        elif kind == "run_axis":
            self.statusBar().showMessage(result.message, 4500)
        elif kind == "run_shared":
            self._append_camera_log(f"Shared calibration processing result: {result.message}")
            self.statusBar().showMessage(result.message, 5000)
            if result.success:
                self.current_camera_part = self.calibration.camera_solution
                self.current_laser_part = self.calibration.laser_solution
        elif kind == "save_bundle":
            self.statusBar().showMessage(result.message, 5000)
            if result.success and result.json_path is not None:
                self.statusBar().showMessage(f"Calibration saved: {result.json_path}", 5000)

    def _on_calibration_task_finished(self) -> None:
        self._set_laser_calibration_lasers(False)
        if self.calibration.state in {CalibrationState.IDLE, CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}:
            self._calibration_alignment_overlay = False
            self._awaiting_calibration_focus_point = False
        self._update_preview_click_state()
        self._append_camera_log(f"Calibration task finished. State={self.calibration.state}")
        self._update_calib_views()
        self._update_calibration_labels()
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _run_shared_calibration(self) -> None:
        if self.calibration.state not in {CalibrationState.CAPTURE_SHARED, CalibrationState.RUN_SHARED_CAL}:
            self.statusBar().showMessage("Capture the focus reference and shared calibration poses first.", 3200)
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Please wait for the current calibration step to finish.", 3000)
            return
        self._start_calibration_task("run_shared", self.calibration.run_shared_calibration)
        self._append_camera_log("Processing all captured shared OFF/ON poses in one batch...")
        self.statusBar().showMessage("Batch-processing shared calibration images...", 2200)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _run_camera_calibration(self) -> None:
        if self.calibration.state != CalibrationState.RUN_CAMERA_CAL:
            self.statusBar().showMessage("Camera calibration is not ready yet.", 3000)
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Please wait for pending frame analysis.", 3000)
            return
        self._start_calibration_task("run_camera", self.calibration.run_camera_calibration)
        self.statusBar().showMessage("Running camera calibration...", 2000)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _run_laser_calibration(self) -> None:
        if self.calibration.state != CalibrationState.RUN_LASER_CAL:
            self.statusBar().showMessage("Laser calibration is not ready yet.", 3000)
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Please wait for pending frame analysis.", 3000)
            return
        self._set_laser_calibration_lasers(False)
        self._start_calibration_task("run_laser", self.calibration.run_laser_calibration)
        self.statusBar().showMessage("Running laser plane calibration...", 2000)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _run_axis_calibration(self) -> None:
        if self.calibration.state != CalibrationState.RUN_AXIS_CAL:
            self.statusBar().showMessage("Axis calibration is not ready yet.", 3000)
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Please wait for pending frame analysis.", 3000)
            return
        self._start_calibration_task("run_axis", self.calibration.run_axis_calibration)
        self.statusBar().showMessage("Running turntable axis calibration...", 2000)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _validate_calibration(self) -> None:
        if self.calibration.state not in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}:
            self.statusBar().showMessage("Full calibration is not ready yet.", 3000)
            return
        self.calibration_report_text.setPlainText(self.calibration.build_validation_report())
        self._update_calibration_labels()

    def _save_calibration_bundle(self) -> None:
        if self.calibration.state not in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}:
            self.statusBar().showMessage("Complete camera + laser + axis calibration first.", 3000)
            return
        if self._has_pending_calibration_jobs():
            self.statusBar().showMessage("Please wait for pending calibration tasks.", 3000)
            return
        output_name = self.calibration_output_name_input.text().strip()
        if not output_name:
            self.statusBar().showMessage("Enter a calibration name before saving.", 3000)
            return
        self._start_calibration_task(
            "save_bundle",
            lambda: self.calibration.save_bundle(output_name, False),
        )
        self.statusBar().showMessage("Saving full calibration bundle...", 2000)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _load_calibration_raw_images(self) -> None:
        base_dir = str(calibration_root())
        folder = QFileDialog.getExistingDirectory(self, "Select Calibration Folder", base_dir)
        if not folder:
            return
        session_dir = Path(folder)
        raw_root = session_dir / "raw_images"
        if not raw_root.exists():
            QMessageBox.warning(self, "Raw images missing", f"raw_images folder not found in {session_dir}")
            return
        def _count_images(path: Path) -> int:
            if not path.exists():
                return 0
            return len(
                list(path.rglob("*.png"))
                + list(path.rglob("*.jpg"))
                + list(path.rglob("*.jpeg"))
                + list(path.rglob("*.PNG"))
                + list(path.rglob("*.JPG"))
                + list(path.rglob("*.JPEG"))
            )

        camera_files = _count_images(raw_root / "camera")
        laser_files = _count_images(raw_root / "laser")
        axis_candidates = [
            raw_root / "axis",
            raw_root / "axis_calibration",
            raw_root / "axis_calib",
            raw_root / "turntable_axis",
            raw_root / "axis_images",
        ]
        axis_dir = next((d for d in axis_candidates if d.exists()), raw_root / "axis")
        axis_files = _count_images(axis_dir)
        res_text = "-"
        for sample in sorted((raw_root / "camera").glob("*.*")):
            img = cv2.imread(str(sample), cv2.IMREAD_COLOR)
            if img is not None:
                res_text = resolution_text(img.shape[1], img.shape[0])
                break
        cal_json = session_dir / "calibration.json"
        cal_status = "missing"
        pattern_text = "-"
        if cal_json.exists():
            cal_status = "present"
            try:
                payload = json.loads(cal_json.read_text(encoding="utf-8"))
                pattern = payload.get("pattern") or {}
                inner = pattern.get("inner_corners") or {}
                cols = inner.get("cols")
                rows = inner.get("rows")
                size = pattern.get("square_size_mm")
                if cols and rows and size:
                    pattern_text = f"{cols}x{rows} @ {size}mm"
                    self.calibration_inner_cols_spin.setValue(int(cols))
                    self.calibration_inner_rows_spin.setValue(int(rows))
                    self.calibration_square_mm_spin.setValue(float(size))
            except Exception:
                pass
        self.calibration_raw_session_dir = session_dir
        self.calibration_raw_info_label.setText(
            f"Loaded: {session_dir.name} | camera={camera_files} laser={laser_files} axis={axis_files} "
            f"| resolution={res_text} | pattern={pattern_text} | calibration.json={cal_status}"
        )
        self.calibration_recompute_button.setEnabled(True)
        self.calibration_recompute_status_label.setText("Ready to recompute from raw images.")

    def _recompute_calibration_from_raw(self) -> None:
        if self.calibration_raw_session_dir is None:
            self.statusBar().showMessage("Load calibration raw images first.", 3000)
            return
        if self.task_manager.is_running("calibration_recompute"):
            self.statusBar().showMessage("Recompute already running.", 3000)
            return

        session_dir = self.calibration_raw_session_dir
        display_name = self.calibration_output_name_input.text().strip() or session_dir.name

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):
            return self.calibration.recompute_from_raw_images(
                session_dir=session_dir,
                display_name=display_name,
                inner_cols=self.calibration_inner_cols_spin.value(),
                inner_rows=self.calibration_inner_rows_spin.value(),
                square_size_mm=float(self.calibration_square_mm_spin.value()),
                laser_mode=self._laser_mode_label(),
                required_pose_count=self._camera_required_samples(),
                progress_cb=progress_cb,
                message_cb=message_cb,
                cancel_token=cancel_token,
            )

        def _on_progress(payload: Any) -> None:
            if isinstance(payload, tuple) and len(payload) == 3:
                idx, total, stage = payload
                self.calibration_recompute_status_label.setText(f"{stage}: {idx}/{total}")
                return
            if isinstance(payload, list) and len(payload) == 3:
                idx, total, stage = payload
                self.calibration_recompute_status_label.setText(f"{stage}: {idx}/{total}")
                return
            if isinstance(payload, dict):
                idx = int(payload.get("idx", 0))
                total = int(payload.get("total", 0))
                stage = str(payload.get("stage", "progress"))
                self.calibration_recompute_status_label.setText(f"{stage}: {idx}/{total}")

        def _on_result(result: Any) -> None:
            if hasattr(result, "success") and result.success:
                self.statusBar().showMessage(result.message, 4000)
                if result.json_path:
                    self.statusBar().showMessage(f"Recomputed: {result.json_path}", 5000)
            else:
                message = getattr(result, "message", "Recompute failed.")
                self.statusBar().showMessage(message, 5000)
            self._update_calib_views()
            self._update_calibration_labels()
            self._update_calibration_workflow_controls()
            self._refresh_controls()

        def _on_error(message: str, tb: str) -> None:
            self.calibration_recompute_status_label.setText("Recompute failed.")
            self.statusBar().showMessage(f"Recompute failed: {message}", 5000)

        self.calibration_recompute_status_label.setText("Recompute running...")
        self.task_manager.submit_io(
            key="calibration_recompute",
            fn=_job,
            lock_names=("file",),
            on_progress=_on_progress,
            on_message=lambda msg: self.calibration_recompute_status_label.setText(msg),
            on_result=_on_result,
            on_error=_on_error,
            on_finished=self._on_calibration_task_finished,
        )

    def _abort_laser_calibration_capture(self) -> None:
        if self.calibration.state != CalibrationState.CAPTURE_LASER:
            return
        if not self._confirm_abort_calibration():
            return
        self.statusBar().showMessage("Calibration aborted.", 3000)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _capture_laser_calibration_frame(self) -> None:
        if self.calibration.state != CalibrationState.CAPTURE_LASER:
            self.statusBar().showMessage("Laser capture phase is not active.", 3500)
            return
        if not self.esp.is_connected:
            self.statusBar().showMessage(
                "ESP not connected. Ensure laser is manually ON while capturing laser calibration frames.",
                4500,
            )
        self._queue_calibration_capture("laser")
        self._update_calibration_workflow_controls()

    def _abort_axis_calibration_capture(self) -> None:
        if self.calibration.state != CalibrationState.CAPTURE_AXIS:
            return
        if not self._confirm_abort_calibration():
            return
        self.statusBar().showMessage("Calibration aborted.", 3000)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _capture_axis_calibration_frame(self) -> None:
        if self.calibration.state != CalibrationState.CAPTURE_AXIS:
            self.statusBar().showMessage("Axis capture phase is not active.", 3500)
            return
        self._queue_calibration_capture("axis")
        self._update_calibration_workflow_controls()

    def _pick_bundle(self, title: str) -> Optional[Path]:
        root = calibration_root()
        root.mkdir(parents=True, exist_ok=True)
        selected_dir = QFileDialog.getExistingDirectory(self, title, str(root))
        if not selected_dir:
            return None
        path = Path(selected_dir) / "calibration.json"
        return path if path.exists() else None

    def _validate_loaded_full_bundle(self, payload: dict[str, Any]) -> tuple[bool, str, list[str]]:
        warnings: list[str] = []
        camera = payload.get("camera") or {}
        intr = payload.get("camera_intrinsics") or {}
        laser = payload.get("laser") or {}
        laser_legacy = payload.get("laser_plane") or {}
        axis = payload.get("axis") or {}

        camera_matrix = camera.get("cameraMatrix") or intr.get("camera_matrix")
        dist_coeffs = camera.get("distCoeffs") or intr.get("dist_coeffs")
        if camera_matrix is None or dist_coeffs is None:
            return False, "Camera intrinsics are missing in calibration.", warnings

        laser_plane = laser.get("plane_A_B_C_D") or laser_legacy.get("plane_A_B_C_D")
        if laser_plane is None or len(laser_plane) != 4:
            return False, "Laser plane coefficients are missing.", warnings

        if not isinstance(axis, dict) or not bool(axis.get("available", False)):
            return False, "Turntable axis solution is missing.", warnings
        axis_point = axis.get("axis_point")
        axis_dir = axis.get("axis_direction")
        if not axis_point or not axis_dir or len(axis_point) != 3 or len(axis_dir) != 3:
            return False, "Turntable axis point/direction is incomplete.", warnings

        current_identity = self._camera_identity()
        cal_identity = payload.get("camera_identity") or {}
        cal_rotate = cal_identity.get("rotate_90_ccw")
        if cal_rotate is not None and bool(cal_rotate) != bool(self.rotate_capture_checkbox.isChecked()):
            return (
                False,
                "Rotate 90deg CCW setting does not match calibration. Toggle it to match calibration before scan.",
                warnings,
            )

        cal_res = (
            (cal_identity.get("resolution") or {}).get("width"),
            (cal_identity.get("resolution") or {}).get("height"),
        )
        cur_res = (
            (current_identity.get("resolution") or {}).get("width"),
            (current_identity.get("resolution") or {}).get("height"),
        )
        if all(isinstance(v, int) and v > 0 for v in (*cal_res, *cur_res)) and cal_res != cur_res:
            warnings.append(
                f"Resolution mismatch (calibration {cal_res[0]}x{cal_res[1]} vs current {cur_res[0]}x{cur_res[1]})."
            )

        cal_hash = (
            payload.get("camera_identity_hash")
            or payload.get("camera_source_id_hash")
            or intr.get("camera_identity_hash")
            or ""
        )
        cur_hash = self.calibration.compute_camera_identity_hash(current_identity)
        if cal_hash and cal_hash != cur_hash:
            warnings.append("Camera source hash differs from current camera source.")

        return True, "", warnings

    def _update_scan_bundle_banner(self) -> None:
        if self.loaded_full_bundle is None:
            self.scan_bundle_status_banner.setText("No calibration loaded.")
            if hasattr(self, "dynamic_bundle_status_banner"):
                self.dynamic_bundle_status_banner.setText("No calibration loaded.")
            return
        if self.loaded_full_bundle_valid:
            if self.loaded_full_bundle_warnings:
                text = "Calibration loaded with warnings:\n- " + "\n- ".join(self.loaded_full_bundle_warnings)
            else:
                text = "Calibration valid. Ready to scan."
        else:
            text = f"Calibration invalid for scan: {self.loaded_full_bundle_block_reason}"
        self.scan_bundle_status_banner.setText(text)
        if hasattr(self, "dynamic_bundle_status_banner"):
            self.dynamic_bundle_status_banner.setText(text)

    def _revalidate_loaded_bundle(self) -> None:
        if self.loaded_full_bundle is None:
            self.loaded_full_bundle_valid = False
            self.loaded_full_bundle_block_reason = ""
            self.loaded_full_bundle_warnings = []
            return
        valid, block_reason, warnings = self._validate_loaded_full_bundle(self.loaded_full_bundle)
        self.loaded_full_bundle_valid = valid
        self.loaded_full_bundle_block_reason = block_reason
        self.loaded_full_bundle_warnings = warnings

    def _update_calibration_labels(self) -> None:
        if self.calibration.shared_pose_count <= 0:
            status_text = "Validation status: no shared poses captured yet."
        elif self.calibration.validation_dirty:
            status_text = (
                f"Validation status: {self.calibration.shared_pose_count} captured pose(s) pending Process Calibration."
            )
        elif self.calibration.state in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}:
            status_text = "Validation status: calibration processed successfully."
        else:
            status_text = "Validation status: last batch-processing results shown below."
        self.calibration_valid_count_label.setText(status_text)
        self.calibration_invalid_count_label.setText(
            "Invalid from last process: "
            f"camera {self.calibration.camera_invalid_count}, "
            f"laser {self.calibration.laser_invalid_count}, "
            f"axis {self.calibration.axis_invalid_count}"
        )
        cam = self.calibration.camera_solution or {}
        err = float(cam.get("reprojection_error", 0.0) or 0.0)
        self.calibration_reprojection_label.setText(
            "Reprojection error: -" if not cam else f"Reprojection error: {err:.4f}px"
        )
        if hasattr(self, "calibration_spectrum_status_label"):
            path = self.calibration.spectrum_dial_path
            name = path.name if path is not None else "Spectrum_dial"
            self.calibration_spectrum_status_label.setText(f"Spectrum_dial: {name}")

    def _reload_spectrum_dial(self, silent: bool = False) -> None:
        result = self.calibration.reload_spectrum_dial()
        path = self.calibration.spectrum_dial_path
        if hasattr(self, "calibration_spectrum_status_label"):
            if path is not None:
                self.calibration_spectrum_status_label.setText(f"Spectrum_dial: {path.name}")
            else:
                self.calibration_spectrum_status_label.setText("Spectrum_dial: -")
        if not silent:
            self.statusBar().showMessage(result.message, 4000)

    def _extract_remote_camera_preset(self, status: dict[str, Any]) -> dict[str, Any]:
        zoom = status.get("zoom") or {}
        focus = status.get("focus") or {}
        exposure = status.get("exposure") or {}
        capture = status.get("capture") or {}
        optics = status.get("opticsProfile") or {}
        return {
            "zoom": float(zoom.get("current", 1.0) or 1.0),
            "manualFocusEnabled": bool(optics.get("manualFocusEnabled", False)),
            "manualFocusDistance": optics.get("manualFocusDistance", focus.get("focusDistance")),
            "exposureOffset": float(exposure.get("offset", 0.0) or 0.0),
            "captureQuality": int(capture.get("quality", self.remote_capture_quality_spin.value()) or 95),
            "timestampMs": int(time.time() * 1000),
        }

    def _extract_optics_profile_payload(self, payload: Optional[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {}
        profile: dict[str, Any] = {}
        for key in (
            "manualFocusEnabled",
            "manualFocusDistance",
            "minimumFocusDistance",
            "focusState",
            "focusDistance",
            "timestampMs",
        ):
            if key in payload:
                profile[key] = payload[key]
        return profile

    def _prepare_calibration_camera_preset(self) -> Optional[dict[str, Any]]:
        if not self.camera.uses_http_api:
            return {
                "zoom": 1.0,
                "manualFocusEnabled": False,
                "manualFocusDistance": None,
                "exposureOffset": 0.0,
                "captureQuality": int(self.remote_capture_quality_spin.value()),
                "timestampMs": int(time.time() * 1000),
            }

        self.camera.remote_set_capture_quality(self.remote_capture_quality_spin.value())
        self.camera.remote_apply_laser_preset()
        ok, status, _ = self.camera.get_remote_status()
        if not ok or status is None:
            return None
        return self._extract_remote_camera_preset(status)

    def _format_lock_state(self, state: Optional[dict[str, Any]]) -> str:
        if not state:
            return "Optics profile: -"
        focus = state.get("focus") or {}
        zoom = state.get("zoom") or {}
        optics = state.get("opticsProfile") or {}
        focus_distance = optics.get("manualFocusDistance", focus.get("focusDistance"))
        zoom_text = zoom.get("current", "-")
        focus_text = "-" if focus_distance is None else f"{float(focus_distance):.4f}D"
        mode_text = "manual" if optics.get("manualFocusEnabled") else "auto"
        return f"Optics profile: focus={focus_text} ({mode_text}), zoom={zoom_text}"

    def _abort_calibration_without_prompt(self, message: str = "Calibration aborted.") -> None:
        if self.calibration.state == CalibrationState.IDLE:
            return
        self.task_manager.cancel("calibration_preset")
        self.task_manager.cancel("calibration_lock")
        self.task_manager.cancel("calibration_task")
        for key in tuple(self._calibration_capture_tasks):
            self.task_manager.cancel(key)
        for key in tuple(self._calibration_validate_tasks):
            self.task_manager.cancel(key)
        self.auto_capture_timer.stop()
        self._set_laser_calibration_lasers(False)
        self.calibration.abort_capture()
        self._calibration_preset_pending = False
        self._calibration_locking = False
        self._calibration_lock_ready = False
        self._delete_session_dir_async(
            self.calibration_session_dir,
            key="delete_calibration_session",
            done_message="Calibration session deleted.",
        )
        self.calibration_session_dir = None
        self.statusBar().showMessage(message, 3200)
        self._update_calibration_workflow_controls()
        self._refresh_controls()

    def _abort_scan_without_prompt(self, message: str = "Scan aborted.") -> None:
        self.scan_abort_event.set()
        self.task_manager.cancel("scan_preflight_task")
        self.task_manager.cancel("scan_run_task")
        self.task_manager.cancel("pointcloud_task")
        if self.esp.is_connected:
            self._queue_esp("ABORT", self.esp.abort, allow_during_scan=True)
        self._delete_session_dir_async(
            self.scan_session_dir,
            key="delete_scan_session",
            done_message="Scan session deleted.",
        )
        self.scan_session_dir = None
        self.scan_mode = "idle"
        self.scan_status_label.setText("Idle")
        self.statusBar().showMessage(message, 3200)
        self._refresh_controls()
        self._update_header()

    def _lock_camera_for_calibration(self) -> None:
        if self.task_manager.is_running("calibration_lock"):
            return
        if self.calibration.state == CalibrationState.IDLE:
            self.statusBar().showMessage("Start calibration session first.", 3000)
            return

        self._calibration_locking = True
        self._calibration_lock_ready = False
        self.calibration_lock_status_label.setText("Optics profile: capturing from first image...")
        self._refresh_controls()

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):
            warnings: list[str] = []
            if self.camera.uses_http_api:
                res = self.camera.remote_capture_optics_profile()
                if not res.success:
                    return {"ok": False, "message": res.message, "warnings": [res.message]}
                ok, status, status_msg = self.camera.get_remote_status()
                if not ok or status is None:
                    return {"ok": False, "message": status_msg, "warnings": [status_msg]}
                status["opticsProfile"] = self._extract_optics_profile_payload(res.data)
                return {"ok": True, "status": status, "warnings": warnings, "message": "Optics profile captured."}

            lock_res = self.camera.set_autofocus_lock(True)
            status = {
                "focus": {"locked": lock_res.success, "focusDistance": None},
                "zoom": {"current": 1.0},
                "opticsProfile": {
                    "manualFocusEnabled": False,
                    "manualFocusDistance": None,
                    "autofocusDisabled": bool(lock_res.success),
                },
            }
            if not lock_res.success:
                warnings.append(lock_res.message)
            return {"ok": lock_res.success, "status": status, "warnings": warnings, "message": lock_res.message}

        def _on_result(outcome: Any) -> None:
            self._calibration_locking = False
            if not isinstance(outcome, dict):
                self.calibration_lock_status_label.setText("Optics profile: failed")
                self._refresh_controls()
                return
            status = outcome.get("status") if isinstance(outcome.get("status"), dict) else None
            if status:
                self.calibration_lock_state = status
                self.calibration.set_camera_lock_state(status)
                preset = self._extract_remote_camera_preset(status)
                self.calibration.set_camera_preset(preset)
                self.calibration_lock_status_label.setText(self._format_lock_state(status))
            else:
                self.calibration_lock_status_label.setText("Optics profile: unavailable")

            proceed = True
            warnings = outcome.get("warnings") if isinstance(outcome.get("warnings"), list) else []
            if warnings:
                warning_text = "Optics profile warnings:\n- " + "\n- ".join(str(w) for w in warnings)
                warning_text += "\n\nContinue anyway?"
                reply = QMessageBox.question(
                    self,
                    "Optics Profile Warning",
                    warning_text,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                proceed = reply == QMessageBox.StandardButton.Yes

            if not proceed:
                self._abort_calibration_without_prompt("Calibration cancelled due to optics profile warning.")
                return

            if not outcome.get("ok") and not status:
                self.statusBar().showMessage(str(outcome.get("message", "Optics capture failed.")), 4000)
            self._calibration_lock_ready = True
            self._refresh_controls()

        self.task_manager.submit_io(
            key="calibration_lock",
            fn=_job,
            lock_names=("camera",),
            on_message=self._append_scan_log,
            on_result=_on_result,
            on_error=lambda message, tb: self._on_lock_error(message, calibration=True),
            on_finished=self._on_scan_task_finished,
        )

    def _lock_camera_for_scan(self) -> None:
        if self.task_manager.is_running("scan_lock"):
            return
        if self.scan_session_dir is None:
            self.statusBar().showMessage("Start scan session first.", 3000)
            return

        self._scan_locking = True
        self._scan_lock_ready = False
        self.scan_lock_status_label.setText("Optics profile: applying...")
        self._refresh_controls()

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):
            warnings: list[str] = []
            profile = dict(self.pending_scan_camera_preset or {})
            if self.camera.uses_http_api and profile:
                res = self.camera.remote_apply_preset_values(profile)
                if not res.success:
                    return {"ok": False, "message": res.message, "warnings": [res.message]}
                ok, status, status_msg = self.camera.get_remote_status()
                if not ok or status is None:
                    return {"ok": False, "message": status_msg, "warnings": [status_msg]}
                status["opticsProfile"] = profile
                return {"ok": True, "status": status, "warnings": warnings, "message": "Saved optics profile applied."}
            if not self.camera.uses_http_api:
                lock_res = self.camera.set_autofocus_lock(True)
                status = {
                    "focus": {"locked": lock_res.success, "focusDistance": None},
                    "zoom": {"current": 1.0},
                    "opticsProfile": {"manualFocusEnabled": False, "manualFocusDistance": None},
                }
                if not lock_res.success:
                    warnings.append(lock_res.message)
                return {"ok": lock_res.success, "status": status, "warnings": warnings, "message": lock_res.message}
            return {"ok": True, "status": {"opticsProfile": {}}, "warnings": [], "message": "No saved optics profile."}

        def _on_result(outcome: Any) -> None:
            self._scan_locking = False
            if not isinstance(outcome, dict):
                self.scan_lock_status_label.setText("Optics profile: failed")
                self._refresh_controls()
                return
            status = outcome.get("status") if isinstance(outcome.get("status"), dict) else None
            if status:
                self.scan_lock_state = status
                self.scan_lock_status_label.setText(self._format_lock_state(status))
                if self.scan_manifest:
                    self.scan_manifest["camera_lock_state"] = status
                    self._write_scan_manifest(self.scan_manifest)
            else:
                self.scan_lock_status_label.setText("Optics profile: unavailable")

            proceed = True
            warnings = outcome.get("warnings") if isinstance(outcome.get("warnings"), list) else []
            if warnings:
                warning_text = "Optics profile warnings:\n- " + "\n- ".join(str(w) for w in warnings)
                warning_text += "\n\nContinue anyway?"
                reply = QMessageBox.question(
                    self,
                    "Optics Profile Warning",
                    warning_text,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                proceed = reply == QMessageBox.StandardButton.Yes

            if not proceed:
                self._scan_start_pending = False
                self._abort_scan_without_prompt("Scan cancelled due to optics profile warning.")
                return

            if not outcome.get("ok") and not status:
                self.statusBar().showMessage(str(outcome.get("message", "Optics apply failed.")), 4000)
            self._scan_lock_ready = True
            self._refresh_controls()
            self._update_header()
            if self._scan_start_pending:
                self._scan_start_pending = False
                self._start_scan_run_task()

        self.task_manager.submit_io(
            key="scan_lock",
            fn=_job,
            lock_names=("camera",),
            on_message=self._append_scan_log,
            on_result=_on_result,
            on_error=lambda message, tb: self._on_lock_error(message, calibration=False),
            on_finished=self._on_scan_task_finished,
        )

    def _on_lock_error(self, message: str, *, calibration: bool) -> None:
        if calibration:
            self._calibration_locking = False
            self.calibration_lock_status_label.setText("Optics profile: failed")
            self._refresh_controls()
            self.statusBar().showMessage(f"Optics profile failed: {message}", 4500)
        else:
            self._scan_locking = False
            self.scan_lock_status_label.setText("Optics profile: failed")
            self._refresh_controls()
            self.statusBar().showMessage(f"Optics profile failed: {message}", 4500)

    def _update_calib_views(self) -> None:
        mode = self.calibration_view_mode_combo.currentText()
        payload = self.calibration.bundle_payload or {}
        cam = self.calibration.camera_solution or {}
        laser = self.calibration.laser_solution or {}
        axis = self.calibration.axis_solution or {}
        ready = self.calibration.state in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}
        simple = [
            f"State: {self.calibration.state}",
            f"Camera solved: {'yes' if bool(cam) else 'no'}",
            f"Laser solved: {'yes' if bool(laser) else 'no'}",
            f"Axis solved: {'yes' if bool(axis) else 'no'}",
            f"Bundle ready: {'yes' if ready else 'no'}",
        ]
        self.calibration_simple_label.setText("\n".join(simple))
        self.calibration_advanced_text.setPlainText(
            json.dumps(
                payload
                if payload
                else {
                    "state": self.calibration.state,
                    "camera": cam,
                    "laser": laser,
                    "axis": axis,
                },
                indent=2,
            )
        )
        self.calibration_advanced_text.setVisible(mode == "Advanced")

    def _on_tab_changed(self, index: int) -> None:
        if self.tabs.tabText(index) == "ESP settings":
            self._refresh_esp_ports()
            if not self.esp.is_connected:
                self.esp_ports_timer.start()
        else:
            self.esp_ports_timer.stop()

    def _refresh_esp_ports(self) -> None:
        if self.task_manager.is_running("esp_ports"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            return self.esp.list_ports()

        def _done(ports: Any) -> None:
            if not isinstance(ports, list):
                ports = []
            selected = self.esp_port_combo.currentText()
            self.esp_port_combo.clear()
            self.esp_port_combo.addItems(ports)
            if selected:
                idx = self.esp_port_combo.findText(selected)
                if idx >= 0:
                    self.esp_port_combo.setCurrentIndex(idx)
                    return
            preferred_ports = ["COM6"] if sys.platform.startswith("win") else ["/dev/ttyACM0", "/dev/ttyUSB0"]
            for preferred in preferred_ports:
                idx = self.esp_port_combo.findText(preferred)
                if idx >= 0:
                    self.esp_port_combo.setCurrentIndex(idx)
                    return
            if ports:
                self.esp_port_combo.setCurrentIndex(0)

        self.task_manager.submit_io(
            key="esp_ports",
            fn=_job,
            lock_names=(),
            on_result=_done,
        )

    def _connect_esp(self) -> None:
        port = self.esp_port_combo.currentText().strip()
        if not port:
            self.statusBar().showMessage("Select COM port first.", 3000)
            return
        if self.task_manager.is_running("esp_connect"):
            return

        def _done(res: Any) -> None:
            message = str(getattr(res, "message", "ESP connect finished."))
            self._append_esp_log(message)
            self.statusBar().showMessage(message, 3500)
            if self.esp.is_connected:
                self.esp_ports_timer.stop()
            self._refresh_controls()
            self._update_header()

        self.task_manager.submit_io(
            key="esp_connect",
            fn=self.esp.connect,
            args=(port, 115200),
            lock_names=("esp",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"ESP connect failed: {message}", 4000),
            on_finished=self._refresh_controls,
        )

    def _disconnect_esp(self) -> None:
        if self.task_manager.is_running("esp_disconnect"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            self._esp_queue.clear()
            self._esp_running = False
            self.esp.disconnect(safe=True)
            return EspResult(True, "ESP disconnected.")

        def _done(res: Any) -> None:
            self._set_laser_toggle_states(master=False, l1=False, l2=False)
            self._suppress_esp_toggle_events = True
            try:
                self.esp_led_toggle.setChecked(False)
            finally:
                self._suppress_esp_toggle_events = False
            self._append_esp_log(str(getattr(res, "message", "ESP disconnected.")))
            self._refresh_controls()
            self._update_header()

        self.task_manager.submit_io(
            key="esp_disconnect",
            fn=_job,
            lock_names=("esp",),
            on_result=_done,
            on_error=lambda message, tb: self.statusBar().showMessage(f"ESP disconnect failed: {message}", 4000),
            on_finished=self._refresh_controls,
        )

    def _queue_esp(
        self,
        label: str,
        fn: Callable[[], EspResult],
        done_callback: Optional[Callable[[EspResult], None]] = None,
        *,
        allow_during_scan: bool = False,
    ) -> None:
        if not self.esp.is_connected:
            self.statusBar().showMessage("Connect ESP first.", 3000)
            return
        if self.scan_mode != "idle" and not allow_during_scan:
            self.statusBar().showMessage("ESP manual controls disabled during scan.", 3000)
            return
        self._esp_queue.append((label, fn, done_callback))
        self._append_esp_log(f"Queued: {label}")
        self._run_next_esp_command()

    def _run_next_esp_command(self) -> None:
        if self._esp_running or not self._esp_queue:
            return
        label, fn, done_callback = self._esp_queue[0]
        self._esp_running = True
        self._refresh_controls()
        completed = {"done": False}

        def _complete() -> None:
            if completed["done"]:
                return
            completed["done"] = True
            if self._esp_queue:
                self._esp_queue.pop(0)
            self._esp_running = False
            self._refresh_controls()
            self._run_next_esp_command()

        def _on_result(res: Any) -> None:
            if not isinstance(res, EspResult):
                res = EspResult(False, str(res))
            prefix = "OK" if res.success else "ERR"
            self._append_esp_log(f"{prefix} {label}: {res.message}")
            self.statusBar().showMessage(res.message, 2500)
            if label == "STATUS" and res.success and isinstance(res.data, dict):
                self.esp_status_label.setText(json.dumps(res.data))
            if done_callback is not None:
                done_callback(res)
            _complete()

        def _on_error(message: str, traceback_text: str) -> None:  # noqa: ARG001
            _on_result(EspResult(False, f"{label} failed: {message}"))

        handle = self.task_manager.submit_io(
            key="esp_cmd",
            fn=fn,
            lock_names=("esp",),
            drop_if_running=True,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_complete,
        )
        if handle is None:
            self._esp_running = False
            QTimer.singleShot(50, self._run_next_esp_command)

    def _queue_apply_motor(self) -> None:
        microstep = int(self.esp_microstep_combo.currentText())
        direction = 1 if self.esp_direction_combo.currentIndex() == 0 else 0

        def _job() -> EspResult:
            a = self.esp.set_microstep(microstep)
            if not a.success:
                return a
            return self.esp.set_dir(direction)

        self._queue_esp("Apply motor", _job)

    def _queue_step_n(self) -> None:
        steps = self.esp_step_n_spin.value()
        pulse = self.esp_pulse_us_spin.value()
        settle = self.esp_settle_ms_spin.value()
        direction = 1 if self.esp_direction_combo.currentIndex() == 0 else 0
        microstep = int(self.esp_microstep_combo.currentText())

        def _job() -> EspResult:
            a = self.esp.set_microstep(microstep)
            if not a.success:
                return a
            b = self.esp.set_dir(direction)
            if not b.success:
                return b
            return self.esp.step(steps, pulse, settle)

        self._queue_esp("STEP N", _job)

    def _queue_1rev(self, direction: int) -> None:
        microstep = int(self.esp_microstep_combo.currentText())
        steps = self.esp_motor_steps_rev_spin.value() * microstep
        pulse = self.esp_pulse_us_spin.value()
        settle = self.esp_settle_ms_spin.value()

        def _job() -> EspResult:
            a = self.esp.set_microstep(microstep)
            if not a.success:
                return a
            b = self.esp.set_dir(direction)
            if not b.success:
                return b
            return self.esp.step(steps, pulse, settle)

        self._queue_esp("1 rev CW" if direction == 1 else "1 rev CCW", _job)

    def _queue_blink_test(self) -> None:
        mask = (1 if self.esp_blink_l1_checkbox.isChecked() else 0) | (2 if self.esp_blink_l2_checkbox.isChecked() else 0)
        if mask == 0:
            self.statusBar().showMessage("Select at least one laser to blink.", 2500)
            return
        count = self.esp_blink_count_spin.value()
        delay_ms = self.esp_blink_delay_spin.value()

        def _job() -> EspResult:
            for _ in range(count):
                on = self.esp.lasers(mask, True)
                if not on.success:
                    return on
                time.sleep(delay_ms / 1000.0)
                off = self.esp.lasers(mask, False)
                if not off.success:
                    return off
                time.sleep(delay_ms / 1000.0)
            return EspResult(True, f"Blink test done ({count} cycles).")

        self._queue_esp("Blink test", _job)

    def _set_laser_toggle_states(
        self,
        *,
        master: Optional[bool] = None,
        l1: Optional[bool] = None,
        l2: Optional[bool] = None,
    ) -> None:
        self._suppress_esp_toggle_events = True
        try:
            if master is not None:
                self.esp_lasers_master_toggle.setChecked(master)
            if l1 is not None:
                self.esp_l1_toggle.setChecked(l1)
            if l2 is not None:
                self.esp_l2_toggle.setChecked(l2)
        finally:
            self._suppress_esp_toggle_events = False

    def _apply_individual_laser_states(self) -> None:
        l1 = self.esp_l1_toggle.isChecked()
        l2 = self.esp_l2_toggle.isChecked()

        def _job() -> EspResult:
            r1 = self.esp.laser(1, l1)
            if not r1.success:
                return r1
            r2 = self.esp.laser(2, l2)
            if not r2.success:
                return r2
            return EspResult(True, f"Laser states applied (L1={int(l1)}, L2={int(l2)}).")

        self._queue_esp("Apply individual lasers", _job)

    def _on_lasers_master_toggled(self, checked: bool) -> None:
        if self._suppress_esp_toggle_events:
            return
        self.esp_l1_toggle.setEnabled(not checked)
        self.esp_l2_toggle.setEnabled(not checked)
        if checked:
            self._set_laser_toggle_states(l1=True, l2=True)
            self._queue_esp(
                "Both lasers ON",
                lambda: self.esp.lasers(3, True),
            )
        else:
            self._apply_individual_laser_states()

    def _on_laser_toggle_changed(self, laser_id: int, state: bool) -> None:
        if self._suppress_esp_toggle_events:
            return
        if self.esp_lasers_master_toggle.isChecked():
            return
        self._queue_esp(
            f"Laser{laser_id} {'on' if state else 'off'}",
            lambda: self.esp.laser(laser_id, state),
        )

    def _on_led_toggled(self, state: bool) -> None:
        if self._suppress_esp_toggle_events:
            return
        self._queue_esp(
            f"LED {'on' if state else 'off'}",
            lambda: self.esp.led(state),
        )

    def _queue_full_test(self) -> None:
        if not self.esp.is_connected:
            self.statusBar().showMessage("Connect ESP first.", 3000)
            return
        microstep = int(self.esp_microstep_combo.currentText())
        pulse = self.esp_pulse_us_spin.value()
        one_second_steps = max(1, int(1_000_000 / max(1, pulse * 2)))

        def _job() -> EspResult:
            # Full test sequence:
            # 1) ~1s motor CW
            # 2) stop for 1s
            # 3) ~1s motor CCW
            # 4) buzzer 0.8s
            # 5) laser1+laser2 ON for 2s
            # 6) all loads OFF
            r = self.esp.set_microstep(microstep)
            if not r.success:
                return r
            r = self.esp.enable_motor(True)
            if not r.success:
                return r
            r = self.esp.sleep_motor(False)
            if not r.success:
                return r
            r = self.esp.set_dir(1)
            if not r.success:
                return r
            r = self.esp.step(one_second_steps, pulse, 0, timeout=8.0)
            if not r.success:
                return r
            time.sleep(1.0)
            r = self.esp.set_dir(0)
            if not r.success:
                return r
            r = self.esp.step(one_second_steps, pulse, 0, timeout=8.0)
            if not r.success:
                return r
            r = self.esp.buzz(800)
            if not r.success:
                return r
            r = self.esp.lasers(3, True)
            if not r.success:
                return r
            led_on = self.esp.led(True)
            if not led_on.success:
                return led_on
            time.sleep(2.0)
            self.esp.lasers(3, False)
            self.esp.led(False)
            self.esp.enable_motor(False)
            return EspResult(True, "Full test complete.")

        def _done(res: EspResult) -> None:
            if res.success:
                self._set_laser_toggle_states(master=False, l1=False, l2=False)
                self._suppress_esp_toggle_events = True
                try:
                    self.esp_led_toggle.setChecked(False)
                finally:
                    self._suppress_esp_toggle_events = False
                self.esp_l1_toggle.setEnabled(True)
                self.esp_l2_toggle.setEnabled(True)

        self._queue_esp("Full test", _job, done_callback=_done)

    def _load_scan_bundle(self) -> None:
        p = self._pick_bundle("Load Full Calibration Preset")
        if p is None:
            self.statusBar().showMessage("No calibration selected.", 2500)
            return
        try:
            loaded_payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Failed to load calibration: {exc}", 4500)
            return
        if not isinstance(loaded_payload, dict):
            self.statusBar().showMessage("Invalid calibration file format.", 4500)
            return
        if loaded_payload.get("type") != "full":
            self.statusBar().showMessage("Only FULL calibration outputs can be loaded for scanning.", 4500)
            return
        self._apply_loaded_scan_bundle_payload(p, loaded_payload)
        if self.loaded_full_bundle_valid:
            if self.loaded_full_bundle_warnings:
                self.statusBar().showMessage("Loaded full calibration output (with warnings).", 3500)
            else:
                self.statusBar().showMessage("Loaded full calibration output.", 2500)
        else:
            self.statusBar().showMessage(f"Loaded calibration is not scan-ready: {self.loaded_full_bundle_block_reason}", 5000)
        self._refresh_controls()
        self._update_header()

    def _apply_loaded_scan_bundle_payload(self, path: Path, loaded_payload: dict[str, Any]) -> None:
        valid, block_reason, warnings = self._validate_loaded_full_bundle(loaded_payload)
        self.loaded_full_bundle = loaded_payload
        self.loaded_full_bundle_path = path
        self.loaded_full_bundle_dir = path.parent
        self.loaded_full_bundle_valid = valid
        self.loaded_full_bundle_block_reason = block_reason
        self.loaded_full_bundle_warnings = warnings
        cam = loaded_payload.get("camera_intrinsics") or {}
        laser = loaded_payload.get("laser_plane") or {}
        axis = loaded_payload.get("axis") or {}
        camera_obj = loaded_payload.get("camera") or {}
        matrix_present = bool(camera_obj.get("cameraMatrix") or cam.get("camera_matrix"))
        dist_present = bool(camera_obj.get("distCoeffs") or cam.get("dist_coeffs"))
        camera_hash = (
            loaded_payload.get("camera_identity_hash")
            or loaded_payload.get("camera_source_id_hash")
            or cam.get("camera_identity_hash")
            or "-"
        )
        self.scan_bundle_label.setText(f"{loaded_payload.get('calibration_session_id', '-')}\n{path.parent}")
        self.scan_bundle_cam_label.setText(
            f"hash={camera_hash}, "
            f"res={(cam.get('resolution') or {}).get('width', '-') }x{(cam.get('resolution') or {}).get('height', '-')}, "
            f"preset={'yes' if cam.get('camera_preset') else 'no'}, "
            f"K={'yes' if matrix_present else 'no'}, dist={'yes' if dist_present else 'no'}"
        )
        self.scan_bundle_laser_label.setText(
            f"plane={laser.get('plane_A_B_C_D', '-')}, residual={laser.get('residual_rms', '-')}, "
            f"mode={laser.get('laser_mode', '-')}"
        )
        axis_res = (axis.get("residuals") or {}) if isinstance(axis, dict) else {}
        self.scan_bundle_axis_label.setText(
            f"axis_point={axis.get('axis_point', '-')}, axis_direction={axis.get('axis_direction', '-')}, "
            f"residuals={{plane:{axis_res.get('plane_rms', '-')}, circle:{axis_res.get('circle_rms', '-')}}}"
        )
        self.scan_bundle_meta_label.setText(
            f"created_at={loaded_payload.get('created_at', '-')}, "
            f"pattern={((loaded_payload.get('pattern') or {}).get('inner_corners') or {})}, "
            f"square_mm={(loaded_payload.get('pattern') or {}).get('square_size_mm', '-')}, "
            f"reproj={(loaded_payload.get('camera') or {}).get('reprojection_error', '-')}"
        )
        self.pending_scan_camera_preset = loaded_payload.get("camera_preset")
        if self.pending_scan_camera_preset is None and isinstance(cam, dict):
            self.pending_scan_camera_preset = cam.get("camera_preset")
        if self.pending_scan_camera_preset is not None and self.camera.uses_http_api:
            preset_payload = dict(self.pending_scan_camera_preset)
            self._remote_cmd(lambda: self.camera.remote_apply_preset_values(preset_payload))
        self._update_scan_bundle_banner()

    def _refresh_loaded_scan_bundle_from_disk(self) -> bool:
        if self.loaded_full_bundle_path is None:
            return False
        path = self.loaded_full_bundle_path
        if not path.exists():
            self.loaded_full_bundle = None
            self.loaded_full_bundle_valid = False
            self.loaded_full_bundle_block_reason = f"Calibration file missing: {path}"
            self.loaded_full_bundle_warnings = []
            self._update_scan_bundle_banner()
            return False
        payload, err = self._load_calibration_payload_file(path)
        if payload is None:
            self.loaded_full_bundle_valid = False
            self.loaded_full_bundle_block_reason = err
            self.loaded_full_bundle_warnings = []
            self._update_scan_bundle_banner()
            return False
        self._apply_loaded_scan_bundle_payload(path, payload)
        return True

    def _scan_start_block_reason(self) -> str:
        if not self.camera.is_connected:
            return "Connect camera first."
        if not self.esp.is_connected:
            return "Connect ESP first."
        if self.loaded_full_bundle is None or self.loaded_full_bundle_path is None:
            return "Load FULL calibration first."
        if not self.loaded_full_bundle_valid:
            return self.loaded_full_bundle_block_reason or "Loaded calibration is not valid."
        if self._scan_locking:
            return "Optics profile application in progress."
        if self.scan_mode != "idle":
            return "Scan already running."
        return ""

    def _start_scan(self) -> None:
        # Always refresh from disk so scan uses latest recomputed calibration of this session.
        self._refresh_loaded_scan_bundle_from_disk()
        block_reason = self._scan_start_block_reason()
        if block_reason:
            self.statusBar().showMessage(block_reason, 4000)
            return

        if self.loaded_full_bundle is None or self.loaded_full_bundle_path is None:
            return

        if self.loaded_full_bundle_warnings:
            warning_text = "Calibration warnings detected:\n- " + "\n- ".join(self.loaded_full_bundle_warnings)
            warning_text += "\n\nProceed anyway?"
            reply = QMessageBox.question(
                self,
                "Calibration Warnings",
                warning_text,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.statusBar().showMessage("Scan cancelled due to calibration warning.", 3500)
                return

        name, ok = QInputDialog.getText(
            self,
            "Scan Session Name",
            "Enter scan session folder name:",
        )
        if not ok:
            return
        valid, err, safe = validate_new_folder_name(scans_root(), name, "scan_session")
        if not valid:
            QMessageBox.warning(self, "Name already exists", err)
            return

        scan_dir = scans_root() / safe
        scan_dir.mkdir(parents=True, exist_ok=False)
        (scan_dir / "images").mkdir(parents=True, exist_ok=True)
        (scan_dir / "logs").mkdir(parents=True, exist_ok=True)
        self.scan_session_dir = scan_dir
        self.scan_session_name = safe

        profile = self._selected_scan_resolution_profile()

        self.scan_cfg = ScanConfig(
            resolution_key=profile.key,
            resolution_label=profile.label,
            microstep=profile.microstep,
            motor_steps_per_rev=profile.motor_steps_per_rev,
            pulse_us=profile.pulse_us,
            settle_ms=profile.settle_ms,
            step_per_capture=1,
            total_rotation_deg=float(self.scan_rotation_deg_spin.value()),
            direction=1 if self.scan_direction_combo.currentIndex() == 0 else 0,
            use_laser1=self.scan_use_l1_checkbox.isChecked(),
            use_laser2=self.scan_use_l2_checkbox.isChecked(),
            capture_laser_off_reference=True,
        )
        self.scan_manifest = {}
        self.scan_manifest_path = None
        self._write_scan_manifest(
            {
                "session_name": self.scan_session_name,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "calibration_ref": self._build_scan_calibration_ref(),
                "frame_list": [],
                "completed": False,
                "camera_lock_state": None,
            }
        )
        self.scan_lock_state = None
        self._scan_lock_ready = False
        self.scan_lock_status_label.setText("Optics profile: pending")
        self.scan_mode = "preflight"
        self.scan_abort_event.clear()
        self.scan_status_label.setText("Pre-flight running")
        self._refresh_controls()
        self._update_header()
        handle = self.task_manager.submit_io(
            key="scan_preflight_task",
            fn=self._scan_preflight_job,
            lock_names=(),
            on_message=self._append_scan_log,
            on_result=self._on_scan_preflight_result,
            on_error=lambda message, tb: self._on_scan_error(message),
            on_cancelled=lambda: self._on_scan_cancelled("Pre-flight cancelled."),
            on_finished=self._on_scan_task_finished,
        )
        if handle is None:
            self.scan_mode = "idle"
            self.scan_status_label.setText("Idle")
            self.statusBar().showMessage("Scan pre-flight task is already running.", 3000)
            self._refresh_controls()
            self._update_header()

    def _abort_scan(self) -> None:
        if self.scan_mode == "idle":
            return
        reply = QMessageBox.warning(
            self,
            "Abort Scan",
            "Abort will delete current session folder and all captured data. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.scan_abort_event.set()
        self.task_manager.cancel("scan_preflight_task")
        self.task_manager.cancel("scan_run_task")
        self.task_manager.cancel("pointcloud_task")
        self._append_scan_log("Abort requested.")
        if self.esp.is_connected:
            self._queue_esp("ABORT", self.esp.abort, allow_during_scan=True)
        self._delete_session_dir_async(
            self.scan_session_dir,
            key="delete_scan_session",
            done_message="Scan session deleted.",
        )
        self.scan_session_dir = None

    def _interruptible_sleep(self, seconds: float, cancel_token=None) -> None:
        end = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < end:
            if self.scan_abort_event.is_set() or (cancel_token is not None and cancel_token.is_cancelled):
                break
            time.sleep(0.02)

    def _scan_preflight_job(self, *, cancel_token=None, progress_cb=None, message_cb=None) -> dict[str, Any]:  # noqa: ARG002
        cfg = self.scan_cfg
        if cfg is None:
            return {"success": False, "message": "Missing scan config."}
        if message_cb:
            message_cb("Pre-flight started")
        def _timed_esp(label: str, fn: Callable[[], EspResult]) -> EspResult:
            started = time.monotonic()
            if message_cb:
                message_cb(f"Pre-flight: {label} started.")
            res = fn()
            elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
            if message_cb:
                message_cb(
                    f"Pre-flight: {label} {'OK' if res.success else 'ERR'} in {elapsed_ms} ms ({res.message})"
                )
            return res
        if self.pending_scan_camera_preset is not None and self.camera.uses_http_api:
            preset_started = time.monotonic()
            if message_cb:
                message_cb("Pre-flight: applying saved camera preset...")
            preset_res = self.camera.remote_apply_preset_values(self.pending_scan_camera_preset)
            if message_cb:
                elapsed_ms = int(round((time.monotonic() - preset_started) * 1000.0))
                message_cb(
                    f"Pre-flight: camera preset {'OK' if preset_res.success else 'ERR'} in {elapsed_ms} ms ({preset_res.message})"
                )
            if not preset_res.success:
                return {"success": False, "message": f"Failed to apply calibration camera preset: {preset_res.message}"}
        for label, fn in (
            (f"set microstep={cfg.microstep}", lambda: self.esp.set_microstep(cfg.microstep)),
            ("enable motor", lambda: self.esp.enable_motor(True)),
            ("wake motor", lambda: self.esp.sleep_motor(False)),
        ):
            res = _timed_esp(label, fn)
            if not res.success:
                return {"success": False, "message": res.message}
        if self.scan_abort_event.is_set() or (cancel_token is not None and cancel_token.is_cancelled):
            return {"success": False, "message": "Pre-flight aborted."}
        mask = cfg.laser_mask or 1
        laser_on_res = _timed_esp(f"lasers ON mask={mask}", lambda: self.esp.lasers(mask, True))
        if not laser_on_res.success:
            return {"success": False, "message": laser_on_res.message}
        self._interruptible_sleep(0.15, cancel_token)
        if self.scan_abort_event.is_set() or (cancel_token is not None and cancel_token.is_cancelled):
            return {"success": False, "message": "Pre-flight aborted."}
        laser_off_res = _timed_esp(f"lasers OFF mask={mask}", lambda: self.esp.lasers(mask, False))
        if not laser_off_res.success:
            return {"success": False, "message": laser_off_res.message}
        buzz_res = _timed_esp("buzz 150ms", lambda: self.esp.buzz(150))
        if not buzz_res.success:
            return {"success": False, "message": buzz_res.message}
        dir_a = _timed_esp("set direction CW", lambda: self.esp.set_dir(1))
        if not dir_a.success:
            return {"success": False, "message": dir_a.message}
        a = _timed_esp(
            f"full revolution test steps={cfg.full_rev_steps}",
            lambda: self.esp.step(cfg.full_rev_steps, cfg.pulse_us, cfg.settle_ms),
        )
        if not a.success:
            return {"success": False, "message": a.message}
        self._interruptible_sleep(1.0, cancel_token)
        if self.scan_abort_event.is_set() or (cancel_token is not None and cancel_token.is_cancelled):
            return {"success": False, "message": "Pre-flight aborted."}
        dir_b = _timed_esp("set direction CCW", lambda: self.esp.set_dir(0))
        if not dir_b.success:
            return {"success": False, "message": dir_b.message}
        b = _timed_esp(
            f"reverse full revolution test steps={cfg.full_rev_steps}",
            lambda: self.esp.step(cfg.full_rev_steps, cfg.pulse_us, cfg.settle_ms),
        )
        if not b.success:
            return {"success": False, "message": b.message}
        return {"success": True, "message": "Pre-flight complete."}

    def _scan_run_job(self, *, cancel_token=None, progress_cb=None, message_cb=None) -> dict[str, Any]:
        cfg = self.scan_cfg
        if cfg is None:
            return {"success": False, "message": "Missing scan config."}
        if self.scan_session_dir is None:
            return {"success": False, "message": "Scan session folder missing."}
        total = cfg.total_positions
        mask = cfg.laser_mask or 1
        frame_entries: list[dict[str, Any]] = []
        start_ms = int(time.time() * 1000)
        images_dir = self.scan_session_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        fmt = self.image_format_combo.currentText().lower().strip() or "jpg"
        ref_dir = images_dir / "reference"
        if cfg.capture_laser_off_reference:
            ref_dir.mkdir(parents=True, exist_ok=True)

        def _write_image(path: Path, image: np.ndarray) -> None:
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(str(path))

        pending_writes: list[tuple[Any, str]] = []

        def _drain_writes(wait_all: bool = False) -> Optional[str]:
            nonlocal pending_writes
            remaining: list[tuple[Any, str]] = []
            for future, label in pending_writes:
                if wait_all or future.done():
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        return f"{label}: {exc}"
                else:
                    remaining.append((future, label))
            pending_writes = remaining
            return None

        if message_cb:
            message_cb("Scan started")
        def _timed_esp(label: str, fn: Callable[[], EspResult]) -> EspResult:
            started = time.monotonic()
            if message_cb:
                message_cb(f"{label} started.")
            res = fn()
            elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
            if message_cb:
                message_cb(f"{label} {'OK' if res.success else 'ERR'} in {elapsed_ms} ms ({res.message})")
            return res
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan-write") as write_pool:
                for i in range(total):
                    step_started = time.monotonic()
                    angle_deg = float(i) * cfg.deg_per_frame
                    if message_cb:
                        message_cb(f"Step {i + 1}/{total}: target angle {angle_deg:.4f} deg.")
                    if self.scan_abort_event.is_set() or (cancel_token is not None and cancel_token.is_cancelled):
                        return {
                            "success": False,
                            "message": "Scan aborted.",
                            "frames": frame_entries,
                            "started_ms": start_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    if i > 0:
                        dir_res = _timed_esp(
                            f"Step {i + 1}: set direction={cfg.direction}",
                            lambda: self.esp.set_dir(cfg.direction),
                        )
                        if not dir_res.success:
                            return {
                                "success": False,
                                "message": dir_res.message,
                                "frames": frame_entries,
                                "started_ms": start_ms,
                                "ended_ms": int(time.time() * 1000),
                            }
                        step_res = _timed_esp(
                            f"Step {i + 1}: motor step count={cfg.step_per_capture}",
                            lambda: self.esp.step(cfg.step_per_capture, cfg.pulse_us, cfg.settle_ms),
                        )
                        if not step_res.success:
                            return {
                                "success": False,
                                "message": step_res.message,
                                "frames": frame_entries,
                                "started_ms": start_ms,
                                "ended_ms": int(time.time() * 1000),
                            }

                    off_frame_oriented = None
                    off_rel_name = ""
                    if cfg.capture_laser_off_reference:
                        ok_off, off_frame, off_msg = self._capture_frame_raw_retry(
                            retries=3,
                            backoff_sec=0.2,
                            trace_label=f"Step {i + 1} laser-OFF capture",
                            trace_cb=message_cb,
                        )
                        if not ok_off or off_frame is None:
                            return {
                                "success": False,
                                "message": f"Laser-off reference capture failed: {off_msg}",
                                "frames": frame_entries,
                                "started_ms": start_ms,
                                "ended_ms": int(time.time() * 1000),
                            }
                        off_frame_oriented = self._oriented(off_frame)

                    laser_on = _timed_esp(
                        f"Step {i + 1}: lasers ON mask={mask}",
                        lambda: self.esp.lasers(mask, True),
                    )
                    if not laser_on.success:
                        return {
                            "success": False,
                            "message": laser_on.message,
                            "frames": frame_entries,
                            "started_ms": start_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    ok, frame, msg = self._capture_frame_raw_retry(
                        retries=3,
                        backoff_sec=0.25,
                        trace_label=f"Step {i + 1} laser-ON capture",
                        trace_cb=message_cb,
                    )
                    laser_off = _timed_esp(
                        f"Step {i + 1}: lasers OFF mask={mask}",
                        lambda: self.esp.lasers(mask, False),
                    )
                    if not laser_off.success:
                        return {
                            "success": False,
                            "message": laser_off.message,
                            "frames": frame_entries,
                            "started_ms": start_ms,
                            "ended_ms": int(time.time() * 1000),
                        }
                    if not ok or frame is None:
                        return {
                            "success": False,
                            "message": msg,
                            "frames": frame_entries,
                            "started_ms": start_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    on_name = f"frame_{i:06d}.{fmt}"
                    on_path = images_dir / on_name
                    on_frame_oriented = self._oriented(frame)
                    pending_writes.append(
                        (
                            write_pool.submit(_write_image, on_path, on_frame_oriented),
                            "Failed to save scan frame",
                        )
                    )
                    if off_frame_oriented is not None:
                        off_name = f"frame_{i:06d}_off.{fmt}"
                        off_path = ref_dir / off_name
                        pending_writes.append(
                            (
                                write_pool.submit(_write_image, off_path, off_frame_oriented),
                                "Failed to save laser-off reference frame",
                            )
                        )
                        off_rel_name = str(Path("reference") / off_name).replace("\\", "/")

                    write_error = _drain_writes(wait_all=False)
                    if write_error:
                        return {
                            "success": False,
                            "message": write_error,
                            "frames": frame_entries,
                            "started_ms": start_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    frame_entries.append(
                        {
                            "frame_index": int(i),
                            "filename": on_name,
                            "laser_on_filename": on_name,
                            "laser_off_filename": off_rel_name,
                            "angle_deg": float(angle_deg),
                            "timestamp_ms": int(time.time() * 1000),
                        }
                    )
                    pct = int(round(((i + 1) / max(1, total)) * 100.0))
                    if progress_cb:
                        progress_cb({"pct": pct, "step": i + 1, "total": total})
                    if message_cb:
                        step_elapsed_ms = int(round((time.monotonic() - step_started) * 1000.0))
                        message_cb(
                            f"Captured {on_name} @ {angle_deg:.4f} deg (step {i + 1}/{total} completed in {step_elapsed_ms} ms)"
                        )

                write_error = _drain_writes(wait_all=True)
                if write_error:
                    return {
                        "success": False,
                        "message": write_error,
                        "frames": frame_entries,
                        "started_ms": start_ms,
                        "ended_ms": int(time.time() * 1000),
                    }

                self.esp.buzz(180)
                return {
                    "success": True,
                    "message": "3D scan complete.",
                    "frames": frame_entries,
                    "started_ms": start_ms,
                    "ended_ms": int(time.time() * 1000),
                }
        finally:
            try:
                self.esp.lasers(3, False)
            except Exception:
                pass
            try:
                self.esp.enable_motor(False)
            except Exception:
                pass

    def _scan_manifest_completed(self) -> bool:
        if self.scan_session_dir is None:
            return False
        path = self.scan_session_dir / "scan.json"
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return bool(data.get("completed", False))

    def _write_scan_manifest(self, payload: dict[str, Any]) -> None:
        if self.scan_session_dir is None:
            return
        self.scan_manifest_path = self.scan_session_dir / "scan.json"
        self.scan_manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.scan_manifest = payload

    def _build_scan_calibration_ref(self) -> dict[str, Any]:
        ref_dir = self.loaded_full_bundle_dir or (self.loaded_full_bundle_path.parent if self.loaded_full_bundle_path else None)
        if ref_dir is None:
            return {}
        try:
            rel_folder = ref_dir.relative_to(datasets_root())
            rel_folder_str = str(rel_folder).replace("\\", "/")
            rel_json = f"{rel_folder_str}/calibration.json"
        except Exception:
            rel_folder_str = str(ref_dir)
            rel_json = str(ref_dir / "calibration.json")
        return {
            "calibration_folder": rel_folder_str,
            "calibration_json_path": rel_json,
        }

    def _finalize_scan_manifest(self, result: dict[str, Any]) -> None:
        if self.scan_session_dir is None or self.scan_cfg is None or self.loaded_full_bundle_path is None:
            return
        cfg = self.scan_cfg
        frames = result.get("frames") if isinstance(result.get("frames"), list) else []
        camera_info = self._camera_identity()
        try:
            cal_hash = self._file_sha256(self.loaded_full_bundle_path)
        except Exception:
            cal_hash = ""
        esp_status = {}
        if self.esp.is_connected:
            status_res = self.esp.status()
            if status_res.success and status_res.data is not None:
                esp_status = status_res.data

        payload = {
            "session_name": self.scan_session_name,
            "scan_started_ms": int(result.get("started_ms", int(time.time() * 1000))),
            "scan_ended_ms": int(result.get("ended_ms", int(time.time() * 1000))),
            "calibration_ref": {
                "calibration_folder": self._build_scan_calibration_ref().get("calibration_folder", ""),
                "calibration_json_path": self._build_scan_calibration_ref().get("calibration_json_path", ""),
                "path": str(self.loaded_full_bundle_path),
                "sha256": cal_hash,
                "display_name": (self.loaded_full_bundle or {}).get("display_name", ""),
                "created_at": (self.loaded_full_bundle or {}).get("created_at", ""),
            },
            "scan_settings": {
                "resolution_key": cfg.resolution_key,
                "resolution_label": cfg.resolution_label,
                "microstep": cfg.microstep,
                "motor_steps_per_rev": cfg.motor_steps_per_rev,
                "pulse_us": cfg.pulse_us,
                "settle_ms": cfg.settle_ms,
                "steps_per_frame": cfg.step_per_capture,
                "deg_per_step": cfg.deg_per_step,
                "deg_per_frame": cfg.deg_per_frame,
                "frames_total": cfg.total_positions,
                "motor_positions_total": cfg.total_positions,
                "images_per_motor_position": cfg.images_per_position,
                "expected_images_total": cfg.expected_images_total,
                "total_rotation_deg": cfg.total_rotation_deg,
                "direction": cfg.direction,
                "laser_mode": ("both" if cfg.use_laser1 and cfg.use_laser2 else ("laser2" if cfg.use_laser2 else "laser1")),
                "capture_laser_off_reference": bool(cfg.capture_laser_off_reference),
            },
            "frame_list": frames,
            "camera_info": {
                "resolution": camera_info.get("resolution"),
                "rotate_90_ccw": camera_info.get("rotate_90_ccw"),
                "capture_mode": camera_info.get("capture_mode"),
            },
            "camera_lock_state": self.scan_lock_state,
            "esp_status_snapshot": esp_status,
            "completed": bool(result.get("success", False)),
            "message": str(result.get("message", "")),
        }
        self._write_scan_manifest(payload)

    def _on_scan_preflight_result(self, result: Any) -> None:
        if not isinstance(result, dict):
            result = {"success": False, "message": "Invalid pre-flight result."}
        self._scan_start_pending = False
        if result.get("success"):
            reply = QMessageBox.question(
                self,
                "Pre-flight complete",
                "System test ran.\nProceed to place object and start scanning?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                place = QMessageBox.question(
                    self,
                    "Place object",
                    "Place object on turntable, then click Yes to proceed.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if place == QMessageBox.StandardButton.Yes:
                    self.scan_mode = "locking"
                    self.scan_status_label.setText("Locking camera...")
                    self._scan_start_pending = True
                    self._set_preview_active(False)
                    self._refresh_controls()
                    self._update_header()
                    self._lock_camera_for_scan()
                    return
                self._delete_session_dir_async(
                    self.scan_session_dir,
                    key="delete_scan_session",
                    done_message="Scan session deleted.",
                )
                self.scan_session_dir = None
                self.scan_mode = "idle"
                self.scan_status_label.setText("Idle")
        self._refresh_controls()
        self._update_header()
        return

    def _start_scan_run_task(self) -> None:
        self.scan_mode = "scan"
        self.scan_status_label.setText("Scanning...")
        self._set_preview_active(False)
        self._refresh_controls()
        self._update_header()
        handle = self.task_manager.submit_io(
            key="scan_run_task",
            fn=self._scan_run_job,
            lock_names=(),
            on_message=self._append_scan_log,
            on_progress=self._on_scan_progress,
            on_result=self._on_scan_run_result,
            on_error=lambda message, tb: self._on_scan_error(message),
            on_cancelled=lambda: self._on_scan_cancelled("Scan cancelled."),
            on_finished=self._on_scan_task_finished,
        )
        if handle is None:
            self.scan_mode = "idle"
            self.scan_status_label.setText("Idle")
            self.statusBar().showMessage("Scan task is already running.", 3000)
            self._refresh_controls()
            self._update_header()

    def _on_scan_progress(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        pct = int(payload.get("pct", 0))
        step = int(payload.get("step", 0))
        total = int(payload.get("total", 0))
        self.scan_progress_label.setText(f"Progress: {pct}%")
        self.scan_step_label.setText(f"Step: {step}/{max(1, total)}")

    def _on_scan_run_result(self, result: Any) -> None:
        if not isinstance(result, dict):
            result = {"success": False, "message": "Invalid scan result."}
        self.scan_mode = "idle"
        self.scan_status_label.setText("Completed" if result.get("success") else "Failed/Aborted")
        self.statusBar().showMessage(str(result.get("message", "")), 6000)
        self._finalize_scan_manifest(result)
        if self.scan_manifest_path is not None:
            self._append_scan_log(f"Scan manifest saved: {self.scan_manifest_path}")
        self._set_preview_active(True)
        self._refresh_controls()
        self._update_header()

    def _on_scan_error(self, message: str) -> None:
        try:
            if self.esp.is_connected:
                self.esp.lasers(3, False)
                self.esp.enable_motor(False)
        except Exception:
            pass
        self.scan_mode = "idle"
        self.scan_status_label.setText("Failed/Aborted")
        self.statusBar().showMessage(f"Scan failed: {message}", 6000)
        self._set_preview_active(True)
        self._refresh_controls()
        self._update_header()

    def _on_scan_cancelled(self, message: str) -> None:
        self.scan_mode = "idle"
        self.scan_status_label.setText("Cancelled")
        self.statusBar().showMessage(message, 4000)
        self._set_preview_active(True)
        self._refresh_controls()
        self._update_header()

    def _on_scan_task_finished(self) -> None:
        self._refresh_controls()

    def _dynamic_start_block_reason(self) -> str:
        if not self.camera.is_connected:
            return "Connect camera first."
        if not self.esp.is_connected:
            return "Connect ESP first."
        if self.loaded_full_bundle is None or self.loaded_full_bundle_path is None:
            return "Load FULL calibration first."
        if not self.loaded_full_bundle_valid:
            return self.loaded_full_bundle_block_reason or "Loaded calibration is not valid."
        if self.scan_mode != "idle":
            return "Another scan or calculation is already running."
        return ""

    def _write_dynamic_manifest(self, payload: dict[str, Any]) -> None:
        if self.dynamic_session_dir is None:
            return
        self.dynamic_manifest_path = self.dynamic_session_dir / "scan.json"
        self.dynamic_manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.dynamic_manifest = payload

    def _finalize_dynamic_manifest(
        self,
        *,
        frame_entries: list[dict[str, Any]],
        started_ms: int,
        ended_ms: int,
        completed_capture: bool,
        profile_history: list[dict[str, Any]],
        pose_metrics: list[dict[str, Any]],
        message: str,
        output_dir: str = "",
    ) -> None:
        if self.dynamic_session_dir is None:
            return
        payload = {
            "session_name": self.dynamic_session_name,
            "scan_started_ms": int(started_ms),
            "scan_ended_ms": int(ended_ms),
            "calibration_ref": {
                "calibration_folder": self._build_scan_calibration_ref().get("calibration_folder", ""),
                "calibration_json_path": self._build_scan_calibration_ref().get("calibration_json_path", ""),
                "path": str(self.loaded_full_bundle_path) if self.loaded_full_bundle_path else "",
            },
            "scan_settings": {
                "mode": "dynamic_scan",
                "initial_resolution_key": "high",
                "total_rotation_deg": float(self.dynamic_total_rotation_deg_spin.value()),
                "direction": 1 if self.dynamic_direction_combo.currentIndex() == 0 else 0,
                "laser_mode": (
                    "both"
                    if self.dynamic_use_l1_checkbox.isChecked() and self.dynamic_use_l2_checkbox.isChecked()
                    else ("laser2" if self.dynamic_use_l2_checkbox.isChecked() else "laser1")
                ),
                "capture_laser_off_reference": True,
                "stddev_threshold_points": int(self.dynamic_stddev_threshold_spin.value()),
                "lookback_poses": int(self.dynamic_window_spin.value()),
                "promote_medium_after": int(self.dynamic_medium_promote_spin.value()),
                "promote_low_after": int(self.dynamic_low_promote_spin.value()),
                "min_points_per_pose": int(self.dynamic_min_points_spin.value()),
            },
            "dynamic_scan": {
                "profile_history": profile_history,
                "pose_metrics": pose_metrics,
            },
            "frame_list": frame_entries,
            "camera_lock_state": self.dynamic_lock_state,
            "completed": bool(completed_capture),
            "message": str(message),
            "output_dir": str(output_dir or ""),
            "extraction_config": self._build_extraction_config_from_ui().to_dict(),
        }
        self._write_dynamic_manifest(payload)

    def _start_dynamic_scan(self) -> None:
        self._refresh_loaded_scan_bundle_from_disk()
        block_reason = self._dynamic_start_block_reason()
        if block_reason:
            self.statusBar().showMessage(block_reason, 4000)
            return
        if self.loaded_full_bundle_warnings:
            warning_text = "Calibration warnings detected:\n- " + "\n- ".join(self.loaded_full_bundle_warnings)
            warning_text += "\n\nProceed anyway?"
            reply = QMessageBox.question(
                self,
                "Calibration Warnings",
                warning_text,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.statusBar().showMessage("Dynamic scan cancelled due to calibration warning.", 3500)
                return

        name, ok = QInputDialog.getText(self, "Dynamic Scan Session Name", "Enter dynamic scan folder name:")
        if not ok:
            return
        valid, err, safe = validate_new_folder_name(scans_root(), name, "dynamic_scan_session")
        if not valid:
            QMessageBox.warning(self, "Name already exists", err)
            return

        scan_dir = scans_root() / safe
        scan_dir.mkdir(parents=True, exist_ok=False)
        (scan_dir / "images").mkdir(parents=True, exist_ok=True)
        (scan_dir / "images" / "reference").mkdir(parents=True, exist_ok=True)
        (scan_dir / "logs").mkdir(parents=True, exist_ok=True)
        self.dynamic_session_dir = scan_dir
        self.dynamic_session_name = safe
        self.dynamic_manifest = {}
        self.dynamic_manifest_path = None
        self.dynamic_lock_state = None
        self.dynamic_lock_status_label.setText("Optics profile: applying saved preset...")
        self.dynamic_progress_label.setText("Progress: 0%")
        self.dynamic_step_label.setText("Pose: 0")
        self.dynamic_profile_label.setText("Active profile: High (16)")
        self.dynamic_stats_label.setText("Adaptive stats: waiting for first processed poses")
        self.dynamic_status_label.setText("Preparing dynamic scan...")
        self.dynamic_abort_event.clear()
        self.scan_mode = "dynamicscan"
        self._set_preview_active(False)
        self._write_dynamic_manifest(
            {
                "session_name": self.dynamic_session_name,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "calibration_ref": self._build_scan_calibration_ref(),
                "frame_list": [],
                "completed": False,
                "message": "Dynamic scan initialized.",
                "dynamic_scan": {"profile_history": [], "pose_metrics": []},
            }
        )
        self._append_dynamic_log("Dynamic scan initialized.")
        self._refresh_controls()
        self._update_header()

        handle = self.task_manager.submit_io(
            key="dynamic_scan_task",
            fn=self._dynamic_scan_job,
            lock_names=(),
            on_message=self._append_dynamic_log,
            on_progress=self._on_dynamic_scan_progress,
            on_result=self._on_dynamic_scan_result,
            on_error=lambda message, tb: self._on_dynamic_scan_error(message),
            on_cancelled=lambda: self._on_dynamic_scan_cancelled("Dynamic scan cancelled."),
            on_finished=self._on_dynamic_scan_finished,
        )
        if handle is None:
            self.scan_mode = "idle"
            self.dynamic_status_label.setText("Idle")
            self.statusBar().showMessage("Dynamic scan task is already running.", 3000)
            self._refresh_controls()
            self._update_header()

    def _abort_dynamic_scan(self) -> None:
        if self.scan_mode != "dynamicscan":
            return
        reply = QMessageBox.warning(
            self,
            "Abort Dynamic Scan",
            "Abort dynamic scan? Captured raw images will be kept, but the run will stop immediately.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.dynamic_abort_event.set()
        self.task_manager.cancel("dynamic_scan_task")
        self._append_dynamic_log("Abort requested.")

    def _dynamic_scan_job(self, *, cancel_token=None, progress_cb=None, message_cb=None) -> dict[str, Any]:
        if self.dynamic_session_dir is None:
            return {"success": False, "message": "Dynamic session folder missing."}
        if self.loaded_full_bundle is None:
            return {"success": False, "message": "Full calibration is not loaded."}

        started_ms = int(time.time() * 1000)
        extraction_cfg = self._build_extraction_config_from_ui()
        capture_total_rotation_deg = float(self.dynamic_total_rotation_deg_spin.value())
        direction = 1 if self.dynamic_direction_combo.currentIndex() == 0 else 0
        laser_mask = (1 if self.dynamic_use_l1_checkbox.isChecked() else 0) | (2 if self.dynamic_use_l2_checkbox.isChecked() else 0)
        if laser_mask == 0:
            laser_mask = 1
        min_points = max(1, int(self.dynamic_min_points_spin.value()))
        stddev_threshold = float(self.dynamic_stddev_threshold_spin.value())
        lookback = max(3, int(self.dynamic_window_spin.value()))
        promote_medium_after = max(1, int(self.dynamic_medium_promote_spin.value()))
        promote_low_after = max(promote_medium_after, int(self.dynamic_low_promote_spin.value()))

        camera_matrix, dist_coeffs, camera_err = _extract_camera(self.loaded_full_bundle)
        if camera_matrix is None or dist_coeffs is None:
            return {"success": False, "message": f"Invalid calibration camera: {camera_err}"}
        laser_plane, laser_err = _extract_laser_plane(self.loaded_full_bundle)
        if laser_plane is None:
            return {"success": False, "message": f"Invalid calibration laser plane: {laser_err}"}
        axis_point, axis_dir, axis_err = _extract_axis(self.loaded_full_bundle)
        if axis_point is None or axis_dir is None:
            return {"success": False, "message": f"Invalid calibration axis: {axis_err}"}

        images_dir = self.dynamic_session_dir / "images"
        ref_dir = images_dir / "reference"
        fmt = self.image_format_combo.currentText().lower().strip() or "png"
        frame_entries: list[dict[str, Any]] = []
        profile_history: list[dict[str, Any]] = []
        pose_metrics: list[dict[str, Any]] = []
        stable_streak = 0
        processed_counts: list[int] = []
        active_profile_key = "high"
        current_profile = SCAN_RESOLUTION_PROFILES[active_profile_key]
        current_angle_deg = 0.0
        pose_index = 0
        current_microstep = -1

        def _progress(payload: dict[str, Any]) -> None:
            if progress_cb is not None:
                progress_cb(payload)

        def _log(text: str) -> None:
            if message_cb is not None:
                message_cb(text)

        def _timed_esp(label: str, fn: Callable[[], EspResult]) -> EspResult:
            started = time.monotonic()
            _log(f"{label} started.")
            res = fn()
            elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
            _log(f"{label} {'OK' if res.success else 'ERR'} in {elapsed_ms} ms ({res.message})")
            return res

        def _capture_pose_metric(
            on_img: np.ndarray,
            off_img: Optional[np.ndarray],
            angle_deg: float,
        ) -> dict[str, Any]:
            points_uv, _debug, metrics = extract_stripe_points(on_img, extraction_cfg, off_img)
            if len(points_uv) < max(8, min_points):
                relaxed = StripeExtractionConfig.from_dict(extraction_cfg.to_dict())
                relaxed.threshold_scale = max(0.55, extraction_cfg.threshold_scale * 0.75)
                relaxed.min_component_area = max(20, int(extraction_cfg.min_component_area * 0.5))
                points_uv, _debug, metrics = extract_stripe_points(on_img, relaxed, off_img)
                metrics["fallback_used"] = True
            points_cam = _stripe_pixels_to_points_cam(
                stripe_points=points_uv.astype(np.float64),
                camera_matrix=camera_matrix,
                dist_coeffs=dist_coeffs,
                plane=laser_plane,
            )
            theta_rad = math.radians(float(angle_deg))
            if direction == 1:
                theta_rad = -theta_rad
            points_world = _rotate_about_axis_points(points_cam, axis_point, axis_dir, theta_rad)
            points_world = _axis_radius_clip(points_world, axis_point, axis_dir, 75.0)
            return {
                "points": int(points_world.shape[0]),
                "metrics": metrics,
            }

        def _integrate_pose_metric(metric_payload: dict[str, Any], pose_idx: int, angle_deg: float) -> None:
            nonlocal stable_streak, active_profile_key, current_profile
            point_count = int(metric_payload.get("points", 0))
            processed_counts.append(point_count)
            window_values = processed_counts[-lookback:]
            window_stddev = float(np.std(window_values)) if len(window_values) >= lookback else float("nan")
            window_mean = float(np.mean(window_values)) if window_values else 0.0
            enough_points = bool(window_values) and min(window_values) >= min_points
            stable_now = len(window_values) >= lookback and enough_points and window_stddev <= stddev_threshold
            stable_streak = stable_streak + 1 if stable_now else 0
            next_profile_key = "high"
            if stable_streak >= promote_low_after:
                next_profile_key = "low"
            elif stable_streak >= promote_medium_after:
                next_profile_key = "medium"
            if not stable_now and len(window_values) >= lookback:
                next_profile_key = "high"

            metrics_row = {
                "pose_index": int(pose_idx),
                "angle_deg": float(angle_deg),
                "points": int(point_count),
                "window_stddev": None if math.isnan(window_stddev) else float(window_stddev),
                "window_mean": float(window_mean),
                "stable_streak": int(stable_streak),
                "profile_after_pose": next_profile_key,
            }
            pose_metrics.append(metrics_row)
            _log(
                "Pose analysis "
                f"{pose_idx + 1}: points={point_count}, "
                f"window_stddev={'-' if math.isnan(window_stddev) else f'{window_stddev:.2f}'}, "
                f"stable_streak={stable_streak}, next_profile={next_profile_key}"
            )
            _progress(
                {
                    "phase": "capture",
                    "angle_deg": float(angle_deg),
                    "pose_index": int(pose_idx) + 1,
                    "profile_key": next_profile_key,
                    "point_count": int(point_count),
                    "window_stddev": None if math.isnan(window_stddev) else float(window_stddev),
                    "stable_streak": int(stable_streak),
                    "capture_fraction": min(1.0, float(angle_deg) / max(1e-6, capture_total_rotation_deg)),
                }
            )
            active_profile_key = next_profile_key
            current_profile = SCAN_RESOLUTION_PROFILES[active_profile_key]

        quick_metric_future = None
        quick_metric_meta: tuple[int, float] | None = None
        try:
            _log("Dynamic scan started.")
            if self.pending_scan_camera_preset is not None and self.camera.uses_http_api:
                preset_res = self.camera.remote_apply_preset_values(dict(self.pending_scan_camera_preset))
                if not preset_res.success:
                    return {"success": False, "message": f"Failed to apply saved camera preset: {preset_res.message}"}
                ok, status, status_msg = self.camera.get_remote_status()
                if ok and status is not None:
                    self.dynamic_lock_state = status
                else:
                    _log(f"Remote status after preset apply unavailable: {status_msg}")
            elif not self.camera.uses_http_api:
                lock_res = self.camera.set_autofocus_lock(True)
                self.dynamic_lock_state = {"focus": {"locked": bool(lock_res.success)}}

            microstep_res = _timed_esp(
                f"Dynamic scan: set microstep={current_profile.microstep}",
                lambda: self.esp.set_microstep(current_profile.microstep),
            )
            if not microstep_res.success:
                return {"success": False, "message": microstep_res.message}
            current_microstep = current_profile.microstep
            enable_res = _timed_esp("Dynamic scan: enable motor", lambda: self.esp.enable_motor(True))
            if not enable_res.success:
                return {"success": False, "message": enable_res.message}
            wake_res = _timed_esp("Dynamic scan: wake motor", lambda: self.esp.sleep_motor(False))
            if not wake_res.success:
                return {"success": False, "message": wake_res.message}

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dynamic-metric") as metric_pool:
                while True:
                    if self.dynamic_abort_event.is_set() or (cancel_token is not None and cancel_token.is_cancelled):
                        return {
                            "success": False,
                            "message": "Dynamic scan aborted.",
                            "frames": frame_entries,
                            "profile_history": profile_history,
                            "pose_metrics": pose_metrics,
                            "started_ms": started_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    _log(f"Pose {pose_index + 1}: capture at {current_angle_deg:.4f} deg using {current_profile.label}.")
                    ok_off, off_frame, off_msg = self._capture_frame_raw_retry(
                        retries=3,
                        backoff_sec=0.2,
                        trace_label=f"Dynamic pose {pose_index + 1} laser-OFF capture",
                        trace_cb=message_cb,
                    )
                    if not ok_off or off_frame is None:
                        return {
                            "success": False,
                            "message": f"Laser-off capture failed: {off_msg}",
                            "frames": frame_entries,
                            "profile_history": profile_history,
                            "pose_metrics": pose_metrics,
                            "started_ms": started_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    laser_on = _timed_esp(
                        f"Dynamic pose {pose_index + 1}: lasers ON mask={laser_mask}",
                        lambda: self.esp.lasers(laser_mask, True),
                    )
                    if not laser_on.success:
                        return {
                            "success": False,
                            "message": laser_on.message,
                            "frames": frame_entries,
                            "profile_history": profile_history,
                            "pose_metrics": pose_metrics,
                            "started_ms": started_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    ok_on, on_frame, on_msg = self._capture_frame_raw_retry(
                        retries=3,
                        backoff_sec=0.25,
                        trace_label=f"Dynamic pose {pose_index + 1} laser-ON capture",
                        trace_cb=message_cb,
                    )
                    _timed_esp(
                        f"Dynamic pose {pose_index + 1}: lasers OFF mask={laser_mask}",
                        lambda: self.esp.lasers(laser_mask, False),
                    )
                    if not ok_on or on_frame is None:
                        return {
                            "success": False,
                            "message": on_msg,
                            "frames": frame_entries,
                            "profile_history": profile_history,
                            "pose_metrics": pose_metrics,
                            "started_ms": started_ms,
                            "ended_ms": int(time.time() * 1000),
                        }

                    on_frame_oriented = self._oriented(on_frame)
                    off_frame_oriented = self._oriented(off_frame)
                    on_name = f"frame_{pose_index:06d}.{fmt}"
                    off_name = f"frame_{pose_index:06d}_off.{fmt}"
                    on_path = images_dir / on_name
                    off_path = ref_dir / off_name
                    if not cv2.imwrite(str(on_path), on_frame_oriented):
                        return {"success": False, "message": f"Failed to save {on_path.name}"}
                    if not cv2.imwrite(str(off_path), off_frame_oriented):
                        return {"success": False, "message": f"Failed to save {off_path.name}"}

                    frame_entries.append(
                        {
                            "frame_index": int(pose_index),
                            "filename": on_name,
                            "laser_on_filename": on_name,
                            "laser_off_filename": str(Path("reference") / off_name).replace("\\", "/"),
                            "angle_deg": float(current_angle_deg),
                            "timestamp_ms": int(time.time() * 1000),
                        }
                    )
                    profile_history.append(
                        {
                            "pose_index": int(pose_index),
                            "angle_deg": float(current_angle_deg),
                            "profile_key": current_profile.key,
                            "profile_label": current_profile.label,
                            "microstep": int(current_profile.microstep),
                            "deg_per_pose": float(360.0 / current_profile.positions_per_revolution),
                        }
                    )

                    prev_future = quick_metric_future
                    prev_meta = quick_metric_meta
                    quick_metric_future = metric_pool.submit(
                        _capture_pose_metric,
                        on_frame_oriented.copy(),
                        off_frame_oriented.copy(),
                        float(current_angle_deg),
                    )
                    quick_metric_meta = (int(pose_index), float(current_angle_deg))
                    if prev_future is not None and prev_meta is not None:
                        metric_payload = prev_future.result()
                        _integrate_pose_metric(metric_payload, prev_meta[0], prev_meta[1])

                    if current_angle_deg >= (capture_total_rotation_deg - 1e-9):
                        break

                    remaining_deg = max(0.0, capture_total_rotation_deg - current_angle_deg)
                    if remaining_deg < (360.0 / SCAN_RESOLUTION_PROFILES["medium"].positions_per_revolution):
                        if active_profile_key != "high":
                            active_profile_key = "high"
                            current_profile = SCAN_RESOLUTION_PROFILES["high"]
                            _log("Adaptive scan: forcing High resolution near final angle for finer closing steps.")

                    if current_profile.microstep != current_microstep:
                        microstep_res = _timed_esp(
                            f"Dynamic scan: switch microstep={current_profile.microstep}",
                            lambda: self.esp.set_microstep(current_profile.microstep),
                        )
                        if not microstep_res.success:
                            return {"success": False, "message": microstep_res.message}
                        current_microstep = current_profile.microstep

                    dir_res = _timed_esp(
                        f"Dynamic pose {pose_index + 2}: set direction={direction}",
                        lambda: self.esp.set_dir(direction),
                    )
                    if not dir_res.success:
                        return {"success": False, "message": dir_res.message}
                    step_res = _timed_esp(
                        f"Dynamic pose {pose_index + 2}: motor step count=1",
                        lambda: self.esp.step(1, current_profile.pulse_us, current_profile.settle_ms),
                    )
                    if not step_res.success:
                        return {"success": False, "message": step_res.message}

                    current_angle_deg += 360.0 / current_profile.positions_per_revolution
                    pose_index += 1

                if quick_metric_future is not None and quick_metric_meta is not None:
                    metric_payload = quick_metric_future.result()
                    _integrate_pose_metric(metric_payload, quick_metric_meta[0], quick_metric_meta[1])
                    quick_metric_future = None
                    quick_metric_meta = None

                ended_capture_ms = int(time.time() * 1000)
                self._finalize_dynamic_manifest(
                    frame_entries=frame_entries,
                    started_ms=started_ms,
                    ended_ms=ended_capture_ms,
                    completed_capture=True,
                    profile_history=profile_history,
                    pose_metrics=pose_metrics,
                    message="Dynamic scan capture finished. Starting automatic point-cloud calculation.",
                )

                _progress(
                    {
                        "phase": "calc",
                        "calc_pct": 0,
                        "pose_index": len(frame_entries),
                        "profile_key": active_profile_key,
                        "point_count": pose_metrics[-1]["points"] if pose_metrics else 0,
                        "window_stddev": pose_metrics[-1]["window_stddev"] if pose_metrics else None,
                        "stable_streak": pose_metrics[-1]["stable_streak"] if pose_metrics else 0,
                    }
                )
                _log("Dynamic capture complete. Starting automatic point-cloud generation...")

                result = generate_point_cloud(
                    scan_json_path=self.dynamic_manifest_path or (self.dynamic_session_dir / "scan.json"),
                    calibration_payload=self.loaded_full_bundle,
                    options=PointCloudOptions(
                        extraction_config=extraction_cfg,
                        export_xyz=self.dynamic_export_xyz_checkbox.isChecked(),
                        save_stripe_debug=self.dynamic_save_debug_checkbox.isChecked(),
                        voxel_size_mm=float(self.dynamic_voxel_mm_spin.value()),
                        flip_rotation_direction=(direction == 0),
                    ),
                    cancel_token=cancel_token,
                    progress=(
                        lambda done, total, message: _progress(
                            {
                                "phase": "calc",
                                "calc_pct": int(round((done / max(1, total)) * 100.0)),
                                "calc_message": str(message),
                                "pose_index": len(frame_entries),
                                "profile_key": active_profile_key,
                                "point_count": pose_metrics[-1]["points"] if pose_metrics else 0,
                                "window_stddev": pose_metrics[-1]["window_stddev"] if pose_metrics else None,
                                "stable_streak": pose_metrics[-1]["stable_streak"] if pose_metrics else 0,
                            }
                        )
                    ),
                )
                ended_ms = int(time.time() * 1000)
                self._finalize_dynamic_manifest(
                    frame_entries=frame_entries,
                    started_ms=started_ms,
                    ended_ms=ended_ms,
                    completed_capture=True,
                    profile_history=profile_history,
                    pose_metrics=pose_metrics,
                    message=result.message,
                    output_dir=str(result.outputs_dir or ""),
                )
                return {
                    "success": bool(result.success),
                    "message": str(result.message),
                    "frames": frame_entries,
                    "profile_history": profile_history,
                    "pose_metrics": pose_metrics,
                    "outputs_dir": str(result.outputs_dir) if result.outputs_dir else "",
                    "report": result.report or {},
                    "started_ms": started_ms,
                    "ended_ms": ended_ms,
                }
        finally:
            try:
                self.esp.lasers(3, False)
            except Exception:
                pass
            try:
                self.esp.enable_motor(False)
            except Exception:
                pass

    def _on_dynamic_scan_progress(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        phase = str(payload.get("phase", "capture") or "capture")
        profile_key = str(payload.get("profile_key", "high") or "high")
        profile = SCAN_RESOLUTION_PROFILES.get(profile_key, SCAN_RESOLUTION_PROFILES["high"])
        self.dynamic_profile_label.setText(f"Active profile: {profile.label}")
        point_count = int(payload.get("point_count", 0) or 0)
        stable_streak = int(payload.get("stable_streak", 0) or 0)
        window_stddev = payload.get("window_stddev")
        stddev_text = "-" if window_stddev in (None, "") else f"{float(window_stddev):.2f}"
        self.dynamic_stats_label.setText(
            f"Adaptive stats: last_points={point_count}, rolling_stddev={stddev_text}, stable_streak={stable_streak}"
        )
        if phase == "calc":
            calc_pct = int(payload.get("calc_pct", 0) or 0)
            self.dynamic_progress_label.setText(f"Progress: {60 + int(round(calc_pct * 0.4))}%")
            self.dynamic_status_label.setText(str(payload.get("calc_message", "Computing point cloud...")))
            return

        capture_fraction = float(payload.get("capture_fraction", 0.0) or 0.0)
        self.dynamic_progress_label.setText(f"Progress: {int(round(capture_fraction * 60.0))}%")
        self.dynamic_step_label.setText(
            f"Pose: {int(payload.get('pose_index', 0) or 0)} @ {float(payload.get('angle_deg', 0.0) or 0.0):.4f} deg"
        )
        self.dynamic_status_label.setText("Capturing and adapting scan step size...")

    def _on_dynamic_scan_result(self, result: Any) -> None:
        if not isinstance(result, dict):
            result = {"success": False, "message": "Invalid dynamic scan result."}
        self.scan_mode = "idle"
        self.dynamic_status_label.setText("Completed" if result.get("success") else "Failed/Aborted")
        self.statusBar().showMessage(str(result.get("message", "")), 6000)
        outputs_dir = str(result.get("outputs_dir", "") or "")
        if outputs_dir:
            self._append_dynamic_log(f"Dynamic scan outputs: {outputs_dir}")
        report = result.get("report") if isinstance(result.get("report"), dict) else {}
        if report:
            gpu = report.get("gpu_runtime") if isinstance(report.get("gpu_runtime"), dict) else {}
            if gpu:
                self._append_dynamic_log(
                    "Point cloud runtime: "
                    f"backend={gpu.get('backend', 'cpu')}, "
                    f"available={'yes' if bool(gpu.get('available', False)) else 'no'}, "
                    f"reason={gpu.get('reason', '-')}"
                )
        if self.dynamic_lock_state:
            self.dynamic_lock_status_label.setText(self._format_lock_state(self.dynamic_lock_state))
        else:
            self.dynamic_lock_status_label.setText("Optics profile: saved preset applied")
        self._set_preview_active(True)
        self._refresh_controls()
        self._update_header()

    def _on_dynamic_scan_error(self, message: str) -> None:
        try:
            if self.esp.is_connected:
                self.esp.lasers(3, False)
                self.esp.enable_motor(False)
        except Exception:
            pass
        self.scan_mode = "idle"
        self.dynamic_status_label.setText("Failed/Aborted")
        self.statusBar().showMessage(f"Dynamic scan failed: {message}", 6000)
        self._set_preview_active(True)
        self._refresh_controls()
        self._update_header()

    def _on_dynamic_scan_cancelled(self, message: str) -> None:
        self.scan_mode = "idle"
        self.dynamic_status_label.setText("Cancelled")
        self.statusBar().showMessage(message, 4000)
        self._set_preview_active(True)
        self._refresh_controls()
        self._update_header()

    def _on_dynamic_scan_finished(self) -> None:
        self._refresh_controls()

    def _append_esp_log(self, text: str) -> None:
        if QThread.currentThread() is not self.thread():
            self.esp_log_requested.emit(text)
            return
        self._append_esp_log_ui(text)

    def _append_esp_log_ui(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.esp_log_lines.append(f"[{stamp}] {text}")
        self.esp_log_lines = self.esp_log_lines[-200:]
        self._set_log_text(self.esp_log, "\n".join(self.esp_log_lines), auto_scroll=True)
        self._append_master_log_ui("ESP", text)

    def _append_scan_log(self, text: str) -> None:
        if QThread.currentThread() is not self.thread():
            self.scan_log_requested.emit(text)
            return
        self._append_scan_log_ui(text)

    def _append_scan_log_ui(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.scan_log_lines.append(f"[{stamp}] {text}")
        self.scan_log_lines = self.scan_log_lines[-200:]
        self._set_log_text(self.scan_log, "\n".join(self.scan_log_lines), auto_scroll=True)
        self._append_master_log_ui("SCAN", text)

    def _append_dynamic_log(self, text: str) -> None:
        if QThread.currentThread() is not self.thread():
            self.dynamic_log_requested.emit(text)
            return
        self._append_dynamic_log_ui(text)

    def _append_dynamic_log_ui(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.dynamic_log_lines.append(f"[{stamp}] {text}")
        self.dynamic_log_lines = self.dynamic_log_lines[-300:]
        self._set_log_text(self.dynamic_log, "\n".join(self.dynamic_log_lines), auto_scroll=True)
        self._append_master_log_ui("DSCAN", text)

    def _camera_identity(self) -> dict[str, Any]:
        if self.last_frame is not None:
            w, h = frame_resolution(self._oriented(self.last_frame))
        else:
            w, h = self.camera.get_resolution()
        return {
            "camera_source_type": self.camera.source_type,
            "camera_source_value": self.camera.source_value,
            "capture_mode": "flutter_http" if self.camera.uses_http_api else "opencv_stream",
            "resolution": {"width": int(w), "height": int(h)},
            "rotate_90_ccw": bool(self.rotate_capture_checkbox.isChecked()),
        }

    def _ui_heartbeat_tick(self) -> None:
        now = time.monotonic()
        delta = now - self._ui_heartbeat_last
        self._ui_heartbeat_last = now
        if delta > 2.0:
            self._append_scan_log(f"UI heartbeat lag detected: {delta:.2f}s")

    def _preview_window_open(self) -> bool:
        return self.preview_window is not None and self.preview_window.isVisible()

    def _set_preview_active(self, active: bool) -> None:
        if active and self.camera.is_connected:
            if not self.frame_timer.isActive():
                self.frame_timer.start()
        else:
            self.frame_timer.stop()

    def _clear_preview(self) -> None:
        if self.main_preview_label is not None:
            self.main_preview_label.setText("Preview inactive")
            self.main_preview_label.setPixmap(QPixmap())
        if self.preview_window is not None:
            self.preview_window.set_preview(None)

    def _open_live_preview(self) -> None:
        if self.preview_window is not None and self.preview_window.isVisible():
            self.preview_window.raise_()
            self.preview_window.activateWindow()
            return
        self.preview_window = CameraPreviewWindow(self)
        self.preview_window.apply_theme(self._current_theme_palette())
        self.preview_window.set_log_text("\n".join(self.camera_log_lines))
        self._update_preview_click_state()
        self.preview_window.show()
        self.preview_status_label.setText("Open")
        self._refresh_remote_status()
        self._set_preview_active(True)

    def _on_preview_window_closed(self) -> None:
        self.preview_window = None
        self.preview_status_label.setText("Closed")

    def _update_preview(self) -> None:
        if not self.camera.is_connected:
            return
        if self.task_manager.is_running("calibration_task"):
            return
        if self._calibration_pipeline_depth() > 0 or self.scan_mode in {"preflight", "locking", "scan", "dynamicscan"}:
            return
        if self.task_manager.is_running("preview_frame"):
            return

        def _job(*, cancel_token=None, progress_cb=None, message_cb=None):  # noqa: ARG001
            with self.camera_access_lock:
                ok, frame = self.camera.read_frame()
            return {"ok": ok, "frame": frame}

        def _done(payload: Any) -> None:
            ok = bool(payload.get("ok")) if isinstance(payload, dict) else False
            frame = payload.get("frame") if isinstance(payload, dict) else None
            if not ok or frame is None:
                return
            self.last_frame = frame.copy()
            oriented = self._preview_frame_with_guides(self._oriented(frame))
            self._set_preview(QPixmap.fromImage(frame_to_qimage(oriented)))
            w, h = frame_resolution(oriented)
            self.resolution_label.setText(resolution_text(w, h))
            now = time.perf_counter()
            if self._last_fps_time is not None:
                dt = now - self._last_fps_time
                if dt > 0:
                    inst = 1.0 / dt
                    self._smoothed_fps = inst if self._smoothed_fps == 0 else (0.88 * self._smoothed_fps + 0.12 * inst)
                    self.fps_label.setText(f"{self._smoothed_fps:.1f}")
            self._last_fps_time = now

        self.task_manager.submit_io(
            key="preview_frame",
            fn=_job,
            lock_names=("camera",),
            drop_if_running=True,
            on_result=_done,
        )

    def _oriented(self, frame):
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) if self.rotate_capture_checkbox.isChecked() else frame

    def _should_show_calibration_alignment_overlay(self) -> bool:
        return bool(
            self._calibration_alignment_overlay
            and self.calibration.state in {CalibrationState.CAPTURE_FOCUS_REFERENCE, CalibrationState.CAPTURE_SHARED}
        )

    def _preview_frame_with_guides(self, frame: np.ndarray) -> np.ndarray:
        if not self._should_show_calibration_alignment_overlay():
            return frame
        overlay = frame.copy()
        h, w = overlay.shape[:2]
        center_x = int(round(w / 2.0))
        color = (0, 255, 255)
        cv2.line(overlay, (center_x, 0), (center_x, h - 1), color, 3, cv2.LINE_AA)
        cv2.putText(
            overlay,
            "Checkerboard center guide",
            (max(12, center_x - 170), 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
        return overlay

    def _set_preview(self, pixmap: Optional[QPixmap]) -> None:
        if self.main_preview_label is not None:
            if pixmap is None:
                self.main_preview_label.setText("Preview inactive")
                self.main_preview_label.setPixmap(QPixmap())
            else:
                target = self.main_preview_label.contentsRect().size()
                self.main_preview_label.setPixmap(
                    pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
        if self.preview_window is not None:
            self.preview_window.set_preview(pixmap)

    def _refresh_controls(self) -> None:
        connected = self.camera.is_connected
        esp_connected = self.esp.is_connected
        scan_running = (
            self.scan_mode in {"preflight", "scan", "pointcloud", "locking", "dynamicscan"}
            or self.task_manager.is_running("scan_preflight_task")
            or self.task_manager.is_running("scan_run_task")
            or self.task_manager.is_running("dynamic_scan_task")
        )
        camera_busy = any(
            self.task_manager.is_running(key)
            for key in (
                "camera_connect",
                "camera_disconnect",
                "manual_capture",
                "remote_status",
                "remote_cmd",
                "calibration_preset",
            )
        )
        calibration_busy = self.task_manager.is_running("calibration_task")
        esp_connect_busy = any(self.task_manager.is_running(key) for key in ("esp_connect", "esp_disconnect"))
        self._revalidate_loaded_bundle()
        remote = self.camera.uses_http_api
        # Keep ESP test-bench controls interactive while commands are queued/running.
        esp_manual_ready = esp_connected and not scan_running
        self.capture_button.setEnabled(
            connected and not scan_running and not camera_busy and not calibration_busy
        )
        self.connect_button.setEnabled(not connected and not scan_running and not camera_busy and not esp_connect_busy)
        self.disconnect_button.setEnabled(connected and not scan_running and not camera_busy and not esp_connect_busy)
        self.open_preview_button.setEnabled(connected and not camera_busy and not scan_running)
        self.source_combo.setEnabled(not connected and not scan_running and not camera_busy)
        self.ip_url_input.setEnabled(
            not connected and not camera_busy and self.source_combo.currentText() == "IP Camera URL"
        )
        for w in [
            self.remote_zoom_apply,
            self.remote_zoom_06_button,
            self.remote_zoom_10_button,
            self.remote_zoom_20_button,
            self.remote_af_once_button,
            self.remote_exposure_apply,
            self.remote_capture_quality_apply,
            self.remote_apply_preset_button,
        ]:
            w.setEnabled(remote and connected and not scan_running and not camera_busy)
        block_reason = self._scan_start_block_reason()
        self.scan_start_button.setEnabled(not bool(block_reason))
        self.scan_abort_button.setEnabled(self.scan_mode in {"preflight", "scan", "locking"})
        dynamic_block_reason = self._dynamic_start_block_reason()
        self.dynamic_start_button.setEnabled(not bool(dynamic_block_reason))
        self.dynamic_abort_button.setEnabled(self.scan_mode == "dynamicscan")
        self.esp_connect_button.setEnabled(not esp_connected and not scan_running and not esp_connect_busy)
        self.esp_disconnect_button.setEnabled(esp_connected and not esp_connect_busy)
        self.esp_status_button.setEnabled(esp_manual_ready)
        self.esp_apply_motor_button.setEnabled(esp_manual_ready)
        self.esp_step_n_button.setEnabled(esp_manual_ready)
        self.esp_1rev_cw_button.setEnabled(esp_manual_ready)
        self.esp_1rev_ccw_button.setEnabled(esp_manual_ready)
        self.esp_motor_enable_button.setEnabled(esp_manual_ready)
        self.esp_motor_disable_button.setEnabled(esp_manual_ready)
        self.esp_sleep_on_button.setEnabled(esp_manual_ready)
        self.esp_sleep_off_button.setEnabled(esp_manual_ready)
        self.esp_reset_driver_button.setEnabled(esp_manual_ready)
        self.esp_lasers_master_toggle.setEnabled(esp_manual_ready)
        self.esp_l1_toggle.setEnabled(esp_manual_ready and not self.esp_lasers_master_toggle.isChecked())
        self.esp_l2_toggle.setEnabled(esp_manual_ready and not self.esp_lasers_master_toggle.isChecked())
        self.esp_blink_button.setEnabled(esp_manual_ready)
        self.esp_buzz_button.setEnabled(esp_manual_ready)
        self.esp_led_toggle.setEnabled(esp_manual_ready)
        self.esp_full_test_button.setEnabled(esp_manual_ready)
        if self.scan_mode == "idle":
            self.scan_status_label.setText("Ready" if not block_reason else f"Blocked: {block_reason}")
            self.dynamic_status_label.setText(
                "Ready" if not dynamic_block_reason else f"Blocked: {dynamic_block_reason}"
            )
        self._update_calibration_workflow_controls()
        self._update_scan_bundle_banner()
        self._update_calc_controls()
        self._update_header()

    def _update_header(self) -> None:
        connected = self.camera.is_connected
        ready = (
            connected
            and self.esp.is_connected
            and self.loaded_full_bundle is not None
            and self.loaded_full_bundle_valid
            and self.scan_mode == "idle"
        )
        self.connection_badge.setText("Connected" if connected else "Disconnected")
        self.mode_badge.setText("Mode: HTTP API" if self.camera.uses_http_api else ("Mode: Local/Stream" if connected else "Mode: -"))
        self.ready_badge.setText("READY: YES" if ready else "READY: NO")
        palette = self._current_theme_palette()
        self.connection_badge.setStyleSheet(
            "font-weight:600; font-size:12px; color:{color};".format(
                color=palette["connected"] if connected else palette["disconnected"]
            )
        )
        self.ready_badge.setStyleSheet(
            "font-weight:600; font-size:12px; color:{color};".format(
                color=palette["ready"] if ready else palette["muted"]
            )
        )

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.last_frame is not None:
            self._set_preview(
                QPixmap.fromImage(frame_to_qimage(self._preview_frame_with_guides(self._oriented(self.last_frame))))
            )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._save_prefs()
        self.scan_abort_event.set()
        self.dynamic_abort_event.set()
        self.task_manager.cancel("scan_preflight_task")
        self.task_manager.cancel("scan_run_task")
        self.task_manager.cancel("pointcloud_task")
        self.task_manager.cancel("dynamic_scan_task")
        self.task_manager.cancel("calibration_task")
        self.task_manager.cancel("esp_cmd")
        self.frame_timer.stop()
        self.auto_capture_timer.stop()
        self._ui_heartbeat_timer.stop()
        self.esp.disconnect(safe=True)
        self.esp.shutdown()
        self.camera.disconnect()
        self.task_manager.shutdown()
        super().closeEvent(event)
