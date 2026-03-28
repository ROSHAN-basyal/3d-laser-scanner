from __future__ import annotations

import sys
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.camera import CameraManager  # noqa: E402
from app.esp import EspController  # noqa: E402
from app.full_calibration import FullCalibrationManager  # noqa: E402
from app.utils import frame_to_qimage  # noqa: E402
from Calibration_Auto_Capture.profile import (  # noqa: E402
    AUTO_CAPTURE_PROFILE_PATH,
    CalibrationAutoCaptureProfile,
    load_auto_capture_profile,
    save_auto_capture_profile,
)


class AutoCaptureTunerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Calibration Auto-Capture Tuner")
        self.resize(1720, 1180)
        self.camera = CameraManager()
        self.esp = EspController()
        self.calibration = FullCalibrationManager()
        self.profile = load_auto_capture_profile()
        self.last_frame = None
        self._loading_profile = False

        central = QWidget(self)
        layout = QVBoxLayout(central)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("Preview inactive")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(420)
        self.preview_label.setMinimumWidth(420)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout.addWidget(self.preview_label, 1)

        camera_group = QGroupBox("Camera")
        camera_form = QFormLayout(camera_group)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["IP Camera URL", "Local Webcam"])
        self.ip_input = QLineEdit("http://192.168.1.64:8088")
        self.camera_connect_button = QPushButton("Connect Camera")
        self.camera_disconnect_button = QPushButton("Disconnect Camera")
        camera_buttons = QWidget()
        camera_buttons_layout = QHBoxLayout(camera_buttons)
        camera_buttons_layout.setContentsMargins(0, 0, 0, 0)
        camera_buttons_layout.addWidget(self.camera_connect_button)
        camera_buttons_layout.addWidget(self.camera_disconnect_button)
        camera_form.addRow("Source", self.source_combo)
        camera_form.addRow("URL", self.ip_input)
        camera_form.addRow(camera_buttons)

        esp_group = QGroupBox("ESP")
        esp_form = QFormLayout(esp_group)
        self.port_combo = QComboBox()
        self.refresh_ports_button = QPushButton("Refresh")
        port_row = QWidget()
        port_layout = QHBoxLayout(port_row)
        port_layout.setContentsMargins(0, 0, 0, 0)
        port_layout.addWidget(self.port_combo, 1)
        port_layout.addWidget(self.refresh_ports_button)
        self.esp_connect_button = QPushButton("Connect ESP")
        self.esp_disconnect_button = QPushButton("Disconnect ESP")
        self.motor_enable_button = QPushButton("Enable Motor")
        self.motor_disable_button = QPushButton("Disable Motor")
        esp_buttons = QWidget()
        esp_buttons_layout = QHBoxLayout(esp_buttons)
        esp_buttons_layout.setContentsMargins(0, 0, 0, 0)
        esp_buttons_layout.addWidget(self.esp_connect_button)
        esp_buttons_layout.addWidget(self.esp_disconnect_button)
        motor_buttons = QWidget()
        motor_buttons_layout = QHBoxLayout(motor_buttons)
        motor_buttons_layout.setContentsMargins(0, 0, 0, 0)
        motor_buttons_layout.addWidget(self.motor_enable_button)
        motor_buttons_layout.addWidget(self.motor_disable_button)
        esp_form.addRow("Port", port_row)
        esp_form.addRow(esp_buttons)
        esp_form.addRow(motor_buttons)

        profile_group = QGroupBox("Auto-Capture Profile")
        profile_form = QFormLayout(profile_group)
        self.steps_each_direction_spin = QSpinBox()
        self.steps_each_direction_spin.setRange(1, 50)
        self.microstep_combo = QComboBox()
        for mode in (1, 2, 4, 8, 16):
            self.microstep_combo.addItem(str(mode), mode)
        self.arc_per_pose_spin = QDoubleSpinBox()
        self.arc_per_pose_spin.setRange(0.05, 20.0)
        self.arc_per_pose_spin.setDecimals(3)
        self.arc_per_pose_spin.setSuffix(" deg")
        self.pulse_us_spin = QSpinBox()
        self.pulse_us_spin.setRange(50, 20000)
        self.pulse_us_spin.setSuffix(" us")
        self.settle_ms_spin = QSpinBox()
        self.settle_ms_spin.setRange(0, 2000)
        self.settle_ms_spin.setSuffix(" ms")
        self.left_direction_combo = QComboBox()
        self.left_direction_combo.addItem("CCW (0)", 0)
        self.left_direction_combo.addItem("CW (1)", 1)
        self.right_direction_combo = QComboBox()
        self.right_direction_combo.addItem("CCW (0)", 0)
        self.right_direction_combo.addItem("CW (1)", 1)
        self.reverse_preview_checkbox = QCheckBox("Rotate preview 90deg CCW")
        self.reverse_preview_checkbox.setChecked(True)
        self.reverse_preview_checkbox.setEnabled(False)
        self.computed_label = QLabel("-")
        self.board_cols_spin = QSpinBox()
        self.board_cols_spin.setRange(3, 20)
        self.board_cols_spin.setValue(7)
        self.board_rows_spin = QSpinBox()
        self.board_rows_spin.setRange(3, 20)
        self.board_rows_spin.setValue(5)
        self.validate_pose_button = QPushButton("Validate Pose")
        self.pose_status_label = QLabel("Pose validation: -")
        self.save_profile_button = QPushButton("Save Profile JSON")
        self.step_left_button = QPushButton("Step Left Pose")
        self.step_right_button = QPushButton("Step Right Pose")
        step_buttons = QWidget()
        step_buttons_layout = QHBoxLayout(step_buttons)
        step_buttons_layout.setContentsMargins(0, 0, 0, 0)
        step_buttons_layout.addWidget(self.step_left_button)
        step_buttons_layout.addWidget(self.step_right_button)
        profile_form.addRow("Steps each direction (n)", self.steps_each_direction_spin)
        profile_form.addRow("Microstep", self.microstep_combo)
        profile_form.addRow("Arc per pose", self.arc_per_pose_spin)
        profile_form.addRow("Pulse width", self.pulse_us_spin)
        profile_form.addRow("Settle", self.settle_ms_spin)
        profile_form.addRow("Left direction", self.left_direction_combo)
        profile_form.addRow("Right direction", self.right_direction_combo)
        profile_form.addRow(self.reverse_preview_checkbox)
        profile_form.addRow("Inner corners (cols)", self.board_cols_spin)
        profile_form.addRow("Inner corners (rows)", self.board_rows_spin)
        profile_form.addRow("Computed", self.computed_label)
        profile_form.addRow(step_buttons)
        profile_form.addRow(self.validate_pose_button)
        profile_form.addRow(self.pose_status_label)
        profile_form.addRow(self.save_profile_button)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Tuner log")
        self.log.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_splitter = QSplitter(Qt.Orientation.Vertical)
        left_splitter.setChildrenCollapsible(False)
        left_splitter.addWidget(preview_group)
        left_splitter.addWidget(self.log)
        left_splitter.setStretchFactor(0, 8)
        left_splitter.setStretchFactor(1, 2)
        left_splitter.setSizes([780, 220])
        left_layout.addWidget(left_splitter, 1)

        right_panel = QWidget()
        right_col = QVBoxLayout(right_panel)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.addWidget(camera_group)
        right_col.addWidget(esp_group)
        right_col.addWidget(profile_group)
        right_col.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        right_scroll.setWidget(right_panel)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.addWidget(left_panel)
        main_splitter.addWidget(right_scroll)
        main_splitter.setStretchFactor(0, 9)
        main_splitter.setStretchFactor(1, 3)
        main_splitter.setSizes([1180, 420])
        layout.addWidget(main_splitter, 1)
        self.setCentralWidget(central)

        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._update_preview)
        self.timer.start()

        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        self.camera_connect_button.clicked.connect(self._connect_camera)
        self.camera_disconnect_button.clicked.connect(self._disconnect_camera)
        self.refresh_ports_button.clicked.connect(self._refresh_ports)
        self.esp_connect_button.clicked.connect(self._connect_esp)
        self.esp_disconnect_button.clicked.connect(self._disconnect_esp)
        self.motor_enable_button.clicked.connect(lambda: self._toggle_motor(True))
        self.motor_disable_button.clicked.connect(lambda: self._toggle_motor(False))
        self.step_left_button.clicked.connect(lambda: self._step_pose("left"))
        self.step_right_button.clicked.connect(lambda: self._step_pose("right"))
        self.validate_pose_button.clicked.connect(self._validate_pose)
        self.save_profile_button.clicked.connect(self._save_profile)
        self.steps_each_direction_spin.valueChanged.connect(self._sync_profile_from_ui)
        self.microstep_combo.currentIndexChanged.connect(self._sync_profile_from_ui)
        self.arc_per_pose_spin.valueChanged.connect(self._sync_profile_from_ui)
        self.pulse_us_spin.valueChanged.connect(self._sync_profile_from_ui)
        self.settle_ms_spin.valueChanged.connect(self._sync_profile_from_ui)
        self.left_direction_combo.currentIndexChanged.connect(self._sync_profile_from_ui)
        self.right_direction_combo.currentIndexChanged.connect(self._sync_profile_from_ui)

        self._refresh_ports()
        self._load_profile_into_ui()
        self._on_source_changed(self.source_combo.currentText())

    def _append_log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _load_profile_into_ui(self) -> None:
        self._loading_profile = True
        self.steps_each_direction_spin.setValue(self.profile.steps_each_direction)
        idx = self.microstep_combo.findData(self.profile.microstep)
        self.microstep_combo.setCurrentIndex(max(0, idx))
        self.arc_per_pose_spin.setValue(self.profile.arc_per_pose_deg)
        self.pulse_us_spin.setValue(self.profile.pulse_us)
        self.settle_ms_spin.setValue(self.profile.settle_ms)
        self.left_direction_combo.setCurrentIndex(self.left_direction_combo.findData(self.profile.left_direction))
        self.right_direction_combo.setCurrentIndex(self.right_direction_combo.findData(self.profile.right_direction))
        self._loading_profile = False
        self._update_computed_label()

    def _sync_profile_from_ui(self) -> None:
        if self._loading_profile:
            return
        self.profile = CalibrationAutoCaptureProfile(
            steps_each_direction=self.steps_each_direction_spin.value(),
            microstep=int(self.microstep_combo.currentData() or 8),
            arc_per_pose_deg=float(self.arc_per_pose_spin.value()),
            pulse_us=self.pulse_us_spin.value(),
            settle_ms=self.settle_ms_spin.value(),
            left_direction=int(self.left_direction_combo.currentData() or 0),
            right_direction=int(self.right_direction_combo.currentData() or 1),
        )
        self._update_computed_label()

    def _update_computed_label(self) -> None:
        self.computed_label.setText(
            f"{self.profile.summary()} | total poses={self.profile.total_pose_count} | profile={AUTO_CAPTURE_PROFILE_PATH.name}"
        )

    def _on_source_changed(self, value: str) -> None:
        self.ip_input.setEnabled(value == "IP Camera URL")

    def _connect_camera(self) -> None:
        source = self.source_combo.currentText()
        result = self.camera.connect(source, self.ip_input.text().strip())
        self._append_log(result.message)
        if not result.success:
            QMessageBox.warning(self, "Camera Connect Failed", result.message)

    def _disconnect_camera(self) -> None:
        self.camera.disconnect()
        self.preview_label.setText("Preview inactive")
        self.preview_label.setPixmap(QPixmap())
        self._append_log("Camera disconnected.")

    def _refresh_ports(self) -> None:
        self.port_combo.clear()
        self.port_combo.addItems(EspController.list_ports())

    def _connect_esp(self) -> None:
        port = self.port_combo.currentText().strip()
        if not port:
            QMessageBox.warning(self, "No Port", "No ESP serial port selected.")
            return
        result = self.esp.connect(port)
        self._append_log(result.message)
        if not result.success:
            QMessageBox.warning(self, "ESP Connect Failed", result.message)

    def _disconnect_esp(self) -> None:
        self.esp.disconnect(safe=False)
        self._append_log("ESP disconnected.")

    def _toggle_motor(self, enabled: bool) -> None:
        if not self.esp.is_connected:
            QMessageBox.warning(self, "ESP Not Connected", "Connect ESP first.")
            return
        wake = self.esp.sleep_motor(False)
        self._append_log(f"wake motor: {wake.message}")
        if not wake.success:
            QMessageBox.warning(self, "Motor Control Failed", wake.message)
            return
        result = self.esp.enable_motor(enabled)
        self._append_log(f"{'enable' if enabled else 'disable'} motor: {result.message}")
        if not result.success:
            QMessageBox.warning(self, "Motor Control Failed", result.message)

    def _step_pose(self, direction_name: str) -> None:
        self._sync_profile_from_ui()
        if not self.esp.is_connected:
            QMessageBox.warning(self, "ESP Not Connected", "Connect ESP first.")
            return
        direction = self.profile.left_direction if direction_name == "left" else self.profile.right_direction
        for label, res in (
            ("set microstep", self.esp.set_microstep(self.profile.microstep)),
            ("enable motor", self.esp.enable_motor(True)),
            ("wake motor", self.esp.sleep_motor(False)),
            ("set direction", self.esp.set_dir(direction)),
            (
                f"step {self.profile.steps_per_pose} microsteps",
                self.esp.step(self.profile.steps_per_pose, self.profile.pulse_us, self.profile.settle_ms),
            ),
        ):
            self._append_log(f"{direction_name.upper()} {label}: {res.message}")
            if not res.success:
                QMessageBox.warning(self, "Motor Step Failed", f"{label}: {res.message}")
                return

    def _save_profile(self) -> None:
        self._sync_profile_from_ui()
        target = save_auto_capture_profile(self.profile)
        self._append_log(f"Saved auto-capture profile: {target}")
        QMessageBox.information(self, "Saved", f"Profile saved to:\n{target}")

    def _current_preview_frame(self):
        frame = None
        if self.last_frame is not None:
            frame = self.last_frame.copy()
        elif self.camera.is_connected:
            ok, current = self.camera.read_frame()
            if ok and current is not None:
                frame = current
                self.last_frame = current.copy()
        if frame is None:
            return None
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    def _show_frame(self, frame) -> None:
        pixmap = QPixmap.fromImage(frame_to_qimage(frame))
        self.preview_label.setPixmap(
            pixmap.scaled(
                self.preview_label.contentsRect().size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _validate_pose(self) -> None:
        frame = self._current_preview_frame()
        if frame is None:
            QMessageBox.warning(self, "No Preview Frame", "Connect the camera and wait for preview before validating.")
            return
        pattern = (self.board_cols_spin.value(), self.board_rows_spin.value())
        found, corners, annotated = self.calibration._detect_checkerboard(frame, pattern)
        self._show_frame(self._overlay_guide(annotated))
        if found and corners is not None:
            self.pose_status_label.setText("Pose validation: VALID")
            self._append_log(
                f"Pose validation: VALID checkerboard detected for pattern {pattern[0]}x{pattern[1]}."
            )
            return
        self.pose_status_label.setText("Pose validation: INVALID")
        self._append_log(
            f"Pose validation: INVALID checkerboard not detected for pattern {pattern[0]}x{pattern[1]}."
        )

    def _overlay_guide(self, frame):
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        overlay = frame.copy()
        h, w = overlay.shape[:2]
        center_x = int(round(w / 2.0))
        line_thickness = max(1, int(round(w * 0.00105)))
        cv2.line(overlay, (center_x, 0), (center_x, h - 1), (0, 255, 255), line_thickness, cv2.LINE_AA)
        return overlay

    def _update_preview(self) -> None:
        if not self.camera.is_connected:
            return
        ok, frame = self.camera.read_frame()
        if not ok or frame is None:
            return
        self.last_frame = frame.copy()
        preview = self._overlay_guide(frame)
        pixmap = QPixmap.fromImage(frame_to_qimage(preview))
        self.preview_label.setPixmap(
            pixmap.scaled(
                self.preview_label.contentsRect().size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.timer.stop()
            self.camera.disconnect()
            self.esp.disconnect(safe=False)
        finally:
            super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    window = AutoCaptureTunerWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
