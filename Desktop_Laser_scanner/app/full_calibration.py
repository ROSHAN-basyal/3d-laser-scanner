import csv
import json
import math
import os
import shutil
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .laser_segmentation import (
    build_pattern_roi_mask,
    extract_horus_calibration_centerline,
    load_spectrum_dial,
)
from .point_cloud import StripeExtractionConfig, _compute_intensity_difference_roi


class CalibrationState:
    IDLE = "IDLE"
    CAPTURE_FOCUS_REFERENCE = "CAPTURE_FOCUS_REFERENCE"
    CAPTURE_SHARED = "CAPTURE_SHARED"
    RUN_SHARED_CAL = "RUN_SHARED_CAL"
    CAPTURE_CAMERA = "CAPTURE_CAMERA"
    RUN_CAMERA_CAL = "RUN_CAMERA_CAL"
    CAPTURE_LASER = "CAPTURE_LASER"
    RUN_LASER_CAL = "RUN_LASER_CAL"
    CAPTURE_AXIS = "CAPTURE_AXIS"
    RUN_AXIS_CAL = "RUN_AXIS_CAL"
    READY_TO_SAVE = "READY_TO_SAVE"
    SAVED = "SAVED"


@dataclass
class CaptureResult:
    success: bool
    message: str
    accepted: bool = False
    phase: str = ""
    image_path: Optional[Path] = None
    annotated_path: Optional[Path] = None


@dataclass
class OperationResult:
    success: bool
    message: str


@dataclass
class SaveResult:
    success: bool
    message: str
    output_dir: Optional[Path] = None
    json_path: Optional[Path] = None
    npz_path: Optional[Path] = None


class FullCalibrationManager:
    # Unified flow in one module: camera -> laser plane -> axis -> save bundle.
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reset_runtime()
        self.camera_preset: Optional[dict[str, Any]] = None
        self.camera_lock_state: Optional[dict[str, Any]] = None
        self.spectrum_dial: dict[str, Any] = {}
        self.spectrum_dial_path: Optional[Path] = None
        self.reload_spectrum_dial()

    def _reset_runtime(self) -> None:
        self._shutdown_write_pool()
        self.state = CalibrationState.IDLE
        self.project_root: Optional[Path] = None
        self.working_root: Optional[Path] = None
        self.raw_images_root: Optional[Path] = None
        self.annotated_root: Optional[Path] = None
        self.output_root: Optional[Path] = None
        self.camera_axis_output_dir: Optional[Path] = None
        self.laser_debug_dir: Optional[Path] = None
        self.laser_intensity_diff_dir: Optional[Path] = None
        self.laser_line_output_dir: Optional[Path] = None
        self.laser_line_stripped_dir: Optional[Path] = None
        self.laser_line_only_dir: Optional[Path] = None
        self.laser_mask_dir: Optional[Path] = None
        self.laser_overlay_dir: Optional[Path] = None
        self.output_tmp_root: Optional[Path] = None
        self.logs_dir: Optional[Path] = None
        self.focus_reference_dir: Optional[Path] = None
        self.camera_images_dir: Optional[Path] = None
        self.laser_images_dir: Optional[Path] = None
        self.axis_images_dir: Optional[Path] = None
        self.camera_annotated_dir: Optional[Path] = None
        self.laser_annotated_dir: Optional[Path] = None
        self.axis_annotated_dir: Optional[Path] = None
        self.detect_log_path: Optional[Path] = None
        self.focus_reference_image_path: Optional[Path] = None
        self.shared_pairs: list[dict[str, Any]] = []
        self.validation_dirty = False

        self.session_id = ""
        self.session_name = ""
        self.camera_identity: dict[str, Any] = {}
        self.camera_identity_hash = ""
        self.capture_mode = ""
        self.rotate_90_ccw = False

        self.inner_cols = 7
        self.inner_rows = 5
        self.square_size_mm = 28.0
        self.camera_target = 25
        self.laser_target = 20
        self.axis_target = 12
        self.laser_mode = "laser1"

        self._camera_index = 0
        self._laser_index = 0
        self._axis_index = 0
        self._camera_valid: list[dict[str, Any]] = []
        self._laser_valid: list[dict[str, Any]] = []
        self._axis_valid: list[dict[str, Any]] = []
        self._camera_invalid = 0
        self._laser_invalid = 0
        self._axis_invalid = 0
        self._capture_write_pool: Optional[ThreadPoolExecutor] = None
        self._pending_write_futures: list[Any] = []

        self.bundle_payload: Optional[dict[str, Any]] = None
        self.camera_solution: Optional[dict[str, Any]] = None
        self.laser_solution: Optional[dict[str, Any]] = None
        self.axis_solution: Optional[dict[str, Any]] = None
        self.algorithm_version = {
            "camera": "v1",
            "laser": "v9_centerline_from_wide_roi_iggm",
            "axis": "v1",
        }

    @property
    def camera_valid_count(self) -> int:
        return len(self._camera_valid)

    @property
    def laser_valid_count(self) -> int:
        return len(self._laser_valid)

    @property
    def axis_valid_count(self) -> int:
        return len(self._axis_valid)

    @property
    def camera_invalid_count(self) -> int:
        return self._camera_invalid

    @property
    def laser_invalid_count(self) -> int:
        return self._laser_invalid

    @property
    def axis_invalid_count(self) -> int:
        return self._axis_invalid

    @property
    def shared_pose_count(self) -> int:
        return len(self.shared_pairs)

    @property
    def has_active_session(self) -> bool:
        return self.working_root is not None and self.state != CalibrationState.IDLE

    @staticmethod
    def compute_camera_identity_hash(identity: dict[str, Any]) -> str:
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return f"{abs(hash(canonical)):016x}"[:16]

    def set_camera_preset(self, preset: Optional[dict[str, Any]]) -> None:
        self.camera_preset = dict(preset) if isinstance(preset, dict) else None

    def set_camera_lock_state(self, state: Optional[dict[str, Any]]) -> None:
        self.camera_lock_state = dict(state) if isinstance(state, dict) else None

    def _default_spectrum_path(self) -> Path:
        return Path(__file__).resolve().parent.parent / "Spectrum_dial"

    def reload_spectrum_dial(self, path: Optional[Path] = None) -> OperationResult:
        target = Path(path) if path is not None else self._default_spectrum_path()
        cfg, msg = load_spectrum_dial(target)
        self.spectrum_dial = dict(cfg)
        self.spectrum_dial_path = target
        return OperationResult(True, msg)

    def start_session(
        self,
        *,
        session_dir: Path,
        calibration_session_name: str,
        camera_identity: dict[str, Any],
        capture_mode: str,
        rotate_90_ccw: bool,
        inner_cols: int,
        inner_rows: int,
        square_size_mm: float,
        camera_target: int,
        laser_target: int,
        axis_target: int,
        laser_mode: str,
    ) -> Path:
        self._reset_runtime()
        self.reload_spectrum_dial()
        self.project_root = session_dir.parent.parent if session_dir is not None else None
        self.session_name = self._sanitize_name(calibration_session_name, "calibration_session")
        self.session_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        self.camera_identity = dict(camera_identity)
        self.camera_identity_hash = self.compute_camera_identity_hash(self.camera_identity)
        self.capture_mode = capture_mode
        self.rotate_90_ccw = rotate_90_ccw
        self.inner_cols = int(inner_cols)
        self.inner_rows = int(inner_rows)
        self.square_size_mm = float(square_size_mm)
        self.camera_target = max(3, int(camera_target))
        self.laser_target = max(3, int(laser_target))
        self.axis_target = max(8, int(axis_target))
        self.laser_mode = str(laser_mode)

        self.working_root = session_dir
        self.raw_images_root = self.working_root / "raw_images"
        self.output_root = self.working_root / "output"
        self.output_tmp_root = self.working_root / "output__tmp"
        self.camera_axis_output_dir = self.output_root / "Camera_And_Axis_output_images"
        self.annotated_root = self.camera_axis_output_dir
        self.laser_debug_dir = self.output_root / "Laser_calbration_output_images"
        self.laser_intensity_diff_dir = self.laser_debug_dir / "intensity_diff"
        self.laser_line_output_dir = self.laser_debug_dir / "laser_line_output"
        self.laser_line_stripped_dir = None
        self.laser_line_only_dir = self.laser_intensity_diff_dir
        self.laser_mask_dir = None
        self.laser_overlay_dir = self.laser_line_output_dir
        self.logs_dir = self.working_root / "logs"
        self.focus_reference_dir = self.raw_images_root / "focus_reference"
        self.camera_images_dir = self.raw_images_root / "camera"
        self.laser_images_dir = self.raw_images_root / "laser"
        self.axis_images_dir = self.raw_images_root / "axis"
        self.camera_annotated_dir = self.camera_axis_output_dir
        self.laser_annotated_dir = self.laser_line_output_dir
        self.axis_annotated_dir = self.camera_axis_output_dir
        self.detect_log_path = self.logs_dir / "detect_log.csv"

        for path in (
            self.focus_reference_dir,
            self.camera_images_dir,
            self.laser_images_dir,
            self.axis_images_dir,
            self.camera_axis_output_dir,
            self.camera_annotated_dir,
            self.laser_annotated_dir,
            self.axis_annotated_dir,
            self.output_root,
            self.laser_debug_dir,
            self.laser_intensity_diff_dir,
            self.laser_line_output_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

        with self.detect_log_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["phase", "filename", "accepted", "note"])

        self.state = CalibrationState.CAPTURE_FOCUS_REFERENCE
        return self.working_root

    def abort_capture(self) -> OperationResult:
        if self.state in {
            CalibrationState.CAPTURE_FOCUS_REFERENCE,
            CalibrationState.CAPTURE_SHARED,
            CalibrationState.RUN_SHARED_CAL,
            CalibrationState.CAPTURE_CAMERA,
            CalibrationState.RUN_CAMERA_CAL,
            CalibrationState.CAPTURE_LASER,
            CalibrationState.RUN_LASER_CAL,
            CalibrationState.CAPTURE_AXIS,
            CalibrationState.RUN_AXIS_CAL,
        }:
            self.state = CalibrationState.IDLE
            return OperationResult(True, "Calibration session aborted.")
        return OperationResult(False, "Nothing to abort.")

    def capture_focus_reference(self, frame: np.ndarray) -> CaptureResult:
        annotated = frame.copy()
        cv2.putText(
            annotated,
            "Focus reference",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (20, 200, 30),
            2,
            cv2.LINE_AA,
        )
        with self._lock:
            if self.state != CalibrationState.CAPTURE_FOCUS_REFERENCE:
                return CaptureResult(False, "Focus reference step is not active.", phase="focus_reference")
            if self.focus_reference_dir is None:
                return CaptureResult(False, "Calibration session not initialized.", phase="focus_reference")
            try:
                self._check_pending_write_errors()
            except Exception as exc:  # noqa: BLE001
                return CaptureResult(False, f"Background calibration write failed: {exc}", phase="focus_reference")
            image_path = self.focus_reference_dir / "focus_reference.png"
            annotated_path = self.output_root / "focus_reference.png" if self.output_root is not None else None
            self.focus_reference_image_path = image_path
            self.state = CalibrationState.CAPTURE_SHARED

        if annotated_path is not None:
            self._submit_capture_write(
                self._persist_capture_assets,
                image_path,
                frame.copy(),
                annotated_path,
                annotated,
            )
        return CaptureResult(
            True,
            "Focus reference saved. Capture paired laser-off / laser-on images for each board pose.",
            accepted=True,
            phase="focus_reference",
            image_path=image_path,
            annotated_path=annotated_path,
        )

    def capture_shared_pose_pair(
        self,
        laser_off_frame: np.ndarray,
        laser_on_frame: np.ndarray,
    ) -> CaptureResult:
        with self._lock:
            if self.state != CalibrationState.CAPTURE_SHARED:
                return CaptureResult(False, "Shared calibration capture is not active.", phase="shared")
            if (
                self.camera_images_dir is None
                or self.laser_images_dir is None
                or self.axis_images_dir is None
                or self.camera_annotated_dir is None
                or self.laser_annotated_dir is None
                or self.axis_annotated_dir is None
            ):
                return CaptureResult(False, "Calibration session not initialized.", phase="shared")
            try:
                self._check_pending_write_errors()
            except Exception as exc:  # noqa: BLE001
                return CaptureResult(False, f"Background calibration write failed: {exc}", phase="shared")

            pose_idx = self._camera_index
            off_name = f"pose_{pose_idx:04d}_off.png"
            on_name = f"pose_{pose_idx:04d}_on.png"
            self._camera_index += 1
            self._laser_index += 1
            self._axis_index += 1
            off_image_path = self.camera_images_dir / off_name
            off_axis_path = self.axis_images_dir / off_name
            on_image_path = self.laser_images_dir / on_name
            off_annotated_path = self.camera_annotated_dir / f"{Path(off_name).stem}_annotated.png"
            off_axis_annotated_path = self.axis_annotated_dir / f"{Path(off_name).stem}_annotated.png"
            on_annotated_path = self.laser_annotated_dir / f"{Path(on_name).stem}_annotated.png"
            self.validation_dirty = True
            self.shared_pairs.append(
                {
                    "pose_index": int(pose_idx),
                    "laser_off_filename": off_name,
                    "laser_on_filename": on_name,
                    "checkerboard_valid": None,
                    "laser_valid": None,
                }
            )
        annotated_off = laser_off_frame.copy()
        annotated_on = laser_on_frame.copy()
        cv2.putText(
            annotated_off,
            f"Pose {pose_idx + 1} | Laser OFF | Validation pending",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 200, 30),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated_on,
            f"Pose {pose_idx + 1} | Laser ON | Validation pending",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 200, 30),
            2,
            cv2.LINE_AA,
        )
        with self._lock:
            self._submit_capture_write(
                self._persist_capture_assets,
                off_image_path,
                laser_off_frame.copy(),
                off_annotated_path,
                annotated_off.copy(),
            )
            self._submit_capture_write(
                self._persist_capture_assets,
                off_axis_path,
                laser_off_frame.copy(),
                off_axis_annotated_path,
                annotated_off.copy(),
            )
            self._submit_capture_write(
                self._persist_capture_assets,
                on_image_path,
                laser_on_frame.copy(),
                on_annotated_path,
                annotated_on.copy(),
            )

        message = (
            f"Shared pose {pose_idx + 1} captured and saved. "
            "Validation is deferred until Process Calibration."
        )
        return CaptureResult(
            True,
            message,
            accepted=True,
            phase="shared",
            image_path=off_image_path,
            annotated_path=off_annotated_path,
        )

    def run_shared_calibration(self) -> OperationResult:
        if self.state not in {CalibrationState.CAPTURE_SHARED, CalibrationState.RUN_SHARED_CAL}:
            return OperationResult(False, "Shared calibration capture is not ready to process.")
        if self.shared_pose_count <= 0:
            return OperationResult(False, "Capture at least one shared pose before processing calibration.")
        self.state = CalibrationState.RUN_SHARED_CAL
        batch_result = self._process_shared_raw_images()
        if not batch_result.success:
            self.state = CalibrationState.CAPTURE_SHARED
            return batch_result
        self.state = CalibrationState.RUN_CAMERA_CAL
        cam_result = self.run_camera_calibration()
        if not cam_result.success:
            self.state = CalibrationState.CAPTURE_SHARED
            return cam_result
        self.state = CalibrationState.RUN_LASER_CAL
        laser_result = self.run_laser_calibration()
        if not laser_result.success:
            self.state = CalibrationState.CAPTURE_SHARED
            return laser_result
        self.state = CalibrationState.RUN_AXIS_CAL
        return self.run_axis_calibration()

    def _process_shared_raw_images(self) -> OperationResult:
        if (
            self.camera_images_dir is None
            or self.laser_images_dir is None
            or self.axis_images_dir is None
            or self.camera_annotated_dir is None
            or self.laser_annotated_dir is None
            or self.axis_annotated_dir is None
        ):
            return OperationResult(False, "Calibration session paths are not initialized.")
        try:
            self._flush_pending_writes()
        except Exception as exc:  # noqa: BLE001
            return OperationResult(False, f"Pending calibration writes failed: {exc}")

        self._reset_processed_results()
        self._prepare_processing_output_dirs()

        if not self.shared_pairs:
            return OperationResult(False, "Shared capture folders are incomplete. Capture more OFF/ON poses first.")

        object_points = self._build_object_points(self.inner_cols, self.inner_rows, self.square_size_mm)
        camera_valid_names: set[str] = set()
        laser_valid_names: set[str] = set()
        axis_valid_names: set[str] = set()
        for pair in self.shared_pairs:
            off_name = str(pair.get("laser_off_filename") or "")
            on_name = str(pair.get("laser_on_filename") or "")
            off_path = self.camera_images_dir / off_name
            on_path = self.laser_images_dir / on_name
            frame_off = cv2.imread(str(off_path), cv2.IMREAD_COLOR) if off_name else None
            frame_on = cv2.imread(str(on_path), cv2.IMREAD_COLOR) if on_name else None

            found = False
            corners = None
            camera_note = "UNREADABLE image" if frame_off is None else "INVALID checkerboard"
            camera_ok = False
            camera_axis_annotated = np.zeros((480, 640, 3), dtype=np.uint8) if frame_off is None else frame_off.copy()
            boundary_rect: Optional[tuple[int, int, int, int]] = None

            if frame_off is not None:
                found, corners, _ = self._detect_checkerboard(frame_off, (self.inner_cols, self.inner_rows))
                camera_ok = bool(found and corners is not None)
                camera_note = "VALID camera / axis pose" if camera_ok else "INVALID checkerboard"
                camera_axis_annotated, boundary_rect = self._annotate_camera_axis_pose(
                    frame_off,
                    corners,
                    camera_ok,
                    camera_note,
                )
                if camera_ok and corners is not None:
                    camera_valid_names.add(off_name)
                    axis_valid_names.add(off_name)
                    self._camera_valid.append(
                        {
                            "filename": off_name,
                            "corners": corners,
                            "object_points": object_points,
                            "image_size": (int(frame_off.shape[1]), int(frame_off.shape[0])),
                        }
                    )
                    self._axis_valid.append({"filename": off_name, "corners": corners})
                else:
                    self._camera_invalid += 1
                    self._axis_invalid += 1
            else:
                self._camera_invalid += 1
                self._axis_invalid += 1

            self._persist_annotated_capture(self.camera_annotated_dir / off_name, camera_axis_annotated)
            self._log_detection("camera", off_name, camera_ok, camera_note)
            self._log_detection("axis", off_name, camera_ok, camera_note)

            laser_ok = False
            laser_note = "UNREADABLE image" if frame_on is None else "INVALID laser line"
            diff_overlay = np.zeros_like(camera_axis_annotated)
            laser_overlay = np.zeros_like(camera_axis_annotated) if frame_on is None else frame_on.copy()
            stripe_points: Optional[list[tuple[float, float]]] = None

            if frame_on is not None and frame_off is not None and camera_ok and corners is not None and boundary_rect is not None:
                stripe_points, diff_overlay, laser_overlay = self._fit_straight_laser_centerline(
                    frame_on=frame_on,
                    frame_off=frame_off,
                    rect=boundary_rect,
                )
                laser_ok = bool(stripe_points is not None and len(stripe_points) >= 20)
                laser_note = f"VALID straight line ({len(stripe_points)} points)" if laser_ok and stripe_points is not None else "INVALID laser line"
                laser_overlay = self._annotate_detection_result(laser_overlay, laser_note, laser_ok)
                if laser_ok and stripe_points is not None:
                    laser_valid_names.add(on_name)
                    self._laser_valid.append(
                        {
                            "filename": on_name,
                            "laser_off_filename": off_name,
                            "corners": corners,
                            "stripe_pixels": stripe_points,
                        }
                    )
                else:
                    self._laser_invalid += 1
            else:
                if frame_on is not None:
                    laser_overlay = self._annotate_detection_result(laser_overlay, laser_note, False)
                self._laser_invalid += 1

            if self.laser_intensity_diff_dir is not None:
                self._persist_annotated_capture(self.laser_intensity_diff_dir / on_name, diff_overlay)
            self._persist_annotated_capture(self.laser_annotated_dir / on_name, laser_overlay)
            self._log_detection("laser", on_name, laser_ok, laser_note)

        for pair in self.shared_pairs:
            off_name = str(pair.get("laser_off_filename") or "")
            on_name = str(pair.get("laser_on_filename") or "")
            pair["checkerboard_valid"] = off_name in camera_valid_names
            pair["laser_valid"] = on_name in laser_valid_names

        self.validation_dirty = False
        if self.camera_valid_count < self.camera_target:
            return OperationResult(
                False,
                f"Not enough valid checkerboard poses ({self.camera_valid_count}/{self.camera_target}). Capture more shared poses and reprocess.",
            )
        if self.laser_valid_count < self.laser_target:
            return OperationResult(
                False,
                f"Not enough valid laser poses ({self.laser_valid_count}/{self.laser_target}). Capture more shared poses and reprocess.",
            )
        if self.axis_valid_count < max(8, self.axis_target):
            return OperationResult(
                False,
                f"Not enough valid axis poses ({self.axis_valid_count}/{max(8, self.axis_target)}). Capture more shared poses and reprocess.",
            )
        return OperationResult(
            True,
            "Shared calibration captures validated successfully. Solving camera, laser, and axis calibration.",
        )

    def _reset_processed_results(self) -> None:
        self._camera_valid = []
        self._laser_valid = []
        self._axis_valid = []
        self._camera_invalid = 0
        self._laser_invalid = 0
        self._axis_invalid = 0
        self.camera_solution = None
        self.laser_solution = None
        self.axis_solution = None
        self.bundle_payload = None

    def _prepare_processing_output_dirs(self) -> None:
        seen: set[Path] = set()
        for path in (
            self.camera_axis_output_dir,
            self.camera_annotated_dir,
            self.laser_annotated_dir,
            self.laser_intensity_diff_dir,
        ):
            if path is None:
                continue
            if path in seen:
                continue
            seen.add(path)
            shutil.rmtree(path, ignore_errors=True)
            path.mkdir(parents=True, exist_ok=True)
        if self.detect_log_path is not None:
            with self.detect_log_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["phase", "filename", "accepted", "note"])

    @staticmethod
    def _list_images(path: Optional[Path]) -> list[Path]:
        if path is None or not path.exists():
            return []
        files = (
            list(path.glob("*.png"))
            + list(path.glob("*.jpg"))
            + list(path.glob("*.jpeg"))
            + list(path.glob("*.PNG"))
            + list(path.glob("*.JPG"))
            + list(path.glob("*.JPEG"))
        )
        return sorted(files)

    @staticmethod
    def _boundary_rect_from_corners(corners: np.ndarray, image_shape: tuple[int, int]) -> tuple[int, int, int, int]:
        pts = corners.astype(np.float32).reshape(-1, 2)
        x, y, w, h = cv2.boundingRect(pts)
        pad_x = max(12, int(round(w * 0.08)))
        pad_y = max(12, int(round(h * 0.08)))
        img_h, img_w = image_shape[:2]
        x1 = max(0, int(x - pad_x))
        y1 = max(0, int(y - pad_y))
        x2 = min(int(img_w - 1), int(x + w + pad_x))
        y2 = min(int(img_h - 1), int(y + h + pad_y))
        return x1, y1, x2, y2

    @staticmethod
    def _boundary_mask(image_shape: tuple[int, int], rect: tuple[int, int, int, int]) -> np.ndarray:
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        x1, y1, x2, y2 = rect
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
        return mask

    @staticmethod
    def _draw_boundary(frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 4, cv2.LINE_AA)

    def _annotate_camera_axis_pose(
        self,
        frame: np.ndarray,
        corners: Optional[np.ndarray],
        accepted: bool,
        note: str,
    ) -> tuple[np.ndarray, Optional[tuple[int, int, int, int]]]:
        annotated = frame.copy()
        rect: Optional[tuple[int, int, int, int]] = None
        if accepted and corners is not None:
            cv2.drawChessboardCorners(annotated, (self.inner_cols, self.inner_rows), corners, True)
            rect = self._boundary_rect_from_corners(corners, frame.shape[:2])
            self._draw_boundary(annotated, rect)
        annotated = self._annotate_detection_result(annotated, note, accepted)
        return annotated, rect

    def _build_calibration_stripe_config(self) -> StripeExtractionConfig:
        return StripeExtractionConfig(
            threshold_scale=0.82,
            intensity_percentile=96.0,
            min_component_area=56,
            dual_red_diff_min=12.0,
            dual_ratio_min=0.05,
            seed_dilate_px=5,
        )

    def _compute_calibration_intensity_diff(
        self,
        *,
        frame_on: np.ndarray,
        frame_off: np.ndarray,
        rect: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        roi_mask = self._boundary_mask(frame_on.shape[:2], rect)
        diff_debug = _compute_intensity_difference_roi(
            image_bgr=frame_on,
            roi_mask=roi_mask,
            config=self._build_calibration_stripe_config(),
            reference_bgr=frame_off,
        )
        diff_gray = diff_debug["difference_gray"]
        diff_roi = diff_debug["difference_roi"]
        diff_float = diff_debug["difference_float"]
        threshold = float(diff_debug["threshold"])
        overlay = cv2.cvtColor(diff_gray, cv2.COLOR_GRAY2BGR)
        self._draw_boundary(overlay, rect)
        contours, _ = cv2.findContours(diff_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
        cv2.putText(
            overlay,
            f"Intensity diff ROI | thr={threshold:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return diff_gray, diff_roi, diff_float, threshold, overlay

    def _fit_straight_laser_centerline(
        self,
        *,
        frame_on: np.ndarray,
        frame_off: np.ndarray,
        rect: tuple[int, int, int, int],
    ) -> tuple[Optional[list[tuple[float, float]]], np.ndarray, np.ndarray]:
        diff_gray, diff_roi, diff_float, _, diff_overlay = self._compute_calibration_intensity_diff(
            frame_on=frame_on,
            frame_off=frame_off,
            rect=rect,
        )
        selected_mask, line_model = self._select_best_component(diff_roi, min_area=32)
        if selected_mask is None or line_model is None:
            fail_overlay = frame_on.copy()
            self._draw_boundary(fail_overlay, rect)
            cv2.putText(
                fail_overlay,
                "INVALID laser line",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (40, 40, 220),
                2,
                cv2.LINE_AA,
            )
            return None, diff_overlay, fail_overlay

        ys, xs = np.where(selected_mask > 0)
        support = cv2.dilate(selected_mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
        points = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
        vx, vy, x0, y0 = cv2.fitLine(points.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).reshape(4)
        norm = max(1e-6, float(math.hypot(vx, vy)))
        residual = np.abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx) / norm
        keep = residual <= max(2.2, float(np.median(residual) * 2.4))
        if int(np.count_nonzero(keep)) >= 12:
            pts_keep = points[keep]
            vx, vy, x0, y0 = cv2.fitLine(pts_keep.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).reshape(4)

        x1, y1, x2, y2 = rect
        sampled: list[tuple[float, float]] = []
        if abs(float(vx)) >= abs(float(vy)) and abs(float(vx)) > 1e-6:
            for x in range(x1, x2 + 1):
                y = float(y0 + ((x - x0) * (vy / vx)))
                yi = int(round(y))
                if yi < y1 or yi > y2:
                    continue
                y_lo = max(y1, yi - 3)
                y_hi = min(y2, yi + 3)
                if np.any(support[y_lo : y_hi + 1, max(x1, x - 1) : min(x2, x + 1) + 1] > 0):
                    sampled.append((float(x), y))
        elif abs(float(vy)) > 1e-6:
            for y in range(y1, y2 + 1):
                x = float(x0 + ((y - y0) * (vx / vy)))
                xi = int(round(x))
                if xi < x1 or xi > x2:
                    continue
                x_lo = max(x1, xi - 3)
                x_hi = min(x2, xi + 3)
                if np.any(support[max(y1, y - 1) : min(y2, y + 1) + 1, x_lo : x_hi + 1] > 0):
                    sampled.append((x, float(y)))

        overlay = frame_on.copy()
        self._draw_boundary(overlay, rect)
        contours, _ = cv2.findContours(selected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)

        if sampled:
            p0 = sampled[0]
            p1 = sampled[-1]
            cv2.line(
                overlay,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
        cv2.putText(
            overlay,
            f"Straight laser line | pts={len(sampled)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if sampled else (40, 40, 220),
            2,
            cv2.LINE_AA,
        )
        return sampled if len(sampled) >= 20 else None, diff_overlay, overlay

    @staticmethod
    def _annotate_detection_result(frame: Optional[np.ndarray], note: str, accepted: bool) -> np.ndarray:
        if frame is None:
            annotated = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            annotated = frame.copy()
        cv2.putText(
            annotated,
            note,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (20, 200, 30) if accepted else (40, 40, 220),
            2,
            cv2.LINE_AA,
        )
        return annotated

    @staticmethod
    def _persist_annotated_capture(annotated_path: Path, annotated: np.ndarray) -> None:
        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError(f"Failed to write annotated image: {annotated_path}")

    def capture_camera_frame(self, frame: np.ndarray) -> CaptureResult:
        found, corners, annotated = self._detect_checkerboard(frame, (self.inner_cols, self.inner_rows))
        accepted = False
        note = "INVALID checkerboard"
        image_path: Optional[Path] = None
        annotated_path: Optional[Path] = None
        object_points = self._build_object_points(self.inner_cols, self.inner_rows, self.square_size_mm)

        with self._lock:
            if self.state != CalibrationState.CAPTURE_CAMERA:
                return CaptureResult(False, "Camera capture phase is not active.", phase="camera")
            if self.camera_images_dir is None or self.camera_annotated_dir is None:
                return CaptureResult(False, "Calibration session not initialized.", phase="camera")
            try:
                self._check_pending_write_errors()
            except Exception as exc:  # noqa: BLE001
                return CaptureResult(False, f"Background calibration write failed: {exc}", phase="camera")

            filename = f"camera_{self._camera_index:04d}.png"
            self._camera_index += 1
            image_path = self.camera_images_dir / filename
            annotated_path = self.camera_annotated_dir / f"{Path(filename).stem}_annotated.png"

            if found and corners is not None:
                accepted = True
                note = "VALID checkerboard"
                self._camera_valid.append(
                    {
                        "filename": filename,
                        "corners": corners,
                        "object_points": object_points,
                        "image_size": (int(frame.shape[1]), int(frame.shape[0])),
                    }
                )
            else:
                self._camera_invalid += 1

            if self.camera_valid_count >= self.camera_target:
                self.state = CalibrationState.RUN_CAMERA_CAL

        if found and corners is not None:
            pass
        cv2.putText(
            annotated,
            note,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (20, 200, 30) if accepted else (40, 40, 220),
            2,
            cv2.LINE_AA,
        )
        with self._lock:
            filename = image_path.name if image_path is not None else f"camera_{max(0, self._camera_index - 1):04d}.png"
            self._log_detection("camera", filename, accepted, note)
            if accepted and image_path is not None and annotated_path is not None:
                self._submit_capture_write(
                    self._persist_capture_assets,
                    image_path,
                    frame.copy(),
                    annotated_path,
                    annotated.copy(),
                )
            else:
                image_path = None
                annotated_path = None

        return CaptureResult(True, note, accepted, "camera", image_path, annotated_path)

    def run_camera_calibration(self) -> OperationResult:
        if self.state != CalibrationState.RUN_CAMERA_CAL:
            return OperationResult(False, "Camera calibration is not ready.")
        if self.camera_valid_count < self.camera_target:
            return OperationResult(False, "Not enough valid camera images.")
        try:
            self._flush_pending_writes()
        except Exception as exc:  # noqa: BLE001
            return OperationResult(False, f"Pending calibration writes failed: {exc}")

        object_points = [sample["object_points"] for sample in self._camera_valid]
        image_points = [sample["corners"] for sample in self._camera_valid]
        image_size = self._camera_valid[0]["image_size"]

        try:
            rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                object_points,
                image_points,
                image_size,
                None,
                None,
            )
        except cv2.error as exc:
            return OperationResult(False, f"Camera calibration failed: {exc}")

        per_image_errors = self._compute_per_image_errors(
            object_points,
            image_points,
            rvecs,
            tvecs,
            camera_matrix,
            dist_coeffs,
        )
        mean_error = float(np.mean(per_image_errors)) if per_image_errors else float(rms)

        self.camera_solution = {
            "cameraMatrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
            "distCoeffs": np.asarray(dist_coeffs, dtype=np.float64).reshape(-1).tolist(),
            "reprojection_error": mean_error,
            "rms_error": float(rms),
            "per_image_reprojection_error": per_image_errors,
            "rvecs": [np.asarray(vec, dtype=np.float64).reshape(-1).tolist() for vec in rvecs],
            "tvecs": [np.asarray(vec, dtype=np.float64).reshape(-1).tolist() for vec in tvecs],
        }
        self.state = CalibrationState.CAPTURE_LASER
        return OperationResult(True, f"Camera calibration complete (mean reproj {mean_error:.4f}px).")

    def capture_laser_frame(self, frame: np.ndarray) -> CaptureResult:
        found, corners, annotated = self._detect_checkerboard(frame, (self.inner_cols, self.inner_rows))
        stripe_points, stripe_mask, overlay = self._extract_laser_stripe_points_robust(frame, corners if found else None)
        accepted = bool(found and corners is not None and stripe_points is not None and len(stripe_points) > 20)
        image_path: Optional[Path] = None
        annotated_path: Optional[Path] = None

        with self._lock:
            if self.state != CalibrationState.CAPTURE_LASER:
                return CaptureResult(False, "Laser capture phase is not active.", phase="laser")
            if self.laser_images_dir is None or self.laser_annotated_dir is None:
                return CaptureResult(False, "Calibration session not initialized.", phase="laser")
            try:
                self._check_pending_write_errors()
            except Exception as exc:  # noqa: BLE001
                return CaptureResult(False, f"Background calibration write failed: {exc}", phase="laser")

            filename = f"laser_{self._laser_index:04d}.png"
            self._laser_index += 1
            image_path = self.laser_images_dir / filename
            annotated_path = self.laser_annotated_dir / f"{Path(filename).stem}_annotated.png"

            if accepted:
                self._laser_valid.append(
                    {
                        "filename": filename,
                        "corners": corners,
                        "stripe_pixels": stripe_points,
                    }
                )
                note = f"VALID checkerboard + stripe ({len(stripe_points)} points)"
            else:
                self._laser_invalid += 1
                if not found or corners is None:
                    note = "INVALID checkerboard"
                elif stripe_points is None or len(stripe_points) <= 20:
                    note = "INVALID laser stripe"
                else:
                    note = "INVALID"

            if self.laser_valid_count >= self.laser_target:
                self.state = CalibrationState.RUN_LASER_CAL

        if stripe_points:
            for x, y in stripe_points[:: max(1, len(stripe_points) // 150)]:
                cv2.circle(annotated, (int(x), int(y)), 1, (0, 255, 255), -1)
        cv2.putText(
            annotated,
            note,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (20, 200, 30) if accepted else (40, 40, 220),
            2,
            cv2.LINE_AA,
        )
        with self._lock:
            filename = image_path.name if image_path is not None else f"laser_{max(0, self._laser_index - 1):04d}.png"
            self._log_detection("laser", filename, accepted, note)
            if accepted and image_path is not None and annotated_path is not None:
                self._submit_capture_write(
                    self._persist_laser_capture_assets,
                    image_path,
                    frame.copy(),
                    annotated_path,
                    annotated.copy(),
                    Path(filename).stem,
                    stripe_mask.copy() if stripe_mask is not None else None,
                    overlay.copy() if overlay is not None else None,
                )
            else:
                image_path = None
                annotated_path = None

        return CaptureResult(True, note, accepted, "laser", image_path, annotated_path)

    def run_laser_calibration(self) -> OperationResult:
        if self.state != CalibrationState.RUN_LASER_CAL:
            return OperationResult(False, "Laser calibration is not ready.")
        if self.camera_solution is None:
            return OperationResult(False, "Run camera calibration first.")
        if self.laser_valid_count < self.laser_target:
            return OperationResult(False, "Not enough valid laser images.")
        try:
            self._flush_pending_writes()
        except Exception as exc:  # noqa: BLE001
            return OperationResult(False, f"Pending calibration writes failed: {exc}")

        camera_matrix = np.asarray(self.camera_solution["cameraMatrix"], dtype=np.float64)
        dist_coeffs = np.asarray(self.camera_solution["distCoeffs"], dtype=np.float64).reshape(-1, 1)
        object_points = self._build_object_points(self.inner_cols, self.inner_rows, self.square_size_mm)

        all_points: list[np.ndarray] = []
        for sample in self._laser_valid:
            corners = np.asarray(sample["corners"], dtype=np.float32)
            ok, rvec, tvec = cv2.solvePnP(object_points, corners, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            normal, d_value = self._board_plane_from_pose(rvec, tvec)
            stripe_points = np.asarray(sample["stripe_pixels"], dtype=np.float32).reshape(-1, 1, 2)
            undist = cv2.undistortPoints(stripe_points, camera_matrix, dist_coeffs).reshape(-1, 2)
            for px in undist:
                ray = np.array([float(px[0]), float(px[1]), 1.0], dtype=np.float64)
                denom = float(np.dot(normal, ray))
                if abs(denom) < 1e-9:
                    continue
                t_param = -d_value / denom
                if t_param <= 0:
                    continue
                all_points.append(ray * t_param)

        if len(all_points) < 200:
            return OperationResult(False, "Laser plane fit failed: not enough 3D points from stripe intersections.")

        points = np.vstack(all_points)
        plane_normal, plane_d, residual_rms, inliers = self._fit_plane_robust(points)
        self.laser_solution = {
            "plane_A_B_C_D": [float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2]), float(plane_d)],
            "residual_rms": float(residual_rms),
            "points_used": int(points.shape[0]),
            "points_inliers": int(inliers),
            "laser_mode": self.laser_mode,
        }
        self.state = CalibrationState.CAPTURE_AXIS
        return OperationResult(True, f"Laser plane calibration complete (RMS {residual_rms:.5f}).")

    def capture_axis_frame(self, frame: np.ndarray) -> CaptureResult:
        found, corners, annotated = self._detect_checkerboard(frame, (self.inner_cols, self.inner_rows))
        accepted = bool(found and corners is not None)
        note = "VALID checkerboard" if accepted else "INVALID checkerboard"
        image_path: Optional[Path] = None
        annotated_path: Optional[Path] = None
        with self._lock:
            if self.state != CalibrationState.CAPTURE_AXIS:
                return CaptureResult(False, "Axis capture phase is not active.", phase="axis")
            if self.axis_images_dir is None or self.axis_annotated_dir is None:
                return CaptureResult(False, "Calibration session not initialized.", phase="axis")
            try:
                self._check_pending_write_errors()
            except Exception as exc:  # noqa: BLE001
                return CaptureResult(False, f"Background calibration write failed: {exc}", phase="axis")

            filename = f"axis_{self._axis_index:04d}.png"
            self._axis_index += 1
            image_path = self.axis_images_dir / filename
            annotated_path = self.axis_annotated_dir / f"{Path(filename).stem}_annotated.png"
            if accepted:
                self._axis_valid.append({"filename": filename, "corners": corners})
            else:
                self._axis_invalid += 1

            if self.axis_valid_count >= self.axis_target:
                self.state = CalibrationState.RUN_AXIS_CAL

        cv2.putText(
            annotated,
            note,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (20, 200, 30) if accepted else (40, 40, 220),
            2,
            cv2.LINE_AA,
        )
        with self._lock:
            filename = image_path.name if image_path is not None else f"axis_{max(0, self._axis_index - 1):04d}.png"
            self._log_detection("axis", filename, accepted, note)
            if accepted and image_path is not None and annotated_path is not None:
                self._submit_capture_write(
                    self._persist_capture_assets,
                    image_path,
                    frame.copy(),
                    annotated_path,
                    annotated.copy(),
                )
            else:
                image_path = None
                annotated_path = None

        return CaptureResult(True, note, accepted, "axis", image_path, annotated_path)

    def run_axis_calibration(self) -> OperationResult:
        if self.state != CalibrationState.RUN_AXIS_CAL:
            return OperationResult(False, "Axis calibration is not ready.")
        if self.camera_solution is None:
            return OperationResult(False, "Run camera calibration first.")
        if self.axis_valid_count < max(8, self.axis_target):
            return OperationResult(False, "Need at least 8 valid axis images.")
        try:
            self._flush_pending_writes()
        except Exception as exc:  # noqa: BLE001
            return OperationResult(False, f"Pending calibration writes failed: {exc}")

        camera_matrix = np.asarray(self.camera_solution["cameraMatrix"], dtype=np.float64)
        dist_coeffs = np.asarray(self.camera_solution["distCoeffs"], dtype=np.float64).reshape(-1, 1)
        object_points = self._build_object_points(self.inner_cols, self.inner_rows, self.square_size_mm)

        origins: list[np.ndarray] = []
        for sample in self._axis_valid:
            corners = np.asarray(sample["corners"], dtype=np.float32)
            ok, rvec, tvec = cv2.solvePnP(object_points, corners, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                origins.append(np.asarray(tvec, dtype=np.float64).reshape(3))

        if len(origins) < 8:
            return OperationResult(False, "Axis calibration failed: insufficient valid board poses.")

        points = np.vstack(origins)
        plane_center = points.mean(axis=0)
        centered = points - plane_center
        _, singular_vals, vh = np.linalg.svd(centered, full_matrices=False)
        axis_direction = vh[-1]
        axis_direction = axis_direction / max(np.linalg.norm(axis_direction), 1e-12)
        plane_residual = np.abs(centered @ axis_direction)
        plane_rms = float(np.sqrt(np.mean(plane_residual**2)))

        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(helper, axis_direction))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        basis_u = np.cross(axis_direction, helper)
        basis_u = basis_u / max(np.linalg.norm(basis_u), 1e-12)
        basis_v = np.cross(axis_direction, basis_u)
        basis_v = basis_v / max(np.linalg.norm(basis_v), 1e-12)

        plane_xy = np.array(
            [[float(np.dot(p - plane_center, basis_u)), float(np.dot(p - plane_center, basis_v))] for p in points],
            dtype=np.float64,
        )
        cx, cy, radius, circle_rms = self._fit_circle_2d(plane_xy)
        if not math.isfinite(radius) or radius <= 0:
            return OperationResult(False, "Axis calibration failed: circle fit is unstable.")

        if len(singular_vals) >= 2 and float(singular_vals[1]) < 1e-5:
            return OperationResult(False, "Axis calibration failed: captures are nearly collinear. Rotate turntable more between shots.")

        axis_point = plane_center + (basis_u * cx) + (basis_v * cy)
        self.axis_solution = {
            "available": True,
            "axis_point": axis_point.tolist(),
            "axis_direction": axis_direction.tolist(),
            "method": "origin_circle_fit_manual_rotation",
            "residuals": {"plane_rms": plane_rms, "circle_rms": float(circle_rms)},
            "N_images_used": int(len(points)),
        }
        self.state = CalibrationState.READY_TO_SAVE
        return OperationResult(True, f"Axis calibration complete (plane RMS {plane_rms:.6f}, circle RMS {circle_rms:.6f}).")

    def save_bundle(self, display_name: str, delete_images_after_save: bool = True) -> SaveResult:
        if self.state not in {CalibrationState.READY_TO_SAVE, CalibrationState.SAVED}:
            return SaveResult(False, "Calibration is not ready to save yet.")
        if self.working_root is None:
            return SaveResult(False, "Calibration session folder missing.")
        if self.camera_solution is None or self.laser_solution is None or self.axis_solution is None:
            return SaveResult(False, "Full calibration (camera + laser + axis) is required before save.")
        try:
            self._flush_pending_writes()
        except Exception as exc:  # noqa: BLE001
            return SaveResult(False, f"Pending calibration writes failed: {exc}")

        target_dir = self.working_root
        target_dir.mkdir(parents=True, exist_ok=True)

        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        camera_matrix = np.asarray(self.camera_solution["cameraMatrix"], dtype=np.float64)
        dist_coeffs = np.asarray(self.camera_solution["distCoeffs"], dtype=np.float64).reshape(-1)
        laser_plane = np.asarray(self.laser_solution["plane_A_B_C_D"], dtype=np.float64).reshape(4)
        norm = np.linalg.norm(laser_plane[:3])
        if norm > 0:
            laser_plane = laser_plane / norm

        payload = {
            "type": "full",
            "workflow": "shared_paired_capture",
            "calibration_session_id": self.session_id,
            "display_name": display_name.strip() or self.session_name,
            "calibration_session_name": self.session_name,
            "created_at": created_at,
            "camera_identity_hash": self.camera_identity_hash,
            "camera_source_id_hash": self.camera_identity_hash,
            "resolution": (self.camera_identity.get("resolution") or {}),
            "pattern": {"inner_corners": {"cols": self.inner_cols, "rows": self.inner_rows}, "square_size_mm": self.square_size_mm},
            "algorithm_version": self.algorithm_version,
            "spectrum_dial": self.spectrum_dial,
            "spectrum_dial_path": str(self.spectrum_dial_path.name) if self.spectrum_dial_path else "Spectrum_dial",
            "raw_images_path": "raw_images",
            "image_list": {
                "camera": [sample["filename"] for sample in self._camera_valid],
                "laser": [sample["filename"] for sample in self._laser_valid],
                "axis": [sample["filename"] for sample in self._axis_valid],
                "shared_pairs": list(self.shared_pairs),
            },
            "camera": {
                "cameraMatrix": self.camera_solution["cameraMatrix"],
                "distCoeffs": self.camera_solution["distCoeffs"],
                "reprojection_error": self.camera_solution["reprojection_error"],
            },
            "camera_intrinsics": {
                "camera_matrix": self.camera_solution["cameraMatrix"],
                "dist_coeffs": self.camera_solution["distCoeffs"],
                "camera_identity_hash": self.camera_identity_hash,
                "camera_preset": self.camera_preset,
                "camera_lock_state": self.camera_lock_state,
                "resolution": (self.camera_identity.get("resolution") or {}),
            },
            "laser": {
                "plane_A_B_C_D": laser_plane.tolist(),
                "residual_rms": self.laser_solution["residual_rms"],
                "points_inliers": self.laser_solution.get("points_inliers"),
                "points_used": self.laser_solution.get("points_used"),
                "laser_mode": self.laser_solution["laser_mode"],
            },
            "laser_plane": {
                "status": "fitted",
                "plane_A_B_C_D": laser_plane.tolist(),
                "residual_rms": self.laser_solution["residual_rms"],
                "laser_mode": self.laser_solution["laser_mode"],
            },
            "axis": self.axis_solution,
            "capture_counts": {
                "camera_valid_N": self.camera_valid_count,
                "laser_valid_N": self.laser_valid_count,
                "axis_valid_N": self.axis_valid_count,
            },
            "delete_images_after_save": False,
            "camera_identity": self.camera_identity,
            "camera_preset": self.camera_preset,
            "camera_lock_state": self.camera_lock_state,
            "focus_reference_image": self.focus_reference_image_path.name if self.focus_reference_image_path is not None else None,
        }
        if isinstance(self.camera_lock_state, dict):
            device = self.camera_lock_state.get("device")
            if isinstance(device, dict):
                payload["capture_device"] = device

        json_path = target_dir / "calibration.json"
        npz_path = target_dir / "calibration.npz"
        summary_path = target_dir / "summary.txt"
        json_tmp = target_dir / "calibration__tmp.json"
        npz_tmp = target_dir / "calibration__tmp.npz"
        summary_tmp = target_dir / "summary__tmp.txt"
        with json_tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        np.savez(
            npz_tmp,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            laser_plane=laser_plane,
            axis_point=np.asarray(self.axis_solution["axis_point"], dtype=np.float64),
            axis_direction=np.asarray(self.axis_solution["axis_direction"], dtype=np.float64),
            payload_json=np.array([json.dumps(payload)]),
        )
        summary_tmp.write_text(self.build_validation_report(), encoding="utf-8")
        json_tmp.replace(json_path)
        npz_tmp.replace(npz_path)
        summary_tmp.replace(summary_path)

        self.bundle_payload = payload
        self.state = CalibrationState.SAVED
        return SaveResult(True, "Calibration bundle saved.", target_dir, json_path, npz_path)

    def recompute_from_raw_images(
        self,
        *,
        session_dir: Path,
        display_name: str,
        inner_cols: int,
        inner_rows: int,
        square_size_mm: float,
        laser_mode: str,
        required_pose_count: int = 0,
        progress_cb: Optional[Any] = None,
        message_cb: Optional[Any] = None,
        cancel_token: Optional[Any] = None,
    ) -> SaveResult:
        def _cancelled() -> bool:
            return bool(cancel_token is not None and getattr(cancel_token, "is_cancelled", False))

        def _fail(message: str) -> SaveResult:
            if self.output_tmp_root is not None and self.output_tmp_root.exists():
                shutil.rmtree(self.output_tmp_root, ignore_errors=True)
            return SaveResult(False, message)

        self._reset_runtime()
        self.reload_spectrum_dial()
        self.working_root = session_dir
        self.session_name = session_dir.name
        self.session_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        self.inner_cols = int(inner_cols)
        self.inner_rows = int(inner_rows)
        self.square_size_mm = float(square_size_mm)
        self.laser_mode = str(laser_mode)

        raw_root = session_dir / "raw_images"
        camera_dir = raw_root / "camera"
        laser_dir = raw_root / "laser"
        axis_dir = raw_root / "axis"
        if not raw_root.exists():
            return _fail(f"raw_images folder not found: {raw_root}")

        self.raw_images_root = raw_root
        self.output_root = session_dir / "output"
        self.output_tmp_root = session_dir / "output__tmp"
        if self.output_tmp_root.exists():
            shutil.rmtree(self.output_tmp_root, ignore_errors=True)
        self.output_tmp_root.mkdir(parents=True, exist_ok=True)
        self.annotated_root = self.output_tmp_root / "Camera_And_Axis_output_images"
        self.camera_axis_output_dir = self.annotated_root
        self.camera_annotated_dir = self.annotated_root
        self.axis_annotated_dir = self.annotated_root
        self.laser_debug_dir = self.output_tmp_root / "Laser_calbration_output_images"
        self.laser_intensity_diff_dir = self.laser_debug_dir / "intensity_diff"
        self.laser_line_output_dir = self.laser_debug_dir / "laser_line_output"
        self.laser_annotated_dir = self.laser_line_output_dir
        self.laser_line_stripped_dir = None
        self.laser_line_only_dir = self.laser_intensity_diff_dir
        self.laser_mask_dir = None
        self.laser_overlay_dir = self.laser_line_output_dir
        self.annotated_root.mkdir(parents=True, exist_ok=True)
        self.laser_intensity_diff_dir.mkdir(parents=True, exist_ok=True)
        self.laser_line_output_dir.mkdir(parents=True, exist_ok=True)

        existing_json = session_dir / "calibration.json"
        if existing_json.exists():
            try:
                payload = json.loads(existing_json.read_text(encoding="utf-8"))
                self.camera_identity = payload.get("camera_identity") or {}
                self.camera_identity_hash = str(payload.get("camera_identity_hash") or "")
                self.camera_lock_state = payload.get("camera_lock_state")
                self.camera_preset = payload.get("camera_preset")
            except Exception:
                pass

        def _list_images(path: Path) -> list[Path]:
            if not path.exists():
                return []
            files = (
                list(path.rglob("*.png"))
                + list(path.rglob("*.jpg"))
                + list(path.rglob("*.jpeg"))
                + list(path.rglob("*.PNG"))
                + list(path.rglob("*.JPG"))
                + list(path.rglob("*.JPEG"))
            )
            return sorted({f.resolve() for f in files})

        def _resolve_axis_dir(root: Path, primary: Path) -> Path:
            if primary.exists() and any(primary.iterdir()):
                return primary
            aliases = (
                "axis",
                "axis_calibration",
                "axis_calib",
                "turntable_axis",
                "axis_images",
            )
            for name in aliases:
                candidate = root / name
                if candidate.exists() and any(candidate.iterdir()):
                    return candidate
            return primary

        camera_files = _list_images(camera_dir)
        laser_files = _list_images(laser_dir)
        axis_dir = _resolve_axis_dir(raw_root, axis_dir)
        axis_files = _list_images(axis_dir)

        pose_target = max(3, int(required_pose_count or 0))
        self.camera_target = pose_target
        self.laser_target = pose_target
        self.axis_target = max(8, pose_target)

        if message_cb:
            message_cb(
                "Recomputing camera calibration from raw images... "
                f"(camera={len(camera_files)}, laser={len(laser_files)}, axis={len(axis_files)})"
            )
        object_points = self._build_object_points(self.inner_cols, self.inner_rows, self.square_size_mm)
        for idx, path in enumerate(camera_files, start=1):
            if _cancelled():
                return _fail("Recompute cancelled.")
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                self._camera_invalid += 1
                continue
            found, corners, _ = self._detect_checkerboard(frame, (self.inner_cols, self.inner_rows))
            if found and corners is not None:
                self._camera_valid.append(
                    {
                        "filename": path.name,
                        "corners": corners,
                        "object_points": object_points,
                        "image_size": (int(frame.shape[1]), int(frame.shape[0])),
                    }
                )
            else:
                self._camera_invalid += 1
            if progress_cb:
                progress_cb({"idx": int(idx), "total": int(max(1, len(camera_files))), "stage": "camera"})

        if self.camera_valid_count < self.camera_target:
            return _fail(
                f"Not enough valid camera images to recompute calibration. "
                f"valid={self.camera_valid_count}, required={self.camera_target}"
            )
        self.state = CalibrationState.RUN_CAMERA_CAL
        cam_result = self.run_camera_calibration()
        if not cam_result.success:
            return _fail(cam_result.message)

        if message_cb:
            message_cb("Recomputing laser plane from raw images...")
        ref_cfg = self.spectrum_dial.get("reference_line", {}) if isinstance(self.spectrum_dial, dict) else {}
        cpu = os.cpu_count() or 4
        default_workers = 2 if cpu >= 4 else 1
        cfg_workers = default_workers
        cfg_cap = 2
        if isinstance(ref_cfg, dict):
            try:
                cfg_workers = int(ref_cfg.get("laser_recompute_workers", default_workers))
            except Exception:  # noqa: BLE001
                cfg_workers = default_workers
            try:
                cfg_cap = int(ref_cfg.get("laser_recompute_workers_cap", 2))
            except Exception:  # noqa: BLE001
                cfg_cap = 2
        cfg_cap = max(1, min(cfg_cap, 2))
        worker_count = cfg_workers if cfg_workers > 0 else default_workers
        worker_count = max(1, min(worker_count, cfg_cap, max(1, len(laser_files))))
        if message_cb:
            message_cb(
                f"Laser extraction threading (limited): workers={worker_count}, "
                f"cap={cfg_cap}, images={len(laser_files)}"
            )

        def _laser_extract_worker(path: Path) -> dict[str, Any]:
            result: dict[str, Any] = {"path": path, "accepted": False, "corners": None, "stripe_points": None}
            frame_on = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame_on is None:
                result["reason"] = "unreadable"
                return result
            off_name = path.name.replace("_on.", "_off.") if "_on." in path.name else ""
            off_path = camera_dir / off_name if off_name else None
            frame_off = cv2.imread(str(off_path), cv2.IMREAD_COLOR) if off_path is not None and off_path.exists() else None
            if frame_off is None:
                result["reason"] = "missing_off_pair"
                return result
            found, corners, _ = self._detect_checkerboard(frame_off, (self.inner_cols, self.inner_rows))
            if not found or corners is None:
                result["reason"] = "invalid_checkerboard"
                return result
            rect = self._boundary_rect_from_corners(corners, frame_off.shape[:2])
            stripe_points, diff_overlay, overlay = self._fit_straight_laser_centerline(
                frame_on=frame_on,
                frame_off=frame_off,
                rect=rect,
            )
            accepted = bool(stripe_points is not None and len(stripe_points) > 20)
            result["accepted"] = accepted
            if self.laser_intensity_diff_dir is not None:
                self._persist_annotated_capture(self.laser_intensity_diff_dir / path.name, diff_overlay)
            self._persist_annotated_capture(self.laser_annotated_dir / path.name, self._annotate_detection_result(overlay, "VALID straight line" if accepted else "INVALID laser line", accepted))
            if accepted:
                result["corners"] = corners
                result["stripe_points"] = stripe_points
            return result

        done = 0
        total_laser = int(max(1, len(laser_files)))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            path_iter = iter(laser_files)
            in_flight: dict[Any, Path] = {}

            def _submit_one() -> bool:
                try:
                    path = next(path_iter)
                except StopIteration:
                    return False
                in_flight[pool.submit(_laser_extract_worker, path)] = path
                return True

            for _ in range(worker_count):
                if not _submit_one():
                    break

            while in_flight:
                if _cancelled():
                    return _fail("Recompute cancelled.")
                done_set, _ = wait(set(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done_set:
                    path = in_flight.pop(fut)
                    accepted = False
                    corners = None
                    stripe_points = None
                    try:
                        data = fut.result()
                        accepted = bool(data.get("accepted", False))
                        corners = data.get("corners")
                        stripe_points = data.get("stripe_points")
                    except Exception:
                        accepted = False

                    if accepted and corners is not None and stripe_points is not None:
                        self._laser_valid.append(
                            {
                                "filename": path.name,
                                "corners": corners,
                                "stripe_pixels": stripe_points,
                            }
                        )
                    else:
                        self._laser_invalid += 1
                        self._remove_laser_debug_images(Path(path.name).stem, self.laser_debug_dir)

                    done += 1
                    if progress_cb:
                        progress_cb({"idx": int(done), "total": total_laser, "stage": "laser"})
                    _submit_one()

        if self.laser_valid_count < self.laser_target:
            return _fail(
                f"Not enough valid laser images to recompute laser plane. "
                f"valid={self.laser_valid_count}, required={self.laser_target}"
            )
        self.state = CalibrationState.RUN_LASER_CAL
        laser_result = self.run_laser_calibration()
        if not laser_result.success:
            return _fail(laser_result.message)

        if message_cb:
            message_cb("Recomputing axis calibration from raw images...")
        for idx, path in enumerate(axis_files, start=1):
            if _cancelled():
                return _fail("Recompute cancelled.")
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                self._axis_invalid += 1
                continue
            found, corners, _ = self._detect_checkerboard(frame, (self.inner_cols, self.inner_rows))
            if found and corners is not None:
                self._axis_valid.append(
                    {
                        "filename": path.name,
                        "corners": corners,
                    }
                )
            else:
                self._axis_invalid += 1
            if progress_cb:
                progress_cb({"idx": int(idx), "total": int(max(1, len(axis_files))), "stage": "axis"})

        if self.axis_valid_count < self.axis_target:
            return _fail(
                f"Not enough valid axis images to recompute axis calibration. "
                f"valid={self.axis_valid_count}, required={self.axis_target}, axis_dir={axis_dir}"
            )
        self.state = CalibrationState.RUN_AXIS_CAL
        axis_result = self.run_axis_calibration()
        if not axis_result.success:
            return _fail(axis_result.message)

        # Save bundle + replace output folder atomically.
        result = self.save_bundle(display_name, delete_images_after_save=False)
        if not result.success:
            return _fail(result.message)

        final_output = session_dir / "output"
        if final_output.exists():
            shutil.rmtree(final_output, ignore_errors=True)
        try:
            self.output_tmp_root.rename(final_output)
        except Exception:
            shutil.rmtree(final_output, ignore_errors=True)
            shutil.move(str(self.output_tmp_root), str(final_output))

        return result

    def build_validation_report(self) -> str:
        lines = [
            f"State: {self.state}",
            f"Camera valid/invalid: {self.camera_valid_count}/{self.camera_invalid_count}",
            f"Laser valid/invalid: {self.laser_valid_count}/{self.laser_invalid_count}",
            f"Axis valid/invalid: {self.axis_valid_count}/{self.axis_invalid_count}",
        ]
        if self.camera_solution is not None:
            lines.append(f"Camera reprojection error: {float(self.camera_solution.get('reprojection_error', 0.0)):.6f} px")
        if self.laser_solution is not None:
            lines.append(f"Laser plane residual RMS: {float(self.laser_solution.get('residual_rms', 0.0)):.6f}")
        if self.axis_solution is not None:
            residuals = self.axis_solution.get("residuals", {})
            lines.append(
                f"Axis residuals: plane={float(residuals.get('plane_rms', 0.0)):.6f}, circle={float(residuals.get('circle_rms', 0.0)):.6f}"
            )
        return "\n".join(lines)

    def _detect_checkerboard(
        self,
        frame: np.ndarray,
        pattern_size: tuple[int, int],
    ) -> tuple[bool, Optional[np.ndarray], np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        found = False
        corners = None

        classic_fast_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        found, corners = cv2.findChessboardCorners(gray, pattern_size, classic_fast_flags)
        if not found or corners is None:
            classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, pattern_size, classic_flags)
        if found and corners is not None:
            cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        elif hasattr(cv2, "findChessboardCornersSB"):
            sb_flags = cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCornersSB(gray, pattern_size, sb_flags)
        annotated = frame.copy()
        if found and corners is not None:
            cv2.drawChessboardCorners(annotated, pattern_size, corners, True)
            return True, corners.astype(np.float32), annotated
        return False, None, annotated

    def _extract_laser_stripe_points_robust(
        self,
        frame: np.ndarray,
        corners: Optional[np.ndarray],
        reference_bgr: Optional[np.ndarray] = None,
    ) -> tuple[Optional[list[tuple[float, float]]], Optional[np.ndarray], Optional[np.ndarray]]:
        if corners is None:
            return None, None, None
        work_frame = frame
        if reference_bgr is not None and reference_bgr.shape == frame.shape:
            work_frame = cv2.subtract(frame, reference_bgr)
        roi_mask, roi_polygon = build_pattern_roi_mask(
            work_frame.shape[:2],
            corners,
            self.inner_cols,
            self.inner_rows,
            expand_ratio=0.08,
        )
        points_uv, mask, metrics = extract_horus_calibration_centerline(
            work_frame,
            roi_mask,
            spectrum=self.spectrum_dial,
            reference_bgr=reference_bgr,
            chessboard_corners=corners,
            inner_cols=self.inner_cols,
            inner_rows=self.inner_rows,
        )
        if points_uv.shape[0] < 20 or not bool(metrics.get("success", False)):
            # Fallback to built-in defaults if user settings are too strict.
            points_uv, mask, metrics = extract_horus_calibration_centerline(
                work_frame,
                roi_mask,
                spectrum={},
                reference_bgr=reference_bgr,
                chessboard_corners=corners,
                inner_cols=self.inner_cols,
                inner_rows=self.inner_rows,
            )

        if points_uv.shape[0] < 20:
            return None, mask, None

        ref_cfg = self.spectrum_dial.get("reference_line", {}) if isinstance(self.spectrum_dial, dict) else {}
        line_width_px = 3.0
        if isinstance(ref_cfg, dict):
            try:
                line_width_px = float(ref_cfg.get("calibration_locus_width_px", 3.0))
            except Exception:  # noqa: BLE001
                line_width_px = 3.0

        biased_mask, biased_model = self._build_biased_locus_mask(
            points_uv=points_uv,
            roi_mask=roi_mask,
            image_shape=work_frame.shape[:2],
            line_width_px=line_width_px,
        )
        if biased_mask is not None and np.count_nonzero(biased_mask) > 20:
            ys, xs = np.where(biased_mask > 0)
            points_uv = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
            mask = biased_mask
        else:
            biased_model = None

        points = [(float(p[0]), float(p[1])) for p in points_uv]

        hull = cv2.convexHull(corners.astype(np.int32).reshape(-1, 2))
        overlay = frame.copy()
        cv2.polylines(overlay, [roi_polygon.reshape(-1, 1, 2)], True, (0, 200, 255), 2)
        cv2.polylines(overlay, [hull.reshape(-1, 1, 2)], True, (255, 180, 20), 1)

        line_model = biased_model if biased_model is not None else metrics.get("line_model")
        if isinstance(line_model, np.ndarray) and line_model.size == 4:
            vx, vy, x0, y0 = [float(v) for v in line_model.reshape(4)]
            if abs(vy) > 1e-6:
                x_top = int(round(x0 + (0.0 - y0) * (vx / vy)))
                y_top = 0
                y_bot = frame.shape[0] - 1
                x_bot = int(round(x0 + (float(y_bot) - y0) * (vx / vy)))
                cv2.line(overlay, (x_top, y_top), (x_bot, y_bot), (0, 140, 255), 1, cv2.LINE_AA)
            else:
                x_line = int(round(x0))
                cv2.line(overlay, (x_line, 0), (x_line, frame.shape[0] - 1), (0, 140, 255), 1, cv2.LINE_AA)

        for x, y in points[:: max(1, len(points) // 220)]:
            cv2.circle(overlay, (int(round(x)), int(round(y))), 1, (0, 255, 0), -1)
        cv2.putText(
            overlay,
            (
                f"pts={int(metrics.get('points_count', 0))} "
                f"cov={float(metrics.get('row_coverage', 0.0)):.2f} "
                f"bias={line_width_px:.1f}px "
                f"{str(metrics.get('detector', 'ref'))}"
            ),
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (50, 220, 50),
            2,
            cv2.LINE_AA,
        )
        return points, mask, overlay

    @staticmethod
    def _build_biased_locus_mask(
        *,
        points_uv: np.ndarray,
        roi_mask: np.ndarray,
        image_shape: tuple[int, int],
        line_width_px: float,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if points_uv is None or points_uv.shape[0] < 8:
            return None, None
        try:
            model = cv2.fitLine(points_uv.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).reshape(4).astype(np.float32)
        except Exception:  # noqa: BLE001
            return None, None

        hgt, wdt = image_shape[:2]
        vx, vy, x0, y0 = [float(v) for v in model.reshape(4)]
        yy, xx = np.indices((hgt, wdt), dtype=np.float32)
        denom = max(1e-6, float(math.hypot(vx, vy)))
        dist = np.abs((xx - x0) * vy - (yy - y0) * vx) / denom
        half_width = max(0.8, float(line_width_px) * 0.5)
        mask = (dist <= half_width).astype(np.uint8) * 255
        if roi_mask is not None:
            roi_u8 = roi_mask.astype(np.uint8)
            if roi_u8.max() <= 1:
                roi_u8 = (roi_u8 > 0).astype(np.uint8) * 255
            mask = cv2.bitwise_and(mask, roi_u8)
        if np.count_nonzero(mask) < 8:
            return None, None
        return mask, model

    @staticmethod
    def _estimate_checkerboard_roi_polygon(corners: np.ndarray) -> np.ndarray:
        flat = corners.astype(np.float32).reshape(-1, 2)
        if flat.shape[0] < 4:
            return cv2.convexHull(flat.astype(np.int32)).reshape(-1, 2)
        # Infer grid shape from the strongest row/column jumps when possible.
        # Fallback assumes row-major order with >= 2 corners in each axis.
        count = flat.shape[0]
        best_rows = 1
        best_cols = count
        for rows in range(2, count + 1):
            if count % rows != 0:
                continue
            cols = count // rows
            if cols < 2:
                continue
            best_rows, best_cols = rows, cols
            break
        grid = flat.reshape(best_rows, best_cols, 2)

        def _vx(row: int, col: int) -> np.ndarray:
            if best_cols > 1:
                if col < best_cols - 1:
                    return grid[row, col + 1] - grid[row, col]
                return grid[row, col] - grid[row, col - 1]
            return np.array([1.0, 0.0], dtype=np.float32)

        def _vy(row: int, col: int) -> np.ndarray:
            if best_rows > 1:
                if row < best_rows - 1:
                    return grid[row + 1, col] - grid[row, col]
                return grid[row, col] - grid[row - 1, col]
            return np.array([0.0, 1.0], dtype=np.float32)

        tl = grid[0, 0] - _vx(0, 0) - _vy(0, 0)
        tr = grid[0, best_cols - 1] + _vx(0, best_cols - 1) - _vy(0, best_cols - 1)
        br = grid[best_rows - 1, best_cols - 1] + _vx(best_rows - 1, best_cols - 1) + _vy(best_rows - 1, best_cols - 1)
        bl = grid[best_rows - 1, 0] - _vx(best_rows - 1, 0) + _vy(best_rows - 1, 0)
        polygon = np.vstack((tl, tr, br, bl)).astype(np.float32)
        center = np.mean(polygon, axis=0)
        polygon = (center + (polygon - center) * 1.06).astype(np.int32)
        return polygon

    @staticmethod
    def _select_best_component(mask: np.ndarray, min_area: int) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return None, None
        best_label = -1
        best_score = -1.0
        best_line: Optional[np.ndarray] = None
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            ys, xs = np.where(labels == label)
            if xs.size == 0:
                continue
            points = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
            if points.shape[0] < 8:
                continue
            vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).reshape(4)
            norm = max(math.hypot(float(vx), float(vy)), 1e-6)
            residual = np.abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx) / norm
            residual_med = float(np.median(residual))
            span_y = int(ys.max() - ys.min() + 1)
            span_x = int(xs.max() - xs.min() + 1)
            dominant_span = float(max(span_x, span_y))
            thickness = float(area) / max(dominant_span, 1.0)
            if span_x >= span_y:
                continuity = float(len(np.unique(xs))) / max(1.0, float(span_x))
            else:
                continuity = float(len(np.unique(ys))) / max(1.0, float(span_y))
            score = (
                (dominant_span * 1.7)
                + (continuity * 55.0)
                - (thickness * 14.0)
                - (residual_med * 22.0)
            )
            if score > best_score:
                best_score = score
                best_label = label
                best_line = np.array([vx, vy, x0, y0], dtype=np.float32)
        if best_label < 0:
            return None, None
        selected = (labels == best_label).astype(np.uint8) * 255
        return selected, best_line

    @staticmethod
    def _filter_centerline_outliers(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(points) < 6:
            return points
        axis_x_span = abs(points[-1][0] - points[0][0])
        axis_y_span = abs(points[-1][1] - points[0][1])
        by_x = axis_x_span >= axis_y_span
        sorted_pts = sorted(points, key=lambda p: (p[0], p[1]) if by_x else (p[1], p[0]))
        filtered: list[tuple[float, float]] = [sorted_pts[0]]
        for pt in sorted_pts[1:]:
            prev = filtered[-1]
            dx = abs(pt[0] - prev[0])
            dy = abs(pt[1] - prev[1])
            if dx <= 8.0 and dy <= 8.0:
                filtered.append(pt)
                continue
            # Keep sparse continuity if jump is mostly along dominant axis.
            if by_x and dx <= 10.0:
                filtered.append(pt)
            elif (not by_x) and dy <= 10.0:
                filtered.append(pt)
        return filtered

    def _save_laser_debug_image(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        overlay: Optional[np.ndarray],
        stem: str,
        out_dir: Path,
    ) -> None:
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        if mask.max() <= 1:
            mask = (mask > 0).astype(np.uint8) * 255
        stripe_only = np.zeros_like(frame)
        stripe_only[mask > 0] = frame[mask > 0]
        removed = frame.copy()
        removed[mask > 0] = (0, 0, 0)
        out_dir.mkdir(parents=True, exist_ok=True)
        line_only_dir = self.laser_line_only_dir if self.laser_line_only_dir is not None else out_dir
        stripped_dir = self.laser_line_stripped_dir if self.laser_line_stripped_dir is not None else out_dir
        mask_dir = self.laser_mask_dir if self.laser_mask_dir is not None else out_dir
        overlay_dir = self.laser_overlay_dir if self.laser_overlay_dir is not None else out_dir
        line_only_dir.mkdir(parents=True, exist_ok=True)
        stripped_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        overlay_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(line_only_dir / f"{stem}.png"), stripe_only)
        cv2.imwrite(str(line_only_dir / f"{stem}_stripe_only.png"), stripe_only)
        cv2.imwrite(str(stripped_dir / f"{stem}.png"), removed)
        cv2.imwrite(str(stripped_dir / f"{stem}_removed_stripe.png"), removed)
        cv2.imwrite(str(mask_dir / f"{stem}_mask.png"), mask)
        if overlay is not None:
            cv2.imwrite(str(overlay_dir / f"{stem}_overlay.png"), overlay)

        # Enforce subfolder-only storage by removing any legacy root-level debug files.
        self._safe_unlink(out_dir / f"{stem}.png")
        self._safe_unlink(out_dir / f"{stem}_stripe_only.png")
        self._safe_unlink(out_dir / f"{stem}_removed_stripe.png")
        self._safe_unlink(out_dir / f"{stem}_mask.png")
        self._safe_unlink(out_dir / f"{stem}_overlay.png")

    @staticmethod
    def _remove_laser_debug_images(stem: str, out_dir: Optional[Path]) -> None:
        if out_dir is None:
            return
        FullCalibrationManager._safe_unlink(out_dir / "intensity_diff" / f"{stem}.png")
        FullCalibrationManager._safe_unlink(out_dir / "laser_line_output" / f"{stem}.png")

    def _ensure_write_pool(self) -> ThreadPoolExecutor:
        if self._capture_write_pool is None:
            self._capture_write_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibration-write")
        return self._capture_write_pool

    def _submit_capture_write(self, fn: Any, *args: Any) -> None:
        self._pending_write_futures = [future for future in self._pending_write_futures if not future.done()]
        future = self._ensure_write_pool().submit(fn, *args)
        self._pending_write_futures.append(future)

    def _check_pending_write_errors(self) -> None:
        remaining: list[Any] = []
        for future in self._pending_write_futures:
            if future.done():
                exc = future.exception()
                if exc is not None:
                    self._pending_write_futures = []
                    raise exc
            else:
                remaining.append(future)
        self._pending_write_futures = remaining

    def _flush_pending_writes(self) -> None:
        futures = list(self._pending_write_futures)
        if not futures:
            return
        wait(futures)
        self._pending_write_futures = []
        for future in futures:
            exc = future.exception()
            if exc is not None:
                raise exc

    def _shutdown_write_pool(self) -> None:
        pool = getattr(self, "_capture_write_pool", None)
        futures = list(getattr(self, "_pending_write_futures", []))
        if futures:
            wait(futures)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=False)

    @staticmethod
    def _persist_capture_assets(image_path: Path, frame: np.ndarray, annotated_path: Path, annotated: np.ndarray) -> None:
        if not cv2.imwrite(str(image_path), frame):
            raise RuntimeError(f"Failed to write calibration image: {image_path}")
        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError(f"Failed to write annotated image: {annotated_path}")

    def _persist_laser_capture_assets(
        self,
        image_path: Path,
        frame: np.ndarray,
        annotated_path: Path,
        annotated: np.ndarray,
        stem: str,
        stripe_mask: Optional[np.ndarray],
        overlay: Optional[np.ndarray],
    ) -> None:
        self._persist_capture_assets(image_path, frame, annotated_path, annotated)
        if stripe_mask is not None and self.laser_debug_dir is not None:
            self._save_laser_debug_image(frame, stripe_mask, overlay, stem, self.laser_debug_dir)

    @staticmethod
    def _safe_unlink(path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass

    @staticmethod
    def _build_object_points(cols: int, rows: int, square_size_mm: float) -> np.ndarray:
        obj = np.zeros((rows * cols, 3), np.float32)
        points = [[float(i) * square_size_mm, float(j) * square_size_mm] for j in range(rows) for i in range(cols)]
        obj[:, :2] = np.asarray(points, dtype=np.float32)
        return obj

    @staticmethod
    def _compute_per_image_errors(
        object_points: list[np.ndarray],
        image_points: list[np.ndarray],
        rvecs: list[np.ndarray],
        tvecs: list[np.ndarray],
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> list[float]:
        errors: list[float] = []
        for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
            projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
            errors.append(float(cv2.norm(img, projected, cv2.NORM_L2) / max(1, len(projected))))
        return errors

    @staticmethod
    def _board_plane_from_pose(rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, float]:
        rotation, _ = cv2.Rodrigues(rvec)
        normal = rotation @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        normal = normal / max(np.linalg.norm(normal), 1e-12)
        point = np.asarray(tvec, dtype=np.float64).reshape(3)
        d_value = -float(np.dot(normal, point))
        return normal, d_value

    @staticmethod
    def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, float, float]:
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        normal = normal / max(np.linalg.norm(normal), 1e-12)
        d_value = -float(np.dot(normal, centroid))
        residual = np.abs(points @ normal + d_value)
        rms = float(np.sqrt(np.mean(residual**2)))
        return normal, d_value, rms

    def _fit_plane_robust(self, points: np.ndarray) -> tuple[np.ndarray, float, float, int]:
        if points.shape[0] < 50:
            normal, d_value, rms = self._fit_plane(points)
            return normal, d_value, rms, int(points.shape[0])

        # Iterative sigma clipping is stable for laser-plane outlier rejection.
        inliers = points
        min_inliers = max(150, int(0.10 * points.shape[0]))
        for _ in range(6):
            normal, d_value, _ = self._fit_plane(inliers)
            residual = np.abs(inliers @ normal + d_value)
            median = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median)))
            sigma = 1.4826 * mad if mad > 1e-9 else float(np.std(residual))
            sigma = max(sigma, 1e-6)
            threshold = max(0.35, min(2.0, 3.0 * sigma))
            keep = residual <= threshold
            keep_count = int(np.sum(keep))
            if keep_count < min_inliers:
                break
            if keep_count == inliers.shape[0]:
                break
            inliers = inliers[keep]

        if inliers.shape[0] < 20:
            normal, d_value, rms = self._fit_plane(points)
            return normal, d_value, rms, int(points.shape[0])
        normal, d_value, rms = self._fit_plane(inliers)
        return normal, d_value, rms, int(inliers.shape[0])

    @staticmethod
    def _fit_circle_2d(points_xy: np.ndarray) -> tuple[float, float, float, float]:
        x = points_xy[:, 0]
        y = points_xy[:, 1]
        a_mat = np.column_stack((2.0 * x, 2.0 * y, np.ones_like(x)))
        b_vec = x * x + y * y
        sol, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
        cx, cy, c = sol
        radius = math.sqrt(max(float(c + cx * cx + cy * cy), 0.0))
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        rms = float(np.sqrt(np.mean((dist - radius) ** 2)))
        return float(cx), float(cy), float(radius), rms

    def _log_detection(self, phase: str, filename: str, accepted: bool, note: str) -> None:
        if self.detect_log_path is None:
            return
        with self._lock:
            with self.detect_log_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([phase, filename, int(accepted), note])

    @staticmethod
    def _sanitize_name(name: str, fallback: str) -> str:
        value = "_".join(name.strip().split())
        if not value:
            value = fallback
        cleaned = []
        for char in value:
            if char.isalnum() or char in {"_", "-", "."}:
                cleaned.append(char)
            else:
                cleaned.append("_")
        out = "".join(cleaned)
        while "__" in out:
            out = out.replace("__", "_")
        out = out.strip("._-")
        return out or fallback
