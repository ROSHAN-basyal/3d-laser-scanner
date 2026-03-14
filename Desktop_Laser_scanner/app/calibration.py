import csv
import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# Calibration context:
# We therefore calibrate with a smaller board (8x6 squares => 7x5 inner corners).


@dataclass
class CalibrationCaptureResult:
    success: bool
    message: str
    accepted: bool = False
    image_path: Optional[Path] = None
    annotated_path: Optional[Path] = None
    detected_cols: int = 0
    detected_rows: int = 0


@dataclass
class CalibrationRunResult:
    success: bool
    message: str
    rms_error: float = 0.0
    mean_reprojection_error: float = 0.0


@dataclass
class CalibrationSaveResult:
    success: bool
    message: str
    json_path: Optional[Path] = None
    npz_path: Optional[Path] = None


class CalibrationManager:
    def __init__(self) -> None:
        self._clear_runtime_state()
        self._lock = threading.Lock()
        self.session_path: Optional[Path] = None
        self.project_root: Optional[Path] = None
        self.calibration_root: Optional[Path] = None
        self.images_dir: Optional[Path] = None
        self.annotated_dir: Optional[Path] = None
        self.laser_images_dir: Optional[Path] = None
        self.outputs_dir: Optional[Path] = None
        self.detect_log_path: Optional[Path] = None
        self.calibration_json_path: Optional[Path] = None
        self.calibration_npz_path: Optional[Path] = None

        self.calibration_session_id: str = ""
        self.camera_identity: dict[str, Any] = {}
        self.camera_identity_hash: str = ""
        self.capture_mode: str = ""
        self.rotate_90_ccw: bool = False
        self.camera_preset: Optional[dict[str, Any]] = None
        self.laser_dataset_info: dict[str, Any] = {}

    @property
    def has_active_session(self) -> bool:
        return self.calibration_root is not None

    @property
    def valid_count(self) -> int:
        with self._lock:
            return len(self._valid_entries)

    @property
    def invalid_count(self) -> int:
        with self._lock:
            return len(self._invalid_entries)

    @property
    def last_detected_size(self) -> tuple[int, int]:
        with self._lock:
            return self._last_detected_size

    @property
    def calibration_payload(self) -> Optional[dict[str, Any]]:
        return self._calibration_payload

    @property
    def calibration_ready(self) -> bool:
        return self._calibration_payload is not None

    @staticmethod
    def compute_camera_identity_hash(identity: dict[str, Any]) -> str:
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def start_session(
        self,
        project_root: Path,
        calibration_session_name: str,
        camera_identity: dict[str, Any],
        capture_mode: str,
        rotate_90_ccw: bool,
    ) -> Path:
        self._clear_runtime_state()

        self.session_path = None
        self.project_root = project_root
        self.camera_identity = dict(camera_identity)
        self.camera_identity_hash = self.compute_camera_identity_hash(self.camera_identity)
        self.capture_mode = capture_mode
        self.rotate_90_ccw = rotate_90_ccw
        self.calibration_session_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        self._frame_index_counter = 0
        self.camera_preset = None
        self.laser_dataset_info = {}

        safe_name = self._sanitize_name(calibration_session_name, fallback="calibration_session")
        session_folder = f"{safe_name}_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}"
        self.calibration_root = project_root / "LaserScannerDatasets" / "calibration_sessions" / session_folder
        self.images_dir = self.calibration_root / "camera" / "images"
        self.annotated_dir = self.calibration_root / "camera" / "annotated"
        self.laser_images_dir = self.calibration_root / "laser" / "images"
        self.outputs_dir = self.calibration_root / "outputs"
        self.detect_log_path = self.calibration_root / "camera" / "detect_log.csv"

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.annotated_dir.mkdir(parents=True, exist_ok=True)
        self.laser_images_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        with self.detect_log_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["filename", "detected", "detected_cols", "detected_rows", "note"])

        return self.calibration_root

    def set_camera_preset(self, preset: Optional[dict[str, Any]]) -> None:
        self.camera_preset = dict(preset) if isinstance(preset, dict) else None

    def set_laser_dataset_info(self, info: Optional[dict[str, Any]]) -> None:
        self.laser_dataset_info = dict(info) if isinstance(info, dict) else {}

    def capture_frame(
        self,
        frame: np.ndarray,
        expected_cols: int,
        expected_rows: int,
        square_size_mm: float,
        equalize_hist: bool = True,
    ) -> CalibrationCaptureResult:
        if self.images_dir is None or self.annotated_dir is None:
            return CalibrationCaptureResult(False, "Calibration session not started.")

        with self._lock:
            frame_index = self._frame_index_counter
            self._frame_index_counter += 1
        frame_name = f"calib_{frame_index:04d}.png"
        image_path = self.images_dir / frame_name
        if not cv2.imwrite(str(image_path), frame):
            return CalibrationCaptureResult(False, "Failed to write calibration image.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if equalize_hist:
            gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        pattern_size = (int(expected_cols), int(expected_rows))
        found, corners = self._find_expected_corners(gray, pattern_size)

        annotated = frame.copy()
        detected_cols = 0
        detected_rows = 0
        accepted = False
        note = ""
        if found and corners is not None:
            cv2.drawChessboardCorners(annotated, pattern_size, corners, True)
            detected_cols, detected_rows = expected_cols, expected_rows
            accepted = True
            note = "VALID"
            self._draw_label(annotated, f"VALID {expected_cols}x{expected_rows}", (28, 52), ok=True)
        else:
            inferred = self._infer_detected_pattern(gray, expected_cols, expected_rows)
            if inferred is not None:
                detected_cols, detected_rows = inferred
                note = f"INVALID detected {detected_cols}x{detected_rows}"
            else:
                note = "INVALID detected none"
            self._draw_label(annotated, note, (28, 52), ok=False)

        annotated_path = self.annotated_dir / f"{image_path.stem}_annotated.png"
        cv2.imwrite(str(annotated_path), annotated)

        with self._lock:
            if accepted:
                self._valid_entries.append(
                    {
                        "filename": frame_name,
                        "corners": corners,
                        "object_points": self._build_object_points(expected_cols, expected_rows, square_size_mm),
                        "image_size": (int(frame.shape[1]), int(frame.shape[0])),
                    }
                )
                self._coverage_boxes.append(self._corners_box(corners, frame.shape[1], frame.shape[0]))
            else:
                self._invalid_entries.append({"filename": frame_name, "detected": (detected_cols, detected_rows)})
            self._last_detected_size = (detected_cols, detected_rows)
            self._append_detect_log(frame_name, accepted, detected_cols, detected_rows, note)

        return CalibrationCaptureResult(
            success=True,
            message=note,
            accepted=accepted,
            image_path=image_path,
            annotated_path=annotated_path,
            detected_cols=detected_cols,
            detected_rows=detected_rows,
        )

    def run_calibration(
        self,
        expected_cols: int,
        expected_rows: int,
        square_size_mm: float,
    ) -> CalibrationRunResult:
        with self._lock:
            valid_entries = list(self._valid_entries)

        if len(valid_entries) < 3:
            return CalibrationRunResult(False, "Need at least 3 valid frames to run calibration.")

        object_points = [entry["object_points"] for entry in valid_entries]
        image_points = [entry["corners"] for entry in valid_entries]
        image_size = valid_entries[0]["image_size"]

        try:
            rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                object_points,
                image_points,
                image_size,
                None,
                None,
            )
        except cv2.error as exc:
            return CalibrationRunResult(False, f"OpenCV calibration failed: {exc}")

        per_image_errors = self._compute_per_image_errors(
            object_points,
            image_points,
            rvecs,
            tvecs,
            camera_matrix,
            dist_coeffs,
        )
        mean_error = float(np.mean(per_image_errors)) if per_image_errors else float(rms)
        camera_part = {
            "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
            "dist_coeffs": np.asarray(dist_coeffs, dtype=np.float64).reshape(-1).tolist(),
            "rvecs": [np.asarray(vec, dtype=np.float64).reshape(-1).tolist() for vec in rvecs],
            "tvecs": [np.asarray(vec, dtype=np.float64).reshape(-1).tolist() for vec in tvecs],
            "board": {
                "pattern_type": "chessboard",
                "inner_corners": {"cols": int(expected_cols), "rows": int(expected_rows)},
                "square_size_mm": float(square_size_mm),
            },
            "resolution": {"width": int(image_size[0]), "height": int(image_size[1])},
            "frames": {
                "valid_count": int(self.valid_count),
                "invalid_count": int(self.invalid_count),
                "valid_files": [entry["filename"] for entry in valid_entries],
            },
            "metrics": {
                "rms_error": float(rms),
                "mean_reprojection_error_px": mean_error,
                "per_image_reprojection_error_px": per_image_errors,
            },
            "camera_identity_hash": self.camera_identity_hash,
            "camera_preset": self.camera_preset,
        }

        laser_info = dict(self.laser_dataset_info)
        laser_part = {
            "status": "placeholder_pending_plane_fit",
            "dataset": {
                "path": str(self.laser_images_dir) if self.laser_images_dir is not None else "",
                "captured_count": int(laser_info.get("captured_count", 0) or 0),
                "laser_mask": int(laser_info.get("laser_mask", 0) or 0),
                "laser_1_used": bool(laser_info.get("laser_1_used", False)),
                "laser_2_used": bool(laser_info.get("laser_2_used", False)),
            },
            "parameters": {
                "plane": None,
                "note": "Plane fit not implemented yet; dataset is captured for later computation.",
            },
        }

        self._calibration_payload = {
            "schema_version": 2,
            "type": "full",
            "calibration_session_id": self.calibration_session_id,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "camera_identity": self.camera_identity,
            "camera_identity_hash": self.camera_identity_hash,
            "capture_mode": self.capture_mode,
            "rotate_90_ccw": bool(self.rotate_90_ccw),
            "camera_preset": self.camera_preset,
            "camera_intrinsics": camera_part,
            "laser_plane": laser_part,
            "notes": (
                "Unified calibration format: camera intrinsics solved + laser dataset captured. "
                "Laser plane fit remains pending for a later update."
            ),
        }

        return CalibrationRunResult(
            True,
            "Calibration solved.",
            rms_error=float(rms),
            mean_reprojection_error=mean_error,
        )

    def capture_laser_frame(self, frame: np.ndarray) -> tuple[bool, str, Optional[Path]]:
        if self.laser_images_dir is None:
            return False, "Laser calibration session not started.", None
        index = len(list(self.laser_images_dir.glob("laser_*.png")))
        output_path = self.laser_images_dir / f"laser_{index:04d}.png"
        ok = cv2.imwrite(str(output_path), frame)
        if not ok:
            return False, "Failed to save laser calibration image.", None
        return True, "Laser calibration frame saved.", output_path

    def save_calibration(self, output_name: str, cleanup_images: bool = True) -> CalibrationSaveResult:
        if self._calibration_payload is None:
            return CalibrationSaveResult(False, "Run calibration before saving.")
        if self.outputs_dir is None:
            return CalibrationSaveResult(False, "Calibration session paths not initialized.")

        safe_output = self._sanitize_name(output_name, fallback="calibration_output")
        self.calibration_json_path = self.outputs_dir / f"{safe_output}.json"
        self.calibration_npz_path = self.outputs_dir / f"{safe_output}.npz"

        with self.calibration_json_path.open("w", encoding="utf-8") as handle:
            json.dump(self._calibration_payload, handle, indent=2)

        np.savez(
            self.calibration_npz_path,
            camera_matrix=np.asarray(
                (self._calibration_payload.get("camera_intrinsics") or {}).get("camera_matrix", []),
                dtype=np.float64,
            ),
            dist_coeffs=np.asarray(
                (self._calibration_payload.get("camera_intrinsics") or {}).get("dist_coeffs", []),
                dtype=np.float64,
            ),
            payload_json=np.array([json.dumps(self._calibration_payload)]),
        )
        if cleanup_images:
            self._clear_image_artifacts()

        return CalibrationSaveResult(
            True,
            "Calibration saved (unified format).",
            json_path=self.calibration_json_path,
            npz_path=self.calibration_npz_path,
        )

    def load_calibration(self, calibration_json: Path) -> tuple[bool, str]:
        if not calibration_json.exists():
            return False, "Calibration file does not exist."
        try:
            payload = json.loads(calibration_json.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return False, f"Failed to parse calibration file: {exc}"

        if not isinstance(payload, dict):
            return False, "Invalid calibration file format."
        camera_part = payload.get("camera_intrinsics") or payload
        if "camera_matrix" not in camera_part or "dist_coeffs" not in camera_part:
            return False, "Calibration file missing camera parameters."

        self._calibration_payload = payload
        return True, "Calibration loaded."

    def clear_calibration(self) -> None:
        self._calibration_payload = None

    def find_matching_calibration(self, project_root: Path, session_path: Optional[Path], identity_hash: str) -> Optional[Path]:
        outputs_root = project_root / "LaserScannerDatasets" / "calibration_sessions"
        if not outputs_root.exists():
            return None
        for candidate in outputs_root.glob("**/outputs/*.json"):
            if not candidate.exists():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(payload, dict) and str(payload.get("camera_identity_hash", "")) == identity_hash:
                return candidate
        return None

    def build_validation_report(self) -> str:
        if self._calibration_payload is None:
            return "Calibration not solved yet."

        camera_part = self._calibration_payload.get("camera_intrinsics") or {}
        metrics = camera_part.get("metrics", {})
        frames = camera_part.get("frames", {})
        mean_error = float(metrics.get("mean_reprojection_error_px", 0.0) or 0.0)
        valid_count = int(frames.get("valid_count", 0) or 0)

        if mean_error < 0.5:
            quality = "excellent"
        elif mean_error <= 1.0:
            quality = "good"
        else:
            quality = "needs better captures"

        coverage_warning = self._coverage_warning()
        lines = [
            f"Valid frames: {valid_count}",
            f"Invalid frames: {int(frames.get('invalid_count', 0) or 0)}",
            f"RMS error: {float(metrics.get('rms_error', 0.0) or 0.0):.4f} px",
            f"Mean reprojection error: {mean_error:.4f} px ({quality})",
            "Guidance: <0.5 px excellent, 0.5-1.0 px good, >1.0 px needs better captures.",
        ]
        if valid_count < 10:
            lines.append("Warning: too few valid frames (minimum 10 recommended).")
        elif valid_count < 20:
            lines.append("Warning: calibration works, but 20-35 frames are recommended.")
        if coverage_warning:
            lines.append(coverage_warning)
        return "\n".join(lines)

    def _coverage_warning(self) -> str:
        if not self._coverage_boxes:
            return ""
        min_x = min(entry[0] for entry in self._coverage_boxes)
        max_x = max(entry[1] for entry in self._coverage_boxes)
        min_y = min(entry[2] for entry in self._coverage_boxes)
        max_y = max(entry[3] for entry in self._coverage_boxes)
        span_x = max_x - min_x
        span_y = max_y - min_y
        if span_x < 0.60 or span_y < 0.60:
            return "Warning: low corner coverage detected; include board near all edges/corners."
        return ""

    @staticmethod
    def _build_object_points(cols: int, rows: int, square_size_mm: float) -> np.ndarray:
        objp = np.zeros((rows * cols, 3), np.float32)
        points = [[float(i) * square_size_mm, float(j) * square_size_mm] for j in range(rows) for i in range(cols)]
        objp[:, :2] = np.array(points, dtype=np.float32)
        return objp

    @staticmethod
    def _corners_box(corners: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
        reshaped = corners.reshape(-1, 2)
        min_x = float(np.min(reshaped[:, 0])) / max(1.0, float(width))
        max_x = float(np.max(reshaped[:, 0])) / max(1.0, float(width))
        min_y = float(np.min(reshaped[:, 1])) / max(1.0, float(height))
        max_y = float(np.max(reshaped[:, 1])) / max(1.0, float(height))
        return min_x, max_x, min_y, max_y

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
            err = cv2.norm(img, projected, cv2.NORM_L2) / max(1, len(projected))
            errors.append(float(err))
        return errors

    @staticmethod
    def _find_expected_corners(gray: np.ndarray, pattern_size: tuple[int, int]) -> tuple[bool, Optional[np.ndarray]]:
        if hasattr(cv2, "findChessboardCornersSB"):
            flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
        else:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
            if found and corners is not None:
                criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001,
                )
                cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        if not found or corners is None:
            return False, None
        if hasattr(cv2, "cornerSubPix"):
            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001,
            )
            try:
                cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            except cv2.error:
                pass
        return True, corners

    @staticmethod
    def _infer_detected_pattern(gray: np.ndarray, expected_cols: int, expected_rows: int) -> Optional[tuple[int, int]]:
        candidates: list[tuple[int, int]] = []
        for cols in range(3, 13):
            for rows in range(3, 10):
                if cols == expected_cols and rows == expected_rows:
                    continue
                candidates.append((cols, rows))

        best: Optional[tuple[int, int]] = None
        best_score = -1
        for cols, rows in candidates:
            pattern = (cols, rows)
            if hasattr(cv2, "findChessboardCornersSB"):
                found, _ = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
            else:
                found, _ = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                score = cols * rows
                if score > best_score:
                    best = (cols, rows)
                    best_score = score
        return best

    @staticmethod
    def _draw_label(image: np.ndarray, text: str, origin: tuple[int, int], ok: bool) -> None:
        color = (30, 200, 70) if ok else (40, 40, 220)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    def _append_detect_log(self, filename: str, detected: bool, detected_cols: int, detected_rows: int, note: str) -> None:
        if self.detect_log_path is None:
            return
        with self.detect_log_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([filename, int(detected), detected_cols, detected_rows, note])

    def _clear_image_artifacts(self) -> None:
        for folder in (self.images_dir, self.annotated_dir, self.laser_images_dir):
            if folder is None or not folder.exists():
                continue
            for item in folder.glob("*"):
                if item.is_file():
                    item.unlink(missing_ok=True)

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
        output = "".join(cleaned)
        while "__" in output:
            output = output.replace("__", "_")
        return output.strip("._-") or fallback

    def _clear_runtime_state(self) -> None:
        self._valid_entries: list[dict[str, Any]] = []
        self._invalid_entries: list[dict[str, Any]] = []
        self._coverage_boxes: list[tuple[float, float, float, float]] = []
        self._last_detected_size: tuple[int, int] = (0, 0)
        self._calibration_payload: Optional[dict[str, Any]] = None
        self._frame_index_counter = 0
