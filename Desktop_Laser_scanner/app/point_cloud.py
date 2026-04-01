import json
import math
import os
import shutil
import struct
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .centerline_from_wide_roi import centerline_from_roi, default_centerline_config
from .laser_segmentation import HorusSegmentationConfig, segment_laser_line

try:
    import cupy as cp  # type: ignore[import-not-found]
    from cupyx.scipy import ndimage as cupy_ndimage  # type: ignore[import-not-found]
except Exception:  # noqa: BLE001
    cp = None
    cupy_ndimage = None


ProgressFn = Callable[[int, int, str], None]


@dataclass
class StripeExtractionConfig:
    threshold_scale: float = 0.9
    intensity_percentile: float = 97.0
    min_component_area: int = 90
    bottom_ignore_frac: float = 0.25
    top_ignore_frac: float = 0.0
    left_ignore_frac: float = 0.0
    right_ignore_frac: float = 0.0
    jump_threshold_px: float = 14.0
    smooth_window: int = 5
    roi_polygon: list[list[int]] = field(default_factory=list)
    red_channel: str = "R (RGB)"
    threshold_enable: bool = True
    threshold_value: int = 30
    blur_enable: bool = True
    blur_value: int = 2
    window_enable: bool = True
    window_value: int = 5
    refinement_method: str = "RANSAC"
    adaptive_threshold: bool = True
    red_dom_margin: float = 8.0
    red_dom_floor: float = 20.0
    dual_red_diff_min: float = 10.0
    dual_ratio_min: float = 0.08
    line_band_half_width: float = 6.0
    line_keep_distance: float = 4.0
    seed_dilate_px: int = 4
    support_distance_px: float = 16.0
    dp_top_k_per_bin: int = 3
    dp_max_step_px: float = 20.0
    dp_gap_penalty: float = 1.8
    dp_smooth_penalty: float = 0.32
    dp_min_points: int = 24

    @classmethod
    def from_dict(cls, payload: Optional[dict[str, Any]]) -> "StripeExtractionConfig":
        if not isinstance(payload, dict):
            return cls()
        return cls(
            threshold_scale=float(payload.get("threshold_scale", 0.9) or 0.9),
            intensity_percentile=float(payload.get("intensity_percentile", 97.0) or 97.0),
            min_component_area=max(1, int(payload.get("min_component_area", 90) or 90)),
            bottom_ignore_frac=float(payload.get("bottom_ignore_frac", 0.25) or 0.0),
            top_ignore_frac=float(payload.get("top_ignore_frac", 0.0) or 0.0),
            left_ignore_frac=float(payload.get("left_ignore_frac", 0.0) or 0.0),
            right_ignore_frac=float(payload.get("right_ignore_frac", 0.0) or 0.0),
            jump_threshold_px=float(payload.get("jump_threshold_px", 14.0) or 14.0),
            smooth_window=max(1, int(payload.get("smooth_window", 5) or 5)),
            roi_polygon=list(payload.get("roi_polygon") or []),
            red_channel=str(payload.get("red_channel", "R (RGB)") or "R (RGB)"),
            threshold_enable=bool(payload.get("threshold_enable", True)),
            threshold_value=max(0, min(255, int(payload.get("threshold_value", 30) or 30))),
            blur_enable=bool(payload.get("blur_enable", True)),
            blur_value=max(0, int(payload.get("blur_value", 2) or 2)),
            window_enable=bool(payload.get("window_enable", True)),
            window_value=max(0, int(payload.get("window_value", 5) or 5)),
            refinement_method=str(payload.get("refinement_method", "RANSAC") or "RANSAC"),
            adaptive_threshold=bool(payload.get("adaptive_threshold", True)),
            red_dom_margin=float(payload.get("red_dom_margin", 8.0) or 8.0),
            red_dom_floor=float(payload.get("red_dom_floor", 20.0) or 20.0),
            dual_red_diff_min=float(payload.get("dual_red_diff_min", 10.0) or 10.0),
            dual_ratio_min=float(payload.get("dual_ratio_min", 0.08) or 0.08),
            line_band_half_width=float(payload.get("line_band_half_width", 6.0) or 6.0),
            line_keep_distance=float(payload.get("line_keep_distance", 4.0) or 4.0),
            seed_dilate_px=max(0, int(payload.get("seed_dilate_px", 4) or 4)),
            support_distance_px=float(payload.get("support_distance_px", 16.0) or 16.0),
            dp_top_k_per_bin=max(1, int(payload.get("dp_top_k_per_bin", 3) or 3)),
            dp_max_step_px=float(payload.get("dp_max_step_px", 20.0) or 20.0),
            dp_gap_penalty=float(payload.get("dp_gap_penalty", 1.8) or 1.8),
            dp_smooth_penalty=float(payload.get("dp_smooth_penalty", 0.32) or 0.32),
            dp_min_points=max(8, int(payload.get("dp_min_points", 24) or 24)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold_scale": float(self.threshold_scale),
            "intensity_percentile": float(self.intensity_percentile),
            "min_component_area": int(self.min_component_area),
            "bottom_ignore_frac": float(self.bottom_ignore_frac),
            "top_ignore_frac": float(self.top_ignore_frac),
            "left_ignore_frac": float(self.left_ignore_frac),
            "right_ignore_frac": float(self.right_ignore_frac),
            "jump_threshold_px": float(self.jump_threshold_px),
            "smooth_window": int(self.smooth_window),
            "roi_polygon": self.roi_polygon,
            "red_channel": str(self.red_channel),
            "threshold_enable": bool(self.threshold_enable),
            "threshold_value": int(self.threshold_value),
            "blur_enable": bool(self.blur_enable),
            "blur_value": int(self.blur_value),
            "window_enable": bool(self.window_enable),
            "window_value": int(self.window_value),
            "refinement_method": str(self.refinement_method),
            "adaptive_threshold": bool(self.adaptive_threshold),
            "red_dom_margin": float(self.red_dom_margin),
            "red_dom_floor": float(self.red_dom_floor),
            "dual_red_diff_min": float(self.dual_red_diff_min),
            "dual_ratio_min": float(self.dual_ratio_min),
            "line_band_half_width": float(self.line_band_half_width),
            "line_keep_distance": float(self.line_keep_distance),
            "seed_dilate_px": int(self.seed_dilate_px),
            "support_distance_px": float(self.support_distance_px),
            "dp_top_k_per_bin": int(self.dp_top_k_per_bin),
            "dp_max_step_px": float(self.dp_max_step_px),
            "dp_gap_penalty": float(self.dp_gap_penalty),
            "dp_smooth_penalty": float(self.dp_smooth_penalty),
            "dp_min_points": int(self.dp_min_points),
        }


@dataclass
class PointCloudOptions:
    extraction_config: StripeExtractionConfig = field(default_factory=StripeExtractionConfig)
    export_xyz: bool = False
    save_stripe_debug: bool = False
    voxel_size_mm: float = 0.0
    delete_raw_images_after_export: bool = False
    flip_rotation_direction: bool = False
    min_points_per_frame: int = 20
    near_clip_mm: float = 0.0
    far_clip_mm: float = 0.0
    max_axis_radius_mm: float = 75.0
    enable_turntable_plane_filter: bool = True
    turntable_plane_margin_mm: float = 2.5
    max_workers: int = 0
    enable_background_density_filter: bool = True
    background_voxel_mm: float = 2.2
    background_min_points_per_voxel: int = 2
    background_min_neighbor_voxels: int = 1
    enable_profile_registration_refine: bool = True
    registration_window_frames: int = 3
    registration_max_points_per_frame: int = 144
    registration_search_factor: float = 2.5
    registration_min_improvement_mm: float = 0.25
    prefer_gpu: bool = True


@dataclass
class PointCloudResult:
    success: bool
    message: str
    outputs_dir: Optional[Path] = None
    report: Optional[dict[str, Any]] = None
    partial_saved: bool = False


_GPU_RUNTIME_CACHE: Optional[dict[str, Any]] = None


def _release_gpu_memory() -> None:
    if cp is None:
        return
    try:
        cp.cuda.Stream.null.synchronize()
    except Exception:  # noqa: BLE001
        pass
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001
        pass
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001
        pass


def discover_scan_json(selected_path: Path) -> Optional[Path]:
    if selected_path.is_file() and selected_path.name.lower() == "scan.json":
        return selected_path
    if selected_path.is_file():
        return None
    direct = selected_path / "scan.json"
    if direct.exists():
        return direct
    candidates = list(selected_path.glob("**/scan.json"))
    return candidates[0] if candidates else None


def load_scan_data(scan_json_path: Path) -> tuple[Optional[dict[str, Any]], str]:
    if not scan_json_path.exists():
        return None, f"scan.json not found: {scan_json_path}"
    try:
        payload = json.loads(scan_json_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to parse scan.json: {exc}"
    if not isinstance(payload, dict):
        return None, "scan.json content is not an object."
    return payload, ""


def _gpu_runtime_info(force_refresh: bool = False) -> dict[str, Any]:
    global _GPU_RUNTIME_CACHE
    if _GPU_RUNTIME_CACHE is not None and not force_refresh:
        return dict(_GPU_RUNTIME_CACHE)

    requested = str(os.getenv("LSC_PC_GPU", "auto") or "auto").strip().lower()
    info: dict[str, Any] = {
        "requested": requested,
        "backend": "cpu",
        "available": False,
        "used": False,
        "reason": "gpu_disabled",
    }
    if requested in {"0", "off", "false", "cpu", "disable", "disabled"}:
        _GPU_RUNTIME_CACHE = info
        return dict(info)

    if cp is not None and cupy_ndimage is not None:
        try:
            count = int(cp.cuda.runtime.getDeviceCount())
            info["cuda_device_count"] = count
            if count > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                name = props.get("name", b"")
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")
                info.update(
                    {
                        "backend": "cupy_cuda",
                        "available": True,
                        "reason": "cupy_cuda_ready",
                        "device_name": str(name),
                    }
                )
                _GPU_RUNTIME_CACHE = info
                return dict(info)
            info["reason"] = "cupy_no_cuda_device"
        except Exception as exc:  # noqa: BLE001
            info["reason"] = f"cupy_unavailable: {exc}"
    else:
        info["reason"] = "cupy_not_installed"

    if hasattr(cv2, "cuda"):
        try:
            cv_count = int(cv2.cuda.getCudaEnabledDeviceCount())
            info["opencv_cuda_device_count"] = cv_count
            if cv_count > 0 and not info["available"]:
                info["reason"] = "opencv_cuda_detected_but_not_wired"
        except Exception as exc:  # noqa: BLE001
            info["opencv_cuda_error"] = str(exc)

    _GPU_RUNTIME_CACHE = info
    return dict(info)


def resolve_frame_paths(scan_json_path: Path, frame_entry: dict[str, Any]) -> tuple[Optional[Path], Optional[Path]]:
    scan_dir = scan_json_path.parent
    images_dir = scan_dir / "images"

    on_name = str(frame_entry.get("laser_on_filename") or frame_entry.get("filename") or "").strip()
    off_name = str(frame_entry.get("laser_off_filename") or "").strip()

    on_path = _resolve_rel_or_name(images_dir, on_name) if on_name else None
    off_path = _resolve_rel_or_name(images_dir, off_name) if off_name else None
    if off_path is None and on_name:
        stem = Path(on_name).stem
        suffix = Path(on_name).suffix
        guess = images_dir / "reference" / f"{stem}_off{suffix}"
        if guess.exists():
            off_path = guess
    return on_path, off_path


def _next_partial_output_dir(scan_dir: Path) -> Path:
    idx = 1
    while True:
        candidate = scan_dir / f"output{idx}"
        if not candidate.exists():
            return candidate
        idx += 1


def extract_stripe_points(
    image_bgr: np.ndarray,
    config: StripeExtractionConfig,
    optional_reference_bgr: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    h, w = image_bgr.shape[:2]
    roi_mask = _build_roi_mask(w, h, config)
    mode = "dual" if optional_reference_bgr is not None and optional_reference_bgr.shape == image_bgr.shape else "single"
    diff_debug = _compute_intensity_difference_roi(
        image_bgr=image_bgr,
        roi_mask=roi_mask,
        config=config,
        reference_bgr=optional_reference_bgr,
    )
    diff_roi = diff_debug["difference_roi"]
    if np.count_nonzero(diff_roi) == 0:
        debug = {
            "mask_raw": diff_debug["candidate"],
            "mask_clean": diff_debug["difference_roi"],
            "selected": diff_debug["difference_roi"],
            "response": diff_debug["difference_gray"],
            "mask": diff_debug["difference_roi"],
            "overlay": diff_debug["overlay"],
            "seed": diff_debug["candidate"],
            "roi": roi_mask,
            "intensity_difference": diff_debug["difference_gray"],
            "difference_binary": diff_debug["candidate"],
            "difference_roi": diff_debug["difference_roi"],
        }
        return np.empty((0, 2), dtype=np.float32), debug, {
            "success": False,
            "mode": mode,
            "reason": "intensity-difference ROI empty",
            "num_points": 0,
            "success_min_points": max(8, int(config.min_component_area // 10)),
            "difference_threshold": float(diff_debug["threshold"]),
            "candidate_pixels": int(np.count_nonzero(diff_debug["candidate"])),
            "roi_pixels": 0,
        }

    diff_source = diff_debug["difference_float"]
    response = _multiscale_ridge_response(diff_source, sigmas=(1.0, 1.6, 2.2))
    response = response * (diff_roi > 0).astype(np.float32)

    points_uv, ridge_mask = _steger_subpixel_points(
        source=diff_source,
        response=response,
        support_mask=diff_roi,
        offset_max=0.9,
        response_percentile=68.0,
        min_component_area=max(8, int(config.min_component_area // 4)),
    )
    dp_points, dp_mask, dp_stats = _trace_curvilinear_path(
        support_mask=diff_roi,
        score_map=(0.7 * _normalize01(response)) + (0.3 * _normalize01(diff_source)),
        top_k=max(1, int(config.dp_top_k_per_bin)),
        max_step_px=max(2.0, float(config.dp_max_step_px)),
        gap_penalty=max(0.1, float(config.dp_gap_penalty)),
        smooth_penalty=max(0.0, float(config.dp_smooth_penalty)),
        min_points=max(8, int(config.dp_min_points)),
    )
    if dp_points.shape[0] > 0:
        points_uv = _merge_points_uv(points_uv, dp_points, width=w, height=h)
        ridge_mask = cv2.bitwise_or(ridge_mask, dp_mask)

    center_cfg = default_centerline_config()
    center_cfg["max_jump_per_row"] = max(4.0, float(config.jump_threshold_px))
    center_cfg["tracking_penalty"] = 0.18
    center_cfg["max_gap_interpolate"] = max(4, int(round(max(1, int(config.smooth_window)) * 2)))
    center_cfg["band_half_width"] = max(1, min(4, int(round(max(1.0, float(config.line_keep_distance) * 0.5)))))
    center_points_raw, center_mask, band_mask, center_metrics = centerline_from_roi(
        image_bgr=image_bgr,
        roi_mask=diff_roi,
        config=center_cfg,
        likelihood_map=diff_source,
    )
    center_points = (
        np.asarray([[float(p["x"]), float(p["y"])] for p in center_points_raw], dtype=np.float32)
        if center_points_raw
        else np.empty((0, 2), dtype=np.float32)
    )
    if center_points.shape[0] > 0:
        points_uv = _merge_points_uv(points_uv, center_points, width=w, height=h)
        ridge_mask = cv2.bitwise_or(ridge_mask, center_mask)

    points_uv, ridge_mask, component_stats = _filter_curvilinear_components(
        points_uv=points_uv,
        base_mask=ridge_mask,
        width=w,
        height=h,
        min_area=max(6, int(config.min_component_area // 10)),
        min_span_px=max(6, int(config.line_keep_distance * 2)),
    )
    reduced_points = _reduce_points_to_polyline(
        points_uv=points_uv,
        score_map=(0.65 * _normalize01(response)) + (0.35 * _normalize01(diff_source)),
        jump_threshold_px=float(config.jump_threshold_px),
        smooth_window=int(config.smooth_window),
    )
    if len(reduced_points) >= max(8, int(config.min_component_area // 10)):
        points_uv = np.asarray(reduced_points, dtype=np.float32).reshape(-1, 2)
        ridge_mask = np.zeros((h, w), dtype=np.uint8)
        coords = np.round(points_uv).astype(np.int32)
        coords[:, 0] = np.clip(coords[:, 0], 0, w - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, h - 1)
        ridge_mask[coords[:, 1], coords[:, 0]] = 255

    final_mask = np.zeros((h, w), dtype=np.uint8)
    if points_uv.shape[0] > 0:
        coords = np.round(points_uv).astype(np.int32)
        coords[:, 0] = np.clip(coords[:, 0], 0, w - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, h - 1)
        keep = diff_roi[coords[:, 1], coords[:, 0]] > 0
        points_uv = points_uv[keep]
        coords = coords[keep]
        if coords.size > 0:
            final_mask[coords[:, 1], coords[:, 0]] = 255
            final_mask = cv2.dilate(final_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
            final_mask = cv2.bitwise_and(final_mask, diff_roi)

    overlay = diff_debug["overlay"].copy()
    if np.count_nonzero(band_mask) > 0:
        overlay[band_mask > 0] = (255, 220, 0)
    for x, y in points_uv[:: max(1, max(1, points_uv.shape[0]) // 350)]:
        cv2.circle(overlay, (int(round(float(x))), int(round(float(y)))), 1, (0, 255, 0), -1)

    success_min = max(8, int(config.min_component_area // 10))
    metrics: dict[str, Any] = {
        "success": bool(points_uv.shape[0] >= success_min),
        "mode": mode,
        "reason": "" if points_uv.shape[0] >= success_min else "difference ROI centerline too short",
        "num_points": int(points_uv.shape[0]),
        "success_min_points": int(success_min),
        "refinement": "difference_roi_plus_steger_centerline",
        "difference_threshold": float(diff_debug["threshold"]),
        "candidate_pixels": int(np.count_nonzero(diff_debug["candidate"])),
        "roi_pixels": int(np.count_nonzero(diff_roi)),
        "ridge_pixels": int(np.count_nonzero(ridge_mask)),
        "mask_pixels": int(np.count_nonzero(final_mask)),
        "line_components_total": int(component_stats.get("total_components", 0)),
        "line_components_kept": int(component_stats.get("kept_components", 0)),
        "dp_trace_points": int(dp_points.shape[0]),
        "dp_axis": str(dp_stats.get("axis", "-")),
        "dp_bins_used": int(dp_stats.get("bins_used", 0)),
        "centerline_points": int(center_points.shape[0]),
        "rows_processed": int(center_metrics.get("rows_processed", 0)),
        "valid_points": int(center_metrics.get("valid_points", int(points_uv.shape[0]))),
        "gaps_filled": int(center_metrics.get("gaps_filled", 0)),
    }
    debug = {
        "mask_raw": diff_debug["candidate"],
        "mask_clean": diff_roi,
        "selected": ridge_mask,
        "response": (np.clip(response, 0.0, 1.0) * 255.0).astype(np.uint8),
        "mask": final_mask,
        "overlay": overlay,
        "seed": center_mask if np.count_nonzero(center_mask) > 0 else diff_debug["candidate"],
        "roi": roi_mask,
        "intensity_difference": diff_debug["difference_gray"],
        "difference_binary": diff_debug["candidate"],
        "difference_roi": diff_roi,
    }
    return points_uv.astype(np.float32), debug, metrics


def _write_stripe_stage_images(
    *,
    base_name: str,
    original_bgr: np.ndarray,
    mask: np.ndarray,
    stripe_dir: Path,
    removed_dir: Path,
) -> None:
    if mask is None or mask.size == 0:
        return
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    if mask.max() <= 1:
        mask = (mask > 0).astype(np.uint8) * 255
    stripe_only = np.zeros_like(original_bgr)
    stripe_only[mask > 0] = original_bgr[mask > 0]
    removed = original_bgr.copy()
    removed[mask > 0] = 0
    stripe_path = stripe_dir / f"{base_name}.png"
    removed_path = removed_dir / f"{base_name}.png"
    cv2.imwrite(str(stripe_path), stripe_only)
    cv2.imwrite(str(removed_path), removed)


def _compute_intensity_difference_roi(
    *,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    config: StripeExtractionConfig,
    reference_bgr: Optional[np.ndarray],
) -> dict[str, Any]:
    gpu_info = _gpu_runtime_info()
    if gpu_info.get("backend") == "cupy_cuda" and gpu_info.get("available"):
        gpu_result = _compute_intensity_difference_roi_cupy(
            image_bgr=image_bgr,
            roi_mask=roi_mask,
            config=config,
            reference_bgr=reference_bgr,
        )
        if gpu_result is not None:
            gpu_result["gpu_backend"] = "cupy_cuda"
            return gpu_result
    result = _compute_intensity_difference_roi_cpu(
        image_bgr=image_bgr,
        roi_mask=roi_mask,
        config=config,
        reference_bgr=reference_bgr,
    )
    result["gpu_backend"] = "cpu"
    return result


def _compute_intensity_difference_roi_cpu(
    *,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    config: StripeExtractionConfig,
    reference_bgr: Optional[np.ndarray],
) -> dict[str, Any]:
    h, w = image_bgr.shape[:2]
    if reference_bgr is None or reference_bgr.shape != image_bgr.shape:
        zeros = np.zeros((h, w), dtype=np.uint8)
        return {
            "difference_float": np.zeros((h, w), dtype=np.float32),
            "difference_gray": zeros,
            "candidate": zeros,
            "difference_roi": zeros,
            "threshold": 0.0,
            "overlay": image_bgr.copy(),
        }

    on_f = image_bgr.astype(np.float32)
    off_f = reference_bgr.astype(np.float32)
    b_on, g_on, r_on = cv2.split(on_f)
    b_off, g_off, r_off = cv2.split(off_f)

    red_gain = np.maximum(r_on - r_off, 0.0)
    green_gain = np.maximum(g_on - g_off, 0.0)
    blue_gain = np.maximum(b_on - b_off, 0.0)
    gray_gain = np.maximum(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), 0.0)
    value_gain = np.maximum(
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
        - cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32),
        0.0,
    )
    red_dom = np.maximum(red_gain - np.maximum(green_gain, blue_gain), 0.0)
    diff_mix = (0.55 * red_dom) + (0.25 * red_gain) + (0.12 * gray_gain) + (0.08 * value_gain)
    diff_mix = cv2.GaussianBlur(diff_mix.astype(np.float32), (0, 0), 1.1)
    diff_mix = diff_mix * (roi_mask > 0).astype(np.float32)

    roi_values = diff_mix[roi_mask > 0]
    if roi_values.size == 0 or float(np.max(roi_values)) <= 0.0:
        zeros = np.zeros((h, w), dtype=np.uint8)
        return {
            "difference_float": diff_mix,
            "difference_gray": zeros,
            "candidate": zeros,
            "difference_roi": zeros,
            "threshold": 0.0,
            "overlay": image_bgr.copy(),
        }

    percentile = float(np.clip(config.intensity_percentile, 82.0, 99.8))
    thr = float(np.percentile(roi_values, percentile))
    thr = max(float(config.dual_red_diff_min), thr * float(np.clip(config.threshold_scale, 0.55, 1.35)))
    red_ratio = red_gain / np.maximum(np.maximum(green_gain, blue_gain), 1.0)
    candidate = (
        (diff_mix >= thr)
        & (red_gain >= max(6.0, float(config.dual_red_diff_min) * 0.7))
        & (red_ratio >= max(1.01, 1.0 + float(config.dual_ratio_min)))
        & (roi_mask > 0)
    ).astype(np.uint8) * 255
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
    candidate = cv2.dilate(candidate, np.ones((3, 3), dtype=np.uint8), iterations=max(1, int(config.seed_dilate_px // 2)))
    diff_roi = _select_difference_roi_components(candidate, diff_mix, max(12, int(config.min_component_area // 3)))
    diff_gray = cv2.normalize(diff_mix, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    overlay = image_bgr.copy()
    contours, _ = cv2.findContours(diff_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)
    tint = overlay.copy()
    tint[diff_roi > 0] = (0, 140, 255)
    overlay = cv2.addWeighted(overlay, 0.84, tint, 0.16, 0.0)
    return {
        "difference_float": diff_mix.astype(np.float32),
        "difference_gray": diff_gray,
        "candidate": candidate,
        "difference_roi": diff_roi,
        "threshold": float(thr),
        "overlay": overlay,
    }


def _compute_intensity_difference_roi_cupy(
    *,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    config: StripeExtractionConfig,
    reference_bgr: Optional[np.ndarray],
) -> Optional[dict[str, Any]]:
    if cp is None or cupy_ndimage is None:
        return None
    h, w = image_bgr.shape[:2]
    if reference_bgr is None or reference_bgr.shape != image_bgr.shape:
        return None
    try:
        on = cp.asarray(image_bgr.astype(np.float32))
        off = cp.asarray(reference_bgr.astype(np.float32))
        roi_gpu = cp.asarray((roi_mask > 0).astype(cp.float32))

        b_on = on[:, :, 0]
        g_on = on[:, :, 1]
        r_on = on[:, :, 2]
        b_off = off[:, :, 0]
        g_off = off[:, :, 1]
        r_off = off[:, :, 2]

        red_gain = cp.maximum(r_on - r_off, 0.0)
        green_gain = cp.maximum(g_on - g_off, 0.0)
        blue_gain = cp.maximum(b_on - b_off, 0.0)

        gray_on = (0.114 * b_on) + (0.587 * g_on) + (0.299 * r_on)
        gray_off = (0.114 * b_off) + (0.587 * g_off) + (0.299 * r_off)
        gray_gain = cp.maximum(gray_on - gray_off, 0.0)

        value_on = cp.max(on, axis=2)
        value_off = cp.max(off, axis=2)
        value_gain = cp.maximum(value_on - value_off, 0.0)

        red_dom = cp.maximum(red_gain - cp.maximum(green_gain, blue_gain), 0.0)
        diff_mix = (0.55 * red_dom) + (0.25 * red_gain) + (0.12 * gray_gain) + (0.08 * value_gain)
        diff_mix = cupy_ndimage.gaussian_filter(diff_mix.astype(cp.float32), sigma=1.1, mode="nearest")
        diff_mix = diff_mix * roi_gpu

        roi_values = diff_mix[roi_gpu > 0]
        if roi_values.size == 0 or float(cp.max(roi_values).get()) <= 0.0:
            zeros = np.zeros((h, w), dtype=np.uint8)
            return {
                "difference_float": cp.asnumpy(diff_mix).astype(np.float32),
                "difference_gray": zeros,
                "candidate": zeros,
                "difference_roi": zeros,
                "threshold": 0.0,
                "overlay": image_bgr.copy(),
            }

        percentile = float(np.clip(config.intensity_percentile, 82.0, 99.8))
        thr = float(cp.percentile(roi_values, percentile).get())
        thr = max(float(config.dual_red_diff_min), thr * float(np.clip(config.threshold_scale, 0.55, 1.35)))
        red_ratio = red_gain / cp.maximum(cp.maximum(green_gain, blue_gain), 1.0)
        candidate = (
            (diff_mix >= thr)
            & (red_gain >= max(6.0, float(config.dual_red_diff_min) * 0.7))
            & (red_ratio >= max(1.01, 1.0 + float(config.dual_ratio_min)))
            & (roi_gpu > 0)
        ).astype(cp.uint8) * 255

        diff_mix_np = cp.asnumpy(diff_mix).astype(np.float32)
        candidate_np = cp.asnumpy(candidate).astype(np.uint8)
        candidate_np = cv2.morphologyEx(candidate_np, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
        candidate_np = cv2.morphologyEx(candidate_np, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
        candidate_np = cv2.dilate(candidate_np, np.ones((3, 3), dtype=np.uint8), iterations=max(1, int(config.seed_dilate_px // 2)))
        diff_roi = _select_difference_roi_components(candidate_np, diff_mix_np, max(12, int(config.min_component_area // 3)))
        diff_gray = cv2.normalize(diff_mix_np, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        overlay = image_bgr.copy()
        contours, _ = cv2.findContours(diff_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)
        tint = overlay.copy()
        tint[diff_roi > 0] = (0, 140, 255)
        overlay = cv2.addWeighted(overlay, 0.84, tint, 0.16, 0.0)
        return {
            "difference_float": diff_mix_np,
            "difference_gray": diff_gray,
            "candidate": candidate_np,
            "difference_roi": diff_roi,
            "threshold": float(thr),
            "overlay": overlay,
        }
    except Exception as exc:  # noqa: BLE001
        if cp is not None:
            oom_type = getattr(cp.cuda.memory, "OutOfMemoryError", None)
            if oom_type is not None and isinstance(exc, oom_type):
                _release_gpu_memory()
                return None
        _release_gpu_memory()
        return None
    finally:
        _release_gpu_memory()


def _select_difference_roi_components(mask: np.ndarray, score_map: np.ndarray, min_area: int) -> np.ndarray:
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if labels_count <= 1:
        return mask.astype(np.uint8)
    scored: list[tuple[int, float]] = []
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(1, int(min_area)):
            continue
        ys, xs = np.where(labels == label)
        if xs.size == 0:
            continue
        span_x = int(xs.max() - xs.min() + 1)
        span_y = int(ys.max() - ys.min() + 1)
        major = max(span_x, span_y)
        minor = max(1, min(span_x, span_y))
        elongation = float(major) / float(minor)
        continuity = max(len(np.unique(xs)) / float(max(1, span_x)), len(np.unique(ys)) / float(max(1, span_y)))
        energy = float(score_map[labels == label].sum())
        score = energy + (1.8 * area) + (24.0 * continuity) + (18.0 * max(0.0, elongation - 1.0))
        scored.append((label, score))
    if not scored:
        return np.zeros_like(mask, dtype=np.uint8)
    scored.sort(key=lambda item: item[1], reverse=True)
    keep = np.zeros_like(mask, dtype=np.uint8)
    best_score = scored[0][1]
    keep_floor = max(10.0, 0.35 * best_score)
    kept = 0
    for label, score in scored:
        if score < keep_floor:
            continue
        keep[labels == label] = 255
        kept += 1
        if kept >= 3:
            break
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
    return keep


def _write_intensity_difference_images(base_dir: Path, base_name: str, debug: dict[str, np.ndarray]) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "difference": debug.get("intensity_difference"),
        "candidate": debug.get("difference_binary"),
        "roi": debug.get("difference_roi"),
        "overlay": debug.get("overlay"),
    }
    for suffix, image in mapping.items():
        if not isinstance(image, np.ndarray) or image.size == 0:
            continue
        cv2.imwrite(str(base_dir / f"{base_name}_{suffix}.png"), image)


def _resolve_worker_count(total_frames: int, requested: int) -> int:
    if total_frames <= 1:
        return 1
    hard_cap = 4
    env_cap = os.getenv("LSC_PC_MAX_WORKERS", "").strip()
    if env_cap:
        try:
            hard_cap = max(1, int(env_cap))
        except Exception:  # noqa: BLE001
            hard_cap = 4
    if int(requested) > 0:
        return max(1, min(int(requested), total_frames, hard_cap))
    cpu = os.cpu_count() or 4
    auto_workers = min(4, max(1, cpu))
    auto_workers = min(auto_workers, hard_cap)
    return max(1, min(total_frames, auto_workers))


def _process_scan_frame(
    *,
    idx: int,
    frame_entry: dict[str, Any],
    scan_json_path: Path,
    extraction_cfg: StripeExtractionConfig,
    options: PointCloudOptions,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    laser_plane: np.ndarray,
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
    stripe_cache_dir: Path,
    stripe_stage_dir: Path,
    removed_stage_dir: Path,
    intensity_difference_dir: Path,
    debug_dir: Optional[Path],
) -> dict[str, Any]:
    frame_index = int(frame_entry.get("frame_index", idx - 1))
    on_path, off_path = resolve_frame_paths(scan_json_path, frame_entry)
    if on_path is None or not on_path.exists():
        return {
            "order": idx,
            "status": "skipped",
            "report": {"frame_index": frame_index, "status": "skipped", "reason": "laser-on frame missing"},
            "points_world": None,
        }

    on_img = cv2.imread(str(on_path), cv2.IMREAD_COLOR)
    off_img = cv2.imread(str(off_path), cv2.IMREAD_COLOR) if off_path is not None and off_path.exists() else None
    if on_img is None:
        return {
            "order": idx,
            "status": "skipped",
            "report": {"frame_index": frame_index, "status": "skipped", "reason": "failed to decode on-frame"},
            "points_world": None,
        }

    points_uv, debug, metrics = extract_stripe_points(on_img, extraction_cfg, off_img)
    _write_intensity_difference_images(intensity_difference_dir, on_path.stem, debug)
    if options.save_stripe_debug:
        mask = debug.get("mask")
        _write_stripe_stage_images(
            base_name=on_path.stem,
            original_bgr=on_img,
            mask=mask if isinstance(mask, np.ndarray) else np.zeros_like(on_img[:, :, 0]),
            stripe_dir=stripe_stage_dir,
            removed_dir=removed_stage_dir,
        )
    if len(points_uv) < max(8, int(options.min_points_per_frame)):
        relaxed = StripeExtractionConfig.from_dict(extraction_cfg.to_dict())
        relaxed.threshold_scale = max(0.55, extraction_cfg.threshold_scale * 0.75)
        relaxed.min_component_area = max(20, int(extraction_cfg.min_component_area * 0.5))
        points_uv, debug, metrics = extract_stripe_points(on_img, relaxed, off_img)
        _write_intensity_difference_images(intensity_difference_dir, on_path.stem, debug)
        metrics["fallback_used"] = True
        metrics["fallback_threshold_scale"] = relaxed.threshold_scale
        metrics["fallback_min_component_area"] = relaxed.min_component_area
        if options.save_stripe_debug:
            mask = debug.get("mask")
            _write_stripe_stage_images(
                base_name=on_path.stem,
                original_bgr=on_img,
                mask=mask if isinstance(mask, np.ndarray) else np.zeros_like(on_img[:, :, 0]),
                stripe_dir=stripe_stage_dir,
                removed_dir=removed_stage_dir,
            )

    if len(points_uv) < max(8, int(options.min_points_per_frame)):
        if options.save_stripe_debug and debug_dir is not None:
            _save_debug_images(debug_dir, idx, debug)
        return {
            "order": idx,
            "status": "skipped",
            "report": {
                "frame_index": frame_index,
                "status": "skipped",
                "reason": "insufficient stripe points",
                "metrics": metrics,
            },
            "points_world": None,
        }

    np.save(str(stripe_cache_dir / f"frame_{idx:06d}.npy"), points_uv)
    if options.save_stripe_debug and debug_dir is not None:
        _save_debug_images(debug_dir, idx, debug)

    points_cam = _stripe_pixels_to_points_cam(
        stripe_points=points_uv.astype(np.float64),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        plane=laser_plane,
    )
    if points_cam.size == 0:
        return {
            "order": idx,
            "status": "skipped",
            "report": {
                "frame_index": frame_index,
                "status": "skipped",
                "reason": "triangulation produced zero points",
                "metrics": metrics,
            },
            "points_world": None,
        }

    if options.near_clip_mm > 0:
        points_cam = points_cam[np.linalg.norm(points_cam, axis=1) >= float(options.near_clip_mm)]
    if options.far_clip_mm > 0:
        points_cam = points_cam[np.linalg.norm(points_cam, axis=1) <= float(options.far_clip_mm)]
    if points_cam.size == 0:
        return {
            "order": idx,
            "status": "skipped",
            "report": {"frame_index": frame_index, "status": "skipped", "reason": "all points clipped", "metrics": metrics},
            "points_world": None,
        }

    theta_deg = float(frame_entry.get("angle_deg", 0.0) or 0.0)
    theta_rad = math.radians(theta_deg)
    if not options.flip_rotation_direction:
        theta_rad = -theta_rad
    points_world = _rotate_about_axis_points(points_cam, axis_point, axis_dir, theta_rad)
    if points_world.size == 0:
        return {
            "order": idx,
            "status": "skipped",
            "report": {"frame_index": frame_index, "status": "skipped", "reason": "axis transform failed", "metrics": metrics},
            "points_world": None,
        }

    points_world = _axis_radius_clip(points_world, axis_point, axis_dir, float(options.max_axis_radius_mm))
    if points_world.size == 0:
        return {
            "order": idx,
            "status": "skipped",
            "report": {
                "frame_index": frame_index,
                "status": "skipped",
                "reason": "axis radius clamp rejected frame points",
                "metrics": metrics,
            },
            "points_world": None,
        }

    return {
        "order": idx,
        "status": "ok",
        "points_world": points_world,
        "angle_deg": float(theta_deg),
        "report": {
            "frame_index": frame_index,
            "status": "ok",
            "points": int(points_world.shape[0]),
            "metrics": metrics,
            "on_image": str(on_path.name),
            "off_image": str(off_path.name) if off_path is not None else "",
            "angle_deg": float(theta_deg),
        },
    }


def generate_point_cloud(
    *,
    scan_json_path: Path,
    calibration_payload: dict[str, Any],
    options: PointCloudOptions,
    progress: Optional[ProgressFn] = None,
    cancel_token: Optional[Any] = None,
    partial_save_requested: Optional[Callable[[], bool]] = None,
) -> PointCloudResult:
    scan_data, scan_err = load_scan_data(scan_json_path)
    if scan_data is None:
        return PointCloudResult(False, scan_err)
    frames = scan_data.get("frame_list") or []
    if not isinstance(frames, list) or not frames:
        return PointCloudResult(False, "scan.json has empty frame list.")

    gpu_info = _gpu_runtime_info(force_refresh=True) if bool(getattr(options, "prefer_gpu", True)) else {
        "requested": "disabled",
        "backend": "cpu",
        "available": False,
        "used": False,
        "reason": "disabled_by_option",
    }

    camera_matrix, dist_coeffs, camera_err = _extract_camera(calibration_payload)
    if camera_matrix is None or dist_coeffs is None:
        return PointCloudResult(False, f"Invalid calibration camera: {camera_err}")

    laser_plane, laser_err = _extract_laser_plane(calibration_payload)
    if laser_plane is None:
        return PointCloudResult(False, f"Invalid calibration laser plane: {laser_err}")

    axis_point, axis_dir, axis_err = _extract_axis(calibration_payload)
    if axis_point is None or axis_dir is None:
        return PointCloudResult(False, f"Invalid calibration axis: {axis_err}")

    extraction_cfg = options.extraction_config
    final_dir = scan_json_path.parent / "output"
    temp_dir = scan_json_path.parent / "output__tmp"
    stage_root = temp_dir
    stripe_stage_dir = stage_root / "Laser_strip_Images"
    removed_stage_dir = stage_root / "Removed_Laser_strips_Images"
    intensity_difference_dir = stage_root / "intensity_difference"
    stage_root.mkdir(parents=True, exist_ok=True)
    stripe_stage_dir.mkdir(parents=True, exist_ok=True)
    removed_stage_dir.mkdir(parents=True, exist_ok=True)
    intensity_difference_dir.mkdir(parents=True, exist_ok=True)
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
    outputs_dir = temp_dir
    stripe_cache_dir = outputs_dir / "stripe_points"
    debug_dir = outputs_dir / "stripe_debug"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    stripe_cache_dir.mkdir(parents=True, exist_ok=True)
    if options.save_stripe_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    all_world_points: list[np.ndarray] = []
    per_frame_points: list[int] = []
    frame_reports: list[dict[str, Any]] = []
    total = len(frames)
    partial_requested = False
    cancellation_requested = False

    def _should_stop_partial() -> bool:
        try:
            return bool(partial_save_requested is not None and partial_save_requested())
        except Exception:  # noqa: BLE001
            return False

    def _should_cancel() -> bool:
        return bool(cancel_token is not None and getattr(cancel_token, "is_cancelled", False))

    workers = _resolve_worker_count(total, int(getattr(options, "max_workers", 0) or 0))
    if gpu_info.get("backend") == "cupy_cuda" and gpu_info.get("available"):
        workers = 1
    if progress is not None:
        progress(
            0,
            total,
            f"Starting 3D calculation with {workers} worker(s), gpu={gpu_info.get('backend', 'cpu')} ({gpu_info.get('reason', '-')})...",
        )

    ordered_results: list[dict[str, Any]] = []
    if workers <= 1:
        for idx, frame_entry in enumerate(frames, start=1):
            if _should_stop_partial():
                partial_requested = True
                break
            if _should_cancel():
                cancellation_requested = True
                break
            result = _process_scan_frame(
                idx=idx,
                frame_entry=frame_entry,
                scan_json_path=scan_json_path,
                extraction_cfg=extraction_cfg,
                options=options,
                camera_matrix=camera_matrix,
                dist_coeffs=dist_coeffs,
                laser_plane=laser_plane,
                axis_point=axis_point,
                axis_dir=axis_dir,
                stripe_cache_dir=stripe_cache_dir,
                stripe_stage_dir=stripe_stage_dir,
                removed_stage_dir=removed_stage_dir,
                intensity_difference_dir=intensity_difference_dir,
                debug_dir=debug_dir if options.save_stripe_debug else None,
            )
            ordered_results.append(result)
            if progress is not None:
                msg = f"[{idx}/{total}] {result.get('status', 'done')}"
                if result.get("status") == "ok" and isinstance(result.get("points_world"), np.ndarray):
                    msg = f"[{idx}/{total}] points={int(result['points_world'].shape[0])}"
                progress(idx, total, msg)
    else:
        pending: dict[Any, int] = {}
        next_idx = 1
        stop_submitting = False

        def _submit_one(executor: ThreadPoolExecutor, frame_idx: int) -> None:
            frame_entry = frames[frame_idx - 1]
            try:
                fut = executor.submit(
                    _process_scan_frame,
                    idx=frame_idx,
                    frame_entry=frame_entry,
                    scan_json_path=scan_json_path,
                    extraction_cfg=extraction_cfg,
                    options=options,
                    camera_matrix=camera_matrix,
                    dist_coeffs=dist_coeffs,
                    laser_plane=laser_plane,
                    axis_point=axis_point,
                    axis_dir=axis_dir,
                    stripe_cache_dir=stripe_cache_dir,
                    stripe_stage_dir=stripe_stage_dir,
                    removed_stage_dir=removed_stage_dir,
                    intensity_difference_dir=intensity_difference_dir,
                    debug_dir=debug_dir if options.save_stripe_debug else None,
                )
            except RuntimeError as exc:
                ordered_results.append(
                    {
                        "order": frame_idx,
                        "status": "skipped",
                        "report": {
                            "frame_index": int(frame_entry.get("frame_index", frame_idx - 1)),
                            "status": "skipped",
                            "reason": f"frame submission failed: {exc}",
                        },
                        "points_world": None,
                    }
                )
                return
            pending[fut] = frame_idx

        with ThreadPoolExecutor(max_workers=workers) as executor:
            while next_idx <= total and len(pending) < workers and not stop_submitting:
                _submit_one(executor, next_idx)
                next_idx += 1

            completed = 0
            while pending:
                if _should_stop_partial():
                    partial_requested = True
                    stop_submitting = True
                if _should_cancel():
                    cancellation_requested = True
                    stop_submitting = True
                done, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    completed += 1
                    idx = pending.pop(fut)
                    try:
                        result = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        frame_entry = frames[idx - 1] if 0 <= (idx - 1) < len(frames) else {}
                        result = {
                            "order": idx,
                            "status": "skipped",
                            "report": {
                                "frame_index": int(frame_entry.get("frame_index", idx - 1)),
                                "status": "skipped",
                                "reason": f"frame worker exception: {exc}",
                            },
                            "points_world": None,
                        }
                    ordered_results.append(result)
                    if progress is not None:
                        msg = f"[{completed}/{total}] processed frame {idx} ({result.get('status', 'done')})"
                        if result.get("status") == "ok" and isinstance(result.get("points_world"), np.ndarray):
                            msg = f"[{completed}/{total}] frame {idx} points={int(result['points_world'].shape[0])}"
                        progress(completed, total, msg)

                    if next_idx <= total and not stop_submitting:
                        _submit_one(executor, next_idx)
                        next_idx += 1

            if not stop_submitting:
                if _should_stop_partial():
                    partial_requested = True
                elif _should_cancel():
                    cancellation_requested = True

    ordered_results.sort(key=lambda row: int(row.get("order", 0)))
    registration_info: dict[str, Any] = {"enabled": False, "applied_frames": 0}
    if bool(getattr(options, "enable_profile_registration_refine", True)):
        ordered_results, registration_info = _refine_profile_registration(
            ordered_results=ordered_results,
            axis_point=axis_point,
            axis_dir=axis_dir,
            options=options,
        )
    for row in ordered_results:
        report_row = row.get("report")
        if isinstance(report_row, dict):
            frame_reports.append(report_row)
        pts = row.get("points_world")
        if isinstance(pts, np.ndarray) and pts.size > 0:
            all_world_points.append(pts)
            per_frame_points.append(int(pts.shape[0]))

    if not all_world_points:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if partial_requested:
            return PointCloudResult(False, "Partial save requested, but no triangulated points were available yet.", partial_saved=False)
        if cancellation_requested:
            return PointCloudResult(False, "Point cloud computation cancelled before any valid points were triangulated.", partial_saved=False)
        return PointCloudResult(False, "No valid stripe points were triangulated.")

    points = np.vstack(all_world_points)
    pre_axis_total = int(points.shape[0])
    points = _axis_radius_clip(points, axis_point, axis_dir, float(options.max_axis_radius_mm))
    after_axis_clip = int(points.shape[0])
    before_filter = after_axis_clip
    turntable_info: dict[str, Any] = {}
    if options.enable_turntable_plane_filter and points.shape[0] >= 200:
        points, turntable_info = _remove_turntable_plane_points(
            points=points,
            axis_point=axis_point,
            axis_dir=axis_dir,
            margin_mm=float(options.turntable_plane_margin_mm),
            axis_radius_mm=float(options.max_axis_radius_mm),
        )
        if points.size == 0:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return PointCloudResult(False, "All points removed by turntable plane filtering.")
    after_turntable = int(points.shape[0])

    bg_info: dict[str, Any] = {"enabled": bool(options.enable_background_density_filter)}
    if options.enable_background_density_filter and points.shape[0] >= 200:
        points, bg_info = _background_density_filter(
            points=points,
            voxel_mm=float(options.background_voxel_mm),
            min_points_per_voxel=max(1, int(options.background_min_points_per_voxel)),
            min_neighbor_voxels=max(0, int(options.background_min_neighbor_voxels)),
        )
        if points.size == 0:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return PointCloudResult(False, "All points removed by background density filtering.")
    after_bg = int(points.shape[0])

    points = _radius_outlier_filter(points)
    after_radius = int(points.shape[0])
    if options.voxel_size_mm > 0:
        points = _voxel_downsample(points, options.voxel_size_mm)
    after_voxel = int(points.shape[0])
    if points.size == 0:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return PointCloudResult(False, "All points removed by filtering.")

    axis_consistency = _axis_consistency_metrics(points, axis_point, axis_dir)

    ply_path = outputs_dir / "point_cloud.ply"
    xyz_path = outputs_dir / "point_cloud.xyz"
    report_path = outputs_dir / "report.json"
    _write_binary_ply(points, ply_path)
    if options.export_xyz:
        _write_xyz(points, xyz_path)

    report = {
        "frames_total": int(total),
        "frames_processed": int(len(frame_reports)),
        "frames_ok": int(sum(1 for row in frame_reports if row.get("status") == "ok")),
        "frames_skipped": int(sum(1 for row in frame_reports if row.get("status") != "ok")),
        "points_per_frame": {
            "avg": float(np.mean(per_frame_points)) if per_frame_points else 0.0,
            "min": int(min(per_frame_points)) if per_frame_points else 0,
            "max": int(max(per_frame_points)) if per_frame_points else 0,
        },
        "points_total": int(points.shape[0]),
        "filtering": {
            "axis_radius_clip": {
                "diameter_mm": float(options.max_axis_radius_mm) * 2.0,
                "radius_mm": float(options.max_axis_radius_mm),
                "before": int(pre_axis_total),
                "after": int(after_axis_clip),
                "removed": int(pre_axis_total - after_axis_clip),
            },
            "before_filter": before_filter,
            "after_turntable_filter": after_turntable,
            "after_background_filter": after_bg,
            "after_radius_filter": after_radius,
            "after_voxel_filter": after_voxel,
            "voxel_size_mm": float(options.voxel_size_mm),
            "max_axis_radius_mm": float(options.max_axis_radius_mm),
            "turntable_plane_filter": turntable_info,
            "background_density_filter": bg_info,
        },
        "extraction_config": extraction_cfg.to_dict(),
        "rotation_direction_flipped": bool(options.flip_rotation_direction),
        "gpu_runtime": gpu_info,
        "partial_saved": bool(partial_requested),
        "cancelled": bool(cancellation_requested),
        "registration_refinement": registration_info,
        "axis_consistency": axis_consistency,
        "frame_reports": frame_reports,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if options.delete_raw_images_after_export:
        images_dir = scan_json_path.parent / "images"
        for file_path in images_dir.rglob("*"):
            if file_path.is_file():
                file_path.unlink(missing_ok=True)

    if cancellation_requested and not partial_requested:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return PointCloudResult(False, "Point cloud computation cancelled.", report=report, partial_saved=False)

    target_dir = _next_partial_output_dir(scan_json_path.parent) if partial_requested else final_dir
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    try:
        temp_dir.rename(target_dir)
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(str(temp_dir), str(target_dir))

    if partial_requested:
        return PointCloudResult(
            True,
            f"Partial point cloud saved to {target_dir.name}.",
            outputs_dir=target_dir,
            report=report,
            partial_saved=True,
        )
    return PointCloudResult(True, "Point cloud generated successfully.", outputs_dir=target_dir, report=report)


def _sample_points_uniform(points: np.ndarray, max_points: int) -> np.ndarray:
    if points.size == 0 or points.shape[0] <= max_points:
        return points
    count = max(8, int(max_points))
    idx = np.linspace(0, points.shape[0] - 1, num=count, dtype=np.int32)
    return points[idx]


def _nn_trimmed_cost(src: np.ndarray, ref: np.ndarray) -> float:
    if src.size == 0 or ref.size == 0:
        return float("inf")
    mins: list[np.ndarray] = []
    chunk = 48
    for start in range(0, src.shape[0], chunk):
        block = src[start : start + chunk]
        diff = block[:, None, :] - ref[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        mins.append(np.sqrt(np.min(dist2, axis=1)))
    if not mins:
        return float("inf")
    nn = np.concatenate(mins, axis=0)
    if nn.size == 0:
        return float("inf")
    cutoff = float(np.percentile(nn, 85.0))
    kept = nn[nn <= cutoff]
    if kept.size == 0:
        kept = nn
    return float(np.mean(kept))


def _search_registration_delta_deg(
    *,
    points_world: np.ndarray,
    ref_points: np.ndarray,
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
    search_deg: float,
) -> tuple[float, float, float]:
    sampled = _sample_points_uniform(points_world, 96)
    baseline = _nn_trimmed_cost(sampled, ref_points)
    best_deg = 0.0
    best_cost = baseline
    if not math.isfinite(baseline):
        return 0.0, baseline, baseline

    def _eval(delta_deg: float) -> float:
        rotated = _rotate_about_axis_points(sampled, axis_point, axis_dir, math.radians(delta_deg))
        return _nn_trimmed_cost(rotated, ref_points)

    coarse = np.linspace(-search_deg, search_deg, num=11, dtype=np.float64)
    for delta in coarse:
        cost = _eval(float(delta))
        if cost < best_cost:
            best_cost = cost
            best_deg = float(delta)

    fine_span = max(0.12, search_deg * 0.32)
    fine = np.linspace(best_deg - fine_span, best_deg + fine_span, num=9, dtype=np.float64)
    for delta in fine:
        cost = _eval(float(delta))
        if cost < best_cost:
            best_cost = cost
            best_deg = float(delta)

    ultra_span = max(0.04, fine_span * 0.35)
    ultra = np.linspace(best_deg - ultra_span, best_deg + ultra_span, num=7, dtype=np.float64)
    for delta in ultra:
        cost = _eval(float(delta))
        if cost < best_cost:
            best_cost = cost
            best_deg = float(delta)

    return float(best_deg), float(baseline), float(best_cost)


def _refine_profile_registration(
    *,
    ordered_results: list[dict[str, Any]],
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
    options: PointCloudOptions,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ok_rows = [row for row in ordered_results if row.get("status") == "ok" and isinstance(row.get("points_world"), np.ndarray)]
    if len(ok_rows) < 2:
        return ordered_results, {"enabled": True, "status": "insufficient_frames", "applied_frames": 0}

    angle_steps: list[float] = []
    prev_angle: Optional[float] = None
    for row in ok_rows:
        angle = float(row.get("angle_deg", ((row.get("report") or {}).get("angle_deg", 0.0)) or 0.0))
        if prev_angle is not None:
            delta = abs(angle - prev_angle)
            if delta > 1e-6:
                angle_steps.append(delta)
        prev_angle = angle
    nominal_step_deg = float(np.median(angle_steps)) if angle_steps else 0.45
    search_deg = max(0.35, nominal_step_deg * max(1.25, float(getattr(options, "registration_search_factor", 2.5))))
    frame_window = max(1, int(getattr(options, "registration_window_frames", 3) or 3))
    max_points = max(32, int(getattr(options, "registration_max_points_per_frame", 144) or 144))
    min_improvement = max(0.05, float(getattr(options, "registration_min_improvement_mm", 0.25) or 0.25))

    reference_bank: list[np.ndarray] = []
    applied = 0
    skipped = 0
    total_delta = 0.0
    max_abs_delta = 0.0

    for row in ordered_results:
        points = row.get("points_world")
        if row.get("status") != "ok" or not isinstance(points, np.ndarray) or points.size == 0:
            continue
        sampled_current = _sample_points_uniform(points, max_points)
        report = row.get("report")
        if not isinstance(report, dict):
            report = {}
            row["report"] = report

        if not reference_bank:
            report["registration_refinement"] = {
                "status": "seed_frame",
                "delta_deg": 0.0,
            }
            reference_bank.append(sampled_current)
            continue

        ref_points = np.vstack(reference_bank)
        best_deg, baseline_cost, refined_cost = _search_registration_delta_deg(
            points_world=sampled_current,
            ref_points=ref_points,
            axis_point=axis_point,
            axis_dir=axis_dir,
            search_deg=search_deg,
        )
        improvement = baseline_cost - refined_cost
        apply_delta = math.isfinite(refined_cost) and (improvement >= min_improvement) and (abs(best_deg) > 1e-4)
        if apply_delta:
            row["points_world"] = _rotate_about_axis_points(points, axis_point, axis_dir, math.radians(best_deg))
            sampled_current = _rotate_about_axis_points(sampled_current, axis_point, axis_dir, math.radians(best_deg))
            applied += 1
            total_delta += best_deg
            max_abs_delta = max(max_abs_delta, abs(best_deg))
            status = "applied"
        else:
            skipped += 1
            best_deg = 0.0
            refined_cost = baseline_cost
            status = "skipped"

        report["registration_refinement"] = {
            "status": status,
            "delta_deg": float(best_deg),
            "baseline_cost_mm": float(baseline_cost) if math.isfinite(baseline_cost) else None,
            "refined_cost_mm": float(refined_cost) if math.isfinite(refined_cost) else None,
            "improvement_mm": float(improvement) if math.isfinite(improvement) else None,
            "search_deg": float(search_deg),
        }
        reference_bank.append(sampled_current)
        if len(reference_bank) > frame_window:
            reference_bank.pop(0)

    info = {
        "enabled": True,
        "status": "ok",
        "nominal_step_deg": float(nominal_step_deg),
        "search_deg": float(search_deg),
        "window_frames": int(frame_window),
        "max_points_per_frame": int(max_points),
        "applied_frames": int(applied),
        "skipped_frames": int(skipped),
        "mean_applied_delta_deg": float(total_delta / applied) if applied else 0.0,
        "max_abs_applied_delta_deg": float(max_abs_delta),
    }
    return ordered_results, info


def _axis_consistency_metrics(points: np.ndarray, axis_point: np.ndarray, axis_dir: np.ndarray) -> dict[str, Any]:
    if points.size == 0:
        return {"status": "empty"}
    axis_u = axis_dir / max(np.linalg.norm(axis_dir), 1e-12)
    vec = points - axis_point[None, :]
    proj = np.sum(vec * axis_u[None, :], axis=1)
    closest = axis_point[None, :] + proj[:, None] * axis_u[None, :]
    radial = np.linalg.norm(points - closest, axis=1)
    if radial.size < 8:
        return {"status": "insufficient_points"}
    design = np.column_stack([proj, np.ones_like(proj)])
    slope, intercept = np.linalg.lstsq(design, radial, rcond=None)[0]
    corr = np.corrcoef(proj, radial)[0, 1] if radial.size >= 3 else float("nan")
    suspicious = abs(float(slope)) >= 0.18
    return {
        "status": "ok",
        "radius_mm_percentiles": [float(v) for v in np.percentile(radial, [1.0, 50.0, 99.0])],
        "axis_coord_mm_percentiles": [float(v) for v in np.percentile(proj, [1.0, 50.0, 99.0])],
        "radius_vs_axis_slope_mm_per_mm": float(slope),
        "radius_vs_axis_intercept_mm": float(intercept),
        "radius_vs_axis_corr": float(corr) if math.isfinite(float(corr)) else None,
        "suspicious_conical_bias": bool(suspicious),
        "warning": (
            "Radius changes strongly along the fitted axis; check axis calibration, rotation direction, "
            "motor angle accuracy, and stripe registration."
            if suspicious
            else ""
        ),
    }


def _resolve_rel_or_name(images_dir: Path, value: str) -> Optional[Path]:
    text = value.strip()
    if not text:
        return None
    as_path = Path(text)
    if as_path.is_absolute():
        return as_path
    candidate = images_dir / text
    if candidate.exists():
        return candidate
    candidate2 = images_dir / as_path.name
    if candidate2.exists():
        return candidate2
    return candidate


def _build_roi_mask(width: int, height: int, cfg: StripeExtractionConfig) -> np.ndarray:
    mask = np.ones((height, width), dtype=np.uint8) * 255
    top = int(height * np.clip(cfg.top_ignore_frac, 0.0, 0.95))
    bottom = int(height * np.clip(cfg.bottom_ignore_frac, 0.0, 0.95))
    left = int(width * np.clip(cfg.left_ignore_frac, 0.0, 0.95))
    right = int(width * np.clip(cfg.right_ignore_frac, 0.0, 0.95))
    if top > 0:
        mask[:top, :] = 0
    if bottom > 0:
        mask[max(0, height - bottom) :, :] = 0
    if left > 0:
        mask[:, :left] = 0
    if right > 0:
        mask[:, max(0, width - right) :] = 0

    if cfg.roi_polygon and len(cfg.roi_polygon) >= 3:
        poly_mask = np.zeros((height, width), dtype=np.uint8)
        poly = np.asarray(cfg.roi_polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(poly_mask, [poly], 255)
        mask = cv2.bitwise_and(mask, poly_mask)
    return mask


def _select_best_component(mask: np.ndarray, min_area: int, width: int, height: int) -> tuple[np.ndarray, Optional[dict[str, Any]]]:
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_label = -1
    best_score = -1e9
    best_info: Optional[dict[str, Any]] = None

    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys, xs = np.where(labels == label)
        if xs.size == 0:
            continue
        span_x = int(xs.max() - xs.min() + 1)
        span_y = int(ys.max() - ys.min() + 1)
        dominant_span = max(span_x, span_y)
        if dominant_span < 10:
            continue
        row_count = len(np.unique(ys))
        continuity = float(row_count) / max(1.0, float(span_y))
        width_est = float(area) / max(1.0, float(row_count))
        center_x = float(xs.mean())
        center_proximity = 1.0 - abs(center_x - (width * 0.5)) / max(1.0, (width * 0.5))
        span_score = float(span_y) / max(1.0, float(height))
        area_score = min(1.0, float(area) / max(1.0, float(width * height * 0.03)))
        thin_penalty = min(1.0, width_est / 20.0)
        score = (2.5 * continuity) + (1.2 * span_score) + (0.4 * center_proximity) + (0.5 * area_score) - (0.8 * thin_penalty)

        if score > best_score:
            best_score = score
            best_label = label
            best_info = {
                "label": label,
                "score": score,
                "area": area,
                "continuity": continuity,
                "span_x": span_x,
                "span_y": span_y,
                "width_est": width_est,
            }

    selected = np.zeros_like(mask, dtype=np.uint8)
    if best_label > 0:
        selected[labels == best_label] = 255
    return selected, best_info


def _centerline_from_component(
    *,
    selected_mask: np.ndarray,
    intensity_map: np.ndarray,
    jump_threshold_px: float,
    smooth_window: int,
) -> list[tuple[float, float]]:
    ys, xs = np.where(selected_mask > 0)
    if xs.size == 0:
        return []

    span_x = int(xs.max() - xs.min() + 1)
    span_y = int(ys.max() - ys.min() + 1)
    row_mode = span_y >= span_x
    points: list[tuple[float, float]] = []

    if row_mode:
        for y in sorted(set(int(v) for v in ys)):
            row_x = np.where(selected_mask[y] > 0)[0]
            if row_x.size < 2:
                continue
            weights = intensity_map[y, row_x].astype(np.float64) + 1.0
            x_centroid = float(np.sum(row_x * weights) / max(1e-9, np.sum(weights)))
            points.append((x_centroid, float(y)))
    else:
        for x in sorted(set(int(v) for v in xs)):
            col_y = np.where(selected_mask[:, x] > 0)[0]
            if col_y.size < 2:
                continue
            weights = intensity_map[col_y, x].astype(np.float64) + 1.0
            y_centroid = float(np.sum(col_y * weights) / max(1e-9, np.sum(weights)))
            points.append((float(x), y_centroid))

    if len(points) < 3:
        return points

    points_np = np.asarray(points, dtype=np.float64)
    if row_mode:
        points_np[:, 0] = _median_smooth_1d(points_np[:, 0], smooth_window)
        secondary = points_np[:, 0]
    else:
        points_np[:, 1] = _median_smooth_1d(points_np[:, 1], smooth_window)
        secondary = points_np[:, 1]

    filtered = [points_np[0]]
    for idx in range(1, points_np.shape[0]):
        if abs(float(secondary[idx]) - float(secondary[idx - 1])) <= max(1.0, jump_threshold_px):
            filtered.append(points_np[idx])
    if not filtered:
        return []
    out = np.asarray(filtered, dtype=np.float64)
    return [(float(x), float(y)) for x, y in out]


def _reduce_points_to_polyline(
    *,
    points_uv: np.ndarray,
    score_map: np.ndarray,
    jump_threshold_px: float,
    smooth_window: int,
) -> list[tuple[float, float]]:
    if points_uv is None or points_uv.size == 0:
        return []
    h, w = score_map.shape[:2]
    pts = np.asarray(points_uv, dtype=np.float32).reshape(-1, 2)
    xi = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, h - 1)
    span_x = int(np.max(xi) - np.min(xi) + 1) if xi.size else 0
    span_y = int(np.max(yi) - np.min(yi) + 1) if yi.size else 0
    row_mode = span_y >= span_x

    points: list[tuple[float, float]] = []
    if row_mode:
        for y in sorted(set(int(v) for v in yi)):
            idx = np.where(yi == y)[0]
            if idx.size == 0:
                continue
            xs = pts[idx, 0].astype(np.float64)
            wgt = np.maximum(score_map[y, np.clip(np.round(xs).astype(np.int32), 0, w - 1)].astype(np.float64), 1e-4)
            cx = float(np.sum(xs * wgt) / max(1e-9, np.sum(wgt)))
            points.append((cx, float(y)))
    else:
        for x in sorted(set(int(v) for v in xi)):
            idx = np.where(xi == x)[0]
            if idx.size == 0:
                continue
            ys = pts[idx, 1].astype(np.float64)
            wgt = np.maximum(score_map[np.clip(np.round(ys).astype(np.int32), 0, h - 1), x].astype(np.float64), 1e-4)
            cy = float(np.sum(ys * wgt) / max(1e-9, np.sum(wgt)))
            points.append((float(x), cy))

    if len(points) < 3:
        return points
    points_np = np.asarray(points, dtype=np.float64)
    if row_mode:
        points_np[:, 0] = _median_smooth_1d(points_np[:, 0], smooth_window)
        secondary = points_np[:, 0]
    else:
        points_np[:, 1] = _median_smooth_1d(points_np[:, 1], smooth_window)
        secondary = points_np[:, 1]

    filtered = [points_np[0]]
    for idx in range(1, points_np.shape[0]):
        if abs(float(secondary[idx]) - float(secondary[idx - 1])) <= max(1.0, jump_threshold_px):
            filtered.append(points_np[idx])
    if not filtered:
        return []
    out = np.asarray(filtered, dtype=np.float64)
    return [(float(x), float(y)) for x, y in out]


def _median_smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    k = max(1, int(window))
    if k % 2 == 0:
        k += 1
    if values.size < k or k <= 1:
        return values.copy()
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    out = np.empty_like(values)
    for i in range(values.size):
        out[i] = float(np.median(padded[i : i + k]))
    return out


def _ld_robust_normalize(arr: np.ndarray, low_q: float = 1.0, high_q: float = 99.0) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    lo = float(np.percentile(a, low_q))
    hi = float(np.percentile(a, high_q))
    if hi <= lo + 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _ld_compute_laser_likelihood(
    *,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    optional_reference_bgr: Optional[np.ndarray],
) -> np.ndarray:
    f = image_bgr.astype(np.float32) / 255.0
    b = f[:, :, 0]
    g = f[:, :, 1]
    r = f[:, :, 2]
    redness = np.maximum(r - np.maximum(g, b), 0.0)
    red_ratio = r / (r + g + b + 1e-6)
    red_diff = np.maximum(r - 0.5 * (g + b), 0.0)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    dist_red = np.minimum(np.abs(hue), np.abs(180.0 - hue))
    hue_soft = np.exp(-0.5 * (dist_red / 12.0) ** 2).astype(np.float32)
    sat_soft = 0.4 + 0.6 * sat
    hsv_prior = hue_soft * sat_soft
    base = (
        (0.34 * _ld_robust_normalize(redness))
        + (0.24 * _ld_robust_normalize(red_ratio))
        + (0.22 * _ld_robust_normalize(red_diff))
        + (0.15 * _ld_robust_normalize(hsv_prior))
        + (0.05 * _ld_robust_normalize(val))
    )
    likelihood = base

    if optional_reference_bgr is not None and optional_reference_bgr.shape == image_bgr.shape:
        ref_f = optional_reference_bgr.astype(np.float32) / 255.0
        dr = np.maximum(r - ref_f[:, :, 2], 0.0)
        dg = np.maximum(g - ref_f[:, :, 1], 0.0)
        db = np.maximum(b - ref_f[:, :, 0], 0.0)
        diff_red = np.maximum(dr - np.maximum(dg, db), 0.0)
        diff_ratio = dr / (dr + dg + db + 1e-6)
        diff_mix = (0.7 * _ld_robust_normalize(diff_red)) + (0.3 * _ld_robust_normalize(diff_ratio))
        likelihood = (0.55 * base) + (0.45 * diff_mix)

    likelihood = cv2.GaussianBlur(np.clip(likelihood, 0.0, 1.0).astype(np.float32), (0, 0), 0.8)
    if roi_mask is not None and roi_mask.size == likelihood.size:
        likelihood = likelihood * (roi_mask > 0).astype(np.float32)
    return np.clip(likelihood, 0.0, 1.0).astype(np.float32, copy=False)


def _ld_hessian_ridge_response(likelihood: np.ndarray, sigma: float) -> np.ndarray:
    blur = cv2.GaussianBlur(likelihood, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    ix = float(sigma) * cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    iy = float(sigma) * cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    ixx = float(sigma * sigma) * cv2.Sobel(blur, cv2.CV_32F, 2, 0, ksize=3)
    iyy = float(sigma * sigma) * cv2.Sobel(blur, cv2.CV_32F, 0, 2, ksize=3)
    ixy = float(sigma * sigma) * cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=3)

    tr = ixx + iyy
    df = ixx - iyy
    root = np.sqrt(np.maximum(df * df + 4.0 * ixy * ixy, 0.0))
    l1 = 0.5 * (tr + root)
    l2 = 0.5 * (tr - root)
    ln = np.where(np.abs(l1) >= np.abs(l2), l1, l2)

    nx = ixy
    ny = ln - ixx
    n_norm = np.sqrt(nx * nx + ny * ny) + 1e-8
    nx = nx / n_norm
    ny = ny / n_norm
    bad = n_norm < 1e-6
    if np.any(bad):
        nx2 = ln - iyy
        ny2 = ixy
        n2 = np.sqrt(nx2 * nx2 + ny2 * ny2) + 1e-8
        nx = np.where(bad, nx2 / n2, nx)
        ny = np.where(bad, ny2 / n2, ny)

    d1 = (ix * nx) + (iy * ny)
    d2 = (nx * nx * ixx) + (2.0 * nx * ny * ixy) + (ny * ny * iyy)
    t = -d1 / (d2 + 1e-8)
    ridge = np.maximum(-ln, 0.0)
    ridge = ridge * (d2 < 0.0) * (np.abs(t) <= 0.6)

    h, w = likelihood.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x_p = (xx + nx).astype(np.float32)
    map_y_p = (yy + ny).astype(np.float32)
    map_x_m = (xx - nx).astype(np.float32)
    map_y_m = (yy - ny).astype(np.float32)
    p = cv2.remap(ridge, map_x_p, map_y_p, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.remap(ridge, map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    nms = (ridge >= p) & (ridge > m) & (ridge > 0.0)
    return (ridge * nms).astype(np.float32)


def _ld_multiscale_ridge(likelihood: np.ndarray, scales: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    best_resp = np.zeros_like(likelihood, dtype=np.float32)
    best_sigma = np.zeros_like(likelihood, dtype=np.float32)
    for sigma in scales:
        resp = _ld_hessian_ridge_response(likelihood, sigma)
        update = resp > best_resp
        best_resp[update] = resp[update]
        best_sigma[update] = float(sigma)
    return best_resp, best_sigma


def _ld_threshold_ridge_response(resp: np.ndarray, *, threshold_scale: float, otsu_floor: int) -> np.ndarray:
    if not np.any(resp > 0):
        return np.zeros_like(resp, dtype=np.uint8)
    resp_u8 = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t_otsu, _ = cv2.threshold(resp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    scaled = int(round(float(t_otsu) * float(np.clip(threshold_scale, 0.65, 1.35))))
    t = max(int(otsu_floor), scaled)
    return (resp_u8 >= t).astype(np.uint8) * 255


def _ld_keep_best_component(centerline: np.ndarray, response: np.ndarray) -> np.ndarray:
    cl = centerline.astype(np.uint8)
    if not np.any(cl > 0):
        return np.zeros_like(cl, dtype=np.uint8)

    linked = cv2.dilate(cl, np.ones((3, 3), np.uint8), iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((linked > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return (cl > 0).astype(np.uint8) * 255

    best_label = 0
    best_score = -1.0
    for lbl in range(1, count):
        comp = labels == lbl
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        integrated = float(response[comp].sum())
        score = integrated + (0.5 * area)
        if score > best_score:
            best_score = score
            best_label = lbl
    keep = (labels == best_label) & (cl > 0)
    return keep.astype(np.uint8) * 255


def _ld_centerline_to_band(centerline: np.ndarray, sigma_map: np.ndarray) -> np.ndarray:
    cl = centerline.astype(np.uint8)
    if not np.any(cl > 0):
        return np.zeros_like(cl, dtype=np.uint8)
    sigmas = sigma_map[cl > 0]
    radius = 2 if sigmas.size == 0 else int(np.clip(np.round(float(np.median(sigmas)) * 1.6), 1, 5))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    band = cv2.dilate(cl, kernel, iterations=1)
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    return (band > 0).astype(np.uint8) * 255


def _extract_stripe_points_line_detection(
    *,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    config: StripeExtractionConfig,
    optional_reference_bgr: Optional[np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    h, w = image_bgr.shape[:2]
    success_min = max(8, int(config.min_component_area // 10))
    empty = np.zeros((h, w), dtype=np.uint8)
    debug: dict[str, np.ndarray] = {
        "mask_raw": empty.copy(),
        "mask_clean": empty.copy(),
        "selected": empty.copy(),
        "response": empty.copy(),
        "mask": empty.copy(),
        "overlay": image_bgr.copy(),
        "seed": empty.copy(),
        "roi": roi_mask.copy(),
    }
    likelihood = _ld_compute_laser_likelihood(
        image_bgr=image_bgr,
        roi_mask=roi_mask,
        optional_reference_bgr=optional_reference_bgr,
    )
    if not np.any((roi_mask > 0) & (likelihood > 0.0)):
        return np.empty((0, 2), dtype=np.float32), debug, {
            "success": False,
            "reason": "line-detection likelihood empty in ROI",
        }

    best_resp, best_sigma = _ld_multiscale_ridge(likelihood, scales=(1.0, 1.5, 2.0, 2.5))
    centerline_seed = _ld_threshold_ridge_response(
        best_resp,
        threshold_scale=float(config.threshold_scale),
        otsu_floor=max(12, int(config.threshold_value)),
    )
    centerline_seed = cv2.bitwise_and(centerline_seed, roi_mask)
    centerline_seed = _ld_keep_best_component(centerline_seed, best_resp)
    if not np.any(centerline_seed > 0):
        debug["response"] = (np.clip(best_resp, 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.empty((0, 2), dtype=np.float32), debug, {
            "success": False,
            "reason": "line-detection center seed not found",
        }

    wide_roi = _ld_centerline_to_band(centerline_seed, best_sigma)
    wide_roi = cv2.bitwise_and(wide_roi, roi_mask)
    if not np.any(wide_roi > 0):
        debug["response"] = (np.clip(best_resp, 0.0, 1.0) * 255.0).astype(np.uint8)
        debug["seed"] = centerline_seed
        return np.empty((0, 2), dtype=np.float32), debug, {
            "success": False,
            "reason": "line-detection wide ROI empty",
        }

    center_cfg = default_centerline_config()
    center_cfg["max_jump_per_row"] = max(4.0, float(config.jump_threshold_px))
    center_cfg["tracking_penalty"] = 0.22
    center_cfg["max_gap_interpolate"] = max(4, int(round(max(1, int(config.smooth_window)) * 2)))
    center_cfg["band_half_width"] = max(1, min(4, int(round(max(1.0, float(config.line_keep_distance) * 0.5)))))
    points, center_mask, band_mask, center_metrics = centerline_from_roi(
        image_bgr=image_bgr,
        roi_mask=wide_roi,
        config=center_cfg,
        likelihood_map=likelihood,
    )
    final_mask = cv2.bitwise_and(band_mask, roi_mask)
    points_uv = (
        np.asarray([[float(p["x"]), float(p["y"])] for p in points], dtype=np.float32)
        if points
        else np.empty((0, 2), dtype=np.float32)
    )
    if points_uv.shape[0] > 0:
        px = np.clip(np.round(points_uv[:, 0]).astype(np.int32), 0, w - 1)
        py = np.clip(np.round(points_uv[:, 1]).astype(np.int32), 0, h - 1)
        keep = final_mask[py, px] > 0
        points_uv = points_uv[keep]

    overlay = image_bgr.copy()
    contours, _ = cv2.findContours((wide_roi > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay, contours, -1, (255, 0, 255), 1)
    overlay[center_mask > 0] = (0, 255, 0)
    tint = overlay.copy()
    tint[final_mask > 0] = (0, 255, 255)
    overlay = cv2.addWeighted(overlay, 0.86, tint, 0.14, 0.0)

    debug = {
        "mask_raw": centerline_seed,
        "mask_clean": wide_roi,
        "selected": center_mask,
        "response": (np.clip(best_resp, 0.0, 1.0) * 255.0).astype(np.uint8),
        "mask": final_mask,
        "overlay": overlay,
        "seed": centerline_seed,
        "roi": roi_mask,
        "likelihood": (np.clip(likelihood, 0.0, 1.0) * 255.0).astype(np.uint8),
    }
    metrics: dict[str, Any] = {
        "success": bool(points_uv.shape[0] >= success_min),
        "reason": "" if points_uv.shape[0] >= success_min else "line-detection centerline too short",
        "num_points": int(points_uv.shape[0]),
        "success_min_points": int(success_min),
        "refinement": "line_detection_centerline_from_wide_roi",
        "seed_pixels": int(np.count_nonzero(centerline_seed)),
        "wide_roi_pixels": int(np.count_nonzero(wide_roi)),
        "mask_pixels": int(np.count_nonzero(final_mask)),
        "rows_processed": int(center_metrics.get("rows_processed", 0)),
        "valid_points": int(center_metrics.get("valid_points", int(points_uv.shape[0]))),
        "gaps_filled": int(center_metrics.get("gaps_filled", 0)),
    }
    return points_uv.astype(np.float32), debug, metrics


def _build_scan_red_map(
    *,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    config: StripeExtractionConfig,
    optional_reference_bgr: Optional[np.ndarray],
    percentile: float,
) -> tuple[np.ndarray, np.ndarray]:
    b = image_bgr[:, :, 0].astype(np.float32)
    g = image_bgr[:, :, 1].astype(np.float32)
    r = image_bgr[:, :, 2].astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    roi_bool = roi_mask > 0
    hue_red = (hue <= 20) | (hue >= 158)
    hue_red_loose = (hue <= 30) | (hue >= 148)

    if optional_reference_bgr is not None and optional_reference_bgr.shape == image_bgr.shape:
        ref = optional_reference_bgr.astype(np.float32)
        rb = np.maximum(r - ref[:, :, 2], 0.0)
        gb = np.maximum(g - ref[:, :, 1], 0.0)
        bb = np.maximum(b - ref[:, :, 0], 0.0)
        red_like = np.maximum(rb - np.maximum(gb, bb), 0.0)
        rb_ratio = rb / np.maximum(np.maximum(gb, bb), 1.0)
        val_ref = cv2.cvtColor(optional_reference_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
        val_delta = np.maximum(val - val_ref, 0.0)
        local_values = red_like[roi_bool]
        thr = float(np.percentile(local_values, np.clip(percentile, 80.0, 99.8))) if local_values.size else float(config.dual_red_diff_min)
        thr = max(float(config.dual_red_diff_min), thr * float(config.threshold_scale))
        strong_red = (
            (red_like >= thr)
            & (rb >= float(config.red_dom_floor))
            & (rb_ratio >= 1.02)
            & (sat >= 12.0)
            & hue_red
            & roi_bool
        )
        vr = val_delta[roi_bool]
        vthr = float(np.percentile(vr, 86.0)) if vr.size else 0.0
        white_core = (
            (val_delta >= max(12.0, vthr * 0.85))
            & (rb >= (gb - 4.0))
            & (rb >= (bb - 4.0))
            & hue_red_loose
            & roi_bool
        )
        red_support = cv2.dilate((strong_red.astype(np.uint8) * 255), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        color_mask = (strong_red | (white_core & red_support)).astype(np.uint8) * 255
        red_map = red_like
    else:
        red_dom = np.maximum(r - np.maximum(g, b), 0.0)
        red_ratio = r / np.maximum(np.maximum(g, b), 1.0)
        tint = r - (0.5 * (g + b))
        local_values = red_dom[roi_bool]
        thr = float(np.percentile(local_values, np.clip(percentile, 80.0, 99.8))) if local_values.size else float(config.red_dom_floor)
        thr = max(float(config.red_dom_floor), thr * float(config.threshold_scale))
        strong_red = (
            (red_dom >= thr)
            & (red_ratio >= 1.02)
            & (sat >= 12.0)
            & (val >= 15.0)
            & hue_red
            & roi_bool
        )
        v_vals = val[roi_bool]
        vthr = float(np.percentile(v_vals, 86.0)) if v_vals.size else 0.0
        white_core = (
            (val >= max(165.0, vthr))
            & (tint >= 0.0)
            & (r >= (g - 4.0))
            & (r >= (b - 4.0))
            & (sat <= 135.0)
            & hue_red_loose
            & roi_bool
        )
        red_support = cv2.dilate((strong_red.astype(np.uint8) * 255), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        color_mask = (strong_red | (white_core & red_support)).astype(np.uint8) * 255
        red_map = red_dom

    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
    return red_map.astype(np.float32), color_mask


def _normalize01(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    v = values.astype(np.float32)
    lo = float(np.min(v))
    hi = float(np.max(v))
    if hi - lo < 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return (v - lo) / (hi - lo)


def _multiscale_ridge_response(source: np.ndarray, sigmas: tuple[float, ...]) -> np.ndarray:
    gpu_info = _gpu_runtime_info()
    if gpu_info.get("backend") == "cupy_cuda" and gpu_info.get("available"):
        gpu_resp = _multiscale_ridge_response_cupy(source, sigmas)
        if gpu_resp is not None:
            return gpu_resp
    base = _normalize01(source)
    if base.size == 0:
        return base
    out = np.zeros_like(base, dtype=np.float32)
    eps = 1e-9
    for sigma in sigmas:
        blur = cv2.GaussianBlur(base, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
        dxx = cv2.Sobel(blur, cv2.CV_32F, 2, 0, ksize=3) * (sigma * sigma)
        dyy = cv2.Sobel(blur, cv2.CV_32F, 0, 2, ksize=3) * (sigma * sigma)
        dxy = cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=3) * (sigma * sigma)

        trace = dxx + dyy
        delta = np.sqrt(np.maximum((dxx - dyy) * (dxx - dyy) + 4.0 * dxy * dxy, 0.0))
        l1 = 0.5 * (trace + delta)
        l2 = 0.5 * (trace - delta)
        swap = np.abs(l1) > np.abs(l2)
        la = np.where(swap, l2, l1)
        lb = np.where(swap, l1, l2)

        beta = 0.55
        s = np.sqrt(la * la + lb * lb)
        c = float(np.percentile(s, 90.0)) + eps
        rb = np.abs(la) / (np.abs(lb) + eps)
        vessel = np.exp(-(rb * rb) / (2.0 * beta * beta)) * (1.0 - np.exp(-(s * s) / (2.0 * c * c)))
        vessel[lb > 0] = 0.0
        out = np.maximum(out, vessel.astype(np.float32))
    out = out * base
    return _normalize01(out)


def _multiscale_ridge_response_cupy(source: np.ndarray, sigmas: tuple[float, ...]) -> Optional[np.ndarray]:
    if cp is None or cupy_ndimage is None:
        return None
    try:
        base = _normalize01(source)
        if base.size == 0:
            return base
        work = cp.asarray(base.astype(np.float32))
        out = cp.zeros_like(work, dtype=cp.float32)
        eps = 1e-9
        for sigma in sigmas:
            sigma_f = float(sigma)
            dxx = cupy_ndimage.gaussian_filter(work, sigma=sigma_f, order=(0, 2), mode="nearest") * (sigma_f * sigma_f)
            dyy = cupy_ndimage.gaussian_filter(work, sigma=sigma_f, order=(2, 0), mode="nearest") * (sigma_f * sigma_f)
            dxy = cupy_ndimage.gaussian_filter(work, sigma=sigma_f, order=(1, 1), mode="nearest") * (sigma_f * sigma_f)
            trace = dxx + dyy
            delta = cp.sqrt(cp.maximum((dxx - dyy) * (dxx - dyy) + 4.0 * dxy * dxy, 0.0))
            l1 = 0.5 * (trace + delta)
            l2 = 0.5 * (trace - delta)
            swap = cp.abs(l1) > cp.abs(l2)
            la = cp.where(swap, l2, l1)
            lb = cp.where(swap, l1, l2)
            beta = 0.55
            s = cp.sqrt(la * la + lb * lb)
            c = float(cp.percentile(s, 90.0).get()) + eps
            rb = cp.abs(la) / (cp.abs(lb) + eps)
            vessel = cp.exp(-(rb * rb) / (2.0 * beta * beta)) * (1.0 - cp.exp(-(s * s) / (2.0 * c * c)))
            vessel = cp.where(lb > 0, 0.0, vessel)
            out = cp.maximum(out, vessel.astype(cp.float32))
        out = out * work
        out_np = cp.asnumpy(out).astype(np.float32)
        return _normalize01(out_np)
    except Exception as exc:  # noqa: BLE001
        if cp is not None:
            oom_type = getattr(cp.cuda.memory, "OutOfMemoryError", None)
            if oom_type is not None and isinstance(exc, oom_type):
                _release_gpu_memory()
                return None
        _release_gpu_memory()
        return None
    finally:
        _release_gpu_memory()


def _steger_subpixel_points(
    *,
    source: np.ndarray,
    response: np.ndarray,
    support_mask: np.ndarray,
    offset_max: float,
    response_percentile: float,
    min_component_area: int,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = source.shape[:2]
    if h == 0 or w == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8)

    roi_vals = response[support_mask > 0]
    if roi_vals.size < 10:
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8)
    resp_thr = float(np.percentile(roi_vals, np.clip(response_percentile, 40.0, 99.5)))

    img = cv2.GaussianBlur(_normalize01(source), (0, 0), sigmaX=1.2, sigmaY=1.2)
    ix = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    ixx = cv2.Sobel(img, cv2.CV_32F, 2, 0, ksize=3)
    iyy = cv2.Sobel(img, cv2.CV_32F, 0, 2, ksize=3)
    ixy = cv2.Sobel(img, cv2.CV_32F, 1, 1, ksize=3)

    trace = ixx + iyy
    delta = np.sqrt(np.maximum((ixx - iyy) * (ixx - iyy) + 4.0 * ixy * ixy, 0.0))
    l1 = 0.5 * (trace + delta)
    l2 = 0.5 * (trace - delta)
    use_l1 = np.abs(l1) >= np.abs(l2)
    l = np.where(use_l1, l1, l2)

    nx = np.where(use_l1, 2.0 * ixy, 2.0 * ixy)
    ny = np.where(use_l1, delta - (ixx - iyy), -delta - (ixx - iyy))
    norm = np.sqrt(nx * nx + ny * ny) + 1e-9
    nx /= norm
    ny /= norm

    denom = ixx * nx * nx + 2.0 * ixy * nx * ny + iyy * ny * ny
    numer = ix * nx + iy * ny
    t = -numer / (denom + 1e-9)

    valid = (
        (support_mask > 0)
        & (response >= resp_thr)
        & (np.abs(t) <= float(offset_max))
        & (np.abs(l) > 1e-4)
    )
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8)

    yy, xx = np.indices((h, w), dtype=np.float32)
    x_sub = xx + t * nx
    y_sub = yy + t * ny
    x_sub = x_sub[valid]
    y_sub = y_sub[valid]

    mask = np.zeros((h, w), dtype=np.uint8)
    xi = np.clip(np.round(x_sub).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(y_sub).astype(np.int32), 0, h - 1)
    mask[yi, xi] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    mask = _remove_small_components(mask, max(4, int(min_component_area)))
    if np.count_nonzero(mask) == 0:
        return np.empty((0, 2), dtype=np.float32), mask

    keep = mask[yi, xi] > 0
    pts = np.column_stack((x_sub[keep], y_sub[keep])).astype(np.float32)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32), mask

    # Keep extraction unbiased to line shape while avoiding duplicates.
    grid = np.round(pts).astype(np.int32)
    _, uniq_idx = np.unique(grid, axis=0, return_index=True)
    uniq_idx.sort()
    pts = pts[uniq_idx]
    return pts, mask


def _distance_ridge_points(
    *,
    support_mask: np.ndarray,
    response: np.ndarray,
    min_component_area: int,
    response_percentile: float,
) -> tuple[np.ndarray, np.ndarray]:
    if support_mask is None or support_mask.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((1, 1), dtype=np.uint8)
    work = (support_mask > 0).astype(np.uint8) * 255
    if np.count_nonzero(work) == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros_like(work, dtype=np.uint8)
    dist = cv2.distanceTransform(work, cv2.DIST_L2, 5)
    if dist.size == 0 or float(np.max(dist)) <= 0.0:
        return np.empty((0, 2), dtype=np.float32), np.zeros_like(work, dtype=np.uint8)

    local_max = dist >= (cv2.dilate(dist, np.ones((3, 3), dtype=np.uint8), iterations=1) - 1e-6)
    resp = _normalize01(response)
    roi_vals = resp[work > 0]
    if roi_vals.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros_like(work, dtype=np.uint8)
    thr = float(np.percentile(roi_vals, np.clip(response_percentile, 30.0, 99.0)))
    keep = local_max & (work > 0) & (resp >= thr)
    ridge_mask = np.zeros_like(work, dtype=np.uint8)
    ridge_mask[keep] = 255
    ridge_mask = _remove_small_components(ridge_mask, max(4, int(min_component_area)))
    if np.count_nonzero(ridge_mask) == 0:
        return np.empty((0, 2), dtype=np.float32), ridge_mask
    ys, xs = np.where(ridge_mask > 0)
    pts = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    return pts, ridge_mask


def _trace_curvilinear_path(
    *,
    support_mask: np.ndarray,
    score_map: np.ndarray,
    top_k: int,
    max_step_px: float,
    gap_penalty: float,
    smooth_penalty: float,
    min_points: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    h, w = support_mask.shape[:2]
    ys, xs = np.where(support_mask > 0)
    if xs.size < max(8, int(min_points)):
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8), {"axis": "-", "bins_used": 0}

    span_x = int(xs.max() - xs.min() + 1)
    span_y = int(ys.max() - ys.min() + 1)
    row_mode = span_y >= span_x
    n_bins = h if row_mode else w
    entries: list[tuple[int, int, float]] = []  # bin_idx, coord_secondary, score
    for b in range(n_bins):
        line = support_mask[b, :] if row_mode else support_mask[:, b]
        idx = np.where(line > 0)[0]
        if idx.size == 0:
            continue
        splits = np.where(np.diff(idx) > 1)[0] + 1
        runs = np.split(idx, splits)
        cand: list[tuple[int, float]] = []
        scores_line = score_map[b, :] if row_mode else score_map[:, b]
        for run in runs:
            if run.size == 0:
                continue
            vals = scores_line[run]
            i = int(np.argmax(vals))
            coord = int(run[i])
            score = float(vals[i])
            cand.append((coord, score))
        if not cand:
            continue
        cand.sort(key=lambda it: it[1], reverse=True)
        for coord, score in cand[: max(1, int(top_k))]:
            entries.append((b, coord, score))

    if not entries:
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8), {"axis": "-", "bins_used": 0}

    by_bin: dict[int, list[tuple[int, float]]] = {}
    for b, c, s in entries:
        by_bin.setdefault(b, []).append((c, s))
    bins = sorted(by_bin.keys())
    if len(bins) < max(8, int(min_points)):
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8), {"axis": "row" if row_mode else "col", "bins_used": len(bins)}

    costs: list[np.ndarray] = []
    back: list[np.ndarray] = []
    for i, b in enumerate(bins):
        nodes = by_bin[b]
        n = len(nodes)
        cur_cost = np.full((n,), np.inf, dtype=np.float64)
        cur_back = np.full((n,), -1, dtype=np.int32)
        if i == 0:
            for j, (_, s) in enumerate(nodes):
                cur_cost[j] = -float(s)
        else:
            prev_nodes = by_bin[bins[i - 1]]
            prev_cost = costs[i - 1]
            gap = max(1, b - bins[i - 1])
            for j, (c, s) in enumerate(nodes):
                for k, (pc, ps) in enumerate(prev_nodes):
                    step = abs(float(c) - float(pc))
                    penalty = (step / float(gap)) + (max(0.0, step - max_step_px) ** 2) * smooth_penalty
                    cand_cost = float(prev_cost[k]) + (gap_penalty * float(gap - 1)) + penalty - float(s)
                    if cand_cost < cur_cost[j]:
                        cur_cost[j] = cand_cost
                        cur_back[j] = k
            # New path start fallback.
            for j, (_, s) in enumerate(nodes):
                cur_cost[j] = min(cur_cost[j], -float(s) + (gap_penalty * 2.0))
        costs.append(cur_cost)
        back.append(cur_back)

    last_bin_idx = len(bins) - 1
    if costs[last_bin_idx].size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8), {"axis": "row" if row_mode else "col", "bins_used": len(bins)}
    j = int(np.argmin(costs[last_bin_idx]))
    path_rev: list[tuple[int, int]] = []
    for i in range(last_bin_idx, -1, -1):
        b = bins[i]
        c = int(by_bin[b][j][0])
        path_rev.append((b, c))
        pj = int(back[i][j]) if i > 0 else -1
        if i > 0 and pj < 0:
            break
        if i > 0:
            j = pj

    path = list(reversed(path_rev))
    if len(path) < max(8, int(min_points)):
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8), {"axis": "row" if row_mode else "col", "bins_used": len(bins)}

    coords = np.asarray(path, dtype=np.float32)
    if row_mode:
        y = coords[:, 0]
        x = coords[:, 1]
    else:
        x = coords[:, 0]
        y = coords[:, 1]
    x = _median_smooth_1d(x, 5)
    y = _median_smooth_1d(y, 5)
    pts = np.column_stack((x, y)).astype(np.float32)

    out_mask = np.zeros((h, w), dtype=np.uint8)
    xi = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, h - 1)
    out_mask[yi, xi] = 255
    out_mask = cv2.dilate(out_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    out_mask = cv2.bitwise_and(out_mask, support_mask.astype(np.uint8))
    ys2, xs2 = np.where(out_mask > 0)
    pts2 = np.column_stack((xs2.astype(np.float32), ys2.astype(np.float32)))
    stats = {"axis": "row" if row_mode else "col", "bins_used": int(len(bins))}
    return pts2, out_mask, stats


def _merge_points_uv(points_a: np.ndarray, points_b: np.ndarray, *, width: int, height: int) -> np.ndarray:
    if points_a.size == 0 and points_b.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if points_a.size == 0:
        base = points_b.astype(np.float32)
    elif points_b.size == 0:
        base = points_a.astype(np.float32)
    else:
        base = np.vstack((points_a.astype(np.float32), points_b.astype(np.float32)))
    grid = np.round(base).astype(np.int32)
    grid[:, 0] = np.clip(grid[:, 0], 0, width - 1)
    grid[:, 1] = np.clip(grid[:, 1], 0, height - 1)
    _, idx = np.unique(grid, axis=0, return_index=True)
    idx.sort()
    return base[idx]


def _filter_points_by_center_profile(
    *,
    points_uv: np.ndarray,
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    search_px: int,
    side_red_margin: float,
    center_v_percentile: float,
    center_tint_min: float,
    strong_red_dom: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    h, w = image_bgr.shape[:2]
    if points_uv.size == 0:
        return points_uv, np.zeros((h, w), dtype=np.uint8), {"candidates": 0, "kept": 0, "center_v_threshold": 0.0}
    b = image_bgr[:, :, 0].astype(np.float32)
    g = image_bgr[:, :, 1].astype(np.float32)
    r = image_bgr[:, :, 2].astype(np.float32)
    val = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    red_dom = r - np.maximum(g, b)
    tint = r - (0.5 * (g + b))

    coords = np.round(points_uv).astype(np.int32)
    coords[:, 0] = np.clip(coords[:, 0], 0, w - 1)
    coords[:, 1] = np.clip(coords[:, 1], 0, h - 1)
    valid_roi = roi_mask[coords[:, 1], coords[:, 0]] > 0
    coords = coords[valid_roi]
    if coords.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((h, w), dtype=np.uint8), {"candidates": 0, "kept": 0, "center_v_threshold": 0.0}

    center_vals = val[coords[:, 1], coords[:, 0]]
    center_v_thr = float(np.percentile(center_vals, np.clip(center_v_percentile, 45.0, 95.0))) if center_vals.size else 0.0
    dirs = ((1, 0), (0, 1), (1, 1), (1, -1))
    max_search = max(1, int(search_px))
    keep = np.zeros((coords.shape[0],), dtype=bool)

    for i, (x, y) in enumerate(coords.tolist()):
        c_red = float(red_dom[y, x])
        c_val = float(val[y, x])
        c_tint = float(tint[y, x])
        center_ok = ((c_val >= center_v_thr) and (c_tint >= center_tint_min)) or (c_red >= strong_red_dom)
        if not center_ok:
            continue

        boundary_ok = False
        for dx, dy in dirs:
            l_hits = 0
            r_hits = 0
            for d in range(1, max_search + 1):
                lx = x + dx * d
                ly = y + dy * d
                rx = x - dx * d
                ry = y - dy * d
                if 0 <= lx < w and 0 <= ly < h and roi_mask[ly, lx] > 0:
                    if red_dom[ly, lx] >= side_red_margin:
                        l_hits += 1
                if 0 <= rx < w and 0 <= ry < h and roi_mask[ry, rx] > 0:
                    if red_dom[ry, rx] >= side_red_margin:
                        r_hits += 1
            if l_hits > 0 and r_hits > 0:
                boundary_ok = True
                break
        if boundary_ok or c_red >= (strong_red_dom * 1.35):
            keep[i] = True

    kept_coords = coords[keep]
    if kept_coords.shape[0] < max(8, int(0.25 * coords.shape[0])):
        # Too aggressive: keep original points to avoid collapsing the line.
        kept_coords = coords
    out_mask = np.zeros((h, w), dtype=np.uint8)
    out_mask[kept_coords[:, 1], kept_coords[:, 0]] = 255
    out_points = np.column_stack((kept_coords[:, 0].astype(np.float32), kept_coords[:, 1].astype(np.float32)))
    stats: dict[str, float | int] = {
        "candidates": int(coords.shape[0]),
        "kept": int(kept_coords.shape[0]),
        "center_v_threshold": float(center_v_thr),
    }
    return out_points, out_mask, stats


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if mask is None or mask.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= max(1, int(min_area)):
            out[labels == label] = 255
    return out


def _filter_curvilinear_components(
    *,
    points_uv: np.ndarray,
    base_mask: np.ndarray,
    width: int,
    height: int,
    min_area: int,
    min_span_px: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    if points_uv.size == 0:
        return points_uv, np.zeros((height, width), dtype=np.uint8), {"total_components": 0, "kept_components": 0}

    mask = np.zeros((height, width), dtype=np.uint8)
    if base_mask is not None and base_mask.size == (height * width):
        mask = (base_mask > 0).astype(np.uint8) * 255
    else:
        coords = np.round(points_uv).astype(np.int32)
        coords[:, 0] = np.clip(coords[:, 0], 0, width - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, height - 1)
        mask[coords[:, 1], coords[:, 0]] = 255

    # Merge nearby ridge fragments first so broken line segments are grouped together.
    merge_kernel = np.ones((5, 5), dtype=np.uint8)
    merged = cv2.dilate(mask, merge_kernel, iterations=1)
    merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, merge_kernel, iterations=1)

    labels_count, labels, _, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    total = max(0, labels_count - 1)
    kept_mask = np.zeros_like(mask, dtype=np.uint8)
    kept_labels: list[int] = []
    scores: list[tuple[int, float]] = []
    min_span = max(2, int(min_span_px))
    min_area_px = max(1, int(min_area))

    for label in range(1, labels_count):
        region = labels == label
        ys, xs = np.where(region & (mask > 0))
        if xs.size == 0:
            continue

        area = int(xs.size)
        if area < min_area_px:
            continue

        span_x = int(xs.max() - xs.min() + 1)
        span_y = int(ys.max() - ys.min() + 1)
        span_major = max(span_x, span_y)
        span_minor = max(1, min(span_x, span_y))
        elongation = float(span_major) / float(span_minor)
        if span_major < min_span:
            continue

        # Score favors long, elongated, row/column-continuous segments.
        unique_rows = len(np.unique(ys))
        unique_cols = len(np.unique(xs))
        continuity_y = float(unique_rows) / float(max(1, span_y))
        continuity_x = float(unique_cols) / float(max(1, span_x))
        continuity = max(continuity_x, continuity_y)
        density = float(area) / float(max(1, span_major))
        score = (
            (1.30 * float(span_major))
            + (0.20 * float(area))
            + (5.0 * min(1.0, continuity))
            + (1.8 * max(0.0, elongation - 1.0))
            - (0.35 * density)
        )
        scores.append((label, score))

    if scores:
        scores.sort(key=lambda item: item[1], reverse=True)
        best = scores[0][1]
        keep_floor = max(8.0, 0.42 * best)
        for label, score in scores:
            if score < keep_floor:
                continue
            kept_labels.append(label)
            if len(kept_labels) >= 4:
                break

    for label in kept_labels:
        kept_mask[labels == label] = 255

    kept = len(kept_labels)

    if np.count_nonzero(kept_mask) == 0:
        return points_uv, mask, {"total_components": total, "kept_components": 0}

    coords = np.round(points_uv).astype(np.int32)
    coords[:, 0] = np.clip(coords[:, 0], 0, width - 1)
    coords[:, 1] = np.clip(coords[:, 1], 0, height - 1)
    keep = kept_mask[coords[:, 1], coords[:, 0]] > 0
    filtered = points_uv[keep]
    if filtered.size == 0:
        return points_uv, kept_mask, {"total_components": total, "kept_components": kept}
    return filtered.astype(np.float32), kept_mask, {"total_components": total, "kept_components": kept}


def _axis_radius_clip(points: np.ndarray, axis_point: np.ndarray, axis_dir: np.ndarray, max_radius_mm: float) -> np.ndarray:
    if points.size == 0:
        return points
    if max_radius_mm <= 0:
        return points
    axis_u = axis_dir / max(np.linalg.norm(axis_dir), 1e-12)
    vec = points - axis_point[None, :]
    proj = np.sum(vec * axis_u[None, :], axis=1)
    closest = axis_point[None, :] + proj[:, None] * axis_u[None, :]
    radial = np.linalg.norm(points - closest, axis=1)
    keep = radial <= float(max_radius_mm)
    return points[keep]


def _remove_turntable_plane_points(
    *,
    points: np.ndarray,
    axis_point: np.ndarray,
    axis_dir: np.ndarray,
    margin_mm: float,
    axis_radius_mm: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {"enabled": True}
    if points.shape[0] < 100:
        info["status"] = "insufficient_points"
        return points, info

    axis_u = axis_dir / max(np.linalg.norm(axis_dir), 1e-12)
    vec = points - axis_point[None, :]
    axis_coord = vec @ axis_u
    proj = np.sum(vec * axis_u[None, :], axis=1)
    closest = axis_point[None, :] + proj[:, None] * axis_u[None, :]
    radial = np.linalg.norm(points - closest, axis=1)
    ring_thr = max(5.0, float(axis_radius_mm) * 0.62)
    ring_mask = radial >= ring_thr
    axis_coord_hist = axis_coord[ring_mask] if int(np.count_nonzero(ring_mask)) >= 120 else axis_coord
    q5, q95 = np.percentile(axis_coord, [5.0, 95.0])
    if q95 - q5 < 3.0:
        info["status"] = "low_range"
        return points, info

    # Histogram-based turntable level estimate (densest narrow slice).
    hq5, hq95 = np.percentile(axis_coord_hist, [5.0, 95.0])
    bins = max(32, min(220, int((hq95 - hq5) / 0.7)))
    hist, edges = np.histogram(axis_coord_hist, bins=bins, range=(hq5, hq95))
    if np.max(hist) <= 0:
        info["status"] = "histogram_empty"
        return points, info

    top_idx = np.argpartition(hist, -min(5, hist.size))[-min(5, hist.size) :]
    # Prefer the strongest peak among the lower half of axis levels (turntable side bias).
    candidates = sorted(int(i) for i in top_idx)
    lower_half = [i for i in candidates if edges[i] <= (hq5 + (hq95 - hq5) * 0.55)]
    if lower_half:
        peak_idx = int(max(lower_half, key=lambda i: hist[i]))
    else:
        peak_idx = int(top_idx[np.argmax(hist[top_idx])])
    z0 = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])

    m = max(0.5, float(margin_mm))
    above = axis_coord > (z0 + m)
    below = axis_coord < (z0 - m)
    above_count = int(np.count_nonzero(above))
    below_count = int(np.count_nonzero(below))

    above_spread = float(np.percentile(axis_coord[above], 95) - np.percentile(axis_coord[above], 5)) if above_count > 20 else 0.0
    below_spread = float(np.percentile(axis_coord[below], 95) - np.percentile(axis_coord[below], 5)) if below_count > 20 else 0.0

    # Keep the side with richer object structure and larger support.
    keep_positive = (above_spread > below_spread) or (above_count >= below_count)
    if keep_positive:
        keep = above
        kept_side = "above"
    else:
        keep = below
        kept_side = "below"

    filtered = points[keep]
    info.update(
        {
            "status": "ok",
            "turntable_axis_level_mm": float(z0),
            "margin_mm": float(m),
            "kept_side": kept_side,
            "ring_threshold_mm": float(ring_thr),
            "ring_points": int(np.count_nonzero(ring_mask)),
            "input_points": int(points.shape[0]),
            "kept_points": int(filtered.shape[0]),
            "removed_points": int(points.shape[0] - filtered.shape[0]),
            "above_count": above_count,
            "below_count": below_count,
            "above_spread_mm": above_spread,
            "below_spread_mm": below_spread,
        }
    )
    if filtered.shape[0] < 100:
        info["status"] = "fallback_kept_original"
        return points, info
    return filtered, info


def _save_debug_images(debug_dir: Path, index: int, debug: dict[str, np.ndarray]) -> None:
    for key, img in debug.items():
        path = debug_dir / f"{key}_{index:06d}.png"
        cv2.imwrite(str(path), img)


def _extract_camera(payload: dict[str, Any]) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    cam = payload.get("camera") or {}
    intr = payload.get("camera_intrinsics") or {}
    matrix = cam.get("cameraMatrix") or intr.get("camera_matrix")
    dist = cam.get("distCoeffs") or intr.get("dist_coeffs")
    if matrix is None or dist is None:
        return None, None, "camera matrix/distortion missing"
    try:
        k = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
        d = np.asarray(dist, dtype=np.float64).reshape(-1, 1)
    except Exception as exc:  # noqa: BLE001
        return None, None, f"camera matrix parse failed: {exc}"
    return k, d, ""


def _extract_laser_plane(payload: dict[str, Any]) -> tuple[Optional[np.ndarray], str]:
    laser = payload.get("laser") or {}
    legacy = payload.get("laser_plane") or {}
    plane = laser.get("plane_A_B_C_D") or legacy.get("plane_A_B_C_D")
    if plane is None:
        return None, "plane coefficients missing"
    try:
        coeff = np.asarray(plane, dtype=np.float64).reshape(4)
    except Exception as exc:  # noqa: BLE001
        return None, f"plane parse failed: {exc}"
    norm = np.linalg.norm(coeff[:3])
    if norm < 1e-10:
        return None, "plane normal is zero"
    return coeff / norm, ""


def _extract_axis(payload: dict[str, Any]) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    axis = payload.get("axis") or {}
    if not isinstance(axis, dict) or not bool(axis.get("available", False)):
        return None, None, "axis is missing or unavailable"
    p = axis.get("axis_point")
    d = axis.get("axis_direction")
    if p is None or d is None:
        return None, None, "axis point/direction missing"
    try:
        point = np.asarray(p, dtype=np.float64).reshape(3)
        direction = np.asarray(d, dtype=np.float64).reshape(3)
    except Exception as exc:  # noqa: BLE001
        return None, None, f"axis parse failed: {exc}"
    norm = np.linalg.norm(direction)
    if norm < 1e-10:
        return None, None, "axis direction has zero norm"
    return point, direction / norm, ""


def _stripe_pixels_to_points_cam(
    *,
    stripe_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    plane: np.ndarray,
) -> np.ndarray:
    points_2d = stripe_points.reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(points_2d, camera_matrix, dist_coeffs).reshape(-1, 2)
    rays = np.column_stack((und[:, 0], und[:, 1], np.ones((und.shape[0],), dtype=np.float64)))
    denom = rays @ plane[:3]
    good = np.abs(denom) > 1e-10
    rays = rays[good]
    denom = denom[good]
    if rays.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    t = -plane[3] / denom
    good_t = t > 0
    rays = rays[good_t]
    t = t[good_t]
    if rays.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return rays * t[:, None]


def _rotate_about_axis_points(points: np.ndarray, axis_point: np.ndarray, axis_dir: np.ndarray, theta: float) -> np.ndarray:
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    shifted = points - axis_point[None, :]
    v = axis_dir / max(np.linalg.norm(axis_dir), 1e-12)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cross = np.cross(v[None, :], shifted)
    dot = shifted @ v
    rotated = (shifted * cos_t) + (cross * sin_t) + (dot[:, None] * v[None, :] * (1.0 - cos_t))
    return rotated + axis_point[None, :]


def _axis_radial_filter(points: np.ndarray, axis_point: np.ndarray, axis_dir: np.ndarray) -> np.ndarray:
    if points.shape[0] < 40:
        return points
    vec = points - axis_point[None, :]
    axis_u = axis_dir / max(np.linalg.norm(axis_dir), 1e-12)
    proj = np.sum(vec * axis_u[None, :], axis=1)
    closest = axis_point[None, :] + proj[:, None] * axis_u[None, :]
    radial = np.linalg.norm(points - closest, axis=1)
    q_lo, q_hi = np.percentile(radial, [2.0, 98.5])
    keep = (radial >= float(q_lo)) & (radial <= float(q_hi))
    if int(np.count_nonzero(keep)) < 20:
        return points
    kept = points[keep]
    center = np.median(kept, axis=0)
    dist = np.linalg.norm(kept - center[None, :], axis=1)
    med = float(np.median(dist))
    mad = float(np.median(np.abs(dist - med)))
    if mad <= 1e-6:
        return kept
    sigma = 1.4826 * mad
    keep2 = dist <= (med + 3.5 * sigma)
    if int(np.count_nonzero(keep2)) < 20:
        return kept
    return kept[keep2]


def _radius_outlier_filter(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 20:
        return points
    center = np.median(points, axis=0)
    dist = np.linalg.norm(points - center[None, :], axis=1)
    med = float(np.median(dist))
    mad = float(np.median(np.abs(dist - med)))
    sigma = 1.4826 * mad if mad > 1e-12 else 0.0
    threshold = med + (3.0 * sigma if sigma > 0 else 0.0)
    if threshold <= 0:
        return points
    keep = dist <= threshold
    return points[keep]


def _background_density_filter(
    *,
    points: np.ndarray,
    voxel_mm: float,
    min_points_per_voxel: int,
    min_neighbor_voxels: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {"enabled": True}
    if points.shape[0] < 100:
        info["status"] = "insufficient_points"
        return points, info
    vox = max(0.5, float(voxel_mm))
    grid = np.floor(points / vox).astype(np.int64)
    uniq, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    if uniq.shape[0] == 0:
        info["status"] = "empty"
        return points, info

    index = {tuple(v.tolist()): i for i, v in enumerate(uniq)}
    neighbor_hits = np.zeros((uniq.shape[0],), dtype=np.int32)
    for i, v in enumerate(uniq):
        hits = 0
        vx, vy, vz = int(v[0]), int(v[1]), int(v[2])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    if (vx + dx, vy + dy, vz + dz) in index:
                        hits += 1
        neighbor_hits[i] = hits

    keep_voxel = (counts >= max(1, int(min_points_per_voxel))) | (neighbor_hits >= max(0, int(min_neighbor_voxels)))
    keep_point = keep_voxel[inv]
    filtered = points[keep_point]
    if filtered.shape[0] < 80:
        info["status"] = "fallback_kept_original"
        info["input_points"] = int(points.shape[0])
        info["kept_points"] = int(points.shape[0])
        info["removed_points"] = 0
        info["voxel_mm"] = float(vox)
        info["voxels_total"] = int(uniq.shape[0])
        info["voxels_kept"] = int(np.count_nonzero(keep_voxel))
        return points, info

    info["status"] = "ok"
    info["input_points"] = int(points.shape[0])
    info["kept_points"] = int(filtered.shape[0])
    info["removed_points"] = int(points.shape[0] - filtered.shape[0])
    info["voxel_mm"] = float(vox)
    info["min_points_per_voxel"] = int(min_points_per_voxel)
    info["min_neighbor_voxels"] = int(min_neighbor_voxels)
    info["voxels_total"] = int(uniq.shape[0])
    info["voxels_kept"] = int(np.count_nonzero(keep_voxel))
    return filtered, info


def _voxel_downsample(points: np.ndarray, voxel_size_mm: float) -> np.ndarray:
    size = float(voxel_size_mm)
    if size <= 0:
        return points
    grid = np.floor(points / size).astype(np.int64)
    _, unique_idx = np.unique(grid, axis=0, return_index=True)
    unique_idx.sort()
    return points[unique_idx]


def _write_binary_ply(points: np.ndarray, path: Path) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        for x, y, z in points.astype(np.float32):
            handle.write(struct.pack("<fff", float(x), float(y), float(z)))


def _write_xyz(points: np.ndarray, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for x, y, z in points:
            handle.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
