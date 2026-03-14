import math
import json
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
from copy import deepcopy

import cv2
import numpy as np

from .centerline_from_wide_roi import centerline_from_roi, default_centerline_config


@dataclass
class HorusSegmentationConfig:
    red_channel: str = "R (RGB)"
    threshold_enable: bool = True
    threshold_value: int = 30
    blur_enable: bool = True
    blur_value: int = 2
    window_enable: bool = True
    window_value: int = 5
    refinement_method: str = "RANSAC"
    adaptive_threshold: bool = True
    adaptive_percentile: float = 96.0
    adaptive_floor: int = 16
    min_points: int = 12


DEFAULT_SPECTRUM_DIAL: dict[str, object] = {
    "horus": {
        "red_channel": "R (RGB)",
        "threshold_enable": True,
        "threshold_value": 30,
        "adaptive_threshold": True,
        "adaptive_percentile": 95.0,
        "adaptive_floor": 16,
        "blur_enable": True,
        "blur_value": 2,
        "window_enable": True,
        "window_value": 7,
        "refinement_method": "RANSAC",
        "ransac_trials": 120,
        "ransac_residual_threshold": 2.4,
        "sgf_sigma": 2.0,
        "line_distance_threshold_px": 3.2,
        "min_points": 20,
        "mask_dilate_px": 3,
        "remove_background": True,
        "synthetic_background_subtract": True,
    },
    "hybrid_color": {
        "black_low_rgb": [251, 167, 204],
        "black_high_rgb": [255, 179, 226],
        "black_expand_rgb": [20, 35, 35],
        "white_low_rgb": [252, 244, 251],
        "white_high_rgb": [254, 252, 255],
        "white_expand_rgb": [8, 14, 10],
        "seed_redness_min": 10.0,
        "seed_magenta_min": 22.0,
        "red_like_redness_min": 6.0,
        "red_like_hue_low_1": 0,
        "red_like_hue_high_1": 20,
        "red_like_hue_low_2": 160,
        "red_like_hue_high_2": 179,
        "white_core_v_min": 235.0,
        "white_core_s_max": 55.0,
        "white_border_dilate_px": 5,
        "final_line_band_px": 4.0,
        "final_red_dom_margin": 6.0,
        "final_red_dom_val_min": 30.0,
    },
    "seed": {
        "hue_low_1": 0,
        "hue_high_1": 14,
        "hue_low_2": 166,
        "hue_high_2": 179,
        "sat_min_seed": 42,
        "val_min_seed": 36,
        "redness_min_seed": 18,
        "rratio_min_seed": 1.08,
        "component_area_min_seed": 12,
    },
    "refine_black": {
        "hue_low_1": 0,
        "hue_high_1": 22,
        "hue_low_2": 156,
        "hue_high_2": 179,
        "sat_min_refine_black": 16,
        "val_min_refine_black": 20,
        "redness_min_refine_black": 8,
        "rratio_min_refine_black": 1.02,
        "dist_to_locus_max_black": 11.0,
        "component_area_min_black": 24,
    },
    "refine_white": {
        "bright_val_min": 176,
        "sat_max_for_whitecore": 120,
        "pale_red_sat_min_border": 14,
        "pale_red_val_min_border": 36,
        "pale_red_hue_low_1": 0,
        "pale_red_hue_high_1": 28,
        "pale_red_hue_low_2": 148,
        "pale_red_hue_high_2": 179,
        "dist_to_locus_max_white": 10.0,
        "border_search_px": 8,
    },
    "roi": {
        "band_half_width_px": 14,
        "max_gap_rows": 48,
        "median_window_rows": 9,
        "smoothing_sigma_rows": 3.0,
        "min_points_final": 22,
        "line_distance_threshold_final": 6.0,
        "seed_line_inlier_threshold_px": 7.5,
        "seed_line_refine_iters": 3,
        "white_core_weight": 0.65,
    },
    "calibration_line_refine": {
        "seed_hue_low_1": 0,
        "seed_hue_high_1": 20,
        "seed_hue_low_2": 160,
        "seed_hue_high_2": 179,
        "seed_sat_min": 20,
        "seed_val_min": 32,
        "seed_red_dom_margin": 12.0,
        "seed_red_min": 70.0,
        "seed_redness_min": 18.0,
        "seed_rratio_min": 1.04,
        "seed_component_min_area": 10,
        "temp_line_band_px": 4.0,
        "nearline_hue_low_1": 0,
        "nearline_hue_high_1": 28,
        "nearline_hue_low_2": 152,
        "nearline_hue_high_2": 179,
        "nearline_red_dom_margin": 6.0,
        "nearline_red_min": 40.0,
        "nearline_sat_min": 10.0,
        "nearline_val_min": 18.0,
        "nearline_redness_min": 6.0,
        "nearline_rratio_min": 1.015,
        "nearline_component_min_area": 8,
        "nearline_line_keep_px": 4.8,
        "final_line_band_px": 2.5,
        "final_red_expand_band_px": 4.0,
        "final_red_dom_margin": 5.0,
        "final_red_min": 36.0,
        "final_redness_min": 5.0,
        "final_sat_min": 8.0,
        "final_val_min": 14.0,
        "final_rratio_min": 1.01,
        "black_red_dom_margin": 11.0,
        "black_redness_min": 14.0,
        "black_val_max": 228.0,
        "white_core_val_min": 215.0,
        "white_core_v_floor": 170.0,
        "white_core_v_percentile": 86.0,
        "white_core_v_cap": 236.0,
        "white_core_sat_max": 120.0,
        "white_core_red_dom_min": -1.0,
        "white_core_red_tol": 6.0,
        "white_core_tint_min": 0.8,
        "white_core_rratio_min": 1.002,
        "white_bracket_search_px": 4,
        "white_bracket_min_hits_per_side": 1,
        "white_bracket_min_strength": 1.0,
        "white_core_min_strict_pixels": 20,
        "center_white_boost": 1.2,
        "center_black_boost": 0.45,
        "center_subpixel_half_window": 1,
        "final_row_run_dist_px": 4.0,
        "final_component_min_area": 8,
        "final_point_line_dist_px": 3.6,
        "min_points": 20,
    },
    "reference_line": {
        "scales": [1.0, 1.5, 2.0, 2.5],
        "otsu_floor_threshold": 20,
        "narrow_band_radius": 1,
        "calibration_locus_width_px": 3.0,
        "laser_recompute_workers": 2,
        "laser_recompute_workers_cap": 2,
        "min_points": 20,
    },
    "centerline_from_wide_roi": default_centerline_config(),
}


def build_pattern_roi_mask(
    image_shape: tuple[int, int],
    corners: np.ndarray,
    cols: int,
    rows: int,
    expand_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    corner_points = corners.astype(np.float32).reshape(-1, 2)
    expected = max(4, int(cols) * int(rows))
    if corner_points.shape[0] < expected:
        hull = cv2.convexHull(corner_points.astype(np.int32)).reshape(-1, 2)
        cv2.fillConvexPoly(mask, hull, 255)
        return mask, hull.astype(np.int32)

    p1 = corner_points[0]
    p2 = corner_points[int(cols) - 1]
    p3 = corner_points[int(cols) * (int(rows) - 1)]
    p4 = corner_points[int(cols) * int(rows) - 1]
    polygon = np.array([p1, p2, p4, p3], dtype=np.float32)
    if expand_ratio > 0:
        center = np.mean(polygon, axis=0)
        polygon = center + (polygon - center) * (1.0 + float(expand_ratio))
    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
    polygon_i = polygon.astype(np.int32)
    cv2.fillConvexPoly(mask, polygon_i, 255)
    return mask, polygon_i


def segment_laser_line(
    image_bgr: np.ndarray,
    config: HorusSegmentationConfig,
    *,
    roi_mask: Optional[np.ndarray] = None,
    background_bgr: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str | bool]]:
    if image_bgr is None or image_bgr.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((1, 1), dtype=np.uint8), {"success": False}

    working = image_bgr
    if background_bgr is not None and background_bgr.shape == image_bgr.shape:
        working = cv2.subtract(image_bgr, background_bgr)

    channel = _obtain_channel(working, config.red_channel)
    if roi_mask is None:
        roi_mask = np.ones(channel.shape, dtype=np.uint8) * 255
    else:
        roi_mask = roi_mask.astype(np.uint8)
        if roi_mask.max() <= 1:
            roi_mask = (roi_mask > 0).astype(np.uint8) * 255

    threshold_value = int(max(0, min(255, config.threshold_value)))
    if config.adaptive_threshold:
        roi_values = channel[roi_mask > 0]
        if roi_values.size > 20:
            adaptive = float(np.percentile(roi_values, np.clip(config.adaptive_percentile, 80.0, 99.9)))
            threshold_value = max(int(config.adaptive_floor), int(min(255.0, adaptive)))

    segmented = channel.copy()
    if config.threshold_enable:
        _, segmented = cv2.threshold(segmented, threshold_value, 255, cv2.THRESH_TOZERO)
        if config.blur_enable:
            k = max(1, int(config.blur_value))
            k = (2 * k) + 1
            segmented = cv2.blur(segmented, (k, k))
        _, segmented = cv2.threshold(segmented, threshold_value, 255, cv2.THRESH_TOZERO)

    segmented = cv2.bitwise_and(segmented, roi_mask)
    if config.window_enable:
        segmented = _window_mask(segmented, max(0, int(config.window_value)))
        segmented = cv2.bitwise_and(segmented, roi_mask)

    points_uv = _row_weighted_centerline(segmented)
    if points_uv.shape[0] > 1:
        if str(config.refinement_method).upper() == "SGF":
            points_uv = _refine_sgf(points_uv)
        elif str(config.refinement_method).upper() == "RANSAC":
            points_uv = _refine_ransac(points_uv)

    mask = np.zeros_like(segmented, dtype=np.uint8)
    mask[segmented > 0] = 255

    points_count = int(points_uv.shape[0])
    row_count = int(len(np.unique(points_uv[:, 1].astype(np.int32)))) if points_count else 0
    roi_pixels = int(np.count_nonzero(roi_mask))
    mask_pixels = int(np.count_nonzero(mask))
    roi_ratio = float(mask_pixels) / max(1.0, float(roi_pixels))
    coverage = float(row_count) / max(1.0, float(mask.shape[0]))
    success = points_count >= max(2, int(config.min_points))

    metrics: dict[str, float | int | str | bool] = {
        "success": bool(success),
        "threshold_value": int(threshold_value),
        "points_count": points_count,
        "mask_pixels": mask_pixels,
        "row_coverage": float(coverage),
        "roi_ratio": float(roi_ratio),
        "refinement": str(config.refinement_method),
        "channel": str(config.red_channel),
    }
    return points_uv.astype(np.float32), mask, metrics


def load_spectrum_dial(path: Path) -> tuple[dict[str, object], str]:
    cfg = deepcopy(DEFAULT_SPECTRUM_DIAL)
    if not path.exists():
        return cfg, f"Spectrum_dial not found at {path}; using defaults."
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return cfg, f"Failed to parse Spectrum_dial ({exc}); using defaults."
    if not isinstance(loaded, dict):
        return cfg, "Spectrum_dial is not a JSON object; using defaults."

    def _merge(dst: dict[str, object], src: dict[str, object]) -> None:
        for key, value in src.items():
            if isinstance(value, dict) and isinstance(dst.get(key), dict):
                _merge(dst[key], value)  # type: ignore[index]
            else:
                dst[key] = value

    _merge(cfg, loaded)
    return cfg, f"Spectrum_dial loaded from {path}"


def extract_locus_guided_calibration_stripe(
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    spectrum: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if image_bgr is None or image_bgr.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((1, 1), dtype=np.uint8), {"success": False}
    if roi_mask is None:
        return np.empty((0, 2), dtype=np.float32), np.zeros(image_bgr.shape[:2], dtype=np.uint8), {"success": False}

    roi = roi_mask.astype(np.uint8)
    if roi.max() <= 1:
        roi = (roi > 0).astype(np.uint8) * 255

    seed_cfg = _cfg_section(spectrum, "seed")
    black_cfg = _cfg_section(spectrum, "refine_black")
    white_cfg = _cfg_section(spectrum, "refine_white")
    roi_cfg = _cfg_section(spectrum, "roi")

    blue = image_bgr[:, :, 0].astype(np.float32)
    green = image_bgr[:, :, 1].astype(np.float32)
    red = image_bgr[:, :, 2].astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    red_base = np.maximum(green, blue)
    redness = np.maximum(red - red_base, 0.0)
    red_ratio = red / np.maximum(1.0, red_base)

    # Stage 1: strict seed extraction.
    seed_hue = _hue_dual_mask(
        hue,
        _cfg_int(seed_cfg, "hue_low_1", 0),
        _cfg_int(seed_cfg, "hue_high_1", 14),
        _cfg_int(seed_cfg, "hue_low_2", 166),
        _cfg_int(seed_cfg, "hue_high_2", 179),
    )
    seed_mask = (
        seed_hue
        & (sat >= _cfg_float(seed_cfg, "sat_min_seed", 42))
        & (val >= _cfg_float(seed_cfg, "val_min_seed", 36))
        & (redness >= _cfg_float(seed_cfg, "redness_min_seed", 18))
        & (red_ratio >= _cfg_float(seed_cfg, "rratio_min_seed", 1.08))
        & (roi > 0)
    ).astype(np.uint8) * 255
    seed_mask = _morph_cleanup(seed_mask, open_ksize=3, close_ksize=3)
    seed_mask = _remove_small_components(seed_mask, _cfg_int(seed_cfg, "component_area_min_seed", 12))

    # Stage 2: straight-line locus estimation from seed.
    line_inlier_thr = _cfg_float(roi_cfg, "seed_line_inlier_threshold_px", 7.5)
    line_refine_iters = _cfg_int(roi_cfg, "seed_line_refine_iters", 3)
    line_model = _fit_line_robust(seed_mask, weights=(redness + 1.0), inlier_threshold=line_inlier_thr, max_iters=line_refine_iters)
    if line_model is None:
        return np.empty((0, 2), dtype=np.float32), seed_mask, {
            "success": False,
            "message": "Straight-line locus estimation failed.",
            "seed_points": int(np.sum(seed_mask > 0)),
            "seed_mask": seed_mask,
            "band_mask": np.zeros_like(seed_mask),
            "final_mask": seed_mask,
        }
    locus_x, locus_valid = _build_locus_from_line(
        line_model,
        shape=seed_mask.shape,
        roi_mask=roi,
    )
    if int(np.sum(locus_valid)) < 12:
        return np.empty((0, 2), dtype=np.float32), seed_mask, {
            "success": False,
            "message": "Insufficient straight-line locus coverage.",
            "seed_points": int(np.sum(seed_mask > 0)),
            "seed_mask": seed_mask,
            "band_mask": np.zeros_like(seed_mask),
            "final_mask": seed_mask,
        }

    # Stage 3: locus-guided band ROI.
    band_half = _cfg_int(roi_cfg, "band_half_width_px", 14)
    band_mask = _build_locus_band_mask(locus_x, locus_valid, seed_mask.shape, band_half)
    band_mask = cv2.bitwise_and(band_mask, roi)

    # Stage 4: relaxed extraction for black-square discontinuity.
    black_hue = _hue_dual_mask(
        hue,
        _cfg_int(black_cfg, "hue_low_1", 0),
        _cfg_int(black_cfg, "hue_high_1", 22),
        _cfg_int(black_cfg, "hue_low_2", 156),
        _cfg_int(black_cfg, "hue_high_2", 179),
    )
    black_candidate = (
        black_hue
        & (sat >= _cfg_float(black_cfg, "sat_min_refine_black", 16))
        & (val >= _cfg_float(black_cfg, "val_min_refine_black", 20))
        & (redness >= _cfg_float(black_cfg, "redness_min_refine_black", 8))
        & (red_ratio >= _cfg_float(black_cfg, "rratio_min_refine_black", 1.02))
        & (band_mask > 0)
    ).astype(np.uint8) * 255
    black_dist = _distance_to_locus_mask(
        black_candidate.shape,
        locus_x,
        locus_valid,
        _cfg_float(black_cfg, "dist_to_locus_max_black", 11.0),
    )
    black_candidate = cv2.bitwise_and(black_candidate, black_dist)
    black_candidate = _morph_cleanup(black_candidate, open_ksize=3, close_ksize=5)
    black_refined = _keep_row_runs_near_locus(
        black_candidate,
        locus_x,
        locus_valid,
        _cfg_float(black_cfg, "dist_to_locus_max_black", 11.0),
    )
    black_refined = _remove_small_components(black_refined, _cfg_int(black_cfg, "component_area_min_black", 24))

    # Stage 5: bright white-core + pale-red borders.
    white_dist_max = _cfg_float(white_cfg, "dist_to_locus_max_white", 10.0)
    bright_core = (val >= _cfg_float(white_cfg, "bright_val_min", 176)) & (band_mask > 0)
    sat_cap = _cfg_float(white_cfg, "sat_max_for_whitecore", 120.0)
    if sat_cap > 0:
        bright_core &= sat <= sat_cap

    pale_hue = _hue_dual_mask(
        hue,
        _cfg_int(white_cfg, "pale_red_hue_low_1", 0),
        _cfg_int(white_cfg, "pale_red_hue_high_1", 28),
        _cfg_int(white_cfg, "pale_red_hue_low_2", 148),
        _cfg_int(white_cfg, "pale_red_hue_high_2", 179),
    )
    pale_border = (
        pale_hue
        & (sat >= _cfg_float(white_cfg, "pale_red_sat_min_border", 14))
        & (val >= _cfg_float(white_cfg, "pale_red_val_min_border", 36))
        & (band_mask > 0)
    ).astype(np.uint8)
    border_span = _cfg_int(white_cfg, "border_search_px", 8)
    white_support = np.zeros_like(seed_mask, dtype=np.uint8)
    hgt, wdt = seed_mask.shape
    for y in range(hgt):
        if not locus_valid[y]:
            continue
        x0 = int(round(locus_x[y]))
        x_lo = max(0, int(round(x0 - white_dist_max)))
        x_hi = min(wdt, int(round(x0 + white_dist_max + 1)))
        if x_hi <= x_lo:
            continue
        bright_idx = np.where(bright_core[y, x_lo:x_hi])[0]
        if bright_idx.size == 0:
            continue
        for idx in bright_idx:
            x = x_lo + int(idx)
            left_lo = max(0, x - border_span)
            right_hi = min(wdt, x + border_span + 1)
            left_ok = np.any(pale_border[y, left_lo:x] > 0)
            right_ok = np.any(pale_border[y, x + 1:right_hi] > 0)
            if left_ok or right_ok:
                white_support[y, max(0, x - 1):min(wdt, x + 2)] = 255

    white_support = _morph_cleanup(white_support, open_ksize=0, close_ksize=3)
    white_support = cv2.bitwise_and(white_support, band_mask)

    # Stage 6: final centerline.
    final_mask = cv2.bitwise_or(seed_mask, black_refined)
    final_mask = cv2.bitwise_or(final_mask, white_support)
    final_mask = cv2.bitwise_and(final_mask, band_mask)
    final_mask = _keep_row_runs_near_locus(final_mask, locus_x, locus_valid, white_dist_max + 2.0)
    final_mask = _morph_cleanup(final_mask, open_ksize=0, close_ksize=3)

    center_points = _centerline_from_mask(
        final_mask,
        redness + (_cfg_float(roi_cfg, "white_core_weight", 0.65) * val),
        min_points=_cfg_int(roi_cfg, "min_points_final", 22),
    )
    if center_points.shape[0] >= 6:
        y_vals = center_points[:, 1].astype(np.int32)
        x_vals = center_points[:, 0].astype(np.float32)
        x_vals = _smooth_1d(
            x_vals,
            median_window=max(3, _cfg_int(roi_cfg, "median_window_rows", 9)),
            sigma=max(0.1, _cfg_float(roi_cfg, "smoothing_sigma_rows", 3.0)),
        )
        center_points = np.column_stack((x_vals, y_vals.astype(np.float32)))

    # Hard reject center points far from the straight line locus.
    line_dist_final = _cfg_float(roi_cfg, "line_distance_threshold_final", 6.0)
    if center_points.shape[0] > 0:
        d = _point_line_distance(center_points, line_model)
        keep = d <= float(max(1.0, line_dist_final))
        center_points = center_points[keep]

    success = center_points.shape[0] >= _cfg_int(roi_cfg, "min_points_final", 22)
    metrics: dict[str, object] = {
        "success": bool(success),
        "seed_points": int(np.count_nonzero(seed_mask)),
        "final_points": int(center_points.shape[0]),
        "seed_mask": seed_mask,
        "band_mask": band_mask,
        "black_refined_mask": black_refined,
        "white_support_mask": white_support,
        "final_mask": final_mask,
        "locus_x": locus_x,
        "locus_valid": locus_valid,
        "line_model": line_model,
    }
    return center_points.astype(np.float32), final_mask, metrics


def extract_horus_calibration_centerline(
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    *,
    spectrum: Optional[dict[str, object]] = None,
    reference_bgr: Optional[np.ndarray] = None,
    chessboard_corners: Optional[np.ndarray] = None,
    inner_cols: Optional[int] = None,
    inner_rows: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | bool]]:
    if image_bgr is None or image_bgr.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros((1, 1), dtype=np.uint8), {"success": False}
    if roi_mask is None:
        return np.empty((0, 2), dtype=np.float32), np.zeros(image_bgr.shape[:2], dtype=np.uint8), {"success": False}

    roi = roi_mask.astype(np.uint8)
    if roi.max() <= 1:
        roi = (roi > 0).astype(np.uint8) * 255
    ref_cfg = _cfg_section(spectrum or {}, "reference_line")
    min_points = max(12, _cfg_int(ref_cfg, "min_points", 20))
    scales = ref_cfg.get("scales", [1.0, 1.5, 2.0, 2.5])
    if not isinstance(scales, list) or not scales:
        scales = [1.0, 1.5, 2.0, 2.5]
    scales_f = [float(s) for s in scales if float(s) > 0.0]
    if not scales_f:
        scales_f = [1.0, 1.5, 2.0, 2.5]

    likelihood = _ref_compute_laser_likelihood(image_bgr)
    _, wide_roi = _ref_extract_wide_roi(
        likelihood=likelihood,
        roi_mask=roi,
        scales=scales_f,
        otsu_floor=_cfg_int(ref_cfg, "otsu_floor_threshold", 20),
    )
    center_cfg = default_centerline_config()
    dial_cfg = _cfg_section(spectrum or {}, "centerline_from_wide_roi")
    for key in center_cfg:
        if key in dial_cfg:
            center_cfg[key] = dial_cfg[key]  # type: ignore[assignment]
    center_cfg["band_half_width"] = max(1, int(center_cfg.get("band_half_width", 1)))
    center_cfg["band_half_width"] = max(
        int(center_cfg["band_half_width"]),
        max(1, _cfg_int(ref_cfg, "narrow_band_radius", 1)),
    )

    points, centerline_mask, narrow_band_mask, center_metrics = centerline_from_roi(
        image_bgr=image_bgr,
        roi_mask=wide_roi,
        config=center_cfg,
        likelihood_map=likelihood,
    )

    final_mask = cv2.bitwise_and(narrow_band_mask, roi)
    points_uv = (
        np.asarray([[float(p["x"]), float(p["y"])] for p in points], dtype=np.float32)
        if points
        else np.empty((0, 2), dtype=np.float32)
    )
    if points_uv.shape[0] < min_points:
        return np.empty((0, 2), dtype=np.float32), final_mask, {
            "success": False,
            "points_count": int(points_uv.shape[0]),
            "message": "Reference line detector found too few points.",
        }

    line_model: np.ndarray | None = None
    if points_uv.shape[0] >= 6:
        try:
            line_model = cv2.fitLine(points_uv.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).reshape(4).astype(np.float32)
        except Exception:  # noqa: BLE001
            line_model = None
    row_coverage = float(len(np.unique(np.round(points_uv[:, 1]).astype(np.int32)))) / max(1.0, float(image_bgr.shape[0]))
    metrics: dict[str, float | int | bool] = {
        "success": True,
        "points_count": int(points_uv.shape[0]),
        "mask_pixels": int(np.count_nonzero(final_mask)),
        "row_coverage": float(row_coverage),
        "rows_processed": int(center_metrics.get("rows_processed", 0)),
        "gaps_filled": int(center_metrics.get("gaps_filled", 0)),
        "valid_points": int(center_metrics.get("valid_points", int(points_uv.shape[0]))),
        "line_model": line_model if line_model is not None else np.array([], dtype=np.float32),
        "detector": "reference_line_detection_main_py_centerline_from_wide_roi",
    }
    return points_uv, final_mask, metrics


def _ref_robust_normalize(arr: np.ndarray, low_q: float = 1.0, high_q: float = 99.0) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    lo = float(np.percentile(a, low_q))
    hi = float(np.percentile(a, high_q))
    if hi <= lo + 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _ref_compute_laser_likelihood(image_bgr: np.ndarray) -> np.ndarray:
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
    c1 = _ref_robust_normalize(redness)
    c2 = _ref_robust_normalize(red_ratio)
    c3 = _ref_robust_normalize(red_diff)
    c4 = _ref_robust_normalize(hsv_prior)
    c5 = _ref_robust_normalize(val)
    likelihood = 0.34 * c1 + 0.24 * c2 + 0.22 * c3 + 0.15 * c4 + 0.05 * c5
    return cv2.GaussianBlur(np.clip(likelihood, 0.0, 1.0).astype(np.float32, copy=False), (0, 0), 0.8)


def _ref_sample_bilinear(src: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = src.shape[:2]
    x = np.clip(xs, 0.0, float(w - 1))
    y = np.clip(ys, 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    dx = x - x0
    dy = y - y0
    Ia = src[y0, x0]
    Ib = src[y0, x1]
    Ic = src[y1, x0]
    Id = src[y1, x1]
    wa = (1.0 - dx) * (1.0 - dy)
    wb = dx * (1.0 - dy)
    wc = (1.0 - dx) * dy
    wd = dx * dy
    return (Ia * wa) + (Ib * wb) + (Ic * wc) + (Id * wd)


def _ref_hessian_ridge_response(likelihood: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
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
    pick_l1 = np.abs(l1) >= np.abs(l2)
    ln = np.where(pick_l1, l1, l2)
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
    d1 = ix * nx + iy * ny
    d2 = nx * nx * ixx + 2.0 * nx * ny * ixy + ny * ny * iyy
    t = -d1 / (d2 + 1e-8)
    ridge = np.maximum(-ln, 0.0)
    ridge = ridge * (d2 < 0.0) * (np.abs(t) <= 0.6)
    h, w = likelihood.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    p = _ref_sample_bilinear(ridge, xx + nx, yy + ny)
    m = _ref_sample_bilinear(ridge, xx - nx, yy - ny)
    nms = (ridge >= p) & (ridge > m) & (ridge > 0.0)
    return (ridge * nms).astype(np.float32), nms.astype(np.uint8)


def _ref_multiscale_ridge(likelihood: np.ndarray, scales: list[float]) -> tuple[np.ndarray, np.ndarray]:
    best = np.zeros_like(likelihood, dtype=np.float32)
    best_sigma = np.zeros_like(likelihood, dtype=np.float32)
    for sigma in scales:
        resp, _ = _ref_hessian_ridge_response(likelihood, float(sigma))
        update = resp > best
        best[update] = resp[update]
        best_sigma[update] = float(sigma)
    return best, best_sigma


def _ref_threshold_ridge_response(resp: np.ndarray, otsu_floor: int) -> np.ndarray:
    if not np.any(resp > 0):
        return np.zeros_like(resp, dtype=np.uint8)
    resp_u8 = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t_otsu, _ = cv2.threshold(resp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(int(otsu_floor), int(t_otsu))
    return (resp_u8 >= t).astype(np.uint8) * 255


def _ref_keep_best_component(centerline: np.ndarray, response: np.ndarray) -> np.ndarray:
    if not np.any(centerline > 0):
        return np.zeros_like(centerline, dtype=np.uint8)
    link = cv2.dilate((centerline > 0).astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((link > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return (centerline > 0).astype(np.uint8) * 255
    best_label = 0
    best_score = -1.0
    for lbl in range(1, count):
        comp = labels == lbl
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        integrated = float(response[comp].sum())
        score = integrated + 0.5 * area
        if score > best_score:
            best_score = score
            best_label = lbl
    keep = (labels == best_label) & (centerline > 0)
    return keep.astype(np.uint8) * 255


def _ref_centerline_to_band(centerline: np.ndarray, radius: int, close_kernel: int = 3) -> np.ndarray:
    if not np.any(centerline > 0):
        return np.zeros_like(centerline, dtype=np.uint8)
    r = max(1, int(radius))
    k = (2 * r) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    band = cv2.dilate((centerline > 0).astype(np.uint8) * 255, kernel, iterations=1)
    ck = max(3, int(close_kernel))
    if ck % 2 == 0:
        ck += 1
    return cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8), iterations=1)


def _ref_centerline_to_band_sigma(centerline: np.ndarray, sigma_map: np.ndarray) -> np.ndarray:
    if not np.any(centerline > 0):
        return np.zeros_like(centerline, dtype=np.uint8)
    sigmas = sigma_map[centerline > 0]
    rad = 2 if sigmas.size == 0 else int(np.clip(np.round(np.median(sigmas) * 1.6), 1, 5))
    return _ref_centerline_to_band(centerline, radius=rad, close_kernel=3)


def _ref_extract_wide_roi(
    *,
    likelihood: np.ndarray,
    roi_mask: np.ndarray,
    scales: list[float],
    otsu_floor: int,
) -> tuple[np.ndarray, np.ndarray]:
    resp, sigma_map = _ref_multiscale_ridge(likelihood, scales)
    centerline = _ref_threshold_ridge_response(resp, otsu_floor)
    centerline = cv2.bitwise_and(centerline, roi_mask)
    centerline = _ref_keep_best_component(centerline, resp)
    wide = _ref_centerline_to_band_sigma(centerline, sigma_map)
    wide = cv2.bitwise_and(wide, roi_mask)
    return centerline, wide


def _ref_rotate_with_bounds(src: np.ndarray, angle_deg: float, interp: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = src.shape[:2]
    center = (w * 0.5, h * 0.5)
    m = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    cos = float(abs(m[0, 0]))
    sin = float(abs(m[0, 1]))
    new_w = int(np.ceil((h * sin) + (w * cos)))
    new_h = int(np.ceil((h * cos) + (w * sin)))
    m[0, 2] += (new_w * 0.5) - center[0]
    m[1, 2] += (new_h * 0.5) - center[1]
    rotated = cv2.warpAffine(src, m, (new_w, new_h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated, cv2.invertAffineTransform(m)


def _ref_estimate_dominant_angle_deg(mask: np.ndarray) -> float:
    ys, xs = np.where(mask > 0)
    if xs.size < 10:
        return 90.0
    pts = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    vx_f = float(vx[0]) if np.ndim(vx) > 0 else float(vx)
    vy_f = float(vy[0]) if np.ndim(vy) > 0 else float(vy)
    return float(np.degrees(np.arctan2(vy_f, vx_f)))


def _ref_robust_profile_center(x_coords: np.ndarray, profile: np.ndarray) -> tuple[float, float]:
    if x_coords.size < 3 or profile.size != x_coords.size:
        return float("nan"), 0.0
    p = profile.astype(np.float32, copy=False)
    x = x_coords.astype(np.float32, copy=False)
    base = float(np.percentile(p, 20.0))
    sig = np.clip(p - base, 0.0, None)
    if not np.any(sig > 0):
        return float("nan"), 0.0
    clip_hi = float(np.percentile(sig[sig > 0], 90.0))
    w = np.minimum(sig, clip_hi) if clip_hi > 1e-8 else sig
    w_sum = float(w.sum())
    if w_sum <= 1e-8:
        return float("nan"), 0.0
    centroid = float((x * w).sum() / w_sum)
    peak = int(np.argmax(sig))
    para_ok = False
    para_x = centroid
    if 0 < peak < (sig.size - 1):
        y1 = float(sig[peak - 1])
        y2 = float(sig[peak])
        y3 = float(sig[peak + 1])
        den = y1 - 2.0 * y2 + y3
        if abs(den) > 1e-8:
            d = 0.5 * (y1 - y3) / den
            if abs(d) <= 1.5:
                para_x = float(x[peak] + d)
                para_ok = True
    center = 0.7 * para_x + 0.3 * centroid if para_ok else centroid
    confidence = float(sig.max() + 0.25 * (w_sum / (sig.size + 1e-8)))
    return center, confidence


def _ref_smooth_1d_profile(values: np.ndarray, sigma: float) -> np.ndarray:
    arr = values.astype(np.float32, copy=False)
    if arr.size < 3:
        return arr.copy()
    s = max(0.1, float(sigma))
    k = max(3, int(math.ceil(s * 3.0) * 2 + 1))
    kernel = cv2.getGaussianKernel(k, s).reshape(-1).astype(np.float32)
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _ref_improved_gray_gravity_center(
    x_coords: np.ndarray,
    profile: np.ndarray,
    *,
    smooth_sigma: float,
    peak_ratio: float,
    gamma: float,
    min_half_window: int,
    max_half_window: int,
) -> tuple[float, float]:
    if x_coords.size < 3 or profile.size != x_coords.size:
        return float("nan"), 0.0

    p = _ref_smooth_1d_profile(profile.astype(np.float32, copy=False), sigma=smooth_sigma)
    x = x_coords.astype(np.float32, copy=False)
    base = float(np.percentile(p, 18.0))
    sig = np.clip(p - base, 0.0, None)
    if not np.any(sig > 0):
        return float("nan"), 0.0

    peak = int(np.argmax(sig))
    peak_val = float(sig[peak])
    if peak_val <= 1e-8:
        return float("nan"), 0.0

    ratio = float(np.clip(peak_ratio, 0.08, 0.8))
    half_min = max(1, int(min_half_window))
    half_max = max(half_min + 1, int(max_half_window))
    th = peak_val * ratio

    left = peak
    while left > 0 and (peak - left) < half_max and sig[left - 1] >= th:
        left -= 1
    right = peak
    n = sig.size
    while right < (n - 1) and (right - peak) < half_max and sig[right + 1] >= th:
        right += 1

    # Guarantee a minimum support window around the peak.
    left = max(0, min(left, peak - half_min))
    right = min(n - 1, max(right, peak + half_min))
    if right <= left:
        return float("nan"), 0.0

    run_x = x[left:right + 1]
    run_s = sig[left:right + 1]
    g = max(1.0, float(gamma))
    weights = np.power(np.maximum(run_s, 1e-6), g).astype(np.float32)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-8:
        return float("nan"), 0.0
    x_gg = float(np.sum(run_x * weights) / w_sum)

    # Sub-pixel parabolic correction around local peak.
    x_para = x_gg
    if 0 < peak < (n - 1):
        y1 = float(sig[peak - 1])
        y2 = float(sig[peak])
        y3 = float(sig[peak + 1])
        den = y1 - (2.0 * y2) + y3
        if abs(den) > 1e-8:
            d = 0.5 * (y1 - y3) / den
            if abs(d) <= 1.5:
                x_para = float(x[peak] + d)

    center = (0.75 * x_gg) + (0.25 * x_para)
    span = float(right - left + 1)
    confidence = float((peak_val * 1.2) + (np.sqrt(max(w_sum, 1e-6)) * 0.35) - (0.04 * span))
    return center, confidence


def _ref_row_run_candidates(
    likelihood_row: np.ndarray,
    roi_row: np.ndarray,
    profile_cfg: dict[str, float | int],
) -> list[tuple[float, float]]:
    idx = np.where(roi_row > 0)[0]
    if idx.size < 3:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)
    out: list[tuple[float, float]] = []
    for run in runs:
        if run.size < 3:
            continue
        cx, conf = _ref_improved_gray_gravity_center(
            run.astype(np.float32),
            likelihood_row[run],
            smooth_sigma=float(profile_cfg.get("smooth_sigma", 1.0)),
            peak_ratio=float(profile_cfg.get("peak_ratio", 0.26)),
            gamma=float(profile_cfg.get("gamma", 1.28)),
            min_half_window=int(profile_cfg.get("min_half_window", 2)),
            max_half_window=int(profile_cfg.get("max_half_window", 10)),
        )
        if np.isnan(cx):
            cx, conf = _ref_robust_profile_center(run.astype(np.float32), likelihood_row[run])
        if not np.isnan(cx):
            out.append((float(cx), float(conf)))
    return out


def _ref_extract_row_centers(
    likelihood: np.ndarray,
    roi_mask: np.ndarray,
    profile_cfg: dict[str, float | int],
) -> tuple[np.ndarray, np.ndarray]:
    h, _ = roi_mask.shape
    x_by_row = np.full(h, np.nan, dtype=np.float32)
    conf_by_row = np.zeros(h, dtype=np.float32)
    for y in range(h):
        candidates = _ref_row_run_candidates(likelihood[y], roi_mask[y], profile_cfg)
        if not candidates:
            continue
        best_x, best_conf = max(candidates, key=lambda t: t[1])
        x_by_row[y] = float(best_x)
        conf_by_row[y] = float(best_conf)
    return x_by_row, conf_by_row


def _ref_enforce_max_jump(x_by_row: np.ndarray, conf_by_row: np.ndarray, max_jump: float) -> np.ndarray:
    x = x_by_row.copy()
    valid_rows = np.where(~np.isnan(x))[0]
    if valid_rows.size < 2:
        return x
    anchor_idx = int(valid_rows[np.argmax(conf_by_row[valid_rows])])
    prev_row = anchor_idx
    prev_x = float(x[anchor_idx])
    for y in range(anchor_idx + 1, x.size):
        if np.isnan(x[y]):
            continue
        gap = max(1, y - prev_row)
        allowed = float(max_jump) * gap
        if abs(float(x[y]) - prev_x) > allowed:
            x[y] = np.nan
            continue
        prev_row = y
        prev_x = float(x[y])
    prev_row = anchor_idx
    prev_x = float(x[anchor_idx])
    for y in range(anchor_idx - 1, -1, -1):
        if np.isnan(x[y]):
            continue
        gap = max(1, prev_row - y)
        allowed = float(max_jump) * gap
        if abs(float(x[y]) - prev_x) > allowed:
            x[y] = np.nan
            continue
        prev_row = y
        prev_x = float(x[y])
    return x


def _ref_pick_center_near_prediction(
    likelihood_row: np.ndarray,
    roi_row: np.ndarray,
    pred_x: float,
    search_half: int,
    profile_cfg: dict[str, float | int],
) -> tuple[float, float]:
    candidates = _ref_row_run_candidates(likelihood_row, roi_row, profile_cfg)
    if not candidates:
        return float("nan"), 0.0
    best_x = float("nan")
    best_conf = 0.0
    best_score = -1e12
    for cx, conf in candidates:
        dist = abs(cx - pred_x)
        penalty = 0.22 * dist
        if dist > float(search_half):
            penalty += 0.35 * (dist - float(search_half))
        score = conf - penalty
        if score > best_score:
            best_score = score
            best_x = cx
            best_conf = conf
    return float(best_x), float(best_conf)


def _ref_reconnect_broken_centerline(
    x_by_row: np.ndarray,
    conf_by_row: np.ndarray,
    likelihood: np.ndarray,
    roi_mask: np.ndarray,
    max_interp_gap: int,
    search_half: int,
    profile_cfg: dict[str, float | int],
) -> tuple[np.ndarray, np.ndarray]:
    x = x_by_row.copy()
    conf = conf_by_row.copy()
    roi_rows = np.where(np.any(roi_mask > 0, axis=1))[0]
    if roi_rows.size == 0:
        return x, conf
    valid = np.where(~np.isnan(x))[0]
    if valid.size < 2:
        return x, conf
    for i in range(valid.size - 1):
        y0 = int(valid[i]); y1 = int(valid[i + 1])
        if y1 <= y0 + 1:
            continue
        gap = y1 - y0 - 1
        x0 = float(x[y0]); x1 = float(x[y1])
        slope = (x1 - x0) / float(y1 - y0)
        can_interp = gap <= int(max_interp_gap)
        for y in range(y0 + 1, y1):
            if not np.any(roi_mask[y] > 0) or not np.isnan(x[y]):
                continue
            pred = x0 + slope * float(y - y0)
            cx, cconf = _ref_pick_center_near_prediction(
                likelihood[y],
                roi_mask[y],
                pred_x=pred,
                search_half=search_half,
                profile_cfg=profile_cfg,
            )
            if not np.isnan(cx):
                x[y] = cx
                conf[y] = max(conf[y], cconf)
            elif can_interp:
                x[y] = pred
                conf[y] = max(conf[y], min(conf[y0], conf[y1]) * 0.6)
    valid2 = np.where(~np.isnan(x))[0]
    if valid2.size < 2:
        return x, conf
    y_start = int(roi_rows.min())
    y_end = int(roi_rows.max())
    nfit = min(6, valid2.size)
    first_rows = valid2[:nfit]
    last_rows = valid2[-nfit:]
    start_slope = float(np.polyfit(first_rows.astype(np.float32), x[first_rows].astype(np.float32), 1)[0]) if nfit >= 2 else 0.0
    end_slope = float(np.polyfit(last_rows.astype(np.float32), x[last_rows].astype(np.float32), 1)[0]) if nfit >= 2 else 0.0
    head = int(valid2[0])
    for y in range(head - 1, y_start - 1, -1):
        if not np.any(roi_mask[y] > 0):
            continue
        pred = float(x[head]) - start_slope * float(head - y)
        cx, cconf = _ref_pick_center_near_prediction(
            likelihood[y],
            roi_mask[y],
            pred_x=pred,
            search_half=search_half,
            profile_cfg=profile_cfg,
        )
        if not np.isnan(cx):
            x[y] = cx
            conf[y] = max(conf[y], cconf)
        else:
            x[y] = pred
            conf[y] = max(conf[y], conf[head] * 0.35)
    tail = int(valid2[-1])
    for y in range(tail + 1, y_end + 1):
        if not np.any(roi_mask[y] > 0):
            continue
        pred = float(x[tail]) + end_slope * float(y - tail)
        cx, cconf = _ref_pick_center_near_prediction(
            likelihood[y],
            roi_mask[y],
            pred_x=pred,
            search_half=search_half,
            profile_cfg=profile_cfg,
        )
        if not np.isnan(cx):
            x[y] = cx
            conf[y] = max(conf[y], cconf)
        else:
            x[y] = pred
            conf[y] = max(conf[y], conf[tail] * 0.35)
    return x, conf


def _ref_smooth_centerline(x_by_row: np.ndarray) -> np.ndarray:
    out = x_by_row.copy()
    rows = np.where(~np.isnan(out))[0]
    if rows.size < 3:
        return out
    vals = out[rows].astype(np.float32)
    vals = _smooth_1d(vals, median_window=5, sigma=1.6)
    out[:] = np.nan
    out[rows] = vals.astype(np.float32)
    return out


def _ref_rasterize_centerline(
    points: list[dict[str, float]],
    shape_hw: tuple[int, int],
    band_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape_hw
    center = np.zeros((h, w), dtype=np.uint8)
    for pt in points:
        x = int(round(float(pt["x"])))
        y = int(round(float(pt["y"])))
        if 0 <= x < w and 0 <= y < h:
            center[y, x] = 255
    if band_radius <= 0:
        return center, center.copy()
    k = (2 * int(band_radius)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    band = cv2.dilate(center, kernel, iterations=1)
    return center, band


def _ref_points_from_mask(mask: np.ndarray) -> list[dict[str, float]]:
    ys, xs = np.where(mask > 0)
    return [{"x": float(x), "y": float(y), "confidence": 1.0} for y, x in zip(ys.tolist(), xs.tolist())]


def _ref_centerline_from_roi(
    *,
    image_bgr: np.ndarray,
    likelihood: np.ndarray,
    roi_mask: np.ndarray,
    band_radius: int,
    max_jump_1: float,
    max_jump_2: float,
    max_interp_gap: int,
    search_half: int,
    profile_cfg: dict[str, float | int],
) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray]:
    h, w = image_bgr.shape[:2]
    roi = (roi_mask > 0).astype(np.uint8) * 255
    if not np.any(roi > 0):
        return [], np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)
    angle = _ref_estimate_dominant_angle_deg(roi)
    rotate_deg = 90.0 - angle
    like_rot, m_inv = _ref_rotate_with_bounds(likelihood, rotate_deg, cv2.INTER_LINEAR)
    roi_rot, _ = _ref_rotate_with_bounds(roi, rotate_deg, cv2.INTER_NEAREST)
    x_rows, conf_rows = _ref_extract_row_centers(like_rot, roi_rot, profile_cfg)
    x_rows = _ref_enforce_max_jump(x_rows, conf_rows, max_jump=max_jump_1)
    x_rows, conf_rows = _ref_reconnect_broken_centerline(
        x_by_row=x_rows,
        conf_by_row=conf_rows,
        likelihood=like_rot,
        roi_mask=roi_rot,
        max_interp_gap=max_interp_gap,
        search_half=search_half,
        profile_cfg=profile_cfg,
    )
    x_rows = _ref_enforce_max_jump(x_rows, conf_rows, max_jump=max_jump_2)
    x_rows = _ref_smooth_centerline(x_rows)
    rot_rows = np.where(~np.isnan(x_rows))[0]
    points: list[dict[str, float]] = []
    for y_r in rot_rows.tolist():
        x_r = float(x_rows[y_r])
        x_o = float(m_inv[0, 0] * x_r + m_inv[0, 1] * y_r + m_inv[0, 2])
        y_o = float(m_inv[1, 0] * x_r + m_inv[1, 1] * y_r + m_inv[1, 2])
        if 0.0 <= x_o < float(w) and 0.0 <= y_o < float(h):
            points.append({"x": x_o, "y": y_o, "confidence": float(conf_rows[y_r])})
    center_mask, band_mask = _ref_rasterize_centerline(points, (h, w), band_radius=band_radius)
    return points, center_mask, band_mask


def _obtain_channel(image_bgr: np.ndarray, channel_name: str) -> np.ndarray:
    mode = str(channel_name or "R (RGB)")
    if mode == "Cr (YCrCb)":
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    if mode == "U (YUV)":
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YUV)[:, :, 1]
    return image_bgr[:, :, 2]


def _window_mask(image: np.ndarray, window_value: int) -> np.ndarray:
    if window_value <= 0:
        return image
    height, width = image.shape[:2]
    peak = image.argmax(axis=1)
    rows = np.arange(height, dtype=np.int32)
    low = np.clip(peak.astype(np.int32) - window_value, 0, width - 1)
    high = np.clip(peak.astype(np.int32) + window_value + 1, 0, width)
    mask = np.zeros_like(image, dtype=np.uint8)
    for row, lo, hi in zip(rows, low, high):
        if hi > lo and int(image[row].max()) > 0:
            mask[row, lo:hi] = 255
    return cv2.bitwise_and(image, mask)


def _row_weighted_centerline(segmented: np.ndarray) -> np.ndarray:
    s = segmented.sum(axis=1).astype(np.float64)
    valid_rows = np.where(s > 0.0)[0]
    if valid_rows.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    weights = np.arange(segmented.shape[1], dtype=np.float64)[None, :]
    u = (weights * segmented).sum(axis=1)[valid_rows] / s[valid_rows]
    v = valid_rows.astype(np.float64)
    return np.column_stack((u, v))


def _refine_sgf(points_uv: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    if points_uv.shape[0] < 3:
        return points_uv
    order = np.argsort(points_uv[:, 1])
    pts = points_uv[order].copy()
    y = pts[:, 1].astype(np.int32)
    splits = np.where(np.diff(y) > 1)[0] + 1
    segments = np.split(np.arange(len(y)), splits)
    for seg in segments:
        if seg.size < 3:
            continue
        values = pts[seg, 0]
        ksize = max(3, int(math.ceil(sigma * 3) * 2 + 1))
        kernel = cv2.getGaussianKernel(ksize, sigma).reshape(-1)
        pad = ksize // 2
        padded = np.pad(values, (pad, pad), mode="edge")
        smooth = np.convolve(padded, kernel, mode="valid")
        pts[seg, 0] = smooth
    return pts


def _refine_ransac(points_uv: np.ndarray, trials: int = 120, residual_threshold: float = 2.5) -> np.ndarray:
    if points_uv.shape[0] < 4:
        return points_uv
    pts = points_uv.copy()
    x = pts[:, 0]
    y = pts[:, 1]
    rng = np.random.default_rng(12345)
    best_inliers: Optional[np.ndarray] = None
    best_count = 0
    for _ in range(trials):
        idx = rng.choice(len(pts), size=2, replace=False)
        y0, y1 = y[idx[0]], y[idx[1]]
        x0, x1 = x[idx[0]], x[idx[1]]
        if abs(y1 - y0) < 1e-6:
            continue
        a = (x1 - x0) / (y1 - y0)
        b = x0 - (a * y0)
        residual = np.abs(x - (a * y + b))
        inliers = residual < residual_threshold
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers
    if best_inliers is None or best_count < max(4, len(pts) // 4):
        return pts
    yi = y[best_inliers]
    xi = x[best_inliers]
    a_fit, b_fit = np.polyfit(yi, xi, 1)
    pts[:, 0] = (a_fit * y) + b_fit
    return pts


def _cfg_section(spectrum: dict[str, object], key: str) -> dict[str, object]:
    section = spectrum.get(key) if isinstance(spectrum, dict) else None
    if isinstance(section, dict):
        return section
    return {}


def _cfg_int(section: dict[str, object], key: str, default: int) -> int:
    try:
        return int(section.get(key, default))
    except Exception:  # noqa: BLE001
        return int(default)


def _cfg_float(section: dict[str, object], key: str, default: float) -> float:
    try:
        return float(section.get(key, default))
    except Exception:  # noqa: BLE001
        return float(default)


def _cfg_rgb(section: dict[str, object], key: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    raw = section.get(key, default)
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        try:
            r = int(np.clip(raw[0], 0, 255))
            g = int(np.clip(raw[1], 0, 255))
            b = int(np.clip(raw[2], 0, 255))
            return (r, g, b)
        except Exception:  # noqa: BLE001
            return default
    return default


def _rgb_range_mask(
    rgb: np.ndarray,
    low_rgb: tuple[int, int, int],
    high_rgb: tuple[int, int, int],
    expand_rgb: tuple[int, int, int],
) -> np.ndarray:
    low = np.array(
        [
            max(0, int(min(low_rgb[0], high_rgb[0]) - expand_rgb[0])),
            max(0, int(min(low_rgb[1], high_rgb[1]) - expand_rgb[1])),
            max(0, int(min(low_rgb[2], high_rgb[2]) - expand_rgb[2])),
        ],
        dtype=np.int16,
    )
    high = np.array(
        [
            min(255, int(max(low_rgb[0], high_rgb[0]) + expand_rgb[0])),
            min(255, int(max(low_rgb[1], high_rgb[1]) + expand_rgb[1])),
            min(255, int(max(low_rgb[2], high_rgb[2]) + expand_rgb[2])),
        ],
        dtype=np.int16,
    )
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    return (r >= low[0]) & (r <= high[0]) & (g >= low[1]) & (g <= high[1]) & (b >= low[2]) & (b <= high[2])


def _build_checker_square_masks(
    *,
    image_shape: tuple[int, int],
    corners: np.ndarray,
    inner_cols: int,
    inner_rows: int,
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    hgt, wdt = image_shape[:2]
    flat = corners.reshape(-1, 2).astype(np.float32)
    if flat.shape[0] != int(inner_cols * inner_rows):
        z = np.zeros((hgt, wdt), dtype=np.uint8)
        return z, z
    try:
        grid = flat.reshape(inner_rows, inner_cols, 2)
    except Exception:  # noqa: BLE001
        z = np.zeros((hgt, wdt), dtype=np.uint8)
        return z, z

    src = np.array(
        [
            grid[0, 0],
            grid[0, inner_cols - 1],
            grid[inner_rows - 1, inner_cols - 1],
            grid[inner_rows - 1, 0],
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0, 0.0],
            [float(inner_cols - 1), 0.0],
            [float(inner_cols - 1), float(inner_rows - 1)],
            [0.0, float(inner_rows - 1)],
        ],
        dtype=np.float32,
    )
    h_inv = cv2.getPerspectiveTransform(src, dst)
    h_fwd = cv2.getPerspectiveTransform(dst, src)

    # Determine checker parity orientation from image intensity.
    parity_means = [[], []]
    for iy in range(inner_rows - 1):
        for ix in range(inner_cols - 1):
            bx = ix + 0.5
            by = iy + 0.5
            pt = cv2.perspectiveTransform(np.array([[[bx, by]]], dtype=np.float32), h_fwd)[0, 0]
            px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
            if 0 <= px < wdt and 0 <= py < hgt:
                parity_means[(ix + iy) % 2].append(int(gray[py, px]))
    p0 = float(np.mean(parity_means[0])) if parity_means[0] else 127.0
    p1 = float(np.mean(parity_means[1])) if parity_means[1] else 127.0
    black_parity = 0 if p0 < p1 else 1

    scale = 40
    cw = max(1, (inner_cols - 1) * scale)
    ch = max(1, (inner_rows - 1) * scale)
    board_black = np.zeros((ch, cw), dtype=np.uint8)
    board_white = np.zeros((ch, cw), dtype=np.uint8)
    for iy in range(inner_rows - 1):
        for ix in range(inner_cols - 1):
            x0 = ix * scale
            x1 = (ix + 1) * scale
            y0 = iy * scale
            y1 = (iy + 1) * scale
            if ((ix + iy) % 2) == black_parity:
                board_black[y0:y1, x0:x1] = 255
            else:
                board_white[y0:y1, x0:x1] = 255

    dst_img = np.array(
        [
            [0.0, 0.0],
            [float(cw - 1), 0.0],
            [float(cw - 1), float(ch - 1)],
            [0.0, float(ch - 1)],
        ],
        dtype=np.float32,
    )
    h_to_img = cv2.getPerspectiveTransform(dst_img, src)
    black_img = cv2.warpPerspective(board_black, h_to_img, (wdt, hgt), flags=cv2.INTER_NEAREST)
    white_img = cv2.warpPerspective(board_white, h_to_img, (wdt, hgt), flags=cv2.INTER_NEAREST)
    return black_img, white_img


def _hue_dual_mask(
    hue: np.ndarray,
    low1: int,
    high1: int,
    low2: int,
    high2: int,
) -> np.ndarray:
    m1 = (hue >= int(low1)) & (hue <= int(high1))
    m2 = (hue >= int(low2)) & (hue <= int(high2))
    return m1 | m2


def _morph_cleanup(mask: np.ndarray, open_ksize: int, close_ksize: int) -> np.ndarray:
    out = mask.copy()
    if open_ksize and open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_ksize), int(open_ksize)))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=1)
    if close_ksize and close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(close_ksize), int(close_ksize)))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=1)
    return out


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    keep = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= int(min_area):
            keep[labels == label] = 255
    return keep


def _estimate_locus(
    seed_mask: np.ndarray,
    weights: np.ndarray,
    *,
    max_gap_rows: int,
    median_window: int,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    hgt, wdt = seed_mask.shape
    locus = np.full((hgt,), np.nan, dtype=np.float32)
    ys = np.where(np.any(seed_mask > 0, axis=1))[0]
    for y in ys:
        xs = np.where(seed_mask[y] > 0)[0]
        if xs.size == 0:
            continue
        w = weights[y, xs].astype(np.float32)
        denom = float(np.sum(w))
        if denom <= 1e-6:
            continue
        locus[y] = float(np.sum(xs.astype(np.float32) * w) / denom)

    valid = ~np.isnan(locus)
    if int(np.sum(valid)) < 3:
        return locus, valid
    locus = _interpolate_short_gaps(locus, valid, max_gap_rows=max_gap_rows)
    valid = ~np.isnan(locus)
    if int(np.sum(valid)) < 3:
        return locus, valid

    x = locus.copy()
    valid_idx = np.where(valid)[0]
    smooth_vals = _smooth_1d(x[valid_idx], median_window=median_window, sigma=sigma)
    x[valid_idx] = smooth_vals
    x = np.clip(x, 0, wdt - 1)
    return x, valid


def _fit_line_robust(
    seed_mask: np.ndarray,
    *,
    weights: np.ndarray,
    inlier_threshold: float,
    max_iters: int,
) -> Optional[np.ndarray]:
    ys, xs = np.where(seed_mask > 0)
    if xs.size < 16:
        return None
    points = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    cur = points
    thr = float(max(1.5, inlier_threshold))
    iters = max(1, int(max_iters))
    for _ in range(iters):
        if cur.shape[0] < 12:
            break
        vx, vy, x0, y0 = cv2.fitLine(cur, cv2.DIST_L2, 0, 0.01, 0.01).reshape(4).astype(np.float32)
        model = np.array([vx, vy, x0, y0], dtype=np.float32)
        d = _point_line_distance(cur, model)
        keep = d <= thr
        if int(np.sum(keep)) >= max(12, int(cur.shape[0] * 0.45)):
            next_cur = cur[keep]
            if next_cur.shape[0] == cur.shape[0]:
                break
            cur = next_cur
        else:
            break
    if cur.shape[0] < 12:
        return None
    vx, vy, x0, y0 = cv2.fitLine(cur, cv2.DIST_L2, 0, 0.01, 0.01).reshape(4).astype(np.float32)
    return np.array([vx, vy, x0, y0], dtype=np.float32)


def _build_locus_from_line(
    line_model: np.ndarray,
    *,
    shape: tuple[int, int],
    roi_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    hgt, wdt = shape[:2]
    vx, vy, x0, y0 = [float(v) for v in line_model.reshape(4)]
    locus = np.full((hgt,), np.nan, dtype=np.float32)
    valid = np.zeros((hgt,), dtype=bool)
    roi_rows = np.any(roi_mask > 0, axis=1)
    if abs(vy) < 1e-6:
        x_const = int(round(x0))
        if 0 <= x_const < wdt:
            for y in range(hgt):
                if not roi_rows[y]:
                    continue
                locus[y] = float(x_const)
                valid[y] = True
        return locus, valid
    slope = vx / vy
    for y in range(hgt):
        if not roi_rows[y]:
            continue
        x = x0 + slope * (float(y) - y0)
        if 0.0 <= x < float(wdt):
            locus[y] = float(x)
            valid[y] = True
    return locus, valid


def _point_line_distance(points: np.ndarray, line_model: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return np.empty((0,), dtype=np.float32)
    vx, vy, x0, y0 = [float(v) for v in line_model.reshape(4)]
    px = points[:, 0].astype(np.float32)
    py = points[:, 1].astype(np.float32)
    denom = max(1e-6, float(math.hypot(vx, vy)))
    num = np.abs((px - x0) * vy - (py - y0) * vx)
    return (num / denom).astype(np.float32)


def _line_band_mask_from_model(
    line_model: np.ndarray,
    *,
    shape: tuple[int, int],
    dist_px: float,
) -> np.ndarray:
    hgt, wdt = shape[:2]
    vx, vy, x0, y0 = [float(v) for v in line_model.reshape(4)]
    yy, xx = np.indices((hgt, wdt), dtype=np.float32)
    denom = max(1e-6, float(math.hypot(vx, vy)))
    dist = np.abs((xx - x0) * vy - (yy - y0) * vx) / denom
    return (dist <= float(max(0.5, dist_px))).astype(np.uint8) * 255


def _select_linear_component(mask: np.ndarray) -> np.ndarray:
    if mask is None or mask.size == 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    best_label = -1
    best_score = -1e18
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        ys, xs = np.where(labels == label)
        if xs.size < 8:
            continue
        pts = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(4)
        denom = max(float(math.hypot(float(vx), float(vy))), 1e-6)
        residual = np.abs((pts[:, 0] - float(x0)) * float(vy) - (pts[:, 1] - float(y0)) * float(vx)) / denom
        span_x = float(xs.max() - xs.min() + 1)
        span_y = float(ys.max() - ys.min() + 1)
        span = max(span_x, span_y)
        continuity = (float(len(np.unique(xs))) / max(1.0, span_x)) if span_x >= span_y else (
            float(len(np.unique(ys))) / max(1.0, span_y)
        )
        score = (span * 1.7) + (continuity * 45.0) - (float(np.median(residual)) * 25.0)
        if score > best_score:
            best_score = score
            best_label = label
    if best_label < 0:
        return mask
    out = np.zeros_like(mask, dtype=np.uint8)
    out[labels == best_label] = 255
    return out


def _interpolate_short_gaps(values: np.ndarray, valid: np.ndarray, *, max_gap_rows: int) -> np.ndarray:
    out = values.copy()
    idx = np.where(valid)[0]
    if idx.size < 2:
        return out
    for left, right in zip(idx[:-1], idx[1:]):
        gap = right - left - 1
        if gap <= 0 or gap > int(max_gap_rows):
            continue
        lv = float(out[left])
        rv = float(out[right])
        for i in range(1, gap + 1):
            out[left + i] = lv + ((rv - lv) * (float(i) / float(gap + 1)))
    return out


def _smooth_1d(values: np.ndarray, *, median_window: int, sigma: float) -> np.ndarray:
    arr = values.astype(np.float32)
    n = arr.size
    if n <= 2:
        return arr
    k = max(3, int(median_window))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    if n >= k:
        med = np.empty_like(arr)
        padded = np.pad(arr, (pad, pad), mode="edge")
        for i in range(n):
            med[i] = float(np.median(padded[i:i + k]))
        arr = med
    sigma = max(0.1, float(sigma))
    gk = max(3, int(math.ceil(sigma * 3.0) * 2 + 1))
    ker = cv2.getGaussianKernel(gk, sigma).reshape(-1)
    gp = gk // 2
    padded = np.pad(arr, (gp, gp), mode="edge")
    sm = np.convolve(padded, ker, mode="valid")
    return sm.astype(np.float32)


def _build_locus_band_mask(locus_x: np.ndarray, locus_valid: np.ndarray, shape: tuple[int, int], half_width: int) -> np.ndarray:
    hgt, wdt = shape[:2]
    mask = np.zeros((hgt, wdt), dtype=np.uint8)
    hw = max(1, int(half_width))
    for y in range(hgt):
        if not locus_valid[y]:
            continue
        cx = int(round(float(locus_x[y])))
        lo = max(0, cx - hw)
        hi = min(wdt, cx + hw + 1)
        if hi > lo:
            mask[y, lo:hi] = 255
    return mask


def _distance_to_locus_mask(shape: tuple[int, int], locus_x: np.ndarray, locus_valid: np.ndarray, max_dist: float) -> np.ndarray:
    hgt, wdt = shape[:2]
    out = np.zeros((hgt, wdt), dtype=np.uint8)
    d = max(1, int(round(max_dist)))
    for y in range(hgt):
        if not locus_valid[y]:
            continue
        cx = int(round(float(locus_x[y])))
        lo = max(0, cx - d)
        hi = min(wdt, cx + d + 1)
        if hi > lo:
            out[y, lo:hi] = 255
    return out


def _keep_row_runs_near_locus(mask: np.ndarray, locus_x: np.ndarray, locus_valid: np.ndarray, dist_max: float) -> np.ndarray:
    hgt, wdt = mask.shape
    out = np.zeros_like(mask)
    max_dist = float(max(1.0, dist_max))
    for y in range(hgt):
        if not locus_valid[y]:
            continue
        row = mask[y] > 0
        if not np.any(row):
            continue
        cx = float(locus_x[y])
        idx = np.where(row)[0]
        splits = np.where(np.diff(idx) > 1)[0] + 1
        runs = np.split(idx, splits)
        best_score = None
        best_run = None
        for run in runs:
            if run.size == 0:
                continue
            center = float(np.mean(run))
            dist = abs(center - cx)
            if dist > max_dist:
                continue
            score = (dist * 3.0) - float(run.size)
            if best_score is None or score < best_score:
                best_score = score
                best_run = run
        if best_run is not None:
            out[y, best_run] = 255
    return out


def _centerline_from_line_evidence(
    mask: np.ndarray,
    evidence_map: np.ndarray,
    line_model: np.ndarray,
    *,
    roi_mask: np.ndarray,
    max_dist_px: float,
    min_points: int,
    subpixel_half_window: int,
) -> np.ndarray:
    hgt, wdt = mask.shape
    band = _line_band_mask_from_model(line_model, shape=(hgt, wdt), dist_px=max_dist_px) > 0
    out: list[tuple[float, float]] = []
    half = max(0, int(subpixel_half_window))
    for y in range(hgt):
        if not np.any(roi_mask[y] > 0):
            continue
        valid = (mask[y] > 0) & band[y]
        xs = np.where(valid)[0]
        if xs.size == 0:
            continue
        scores = evidence_map[y, xs].astype(np.float32)
        if scores.size == 0:
            continue
        idx = int(np.argmax(scores))
        x_peak = int(xs[idx])
        lo = max(0, x_peak - half)
        hi = min(wdt - 1, x_peak + half)
        win = np.arange(lo, hi + 1, dtype=np.int32)
        win_mask = (mask[y, win] > 0) & band[y, win]
        if not np.any(win_mask):
            continue
        win_x = win[win_mask]
        win_w = np.maximum(evidence_map[y, win_x].astype(np.float32), 1e-6)
        denom = float(np.sum(win_w))
        if denom <= 1e-6:
            continue
        cx = float(np.sum(win_x.astype(np.float32) * win_w) / denom)
        out.append((cx, float(y)))
    if len(out) < int(min_points):
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


def _white_core_bracket_strength(
    white_core_mask: np.ndarray,
    red_boundary_mask: np.ndarray,
    *,
    line_model: np.ndarray,
    search_px: int,
) -> np.ndarray:
    hgt, wdt = white_core_mask.shape
    out = np.zeros((hgt, wdt), dtype=np.float32)
    ys, xs = np.where(white_core_mask)
    if xs.size == 0:
        return out
    vx, vy, _, _ = [float(v) for v in line_model.reshape(4)]
    denom = max(1e-6, float(math.hypot(vx, vy)))
    nx = -vy / denom
    ny = vx / denom
    max_d = max(1, int(search_px))
    for y, x in zip(ys.tolist(), xs.tolist()):
        left_hits = 0
        right_hits = 0
        for d in range(1, max_d + 1):
            lx = int(round(float(x) + (nx * d)))
            ly = int(round(float(y) + (ny * d)))
            rx = int(round(float(x) - (nx * d)))
            ry = int(round(float(y) - (ny * d)))
            if 0 <= lx < wdt and 0 <= ly < hgt and red_boundary_mask[ly, lx]:
                left_hits += 1
            if 0 <= rx < wdt and 0 <= ry < hgt and red_boundary_mask[ry, rx]:
                right_hits += 1
        out[y, x] = float(min(left_hits, right_hits))
    return out


def _centerline_from_mask(mask: np.ndarray, weight_map: np.ndarray, *, min_points: int) -> np.ndarray:
    hgt, _ = mask.shape
    points: list[tuple[float, float]] = []
    for y in range(hgt):
        xs = np.where(mask[y] > 0)[0]
        if xs.size == 0:
            continue
        w = weight_map[y, xs].astype(np.float32)
        w = np.maximum(w, 1e-3)
        denom = float(np.sum(w))
        if denom <= 1e-6:
            continue
        cx = float(np.sum(xs.astype(np.float32) * w) / denom)
        points.append((cx, float(y)))
    if len(points) < int(min_points):
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)
