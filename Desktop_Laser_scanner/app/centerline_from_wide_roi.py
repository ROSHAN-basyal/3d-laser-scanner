from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from scipy.ndimage import gaussian_filter as _sp_gaussian_filter
    from scipy.ndimage import map_coordinates as _sp_map_coordinates
    from scipy.ndimage import median_filter as _sp_median_filter
    from scipy.signal import savgol_filter as _sp_savgol_filter

    _HAS_SCIPY = True
except Exception:  # noqa: BLE001
    _HAS_SCIPY = False


def default_centerline_config() -> Dict[str, float]:
    return {
        "rotate_to_dominant_axis": 1,
        "normal_sigma": 1.6,
        "normal_profile_radius": 5.0,
        "normal_profile_step": 0.5,
        "min_segment_length": 4,
        "baseline_percentile": 10.0,
        "winsor_high_percentile": 90.0,
        "huber_delta": 1.5,
        "tracking_penalty": 0.20,
        "max_jump_per_row": 8.0,
        "max_gap_interpolate": 8,
        "median_window": 5,
        "savgol_window": 11,
        "savgol_polyorder": 2,
        "band_half_width": 1,
    }


def _cfg_int(cfg: Dict[str, float], key: str) -> int:
    return int(round(float(cfg[key])))


def _sample_bilinear(src: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    h, w = src.shape[:2]
    x = np.clip(xs, 0.0, float(w - 1))
    y = np.clip(ys, 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    dx = x - x0
    dy = y - y0
    ia = src[y0, x0]
    ib = src[y0, x1]
    ic = src[y1, x0]
    id_ = src[y1, x1]
    wa = (1.0 - dx) * (1.0 - dy)
    wb = dx * (1.0 - dy)
    wc = (1.0 - dx) * dy
    wd = dx * dy
    return (ia * wa) + (ib * wb) + (ic * wc) + (id_ * wd)


def _gaussian_derivative(img: np.ndarray, sigma: float, order: tuple[int, int]) -> np.ndarray:
    if _HAS_SCIPY:
        return _sp_gaussian_filter(img, sigma=sigma, order=order, mode="nearest")

    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    ox, oy = int(order[1]), int(order[0])
    if ox == 0 and oy == 0:
        return blur
    return cv2.Sobel(blur, cv2.CV_32F, ox, oy, ksize=3)


def _map_coordinates(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    if _HAS_SCIPY:
        return _sp_map_coordinates(img, [ys, xs], order=1, mode="nearest")
    return _sample_bilinear(img, ys, xs)


def _median_1d(values: np.ndarray, size: int) -> np.ndarray:
    if _HAS_SCIPY:
        return _sp_median_filter(values, size=size, mode="nearest")
    n = values.size
    if n == 0:
        return values
    k = max(3, int(size))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    out = np.empty_like(values)
    for i in range(n):
        out[i] = float(np.median(padded[i:i + k]))
    return out


def _smooth_1d(values: np.ndarray, window: int, poly: int) -> np.ndarray:
    if values.size < 3:
        return values
    win = max(3, int(window))
    if win % 2 == 0:
        win += 1
    win = min(win, values.size if values.size % 2 == 1 else values.size - 1)
    if win < 3:
        return values
    p = min(int(poly), max(1, win - 1))
    if _HAS_SCIPY:
        return _sp_savgol_filter(values, window_length=win, polyorder=p, mode="interp")

    sigma = max(0.8, float(win) / 6.0)
    k = max(3, int(math.ceil(sigma * 3.0) * 2 + 1))
    ker = cv2.getGaussianKernel(k, sigma).reshape(-1)
    pad = k // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, ker, mode="valid").astype(np.float32)


def _rotate_with_bounds(src: np.ndarray, angle_deg: float, interp: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = src.shape[:2]
    center = (w * 0.5, h * 0.5)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = float(abs(m[0, 0]))
    sin = float(abs(m[0, 1]))
    new_w = int(np.ceil((h * sin) + (w * cos)))
    new_h = int(np.ceil((h * cos) + (w * sin)))
    m[0, 2] += (new_w * 0.5) - center[0]
    m[1, 2] += (new_h * 0.5) - center[1]
    rotated = cv2.warpAffine(
        src,
        m,
        (new_w, new_h),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated, cv2.invertAffineTransform(m)


def _dominant_angle_deg(mask: np.ndarray) -> float:
    ys, xs = np.where(mask > 0)
    if xs.size < 10:
        return 90.0
    pts = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    vx_f = float(vx[0]) if np.ndim(vx) > 0 else float(vx)
    vy_f = float(vy[0]) if np.ndim(vy) > 0 else float(vy)
    return float(np.degrees(np.arctan2(vy_f, vx_f)))


def _steger_normal_map(img: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    ixx = (sigma ** 2) * _gaussian_derivative(img, sigma=sigma, order=(0, 2))
    iyy = (sigma ** 2) * _gaussian_derivative(img, sigma=sigma, order=(2, 0))
    ixy = (sigma ** 2) * _gaussian_derivative(img, sigma=sigma, order=(1, 1))
    tr = ixx + iyy
    df = ixx - iyy
    root = np.sqrt(np.maximum(df * df + 4.0 * ixy * ixy, 0.0))
    l1 = 0.5 * (tr + root)
    l2 = 0.5 * (tr - root)
    ln = np.where(np.abs(l1) >= np.abs(l2), l1, l2)
    nx = ixy
    ny = ln - ixx
    n = np.sqrt(nx * nx + ny * ny) + 1e-8
    nx = nx / n
    ny = ny / n
    bad = n < 1e-6
    if np.any(bad):
        nx2 = ln - iyy
        ny2 = ixy
        n2 = np.sqrt(nx2 * nx2 + ny2 * ny2) + 1e-8
        nx = np.where(bad, nx2 / n2, nx)
        ny = np.where(bad, ny2 / n2, ny)
    return nx.astype(np.float32), ny.astype(np.float32)


def _robust_gray_gravity_center(samples: np.ndarray, profile: np.ndarray, cfg: Dict[str, float]) -> Tuple[float, float]:
    if samples.size < 3 or profile.size != samples.size:
        return float("nan"), 0.0
    p = profile.astype(np.float32, copy=False)
    s = samples.astype(np.float32, copy=False)
    base = float(np.percentile(p, float(cfg["baseline_percentile"])))
    sig = np.clip(p - base, 0.0, None)
    if not np.any(sig > 0):
        return float("nan"), 0.0
    hi_q = float(cfg["winsor_high_percentile"])
    clip_hi = float(np.percentile(sig[sig > 0], hi_q))
    w = np.minimum(sig, clip_hi) if clip_hi > 1e-8 else sig
    if not np.any(w > 0):
        return float("nan"), 0.0
    c0 = float(np.sum(s * w) / (np.sum(w) + 1e-8))
    residual = s - c0
    scale = float(np.sqrt(np.sum(w * residual * residual) / (np.sum(w) + 1e-8)) + 1e-6)
    delta = float(cfg["huber_delta"]) * scale
    abs_r = np.abs(residual)
    huber = np.where(abs_r <= delta, 1.0, delta / (abs_r + 1e-8)).astype(np.float32)
    w_final = w * huber
    w_sum = float(np.sum(w_final))
    if w_sum <= 1e-8:
        return float("nan"), 0.0
    center = float(np.sum(s * w_final) / w_sum)
    conf = float(np.max(sig) + 0.2 * w_sum / (float(sig.size) + 1e-8))
    return center, conf


def _segment_candidates_for_row(
    likelihood_img: np.ndarray,
    roi_row: np.ndarray,
    nx_row: np.ndarray,
    ny_row: np.ndarray,
    y: int,
    cfg: Dict[str, float],
) -> List[Tuple[float, float]]:
    idx = np.where(roi_row > 0)[0]
    if idx.size < _cfg_int(cfg, "min_segment_length"):
        return []
    min_seg = _cfg_int(cfg, "min_segment_length")
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)
    out: List[Tuple[float, float]] = []
    radius = float(cfg["normal_profile_radius"])
    step = float(cfg["normal_profile_step"])
    offsets = np.arange(-radius, radius + (0.5 * step), step, dtype=np.float32)
    for run in runs:
        if run.size < min_seg:
            continue
        x = run.astype(np.float32)
        prof = likelihood_img[y, run]
        coarse_x, coarse_conf = _robust_gray_gravity_center(x, prof, cfg)
        if np.isnan(coarse_x):
            continue
        x0 = int(np.clip(np.round(coarse_x), 0, nx_row.size - 1))
        nx = float(nx_row[x0])
        ny = float(ny_row[x0])
        norm = (nx * nx + ny * ny) ** 0.5
        if norm < 1e-6:
            nx, ny = 1.0, 0.0
        else:
            nx, ny = nx / norm, ny / norm
        y_coords = np.full(offsets.shape, float(y), dtype=np.float32) + (ny * offsets)
        x_coords = np.full(offsets.shape, coarse_x, dtype=np.float32) + (nx * offsets)
        prof_n = _map_coordinates(likelihood_img, y_coords, x_coords)
        d, conf_n = _robust_gray_gravity_center(offsets, prof_n, cfg)
        if np.isnan(d):
            refined_x = coarse_x
            conf = coarse_conf
        else:
            refined_x = float(coarse_x + (nx * d))
            conf = float((0.6 * coarse_conf) + (0.4 * conf_n))
        out.append((refined_x, conf))
    return out


def _fill_small_gaps(x: np.ndarray, roi_rows: np.ndarray, max_gap: int) -> Tuple[np.ndarray, int]:
    out = x.copy()
    valid = np.where(~np.isnan(out))[0]
    if valid.size < 2:
        return out, 0
    filled = 0
    roi_set = set(int(v) for v in roi_rows.tolist())
    for i in range(valid.size - 1):
        y0 = int(valid[i])
        y1 = int(valid[i + 1])
        gap = y1 - y0 - 1
        if gap <= 0 or gap > max_gap:
            continue
        interp = np.linspace(float(out[y0]), float(out[y1]), gap + 2, dtype=np.float32)[1:-1]
        for k, y in enumerate(range(y0 + 1, y1)):
            if y in roi_set and np.isnan(out[y]):
                out[y] = float(interp[k])
                filled += 1
    return out, filled


def _smooth_track(x: np.ndarray, cfg: Dict[str, float]) -> np.ndarray:
    out = x.copy()
    rows = np.where(~np.isnan(out))[0]
    if rows.size < 3:
        return out
    vals = out[rows].astype(np.float32)
    med_k = max(3, _cfg_int(cfg, "median_window"))
    if med_k % 2 == 0:
        med_k += 1
    vals_med = _median_1d(vals, size=med_k)
    vals_sm = _smooth_1d(
        vals_med.astype(np.float32),
        window=max(3, _cfg_int(cfg, "savgol_window")),
        poly=max(1, _cfg_int(cfg, "savgol_polyorder")),
    )
    out[:] = np.nan
    out[rows] = vals_sm.astype(np.float32)
    return out


def _rasterize(points: List[Dict[str, float]], shape_hw: Tuple[int, int], band_half_width: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = shape_hw
    center = np.zeros((h, w), dtype=np.uint8)
    for pt in points:
        x = int(np.round(pt["x"]))
        y = int(np.round(pt["y"]))
        if 0 <= x < w and 0 <= y < h:
            center[y, x] = 255
    k = max(1, 2 * int(band_half_width) + 1)
    band = cv2.dilate(center, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    return center, band


def centerline_from_roi(
    image_bgr: np.ndarray,
    roi_mask: np.ndarray,
    config: Dict[str, float],
    likelihood_map: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, float]], np.ndarray, np.ndarray, Dict[str, int]]:
    cfg = default_centerline_config()
    cfg.update(config or {})
    h, w = image_bgr.shape[:2]
    roi = (roi_mask > 0).astype(np.uint8) * 255
    if not np.any(roi > 0):
        empty = np.zeros((h, w), dtype=np.uint8)
        return [], empty, empty.copy(), {"rows_processed": 0, "valid_points": 0, "gaps_filled": 0}

    if likelihood_map is None:
        bgr_f = image_bgr.astype(np.float32) / 255.0
        likelihood = np.clip((0.8 * bgr_f[:, :, 2]) - (0.2 * (bgr_f[:, :, 1] + bgr_f[:, :, 0])), 0.0, 1.0)
    else:
        likelihood = np.clip(likelihood_map.astype(np.float32), 0.0, 1.0)

    angle = _dominant_angle_deg(roi) if int(cfg["rotate_to_dominant_axis"]) else 90.0
    rot_deg = 90.0 - angle
    like_rot, m_inv = _rotate_with_bounds(likelihood, rot_deg, cv2.INTER_LINEAR)
    roi_rot, _ = _rotate_with_bounds(roi, rot_deg, cv2.INTER_NEAREST)

    nx_map, ny_map = _steger_normal_map(like_rot, sigma=float(cfg["normal_sigma"]))
    h_rot, _ = roi_rot.shape
    x_track = np.full(h_rot, np.nan, dtype=np.float32)
    conf_track = np.zeros(h_rot, dtype=np.float32)

    rows_with_roi = np.where(np.any(roi_rot > 0, axis=1))[0]
    rows_processed = int(rows_with_roi.size)
    prev_x = float("nan")
    prev_row = -1
    max_jump = float(cfg["max_jump_per_row"])
    track_pen = float(cfg["tracking_penalty"])

    for y in rows_with_roi.tolist():
        cands = _segment_candidates_for_row(
            likelihood_img=like_rot,
            roi_row=roi_rot[y],
            nx_row=nx_map[y],
            ny_row=ny_map[y],
            y=y,
            cfg=cfg,
        )
        if not cands:
            continue
        if np.isnan(prev_x):
            x_sel, c_sel = max(cands, key=lambda t: t[1])
        else:
            best_score = -1e12
            x_sel, c_sel = float("nan"), 0.0
            for cx, cc in cands:
                score = cc - (track_pen * abs(cx - prev_x))
                if score > best_score:
                    best_score = score
                    x_sel, c_sel = cx, cc
            gap = max(1, y - prev_row)
            if abs(x_sel - prev_x) > (max_jump * gap):
                x_sel = float("nan")
        if not np.isnan(x_sel):
            x_track[y] = float(x_sel)
            conf_track[y] = float(c_sel)
            prev_x = float(x_sel)
            prev_row = y

    x_track, gaps_filled = _fill_small_gaps(
        x_track,
        rows_with_roi,
        max_gap=_cfg_int(cfg, "max_gap_interpolate"),
    )
    x_track = _smooth_track(x_track, cfg)

    points: List[Dict[str, float]] = []
    rows_valid = np.where(~np.isnan(x_track))[0]
    for y_r in rows_valid.tolist():
        x_r = float(x_track[y_r])
        x_o = float((m_inv[0, 0] * x_r) + (m_inv[0, 1] * y_r) + m_inv[0, 2])
        y_o = float((m_inv[1, 0] * x_r) + (m_inv[1, 1] * y_r) + m_inv[1, 2])
        if 0.0 <= x_o < float(w) and 0.0 <= y_o < float(h):
            points.append({"x": x_o, "y": y_o, "confidence": float(conf_track[y_r])})

    center_mask, band_mask = _rasterize(
        points,
        (h, w),
        band_half_width=max(1, _cfg_int(cfg, "band_half_width")),
    )
    metrics = {
        "rows_processed": rows_processed,
        "valid_points": int(len(points)),
        "gaps_filled": int(gaps_filled),
    }
    return points, center_mask, band_mask, metrics
