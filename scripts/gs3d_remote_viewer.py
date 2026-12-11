#!/usr/bin/env python3
"""
Remote Interactive 3DGS Web Viewer for Lightning-LM + Gaussian-LIC.
Zero PLY download: renders directly on the remote GPU via liblightning.gs3d.so
and streams interactive JPEG frames over WebSocket, plus a diagnostics gallery
and GT/Render sequence player.

Usage:
    python scripts/gs3d_remote_viewer.py --port 8088
Then open http://localhost:8088 (via VS Code/IDE auto port-forward or `ssh -L 8088:localhost:8088 user@host`).
"""

import argparse
import asyncio
import ctypes
import glob
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import aiohttp
from aiohttp import web
import cv2
import numpy as np
try:
    from PIL import Image as _PILImage, ImageDraw as _PILDraw, ImageFont as _PILFont
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_LIB_PATH = REPO_ROOT / "build" / "lightning" / "src" / "core" / "gs3d" / "liblightning.gs3d.so"


def load_pcd_xyz(pcd_path: Path, max_points: int = 120000, lzf_fn=None) -> np.ndarray:
    """Fast binary/binary_compressed/ASCII PCD XYZ reader (returns [M, 3] float32)."""
    if not pcd_path.exists():
        return np.zeros((0, 3), dtype=np.float32)
    try:
        with open(pcd_path, "rb") as f:
            header = {}
            while True:
                line = f.readline()
                if not line:
                    break
                s = line.decode("ascii", errors="ignore").strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                header[parts[0].upper()] = parts[1:]
                if parts[0].upper() == "DATA":
                    break
            data_mode = header.get("DATA", ["ascii"])[0].lower()
            fields = header.get("FIELDS", [])
            sizes = [int(x) for x in header.get("SIZE", [])]
            types = header.get("TYPE", [])
            counts = [int(x) for x in header.get("COUNT", ["1"] * len(fields))]
            n_pts = int(header.get("POINTS", ["0"])[0])
            if n_pts <= 0 or "x" not in fields or "y" not in fields or "z" not in fields:
                return np.zeros((0, 3), dtype=np.float32)

            if data_mode == "binary_compressed" and lzf_fn is not None:
                comp_sz, uncomp_sz = struct.unpack("<II", f.read(8))
                comp_buf = np.frombuffer(f.read(comp_sz), dtype=np.uint8)
                uncomp_buf = np.empty(uncomp_sz, dtype=np.uint8)
                got = lzf_fn(
                    comp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    int(len(comp_buf)),
                    uncomp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    int(uncomp_sz),
                )
                if got <= 0:
                    return np.zeros((0, 3), dtype=np.float32)
                # PCL binary_compressed stores fields in columnar (SoA) order
                offset = 0
                cols = {}
                for name, sz, tp, cnt in zip(fields, sizes, types, counts):
                    nbytes = n_pts * sz * cnt
                    if name in ("x", "y", "z") and sz == 4 and tp == "F" and cnt == 1:
                        cols[name] = np.frombuffer(uncomp_buf, dtype="<f4", count=n_pts, offset=offset)
                    offset += nbytes
                if not all(k in cols for k in ("x", "y", "z")):
                    return np.zeros((0, 3), dtype=np.float32)
                xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
            elif data_mode == "binary":
                dtype_fields = []
                type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "<i1", ("I", 2): "<i2",
                            ("I", 4): "<i4", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4"}
                for name, sz, tp, cnt in zip(fields, sizes, types, counts):
                    dt = type_map.get((tp, sz), f"V{sz}")
                    dtype_fields.append((name, dt) if cnt == 1 else (name, dt, (cnt,)))
                dt = np.dtype(dtype_fields)
                raw = f.read(n_pts * dt.itemsize)
                arr = np.frombuffer(raw, dtype=dt, count=min(n_pts, len(raw) // dt.itemsize))
                xyz = np.stack([arr["x"].astype(np.float32),
                                arr["y"].astype(np.float32),
                                arr["z"].astype(np.float32)], axis=1)
            elif data_mode == "ascii":
                ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
                pts = []
                for line in f:
                    ps = line.split()
                    if len(ps) > max(ix, iy, iz):
                        pts.append((float(ps[ix]), float(ps[iy]), float(ps[iz])))
                xyz = np.asarray(pts, dtype=np.float32)
            else:
                return np.zeros((0, 3), dtype=np.float32)

        valid = np.isfinite(xyz).all(axis=1)
        xyz = xyz[valid]
        if len(xyz) > max_points:
            step = max(1, len(xyz) // max_points)
            xyz = xyz[::step]
        return np.ascontiguousarray(xyz, dtype=np.float32)
    except Exception as e:
        print(f"[Viewer] Failed to read PCD {pcd_path}: {e}")
        return np.zeros((0, 3), dtype=np.float32)


def load_trajectory(scene_dir: Path, max_points: int = 2000) -> dict:
    """
    Load camera tour trajectory, preferring refined camera poses + optical axes from gs3d/cameras.json
    (so handheld/side-looking datasets like FAST-LIVO2 Retail_Street look in the true camera direction),
    with fallback to traj_opt.txt / traj_lio.txt tangent heading.
    """
    empty = {
        "source": None,
        "has_cam_fwds": False,
        "count": 0,
        "length": 0.0,
        "xyz": np.zeros((0, 3), dtype=np.float32),
        "cum_dist": np.zeros((0,), dtype=np.float32),
        "points": [],
    }

    pts = []
    fwds = []
    source_name = None

    cam_json_candidates = [scene_dir / "gs3d" / "cameras.json", scene_dir / "cameras.json"]
    cam_json = next((p for p in cam_json_candidates if p.exists()), None)
    if cam_json is not None:
        try:
            with open(cam_json, "r", encoding="utf-8") as f:
                cams = json.load(f)
            if isinstance(cams, list) and len(cams) >= 2 and "t_wc" in cams[0] and "R_wc" in cams[0]:
                cams.sort(key=lambda c: float(c.get("timestamp", 0.0)))
                for c in cams:
                    t = c["t_wc"]
                    R = np.asarray(c["R_wc"], dtype=np.float64).reshape(3, 3)
                    fwd = R[:, 2]
                    fn = float(np.linalg.norm(fwd))
                    if len(t) == 3 and all(math.isfinite(float(v)) for v in t) and fn > 1e-6:
                        pts.append((float(t[0]), float(t[1]), float(t[2])))
                        fwds.append(fwd / fn)
                if len(pts) >= 2:
                    source_name = cam_json.name
        except Exception as e:
            print(f"[Viewer] Failed to read {cam_json}, falling back to traj_opt.txt: {e}")
            pts.clear()
            fwds.clear()

    if len(pts) < 2:
        candidates = [
            scene_dir / "traj_opt.txt",
            scene_dir / "traj_lio.txt",
            scene_dir / "gs3d" / "traj_opt.txt",
            scene_dir / "gs3d" / "traj_lio.txt",
        ]
        traj_path = next((p for p in candidates if p.exists()), None)
        if traj_path is None:
            return empty
        source_name = traj_path.name
        try:
            with open(traj_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split()
                    if len(parts) >= 8:
                        # TUM: ts x y z qx qy qz qw
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    elif len(parts) >= 4:
                        # ts x y z
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    elif len(parts) == 3:
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    else:
                        continue
                    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                        pts.append((x, y, z))
        except Exception as e:
            print(f"[Viewer] Failed to read trajectory {traj_path}: {e}")
            return empty

    if len(pts) < 2:
        return empty

    has_cam_fwds = (len(fwds) == len(pts))
    xyz_raw = np.asarray(pts, dtype=np.float64)
    fwds_raw = np.asarray(fwds, dtype=np.float64) if has_cam_fwds else None
    # Remove near-duplicate stationary points (< 3cm step) except first/last
    keep = [0]
    for i in range(1, len(xyz_raw) - 1):
        if np.linalg.norm(xyz_raw[i] - xyz_raw[keep[-1]]) >= 0.03:
            keep.append(i)
    if keep[-1] != len(xyz_raw) - 1:
        keep.append(len(xyz_raw) - 1)
    xyz_clean = xyz_raw[keep]
    fwds_clean = fwds_raw[keep] if has_cam_fwds else None

    seg_raw = np.linalg.norm(np.diff(xyz_clean, axis=0), axis=1)
    cum_raw = np.concatenate([[0.0], np.cumsum(seg_raw)])
    raw_len = float(cum_raw[-1])
    if raw_len < 1e-3:
        return empty

    # 1. Uniform arc-length resampling (0.25m step, capped at max_points) so slow/paused segments don't bias smoothing
    ds = max(0.25, raw_len / max(2, max_points - 1))
    n_uni = max(2, min(max_points, int(math.ceil(raw_len / ds)) + 1))
    s_uni = np.linspace(0.0, raw_len, n_uni)
    xyz_uni = np.column_stack([
        np.interp(s_uni, cum_raw, xyz_clean[:, c]) for c in range(3)
    ])
    fwds_uni = None
    if has_cam_fwds:
        fwds_uni = np.column_stack([
            np.interp(s_uni, cum_raw, fwds_clean[:, c]) for c in range(3)
        ])
        fn = np.linalg.norm(fwds_uni, axis=1, keepdims=True)
        fwds_uni = np.where(fn > 1e-4, fwds_uni / np.maximum(fn, 1e-6), np.array([1.0, 0.0, 0.0]))

    # 2. Gaussian smoothing along arc length (stronger on Z to eliminate gait/handheld vertical bobbing)
    def gaussian_smooth_1d(arr: np.ndarray, sigma_m: float, step_m: float) -> np.ndarray:
        sigma_idx = sigma_m / max(1e-4, step_m)
        if sigma_idx < 0.35 or len(arr) < 5:
            return arr.copy()
        rad = min(len(arr) - 1, max(1, int(math.ceil(3.0 * sigma_idx))))
        k = np.arange(-rad, rad + 1, dtype=np.float64)
        w = np.exp(-0.5 * (k / sigma_idx) ** 2)
        w /= w.sum()
        # Edge-padded reflection keeps start/end anchored cleanly without pulling endpoints inward
        padded = np.pad(arr, rad, mode="edge")
        return np.convolve(padded, w, mode="valid")

    step_uni = raw_len / max(1, n_uni - 1)
    sigma_xy = min(2.2, max(0.6, raw_len * 0.03))
    sigma_z = min(4.5, max(1.0, raw_len * 0.05))
    xyz = np.column_stack([
        gaussian_smooth_1d(xyz_uni[:, 0], sigma_xy, step_uni),
        gaussian_smooth_1d(xyz_uni[:, 1], sigma_xy, step_uni),
        gaussian_smooth_1d(xyz_uni[:, 2], sigma_z, step_uni),
    ])

    seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg)])
    total_len = float(cum_dist[-1])

    # 3. Heading & pitch: prefer real camera optical axis, falling back to look-ahead trajectory tangent
    n = len(xyz)
    ux = np.zeros(n, dtype=np.float64)
    uy = np.zeros(n, dtype=np.float64)
    pitches_raw = np.zeros(n, dtype=np.float64)
    if has_cam_fwds:
        for i in range(n):
            f = fwds_uni[i]
            horiz = math.hypot(f[0], f[1])
            if horiz > 1e-4:
                ux[i] = f[0] / horiz
                uy[i] = f[1] / horiz
            elif i > 0:
                ux[i], uy[i] = ux[i - 1], uy[i - 1]
            else:
                ux[i], uy[i] = 1.0, 0.0
            pitches_raw[i] = max(-0.85, min(0.85, math.asin(max(-0.95, min(0.95, float(f[2]))))))
    else:
        look_back = min(2.0, max(0.5, total_len * 0.04))
        look_ahead = min(4.5, max(1.0, total_len * 0.08))
        for i in range(n):
            d0 = max(0.0, cum_dist[i] - look_back)
            d1 = min(total_len, cum_dist[i] + look_ahead)
            i0 = max(0, min(n - 1, int(np.searchsorted(cum_dist, d0, side="left"))))
            i1 = max(0, min(n - 1, int(np.searchsorted(cum_dist, d1, side="right")) - 1))
            if i1 <= i0:
                i0 = max(0, i - 1)
                i1 = min(n - 1, i + 1)
            dv = xyz[i1] - xyz[i0]
            horiz = math.hypot(dv[0], dv[1])
            if horiz > 1e-4:
                ux[i] = dv[0] / horiz
                uy[i] = dv[1] / horiz
                pitches_raw[i] = max(-0.25, min(0.25, math.atan2(dv[2], horiz) * 0.35))
            elif i > 0:
                ux[i], uy[i], pitches_raw[i] = ux[i - 1], uy[i - 1], pitches_raw[i - 1]
            else:
                ux[i], uy[i] = 1.0, 0.0

    sigma_dir = min(2.0, max(0.5, total_len * 0.025)) if has_cam_fwds else min(3.5, max(0.8, total_len * 0.04))
    step_smooth = total_len / max(1, n - 1)
    ux_s = gaussian_smooth_1d(ux, sigma_dir, step_smooth)
    uy_s = gaussian_smooth_1d(uy, sigma_dir, step_smooth)
    pitches = gaussian_smooth_1d(pitches_raw, sigma_dir * 1.5, step_smooth)
    h_s = np.hypot(ux_s, uy_s)
    yaws = np.where(h_s > 1e-4, np.arctan2(uy_s, ux_s), np.arctan2(uy, ux))

    points_list = [
        [
            round(float(xyz[i, 0]), 4),
            round(float(xyz[i, 1]), 4),
            round(float(xyz[i, 2]), 4),
            round(float(yaws[i]), 4),
            round(float(pitches[i]), 4),
            round(float(cum_dist[i]), 3),
        ]
        for i in range(n)
    ]

    return {
        "source": source_name,
        "has_cam_fwds": has_cam_fwds,
        "count": n,
        "raw_count": len(pts),
        "length": round(total_len, 2),
        "xyz": np.ascontiguousarray(xyz, dtype=np.float32),
        "cum_dist": np.ascontiguousarray(cum_dist, dtype=np.float32),
        "points": points_list,
    }


def _draw_3d_polyline(img: np.ndarray, pts_world: np.ndarray, cum_dist: np.ndarray,
                      R_wc: np.ndarray, t_wc: np.ndarray,
                      fx: float, fy: float, cx: float, cy: float,
                      cur_dist: float = -1.0, cur_pos: np.ndarray = None):
    """Project and draw a 3D trajectory polyline with exact near-plane clipping."""
    n = len(pts_world)
    if n < 2:
        return
    H, W = img.shape[:2]
    R_cw = R_wc.T
    p_cam = (pts_world - t_wc[None, :]) @ R_cw.T  # [N, 3], +Z forward
    z_near = 0.25
    total_len = max(1e-3, float(cum_dist[-1]))

    def project(p):
        u = int(round(fx * p[0] / p[2] + cx))
        v = int(round(fy * p[1] / p[2] + cy))
        return u, v

    # Draw trajectory segments with near-plane clipping
    for i in range(n - 1):
        p0 = p_cam[i]
        p1 = p_cam[i + 1]
        z0, z1 = float(p0[2]), float(p1[2])
        if z0 < z_near and z1 < z_near:
            continue
        if z0 < z_near:
            alpha = (z_near - z0) / max(1e-6, z1 - z0)
            p0 = p0 + alpha * (p1 - p0)
        elif z1 < z_near:
            alpha = (z_near - z1) / max(1e-6, z0 - z1)
            p1 = p1 + alpha * (p0 - p1)
        u0, v0 = project(p0)
        u1, v1 = project(p1)
        # Skip segments far outside viewport to prevent OpenCV overflow
        if (max(u0, u1) < -W or min(u0, u1) > 2 * W or
                max(v0, v1) < -H or min(v0, v1) > 2 * H):
            continue

        d_mid = 0.5 * (float(cum_dist[i]) + float(cum_dist[i + 1]))
        if cur_dist >= 0.0 and d_mid <= cur_dist:
            # Traveled segment: bright cyan-green (BGR)
            color = (195, 245, 70)
            thick = 3
        else:
            # Gradient from emerald -> sky blue -> warm amber along mapping progress (BGR)
            t = max(0.0, min(1.0, d_mid / total_len))
            if t < 0.5:
                s = t * 2.0
                b = int(129 + s * (248 - 129))
                g = int(185 + s * (189 - 185))
                r = int(16 + s * (56 - 16))
            else:
                s = (t - 0.5) * 2.0
                b = int(248 + s * (11 - 248))
                g = int(189 + s * (158 - 189))
                r = int(56 + s * (245 - 56))
            color = (b, g, r)
            thick = 2

        cv2.line(img, (u0, v0), (u1, v1), (12, 16, 22), thick + 2, cv2.LINE_AA)
        cv2.line(img, (u0, v0), (u1, v1), color, thick, cv2.LINE_AA)

    # Keyframe tick dots (spaced cleanly so dense paths don't clutter)
    step = max(1, n // 120)
    for i in range(0, n, step):
        p = p_cam[i]
        if p[2] > z_near:
            u, v = project(p)
            if 0 <= u < W and 0 <= v < H:
                cv2.circle(img, (u, v), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # Start (green) & End (red) markers
    for idx, col, lbl in ((0, (129, 230, 60), "START"), (n - 1, (70, 90, 250), "END")):
        p = p_cam[idx]
        if p[2] > z_near:
            u, v = project(p)
            if 0 <= u < W and 0 <= v < H:
                cv2.circle(img, (u, v), 6, (15, 18, 24), -1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 4, col, -1, cv2.LINE_AA)
                cv2.putText(img, lbl, (u + 8, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 14, 20), 3, cv2.LINE_AA)
                cv2.putText(img, lbl, (u + 8, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Highlight active tour marker when viewing from afar (e.g., bird's-eye view)
    if cur_pos is not None:
        pc = (cur_pos.astype(np.float32) - t_wc) @ R_cw.T
        if pc[2] > 0.6:
            u, v = project(pc)
            if 0 <= u < W and 0 <= v < H:
                cv2.circle(img, (u, v), 8, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.circle(img, (u, v), 4, (255, 255, 255), -1, cv2.LINE_AA)


def _draw_bev_minimap(img: np.ndarray, pts_world: np.ndarray, cum_dist: np.ndarray,
                      cam_pos: np.ndarray, cam_yaw: float, cur_dist: float):
    """Draw a semi-transparent bottom-right 2D BEV trajectory minimap onto a BGR frame."""
    n = len(pts_world)
    if n < 2:
        return
    H, W = img.shape[:2]
    box_sz = max(140, min(220, min(W, H) // 4))
    margin = 14
    if W < box_sz + 2 * margin or H < box_sz + 2 * margin:
        return

    x0 = W - box_sz - margin
    y0 = H - box_sz - margin
    roi = img[y0:y0 + box_sz, x0:x0 + box_sz]
    bg = np.full_like(roi, (16, 12, 8), dtype=np.uint8)
    cv2.addWeighted(bg, 0.80, roi, 0.20, 0.0, roi)
    cv2.rectangle(img, (x0, y0), (x0 + box_sz - 1, y0 + box_sz - 1), (70, 60, 50), 1, cv2.LINE_AA)

    for g in range(1, 4):
        gx = x0 + box_sz * g // 4
        gy = y0 + box_sz * g // 4
        cv2.line(img, (gx, y0 + 1), (gx, y0 + box_sz - 2), (34, 30, 26), 1)
        cv2.line(img, (x0 + 1, gy), (x0 + box_sz - 2, gy), (34, 30, 26), 1)

    xs = pts_world[:, 0].astype(np.float64)
    ys = pts_world[:, 1].astype(np.float64)
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    pad = 18.0
    span_x = max(1e-2, max_x - min_x)
    span_y = max(1e-2, max_y - min_y)
    scale = min((box_sz - 2.0 * pad) / span_x, (box_sz - 2.0 * pad) / span_y)
    ox = x0 + (box_sz - span_x * scale) * 0.5 - min_x * scale
    oy = y0 + (box_sz - span_y * scale) * 0.5 + max_y * scale

    px_all = np.stack([
        np.rint(ox + xs * scale).astype(np.int32),
        np.rint(oy - ys * scale).astype(np.int32),
    ], axis=1)
    cv2.polylines(img, [px_all], False, (248, 189, 56), 2, cv2.LINE_AA)

    done_mask = cum_dist <= cur_dist
    if int(done_mask.sum()) >= 2:
        cv2.polylines(img, [px_all[done_mask]], False, (195, 245, 70), 3, cv2.LINE_AA)

    cv2.circle(img, tuple(px_all[0]), 4, (94, 197, 34), -1, cv2.LINE_AA)
    cv2.circle(img, tuple(px_all[-1]), 4, (68, 68, 239), -1, cv2.LINE_AA)

    cpx = int(round(ox + float(cam_pos[0]) * scale))
    cpy = int(round(oy - float(cam_pos[1]) * scale))
    cone_len = 18.0
    half_fov = 0.48
    c1 = (int(round(cpx + cone_len * math.cos(-(cam_yaw - half_fov)))),
          int(round(cpy + cone_len * math.sin(-(cam_yaw - half_fov)))))
    c2 = (int(round(cpx + cone_len * math.cos(-(cam_yaw + half_fov)))),
          int(round(cpy + cone_len * math.sin(-(cam_yaw + half_fov)))))
    cone_layer = roi.copy()
    tri = np.array([[cpx - x0, cpy - y0], [c1[0] - x0, c1[1] - y0], [c2[0] - x0, c2[1] - y0]], dtype=np.int32)
    cv2.fillConvexPoly(cone_layer, tri, (21, 204, 250), cv2.LINE_AA)
    cv2.addWeighted(cone_layer, 0.35, roi, 0.65, 0.0, roi)

    cv2.circle(img, (cpx, cpy), 5, (16, 12, 8), -1, cv2.LINE_AA)
    cv2.circle(img, (cpx, cpy), 4, (21, 204, 250), -1, cv2.LINE_AA)
    cv2.putText(img, "BEV Trajectory", (x0 + 7, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (180, 190, 200), 1, cv2.LINE_AA)


def _lerp_angle(a: float, b: float, t: float) -> float:
    d = b - a
    while d > math.pi:
        d -= 2.0 * math.pi
    while d < -math.pi:
        d += 2.0 * math.pi
    return a + d * t


def _ease_in_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


def _load_font(candidates: list[str], size: int):
    if not _HAS_PIL:
        return None
    for path in candidates:
        if os.path.exists(path):
            try:
                return _PILFont.truetype(path, size)
            except Exception:
                pass
    try:
        return _PILFont.load_default()
    except Exception:
        return None


def _frosted_panel(img: np.ndarray, x: int, y: int, w: int, h: int,
                   tint_bgr=(20, 13, 8), tint_alpha: float = 0.68,
                   border_bgr=(190, 160, 45), border_alpha: float = 0.45,
                   accent_left: bool = False, corner_len: int = 9):
    """Apply real frosted-glass blur + dark obsidian tint + chamfered tech corner accents."""
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    roi = img[y0:y1, x0:x1]
    blurred = cv2.GaussianBlur(roi, (19, 19), 0)
    tint = np.empty_like(blurred)
    tint[:] = tint_bgr
    cv2.addWeighted(tint, tint_alpha, blurred, 1.0 - tint_alpha, 0.0, roi)

    # Subtle translucent perimeter border
    ov = roi.copy()
    cv2.rectangle(ov, (0, 0), (x1 - x0 - 1, y1 - y0 - 1), border_bgr, 1, cv2.LINE_AA)
    cv2.addWeighted(ov, border_alpha, roi, 1.0 - border_alpha, 0.0, roi)

    # Crisp luminous tech corner brackets
    cl = min(corner_len, (x1 - x0) // 3, (y1 - y0) // 3)
    c_hi = (255, 232, 70)  # electric cyan (BGR)
    cv2.line(img, (x0, y0), (x0 + cl, y0), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x0, y0), (x0, y0 + cl), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x1 - 1, y0), (x1 - 1 - cl, y0), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x1 - 1, y0), (x1 - 1, y0 + cl), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x0, y1 - 1), (x0 + cl, y1 - 1), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x0, y1 - 1), (x0, y1 - 1 - cl), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x1 - 1, y1 - 1), (x1 - 1 - cl, y1 - 1), c_hi, 1, cv2.LINE_AA)
    cv2.line(img, (x1 - 1, y1 - 1), (x1 - 1, y1 - 1 - cl), c_hi, 1, cv2.LINE_AA)

    if accent_left:
        cv2.rectangle(img, (x0, y0 + 2), (x0 + 2, y1 - 3), (255, 228, 30), -1)


def _draw_3d_polyline_tech(img: np.ndarray, pts_world: np.ndarray, cum_dist: np.ndarray,
                           R_wc: np.ndarray, t_wc: np.ndarray,
                           fx: float, fy: float, cx: float, cy: float,
                           cur_dist: float, t_sec: float):
    """Draw a depth-attenuated holographic neon 3D trajectory ribbon with animated energy pulses."""
    n = len(pts_world)
    if n < 2:
        return
    H, W = img.shape[:2]
    R_cw = R_wc.T
    p_cam = (pts_world - t_wc[None, :]) @ R_cw.T
    z_near = 0.28
    z_fade_start = 18.0
    z_max = 62.0
    total_len = max(1e-3, float(cum_dist[-1]))

    gw, gh = max(2, W // 2), max(2, H // 2)
    glow_half = np.zeros((gh, gw, 3), dtype=np.uint8)
    core_layer = np.zeros((H, W, 3), dtype=np.uint8)
    core_mask = np.zeros((H, W), dtype=np.uint8)

    def project(p):
        u = int(round(fx * p[0] / p[2] + cx))
        v = int(round(fy * p[1] / p[2] + cy))
        return u, v

    for i in range(n - 1):
        p0 = p_cam[i]
        p1 = p_cam[i + 1]
        z0, z1 = float(p0[2]), float(p1[2])
        if (z0 < z_near and z1 < z_near) or (z0 > z_max and z1 > z_max):
            continue
        if z0 < z_near:
            alpha = (z_near - z0) / max(1e-6, z1 - z0)
            p0 = p0 + alpha * (p1 - p0)
            z0 = z_near
        elif z1 < z_near:
            alpha = (z_near - z1) / max(1e-6, z0 - z1)
            p1 = p1 + alpha * (p0 - p1)
            z1 = z_near
        z_mid = 0.5 * (z0 + z1)
        if z_mid > z_max:
            continue
        fade = 1.0 if z_mid <= z_fade_start else max(0.0, 1.0 - (z_mid - z_fade_start) / (z_max - z_fade_start))
        if fade < 0.06:
            continue

        u0, v0 = project(p0)
        u1, v1 = project(p1)
        if (max(u0, u1) < -W or min(u0, u1) > 2 * W or
                max(v0, v1) < -H or min(v0, v1) > 2 * H):
            continue

        d_mid = 0.5 * (float(cum_dist[i]) + float(cum_dist[i + 1]))
        if d_mid <= cur_dist:
            # Traveled: luminous electric cyan (BGR)
            glow_col = (int(240 * fade), int(210 * fade), int(20 * fade))
            core_col = (int(255 * fade), int(248 * fade), int(155 * fade))
            thick_g, thick_c = 4, 2
        else:
            # Upcoming: sleek neon sky-blue -> cyber violet gradient (BGR)
            ahead = min(1.0, max(0.0, (d_mid - cur_dist) / max(40.0, total_len * 0.35)))
            b = int((255 - ahead * 10) * fade)
            g = int((185 - ahead * 60) * fade)
            r = int((35 + ahead * 125) * fade)
            glow_col = (b, g, r)
            core_col = (min(255, int(b * 1.15)), min(255, int(g * 1.25)), min(255, int(r * 1.25 + 35 * fade)))
            thick_g, thick_c = 3, 2

        cv2.line(glow_half, (u0 // 2, v0 // 2), (u1 // 2, v1 // 2), glow_col, thick_g, cv2.LINE_AA)
        cv2.line(core_layer, (u0, v0), (u1, v1), core_col, thick_c, cv2.LINE_AA)
        cv2.line(core_mask, (u0, v0), (u1, v1), int(215 * fade), thick_c, cv2.LINE_AA)

    # Animated energy pulses gliding forward along upcoming path
    pulse_span = 68.0
    pulse_spacing = 17.0
    for k in range(4):
        d_p = cur_dist + ((t_sec * 20.0 + k * pulse_spacing) % pulse_span)
        if d_p >= total_len:
            continue
        idx = int(np.searchsorted(cum_dist, d_p, side="left"))
        idx = max(0, min(n - 1, idx))
        p = p_cam[idx]
        if z_near < p[2] < z_max:
            fade = 1.0 if p[2] <= z_fade_start else max(0.0, 1.0 - (p[2] - z_fade_start) / (z_max - z_fade_start))
            u, v = project(p)
            if 0 <= u < W and 0 <= v < H:
                rad = max(2, int(round(5.5 * fade)))
                cv2.circle(glow_half, (u // 2, v // 2), max(2, rad), (255, 240, 130), -1, cv2.LINE_AA)
                cv2.circle(core_layer, (u, v), max(2, rad // 2 + 1), (255, 255, 235), -1, cv2.LINE_AA)
                cv2.circle(core_mask, (u, v), max(2, rad // 2 + 1), int(245 * fade), -1, cv2.LINE_AA)

    # Composite additive neon bloom + crisp translucent core
    glow_blur = cv2.GaussianBlur(glow_half, (0, 0), sigmaX=4.2)
    glow_up = cv2.resize(glow_blur, (W, H), interpolation=cv2.INTER_LINEAR)
    cv2.add(img, (glow_up.astype(np.uint16) * 8 // 10).astype(np.uint8), dst=img)

    alpha_m = (core_mask.astype(np.float32) / 255.0)[..., None]
    img[:] = np.clip(img.astype(np.float32) * (1.0 - alpha_m * 0.72) + core_layer.astype(np.float32) * (alpha_m * 0.92),
                     0, 255).astype(np.uint8)

    # Floating holographic START / END beacons when within 45m
    for idx, col, lbl in ((0, (140, 245, 75), "START"), (n - 1, (105, 115, 255), "END")):
        p = p_cam[idx]
        if 0.6 < p[2] < 45.0:
            u, v = project(p)
            if 20 <= u < W - 70 and 45 <= v < H - 12:
                stem_top = max(12, v - 32)
                cv2.line(img, (u, v), (u, stem_top), col, 1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 8, col, 1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 3, (255, 255, 255), -1, cv2.LINE_AA)
                bx0, by0, bx1, by1 = u + 6, stem_top - 10, min(W - 4, u + 58), stem_top + 8
                sub = img[by0:by1, bx0:bx1]
                if sub.size > 0:
                    dark = np.full_like(sub, (18, 12, 8))
                    cv2.addWeighted(dark, 0.72, sub, 0.28, 0.0, sub)
                    cv2.rectangle(img, (bx0, by0), (bx1 - 1, by1 - 1), col, 1, cv2.LINE_AA)
                    cv2.putText(img, lbl, (bx0 + 6, by1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)


class _TechShowcaseCompositor:
    """High-tech showcase post-processor: filmic grade, depth scan sweep, neon HUD & frosted BEV radar."""

    def __init__(self, W: int, H: int, scene_name: str, num_gaussians: int,
                 pts_world: np.ndarray, cum_dist: np.ndarray, total_len: float, duration_sec: float):
        self.W = W
        self.H = H
        self.scene_name = scene_name.upper()
        self.num_gaussians = num_gaussians
        self.pts_world = pts_world
        self.cum_dist = cum_dist
        self.total_len = max(1e-3, total_len)
        self.duration_sec = max(1e-3, duration_sec)

        # 1. Precompute subtle filmic S-curve LUT (per-channel BGR)
        x = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        base = np.clip(x - 0.042 * np.sin(2.0 * math.pi * x), 0.0, 1.0)
        lut_b = np.clip((base + 0.014 * (1.0 - base) * base) * 255.0, 0, 255).astype(np.uint8)
        lut_g = np.clip((base + 0.004 * (1.0 - base) * base) * 255.0, 0, 255).astype(np.uint8)
        lut_r = np.clip((base - 0.006 * (1.0 - base) * base) * 255.0, 0, 255).astype(np.uint8)
        self.lut = np.stack([lut_b, lut_g, lut_r], axis=1).reshape(256, 1, 3)

        # 2. Precompute soft elliptical optical vignette (fixed-point uint16 / 256)
        yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
        r2 = np.clip(xx * xx * 0.85 + yy * yy * 1.0, 0.0, 2.0)
        vig = np.clip(1.0 - 0.16 * np.maximum(0.0, r2 - 0.35), 0.80, 1.0)
        self.vig_u16 = np.rint(vig * 256.0).astype(np.uint16)[..., None]

        # 3. Load crisp TrueType fonts via Pillow
        sans_bold = [
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        sans_reg = [
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
        mono_bold = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        mono_reg = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        self.f_title_big = _load_font(sans_bold, 34 if W >= 1100 else 26)
        self.f_title_sub = _load_font(mono_bold, 14 if W >= 1100 else 12)
        self.f_hud_hdr = _load_font(sans_bold, 13)
        self.f_hud_sub = _load_font(sans_reg, 12)
        self.f_mono_sm = _load_font(mono_bold, 12)
        self.f_mono_xs = _load_font(mono_reg, 11)
        self.f_compass = _load_font(mono_bold, 11)

        # 4. Precompute BEV radar geometry
        self.radar_sz = max(168, min(214, min(W, H) // 3 - 20))
        self.radar_margin = 22
        self.rx0 = W - self.radar_sz - self.radar_margin
        self.ry0 = H - self.radar_sz - self.radar_margin
        if len(pts_world) >= 2:
            xs = pts_world[:, 0].astype(np.float64)
            ys = pts_world[:, 1].astype(np.float64)
            min_x, max_x = float(xs.min()), float(xs.max())
            min_y, max_y = float(ys.min()), float(ys.max())
            pad = 24.0
            span_x = max(1e-2, max_x - min_x)
            span_y = max(1e-2, max_y - min_y)
            self.r_scale = min((self.radar_sz - 2.0 * pad) / span_x, (self.radar_sz - 2.0 * pad - 14.0) / span_y)
            self.r_ox = self.rx0 + (self.radar_sz - span_x * self.r_scale) * 0.5 - min_x * self.r_scale
            self.r_oy = self.ry0 + 10.0 + (self.radar_sz - 10.0 - span_y * self.r_scale) * 0.5 + max_y * self.r_scale
            self.radar_px_all = np.stack([
                np.rint(self.r_ox + xs * self.r_scale).astype(np.int32),
                np.rint(self.r_oy - ys * self.r_scale).astype(np.int32),
            ], axis=1)
        else:
            self.radar_px_all = np.zeros((0, 2), dtype=np.int32)

    def scan_sweep_frac(self, t_sec: float) -> float:
        """Return scanline X fraction (0..0.72) during the 4.5s Neural Depth Scan highlight, else 0."""
        if self.duration_sec < 12.0:
            return 0.0
        t_start = self.duration_sec * 0.22
        t_dur = min(4.8, self.duration_sec * 0.12)
        if t_sec < t_start or t_sec > t_start + t_dur:
            return 0.0
        u = (t_sec - t_start) / max(1e-3, t_dur)
        if u < 0.38:
            return 0.72 * _ease_in_out_cubic(u / 0.38)
        if u < 0.62:
            return 0.72
        return 0.72 * (1.0 - _ease_in_out_cubic((u - 0.62) / 0.38))

    def apply_grade_and_vignette(self, img: np.ndarray):
        graded = cv2.LUT(img, self.lut)
        img[:] = ((graded.astype(np.uint16) * self.vig_u16) >> 8).astype(np.uint8)

    def apply_depth_scan_sweep(self, img: np.ndarray, depth_cyber: np.ndarray, scan_frac: float):
        W, H = self.W, self.H
        sx = max(2, min(W - 3, int(round(scan_frac * W))))
        # Blend 88% cyber holographic depth + 12% subtle RGB texture on scanned side
        img[:, :sx] = cv2.addWeighted(depth_cyber[:, :sx], 0.88, img[:, :sx], 0.12, 0.0)

        # Glowing electric-cyan vertical laser scan beam with soft trailing halo
        beam_half = 38
        x0 = max(0, sx - beam_half)
        x1 = min(W, sx + beam_half + 1)
        dx = np.abs(np.arange(x0, x1, dtype=np.float32) - float(sx))
        falloff = np.exp(-dx / 8.5)[None, :, None]
        beam_col = np.array([255.0, 232.0, 45.0], dtype=np.float32)[None, None, :]
        region = img[:, x0:x1].astype(np.float32) + falloff * beam_col * 0.78
        img[:, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)

        # Crisp luminous laser core + precision vertical ticks
        cv2.line(img, (sx, 0), (sx, H - 1), (255, 252, 220), 2, cv2.LINE_AA)
        for ty in range(48, H - 48, 36):
            tick = 9 if (ty % 108 == 0) else 4
            cv2.line(img, (max(0, sx - tick), ty), (min(W - 1, sx + tick), ty), (255, 240, 120), 1, cv2.LINE_AA)

    def draw_bev_radar(self, img: np.ndarray, cam_pos: np.ndarray, cam_yaw: float, cur_dist: float, t_sec: float):
        if len(self.radar_px_all) < 2 or self.W < self.radar_sz + 80:
            return
        x0, y0, sz = self.rx0, self.ry0, self.radar_sz
        _frosted_panel(img, x0, y0, sz, sz, tint_bgr=(18, 12, 7), tint_alpha=0.72,
                       border_bgr=(215, 185, 45), border_alpha=0.52, corner_len=11)

        cx_r, cy_r = x0 + sz // 2, y0 + sz // 2 + 5
        # Subtle concentric radar rings & crosshair grid
        grid_ov = img[y0:y0 + sz, x0:x0 + sz].copy()
        for rad in (sz // 6, sz // 3, int(sz * 0.45)):
            cv2.circle(grid_ov, (cx_r - x0, cy_r - y0), rad, (95, 78, 30), 1, cv2.LINE_AA)
        cv2.line(grid_ov, (cx_r - x0, 22), (cx_r - x0, sz - 6), (75, 62, 26), 1)
        cv2.line(grid_ov, (6, cy_r - y0), (sz - 6, cy_r - y0), (75, 62, 26), 1)
        cv2.addWeighted(grid_ov, 0.35, img[y0:y0 + sz, x0:x0 + sz], 0.65, 0.0, img[y0:y0 + sz, x0:x0 + sz])

        # Neon glow trajectory inside radar ROI
        glow = np.zeros((sz, sz, 3), dtype=np.uint8)
        loc_all = self.radar_px_all - np.array([[x0, y0]], dtype=np.int32)
        cv2.polylines(glow, [loc_all], False, (220, 145, 35), 3, cv2.LINE_AA)
        done_mask = self.cum_dist <= cur_dist
        if int(done_mask.sum()) >= 2:
            cv2.polylines(glow, [loc_all[done_mask]], False, (255, 228, 30), 4, cv2.LINE_AA)
        glow_b = cv2.GaussianBlur(glow, (0, 0), sigmaX=3.0)
        cv2.add(img[y0:y0 + sz, x0:x0 + sz], (glow_b.astype(np.uint16) * 7 // 10).astype(np.uint8),
                dst=img[y0:y0 + sz, x0:x0 + sz])

        cv2.polylines(img, [self.radar_px_all], False, (230, 165, 55), 1, cv2.LINE_AA)
        if int(done_mask.sum()) >= 2:
            cv2.polylines(img, [self.radar_px_all[done_mask]], False, (255, 245, 110), 2, cv2.LINE_AA)

        # Start (green) & End (coral) beacons
        cv2.circle(img, tuple(self.radar_px_all[0]), 4, (130, 235, 65), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(self.radar_px_all[-1]), 4, (105, 115, 255), -1, cv2.LINE_AA)

        # Camera position, frustum cone & animated radar ping
        cpx = int(round(self.r_ox + float(cam_pos[0]) * self.r_scale))
        cpy = int(round(self.r_oy - float(cam_pos[1]) * self.r_scale))
        if x0 + 4 < cpx < x0 + sz - 4 and y0 + 20 < cpy < y0 + sz - 4:
            ping_phase = (t_sec * 0.85) % 1.0
            ping_r = int(round(5 + ping_phase * 22))
            ping_a = (1.0 - ping_phase) * 0.65
            ping_ov = img[y0:y0 + sz, x0:x0 + sz].copy()
            cv2.circle(ping_ov, (cpx - x0, cpy - y0), ping_r, (255, 235, 70), 1, cv2.LINE_AA)
            cv2.addWeighted(ping_ov, ping_a, img[y0:y0 + sz, x0:x0 + sz], 1.0 - ping_a, 0.0, img[y0:y0 + sz, x0:x0 + sz])

            cone_len = 22.0
            half_fov = 0.50
            c1 = (int(round(cpx + cone_len * math.cos(-(cam_yaw - half_fov)))),
                  int(round(cpy + cone_len * math.sin(-(cam_yaw - half_fov)))))
            c2 = (int(round(cpx + cone_len * math.cos(-(cam_yaw + half_fov)))),
                  int(round(cpy + cone_len * math.sin(-(cam_yaw + half_fov)))))
            cone_ov = img[y0:y0 + sz, x0:x0 + sz].copy()
            tri = np.array([[cpx - x0, cpy - y0], [c1[0] - x0, c1[1] - y0], [c2[0] - x0, c2[1] - y0]], dtype=np.int32)
            cv2.fillConvexPoly(cone_ov, tri, (255, 230, 55), cv2.LINE_AA)
            cv2.addWeighted(cone_ov, 0.34, img[y0:y0 + sz, x0:x0 + sz], 0.66, 0.0, img[y0:y0 + sz, x0:x0 + sz])

            cv2.circle(img, (cpx, cpy), 5, (14, 10, 6), -1, cv2.LINE_AA)
            cv2.circle(img, (cpx, cpy), 3, (255, 250, 175), -1, cv2.LINE_AA)

    def draw_hud_and_titles(self, img: np.ndarray, cam_pos: np.ndarray, cam_yaw: float,
                            cur_dist: float, speed: float, t_sec: float,
                            show_minimap: bool, scan_active: bool):
        W, H = self.W, self.H
        # 1. Subtle 4-corner cinematic framing brackets
        ov = img.copy()
        m, bl = 12, 22
        bc = (235, 215, 110)
        for (px, py, dx, dy) in ((m, m, 1, 1), (W - 1 - m, m, -1, 1),
                                 (m, H - 1 - m, 1, -1), (W - 1 - m, H - 1 - m, -1, -1)):
            cv2.line(ov, (px, py), (px + dx * bl, py), bc, 1, cv2.LINE_AA)
            cv2.line(ov, (px, py), (px, py + dy * bl), bc, 1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.38, img, 0.62, 0.0, img)

        # 2. Frosted glass panels (OpenCV fast blur)
        tl_x, tl_y, tl_w, tl_h = 24, 22, 368, 78
        _frosted_panel(img, tl_x, tl_y, tl_w, tl_h, tint_bgr=(18, 12, 7), tint_alpha=0.68,
                       border_bgr=(215, 185, 45), border_alpha=0.45, accent_left=True, corner_len=9)

        # Top-center compass strip
        cp_w, cp_h = 296, 34
        cp_x, cp_y = (W - cp_w) // 2, 22
        show_compass = W >= 960
        if show_compass:
            _frosted_panel(img, cp_x, cp_y, cp_w, cp_h, tint_bgr=(18, 12, 7), tint_alpha=0.62,
                           border_bgr=(200, 175, 55), border_alpha=0.38, corner_len=7)

        # Top-right status pill
        tr_w, tr_h = 192, 32
        tr_x, tr_y = W - tr_w - 24, 22
        _frosted_panel(img, tr_x, tr_y, tr_w, tr_h,
                       tint_bgr=(28, 22, 8) if scan_active else (18, 12, 7),
                       tint_alpha=0.74 if scan_active else 0.64,
                       border_bgr=(255, 235, 65) if scan_active else (195, 175, 55),
                       border_alpha=0.80 if scan_active else 0.42, corner_len=7)

        # Bottom-left timeline scrubber bar
        bl_x, bl_w, bl_h = 24, 368, 38
        bl_y = H - bl_h - 22
        _frosted_panel(img, bl_x, bl_y, bl_w, bl_h, tint_bgr=(18, 12, 7), tint_alpha=0.68,
                       border_bgr=(215, 185, 45), border_alpha=0.42, corner_len=8)

        # Glowing progress track inside bottom-left bar
        prog = max(0.0, min(1.0, cur_dist / self.total_len))
        bar_x0, bar_x1, bar_y = bl_x + 14, bl_x + bl_w - 14, bl_y + 26
        cv2.line(img, (bar_x0, bar_y), (bar_x1, bar_y), (62, 54, 42), 3, cv2.LINE_AA)
        bar_cur = int(round(bar_x0 + (bar_x1 - bar_x0) * prog))
        if bar_cur > bar_x0:
            cv2.line(img, (bar_x0, bar_y), (bar_cur, bar_y), (255, 225, 35), 3, cv2.LINE_AA)
        cv2.circle(img, (bar_cur, bar_y), 4, (255, 250, 200), -1, cv2.LINE_AA)

        # Pulsing status indicator dot in top-left & top-right
        pulse = 0.55 + 0.45 * math.sin(t_sec * 4.5)
        dot_c = (int(255 * pulse), int(235 * pulse), int(45 * pulse))
        cv2.circle(img, (tl_x + 16, tl_y + 17), 4, dot_c, -1, cv2.LINE_AA)
        pill_dot_c = (255, 240, 60) if scan_active else (155, 245, 75)
        cv2.circle(img, (tr_x + 16, tr_y + 16), 4, pill_dot_c, -1, cv2.LINE_AA)

        # Compass ticks & center caret (right 52px reserved for numeric heading readout)
        hdg_deg = (-math.degrees(cam_yaw)) % 360.0
        cp_sep_x = cp_x + cp_w - 52
        if show_compass:
            px_per_deg = 2.6
            c_mid = cp_x + (cp_w - 52) // 2
            for deg in range(0, 360, 15):
                diff = ((deg - hdg_deg + 540.0) % 360.0) - 180.0
                tx = int(round(c_mid + diff * px_per_deg))
                if cp_x + 10 < tx < cp_sep_x - 8:
                    major = (deg % 45 == 0)
                    cv2.line(img, (tx, cp_y + cp_h - (10 if major else 6)),
                             (tx, cp_y + cp_h - 3), (235, 220, 120) if major else (120, 115, 95), 1)
            cv2.line(img, (cp_sep_x, cp_y + 6), (cp_sep_x, cp_y + cp_h - 6), (130, 115, 55), 1, cv2.LINE_AA)
            tri = np.array([[c_mid, cp_y + 7], [c_mid - 5, cp_y + 1], [c_mid + 5, cp_y + 1]], dtype=np.int32)
            cv2.fillConvexPoly(img, tri, (255, 235, 55), cv2.LINE_AA)

        # 3. Crisp TrueType typography via Pillow RGBA overlay (all text rendered in one fast pass!)
        gs_str = f"{self.num_gaussians / 1e6:.2f}M GAUSSIANS" if self.num_gaussians > 0 else "3DGS MAP"
        mm_cur, ss_cur = divmod(int(t_sec), 60)
        mm_tot, ss_tot = divmod(int(round(self.duration_sec)), 60)
        pct = int(round(prog * 100.0))

        # Intro cinematic title alpha (0.35s .. 3.65s)
        title_alpha = 0.0
        if 0.35 <= t_sec <= 3.65:
            if t_sec < 1.10:
                title_alpha = _ease_in_out_cubic((t_sec - 0.35) / 0.75)
            elif t_sec <= 2.80:
                title_alpha = 1.0
            else:
                title_alpha = 1.0 - _ease_in_out_cubic((t_sec - 2.80) / 0.85)

        if _HAS_PIL and self.f_hud_hdr is not None:
            rgba = _PILImage.new("RGBA", (W, H), (0, 0, 0, 0))
            draw = _PILDraw.Draw(rgba)

            # Top-Left Telemetry Text
            draw.text((tl_x + 28, tl_y + 9), "LIGHTNING-LM  //  3DGS FLYTHROUGH",
                      font=self.f_hud_hdr, fill=(105, 238, 255, 245))
            draw.text((tl_x + 14, tl_y + 30), f"{self.scene_name}   ·   {gs_str}",
                      font=self.f_hud_sub, fill=(212, 224, 238, 225))
            draw.text((tl_x + 14, tl_y + 52),
                      f"DIST {cur_dist:5.1f}/{self.total_len:5.1f}m   ALT {cam_pos[2]:+4.1f}m   {speed:4.1f}m/s",
                      font=self.f_mono_sm, fill=(240, 248, 255, 240))

            # Top-Center Compass Labels
            if show_compass:
                cardinals = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
                px_per_deg = 2.6
                c_mid = cp_x + (cp_w - 52) // 2
                for deg, lbl in cardinals.items():
                    diff = ((deg - hdg_deg + 540.0) % 360.0) - 180.0
                    tx = int(round(c_mid + diff * px_per_deg))
                    if cp_x + 16 < tx < cp_sep_x - 18:
                        draw.text((tx - (4 if len(lbl) == 1 else 7), cp_y + 9), lbl,
                                  font=self.f_compass, fill=(220, 236, 250, 220))
                hdg_txt = f"{int(round(hdg_deg)) % 360:03d}°"
                draw.text((cp_sep_x + 10, cp_y + 10), hdg_txt, font=self.f_mono_xs, fill=(95, 238, 255, 240))

            # Top-Right Mode Pill Text
            mode_txt = "NEURAL DEPTH SCAN" if scan_active else "3DGS PHOTOREAL"
            mode_col = (105, 245, 255, 255) if scan_active else (224, 238, 248, 235)
            draw.text((tr_x + 28, tr_y + 9), mode_txt, font=self.f_mono_sm, fill=mode_col)

            # Bottom-Left Timeline Text
            draw.text((bl_x + 14, bl_y + 6), f"TIME  {mm_cur:02d}:{ss_cur:02d} / {mm_tot:02d}:{ss_tot:02d}",
                      font=self.f_mono_xs, fill=(215, 228, 242, 230))
            draw.text((bl_x + bl_w - 50, bl_y + 6), f"{pct:3d}%",
                      font=self.f_mono_sm, fill=(105, 240, 255, 245))

            # Bottom-Right Radar Header Text
            if show_minimap and len(self.radar_px_all) >= 2:
                draw.text((self.rx0 + 10, self.ry0 + 6), "BEV RADAR", font=self.f_mono_xs, fill=(105, 238, 255, 235))
                dist_tag = f"{int(round(self.total_len))}m"
                draw.text((self.rx0 + self.radar_sz - 10 - len(dist_tag) * 7, self.ry0 + 6),
                          dist_tag, font=self.f_mono_xs, fill=(195, 210, 225, 210))

            # Cinematic Intro Title Overlay (centered upper-middle, sleek minimal)
            if title_alpha > 0.02:
                a_main = int(245 * title_alpha)
                a_sub = int(220 * title_alpha)
                a_bg = int(145 * title_alpha)
                cy_t = int(H * 0.40)
                t_top = "LIGHTNING-LM   ·   NEURAL 3D RECONSTRUCTION"
                t_mid = "3D GAUSSIAN SPLATTING FLYTHROUGH"
                t_bot = f"{gs_str}   ·   {self.total_len:.1f}m TRAJECTORY   ·   {W}×{H} HD"
                max_tw = max(
                    draw.textbbox((0, 0), t_top, font=self.f_title_sub)[2],
                    draw.textbbox((0, 0), t_mid, font=self.f_title_big)[2],
                    draw.textbbox((0, 0), t_bot, font=self.f_mono_sm)[2],
                )
                bw = min(W - 48, max(620, max_tw + 84))
                bx0 = (W - bw) // 2
                draw.rounded_rectangle([bx0, cy_t - 54, bx0 + bw, cy_t + 58], radius=10,
                                       fill=(6, 12, 22, a_bg), outline=(45, 215, 255, int(155 * title_alpha)), width=1)
                for txt, fnt, y_off, col in (
                    (t_top, self.f_title_sub, -40, (90, 236, 255, a_sub)),
                    (t_mid, self.f_title_big, -18, (245, 250, 255, a_main)),
                    (t_bot, self.f_mono_sm, 32, (195, 218, 238, a_sub)),
                ):
                    bb = draw.textbbox((0, 0), txt, font=fnt)
                    tw = bb[2] - bb[0]
                    draw.text(((W - tw) // 2, cy_t + y_off), txt, font=fnt, fill=col)
                line_half = int((bw * 0.36) * title_alpha)
                draw.line([(W // 2 - line_half, cy_t + 23), (W // 2 + line_half, cy_t + 23)],
                          fill=(60, 230, 255, int(185 * title_alpha)), width=1)

            ov_arr = np.asarray(rgba, dtype=np.uint8)
            a = ov_arr[:, :, 3:4].astype(np.float32) / 255.0
            ov_bgr = ov_arr[:, :, [2, 1, 0]].astype(np.float32)
            img[:] = np.clip(img.astype(np.float32) * (1.0 - a) + ov_bgr * a, 0, 255).astype(np.uint8)
        else:
            cv2.putText(img, f"LIGHTNING-LM // 3DGS | {cur_dist:.1f}/{self.total_len:.1f}m",
                        (tl_x + 26, tl_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 238, 105), 1, cv2.LINE_AA)

        # 4. Cinematic smooth fade-in (0..0.9s) and fade-out (last 1.1s)
        fade = 1.0
        if t_sec < 0.9:
            fade = min(fade, _ease_in_out_cubic(t_sec / 0.9))
        rem = self.duration_sec - t_sec
        if rem < 1.1:
            fade = min(fade, _ease_in_out_cubic(max(0.0, rem) / 1.1))
        if fade < 0.999:
            img[:] = np.clip(img.astype(np.float32) * fade, 0, 255).astype(np.uint8)


def export_tour_video(engine: "GS3DRenderEngine", out_path: Path,
                      width: int = 1280, height: int = 720, fps: int = 30,
                      fov: float = 70.0, speed: float = 6.0, max_sec: float = 45.0,
                      height_offset: float = 0.5, smooth: float = 0.60,
                      overlay_traj: bool = True, show_minimap: bool = True,
                      overlay_lidar: bool = False, mode: int = 0,
                      max_depth: float = 35.0, scale: float = 1.0,
                      tech_style: bool = True, scan_sweep: bool = True) -> dict:
    """Render and save a smoothed trajectory tour MP4 video with optional high-tech HUD & depth scan."""
    traj_meta = engine.scene_meta.get("traj", {})
    pts = traj_meta.get("points", [])
    if len(pts) < 2:
        raise RuntimeError("Current scene has no valid mapping trajectory (traj_opt.txt / traj_lio.txt)")

    pts_arr = np.asarray(pts, dtype=np.float64)  # [N, 6]: x, y, z, yaw, pitch, dist
    dists = pts_arr[:, 5]
    total_len = float(dists[-1])
    if total_len < 1e-3:
        raise RuntimeError("Mapping trajectory length is too short to export video")

    W = max(320, (int(width) // 2) * 2)
    H = max(240, (int(height) // 2) * 2)
    fps = max(10, min(60, int(fps)))
    speed = max(0.5, float(speed))
    if max_sec > 1.0 and (total_len / speed) > max_sec:
        speed = total_len / max_sec
    duration_sec = total_len / speed
    num_frames = max(2, int(math.ceil(duration_sec * fps)) + 1)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    proc = None
    cv_writer = None
    codec_used = "h264"
    crf = "18" if tech_style else "20"
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", crf,
            "-movflags", "+faststart", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    else:
        codec_used = "mp4v"
        cv_writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not cv_writer.isOpened():
            raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_path}")

    t0 = time.perf_counter()
    dt = 1.0 / fps
    smooth_lvl = max(0.0, min(0.95, float(smooth)))
    speed_scale = max(1.0, speed / 4.0)
    tau_pos = (0.05 + smooth_lvl * smooth_lvl * 1.1) / speed_scale
    tau_ang = (0.08 + smooth_lvl * smooth_lvl * 1.6) / speed_scale
    a_pos = (1.0 - math.exp(-dt / tau_pos)) if smooth_lvl > 0.01 else 1.0
    a_ang = (1.0 - math.exp(-dt / tau_ang)) if smooth_lvl > 0.01 else 1.0

    fx = 0.5 * W / math.tan(math.radians(max(15.0, min(140.0, fov))) * 0.5)
    fy, cx, cy = fx, 0.5 * W, 0.5 * H

    compositor = None
    if tech_style:
        compositor = _TechShowcaseCompositor(
            W, H,
            scene_name=engine.current_scene or "GS3D",
            num_gaussians=int(engine.scene_meta.get("num_gaussians", 0)),
            pts_world=engine.traj_xyz,
            cum_dist=engine.traj_cum_dist,
            total_len=total_len,
            duration_sec=duration_sec,
        )

    def sample_traj(d: float):
        d = max(0.0, min(total_len, d))
        idx = int(np.searchsorted(dists, d, side="right")) - 1
        idx = max(0, min(len(pts_arr) - 2, idx))
        p0, p1 = pts_arr[idx], pts_arr[idx + 1]
        seg = p1[5] - p0[5]
        alpha = max(0.0, min(1.0, (d - p0[5]) / seg)) if seg > 1e-6 else 0.0
        pos = p0[:3] * (1.0 - alpha) + p1[:3] * alpha
        yaw = _lerp_angle(float(p0[3]), float(p1[3]), alpha)
        pitch = float(p0[4]) * (1.0 - alpha) + float(p1[4]) * alpha
        return pos, yaw, pitch

    pitch_bias = 0.0 if traj_meta.get("has_cam_fwds", False) else -0.04
    cur_pos = None
    cur_yaw = 0.0
    cur_pitch = 0.0
    try:
        for f in range(num_frames):
            t_sec = f * dt
            d = min(total_len, t_sec * speed)
            t_pos, t_yaw, t_pitch = sample_traj(d)
            target_pos = np.array([t_pos[0], t_pos[1], t_pos[2] + height_offset], dtype=np.float64)
            target_pitch = max(-1.2, min(1.2, t_pitch + pitch_bias))
            if f == 0:
                cur_pos = target_pos.copy()
                cur_yaw = t_yaw
                cur_pitch = target_pitch
            else:
                cur_pos += (target_pos - cur_pos) * a_pos
                cur_yaw = _lerp_angle(cur_yaw, t_yaw, a_ang)
                cur_pitch += (target_pitch - cur_pitch) * a_ang

            R_wc = yaw_pitch_to_Rwc(cur_yaw, cur_pitch)
            pos_f = cur_pos.astype(np.float32)

            if compositor is not None:
                bgr, _ = engine.render_bgr(
                    R_wc, pos_f, W, H,
                    fov_deg=fov, scaling_mod=scale, mode=mode, max_depth=max_depth,
                    overlay_lidar=overlay_lidar, overlay_traj=False,
                )
                compositor.apply_grade_and_vignette(bgr)

                scan_frac = compositor.scan_sweep_frac(t_sec) if (scan_sweep and mode == 0) else 0.0
                if scan_frac > 0.005:
                    depth_cyber, _ = engine.render_bgr(
                        R_wc, pos_f, W, H,
                        fov_deg=fov, scaling_mod=scale, mode=5, max_depth=max_depth,
                        overlay_lidar=False, overlay_traj=False,
                    )
                    compositor.apply_depth_scan_sweep(bgr, depth_cyber, scan_frac)

                if overlay_traj and len(engine.traj_xyz) >= 2:
                    _draw_3d_polyline_tech(
                        bgr, engine.traj_xyz, engine.traj_cum_dist,
                        R_wc, pos_f, fx, fy, cx, cy, cur_dist=d, t_sec=t_sec,
                    )
                if show_minimap:
                    compositor.draw_bev_radar(bgr, cur_pos, cur_yaw, d, t_sec)
                compositor.draw_hud_and_titles(
                    bgr, cur_pos, cur_yaw, d, speed, t_sec,
                    show_minimap=show_minimap, scan_active=(scan_frac > 0.005),
                )
            else:
                bgr, _ = engine.render_bgr(
                    R_wc, pos_f, W, H,
                    fov_deg=fov, scaling_mod=scale, mode=mode, max_depth=max_depth,
                    overlay_lidar=overlay_lidar, overlay_traj=overlay_traj,
                    traj_cur_dist=d,
                )
                if show_minimap:
                    _draw_bev_minimap(bgr, engine.traj_xyz, engine.traj_cum_dist, cur_pos, cur_yaw, d)
                if W > 340 and H > 50:
                    roi = bgr[12:40, 12:322]
                    ov = np.full_like(roi, (18, 14, 10), dtype=np.uint8)
                    cv2.addWeighted(ov, 0.72, roi, 0.28, 0.0, roi)
                    pct = int(100.0 * d / max(1e-3, total_len))
                    txt = f"3DGS Tour | {d:.1f} / {total_len:.1f} m ({pct}%)"
                    cv2.putText(bgr, txt, (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 248), 1, cv2.LINE_AA)

            if proc is not None:
                proc.stdin.write(bgr.tobytes())
            else:
                cv_writer.write(bgr)
    finally:
        if proc is not None:
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}")
        if cv_writer is not None:
            cv_writer.release()

    elapsed = time.perf_counter() - t0
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2) if out_path.exists() else 0.0
    print(f"[Viewer] Exported tour video: {out_path} ({num_frames} frames, {W}x{H} @ {fps}fps, "
          f"{duration_sec:.1f}s, {size_mb} MB, codec={codec_used}, style={'tech' if tech_style else 'clean'}) in {elapsed:.1f}s")
    return {
        "path": str(out_path),
        "width": W,
        "height": H,
        "fps": fps,
        "frames": num_frames,
        "duration_sec": round(duration_sec, 2),
        "speed": round(speed, 2),
        "size_mb": size_mb,
        "codec": codec_used,
        "style": "tech" if tech_style else "clean",
        "elapsed_sec": round(elapsed, 2),
    }


class GS3DRenderEngine:
    """Thin ctypes wrapper around liblightning.gs3d.so viewer C API."""

    def __init__(self, lib_path: Path):
        # Preload torch/cuda and yaml-cpp runtime so all symbols resolve cleanly
        import torch  # noqa: F401
        for dep in ("libyaml-cpp.so", "libyaml-cpp.so.0.7"):
            try:
                ctypes.CDLL(dep, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass
        self.lib = ctypes.CDLL(str(lib_path))

        self.lib.gs3d_viewer_create.restype = ctypes.c_void_p
        self.lib.gs3d_viewer_create.argtypes = []

        self.lib.gs3d_viewer_destroy.restype = None
        self.lib.gs3d_viewer_destroy.argtypes = [ctypes.c_void_p]

        self.lib.gs3d_viewer_load_ply.restype = ctypes.c_int
        self.lib.gs3d_viewer_load_ply.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
        ]

        self.lib.gs3d_viewer_render.restype = ctypes.c_int
        self.lib.gs3d_viewer_render.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8),
        ]

        self.lib.gs3d_lzf_decompress.restype = ctypes.c_int64
        self.lib.gs3d_lzf_decompress.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
        ]
        if hasattr(self.lib, "gs3d_viewer_get_planar_info"):
            self.lib.gs3d_viewer_get_planar_info.restype = ctypes.c_int
            self.lib.gs3d_viewer_get_planar_info.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
            ]

        self.handle = self.lib.gs3d_viewer_create()
        self.current_scene = None
        self.scene_meta = {}
        self.lidar_xyz = np.zeros((0, 3), dtype=np.float32)
        self.lidar_colors = np.zeros((0, 3), dtype=np.uint8)
        self.traj_xyz = np.zeros((0, 3), dtype=np.float32)
        self.traj_cum_dist = np.zeros((0,), dtype=np.float32)
        self.buf_shape = (0, 0)
        self.bgr_buf = None

    def load_scene(self, name: str, ply_path: Path, pcd_path: Path = None, scene_dir: Path = None):
        t0 = time.perf_counter()
        bmin = (ctypes.c_float * 3)()
        bmax = (ctypes.c_float * 3)()
        cent = (ctypes.c_float * 3)()
        npts = ctypes.c_int(0)
        rc = self.lib.gs3d_viewer_load_ply(
            self.handle, str(ply_path).encode("utf-8"), bmin, bmax, cent, ctypes.byref(npts)
        )
        if rc != 0:
            raise RuntimeError(f"gs3d_viewer_load_ply failed with code {rc} for {ply_path}")

        n_planes = ctypes.c_int(0)
        area_m2 = ctypes.c_float(0.0)
        if hasattr(self.lib, "gs3d_viewer_get_planar_info"):
            self.lib.gs3d_viewer_get_planar_info(self.handle, ctypes.byref(n_planes), ctypes.byref(area_m2))

        self.current_scene = name
        self.scene_meta = {
            "name": name,
            "ply_path": str(ply_path),
            "ply_mb": round(ply_path.stat().st_size / (1024 * 1024), 1),
            "num_gaussians": int(npts.value),
            "num_planes": int(n_planes.value),
            "planar_area_m2": round(float(area_m2.value), 1),
            "bbox_min": [float(bmin[0]), float(bmin[1]), float(bmin[2])],
            "bbox_max": [float(bmax[0]), float(bmax[1]), float(bmax[2])],
            "centroid": [float(cent[0]), float(cent[1]), float(cent[2])],
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

        if pcd_path and pcd_path.exists():
            xyz = load_pcd_xyz(pcd_path, max_points=120000, lzf_fn=self.lib.gs3d_lzf_decompress)
            self.lidar_xyz = xyz
            if len(xyz) > 0:
                z = xyz[:, 2]
                z0, z1 = np.percentile(z, 2), np.percentile(z, 98)
                zn = np.clip((z - z0) / max(1e-3, z1 - z0) * 255.0, 0, 255).astype(np.uint8)
                self.lidar_colors = cv2.applyColorMap(zn.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
            else:
                self.lidar_colors = np.zeros((0, 3), dtype=np.uint8)
        else:
            self.lidar_xyz = np.zeros((0, 3), dtype=np.float32)
            self.lidar_colors = np.zeros((0, 3), dtype=np.uint8)

        self.scene_meta["lidar_pts"] = int(len(self.lidar_xyz))
        s_dir = scene_dir if scene_dir is not None else ply_path.parent.parent
        traj_info = load_trajectory(s_dir)
        self.traj_xyz = traj_info["xyz"]
        self.traj_cum_dist = traj_info["cum_dist"]
        self.scene_meta["traj"] = {
            "source": traj_info["source"],
            "count": traj_info["count"],
            "raw_count": traj_info.get("raw_count", traj_info["count"]),
            "length": traj_info["length"],
            "points": traj_info["points"],
        }

        pa_str = f" + {n_planes.value} PlanarAtlas ({area_m2.value:.1f} m²)" if n_planes.value > 0 else ""
        print(f"[Viewer] Loaded '{name}': {npts.value:,} Gaussians ({self.scene_meta['ply_mb']} MB){pa_str} + "
              f"{len(self.lidar_xyz):,} LiDAR pts + {traj_info['count']} traj pts ({traj_info['length']} m) "
              f"in {self.scene_meta['load_ms']} ms")
        return self.scene_meta

    def render_bgr(self, R_wc: np.ndarray, t_wc: np.ndarray, W: int, H: int,
                   fov_deg: float = 60.0, scaling_mod: float = 1.0,
                   mode: int = 0, max_depth: float = 40.0,
                   overlay_lidar: bool = False,
                   overlay_traj: bool = False,
                   traj_cur_dist: float = -1.0,
                   traj_cur_pos: np.ndarray = None) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if self.buf_shape != (H, W) or self.bgr_buf is None:
            self.bgr_buf = np.empty((H, W, 3), dtype=np.uint8)
            self.buf_shape = (H, W)

        fx = 0.5 * W / math.tan(math.radians(max(15.0, min(140.0, fov_deg))) * 0.5)
        fy = fx
        cx = 0.5 * W
        cy = 0.5 * H

        R_f = np.ascontiguousarray(R_wc, dtype=np.float32)
        t_f = np.ascontiguousarray(t_wc, dtype=np.float32)
        rc = self.lib.gs3d_viewer_render(
            self.handle,
            R_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            t_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(W), int(H),
            float(fx), float(fy), float(cx), float(cy),
            float(scaling_mod), int(mode), float(max_depth),
            self.bgr_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"gs3d_viewer_render failed: {rc}")

        img = self.bgr_buf.copy()

        if overlay_lidar and len(self.lidar_xyz) > 0:
            R_cw = R_f.T
            p_cam = (self.lidar_xyz - t_f[None, :]) @ R_cw.T
            z = p_cam[:, 2]
            mask = (z > 0.3) & (z < max_depth)
            if np.any(mask):
                pc = p_cam[mask]
                col = self.lidar_colors[mask]
                u = (fx * pc[:, 0] / pc[:, 2] + cx).astype(np.int32)
                v = (fy * pc[:, 1] / pc[:, 2] + cy).astype(np.int32)
                in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                u, v, col = u[in_img], v[in_img], col[in_img]
                # Alpha-blend 1px LiDAR dots so alignment with 3DGS edges is unmistakable
                img[v, u] = (img[v, u].astype(np.uint16) * 3 + col.astype(np.uint16) * 7) // 10

        if overlay_traj and len(self.traj_xyz) >= 2:
            _draw_3d_polyline(
                img, self.traj_xyz, self.traj_cum_dist,
                R_f, t_f, fx, fy, cx, cy,
                cur_dist=traj_cur_dist, cur_pos=traj_cur_pos,
            )

        render_ms = (time.perf_counter() - t0) * 1000.0
        return img, render_ms


def yaw_pitch_to_Rwc(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """
    Build OpenCV camera-to-world rotation R_wc in a Z-up LiDAR SLAM world frame.
    Camera convention: +Z forward, +X right, +Y down.
    yaw=0, pitch=0 looks along world +X with camera up along world +Z.
    """
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    fwd = np.array([cp * cy, cp * sy, sp], dtype=np.float32)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-5:
        right = np.array([-sy, cy, 0.0], dtype=np.float32)
    else:
        right /= rn
    down = np.cross(fwd, right)
    down /= max(1e-6, np.linalg.norm(down))
    # Columns of R_wc are [right (+X_c), down (+Y_c), fwd (+Z_c)]
    return np.stack([right, down, fwd], axis=1)


def discover_scenes(data_dir: Path) -> dict[str, dict]:
    scenes = {}
    if not data_dir.exists():
        return scenes
    for ply in sorted(data_dir.glob("*/gs3d/point_cloud.ply")):
        scene_dir = ply.parent.parent
        name = scene_dir.name
        gs_dir = ply.parent
        pcd = scene_dir / "global.pcd"
        s2_vis = sorted([p.name for p in (gs_dir / "stage2_vis").glob("*.jpg")]) if (gs_dir / "stage2_vis").exists() else []
        s1_vis = sorted([p.name for p in (gs_dir / "stage1_vis").glob("*.jpg")]) if (gs_dir / "stage1_vis").exists() else []
        renders = sorted([p.name for p in (gs_dir / "render").glob("*.jpg")]) if (gs_dir / "render").exists() else []
        tour_mp4 = gs_dir / "tour.mp4"
        scenes[name] = {
            "name": name,
            "scene_dir": scene_dir,
            "gs_dir": gs_dir,
            "ply_path": ply,
            "pcd_path": pcd if pcd.exists() else None,
            "ply_mb": round(ply.stat().st_size / (1024 * 1024), 1),
            "stage2_vis": s2_vis,
            "stage1_vis": s1_vis,
            "renders": renders,
            "has_tour_video": tour_mp4.exists(),
            "tour_video_mb": round(tour_mp4.stat().st_size / (1024 * 1024), 2) if tour_mp4.exists() else 0.0,
        }
    return scenes


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Gaussian-LIC Remote 3DGS Viewer</title>
<style>
  :root {
    --bg: #0f1117; --panel: #171b24; --border: #262c3a;
    --text: #e6edf3; --muted: #8b949e; --accent: #3b82f6; --accent2: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  header {
    display: flex; align-items: center; gap: 12px; padding: 8px 14px;
    background: var(--panel); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; letter-spacing: 0.2px; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #1f2937; color: #93c5fd; }
  .tabs { display: flex; gap: 6px; margin-left: auto; }
  .tab-btn {
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    padding: 5px 12px; border-radius: 6px; cursor: pointer; font-size: 13px;
  }
  .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  select, button, input[type=range] { accent-color: var(--accent); }
  select, .ctrl-btn {
    background: #0d1117; color: var(--text); border: 1px solid var(--border);
    padding: 5px 9px; border-radius: 6px; font-size: 12px; cursor: pointer;
  }
  .ctrl-btn:hover { border-color: var(--accent); }
  .ctrl-btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }

  #main { display: flex; flex: 1; min-height: 0; }
  #tab-live, #tab-gallery { display: none; flex: 1; min-height: 0; width: 100%; }
  #tab-live.active { display: flex; }
  #tab-gallery.active { display: flex; flex-direction: column; overflow-y: auto; padding: 16px; gap: 18px; }

  #viewport-wrap {
    flex: 1; position: relative; background: #05070a;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
    user-select: none;
  }
  #view-canvas {
    max-width: 100%; max-height: 100%; width: 100%; height: 100%;
    object-fit: contain; cursor: grab;
  }
  #view-canvas:active { cursor: grabbing; }
  #hud {
    position: absolute; top: 10px; left: 10px; pointer-events: none;
    background: rgba(10,14,20,0.72); border: 1px solid rgba(255,255,255,0.08);
    padding: 7px 10px; border-radius: 8px; font-size: 12px; line-height: 1.5;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  #help-hint {
    position: absolute; bottom: 10px; left: 10px; pointer-events: none;
    background: rgba(10,14,20,0.72); padding: 6px 10px; border-radius: 6px;
    font-size: 11px; color: var(--muted);
  }
  #minimap-box {
    position: absolute; bottom: 12px; right: 12px;
    background: rgba(12,16,24,0.82); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px; padding: 6px; backdrop-filter: blur(6px);
    display: flex; flex-direction: column; gap: 4px; box-shadow: 0 4px 18px rgba(0,0,0,0.45);
  }
  #minimap-header {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 11px; color: var(--muted); padding: 0 2px;
  }
  #minimap-canvas {
    width: 196px; height: 196px; border-radius: 6px; background: #070a10;
    cursor: crosshair; display: block;
  }
  #minimap-box.collapsed #minimap-canvas { display: none; }
  .ctrl-btn.active-tour { background: var(--accent2); border-color: var(--accent2); color: #052e16; font-weight: 600; }
  .mini-btn {
    background: transparent; border: 1px solid var(--border); color: var(--muted);
    border-radius: 4px; font-size: 10px; padding: 1px 5px; cursor: pointer;
  }
  .mini-btn:hover { color: var(--text); border-color: var(--accent); }

  #sidebar {
    width: 280px; background: var(--panel); border-left: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; flex-shrink: 0;
  }
  .group { border: 1px solid var(--border); border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
  .group-title { font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 600; letter-spacing: 0.5px; }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; }
  .row label { color: var(--muted); }
  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .val { font-family: ui-monospace, monospace; font-size: 11px; color: #93c5fd; }

  /* Gallery & sequence player */
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; }
  .seq-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  .seq-pair img { width: 100%; border-radius: 6px; border: 1px solid var(--border); background: #000; }
  .vis-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 12px; }
  .vis-item { background: #0d1117; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .vis-item img { width: 100%; display: block; cursor: zoom-in; }
  .vis-cap { padding: 6px 10px; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
</style>
</head>
<body>
<header>
  <h1>Gaussian-LIC Remote 3DGS Viewer</h1>
  <span class="badge">Zero-Download GPU Stream</span>
  <select id="scene-select"></select>
  <button class="ctrl-btn" id="btn-refresh-scenes" title="重新扫描 data/ 目录">刷新地图</button>
  <div class="tabs">
    <button class="tab-btn active" data-tab="live">3D 实时交互漫游</button>
    <button class="tab-btn" data-tab="gallery">对比图与轨迹回放</button>
  </div>
</header>

<div id="main">
  <!-- TAB 1: LIVE GPU STREAM -->
  <div id="tab-live" class="active">
    <div id="viewport-wrap">
      <canvas id="view-canvas"></canvas>
      <div id="hud">Connecting to GPU renderer...</div>
      <div id="help-hint">左键拖拽: 旋转/环顾 | 右键拖拽: 平移 | 滚轮: 进退 | WASD+QE: 自由飞行 | T: 沿轨迹漫游/暂停</div>
      <div id="minimap-box" style="display:none;">
        <div id="minimap-header">
          <span id="minimap-title">建图轨迹鸟瞰 (点击跳转)</span>
          <button class="mini-btn" id="btn-toggle-minimap">收起</button>
        </div>
        <canvas id="minimap-canvas" width="196" height="196"></canvas>
      </div>
    </div>
    <div id="sidebar">
      <div class="group">
        <div class="group-title">渲染模式</div>
        <div class="row">
          <label>模式</label>
          <select id="render-mode">
            <option value="0">全场景融合 RGB (Hybrid)</option>
            <option value="2">分屏 RGB | 深度</option>
            <option value="1">Metric 深度 (Turbo)</option>
            <option value="3">仅平面贴图 (Planar Atlas)</option>
            <option value="4">仅非平面 3DGS</option>
            <option value="5">全息赛博深度 (线框)</option>
          </select>
        </div>
        <div class="row">
          <label><input type="checkbox" id="overlay-traj" checked /> 显示建图轨迹 (3D 叠加)</label>
        </div>
        <div class="row">
          <label><input type="checkbox" id="overlay-lidar" /> 叠加激光点云 (global.pcd)</label>
        </div>
        <div class="row">
          <label>分辨率</label>
          <select id="resolution">
            <option value="640x480">640 × 480 (超快)</option>
            <option value="960x720" selected>960 × 720 (均衡)</option>
            <option value="1280x720">1280 × 720 (16:9 展示)</option>
            <option value="1280x960">1280 × 960 (高清)</option>
          </select>
        </div>
        <div class="row">
          <label>JPEG 质量 <span class="val" id="val-jpeg">82</span></label>
          <input type="range" id="jpeg-q" min="50" max="96" value="82" />
        </div>
      </div>

      <div class="group">
        <div class="group-title">相机与参数</div>
        <div class="row">
          <label>FOV <span class="val" id="val-fov">60°</span></label>
          <input type="range" id="fov" min="35" max="105" value="60" />
        </div>
        <div class="row">
          <label>GS 缩放 <span class="val" id="val-scale">1.00</span></label>
          <input type="range" id="gs-scale" min="0.2" max="1.5" step="0.05" value="1.0" />
        </div>
        <div class="row">
          <label>深度范围 <span class="val" id="val-depth">35m</span></label>
          <input type="range" id="max-depth" min="10" max="80" step="5" value="35" />
        </div>
        <div class="row">
          <label>飞行速度 <span class="val" id="val-speed">3.0 m/s</span></label>
          <input type="range" id="fly-speed" min="0.5" max="15" step="0.5" value="3.0" />
        </div>
      </div>

      <div class="group" id="tour-group">
        <div class="group-title">沿建图轨迹漫游</div>
        <div id="tour-unavailable" style="font-size:12px;color:var(--muted);display:none;">当前地图未找到轨迹文件 (traj_opt.txt)</div>
        <div id="tour-controls" style="display:flex;flex-direction:column;gap:8px;">
          <div class="btn-grid">
            <button class="ctrl-btn primary" id="btn-tour-play">▶ 沿轨迹漫游</button>
            <button class="ctrl-btn" id="btn-tour-reset">回到起点</button>
          </div>
          <div>
            <div class="row" style="margin-bottom:2px;">
              <label>进度</label>
              <span class="val" id="val-tour-prog">0.0 / 0.0 m</span>
            </div>
            <input type="range" id="tour-progress" min="0" max="1000" value="0" style="width:100%;" />
          </div>
          <div class="row">
            <label>漫游速度 <span class="val" id="val-tour-speed">4.0 m/s</span></label>
            <input type="range" id="tour-speed" min="0.5" max="20" step="0.5" value="4.0" />
          </div>
          <div class="row">
            <label>高度偏移 <span class="val" id="val-tour-height">+0.4 m</span></label>
            <input type="range" id="tour-height" min="-0.5" max="3.0" step="0.1" value="0.4" />
          </div>
          <div class="row">
            <label>云台平滑 <span class="val" id="val-tour-smooth">0.60</span></label>
            <input type="range" id="tour-smooth" min="0.0" max="0.95" step="0.05" value="0.60" />
          </div>
          <div class="row">
            <label><input type="checkbox" id="tour-follow-dir" checked /> 视角跟随轨迹方向</label>
            <button class="mini-btn" id="btn-tour-recenter" title="将环顾偏角归正到前进方向">归正</button>
          </div>
          <div class="row">
            <label><input type="checkbox" id="tour-loop" checked /> 循环漫游</label>
            <label><input type="checkbox" id="show-minimap" checked /> 轨迹小地图</label>
          </div>
          <div class="row">
            <label><input type="checkbox" id="tour-tech-style" checked /> 科技感展示 (16:9+全息HUD+深度扫频)</label>
          </div>
          <button class="ctrl-btn" id="btn-tour-export" style="width:100%;">🎬 导出漫游视频 (MP4)</button>
          <div id="tour-export-status" style="font-size:11px;color:var(--muted);line-height:1.4;"></div>
        </div>
      </div>

      <div class="group">
        <div class="group-title">快速视角预设</div>
        <div class="btn-grid">
          <button class="ctrl-btn" id="preset-origin">SLAM 起点</button>
          <button class="ctrl-btn" id="preset-bird">俯瞰全景</button>
          <button class="ctrl-btn" id="preset-center">场景中心</button>
          <button class="ctrl-btn" id="preset-snapshot">保存截图</button>
        </div>
      </div>

      <div class="group">
        <div class="group-title">当前地图信息</div>
        <div id="scene-info" style="font-size:12px;color:var(--muted);line-height:1.6;">加载中...</div>
      </div>
    </div>
  </div>

  <!-- TAB 2: GALLERY & SEQUENCE PLAYER -->
  <div id="tab-gallery">
    <div class="card">
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
        <h2 style="margin:0;">轨迹逐帧对比回放 (GT vs 3DGS Render)</h2>
        <button class="ctrl-btn primary" id="seq-play">▶ 播放</button>
        <input type="range" id="seq-slider" min="0" max="0" value="0" style="flex:1;min-width:200px;" />
        <span class="val" id="seq-label">0 / 0</span>
      </div>
      <div class="seq-pair">
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">Ground Truth RGB</div>
          <img id="seq-gt" alt="GT" />
        </div>
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">3DGS Rendered RGB</div>
          <img id="seq-render" alt="Render" />
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Stage-2 最终 6 联对比图 (点击可新标签页放大)</h2>
      <div class="vis-grid" id="stage2-grid"></div>
    </div>

    <div class="card">
      <h2>Stage-1 深度补全与 NDT 锚点诊断图</h2>
      <div class="vis-grid" id="stage1-grid"></div>
    </div>
  </div>
</div>

<script>
const canvas = document.getElementById('view-canvas');
const ctx = canvas.getContext('2d');
const hud = document.getElementById('hud');
const sceneSelect = document.getElementById('scene-select');
const sceneInfo = document.getElementById('scene-info');

let scenes = {};
let currentMeta = null;
let ws = null;
let pendingFrame = false;
let dirty = true;
let fpsHist = [];

// Camera state in Z-up LiDAR world coordinates
const cam = { pos: [0, 0, 0.6], yaw: 0.0, pitch: 0.0 };
const keys = {};

// Mapping trajectory & tour state
const tour = {
  points: [],      // [[x, y, z, yaw, pitch, dist], ...]
  length: 0.0,
  source: null,
  playing: false,
  dist: 0.0,
  curIdx: 0,
  curPos: null,    // [x, y, z] on trajectory
  lookYawOff: 0.0, // user mouse-look offset relative to trajectory tangent
  lookPitchOff: -0.04,
};
const minimapBox = document.getElementById('minimap-box');
const minimapCanvas = document.getElementById('minimap-canvas');
const minimapCtx = minimapCanvas.getContext('2d');
let minimapXform = null;

function lerpAngle(a, b, t) {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * t;
}

function sampleTrajectory(dist) {
  const pts = tour.points;
  const n = pts.length;
  if (n === 0) return null;
  if (n === 1 || tour.length <= 1e-4) {
    const p = pts[0];
    return { pos: [p[0], p[1], p[2]], yaw: p[3], pitch: p[4], idx: 0, dist: 0 };
  }
  const d = Math.max(0, Math.min(tour.length, dist));
  let lo = 0, hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid][5] <= d) lo = mid; else hi = mid;
  }
  const p0 = pts[lo], p1 = pts[hi];
  const seg = p1[5] - p0[5];
  const alpha = seg > 1e-6 ? Math.max(0, Math.min(1, (d - p0[5]) / seg)) : 0;
  return {
    pos: [
      p0[0] + (p1[0] - p0[0]) * alpha,
      p0[1] + (p1[1] - p0[1]) * alpha,
      p0[2] + (p1[2] - p0[2]) * alpha,
    ],
    yaw: lerpAngle(p0[3], p1[3], alpha),
    pitch: p0[4] + (p1[4] - p0[4]) * alpha,
    idx: lo,
    dist: d,
  };
}

function applyTourPose(dist, forceHeading = false, smoothDt = 0.0) {
  const s = sampleTrajectory(dist);
  if (!s) return;
  const hOff = parseFloat(document.getElementById('tour-height').value);
  tour.dist = s.dist;
  tour.curIdx = s.idx;
  tour.curPos = s.pos;

  const targetPos = [s.pos[0], s.pos[1], s.pos[2] + hOff];
  const smoothLevel = parseFloat(document.getElementById('tour-smooth').value);
  // smoothDt > 0 during continuous playback -> gimbal exponential damping; smoothDt === 0 -> instant snap (slider/click)
  if (smoothDt > 0 && smoothLevel > 0.01) {
    // Map smoothLevel [0..0.95] to time constant tau [0.05s..1.4s]
    const tauPos = 0.05 + smoothLevel * smoothLevel * 1.1;
    const tauAng = 0.08 + smoothLevel * smoothLevel * 1.6;
    const aPos = 1.0 - Math.exp(-smoothDt / tauPos);
    const aAng = 1.0 - Math.exp(-smoothDt / tauAng);
    cam.pos[0] += (targetPos[0] - cam.pos[0]) * aPos;
    cam.pos[1] += (targetPos[1] - cam.pos[1]) * aPos;
    cam.pos[2] += (targetPos[2] - cam.pos[2]) * aPos;
    if (forceHeading || document.getElementById('tour-follow-dir').checked) {
      const targetYaw = s.yaw + tour.lookYawOff;
      const targetPitch = Math.max(-1.45, Math.min(1.45, s.pitch + tour.lookPitchOff));
      cam.yaw = lerpAngle(cam.yaw, targetYaw, aAng);
      cam.pitch += (targetPitch - cam.pitch) * aAng;
    }
  } else {
    cam.pos = targetPos;
    if (forceHeading || document.getElementById('tour-follow-dir').checked) {
      cam.yaw = s.yaw + tour.lookYawOff;
      cam.pitch = Math.max(-1.45, Math.min(1.45, s.pitch + tour.lookPitchOff));
    }
  }
  updateTourUI();
  drawMinimap();
  dirty = true;
}

function setTourPlaying(flag) {
  if (!tour.points.length) flag = false;
  tour.playing = flag;
  const btn = document.getElementById('btn-tour-play');
  if (tour.playing) {
    btn.textContent = '⏸ 暂停漫游';
    btn.classList.add('active-tour');
    btn.classList.remove('primary');
    applyTourPose(tour.dist);
  } else {
    btn.textContent = '▶ 沿轨迹漫游';
    btn.classList.remove('active-tour');
    btn.classList.add('primary');
  }
}

function updateTourUI() {
  const slider = document.getElementById('tour-progress');
  const lbl = document.getElementById('val-tour-prog');
  if (!tour.points.length || tour.length <= 1e-4) {
    slider.value = 0;
    lbl.textContent = '0.0 / 0.0 m';
    return;
  }
  slider.value = Math.round((tour.dist / tour.length) * 1000);
  lbl.textContent = `KF #${tour.curIdx} | ${tour.dist.toFixed(1)} / ${tour.length.toFixed(1)} m`;
}

function updateTourExportStatus() {
  const box = document.getElementById('tour-export-status');
  const s = currentMeta ? scenes[currentMeta.name] : null;
  if (s && s.has_tour_video) {
    const url = `/media/${encodeURIComponent(s.name)}/tour.mp4?t=${Date.now()}`;
    box.innerHTML = `已有视频 (${s.tour_video_mb} MB)：<a href="${url}" target="_blank" style="color:#93c5fd;">预览</a> · <a href="${url}" download="${s.name}_tour.mp4" style="color:#46f5c3;">下载 MP4</a>`;
  } else {
    box.textContent = '';
  }
}

function setupTrajectory(meta) {
  setTourPlaying(false);
  const t = meta && meta.traj ? meta.traj : null;
  tour.points = (t && Array.isArray(t.points)) ? t.points : [];
  tour.length = t ? (t.length || 0) : 0;
  tour.source = t ? t.source : null;
  tour.dist = 0.0;
  tour.curIdx = 0;
  tour.curPos = tour.points.length ? [tour.points[0][0], tour.points[0][1], tour.points[0][2]] : null;
  tour.lookYawOff = 0.0;
  tour.lookPitchOff = -0.04;

  const hasTraj = tour.points.length >= 2;
  document.getElementById('tour-controls').style.display = hasTraj ? 'flex' : 'none';
  document.getElementById('tour-unavailable').style.display = hasTraj ? 'none' : 'block';
  updateMinimapVisibility();
  updateTourUI();
  updateTourExportStatus();
  drawMinimap();
}

function updateMinimapVisibility() {
  const show = tour.points.length >= 2 && document.getElementById('show-minimap').checked;
  minimapBox.style.display = show ? 'flex' : 'none';
}

function drawMinimap() {
  if (tour.points.length < 2 || minimapBox.style.display === 'none' || minimapBox.classList.contains('collapsed')) return;
  const W = minimapCanvas.width, H = minimapCanvas.height;
  minimapCtx.clearRect(0, 0, W, H);
  minimapCtx.fillStyle = '#070a10';
  minimapCtx.fillRect(0, 0, W, H);

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of tour.points) {
    if (p[0] < minX) minX = p[0];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  const pad = 16;
  const spanX = Math.max(1e-2, maxX - minX);
  const spanY = Math.max(1e-2, maxY - minY);
  const scale = Math.min((W - 2 * pad) / spanX, (H - 2 * pad) / spanY);
  const ox = (W - spanX * scale) * 0.5 - minX * scale;
  const oy = (H - spanY * scale) * 0.5 + maxY * scale;
  minimapXform = { scale, ox, oy };

  const toPx = (x, y) => [ox + x * scale, oy - y * scale];

  // Subtle grid
  minimapCtx.strokeStyle = 'rgba(255,255,255,0.06)';
  minimapCtx.lineWidth = 1;
  for (let g = 1; g < 4; g++) {
    minimapCtx.beginPath();
    minimapCtx.moveTo(W * g / 4, 0); minimapCtx.lineTo(W * g / 4, H);
    minimapCtx.moveTo(0, H * g / 4); minimapCtx.lineTo(W, H * g / 4);
    minimapCtx.stroke();
  }

  // Full trajectory path
  minimapCtx.strokeStyle = '#38bdf8';
  minimapCtx.lineWidth = 2;
  minimapCtx.beginPath();
  for (let i = 0; i < tour.points.length; i++) {
    const [px, py] = toPx(tour.points[i][0], tour.points[i][1]);
    if (i === 0) minimapCtx.moveTo(px, py); else minimapCtx.lineTo(px, py);
  }
  minimapCtx.stroke();

  // Traveled path highlight
  if (tour.dist > 0.05) {
    minimapCtx.strokeStyle = '#46f5c3';
    minimapCtx.lineWidth = 2.6;
    minimapCtx.beginPath();
    for (let i = 0; i < tour.points.length; i++) {
      const p = tour.points[i];
      const [px, py] = toPx(p[0], p[1]);
      if (i === 0) minimapCtx.moveTo(px, py); else minimapCtx.lineTo(px, py);
      if (p[5] >= tour.dist) break;
    }
    minimapCtx.stroke();
  }

  // Start (green) & End (red) dots
  const [sx, sy] = toPx(tour.points[0][0], tour.points[0][1]);
  const lastP = tour.points[tour.points.length - 1];
  const [ex, ey] = toPx(lastP[0], lastP[1]);
  minimapCtx.fillStyle = '#22c55e';
  minimapCtx.beginPath(); minimapCtx.arc(sx, sy, 4, 0, 2 * Math.PI); minimapCtx.fill();
  minimapCtx.fillStyle = '#ef4444';
  minimapCtx.beginPath(); minimapCtx.arc(ex, ey, 4, 0, 2 * Math.PI); minimapCtx.fill();

  // Active camera frustum cone + dot
  const [cx, cy] = toPx(cam.pos[0], cam.pos[1]);
  const coneLen = 16;
  const halfFov = 0.48;
  // In BEV canvas: +X is right, +Y is up -> canvas angle = -yaw
  const a0 = -(cam.yaw - halfFov), a1 = -(cam.yaw + halfFov);
  minimapCtx.fillStyle = 'rgba(250, 204, 21, 0.28)';
  minimapCtx.beginPath();
  minimapCtx.moveTo(cx, cy);
  minimapCtx.arc(cx, cy, coneLen, Math.min(a0, a1), Math.max(a0, a1));
  minimapCtx.closePath();
  minimapCtx.fill();

  minimapCtx.fillStyle = '#facc15';
  minimapCtx.strokeStyle = '#090d14';
  minimapCtx.lineWidth = 1.5;
  minimapCtx.beginPath(); minimapCtx.arc(cx, cy, 4.5, 0, 2 * Math.PI); minimapCtx.fill(); minimapCtx.stroke();
}

minimapCanvas.addEventListener('click', (e) => {
  if (!minimapXform || tour.points.length < 2) return;
  const rect = minimapCanvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (minimapCanvas.width / rect.width);
  const my = (e.clientY - rect.top) * (minimapCanvas.height / rect.height);
  const wx = (mx - minimapXform.ox) / minimapXform.scale;
  const wy = (minimapXform.oy - my) / minimapXform.scale;
  let bestIdx = 0, bestD2 = Infinity;
  for (let i = 0; i < tour.points.length; i++) {
    const dx = tour.points[i][0] - wx, dy = tour.points[i][1] - wy;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
  }
  applyTourPose(tour.points[bestIdx][5], true);
});

function fwdVec() {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  return [cp * Math.cos(cam.yaw), cp * Math.sin(cam.yaw), sp];
}
function rightVec() {
  const f = fwdVec();
  let rx = f[1], ry = -f[0], rz = 0; // f x (0,0,1)
  const n = Math.hypot(rx, ry) || 1;
  return [rx / n, ry / n, 0];
}
function setPreset(kind) {
  if (!currentMeta) return;
  setTourPlaying(false);
  const mn = currentMeta.bbox_min, mx = currentMeta.bbox_max, c = currentMeta.centroid;
  const span = Math.hypot(mx[0] - mn[0], mx[1] - mn[1]) || 10;
  if (kind === 'origin') {
    if (tour.points.length >= 2) {
      tour.lookYawOff = 0.0;
      tour.lookPitchOff = -0.04;
      applyTourPose(0.0, true);
      return;
    }
    cam.pos = [0, 0, 0.5];
    cam.yaw = Math.atan2(c[1], c[0]);
    cam.pitch = -0.05;
  } else if (kind === 'bird') {
    cam.pos = [c[0] - span * 0.35, c[1] - span * 0.35, mx[2] + Math.max(12, span * 0.45)];
    cam.yaw = Math.atan2(c[1] - cam.pos[1], c[0] - cam.pos[0]);
    cam.pitch = -0.78;
  } else if (kind === 'center') {
    cam.pos = [c[0] - 4.0, c[1], Math.max(0.5, mn[2] + 1.8)];
    cam.yaw = 0.0;
    cam.pitch = -0.05;
  }
  drawMinimap();
  dirty = true;
}

// Mouse navigation
let dragMode = 0, lastX = 0, lastY = 0;
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('mousedown', e => {
  dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1;
  lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener('mouseup', () => { dragMode = 0; });
window.addEventListener('mousemove', e => {
  if (!dragMode) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (dragMode === 1) {
    if (tour.playing && document.getElementById('tour-follow-dir').checked) {
      tour.lookYawOff -= dx * 0.0045;
      tour.lookPitchOff = Math.max(-1.2, Math.min(1.2, tour.lookPitchOff - dy * 0.0045));
    }
    cam.yaw -= dx * 0.0045;
    cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch - dy * 0.0045));
  } else if (dragMode === 2) {
    if (tour.playing) setTourPlaying(false);
    const r = rightVec();
    const s = parseFloat(document.getElementById('fly-speed').value) * 0.006;
    cam.pos[0] -= r[0] * dx * s;
    cam.pos[1] -= r[1] * dx * s;
    cam.pos[2] += dy * s;
  }
  drawMinimap();
  dirty = true;
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  if (tour.playing) setTourPlaying(false);
  const f = fwdVec();
  const step = -Math.sign(e.deltaY) * parseFloat(document.getElementById('fly-speed').value) * 0.35;
  cam.pos[0] += f[0] * step;
  cam.pos[1] += f[1] * step;
  cam.pos[2] += f[2] * step;
  drawMinimap();
  dirty = true;
}, { passive: false });

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.code === 'KeyT' && !e.repeat) {
    setTourPlaying(!tour.playing);
    return;
  }
  keys[e.code] = true;
});
window.addEventListener('keyup', e => { keys[e.code] = false; });

function getParams() {
  const [W, H] = document.getElementById('resolution').value.split('x').map(Number);
  return {
    type: 'render',
    pos: cam.pos,
    yaw: cam.yaw,
    pitch: cam.pitch,
    w: W, h: H,
    fov: parseFloat(document.getElementById('fov').value),
    scale: parseFloat(document.getElementById('gs-scale').value),
    mode: parseInt(document.getElementById('render-mode').value),
    max_depth: parseFloat(document.getElementById('max-depth').value),
    jpeg_q: parseInt(document.getElementById('jpeg-q').value),
    overlay_lidar: document.getElementById('overlay-lidar').checked,
    overlay_traj: document.getElementById('overlay-traj').checked,
    traj_cur_dist: tour.points.length >= 2 ? tour.dist : -1.0,
    traj_cur_pos: tour.curPos,
  };
}

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = 'blob';
  ws.onopen = () => { dirty = true; };
  ws.onclose = () => { setTimeout(connectWS, 1200); };
  ws.onmessage = async (ev) => {
    if (typeof ev.data === 'string') {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'meta') {
        currentMeta = msg.meta;
        setupTrajectory(currentMeta);
        updateSceneInfo(currentMeta);
        setPreset('origin');
      }
      return;
    }
    const blob = ev.data;
    const bmp = await createImageBitmap(blob);
    if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
      canvas.width = bmp.width; canvas.height = bmp.height;
    }
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    pendingFrame = false;

    const now = performance.now();
    fpsHist.push(now);
    while (fpsHist.length > 20 && now - fpsHist[0] > 1000) fpsHist.shift();
    const fps = fpsHist.length > 1 ? ((fpsHist.length - 1) * 1000 / Math.max(1, now - fpsHist[0])) : 0;
    const kb = (blob.size / 1024).toFixed(1);
    const tourBadge = tour.playing ? ` | TOUR ${tour.dist.toFixed(1)}/${tour.length.toFixed(1)}m` : '';
    hud.textContent =
      `Scene: ${currentMeta ? currentMeta.name : '-'} | ${canvas.width}x${canvas.height} | ` +
      `${fps.toFixed(1)} FPS | ${kb} KB/frame${tourBadge}\n` +
      `Pos: (${cam.pos.map(v => v.toFixed(2)).join(', ')})  Yaw: ${(cam.yaw*57.3).toFixed(1)}°  Pitch: ${(cam.pitch*57.3).toFixed(1)}°`;
  };
}

let lastTick = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  const spd = parseFloat(document.getElementById('fly-speed').value) * (keys['ShiftLeft'] || keys['ShiftRight'] ? 3.0 : 1.0);
  const f = fwdVec(), r = rightVec();
  let moved = false;
  if (keys['KeyW']) { cam.pos[0]+=f[0]*spd*dt; cam.pos[1]+=f[1]*spd*dt; cam.pos[2]+=f[2]*spd*dt; moved=true; }
  if (keys['KeyS']) { cam.pos[0]-=f[0]*spd*dt; cam.pos[1]-=f[1]*spd*dt; cam.pos[2]-=f[2]*spd*dt; moved=true; }
  if (keys['KeyD']) { cam.pos[0]+=r[0]*spd*dt; cam.pos[1]+=r[1]*spd*dt; moved=true; }
  if (keys['KeyA']) { cam.pos[0]-=r[0]*spd*dt; cam.pos[1]-=r[1]*spd*dt; moved=true; }
  if (keys['KeyE'] || keys['Space']) { cam.pos[2]+=spd*dt; moved=true; }
  if (keys['KeyQ'] || keys['ControlLeft']) { cam.pos[2]-=spd*dt; moved=true; }
  if (moved) {
    if (tour.playing) setTourPlaying(false);
    drawMinimap();
    dirty = true;
  } else if (tour.playing && tour.points.length >= 2 && tour.length > 1e-4) {
    const tSpd = parseFloat(document.getElementById('tour-speed').value);
    let nextDist = tour.dist + tSpd * dt;
    if (nextDist >= tour.length) {
      if (document.getElementById('tour-loop').checked) {
        nextDist = nextDist % tour.length;
        applyTourPose(nextDist, true, 0.0); // snap cleanly on loop wrap
      } else {
        nextDist = tour.length;
        setTourPlaying(false);
        applyTourPose(nextDist, false, dt);
      }
    } else {
      applyTourPose(nextDist, false, dt);
    }
  }

  if (dirty && !pendingFrame && ws && ws.readyState === 1 && currentMeta) {
    pendingFrame = true;
    dirty = false;
    ws.send(JSON.stringify(getParams()));
  }
  requestAnimationFrame(loop);
}

function updateSceneInfo(m) {
  const t = m.traj || {};
  const trajLine = t.count >= 2
    ? `Trajectory: <b>${t.count}</b> pts, <b>${t.length} m</b> (${t.source})<br>`
    : `Trajectory: 未找到<br>`;
  sceneInfo.innerHTML =
    `<b>${m.name}</b><br>` +
    `Gaussians: <b>${m.num_gaussians.toLocaleString()}</b> (${m.ply_mb} MB on GPU)<br>` +
    `LiDAR PCD: ${m.lidar_pts.toLocaleString()} pts<br>` +
    trajLine +
    `Span: [${m.bbox_min.map(v=>v.toFixed(1)).join(', ')}] → [${m.bbox_max.map(v=>v.toFixed(1)).join(', ')}]<br>` +
    `Load Time: ${m.load_ms} ms`;
}

// Sequence player & gallery
let seqFrames = [], seqTimer = null;
function loadGallery(name) {
  const s = scenes[name];
  if (!s) return;
  seqFrames = s.renders || [];
  const slider = document.getElementById('seq-slider');
  slider.max = Math.max(0, seqFrames.length - 1);
  slider.value = 0;
  showSeqFrame(0);

  const fillGrid = (id, folder, list) => {
    const el = document.getElementById(id);
    el.innerHTML = '';
    if (!list || !list.length) { el.innerHTML = '<div style="color:var(--muted);font-size:12px;">暂无图像</div>'; return; }
    for (const fn of list) {
      const url = `/media/${encodeURIComponent(name)}/${folder}/${encodeURIComponent(fn)}`;
      const div = document.createElement('div');
      div.className = 'vis-item';
      div.innerHTML = `<a href="${url}" target="_blank"><img loading="lazy" src="${url}" /></a><div class="vis-cap"><span>${fn}</span><span>点击新窗口放大</span></div>`;
      el.appendChild(div);
    }
  };
  fillGrid('stage2-grid', 'stage2_vis', s.stage2_vis);
  fillGrid('stage1-grid', 'stage1_vis', s.stage1_vis);
}
function showSeqFrame(idx) {
  const name = sceneSelect.value;
  const lbl = document.getElementById('seq-label');
  if (!seqFrames.length) { lbl.textContent = '0 / 0'; return; }
  idx = Math.max(0, Math.min(seqFrames.length - 1, idx));
  const fn = seqFrames[idx];
  document.getElementById('seq-gt').src = `/media/${encodeURIComponent(name)}/gt/${encodeURIComponent(fn)}`;
  document.getElementById('seq-render').src = `/media/${encodeURIComponent(name)}/render/${encodeURIComponent(fn)}`;
  lbl.textContent = `${idx + 1} / ${seqFrames.length} (${fn})`;
}
document.getElementById('seq-slider').addEventListener('input', e => showSeqFrame(parseInt(e.target.value)));
document.getElementById('seq-play').addEventListener('click', e => {
  if (seqTimer) { clearInterval(seqTimer); seqTimer = null; e.target.textContent = '▶ 播放'; return; }
  e.target.textContent = '⏸ 暂停';
  seqTimer = setInterval(() => {
    const sl = document.getElementById('seq-slider');
    const nxt = (parseInt(sl.value) + 1) % Math.max(1, seqFrames.length);
    sl.value = nxt; showSeqFrame(nxt);
  }, 150);
});

async function switchScene(name) {
  hud.textContent = `Loading ${name} onto GPU...`;
  const resp = await fetch(`/api/load?scene=${encodeURIComponent(name)}`, { method: 'POST' });
  const data = await resp.json();
  if (data.meta) {
    currentMeta = data.meta;
    setupTrajectory(currentMeta);
    updateSceneInfo(currentMeta);
    setPreset('origin');
    loadGallery(name);
  }
}

async function fetchScenes() {
  const resp = await fetch('/api/scenes');
  const data = await resp.json();
  scenes = {};
  sceneSelect.innerHTML = '';
  for (const s of data.scenes) {
    scenes[s.name] = s;
    const opt = document.createElement('option');
    opt.value = s.name;
    opt.textContent = `${s.name} (${s.ply_mb} MB)`;
    sceneSelect.appendChild(opt);
  }
  if (data.current) {
    sceneSelect.value = data.current;
    currentMeta = data.meta;
    setupTrajectory(currentMeta);
    updateSceneInfo(currentMeta);
    setPreset('origin');
    loadGallery(data.current);
  } else if (data.scenes.length) {
    sceneSelect.value = data.scenes[0].name;
    await switchScene(data.scenes[0].name);
  }
}

sceneSelect.addEventListener('change', () => switchScene(sceneSelect.value));
document.getElementById('btn-refresh-scenes').addEventListener('click', fetchScenes);
document.getElementById('preset-origin').addEventListener('click', () => setPreset('origin'));
document.getElementById('preset-bird').addEventListener('click', () => setPreset('bird'));
document.getElementById('preset-center').addEventListener('click', () => setPreset('center'));
document.getElementById('preset-snapshot').addEventListener('click', () => {
  const a = document.createElement('a');
  a.download = `${currentMeta ? currentMeta.name : 'gs3d'}_snapshot.png`;
  a.href = canvas.toDataURL('image/png');
  a.click();
});

for (const id of ['render-mode','overlay-traj','overlay-lidar','resolution','jpeg-q','fov','gs-scale','max-depth']) {
  document.getElementById(id).addEventListener('input', () => {
    document.getElementById('val-jpeg').textContent = document.getElementById('jpeg-q').value;
    document.getElementById('val-fov').textContent = document.getElementById('fov').value + '°';
    document.getElementById('val-scale').textContent = parseFloat(document.getElementById('gs-scale').value).toFixed(2);
    document.getElementById('val-depth').textContent = document.getElementById('max-depth').value + 'm';
    dirty = true;
  });
}
document.getElementById('fly-speed').addEventListener('input', e => {
  document.getElementById('val-speed').textContent = parseFloat(e.target.value).toFixed(1) + ' m/s';
});

// Trajectory tour controls
document.getElementById('btn-tour-play').addEventListener('click', () => setTourPlaying(!tour.playing));
document.getElementById('btn-tour-reset').addEventListener('click', () => {
  tour.lookYawOff = 0.0;
  tour.lookPitchOff = -0.04;
  applyTourPose(0.0, true);
});
document.getElementById('btn-tour-recenter').addEventListener('click', () => {
  tour.lookYawOff = 0.0;
  tour.lookPitchOff = -0.04;
  if (tour.points.length >= 2) applyTourPose(tour.dist, true);
});
document.getElementById('tour-progress').addEventListener('input', e => {
  if (tour.length <= 1e-4) return;
  const d = (parseInt(e.target.value) / 1000.0) * tour.length;
  applyTourPose(d);
});
document.getElementById('tour-speed').addEventListener('input', e => {
  document.getElementById('val-tour-speed').textContent = parseFloat(e.target.value).toFixed(1) + ' m/s';
});
document.getElementById('tour-height').addEventListener('input', e => {
  const v = parseFloat(e.target.value);
  document.getElementById('val-tour-height').textContent = (v >= 0 ? '+' : '') + v.toFixed(1) + ' m';
  if (tour.points.length >= 2) applyTourPose(tour.dist);
});
document.getElementById('tour-smooth').addEventListener('input', e => {
  document.getElementById('val-tour-smooth').textContent = parseFloat(e.target.value).toFixed(2);
});
document.getElementById('show-minimap').addEventListener('input', () => {
  updateMinimapVisibility();
  drawMinimap();
});
document.getElementById('btn-toggle-minimap').addEventListener('click', e => {
  const collapsed = minimapBox.classList.toggle('collapsed');
  e.target.textContent = collapsed ? '展开' : '收起';
  if (!collapsed) drawMinimap();
});
document.getElementById('btn-tour-export').addEventListener('click', async () => {
  if (!currentMeta || tour.points.length < 2) return;
  const btn = document.getElementById('btn-tour-export');
  const box = document.getElementById('tour-export-status');
  const techStyle = document.getElementById('tour-tech-style').checked;
  const [selW, selH] = document.getElementById('resolution').value.split('x').map(Number);
  const W = techStyle ? 1280 : selW;
  const H = techStyle ? 720 : selH;
  btn.disabled = true;
  btn.textContent = '⏳ 正在 GPU 渲染导出...';
  box.textContent = '预计耗时 15~50 秒，导出期间实时画面会短暂暂停...';
  try {
    const resp = await fetch('/api/export_video', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        width: W,
        height: H,
        fps: 30,
        fov: techStyle ? Math.max(70.0, parseFloat(document.getElementById('fov').value)) : parseFloat(document.getElementById('fov').value),
        speed: parseFloat(document.getElementById('tour-speed').value),
        max_sec: 45.0,
        height_offset: parseFloat(document.getElementById('tour-height').value),
        smooth: parseFloat(document.getElementById('tour-smooth').value),
        overlay_traj: document.getElementById('overlay-traj').checked,
        show_minimap: document.getElementById('show-minimap').checked,
        overlay_lidar: document.getElementById('overlay-lidar').checked,
        mode: parseInt(document.getElementById('render-mode').value),
        max_depth: parseFloat(document.getElementById('max-depth').value),
        scale: parseFloat(document.getElementById('gs-scale').value),
        tech_style: techStyle,
        scan_sweep: techStyle,
      }),
    });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      box.textContent = `导出失败: ${data.error || resp.statusText}`;
    } else {
      if (scenes[currentMeta.name]) {
        scenes[currentMeta.name].has_tour_video = true;
        scenes[currentMeta.name].tour_video_mb = data.size_mb;
      }
      const url = `${data.url}?t=${Date.now()}`;
      box.innerHTML = `已保存 (${data.duration_sec}s, ${data.size_mb} MB, 用时 ${data.elapsed_sec}s)：<a href="${url}" target="_blank" style="color:#93c5fd;">预览</a> · <a href="${url}" download="${currentMeta.name}_tour.mp4" style="color:#46f5c3;">下载 MP4</a>`;
    }
  } catch (err) {
    box.textContent = `导出异常: ${err}`;
  } finally {
    btn.disabled = false;
    btn.textContent = '🎬 导出漫游视频 (MP4)';
    dirty = true;
  }
});

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    document.getElementById('tab-live').classList.toggle('active', tab === 'live');
    document.getElementById('tab-gallery').classList.toggle('active', tab === 'gallery');
    if (tab === 'live') dirty = true;
  });
});

connectWS();
fetchScenes();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def create_app(data_dir: Path, lib_path: Path, initial_scene: str = None) -> web.Application:
    engine = GS3DRenderEngine(lib_path)
    scenes = discover_scenes(data_dir)
    if scenes:
        pick = initial_scene if (initial_scene in scenes) else next(iter(scenes))
        s = scenes[pick]
        engine.load_scene(pick, s["ply_path"], s["pcd_path"], s["scene_dir"])

    render_lock = asyncio.Lock()

    async def handle_index(request):
        return web.Response(text=HTML_PAGE, content_type="text/html")

    async def handle_scenes(request):
        nonlocal scenes
        scenes = discover_scenes(data_dir)
        out = [
            {
                "name": s["name"],
                "ply_mb": s["ply_mb"],
                "stage2_vis": s["stage2_vis"],
                "stage1_vis": s["stage1_vis"],
                "renders": s["renders"],
                "has_tour_video": s["has_tour_video"],
                "tour_video_mb": s["tour_video_mb"],
            }
            for s in scenes.values()
        ]
        return web.json_response({"scenes": out, "current": engine.current_scene, "meta": engine.scene_meta})

    async def handle_load(request):
        nonlocal scenes
        scenes = discover_scenes(data_dir)
        name = request.query.get("scene", "")
        if name not in scenes:
            return web.json_response({"error": f"scene '{name}' not found"}, status=404)
        async with render_lock:
            s = scenes[name]
            meta = await asyncio.to_thread(engine.load_scene, name, s["ply_path"], s["pcd_path"], s["scene_dir"])
        return web.json_response({"meta": meta})

    async def handle_tour_video(request):
        scene = request.match_info["scene"]
        if "/" in scene or "\\" in scene or ".." in scene:
            return web.Response(status=403)
        path = data_dir / scene / "gs3d" / "tour.mp4"
        if not path.exists():
            return web.Response(status=404)
        return web.FileResponse(path)

    async def handle_export_video(request):
        if not engine.current_scene:
            return web.json_response({"error": "No scene loaded"}, status=400)
        try:
            body = await request.json()
        except Exception:
            body = {}
        scene = engine.current_scene
        out_path = data_dir / scene / "gs3d" / "tour.mp4"
        try:
            async with render_lock:
                res = await asyncio.to_thread(
                    export_tour_video,
                    engine,
                    out_path,
                    width=int(body.get("width", 1280)),
                    height=int(body.get("height", 720)),
                    fps=int(body.get("fps", 30)),
                    fov=float(body.get("fov", 70.0)),
                    speed=float(body.get("speed", 6.0)),
                    max_sec=float(body.get("max_sec", 45.0)),
                    height_offset=float(body.get("height_offset", 0.5)),
                    smooth=float(body.get("smooth", 0.60)),
                    overlay_traj=bool(body.get("overlay_traj", True)),
                    show_minimap=bool(body.get("show_minimap", True)),
                    overlay_lidar=bool(body.get("overlay_lidar", False)),
                    mode=int(body.get("mode", 0)),
                    max_depth=float(body.get("max_depth", 35.0)),
                    scale=float(body.get("scale", 1.0)),
                    tech_style=bool(body.get("tech_style", True)),
                    scan_sweep=bool(body.get("scan_sweep", True)),
                )
            res["url"] = f"/media/{scene}/tour.mp4"
            return web.json_response(res)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def handle_media(request):
        scene = request.match_info["scene"]
        folder = request.match_info["folder"]
        filename = request.match_info["filename"]
        if folder not in ("stage1_vis", "stage2_vis", "render", "gt", "render_depth"):
            return web.Response(status=403)
        if "/" in filename or "\\" in filename or ".." in filename or "/" in scene or ".." in scene:
            return web.Response(status=403)
        path = data_dir / scene / "gs3d" / folder / filename
        if not path.exists():
            return web.Response(status=404)
        return web.FileResponse(path)

    async def handle_ws(request):
        ws = web.WebSocketResponse(max_msg_size=1024 * 1024)
        await ws.prepare(request)
        if engine.scene_meta:
            await ws.send_json({"type": "meta", "meta": engine.scene_meta})

        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                req = json.loads(msg.data)
                if req.get("type") != "render":
                    continue
                pos = np.asarray(req.get("pos", [0, 0, 0.5]), dtype=np.float32)
                yaw = float(req.get("yaw", 0.0))
                pitch = float(req.get("pitch", 0.0))
                W = max(160, min(1920, int(req.get("w", 960))))
                H = max(120, min(1440, int(req.get("h", 720))))
                fov = float(req.get("fov", 60.0))
                scale = float(req.get("scale", 1.0))
                mode = int(req.get("mode", 0))
                max_depth = float(req.get("max_depth", 35.0))
                jpeg_q = max(30, min(98, int(req.get("jpeg_q", 82))))
                overlay_lidar = bool(req.get("overlay_lidar", False))
                overlay_traj = bool(req.get("overlay_traj", False))
                traj_cur_dist = float(req.get("traj_cur_dist", -1.0))
                raw_cur_pos = req.get("traj_cur_pos", None)
                traj_cur_pos = np.asarray(raw_cur_pos, dtype=np.float32) if raw_cur_pos is not None else None

                R_wc = yaw_pitch_to_Rwc(yaw, pitch)

                def _render_jpeg():
                    bgr, _ = engine.render_bgr(
                        R_wc, pos, W, H, fov_deg=fov, scaling_mod=scale,
                        mode=mode, max_depth=max_depth,
                        overlay_lidar=overlay_lidar,
                        overlay_traj=overlay_traj,
                        traj_cur_dist=traj_cur_dist,
                        traj_cur_pos=traj_cur_pos,
                    )
                    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                    return buf.tobytes() if ok else b""

                async with render_lock:
                    jpg_bytes = await asyncio.to_thread(_render_jpeg)
                if jpg_bytes:
                    await ws.send_bytes(jpg_bytes)
            except Exception as e:
                print(f"[Viewer] WS render error: {e}")
        return ws

    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/scenes", handle_scenes)
    app.router.add_post("/api/load", handle_load)
    app.router.add_post("/api/export_video", handle_export_video)
    app.router.add_get("/media/{scene}/tour.mp4", handle_tour_video)
    app.router.add_get("/media/{scene}/{folder}/{filename}", handle_media)
    app.router.add_get("/ws", handle_ws)
    return app


def main():
    parser = argparse.ArgumentParser(description="Remote GPU-Rendered 3DGS Interactive Web Viewer")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8088, help="Bind port (default: 8088)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory containing <scene>/gs3d/point_cloud.ply")
    parser.add_argument("--lib", type=Path, default=DEFAULT_LIB_PATH, help="Path to liblightning.gs3d.so")
    parser.add_argument("--scene", default=None, help="Initial scene name to load")
    parser.add_argument("--export-video", type=Path, default=None, help="Export smoothed trajectory tour MP4 and exit")
    parser.add_argument("--video-width", type=int, default=1280, help="Tour video width (default: 1280)")
    parser.add_argument("--video-height", type=int, default=720, help="Tour video height (default: 720)")
    parser.add_argument("--video-fps", type=int, default=30, help="Tour video FPS (default: 30)")
    parser.add_argument("--video-fov", type=float, default=70.0, help="Tour video FOV in deg (default: 70.0)")
    parser.add_argument("--video-speed", type=float, default=6.0, help="Tour speed in m/s (default: 6.0)")
    parser.add_argument("--video-max-sec", type=float, default=45.0, help="Max video duration in sec (default: 45.0)")
    parser.add_argument("--video-height-offset", type=float, default=0.5, help="Camera Z offset above trajectory in m (default: 0.5)")
    parser.add_argument("--video-smooth", type=float, default=0.60, help="Gimbal damping smooth level 0..0.95 (default: 0.60)")
    parser.add_argument("--no-traj", action="store_true", help="Disable 3D trajectory line overlay in exported video")
    parser.add_argument("--no-minimap", action="store_true", help="Disable 2D BEV minimap overlay in exported video")
    parser.add_argument("--clean-style", action="store_true", help="Use minimal engineering HUD instead of sci-fi showcase style")
    parser.add_argument("--no-scan-sweep", action="store_true", help="Disable neural depth laser scan sweep effect")
    args = parser.parse_args()

    if args.export_video is not None:
        scenes = discover_scenes(args.data_dir)
        if not scenes:
            raise SystemExit(f"[Viewer] No 3DGS scenes found under {args.data_dir}")
        pick = args.scene if (args.scene in scenes) else next(iter(scenes))
        s = scenes[pick]
        engine = GS3DRenderEngine(args.lib)
        engine.load_scene(pick, s["ply_path"], s["pcd_path"], s["scene_dir"])
        export_tour_video(
            engine,
            args.export_video,
            width=args.video_width,
            height=args.video_height,
            fps=args.video_fps,
            fov=args.video_fov,
            speed=args.video_speed,
            max_sec=args.video_max_sec,
            height_offset=args.video_height_offset,
            smooth=args.video_smooth,
            overlay_traj=not args.no_traj,
            show_minimap=not args.no_minimap,
            tech_style=not args.clean_style,
            scan_sweep=not args.no_scan_sweep,
        )
        return

    print(f"[Viewer] Starting on http://{args.host}:{args.port} (data={args.data_dir})")
    app = create_app(args.data_dir, args.lib, args.scene)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
