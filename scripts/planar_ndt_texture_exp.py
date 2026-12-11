#!/usr/bin/env python3
"""
Planar NDT Super-Plane Merging + Differentiable 2D Texture Atlas + Hybrid 3DGS Verification
on Retail_Street (reusing existing data/retail_street_uncapped/ mapping results).

Key components:
  1. Coarse-to-fine direct photometric SE(3) pose recovery on the 268 training frames
     (matching existing point_cloud.ply renders to saved baseline renders, then timestamp-interpolating
     residual deltas onto the 1,072 novel frames — zero test-GT leakage, zero 3DGS re-mapping).
  2. 0.5m Planar NDT construction from existing global.pcd + BFS coplanar Super-Plane merging.
  3. Single-canvas 2D bin-packed Differentiable Planar Texture Atlas (coarse+fine albedo + degree-1 SH)
     with zero-sync batched GPU ray-plane intersection (<1 ms/frame).
  4. Quantitative & visual comparison on Exp-1 (Ground-only) and Exp-2 (Ground + Flat Walls)
     against existing 158w pure 3DGS baseline: PSNR/SSIM/LPIPS, Gaussian culling %, storage size, GPU FPS.
"""

import argparse
import ctypes
import json
import math
import struct
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = REPO_ROOT / "install" / "lightning" / "lib" / "liblightning.gs3d.so"
LPIPS_PATH = REPO_ROOT / "src" / "core" / "gs3d" / "lpips" / "lpips_alex.pt"


# -----------------------------------------------------------------------------
# 1. C-ABI Wrapper for liblightning.gs3d.so
# -----------------------------------------------------------------------------
class GS3DLib:
    def __init__(self, lib_path: Path = LIB_PATH):
        for dep in ("libyaml-cpp.so", "libyaml-cpp.so.0.7"):
            try:
                ctypes.CDLL(dep, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.gs3d_viewer_create.restype = ctypes.c_void_p
        self.lib.gs3d_viewer_destroy.argtypes = [ctypes.c_void_p]
        self.lib.gs3d_viewer_load_ply.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.gs3d_viewer_load_ply.restype = ctypes.c_int

        self.lib.gs3d_viewer_get_xyz.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.gs3d_viewer_get_xyz.restype = ctypes.c_int

        self.lib.gs3d_viewer_apply_keep_mask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.gs3d_viewer_apply_keep_mask.restype = ctypes.c_int

        self.lib.gs3d_viewer_render_rgb_depth_T.argtypes = [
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
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.gs3d_viewer_render_rgb_depth_T.restype = ctypes.c_int

        self.lib.gs3d_lzf_decompress.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
        ]
        self.lib.gs3d_lzf_decompress.restype = ctypes.c_int64

        self.handle = self.lib.gs3d_viewer_create()
        self.full_num_pts = 0

    def close(self):
        if self.handle:
            self.lib.gs3d_viewer_destroy(self.handle)
            self.handle = None

    def load_ply(self, ply_path: Path) -> int:
        bmin = (ctypes.c_float * 3)()
        bmax = (ctypes.c_float * 3)()
        cent = (ctypes.c_float * 3)()
        npts = ctypes.c_int(0)
        rc = self.lib.gs3d_viewer_load_ply(
            self.handle, str(ply_path).encode("utf-8"), bmin, bmax, cent, ctypes.byref(npts)
        )
        if rc != 0:
            raise RuntimeError(f"gs3d_viewer_load_ply failed with code {rc}")
        self.full_num_pts = npts.value
        return self.full_num_pts

    def get_xyz(self) -> np.ndarray:
        arr = np.empty((self.full_num_pts, 3), dtype=np.float32)
        rc = self.lib.gs3d_viewer_get_xyz(
            self.handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        if rc != 0:
            raise RuntimeError(f"gs3d_viewer_get_xyz failed with code {rc}")
        return arr

    def apply_keep_mask(self, keep_mask: np.ndarray | None) -> int:
        kept = ctypes.c_int(0)
        if keep_mask is None:
            rc = self.lib.gs3d_viewer_apply_keep_mask(self.handle, None, 0, ctypes.byref(kept))
        else:
            m = np.ascontiguousarray(keep_mask, dtype=np.uint8)
            rc = self.lib.gs3d_viewer_apply_keep_mask(
                self.handle,
                m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                len(m),
                ctypes.byref(kept),
            )
        if rc != 0:
            raise RuntimeError(f"gs3d_viewer_apply_keep_mask failed with code {rc}")
        return kept.value

    def render(self, R_wc: np.ndarray, t_wc: np.ndarray, W: int, H: int,
               fx: float, fy: float, cx: float, cy: float, scaling_mod: float = 1.0):
        R_arr = np.ascontiguousarray(R_wc, dtype=np.float32).reshape(9)
        t_arr = np.ascontiguousarray(t_wc, dtype=np.float32).reshape(3)
        rgb = np.empty((3, H, W), dtype=np.float32)
        depth = np.empty((H, W), dtype=np.float32)
        T = np.empty((H, W), dtype=np.float32)
        gpu_ms = ctypes.c_float(0.0)
        rc = self.lib.gs3d_viewer_render_rgb_depth_T(
            self.handle,
            R_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W, H, float(fx), float(fy), float(cx), float(cy), float(scaling_mod),
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            T.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(gpu_ms),
        )
        if rc != 0:
            raise RuntimeError(f"gs3d_viewer_render_rgb_depth_T failed with code {rc}")
        return rgb, depth, T, gpu_ms.value

    def load_pcd_xyz(self, pcd_path: Path) -> np.ndarray:
        with open(pcd_path, "rb") as f:
            header = {}
            while True:
                line = f.readline()
                if not line:
                    raise RuntimeError("Unexpected EOF in PCD header")
                s = line.decode("ascii", errors="ignore").strip()
                if s.startswith("#") or not s:
                    continue
                parts = s.split()
                header[parts[0].upper()] = parts[1:]
                if parts[0].upper() == "DATA":
                    break
            data_type = header["DATA"][0].lower()
            fields = header["FIELDS"]
            sizes = [int(x) for x in header["SIZE"]]
            types = header["TYPE"]
            counts = [int(x) for x in header.get("COUNT", ["1"] * len(fields))]
            n_pts = int(header["POINTS"][0])
            raw = f.read()

        if data_type == "binary_compressed":
            comp_size, uncomp_size = struct.unpack("<II", raw[:8])
            comp_buf = np.frombuffer(raw[8:8 + comp_size], dtype=np.uint8)
            out_buf = np.empty(uncomp_size, dtype=np.uint8)
            dec = self.lib.gs3d_lzf_decompress(
                comp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                comp_size,
                out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                uncomp_size,
            )
            if dec != uncomp_size:
                raise RuntimeError(f"LZF decompress mismatch: {dec} vs {uncomp_size}")
            offset = 0
            cols = {}
            for fld, sz, tp, cnt in zip(fields, sizes, types, counts):
                nbytes = n_pts * sz * cnt
                if fld in ("x", "y", "z"):
                    dt = np.float32 if sz == 4 else np.float64
                    cols[fld] = np.frombuffer(out_buf[offset:offset + nbytes], dtype=dt).astype(np.float32)
                offset += nbytes
            xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
            return xyz[np.isfinite(xyz).all(axis=1)]
        elif data_type == "binary":
            stride = sum(sz * cnt for sz, cnt in zip(sizes, counts))
            buf = np.frombuffer(raw[:n_pts * stride], dtype=np.uint8).reshape(n_pts, stride)
            offset = 0
            cols = {}
            for fld, sz, cnt in zip(fields, sizes, counts):
                if fld in ("x", "y", "z"):
                    cols[fld] = buf[:, offset:offset + sz].copy().view(np.float32).reshape(-1)
                offset += sz * cnt
            xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
            return xyz[np.isfinite(xyz).all(axis=1)]
        else:
            raise NotImplementedError(f"Unsupported PCD DATA type: {data_type}")


# -----------------------------------------------------------------------------
# 2. Coarse-to-Fine Direct Photometric SE(3) Pose Alignment (Train-only + Interp)
# -----------------------------------------------------------------------------
def rodrigues_matrix(omega: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(omega))
    if ang < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = omega / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    cos_a = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    ang = math.acos(cos_a)
    if ang < 1e-9:
        return np.zeros(3, dtype=np.float64)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    return w * (ang / (2.0 * math.sin(ang)))


def recover_refined_poses(
    gs_lib: GS3DLib,
    cams_raw: list,
    base_render_dir: Path,
    cache_path: Path,
) -> list:
    """
    Recover exact refined camera poses of existing point_cloud.ply on the 268 training views
    by direct coarse-to-fine Gauss-Newton photometric alignment against saved baseline renders,
    then linearly interpolate residual 6-DoF deltas by timestamp onto the 1,072 novel views
    (exact same protocol as gaussian.cpp, strictly zero test-GT usage).
    """
    if cache_path.exists():
        print(f"[PoseAlign] Loading cached aligned poses from {cache_path}")
        cams = json.load(open(cache_path))
        for c in cams:
            c["R_wc"] = np.array(c["R_wc"], dtype=np.float32).reshape(3, 3)
            c["t_wc"] = np.array(c["t_wc"], dtype=np.float32).reshape(3)
        return cams

    print("[PoseAlign] Recovering exact refined poses of existing 3DGS PLY on 268 train views (zero test-GT)...")
    t_start = time.time()
    gs_lib.apply_keep_mask(None)

    H, W = cams_raw[0]["height"], cams_raw[0]["width"]
    fx, fy, cx, cy = cams_raw[0]["fx"], cams_raw[0]["fy"], cams_raw[0]["cx"], cams_raw[0]["cy"]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5, np.arange(W, dtype=np.float32) + 0.5, indexing="ij")
    xn = (xs - cx) / fx
    yn = (ys - cy) / fy

    def align_one(R0, t0, tgt_rgb_chw):
        R = R0.astype(np.float64).copy()
        t = t0.astype(np.float64).copy()
        tgt_g_full = 0.299 * tgt_rgb_chw[0] + 0.587 * tgt_rgb_chw[1] + 0.114 * tgt_rgb_chw[2]

        # 3-stage coarse-to-fine pyramid: sigma=4.5 (5 iters) -> sigma=1.5 (5 iters) -> raw (5 iters)
        stages = [(4.5, 5, 3, 50.0), (1.5, 5, 2, 20.0), (0.0, 5, 2, 10.0)]
        for sigma, n_it, stride, damp in stages:
            tgt_s = cv2.GaussianBlur(tgt_g_full, (0, 0), sigma) if sigma > 0 else tgt_g_full
            for _ in range(n_it):
                rgb, dep, T, _ = gs_lib.render(R.astype(np.float32), t.astype(np.float32), W, H, fx, fy, cx, cy)
                cur_g = 0.299 * np.clip(rgb[0], 0, 1) + 0.587 * np.clip(rgb[1], 0, 1) + 0.114 * np.clip(rgb[2], 0, 1)
                cur_s = cv2.GaussianBlur(cur_g, (0, 0), sigma) if sigma > 0 else cur_g

                gx = cv2.Sobel(cur_s, cv2.CV_32F, 1, 0, ksize=3) * 0.125
                gy = cv2.Sobel(cur_s, cv2.CV_32F, 0, 1, ksize=3) * 0.125
                res = tgt_s - cur_s

                valid = np.zeros((H, W), dtype=bool)
                valid[::stride, ::stride] = True
                valid &= (dep > 0.5) & (dep < 45.0) & (T < 0.25) & (gx * gx + gy * gy > 5e-5)
                if valid.sum() < 200:
                    break
                Z = dep[valid]
                invZ = 1.0 / Z
                gx_m = gx[valid] * fx
                gy_m = gy[valid] * fy
                r_m = res[valid]
                x_m, y_m = xn[valid], yn[valid]

                J = np.empty((len(Z), 6), dtype=np.float64)
                J[:, 0] = gx_m * (-x_m * y_m) + gy_m * (-(1.0 + y_m * y_m))
                J[:, 1] = gx_m * (1.0 + x_m * x_m) + gy_m * (x_m * y_m)
                J[:, 2] = gx_m * (-y_m) + gy_m * (x_m)
                J[:, 3] = gx_m * invZ
                J[:, 4] = gy_m * invZ
                J[:, 5] = -(gx_m * x_m + gy_m * y_m) * invZ

                abs_r = np.abs(r_m)
                w = np.where(abs_r < 0.04, 1.0, 0.04 / np.maximum(abs_r, 1e-6))
                Jw = J * w[:, None]
                H_mat = Jw.T @ J + np.diag([damp * 10, damp * 10, damp * 10, damp, damp, damp])
                b_vec = Jw.T @ r_m
                step = -np.linalg.solve(H_mat, b_vec)
                # Clamp single step for stability
                step[:3] = np.clip(step[:3], -0.02, 0.02)
                step[3:] = np.clip(step[3:], -0.08, 0.08)
                dR = rodrigues_matrix(step[:3])
                dt = step[3:]
                R = R @ dR.T
                t = t - R @ dt
                if np.linalg.norm(step[:3]) < 1e-5 and np.linalg.norm(step[3:]) < 1e-4:
                    break
        return R, t

    # Recover train deltas in camera frame: R_new = R_raw @ dR^T, t_new = t_raw - R_new @ dt
    train_indices = [i for i, c in enumerate(cams_raw) if c["is_train"]]
    train_ts = []
    train_deltas = []  # [omega(3), dt(3)]
    psnr_ren_list = []

    for ti, idx in enumerate(train_indices):
        c = cams_raw[idx]
        R0 = np.array(c["R_wc"], dtype=np.float64).reshape(3, 3)
        t0 = np.array(c["t_wc"], dtype=np.float64).reshape(3)
        ren_bgr = cv2.imread(str(base_render_dir / c["image_name"]))
        ren_rgb = cv2.cvtColor(ren_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        R_opt, t_opt = align_one(R0, t0, ren_rgb.transpose(2, 0, 1))

        # Extract delta: R_opt = R0 @ dR^T => dR = R_opt^T @ R0; t_opt = t0 - R_opt @ dt => dt = R_opt^T @ (t0 - t_opt)
        dR = R_opt.T @ R0
        omega = so3_log(dR)
        dt = R_opt.T @ (t0 - t_opt)
        train_ts.append(float(c["timestamp"]))
        train_deltas.append(np.concatenate([omega, dt]))

        # Verify alignment
        rgb, _, _, _ = gs_lib.render(R_opt.astype(np.float32), t_opt.astype(np.float32), W, H, fx, fy, cx, cy)
        mse = float(np.mean((np.clip(rgb, 0, 1) - ren_rgb.transpose(2, 0, 1)) ** 2))
        psnr_ren_list.append(-10.0 * math.log10(max(mse, 1e-10)))
        if (ti + 1) % 50 == 0 or ti == len(train_indices) - 1:
            print(f"  aligned {ti+1:3d}/{len(train_indices)} train frames | mean PSNR vs saved render = {np.mean(psnr_ren_list):.2f} dB")

    train_ts = np.array(train_ts, dtype=np.float64)
    train_deltas = np.stack(train_deltas, axis=0)  # [N_train, 6]

    # Apply exact recovered delta to train frames & timestamp-interpolated delta to novel test frames
    cams_aligned = []
    train_map = {idx: k for k, idx in enumerate(train_indices)}
    for i, c in enumerate(cams_raw):
        R0 = np.array(c["R_wc"], dtype=np.float64).reshape(3, 3)
        t0 = np.array(c["t_wc"], dtype=np.float64).reshape(3)
        if i in train_map:
            delta = train_deltas[train_map[i]]
        else:
            ts = float(c["timestamp"])
            pos = int(np.searchsorted(train_ts, ts))
            if pos <= 0:
                delta = train_deltas[0]
            elif pos >= len(train_ts):
                delta = train_deltas[-1]
            else:
                denom = train_ts[pos] - train_ts[pos - 1]
                alpha = np.clip((ts - train_ts[pos - 1]) / denom, 0.0, 1.0) if denom > 1e-6 else 0.0
                delta = (1.0 - alpha) * train_deltas[pos - 1] + alpha * train_deltas[pos]
        dR = rodrigues_matrix(delta[:3])
        dt = delta[3:]
        R_new = R0 @ dR.T
        t_new = t0 - R_new @ dt
        c2 = dict(c)
        c2["R_wc"] = R_new.reshape(-1).tolist()
        c2["t_wc"] = t_new.tolist()
        cams_aligned.append(c2)

    with open(cache_path, "w") as f:
        json.dump(cams_aligned, f)
    print(f"[PoseAlign] Done in {time.time()-t_start:.1f}s, mean train align={np.mean(psnr_ren_list):.2f} dB, saved to {cache_path}")

    for c in cams_aligned:
        c["R_wc"] = np.array(c["R_wc"], dtype=np.float32).reshape(3, 3)
        c["t_wc"] = np.array(c["t_wc"], dtype=np.float32).reshape(3)
    return cams_aligned


# -----------------------------------------------------------------------------
# 3. 0.5m NDT Anchor Construction + Coplanar Super-Plane Merging
# -----------------------------------------------------------------------------
def build_planar_ndt_and_merge(
    pts: np.ndarray,
    voxel_size: float = 0.5,
    min_pts_planar: int = 8,
    planar_ratio_th: float = 0.35,
    planar_thickness_ratio: float = 0.30,
    planar_max_sigma3: float = 0.05,
    merge_angle_deg: float = 6.0,
    merge_dist_m: float = 0.05,
    min_superplane_voxels: int = 12,
    max_superplane_rms: float = 0.045,
    texel_size: float = 0.012,
    max_tex_dim: int = 2048,
):
    t0 = time.time()
    keys = np.floor(pts / voxel_size).astype(np.int64)
    kmin = keys.min(axis=0)
    kshift = keys - kmin
    kmax = kshift.max(axis=0) + 1
    code = (kshift[:, 0] * kmax[1] + kshift[:, 1]) * kmax[2] + kshift[:, 2]

    order = np.argsort(code)
    code_s = code[order]
    pts_s = pts[order]
    keys_s = keys[order]

    change = np.empty(len(code_s), dtype=bool)
    change[0] = True
    change[1:] = code_s[1:] != code_s[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(code_s))
    counts = ends - starts

    cand = np.flatnonzero(counts >= min_pts_planar)
    pts64 = pts_s.astype(np.float64)
    csum = np.zeros((len(pts64) + 1, 3), dtype=np.float64)
    csum[1:] = np.cumsum(pts64, axis=0)
    outer = np.stack([
        pts64[:, 0] * pts64[:, 0], pts64[:, 0] * pts64[:, 1], pts64[:, 0] * pts64[:, 2],
        pts64[:, 1] * pts64[:, 1], pts64[:, 1] * pts64[:, 2], pts64[:, 2] * pts64[:, 2],
    ], axis=1)
    csum2 = np.zeros((len(pts64) + 1, 6), dtype=np.float64)
    csum2[1:] = np.cumsum(outer, axis=0)

    s_idx = starts[cand]
    e_idx = ends[cand]
    n_c = counts[cand].astype(np.float64)
    mu = (csum[e_idx] - csum[s_idx]) / n_c[:, None]
    m2 = (csum2[e_idx] - csum2[s_idx]) / n_c[:, None]

    cov = np.empty((len(cand), 3, 3), dtype=np.float64)
    cov[:, 0, 0] = m2[:, 0] - mu[:, 0] * mu[:, 0]
    cov[:, 0, 1] = cov[:, 1, 0] = m2[:, 1] - mu[:, 0] * mu[:, 1]
    cov[:, 0, 2] = cov[:, 2, 0] = m2[:, 2] - mu[:, 0] * mu[:, 2]
    cov[:, 1, 1] = m2[:, 3] - mu[:, 1] * mu[:, 1]
    cov[:, 1, 2] = cov[:, 2, 1] = m2[:, 4] - mu[:, 1] * mu[:, 2]
    cov[:, 2, 2] = m2[:, 5] - mu[:, 2] * mu[:, 2]

    evals, evecs = np.linalg.eigh(cov)
    s3 = np.sqrt(np.maximum(evals[:, 0], 1e-12))
    s2 = np.sqrt(np.maximum(evals[:, 1], 1e-12))
    s1 = np.sqrt(np.maximum(evals[:, 2], 1e-12))
    P_ratio = (s2 - s3) / np.maximum(s1, 1e-6)
    thick_ratio = s3 / np.maximum(s2, 1e-6)

    is_planar = (P_ratio >= planar_ratio_th) & (thick_ratio <= planar_thickness_ratio) & (s3 <= planar_max_sigma3)
    planar_local = np.flatnonzero(is_planar)
    print(f"[NDT] Total 0.5m voxels={len(starts)}, Planar={len(planar_local)} (built in {time.time()-t0:.2f}s)")

    p_keys = keys_s[s_idx[planar_local]]
    p_mu = mu[planar_local]
    p_n = evecs[planar_local, :, 0]
    flip = (p_n[:, 2] < -0.1) | ((np.abs(p_n[:, 2]) <= 0.1) & (p_n[:, 0] < 0))
    p_n[flip] *= -1.0

    key_to_pid = {(int(p_keys[i, 0]), int(p_keys[i, 1]), int(p_keys[i, 2])): i for i in range(len(planar_local))}
    cos_th = math.cos(math.radians(merge_angle_deg))
    cos_seed_th = math.cos(math.radians(merge_angle_deg * 1.5))
    visited = np.zeros(len(planar_local), dtype=bool)
    seed_order = np.argsort(-counts[cand[planar_local]])
    neighbors_26 = [
        (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    superplanes = []
    for seed in seed_order:
        if visited[seed]:
            continue
        seed = int(seed)
        visited[seed] = True
        q = deque([seed])
        members = [seed]
        seed_n, seed_mu = p_n[seed], p_mu[seed]
        while q:
            u = q.popleft()
            kx, ky, kz = int(p_keys[u, 0]), int(p_keys[u, 1]), int(p_keys[u, 2])
            nu, mu_u = p_n[u], p_mu[u]
            for dx, dy, dz in neighbors_26:
                v = key_to_pid.get((kx + dx, ky + dy, kz + dz))
                if v is None or visited[v]:
                    continue
                nv = p_n[v]
                if abs(float(np.dot(nu, nv))) < cos_th or abs(float(np.dot(seed_n, nv))) < cos_seed_th:
                    continue
                diff = p_mu[v] - mu_u
                if abs(float(np.dot(nu, diff))) > merge_dist_m or abs(float(np.dot(nv, diff))) > merge_dist_m:
                    continue
                if abs(float(np.dot(seed_n, p_mu[v] - seed_mu))) > merge_dist_m * 1.8:
                    continue
                visited[v] = True
                q.append(v)
                members.append(v)

        if len(members) < min_superplane_voxels:
            continue

        mpts = np.concatenate([pts_s[starts[cand[planar_local[pid]]]:ends[cand[planar_local[pid]]]] for pid in members], axis=0)
        g_mu = mpts.mean(axis=0).astype(np.float64)
        rel = mpts.astype(np.float64) - g_mu[None, :]
        gevals, gevecs = np.linalg.eigh((rel.T @ rel) / max(1, len(mpts)))
        g_n, g_t1 = gevecs[:, 0], gevecs[:, 2]
        if g_n[2] < -0.1:
            g_n = -g_n
        g_t2 = np.cross(g_n, g_t1)
        g_t2 /= np.linalg.norm(g_t2)

        rms = float(np.sqrt(np.mean((rel @ g_n) ** 2)))
        if rms > max_superplane_rms:
            continue

        u_vals = rel @ g_t1
        v_vals = rel @ g_t2
        pad = 0.15
        u_min, u_max = float(u_vals.min()) - pad, float(u_vals.max()) + pad
        v_min, v_max = float(v_vals.min()) - pad, float(v_vals.max()) + pad
        span_u, span_v = u_max - u_min, v_max - v_min

        eff_texel = max(texel_size, span_u / max_tex_dim, span_v / max_tex_dim)
        W_tex = max(16, int(math.ceil(span_u / eff_texel)))
        H_tex = max(16, int(math.ceil(span_v / eff_texel)))
        # Round up to multiple of 16 for clean coarse/SH pyramid alignment
        W_tex = ((W_tex + 15) // 16) * 16
        H_tex = ((H_tex + 15) // 16) * 16
        u_max = u_min + W_tex * eff_texel
        v_max = v_min + H_tex * eff_texel

        occ = np.zeros((H_tex, W_tex), dtype=np.uint8)
        iu = np.clip(((u_vals - u_min) / eff_texel).astype(np.int32), 0, W_tex - 1)
        iv = np.clip(((v_vals - v_min) / eff_texel).astype(np.int32), 0, H_tex - 1)
        occ[iv, iu] = 255
        r_dil = max(2, int(round(0.11 / eff_texel)))
        r_cls = max(3, int(round(0.22 / eff_texel)))
        occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1)))
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cls + 1, 2 * r_cls + 1)))
        occ_bool = occ > 0
        area_m2 = float(occ_bool.sum()) * (eff_texel ** 2)

        is_ground = (abs(g_n[2]) > 0.85) and (g_mu[2] < 0.5)
        kind = "ground" if is_ground else ("wall" if abs(g_n[2]) < 0.35 else "other")

        superplanes.append({
            "id": len(superplanes),
            "kind": kind,
            "num_voxels": len(members),
            "num_pts": len(mpts),
            "rms_m": rms,
            "area_m2": area_m2,
            "mu": g_mu.astype(np.float32),
            "t1": g_t1.astype(np.float32),
            "t2": g_t2.astype(np.float32),
            "n": g_n.astype(np.float32),
            "u_min": u_min, "u_max": u_max,
            "v_min": v_min, "v_max": v_max,
            "texel_size": eff_texel,
            "W_tex": W_tex, "H_tex": H_tex,
            "occ_mask": occ_bool,
        })

    superplanes.sort(key=lambda sp: -sp["area_m2"])
    for idx, sp in enumerate(superplanes):
        sp["id"] = idx
    return superplanes


# -----------------------------------------------------------------------------
# 4. Zero-Sync Single-Canvas 2D Bin-Packed Differentiable Texture Atlas
# -----------------------------------------------------------------------------
def shelf_pack_planes(superplanes: list, pad: int = 16):
    """Pack all M super-plane rectangles into ONE 2D texture atlas canvas (multiples of 16)."""
    order = sorted(range(len(superplanes)), key=lambda i: -superplanes[i]["H_tex"])
    max_w = max(max(p["W_tex"] + 2 * pad for p in superplanes), 2048)
    # Estimate target width for roughly square canvas
    total_area = sum((p["W_tex"] + 2 * pad) * (p["H_tex"] + 2 * pad) for p in superplanes)
    atlas_w = max(max_w, int(math.ceil(math.sqrt(total_area * 1.25))))
    atlas_w = ((atlas_w + 15) // 16) * 16

    rects = {}
    cur_x, cur_y, shelf_h = 0, 0, 0
    for idx in order:
        pw = superplanes[idx]["W_tex"] + 2 * pad
        ph = superplanes[idx]["H_tex"] + 2 * pad
        if cur_x + pw > atlas_w:
            cur_x = 0
            cur_y += shelf_h
            shelf_h = 0
        rects[idx] = (cur_x + pad, cur_y + pad, superplanes[idx]["W_tex"], superplanes[idx]["H_tex"])
        cur_x += pw
        shelf_h = max(shelf_h, ph)
    atlas_h = ((cur_y + shelf_h + 15) // 16) * 16
    return atlas_w, atlas_h, rects


class ZeroSyncPlanarAtlas(nn.Module):
    """
    All M super-planes are packed into ONE 2D atlas canvas (H_atlas x W_atlas).
    Ray-plane intersection + occupancy check + bilinear texture/SH sampling
    require ZERO Python loops and ZERO CPU-GPU synchronizations!
    """

    def __init__(self, superplanes: list, device: torch.device):
        super().__init__()
        self.device = device
        self.M = len(superplanes)
        self.superplanes = superplanes

        W_a, H_a, rects = shelf_pack_planes(superplanes, pad=16)
        self.W_a, self.H_a, self.rects = W_a, H_a, rects

        # Build single atlas occupancy mask [1, 1, H_a, W_a]
        occ_canvas = np.zeros((H_a, W_a), dtype=np.float32)
        u_scale = np.zeros(self.M, dtype=np.float32)
        u_bias = np.zeros(self.M, dtype=np.float32)
        v_scale = np.zeros(self.M, dtype=np.float32)
        v_bias = np.zeros(self.M, dtype=np.float32)

        for i, p in enumerate(superplanes):
            x0, y0, pw, ph = rects[i]
            occ_canvas[y0:y0 + ph, x0:x0 + pw] = p["occ_mask"].astype(np.float32)
            # Local metric u in [u_min, u_max] -> atlas pixel x in [x0, x0+pw] -> normalized [-1, 1]
            # norm_x = 2 * ((x0 + (u - u_min)/texel) / W_a) - 1 = u * u_scale + u_bias
            ts = p["texel_size"]
            u_scale[i] = 2.0 / (ts * W_a)
            u_bias[i] = 2.0 * (x0 - p["u_min"] / ts) / W_a - 1.0
            v_scale[i] = 2.0 / (ts * H_a)
            v_bias[i] = 2.0 * (y0 - p["v_min"] / ts) / H_a - 1.0

        self.register_buffer("atlas_occ", torch.from_numpy(occ_canvas).to(device).view(1, 1, H_a, W_a))
        self.register_buffer("mu", torch.tensor(np.stack([p["mu"] for p in superplanes]), dtype=torch.float32, device=device))
        self.register_buffer("t1", torch.tensor(np.stack([p["t1"] for p in superplanes]), dtype=torch.float32, device=device))
        self.register_buffer("t2", torch.tensor(np.stack([p["t2"] for p in superplanes]), dtype=torch.float32, device=device))
        self.register_buffer("n", torch.tensor(np.stack([p["n"] for p in superplanes]), dtype=torch.float32, device=device))
        self.register_buffer("mu_dot_t1", (self.mu * self.t1).sum(dim=1))
        self.register_buffer("mu_dot_t2", (self.mu * self.t2).sum(dim=1))
        self.register_buffer("u_min", torch.tensor([p["u_min"] for p in superplanes], dtype=torch.float32, device=device))
        self.register_buffer("u_max", torch.tensor([p["u_max"] for p in superplanes], dtype=torch.float32, device=device))
        self.register_buffer("v_min", torch.tensor([p["v_min"] for p in superplanes], dtype=torch.float32, device=device))
        self.register_buffer("v_max", torch.tensor([p["v_max"] for p in superplanes], dtype=torch.float32, device=device))
        self.register_buffer("u_scale", torch.from_numpy(u_scale).to(device))
        self.register_buffer("u_bias", torch.from_numpy(u_bias).to(device))
        self.register_buffer("v_scale", torch.from_numpy(v_scale).to(device))
        self.register_buffer("v_bias", torch.from_numpy(v_bias).to(device))

        # Single-canvas coarse (1/4) + fine (1/1) albedo + coarse SH-1 (1/16)
        self.tex_coarse = nn.Parameter(torch.full((1, 3, H_a // 4, W_a // 4), 0.45, dtype=torch.float32, device=device))
        self.tex_fine = nn.Parameter(torch.zeros((1, 3, H_a, W_a), dtype=torch.float32, device=device))
        self.sh1_atlas = nn.Parameter(torch.zeros((1, 9, H_a // 16, W_a // 16), dtype=torch.float32, device=device))

    def intersect_rays_batched(self, R_wc: torch.Tensor, t_wc: torch.Tensor, ray_dirs_cam: torch.Tensor,
                               min_depth: float = 0.3, max_depth: float = 65.0):
        """
        Pure GPU batched ray-plane intersection + Z-buffer across all M super-planes in ONE pass!
        Zero Python loops, zero CPU-GPU syncs.
        """
        dirs_w = ray_dirs_cam @ R_wc.T  # [HW, 3], cam-z=1 so t == Z_cam
        dirs_u = dirs_w / torch.linalg.norm(dirs_w, dim=1, keepdim=True).clamp_min(1e-8)

        denom = dirs_w @ self.n.T  # [HW, M]
        numer = ((self.mu - t_wc[None, :]) * self.n).sum(dim=1)  # [M]
        valid_ang = denom.abs() > 0.06
        t_all = numer[None, :] / torch.where(valid_ang, denom, torch.ones_like(denom))  # [HW, M]

        # Compute local (u, v) for ALL [HW, M] without allocating [HW, M, 3]
        d_t1 = dirs_w @ self.t1.T  # [HW, M]
        d_t2 = dirs_w @ self.t2.T  # [HW, M]
        o_t1 = t_wc @ self.t1.T - self.mu_dot_t1  # [M]
        o_t2 = t_wc @ self.t2.T - self.mu_dot_t2  # [M]
        u = o_t1[None, :] + t_all * d_t1  # [HW, M]
        v = o_t2[None, :] + t_all * d_t2  # [HW, M]

        in_box = (
            valid_ang
            & (t_all > min_depth) & (t_all < max_depth)
            & (u >= self.u_min[None, :]) & (u <= self.u_max[None, :])
            & (v >= self.v_min[None, :]) & (v <= self.v_max[None, :])
        )

        # Map (u, v) to normalized single-canvas atlas coordinates [-1, 1]
        au = u * self.u_scale[None, :] + self.u_bias[None, :]
        av = v * self.v_scale[None, :] + self.v_bias[None, :]
        # Clamp out-of-box coords to -2 (out of bounds -> grid_sample zeros)
        au_q = torch.where(in_box, au, torch.full_like(au, -2.0))
        av_q = torch.where(in_box, av, torch.full_like(av, -2.0))
        grid_all = torch.stack([au_q, av_q], dim=-1).unsqueeze(0)  # [1, HW, M, 2]

        occ_hits = F.grid_sample(self.atlas_occ, grid_all, mode="nearest", padding_mode="zeros", align_corners=False)
        valid_hit = in_box & (occ_hits[0, 0] > 0.5)  # [HW, M]

        t_masked = torch.where(valid_hit, t_all, torch.full_like(t_all, 1e6))
        best_depth, best_pid = t_masked.min(dim=1)  # [HW]
        hit_mask = best_depth < 1e5
        best_pid = torch.where(hit_mask, best_pid, torch.full_like(best_pid, -1))

        # Gather winning (au, av) for each pixel
        pid_safe = best_pid.clamp_min(0).unsqueeze(1)  # [HW, 1]
        best_au = torch.gather(au, 1, pid_safe).squeeze(1)
        best_av = torch.gather(av, 1, pid_safe).squeeze(1)
        best_uv = torch.stack([best_au, best_av], dim=-1)  # [HW, 2]
        return best_pid, best_depth, best_uv, dirs_u

    def sample_planar_rgb(self, hit_uv: torch.Tensor, dirs_u: torch.Tensor, H: int, W: int):
        """ONE single grid_sample per pyramid level for ALL planes combined!"""
        grid = hit_uv.view(1, H, W, 2)
        c_coarse = F.grid_sample(self.tex_coarse, grid, mode="bilinear", padding_mode="border", align_corners=False)
        c_fine = F.grid_sample(self.tex_fine, grid, mode="bilinear", padding_mode="border", align_corners=False)
        sh_c = F.grid_sample(self.sh1_atlas, grid, mode="bilinear", padding_mode="border", align_corners=False)

        base = (c_coarse + c_fine).squeeze(0)  # [3, H, W]
        sh_m = sh_c.squeeze(0).view(3, 3, H, W)  # [3_rgb, 3_dir, H, W]
        vd = dirs_u.view(H, W, 3).permute(2, 0, 1).unsqueeze(0)  # [1, 3_dir, H, W]
        spec = (sh_m * vd).sum(dim=1)  # [3, H, W]
        return torch.clamp(base + spec, 0.0, 1.0)

    def tv_loss(self):
        m = self.atlas_occ
        tf = self.tex_fine
        dx = (tf[:, :, :, 1:] - tf[:, :, :, :-1]).abs() * (m[:, :, :, 1:] * m[:, :, :, :-1])
        dy = (tf[:, :, 1:, :] - tf[:, :, :-1, :]).abs() * (m[:, :, 1:, :] * m[:, :, :-1, :])
        denom = m.sum().clamp_min(1.0) * 3.0
        return (dx.sum() + dy.sum()) / denom + 0.02 * self.sh1_atlas.pow(2).mean()

    def get_full_albedo_canvas_and_crops(self):
        with torch.no_grad():
            up_c = F.interpolate(self.tex_coarse, size=(self.H_a, self.W_a), mode="bilinear", align_corners=False)
            full = torch.clamp(up_c + self.tex_fine, 0.0, 1.0) * self.atlas_occ
            canvas_rgb = (full.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            canvas_bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
            crops = []
            for i in range(self.M):
                x0, y0, pw, ph = self.rects[i]
                crops.append(canvas_bgr[y0:y0 + ph, x0:x0 + pw].copy())
        return canvas_bgr, crops

    def total_texels_and_bytes(self):
        valid_texels = int(self.atlas_occ.sum().item())
        atlas_texels = self.H_a * self.W_a
        fp16_mb = (atlas_texels * 3 * 2) / (1024 * 1024)
        return valid_texels, atlas_texels, fp16_mb


# -----------------------------------------------------------------------------
# 5. Metrics & Helpers
# -----------------------------------------------------------------------------
def create_gaussian_window(window_size: int = 11, channel: int = 3, device="cuda"):
    sigma = 1.5
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0).expand(channel, 1, window_size, window_size).contiguous()


def calc_ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    x, y = img1.unsqueeze(0), img2.unsqueeze(0)
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(x, window, padding=pad, groups=3)
    mu2 = F.conv2d(y, window, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(x * x, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(y * y, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(x * y, window, padding=pad, groups=3) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))).mean()


def calc_psnr(img1: torch.Tensor, img2: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    diff2 = (img1 - img2).pow(2)
    if mask is not None:
        m = mask.unsqueeze(0).expand_as(diff2)
        mse = (diff2 * m).sum() / m.sum().clamp_min(1.0)
    else:
        mse = diff2.mean()
    return float((-10.0 * torch.log10(mse.clamp_min(1e-10))).item())


def compute_non_planar_gaussian_mask(gs_xyz: np.ndarray, superplanes: list, cull_thick: float = 0.06) -> np.ndarray:
    keep = np.ones(len(gs_xyz), dtype=bool)
    for sp in superplanes:
        rel = gs_xyz - sp["mu"][None, :]
        dn = np.abs(rel @ sp["n"])
        near = keep & (dn < cull_thick)
        if not near.any():
            continue
        idx = np.flatnonzero(near)
        r_sub = rel[idx]
        iu = np.floor(((r_sub @ sp["t1"]) - sp["u_min"]) / sp["texel_size"]).astype(np.int32)
        iv = np.floor(((r_sub @ sp["t2"]) - sp["v_min"]) / sp["texel_size"]).astype(np.int32)
        in_b = (iu >= 0) & (iu < sp["W_tex"]) & (iv >= 0) & (iv < sp["H_tex"])
        if not in_b.any():
            continue
        idx_b = idx[in_b]
        keep[idx_b[sp["occ_mask"][iv[in_b], iu[in_b]]]] = False
    return keep


def composite_hybrid(c_fg: torch.Tensor, d_fg: torch.Tensor, T_fg: torch.Tensor,
                     c_planar: torch.Tensor, d_planar: torch.Tensor, hit_planar: torch.Tensor):
    fg_in_front = (d_fg > 0.05) & (d_fg < d_planar + 0.08)
    eff_c_fg = torch.where(fg_in_front.unsqueeze(0), c_fg, torch.zeros_like(c_fg))
    eff_T_fg = torch.where(fg_in_front, T_fg, torch.ones_like(T_fg))
    on_plane = eff_c_fg + eff_T_fg.unsqueeze(0) * c_planar
    return torch.clamp(torch.where(hit_planar.unsqueeze(0), on_plane, c_fg), 0.0, 1.0)


# -----------------------------------------------------------------------------
# 6. Experiment Runner
# -----------------------------------------------------------------------------
def run_experiment(
    name: str,
    superplanes: list,
    gs_lib: GS3DLib,
    gs_xyz: np.ndarray,
    cams_train: list,
    cams_test: list,
    gt_dir: Path,
    base_render_dir: Path,
    out_dir: Path,
    lpips_model,
    ssim_win: torch.Tensor,
    ray_dirs_cam: torch.Tensor,
    device: torch.device,
    cull_thick: float = 0.06,
    epochs: int = 18,
):
    print(f"\n==================== Experiment: {name} ====================")
    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    keep_mask = compute_non_planar_gaussian_mask(gs_xyz, superplanes, cull_thick=cull_thick)
    kept_gs = gs_lib.apply_keep_mask(keep_mask)
    culled_gs = len(gs_xyz) - kept_gs
    cull_pct = 100.0 * culled_gs / len(gs_xyz)
    print(f"[{name}] SuperPlanes={len(superplanes)}, Culled planar GS={culled_gs:,} / {len(gs_xyz):,} ({cull_pct:.1f}%), Kept GS={kept_gs:,}")

    atlas = ZeroSyncPlanarAtlas(superplanes, device=device)
    valid_tex, atlas_tex, fp16_mb = atlas.total_texels_and_bytes()
    print(f"[{name}] Single-Canvas Atlas: {atlas.W_a}x{atlas.H_a}, valid={valid_tex:,} texels, fp16={fp16_mb:.2f} MiB")

    H, W = cams_train[0]["height"], cams_train[0]["width"]

    # Precompute ray-plane hits & pruned 3DGS foreground for 268 train views + back-project init
    t_pre0 = time.time()
    train_cache = []
    init_sum = torch.zeros((3, atlas.H_a * atlas.W_a), dtype=torch.float32, device=device)
    init_w = torch.zeros((1, atlas.H_a * atlas.W_a), dtype=torch.float32, device=device)

    for cam in cams_train:
        gt_bgr = cv2.imread(str(gt_dir / cam["image_name"]))
        gt_t = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device)

        c_fg_np, d_fg_np, T_fg_np, _ = gs_lib.render(
            cam["R_wc"], cam["t_wc"], W, H, cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        )
        R_t = torch.from_numpy(cam["R_wc"]).to(device)
        t_t = torch.from_numpy(cam["t_wc"]).to(device)
        hit_pid, hit_depth, hit_uv, dirs_u = atlas.intersect_rays_batched(R_t, t_t, ray_dirs_cam)

        c_fg_t = torch.from_numpy(c_fg_np).to(device)
        d_fg_t = torch.from_numpy(d_fg_np).to(device)
        T_fg_t = torch.from_numpy(T_fg_np).to(device)
        hit_planar = (hit_pid >= 0).view(H, W)
        d_planar_2d = hit_depth.view(H, W)

        fg_in_front = (d_fg_t > 0.05) & (d_fg_t < d_planar_2d + 0.08)
        unocc_flat = (hit_planar & ((~fg_in_front) | (T_fg_t > 0.75))).view(-1)
        if unocc_flat.any():
            idx = torch.nonzero(unocc_flat, as_tuple=False).squeeze(1)
            uv_h = hit_uv[idx]
            ax = torch.clamp(((uv_h[:, 0] + 1.0) * 0.5 * atlas.W_a).long(), 0, atlas.W_a - 1)
            ay = torch.clamp(((uv_h[:, 1] + 1.0) * 0.5 * atlas.H_a).long(), 0, atlas.H_a - 1)
            flat_t = ay * atlas.W_a + ax
            w_p = (1.0 / hit_depth[idx].clamp_min(1.0)).unsqueeze(0)
            init_sum.index_add_(1, flat_t, gt_t.view(3, -1)[:, idx] * w_p)
            init_w.index_add_(1, flat_t, w_p)

        train_cache.append({
            "cam": cam,
            "gt": gt_t.cpu(),
            "c_fg": c_fg_t.cpu(),
            "d_fg": d_fg_t.cpu(),
            "T_fg": T_fg_t.cpu(),
            "hit_planar": hit_planar.cpu(),
            "hit_depth": d_planar_2d.cpu(),
            "hit_uv": hit_uv.cpu(),
            "dirs_u": dirs_u.cpu(),
        })

    with torch.no_grad():
        avg = torch.where(init_w > 1e-4, init_sum / init_w.clamp_min(1e-4), torch.full_like(init_sum, 0.45))
        avg_2d = avg.view(1, 3, atlas.H_a, atlas.W_a)
        atlas.tex_coarse.copy_(F.interpolate(avg_2d, size=(atlas.H_a // 4, atlas.W_a // 4), mode="area"))
    print(f"[{name}] Precompute + multi-view init done in {time.time()-t_pre0:.1f}s")

    # Differentiable optimization
    opt = torch.optim.Adam([
        {"params": [atlas.tex_coarse], "lr": 0.025},
        {"params": [atlas.tex_fine], "lr": 0.015},
        {"params": [atlas.sh1_atlas], "lr": 0.005},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_cache), eta_min=0.001)

    t_tr0 = time.time()
    rng = np.random.default_rng(42)
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(len(train_cache))
        ep_loss = 0.0
        for idx in perm:
            item = train_cache[int(idx)]
            gt_t = item["gt"].to(device, non_blocking=True)
            c_fg_t = item["c_fg"].to(device, non_blocking=True)
            d_fg_t = item["d_fg"].to(device, non_blocking=True)
            T_fg_t = item["T_fg"].to(device, non_blocking=True)
            hit_planar = item["hit_planar"].to(device, non_blocking=True)
            hit_depth = item["hit_depth"].to(device, non_blocking=True)
            hit_uv = item["hit_uv"].to(device, non_blocking=True)
            dirs_u = item["dirs_u"].to(device, non_blocking=True)

            c_planar = atlas.sample_planar_rgb(hit_uv, dirs_u, H, W)
            c_hyb = composite_hybrid(c_fg_t, d_fg_t, T_fg_t, c_planar, hit_depth, hit_planar)

            l1_all = F.l1_loss(c_hyb, gt_t)
            l1_plane = (torch.abs(c_hyb - gt_t) * hit_planar.unsqueeze(0)).sum() / (hit_planar.sum().clamp_min(1.0) * 3.0)
            ssim_v = calc_ssim(c_hyb, gt_t, ssim_win)
            tv_v = atlas.tv_loss()
            loss = 0.35 * l1_all + 0.45 * l1_plane + 0.20 * (1.0 - ssim_v) + 0.012 * tv_v

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            step += 1
        if (ep + 1) % 6 == 0 or ep == 0 or ep == epochs - 1:
            print(f"[{name}] Epoch {ep+1:2d}/{epochs} | avg_loss={ep_loss/len(train_cache):.4f}")
    train_sec = time.time() - t_tr0
    print(f"[{name}] Texture optimization ({step} steps) finished in {train_sec:.1f}s")

    # Save atlas & individual super-plane UV maps
    canvas_bgr, crops = atlas.get_full_albedo_canvas_and_crops()
    cv2.imwrite(str(exp_dir / "atlas_full.png"), canvas_bgr)
    tex_png_bytes = 0
    for p_idx, crop in enumerate(crops):
        p_path = exp_dir / f"plane_{p_idx:02d}_{superplanes[p_idx]['kind']}_{superplanes[p_idx]['W_tex']}x{superplanes[p_idx]['H_tex']}.png"
        cv2.imwrite(str(p_path), crop)
        tex_png_bytes += p_path.stat().st_size
    tex_png_mb = tex_png_bytes / (1024 * 1024)
    print(f"[{name}] Saved {len(crops)} UV PNGs (compressed={tex_png_mb:.2f} MiB) + atlas_full.png")

    # Evaluate on Train (268) & Novel Test (1072)
    def eval_split(cams_list: list, split_name: str, save_vis_count: int = 8):
        psnr_hyb, ssim_hyb, lpips_hyb = [], [], []
        psnr_base, ssim_base, lpips_base = [], [], []
        psnr_plane_hyb, psnr_plane_base = [], []
        plane_cov_list = []
        fg_ms_eval, pl_ms_eval, samp_ms_eval = [], [], []

        vis_indices = set(np.linspace(0, len(cams_list) - 1, save_vis_count, dtype=int).tolist())
        vis_dir = exp_dir / f"vis_{split_name}"
        vis_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            for ci, cam in enumerate(cams_list):
                gt_bgr = cv2.imread(str(gt_dir / cam["image_name"]))
                gt_t = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device)

                base_bgr = cv2.imread(str(base_render_dir / cam["image_name"]))
                base_t = torch.from_numpy(cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device)

                c_fg_np, d_fg_np, T_fg_np, ms_fg = gs_lib.render(
                    cam["R_wc"], cam["t_wc"], W, H, cam["fx"], cam["fy"], cam["cx"], cam["cy"]
                )
                fg_ms_eval.append(ms_fg)

                R_t = torch.from_numpy(cam["R_wc"]).to(device)
                t_t = torch.from_numpy(cam["t_wc"]).to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                hit_pid, hit_depth, hit_uv, dirs_u = atlas.intersect_rays_batched(R_t, t_t, ray_dirs_cam)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                c_planar = atlas.sample_planar_rgb(hit_uv, dirs_u, H, W)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                pl_ms_eval.append((t1 - t0) * 1000.0)
                samp_ms_eval.append((t2 - t1) * 1000.0)

                c_fg_t = torch.from_numpy(c_fg_np).to(device)
                d_fg_t = torch.from_numpy(d_fg_np).to(device)
                T_fg_t = torch.from_numpy(T_fg_np).to(device)
                hit_planar = (hit_pid >= 0).view(H, W)
                d_planar_2d = hit_depth.view(H, W)

                c_hyb = composite_hybrid(c_fg_t, d_fg_t, T_fg_t, c_planar, d_planar_2d, hit_planar)
                fg_in_front = (d_fg_t > 0.05) & (d_fg_t < d_planar_2d + 0.08)
                unocc_plane = hit_planar & ((~fg_in_front) | (T_fg_t > 0.75))
                cov = float(unocc_plane.float().mean().item())
                plane_cov_list.append(cov)

                psnr_hyb.append(calc_psnr(c_hyb, gt_t))
                ssim_hyb.append(float(calc_ssim(c_hyb, gt_t, ssim_win).item()))
                lpips_hyb.append(float(lpips_model(c_hyb.unsqueeze(0), gt_t.unsqueeze(0)).item()))

                psnr_base.append(calc_psnr(base_t, gt_t))
                ssim_base.append(float(calc_ssim(base_t, gt_t, ssim_win).item()))
                lpips_base.append(float(lpips_model(base_t.unsqueeze(0), gt_t.unsqueeze(0)).item()))

                if unocc_plane.sum() > 200:
                    psnr_plane_hyb.append(calc_psnr(c_hyb, gt_t, unocc_plane.float()))
                    psnr_plane_base.append(calc_psnr(base_t, gt_t, unocc_plane.float()))

                if ci in vis_indices:
                    def to_bgr(t3hw):
                        arr = (t3hw.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

                    p1 = gt_bgr.copy()
                    p2 = base_bgr.copy()
                    p3 = to_bgr(c_hyb)
                    p4 = to_bgr(c_planar * hit_planar.unsqueeze(0).float())
                    e_base = cv2.applyColorMap(
                        np.clip(cv2.cvtColor(cv2.absdiff(base_bgr, gt_bgr), cv2.COLOR_BGR2GRAY).astype(np.float32) * 4, 0, 255).astype(np.uint8),
                        cv2.COLORMAP_INFERNO,
                    )
                    e_hyb = cv2.applyColorMap(
                        np.clip(cv2.cvtColor(cv2.absdiff(p3, gt_bgr), cv2.COLOR_BGR2GRAY).astype(np.float32) * 4, 0, 255).astype(np.uint8),
                        cv2.COLORMAP_INFERNO,
                    )

                    def label(img, s1, s2=""):
                        cv2.rectangle(img, (0, 0), (W, 44 if s2 else 26), (20, 20, 20), -1)
                        cv2.putText(img, s1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                        if s2:
                            cv2.putText(img, s2, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 235, 255), 1, cv2.LINE_AA)

                    p_b_plane = calc_psnr(base_t, gt_t, unocc_plane.float()) if unocc_plane.sum() > 200 else 0.0
                    p_h_plane = calc_psnr(c_hyb, gt_t, unocc_plane.float()) if unocc_plane.sum() > 200 else 0.0
                    label(p1, f"1. GT ({cam['image_name']})", f"Unocc Planar coverage: {cov*100:.1f}%")
                    label(p2, "2. Baseline Pure 3DGS (158.1w)", f"Full={psnr_base[-1]:.2f} dB | Plane={p_b_plane:.2f} dB")
                    label(p3, f"3. Hybrid Tex+3DGS ({kept_gs/1e4:.1f}w GS)", f"Full={psnr_hyb[-1]:.2f} dB | Plane={p_h_plane:.2f} dB")
                    label(p4, "4. Planar Texture Layer Only", f"{len(superplanes)} SuperPlanes, {tex_png_mb:.2f} MiB PNG")
                    label(e_base, "5. Baseline Abs Error (x4)")
                    label(e_hyb, "6. Hybrid Abs Error (x4)")

                    grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, e_base, e_hyb])])
                    cv2.imwrite(str(vis_dir / f"{cam['image_name'].replace('.jpg', '_compare.jpg')}"), grid)

        # Drop first 5 warmup frames for clean GPU timing
        fg_ms = float(np.mean(fg_ms_eval[5:]))
        pl_ms = float(np.mean(pl_ms_eval[5:]))
        samp_ms = float(np.mean(samp_ms_eval[5:]))
        res = {
            "views": len(cams_list),
            "plane_coverage_pct": float(np.mean(plane_cov_list) * 100.0),
            "base_full_psnr": float(np.mean(psnr_base)),
            "base_full_ssim": float(np.mean(ssim_base)),
            "base_full_lpips": float(np.mean(lpips_base)),
            "hyb_full_psnr": float(np.mean(psnr_hyb)),
            "hyb_full_ssim": float(np.mean(ssim_hyb)),
            "hyb_full_lpips": float(np.mean(lpips_hyb)),
            "base_planar_psnr": float(np.mean(psnr_plane_base)) if psnr_plane_base else 0.0,
            "hyb_planar_psnr": float(np.mean(psnr_plane_hyb)) if psnr_plane_hyb else 0.0,
            "fg_3dgs_gpu_ms": fg_ms,
            "plane_intersect_ms": pl_ms,
            "plane_sample_ms": samp_ms,
            "hybrid_total_gpu_ms": fg_ms + pl_ms + samp_ms,
        }
        print(
            f"[{name} | {split_name} ({res['views']})] PlaneCov={res['plane_coverage_pct']:.1f}% | "
            f"PlanePSNR: Base={res['base_planar_psnr']:.2f} vs Tex={res['hyb_planar_psnr']:.2f} | "
            f"Full: Base={res['base_full_psnr']:.2f}/{res['base_full_ssim']:.3f}/{res['base_full_lpips']:.3f} vs "
            f"Hyb={res['hyb_full_psnr']:.2f}/{res['hyb_full_ssim']:.3f}/{res['hyb_full_lpips']:.3f} | "
            f"GPU={res['hybrid_total_gpu_ms']:.2f}ms (fg={fg_ms:.2f}+pl={pl_ms:.2f}+samp={samp_ms:.2f})"
        )
        return res

    train_res = eval_split(cams_train, "train", save_vis_count=6)
    test_res = eval_split(cams_test, "novel", save_vis_count=8)

    return {
        "name": name,
        "num_superplanes": len(superplanes),
        "total_area_m2": float(sum(p["area_m2"] for p in superplanes)),
        "full_gaussians": len(gs_xyz),
        "culled_gaussians": culled_gs,
        "kept_gaussians": kept_gs,
        "cull_pct": cull_pct,
        "atlas_size": f"{atlas.W_a}x{atlas.H_a}",
        "valid_texels": valid_tex,
        "tex_fp16_mb": fp16_mb,
        "tex_png_mb": tex_png_mb,
        "train_time_s": train_sec,
        "train": train_res,
        "novel": test_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map_dir", type=str, default="data/retail_street_uncapped")
    parser.add_argument("--cameras_json", type=str, default="results/planar_tex_retail_street/cameras.json")
    parser.add_argument("--out_dir", type=str, default="results/planar_tex_retail_street")
    parser.add_argument("--texel_size", type=float, default=0.012)
    parser.add_argument("--cull_thick", type=float, default=0.06)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    map_dir = REPO_ROOT / args.map_dir
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = map_dir / "gs3d" / "gt"
    base_render_dir = map_dir / "gs3d" / "render"

    gs_lib = GS3DLib()
    pts = gs_lib.load_pcd_xyz(map_dir / "global.pcd")
    n_gs = gs_lib.load_ply(map_dir / "gs3d" / "point_cloud.ply")
    gs_xyz = gs_lib.get_xyz()
    print(f"[Init] global.pcd={len(pts):,} pts, point_cloud.ply={n_gs:,} Gaussians")

    cams_raw = json.load(open(args.cameras_json))
    cams = recover_refined_poses(gs_lib, cams_raw, base_render_dir, out_dir / "cameras_aligned.json")
    cams_train = [c for c in cams if c["is_train"]]
    cams_test = [c for c in cams if not c["is_train"]]

    H, W = cams_train[0]["height"], cams_train[0]["width"]
    fx, fy, cx, cy = cams_train[0]["fx"], cams_train[0]["fy"], cams_train[0]["cx"], cams_train[0]["cy"]
    ys, xs = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device) + 0.5,
        torch.arange(W, dtype=torch.float32, device=device) + 0.5,
        indexing="ij",
    )
    ray_dirs_cam = torch.stack([(xs - cx) / fx, (ys - cy) / fy, torch.ones_like(xs)], dim=-1).view(-1, 3)

    # Verify full 158w 3DGS baseline alignment & GPU render speed
    gs_lib.apply_keep_mask(None)
    full_ms, tr_psnr, nv_psnr = [], [], []
    for cam in cams_train[:60]:
        rgb_np, _, _, ms = gs_lib.render(cam["R_wc"], cam["t_wc"], W, H, fx, fy, cx, cy)
        full_ms.append(ms)
        gt_bgr = cv2.imread(str(gt_dir / cam["image_name"]))
        gt_t = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        tr_psnr.append(calc_psnr(torch.from_numpy(rgb_np).to(device).clamp(0, 1), gt_t))
    for cam in cams_test[::20]:
        rgb_np, _, _, _ = gs_lib.render(cam["R_wc"], cam["t_wc"], W, H, fx, fy, cx, cy)
        gt_bgr = cv2.imread(str(gt_dir / cam["image_name"]))
        gt_t = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        nv_psnr.append(calc_psnr(torch.from_numpy(rgb_np).to(device).clamp(0, 1), gt_t))
    full_gpu_ms = float(np.mean(full_ms[5:]))
    print(f"[Baseline Check] Full {n_gs:,} GS render GPU={full_gpu_ms:.2f} ms ({1000.0/full_gpu_ms:.0f} FPS) | "
          f"Recovered-pose PSNR: Train(60)={np.mean(tr_psnr):.2f} dB, Novel(54)={np.mean(nv_psnr):.2f} dB")

    # Build 0.5m Planar NDT & merge coplanar Super-Planes
    all_superplanes = build_planar_ndt_and_merge(
        pts, voxel_size=0.5, texel_size=args.texel_size,
        merge_angle_deg=6.0, merge_dist_m=0.05, min_superplane_voxels=12, max_superplane_rms=0.045,
    )
    ground_planes = [sp for sp in all_superplanes if sp["kind"] == "ground"]
    strict_planes = [sp for sp in all_superplanes if (sp["kind"] == "ground" or sp["rms_m"] <= 0.022)]

    print(f"[SuperPlanes] Total={len(all_superplanes)} (Ground={len(ground_planes)}, StrictFlat<=2.2cm={len(strict_planes)})")

    lpips_model = torch.jit.load(str(LPIPS_PATH)).to(device).eval()
    ssim_win = create_gaussian_window(11, 3, device=device)

    summary = {
        "baseline_full_gs": n_gs,
        "baseline_full_gpu_ms": full_gpu_ms,
        "baseline_full_fps": 1000.0 / full_gpu_ms,
        "recovered_pose_train60_psnr": float(np.mean(tr_psnr)),
        "recovered_pose_novel54_psnr": float(np.mean(nv_psnr)),
        "superplanes_total": len(all_superplanes),
        "superplanes_ground": len(ground_planes),
        "superplanes_strict_flat": len(strict_planes),
        "experiments": [],
    }

    # Exp-1: Ground-only Super-Planes
    summary["experiments"].append(run_experiment(
        "exp1_ground_only", ground_planes,
        gs_lib, gs_xyz, cams_train, cams_test, gt_dir, base_render_dir, out_dir,
        lpips_model, ssim_win, ray_dirs_cam, device, cull_thick=args.cull_thick, epochs=args.epochs,
    ))

    # Exp-2: Strict-Flat Super-Planes (Ground + ultra-flat walls with RMS <= 2.2cm)
    summary["experiments"].append(run_experiment(
        "exp2_strict_flat_planes", strict_planes,
        gs_lib, gs_xyz, cams_train, cams_test, gt_dir, base_render_dir, out_dir,
        lpips_model, ssim_win, ray_dirs_cam, device, cull_thick=args.cull_thick, epochs=args.epochs,
    ))

    # Exp-3: All Flat Super-Planes (Ground + all walls with RMS <= 4.5cm)
    summary["experiments"].append(run_experiment(
        "exp3_all_flat_planes", all_superplanes,
        gs_lib, gs_xyz, cams_train, cams_test, gt_dir, base_render_dir, out_dir,
        lpips_model, ssim_win, ray_dirs_cam, device, cull_thick=args.cull_thick, epochs=args.epochs,
    ))

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Done] Full metrics saved to {out_dir / 'summary.json'}")
    gs_lib.close()


if __name__ == "__main__":
    main()
