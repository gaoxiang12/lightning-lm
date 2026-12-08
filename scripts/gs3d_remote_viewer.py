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
import struct
import time
from pathlib import Path

import aiohttp
from aiohttp import web
import cv2
import numpy as np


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

        self.handle = self.lib.gs3d_viewer_create()
        self.current_scene = None
        self.scene_meta = {}
        self.lidar_xyz = np.zeros((0, 3), dtype=np.float32)
        self.lidar_colors = np.zeros((0, 3), dtype=np.uint8)
        self.buf_shape = (0, 0)
        self.bgr_buf = None

    def load_scene(self, name: str, ply_path: Path, pcd_path: Path = None):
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

        self.current_scene = name
        self.scene_meta = {
            "name": name,
            "ply_path": str(ply_path),
            "ply_mb": round(ply_path.stat().st_size / (1024 * 1024), 1),
            "num_gaussians": int(npts.value),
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
        print(f"[Viewer] Loaded '{name}': {npts.value:,} Gaussians ({self.scene_meta['ply_mb']} MB) + "
              f"{len(self.lidar_xyz):,} LiDAR pts in {self.scene_meta['load_ms']} ms")
        return self.scene_meta

    def render_bgr(self, R_wc: np.ndarray, t_wc: np.ndarray, W: int, H: int,
                   fov_deg: float = 60.0, scaling_mod: float = 1.0,
                   mode: int = 0, max_depth: float = 40.0,
                   overlay_lidar: bool = False) -> tuple[np.ndarray, float]:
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
      <div id="help-hint">左键拖拽: 旋转视角 | 右键拖拽: 平移 | 滚轮: 前进/后退 | WASD+QE: 自由飞行 (Shift 3×加速)</div>
    </div>
    <div id="sidebar">
      <div class="group">
        <div class="group-title">渲染模式</div>
        <div class="row">
          <label>模式</label>
          <select id="render-mode">
            <option value="0">RGB 渲染</option>
            <option value="2">分屏 RGB | 深度</option>
            <option value="1">Metric 深度 (Turbo)</option>
          </select>
        </div>
        <div class="row">
          <label><input type="checkbox" id="overlay-lidar" /> 叠加激光点云 (global.pcd)</label>
        </div>
        <div class="row">
          <label>分辨率</label>
          <select id="resolution">
            <option value="640x480">640 × 480 (超快)</option>
            <option value="960x720" selected>960 × 720 (均衡)</option>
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
  const mn = currentMeta.bbox_min, mx = currentMeta.bbox_max, c = currentMeta.centroid;
  const span = Math.hypot(mx[0] - mn[0], mx[1] - mn[1]) || 10;
  if (kind === 'origin') {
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
    cam.yaw -= dx * 0.0045;
    cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch - dy * 0.0045));
  } else if (dragMode === 2) {
    const r = rightVec();
    const s = parseFloat(document.getElementById('fly-speed').value) * 0.006;
    cam.pos[0] -= r[0] * dx * s;
    cam.pos[1] -= r[1] * dx * s;
    cam.pos[2] += dy * s;
  }
  dirty = true;
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const f = fwdVec();
  const step = -Math.sign(e.deltaY) * parseFloat(document.getElementById('fly-speed').value) * 0.35;
  cam.pos[0] += f[0] * step;
  cam.pos[1] += f[1] * step;
  cam.pos[2] += f[2] * step;
  dirty = true;
}, { passive: false });

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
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
    hud.textContent =
      `Scene: ${currentMeta ? currentMeta.name : '-'} | ${canvas.width}x${canvas.height} | ` +
      `${fps.toFixed(1)} FPS | ${kb} KB/frame\n` +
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
  if (moved) dirty = true;

  if (dirty && !pendingFrame && ws && ws.readyState === 1 && currentMeta) {
    pendingFrame = true;
    dirty = false;
    ws.send(JSON.stringify(getParams()));
  }
  requestAnimationFrame(loop);
}

function updateSceneInfo(m) {
  sceneInfo.innerHTML =
    `<b>${m.name}</b><br>` +
    `Gaussians: <b>${m.num_gaussians.toLocaleString()}</b> (${m.ply_mb} MB on GPU)<br>` +
    `LiDAR PCD: ${m.lidar_pts.toLocaleString()} pts<br>` +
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

for (const id of ['render-mode','overlay-lidar','resolution','jpeg-q','fov','gs-scale','max-depth']) {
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
        engine.load_scene(pick, s["ply_path"], s["pcd_path"])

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
            meta = await asyncio.to_thread(engine.load_scene, name, s["ply_path"], s["pcd_path"])
        return web.json_response({"meta": meta})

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

                R_wc = yaw_pitch_to_Rwc(yaw, pitch)

                def _render_jpeg():
                    bgr, _ = engine.render_bgr(
                        R_wc, pos, W, H, fov_deg=fov, scaling_mod=scale,
                        mode=mode, max_depth=max_depth, overlay_lidar=overlay_lidar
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
    args = parser.parse_args()

    print(f"[Viewer] Starting on http://{args.host}:{args.port} (data={args.data_dir})")
    app = create_app(args.data_dir, args.lib, args.scene)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
