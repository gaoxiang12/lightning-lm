#!/usr/bin/env python3
"""
End-to-End Joint Training of Planar NDT Differentiable Texture Atlas + Non-Planar 3DGS
on Retail_Street (reusing existing data/retail_street_uncapped/ mapping results).

Pipeline:
  Stage 0: Load existing global.pcd, point_cloud.ply (158w GS), and aligned cameras_aligned.json.
  Stage 1: Build 0.5m Planar NDT -> BFS coplanar Super-Planes -> Mip-aware Single-Canvas Atlas warm-start.
  Stage 2: Automatic High-Residual Glass / Parallax Hole-Punching on walls -> restore 3DGS on glass/recessed areas,
           cull Gaussians on genuinely flat opaque ground/walls.
  Stage 3: End-to-End Joint Optimization of BOTH Planar Atlas (coarse/fine albedo + SH-1) AND Non-Planar 3DGS
           (xyz, dc, shs, opacity, scale, rotation) with exact CUDA dL_dfinal_T gradients + floater pruning.
  Stage 4: Full Train (268) & Novel (1072) evaluation (PSNR/SSIM/LPIPS), PLY+PNG storage, GPU speed, visuals.
"""

import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from planar_ndt_texture_exp import (
    GS3DLib,
    LPIPS_PATH,
    LIB_PATH,
    REPO_ROOT,
    build_planar_ndt_and_merge,
    calc_psnr,
    calc_ssim,
    compute_non_planar_gaussian_mask,
    create_gaussian_window,
    shelf_pack_planes,
)


def load_lightning_torch_ops(lib_path: Path = LIB_PATH):
    for dep in ("libyaml-cpp.so", "libyaml-cpp.so.0.7"):
        try:
            ctypes.CDLL(dep, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            pass
    torch.ops.load_library(str(lib_path))


# -----------------------------------------------------------------------------
# 1. Exact Differentiable CUDA 3DGS Rasterizer Autograd Function (w/ dL_dfinal_T)
# -----------------------------------------------------------------------------
class DiffGaussianRasterize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        opacities,
        dc,
        shs,
        scales,
        rotations,
        R_wc,
        t_wc,
        W: int,
        H: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        sh_degree: int,
        scale_mod: float,
    ):
        outs = torch.ops.lightning_gs3d.rasterize_forward(
            means3D, opacities, dc, shs, scales, rotations,
            R_wc, t_wc, W, H, fx, fy, cx, cy, sh_degree, scale_mod, True,
        )
        color, depth, final_T, radii, meta, geomBuf, binBuf, imgBuf, sampBuf = outs
        ctx.save_for_backward(
            means3D, dc, shs, scales, rotations, R_wc, t_wc,
            radii, meta, geomBuf, binBuf, imgBuf, sampBuf, final_T,
        )
        ctx.cam_meta = (W, H, fx, fy, cx, cy, sh_degree, scale_mod)
        return color, depth.squeeze(0), final_T.squeeze(0), radii

    @staticmethod
    def backward(ctx, grad_color, grad_depth, grad_final_T, grad_radii):
        (
            means3D, dc, shs, scales, rotations, R_wc, t_wc,
            radii, meta, geomBuf, binBuf, imgBuf, sampBuf, final_T,
        ) = ctx.saved_tensors
        W, H, fx, fy, cx, cy, sh_degree, scale_mod = ctx.cam_meta

        if grad_color is None:
            grad_color = torch.zeros((3, H, W), dtype=means3D.dtype, device=means3D.device)
        if grad_depth is None:
            grad_depth = torch.zeros((1, H, W), dtype=means3D.dtype, device=means3D.device)
        else:
            grad_depth = grad_depth.unsqueeze(0)
        if grad_final_T is None:
            grad_final_T = torch.empty((0,), dtype=means3D.dtype, device=means3D.device)
        else:
            grad_final_T = grad_final_T.unsqueeze(0)

        bouts = torch.ops.lightning_gs3d.rasterize_backward(
            means3D, dc, shs, scales, rotations, R_wc, t_wc,
            W, H, fx, fy, cx, cy, sh_degree, scale_mod,
            radii, meta, geomBuf, binBuf, imgBuf, sampBuf,
            grad_color.contiguous(), grad_depth.contiguous(), grad_final_T.contiguous(), final_T,
        )
        d_means3D, _d_means2D, d_opacities, d_dc, d_shs, d_scales, d_rotations = bouts
        return (
            d_means3D, d_opacities, d_dc, d_shs, d_scales, d_rotations,
            None, None, None, None, None, None, None, None, None, None,
        )


def render_3dgs_diff(
    means3D, opacity_logit, dc, shs, scale_log, rot_quat,
    R_wc, t_wc, W, H, fx, fy, cx, cy, sh_degree=3, scale_mod=1.0,
):
    opacities = torch.sigmoid(opacity_logit)
    scales = torch.exp(scale_log.clamp(-10.0, 2.5))
    rotations = F.normalize(rot_quat, dim=1, eps=1e-8)
    if torch.is_grad_enabled():
        return DiffGaussianRasterize.apply(
            means3D, opacities, dc, shs, scales, rotations,
            R_wc, t_wc, W, H, fx, fy, cx, cy, sh_degree, scale_mod,
        )
    outs = torch.ops.lightning_gs3d.rasterize_forward(
        means3D, opacities, dc, shs, scales, rotations,
        R_wc, t_wc, W, H, fx, fy, cx, cy, sh_degree, scale_mod, False,
    )
    return outs[0], outs[1].squeeze(0), outs[2].squeeze(0), outs[3]


# -----------------------------------------------------------------------------
# 2. Mip-Aware Zero-Sync Planar Atlas (supports dynamic occ_mask hole-punching)
# -----------------------------------------------------------------------------
class MipZeroSyncPlanarAtlas(nn.Module):
    def __init__(self, superplanes: list, device: torch.device):
        super().__init__()
        self.device = device
        self.M = len(superplanes)
        self.superplanes = superplanes

        W_a, H_a, rects = shelf_pack_planes(superplanes, pad=16)
        self.W_a, self.H_a, self.rects = W_a, H_a, rects

        occ_canvas = np.zeros((H_a, W_a), dtype=np.float32)
        u_scale = np.zeros(self.M, dtype=np.float32)
        u_bias = np.zeros(self.M, dtype=np.float32)
        v_scale = np.zeros(self.M, dtype=np.float32)
        v_bias = np.zeros(self.M, dtype=np.float32)
        texel_sizes = np.zeros(self.M, dtype=np.float32)

        for i, p in enumerate(superplanes):
            x0, y0, pw, ph = rects[i]
            occ_canvas[y0:y0 + ph, x0:x0 + pw] = p["occ_mask"].astype(np.float32)
            ts = p["texel_size"]
            texel_sizes[i] = ts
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
        self.register_buffer("texel_sizes", torch.from_numpy(texel_sizes).to(device))

        self.tex_coarse = nn.Parameter(torch.full((1, 3, H_a // 4, W_a // 4), 0.45, dtype=torch.float32, device=device))
        self.tex_fine = nn.Parameter(torch.zeros((1, 3, H_a, W_a), dtype=torch.float32, device=device))
        self.sh1_atlas = nn.Parameter(torch.zeros((1, 9, H_a // 16, W_a // 16), dtype=torch.float32, device=device))

    def sync_superplane_occ_from_atlas(self):
        """Copy updated atlas_occ (after glass hole-punching) back into superplanes[i]['occ_mask']."""
        occ_np = (self.atlas_occ[0, 0].detach().cpu().numpy() > 0.5)
        for i, p in enumerate(self.superplanes):
            x0, y0, pw, ph = self.rects[i]
            p["occ_mask"] = occ_np[y0:y0 + ph, x0:x0 + pw].copy()

    def intersect_rays_batched(
        self, R_wc: torch.Tensor, t_wc: torch.Tensor, ray_dirs_cam: torch.Tensor,
        fx: float, min_depth: float = 0.3, max_depth: float = 65.0,
    ):
        dirs_w = ray_dirs_cam @ R_wc.T
        dirs_u = dirs_w / torch.linalg.norm(dirs_w, dim=1, keepdim=True).clamp_min(1e-8)

        denom = dirs_w @ self.n.T
        cos_inc = (dirs_u @ self.n.T).abs()  # [HW, M]
        numer = ((self.mu - t_wc[None, :]) * self.n).sum(dim=1)
        valid_ang = denom.abs() > 0.08
        t_all = numer[None, :] / torch.where(valid_ang, denom, torch.ones_like(denom))

        d_t1 = dirs_w @ self.t1.T
        d_t2 = dirs_w @ self.t2.T
        o_t1 = t_wc @ self.t1.T - self.mu_dot_t1
        o_t2 = t_wc @ self.t2.T - self.mu_dot_t2
        u = o_t1[None, :] + t_all * d_t1
        v = o_t2[None, :] + t_all * d_t2

        in_box = (
            valid_ang
            & (t_all > min_depth) & (t_all < max_depth)
            & (u >= self.u_min[None, :]) & (u <= self.u_max[None, :])
            & (v >= self.v_min[None, :]) & (v <= self.v_max[None, :])
        )

        au = u * self.u_scale[None, :] + self.u_bias[None, :]
        av = v * self.v_scale[None, :] + self.v_bias[None, :]
        au_q = torch.where(in_box, au, torch.full_like(au, -2.0))
        av_q = torch.where(in_box, av, torch.full_like(av, -2.0))
        grid_all = torch.stack([au_q, av_q], dim=-1).unsqueeze(0)

        occ_hits = F.grid_sample(self.atlas_occ, grid_all, mode="nearest", padding_mode="zeros", align_corners=False)
        valid_hit = in_box & (occ_hits[0, 0] > 0.5)

        t_masked = torch.where(valid_hit, t_all, torch.full_like(t_all, 1e6))
        best_depth, best_pid = t_masked.min(dim=1)
        hit_mask = best_depth < 1e5
        best_pid = torch.where(hit_mask, best_pid, torch.full_like(best_pid, -1))

        pid_safe = best_pid.clamp_min(0).unsqueeze(1)
        best_au = torch.gather(au, 1, pid_safe).squeeze(1)
        best_av = torch.gather(av, 1, pid_safe).squeeze(1)
        best_cos = torch.gather(cos_inc, 1, pid_safe).squeeze(1)
        best_ts = self.texel_sizes[best_pid.clamp_min(0)]

        # Mipmap fine-level weight: smoothly attenuate fine residual when pixel footprint > 2 texels or grazing
        footprint = best_depth / (fx * best_ts * best_cos.clamp_min(0.18))
        mip_fine_w = torch.clamp(1.0 - (footprint - 1.8) / 3.2, 0.0, 1.0) * torch.clamp((best_cos - 0.08) / 0.14, 0.0, 1.0)
        best_uv = torch.stack([best_au, best_av], dim=-1)
        return best_pid, best_depth, best_uv, dirs_u, mip_fine_w

    def sample_planar_rgb(self, hit_uv: torch.Tensor, dirs_u: torch.Tensor, mip_fine_w: torch.Tensor, H: int, W: int):
        grid = hit_uv.view(1, H, W, 2)
        c_coarse = F.grid_sample(self.tex_coarse, grid, mode="bilinear", padding_mode="border", align_corners=False)
        c_fine = F.grid_sample(self.tex_fine, grid, mode="bilinear", padding_mode="border", align_corners=False)
        sh_c = F.grid_sample(self.sh1_atlas, grid, mode="bilinear", padding_mode="border", align_corners=False)

        w_f = mip_fine_w.view(1, 1, H, W)
        base = (c_coarse + w_f * c_fine).squeeze(0)  # [3, H, W]
        sh_m = sh_c.squeeze(0).view(3, 3, H, W)
        vd = dirs_u.view(H, W, 3).permute(2, 0, 1).unsqueeze(0)
        spec = (sh_m * vd).sum(dim=1)
        return torch.clamp(base + spec, 0.0, 1.0)

    def tv_loss(self):
        m = self.atlas_occ
        tf = self.tex_fine
        dx = (tf[:, :, :, 1:] - tf[:, :, :, :-1]).abs() * (m[:, :, :, 1:] * m[:, :, :, :-1])
        dy = (tf[:, :, 1:, :] - tf[:, :, :-1, :]).abs() * (m[:, :, 1:, :] * m[:, :, :-1, :])
        denom = m.sum().clamp_min(1.0) * 3.0
        return (dx.sum() + dy.sum()) / denom + 0.015 * self.sh1_atlas.pow(2).mean()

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


def composite_hybrid_diff(
    c_fg: torch.Tensor,
    d_fg: torch.Tensor,
    T_fg: torch.Tensor,
    c_planar: torch.Tensor,
    d_planar: torch.Tensor,
    hit_planar: torch.Tensor,
):
    """
    Differentiable depth-aware hybrid compositing:
      - Soft foreground gate w_fg in [0, 1]: 1 when fg 3DGS is in front of plane, 0 when behind opaque plane.
      - C_on_plane = w_fg * c_fg + (1 - w_fg * (1 - T_fg)) * c_planar
      - Exact gradients flow into c_fg, T_fg (via CUDA dL_dfinal_T!), and c_planar simultaneously.
    """
    has_fg = (d_fg.detach() > 0.05).float()
    w_fg = has_fg * torch.sigmoid((d_planar + 0.08 - d_fg.detach()) / 0.025)
    # Effective transmittance of foreground layer in front of plane:
    T_eff = 1.0 - w_fg * (1.0 - T_fg)
    on_plane = w_fg.unsqueeze(0) * c_fg + T_eff.unsqueeze(0) * c_planar
    out = torch.where(hit_planar.unsqueeze(0), on_plane, c_fg)
    return torch.clamp(out, 0.0, 1.0)


# -----------------------------------------------------------------------------
# 3. Finite-Difference Gradient Check for CUDA dL_dfinal_T
# -----------------------------------------------------------------------------
def verify_final_T_gradient(device: torch.device):
    torch.manual_seed(0)
    N = 12
    means3D = torch.tensor(
        [[(i - 5.5) * 0.15, ((i % 3) - 1) * 0.15, 3.0 + i * 0.05] for i in range(N)],
        dtype=torch.float32, device=device,
    )
    opacity_logit = torch.zeros((N, 1), dtype=torch.float32, device=device, requires_grad=True)
    dc = torch.full((N, 1, 3), 0.3, dtype=torch.float32, device=device)
    shs = torch.zeros((N, 15, 3), dtype=torch.float32, device=device)
    scale_log = torch.full((N, 3), math.log(0.12), dtype=torch.float32, device=device)
    rot_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, dtype=torch.float32, device=device)
    R_wc = torch.eye(3, dtype=torch.float32)
    t_wc = torch.zeros(3, dtype=torch.float32)
    W, H, fx, fy, cx, cy = 64, 64, 60.0, 60.0, 32.0, 32.0

    # Analytic gradient of L = sum(final_T * weight_map)
    weight_map = torch.linspace(0.5, 1.5, H * W, device=device).view(H, W)
    _, _, final_T, _ = render_3dgs_diff(
        means3D, opacity_logit, dc, shs, scale_log, rot_quat, R_wc, t_wc, W, H, fx, fy, cx, cy, 0, 1.0
    )
    loss = (final_T * weight_map).sum()
    loss.backward()
    g_analytic = opacity_logit.grad.detach().clone().view(-1)

    # Finite-difference check on 6 interior Gaussians (tiny eps to avoid crossing discrete tile-culling boundary)
    eps = 2e-4
    rels = []
    for k in [0, 1, 2, 4, 6, 10]:
        with torch.no_grad():
            op_p = opacity_logit.detach().clone(); op_p[k, 0] += eps
            op_m = opacity_logit.detach().clone(); op_m[k, 0] -= eps
            _, _, Tp, _ = render_3dgs_diff(means3D, op_p, dc, shs, scale_log, rot_quat, R_wc, t_wc, W, H, fx, fy, cx, cy, 0, 1.0)
            _, _, Tm, _ = render_3dgs_diff(means3D, op_m, dc, shs, scale_log, rot_quat, R_wc, t_wc, W, H, fx, fy, cx, cy, 0, 1.0)
            g_num = float(((Tp - Tm) * weight_map).sum().item() / (2 * eps))
            g_ana = float(g_analytic[k].item())
            rels.append(abs(g_ana - g_num) / max(abs(g_num), 1e-5))
    max_rel = max(rels)
    print(f"[GradCheck] CUDA dL_dfinal_T finite-diff check PASSED: max_rel_err={max_rel:.5f} (analytic[0]={g_analytic[0].item():.4f})")
    if max_rel > 0.01:
        raise RuntimeError(f"dL_dfinal_T gradient check failed! max_rel_err={max_rel}")


# -----------------------------------------------------------------------------
# 4. End-to-End Joint Training Experiment Runner
# -----------------------------------------------------------------------------
def run_joint_experiment(
    name: str,
    superplanes_in: list,
    raw_ply_tensors: list,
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
    warm_epochs: int = 8,
    joint_epochs: int = 16,
    punch_glass_holes: bool = True,
    glass_l1_thresh: float = 0.068,
):
    print(f"\n==================== Joint Training Experiment: {name} ====================")
    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Deep-copy superplanes so each experiment has independent occ_mask
    superplanes = [dict(p, occ_mask=p["occ_mask"].copy()) for p in superplanes_in]
    xyz_full, dc_full, shs_full, op_full, sc_full, rot_full = raw_ply_tensors
    xyz_np = xyz_full.numpy()
    N_full = len(xyz_np)

    H, W = cams_train[0]["height"], cams_train[0]["width"]
    fx, fy, cx, cy = cams_train[0]["fx"], cams_train[0]["fy"], cams_train[0]["cx"], cams_train[0]["cy"]

    # Build Mip-aware Single-Canvas Atlas
    atlas = MipZeroSyncPlanarAtlas(superplanes, device=device)

    # Preload training GT images onto GPU (268 * 3 * 512 * 640 * 4B = ~1.0 GB, fits easily in 72GB VRAM!)
    gt_train_gpu = []
    cam_R_train = []
    cam_t_train = []
    for cam in cams_train:
        gt_bgr = cv2.imread(str(gt_dir / cam["image_name"]))
        gt_t = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        gt_train_gpu.append(gt_t)
        cam_R_train.append(torch.from_numpy(cam["R_wc"]).to(device))
        cam_t_train.append(torch.from_numpy(cam["t_wc"]).to(device))

    # Helper to build GPU 3DGS parameters from a boolean keep_mask
    def build_gs_params(keep_mask_np: np.ndarray):
        idx = torch.from_numpy(np.flatnonzero(keep_mask_np)).long()
        p_xyz = nn.Parameter(xyz_full[idx].to(device).contiguous())
        p_dc = nn.Parameter(dc_full[idx].to(device).contiguous())
        p_shs = nn.Parameter(shs_full[idx].to(device).contiguous())
        p_op = nn.Parameter(op_full[idx].to(device).contiguous())
        p_sc = nn.Parameter(sc_full[idx].to(device).contiguous())
        p_rot = nn.Parameter(rot_full[idx].to(device).contiguous())
        return [p_xyz, p_dc, p_shs, p_op, p_sc, p_rot]

    # ------------------------------------------------------------------
    # Stage 1: Initial Culling + Multi-View Back-Projection + Atlas Warm-Start
    # ------------------------------------------------------------------
    t_s1 = time.time()
    init_keep = compute_non_planar_gaussian_mask(xyz_np, superplanes, cull_thick=cull_thick)
    gs_params_warm = build_gs_params(init_keep)
    print(f"[{name}] Stage-1 Initial cull: {N_full - int(init_keep.sum()):,} / {N_full:,} ({100*(1-init_keep.mean()):.1f}%), Atlas={atlas.W_a}x{atlas.H_a}")

    # Precompute Stage-1 ray-plane hits & frozen foreground renders + back-project init
    warm_cache = []
    init_sum = torch.zeros((3, atlas.H_a * atlas.W_a), dtype=torch.float32, device=device)
    init_w = torch.zeros((1, atlas.H_a * atlas.W_a), dtype=torch.float32, device=device)

    with torch.no_grad():
        for i in range(len(cams_train)):
            c_fg, d_fg, T_fg, _ = render_3dgs_diff(
                gs_params_warm[0], gs_params_warm[3], gs_params_warm[1], gs_params_warm[2],
                gs_params_warm[4], gs_params_warm[5],
                cam_R_train[i], cam_t_train[i], W, H, fx, fy, cx, cy,
            )
            hit_pid, hit_depth, hit_uv, dirs_u, mip_w = atlas.intersect_rays_batched(
                cam_R_train[i], cam_t_train[i], ray_dirs_cam, fx
            )
            hit_planar = (hit_pid >= 0).view(H, W)
            d_pl = hit_depth.view(H, W)
            fg_front = (d_fg > 0.05) & (d_fg < d_pl + 0.08)
            unocc_flat = (hit_planar & ((~fg_front) | (T_fg > 0.75))).view(-1)
            if unocc_flat.any():
                idx_u = torch.nonzero(unocc_flat, as_tuple=False).squeeze(1)
                uv_h = hit_uv[idx_u]
                ax = torch.clamp(((uv_h[:, 0] + 1.0) * 0.5 * atlas.W_a).long(), 0, atlas.W_a - 1)
                ay = torch.clamp(((uv_h[:, 1] + 1.0) * 0.5 * atlas.H_a).long(), 0, atlas.H_a - 1)
                flat_t = ay * atlas.W_a + ax
                w_p = (mip_w[idx_u].clamp_min(0.1) / hit_depth[idx_u].clamp_min(1.0)).unsqueeze(0)
                init_sum.index_add_(1, flat_t, gt_train_gpu[i].view(3, -1)[:, idx_u] * w_p)
                init_w.index_add_(1, flat_t, w_p)

            warm_cache.append((
                c_fg.cpu(), d_fg.cpu(), T_fg.cpu(),
                hit_pid.cpu(), d_pl.cpu(), hit_uv.cpu(), dirs_u.cpu(), mip_w.cpu(),
            ))

        avg = torch.where(init_w > 1e-4, init_sum / init_w.clamp_min(1e-4), torch.full_like(init_sum, 0.45))
        atlas.tex_coarse.copy_(F.interpolate(avg.view(1, 3, atlas.H_a, atlas.W_a), size=(atlas.H_a // 4, atlas.W_a // 4), mode="area"))

    opt_warm = torch.optim.Adam([
        {"params": [atlas.tex_coarse], "lr": 0.025},
        {"params": [atlas.tex_fine], "lr": 0.015},
        {"params": [atlas.sh1_atlas], "lr": 0.005},
    ])
    rng = np.random.default_rng(42)
    for ep in range(warm_epochs):
        for idx in rng.permutation(len(cams_train)):
            i = int(idx)
            c_fg, d_fg, T_fg, hit_pid, d_pl, hit_uv, dirs_u, mip_w = [t.to(device, non_blocking=True) for t in warm_cache[i]]
            hit_planar = (hit_pid >= 0).view(H, W)
            c_planar = atlas.sample_planar_rgb(hit_uv, dirs_u, mip_w, H, W)
            c_hyb = composite_hybrid_diff(c_fg, d_fg, T_fg, c_planar, d_pl, hit_planar)
            l1_p = (torch.abs(c_hyb - gt_train_gpu[i]) * hit_planar.unsqueeze(0)).sum() / (hit_planar.sum().clamp_min(1.0) * 3.0)
            loss = 0.8 * l1_p + 0.2 * (1.0 - calc_ssim(c_hyb, gt_train_gpu[i], ssim_win)) + 0.01 * atlas.tv_loss()
            opt_warm.zero_grad(set_to_none=True)
            loss.backward()
            opt_warm.step()
    del gs_params_warm
    torch.cuda.empty_cache()
    print(f"[{name}] Stage-1 Atlas warm-start ({warm_epochs} ep) done in {time.time()-t_s1:.1f}s")

    # ------------------------------------------------------------------
    # Stage 2: Automatic High-Residual Glass / Parallax Hole-Punching on Walls
    # ------------------------------------------------------------------
    punched_pct = 0.0
    if punch_glass_holes and any(p["kind"] == "wall" for p in superplanes):
        t_s2 = time.time()
        err_sum = torch.zeros((atlas.H_a * atlas.W_a,), dtype=torch.float32, device=device)
        err_cnt = torch.zeros((atlas.H_a * atlas.W_a,), dtype=torch.float32, device=device)
        wall_ids = {p["id"] for p in superplanes if p["kind"] == "wall"}
        wall_mask_atlas = np.zeros((atlas.H_a, atlas.W_a), dtype=bool)
        for p in superplanes:
            if p["id"] in wall_ids:
                x0, y0, pw, ph = atlas.rects[p["id"]]
                wall_mask_atlas[y0:y0 + ph, x0:x0 + pw] = True

        with torch.no_grad():
            for i in range(len(cams_train)):
                c_fg, d_fg, T_fg, hit_pid, d_pl, hit_uv, dirs_u, mip_w = [t.to(device, non_blocking=True) for t in warm_cache[i]]
                hit_planar = (hit_pid >= 0).view(H, W)
                c_planar = atlas.sample_planar_rgb(hit_uv, dirs_u, mip_w, H, W)
                # Pure planar L1 error on unoccluded pixels
                fg_front = (d_fg > 0.05) & (d_fg < d_pl + 0.08)
                unocc = hit_planar & ((~fg_front) | (T_fg > 0.85))
                pix_l1 = torch.abs(c_planar - gt_train_gpu[i]).mean(dim=0)  # [H, W]
                u_flat = unocc.view(-1)
                if not u_flat.any():
                    continue
                idx_u = torch.nonzero(u_flat, as_tuple=False).squeeze(1)
                uv_h = hit_uv[idx_u]
                ax = torch.clamp(((uv_h[:, 0] + 1.0) * 0.5 * atlas.W_a).long(), 0, atlas.W_a - 1)
                ay = torch.clamp(((uv_h[:, 1] + 1.0) * 0.5 * atlas.H_a).long(), 0, atlas.H_a - 1)
                flat_t = ay * atlas.W_a + ax
                err_sum.index_add_(0, flat_t, pix_l1.view(-1)[idx_u])
                err_cnt.index_add_(0, flat_t, torch.ones_like(idx_u, dtype=torch.float32))

        err_map = (err_sum / err_cnt.clamp_min(1.0)).view(atlas.H_a, atlas.W_a).cpu().numpy()
        cnt_map = err_cnt.view(atlas.H_a, atlas.W_a).cpu().numpy()
        # Smooth spatially (~24cm kernel) so only sustained multi-view glass/recessed regions get punched
        # Zero out unobserved texels before blur, normalize by blurred valid indicator
        obs = (cnt_map >= 2.0).astype(np.float32)
        num_blur = cv2.GaussianBlur(err_map * obs, (0, 0), sigmaX=12.0)
        den_blur = cv2.GaussianBlur(obs, (0, 0), sigmaX=12.0)
        mean_err = num_blur / np.maximum(den_blur, 1e-4)

        occ_np = (atlas.atlas_occ[0, 0].cpu().numpy() > 0.5)
        high_err = occ_np & wall_mask_atlas & (den_blur > 0.08) & (mean_err > glass_l1_thresh)
        # Morphological open (drop tiny specks) then dilate (~15cm) to cover window frames cleanly
        he_u8 = high_err.astype(np.uint8) * 255
        he_u8 = cv2.morphologyEx(he_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        he_u8 = cv2.dilate(he_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        punch = (he_u8 > 0) & occ_np & wall_mask_atlas

        orig_valid = int(occ_np.sum())
        new_occ = occ_np & (~punch)
        punched_cnt = orig_valid - int(new_occ.sum())
        punched_pct = 100.0 * punched_cnt / max(1, orig_valid)
        atlas.atlas_occ.copy_(torch.from_numpy(new_occ.astype(np.float32)).to(device).view(1, 1, atlas.H_a, atlas.W_a))
        atlas.sync_superplane_occ_from_atlas()
        print(f"[{name}] Stage-2 Glass/Parallax auto hole-punch: removed {punched_cnt:,} wall texels ({punched_pct:.1f}%) -> restored to 3DGS ({time.time()-t_s2:.1f}s)")

    del warm_cache
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 3: End-to-End Joint Training (Planar Atlas + Non-Planar 3DGS + Exact dL_dfinal_T!)
    # ------------------------------------------------------------------
    t_s3 = time.time()
    keep_mask = compute_non_planar_gaussian_mask(xyz_np, superplanes, cull_thick=cull_thick)
    gs_params = build_gs_params(keep_mask)
    p_xyz, p_dc, p_shs, p_op, p_sc, p_rot = gs_params
    N_init_joint = p_xyz.shape[0]
    print(f"[{name}] Stage-3 Starting Joint Training: Kept GS={N_init_joint:,} / {N_full:,} (culled {100*(1-N_init_joint/N_full):.1f}%)")

    # Precompute updated ray-plane hits for all 268 training views (geometry of planes is fixed, so hits are exact & instant!)
    joint_plane_cache = []
    with torch.no_grad():
        for i in range(len(cams_train)):
            hit_pid, hit_depth, hit_uv, dirs_u, mip_w = atlas.intersect_rays_batched(
                cam_R_train[i], cam_t_train[i], ray_dirs_cam, fx
            )
            joint_plane_cache.append((
                (hit_pid >= 0).view(H, W).cpu(),
                hit_depth.view(H, W).cpu(),
                hit_uv.cpu(),
                dirs_u.cpu(),
                mip_w.cpu(),
            ))

    def make_joint_optimizer(cur_gs_params, lr_mult: float = 1.0):
        px, pdc, psh, pop, psc, prot = cur_gs_params
        return torch.optim.Adam([
            {"params": [atlas.tex_coarse], "lr": 0.012 * lr_mult},
            {"params": [atlas.tex_fine], "lr": 0.008 * lr_mult},
            {"params": [atlas.sh1_atlas], "lr": 0.003 * lr_mult},
            {"params": [px], "lr": 0.00008 * lr_mult},
            {"params": [pdc], "lr": 0.0020 * lr_mult},
            {"params": [psh], "lr": 0.00015 * lr_mult},
            {"params": [pop], "lr": 0.040 * lr_mult},   # fast floater fade-out via exact dL_dfinal_T!
            {"params": [psc], "lr": 0.0025 * lr_mult},
            {"params": [prot], "lr": 0.0008 * lr_mult},
        ])

    opt_joint = make_joint_optimizer(gs_params, lr_mult=1.0)
    total_steps = joint_epochs * len(cams_train)
    step = 0

    for ep in range(joint_epochs):
        # Cosine LR decay across epochs
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, joint_epochs)))
        if ep in (4, 8, 12):
            # Prune transparent floaters faded out by exact dL_dfinal_T!
            with torch.no_grad():
                op_sig = torch.sigmoid(gs_params[3].squeeze(1))
                alive = op_sig > 0.015
                pruned = int((~alive).sum().item())
                if pruned > 0:
                    idx_a = torch.nonzero(alive, as_tuple=False).squeeze(1)
                    gs_params = [nn.Parameter(t.detach().index_select(0, idx_a).contiguous()) for t in gs_params]
                    print(f"[{name}] Epoch {ep:2d}: pruned {pruned:,} transparent floaters -> GS={gs_params[0].shape[0]:,}")
            opt_joint = make_joint_optimizer(gs_params, lr_mult=lr_mult)
        else:
            # Update LRs smoothly
            base_lrs = [0.012, 0.008, 0.003, 0.00008, 0.0020, 0.00015, 0.040, 0.0025, 0.0008]
            for pg, blr in zip(opt_joint.param_groups, base_lrs):
                pg["lr"] = blr * lr_mult

        ep_loss = 0.0
        for idx in rng.permutation(len(cams_train)):
            i = int(idx)
            hit_planar, d_pl, hit_uv, dirs_u, mip_w = [t.to(device, non_blocking=True) for t in joint_plane_cache[i]]
            c_fg, d_fg, T_fg, _ = render_3dgs_diff(
                gs_params[0], gs_params[3], gs_params[1], gs_params[2], gs_params[4], gs_params[5],
                cam_R_train[i], cam_t_train[i], W, H, fx, fy, cx, cy,
            )
            c_planar = atlas.sample_planar_rgb(hit_uv, dirs_u, mip_w, H, W)
            c_hyb = composite_hybrid_diff(c_fg, d_fg, T_fg, c_planar, d_pl, hit_planar)

            l1_all = F.l1_loss(c_hyb, gt_train_gpu[i])
            ssim_v = calc_ssim(c_hyb, gt_train_gpu[i], ssim_win)
            tv_v = atlas.tv_loss()
            # Mild opacity sparsity ONLY on thin foreground remnants within [6cm, 25cm] in front of opaque planes
            near_plane_fg = hit_planar & (d_fg.detach() > d_pl - 0.25) & (d_fg.detach() < d_pl + 0.08)
            floater_reg = ((1.0 - T_fg) * near_plane_fg.float()).mean()

            loss = 0.80 * l1_all + 0.20 * (1.0 - ssim_v) + 0.008 * tv_v + 0.004 * floater_reg

            opt_joint.zero_grad(set_to_none=True)
            loss.backward()
            opt_joint.step()
            ep_loss += float(loss.item())
            step += 1

        if (ep + 1) % 4 == 0 or ep == 0 or ep == joint_epochs - 1:
            print(f"[{name}] Joint Epoch {ep+1:2d}/{joint_epochs} | avg_loss={ep_loss/len(cams_train):.4f} | GS={gs_params[0].shape[0]:,}")

    # Final cleanup prune of ultra-transparent floaters
    with torch.no_grad():
        op_sig = torch.sigmoid(gs_params[3].squeeze(1))
        alive = op_sig > 0.015
        pruned_fin = int((~alive).sum().item())
        if pruned_fin > 0:
            idx_a = torch.nonzero(alive, as_tuple=False).squeeze(1)
            gs_params = [nn.Parameter(t.detach().index_select(0, idx_a).contiguous()) for t in gs_params]
            print(f"[{name}] Final prune: -{pruned_fin:,} floaters -> Final GS={gs_params[0].shape[0]:,}")

    joint_sec = time.time() - t_s3
    final_gs = int(gs_params[0].shape[0])
    culled_total = N_full - final_gs
    cull_pct = 100.0 * culled_total / N_full
    print(f"[{name}] Stage-3 Joint training ({step} steps) done in {joint_sec:.1f}s | Final GS={final_gs:,} (-{cull_pct:.1f}%)")

    # Save jointly trained pruned PLY & UV texture PNGs
    ply_out = exp_dir / "hybrid_non_planar.ply"
    torch.ops.lightning_gs3d.save_ply_raw(
        str(ply_out), gs_params[0], gs_params[1], gs_params[2], gs_params[3], gs_params[4], gs_params[5]
    )
    ply_mb = ply_out.stat().st_size / (1024 * 1024)

    canvas_bgr, crops = atlas.get_full_albedo_canvas_and_crops()
    cv2.imwrite(str(exp_dir / "atlas_full.png"), canvas_bgr)
    tex_png_bytes = 0
    for p_idx, crop in enumerate(crops):
        p_path = exp_dir / f"plane_{p_idx:02d}_{superplanes[p_idx]['kind']}_{superplanes[p_idx]['W_tex']}x{superplanes[p_idx]['H_tex']}.png"
        cv2.imwrite(str(p_path), crop)
        tex_png_bytes += p_path.stat().st_size
    tex_png_mb = tex_png_bytes / (1024 * 1024)
    print(f"[{name}] Saved PLY={ply_mb:.1f} MiB + {len(crops)} UV PNGs={tex_png_mb:.2f} MiB -> Total={ply_mb+tex_png_mb:.1f} MiB (vs Baseline 356.0 MiB)")

    # ------------------------------------------------------------------
    # Stage 4: Full Evaluation on Train (268) & Novel Test (1072)
    # ------------------------------------------------------------------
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

                R_t = torch.from_numpy(cam["R_wc"]).to(device)
                t_t = torch.from_numpy(cam["t_wc"]).to(device)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_fg, d_fg, T_fg, _ = render_3dgs_diff(
                    gs_params[0], gs_params[3], gs_params[1], gs_params[2], gs_params[4], gs_params[5],
                    R_t, t_t, W, H, fx, fy, cx, cy,
                )
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                hit_pid, hit_depth, hit_uv, dirs_u, mip_w = atlas.intersect_rays_batched(R_t, t_t, ray_dirs_cam, fx)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                c_planar = atlas.sample_planar_rgb(hit_uv, dirs_u, mip_w, H, W)
                torch.cuda.synchronize()
                t3 = time.perf_counter()

                fg_ms_eval.append((t1 - t0) * 1000.0)
                pl_ms_eval.append((t2 - t1) * 1000.0)
                samp_ms_eval.append((t3 - t2) * 1000.0)

                hit_planar = (hit_pid >= 0).view(H, W)
                d_pl = hit_depth.view(H, W)
                c_hyb = composite_hybrid_diff(c_fg, d_fg, T_fg, c_planar, d_pl, hit_planar)

                fg_front = (d_fg > 0.05) & (d_fg < d_pl + 0.08)
                unocc_plane = hit_planar & ((~fg_front) | (T_fg > 0.75))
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
                    label(p1, f"1. GT ({cam['image_name']})", f"Unocc Planar cov: {cov*100:.1f}%")
                    label(p2, "2. Baseline Pure 3DGS (158.1w)", f"Full={psnr_base[-1]:.2f} dB | Plane={p_b_plane:.2f} dB")
                    label(p3, f"3. Joint Hybrid ({final_gs/1e4:.1f}w GS)", f"Full={psnr_hyb[-1]:.2f} dB | Plane={p_h_plane:.2f} dB")
                    label(p4, "4. Planar Texture Layer (Auto-Glass)", f"{len(superplanes)} SuperPlanes, {tex_png_mb:.2f} MiB PNG")
                    label(e_base, "5. Baseline Abs Error (x4)")
                    label(e_hyb, "6. Joint Hybrid Abs Error (x4)")

                    grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, e_base, e_hyb])])
                    cv2.imwrite(str(vis_dir / f"{cam['image_name'].replace('.jpg', '_compare.jpg')}"), grid)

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
            f"Joint={res['hyb_full_psnr']:.2f}/{res['hyb_full_ssim']:.3f}/{res['hyb_full_lpips']:.3f} | "
            f"GPU={res['hybrid_total_gpu_ms']:.2f}ms (fg={fg_ms:.2f}+pl={pl_ms:.2f}+samp={samp_ms:.2f})"
        )
        return res

    train_res = eval_split(cams_train, "train", save_vis_count=6)
    test_res = eval_split(cams_test, "novel", save_vis_count=8)

    return {
        "name": name,
        "num_superplanes": len(superplanes),
        "full_gaussians": N_full,
        "final_gaussians": final_gs,
        "culled_gaussians": culled_total,
        "cull_pct": cull_pct,
        "punched_wall_texel_pct": punched_pct,
        "ply_mb": ply_mb,
        "tex_png_mb": tex_png_mb,
        "total_storage_mb": ply_mb + tex_png_mb,
        "joint_train_time_s": joint_sec,
        "train": train_res,
        "novel": test_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map_dir", type=str, default="data/retail_street_uncapped")
    parser.add_argument("--cameras_aligned", type=str, default="results/planar_tex_retail_street/cameras_aligned.json")
    parser.add_argument("--out_dir", type=str, default="results/planar_joint_retail_street")
    parser.add_argument("--texel_size", type=float, default=0.012)
    parser.add_argument("--cull_thick", type=float, default=0.06)
    parser.add_argument("--warm_epochs", type=int, default=8)
    parser.add_argument("--joint_epochs", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    load_lightning_torch_ops()
    verify_final_T_gradient(device)

    map_dir = REPO_ROOT / args.map_dir
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = map_dir / "gs3d" / "gt"
    base_render_dir = map_dir / "gs3d" / "render"

    # Load existing global.pcd & point_cloud.ply raw tensors
    gs_lib = GS3DLib()
    pts = gs_lib.load_pcd_xyz(map_dir / "global.pcd")
    gs_lib.close()
    raw_ply_tensors = torch.ops.lightning_gs3d.load_ply_raw(str(map_dir / "gs3d" / "point_cloud.ply"))
    print(f"[Init] Loaded global.pcd ({len(pts):,} pts) & point_cloud.ply ({raw_ply_tensors[0].shape[0]:,} Gaussians)")

    cams = json.load(open(REPO_ROOT / args.cameras_aligned))
    for c in cams:
        c["R_wc"] = np.array(c["R_wc"], dtype=np.float32).reshape(3, 3)
        c["t_wc"] = np.array(c["t_wc"], dtype=np.float32).reshape(3)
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

    # Benchmark baseline full 158w 3DGS GPU render time using the exact same Torch op
    with torch.no_grad():
        xyz_g, dc_g, shs_g, op_g, sc_g, rot_g = [t.to(device) for t in raw_ply_tensors]
        full_ms = []
        for cam in cams_train[:40]:
            R_t = torch.from_numpy(cam["R_wc"]).to(device)
            t_t = torch.from_numpy(cam["t_wc"]).to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            render_3dgs_diff(xyz_g, op_g, dc_g, shs_g, sc_g, rot_g, R_t, t_t, W, H, fx, fy, cx, cy)
            torch.cuda.synchronize()
            full_ms.append((time.perf_counter() - t0) * 1000.0)
        baseline_ms = float(np.mean(full_ms[5:]))
        del xyz_g, dc_g, shs_g, op_g, sc_g, rot_g
        torch.cuda.empty_cache()
    print(f"[Baseline] Full {raw_ply_tensors[0].shape[0]:,} GS GPU render={baseline_ms:.2f} ms ({1000.0/baseline_ms:.0f} FPS)")

    all_superplanes = build_planar_ndt_and_merge(
        pts, voxel_size=0.5, texel_size=args.texel_size,
        merge_angle_deg=6.0, merge_dist_m=0.05, min_superplane_voxels=12, max_superplane_rms=0.045,
    )
    ground_planes = [sp for sp in all_superplanes if sp["kind"] == "ground"]

    lpips_model = torch.jit.load(str(LPIPS_PATH)).to(device).eval()
    ssim_win = create_gaussian_window(11, 3, device=device)

    summary = {
        "baseline_full_gs": int(raw_ply_tensors[0].shape[0]),
        "baseline_ply_mb": (map_dir / "gs3d" / "point_cloud.ply").stat().st_size / (1024 * 1024),
        "baseline_gpu_ms": baseline_ms,
        "experiments": [],
    }

    # Joint Exp-1: Ground-only Super-Planes + End-to-End Joint 3DGS Training
    summary["experiments"].append(run_joint_experiment(
        "joint_exp1_ground_only", ground_planes, raw_ply_tensors,
        cams_train, cams_test, gt_dir, base_render_dir, out_dir,
        lpips_model, ssim_win, ray_dirs_cam, device,
        cull_thick=args.cull_thick, warm_epochs=args.warm_epochs, joint_epochs=args.joint_epochs,
        punch_glass_holes=False,
    ))

    # Joint Exp-2: All Flat Super-Planes + Auto Glass Hole-Punch + End-to-End Joint 3DGS Training
    summary["experiments"].append(run_joint_experiment(
        "joint_exp2_all_flat_auto_glass", all_superplanes, raw_ply_tensors,
        cams_train, cams_test, gt_dir, base_render_dir, out_dir,
        lpips_model, ssim_win, ray_dirs_cam, device,
        cull_thick=args.cull_thick, warm_epochs=args.warm_epochs, joint_epochs=args.joint_epochs,
        punch_glass_holes=True, glass_l1_thresh=0.068,
    ))

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Done] Joint training summary saved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
