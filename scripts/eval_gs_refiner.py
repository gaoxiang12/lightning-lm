#!/usr/bin/env python3
"""
Route-1 (DLSS-style lightweight 2D neural refiner) comprehensive feasibility evaluator for 3DGS.
Strictly matches C++ evaluation metrics in src/core/gs3d/loss_utils.h & gaussian.cpp
(PSNR, SSIM with 11x11 Gaussian sigma=1.5, TorchScript lpips_alex.pt), plus:
1. Oracle error decomposition (exposure shift vs 1-2px pose misalignment)
2. Full-res 1:1 refinement (Per-Scene & Cross-Scene Same-Camera Zero-Shot)
3. Input modality ablation (RGB vs RGBD vs Causal Temporal RGB vs Causal Temporal RGBD)
4. True DLSS 2x Super-Resolution benchmark (320x256 -> 640x512, Cross-Scene Zero-Shot)
5. Real-time inference speed benchmark (640x512, FP32 & BF16)

Zero Test-GT leakage guaranteed across all modes.
"""

import argparse
import concurrent.futures
import json
import os
import re
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.path.join(WORKSPACE_ROOT, "data")
LPIPS_PATH = os.path.join(WORKSPACE_ROOT, "src/core/gs3d/lpips/lpips_alex.pt")

SCENE_GROUP = {
    "cbd_building_01_15k": "cbd_building_01",
    "retail_street_15k": "retail_street",
    "retail_street_uncapped": "retail_street",
    "uosm_uf01d_15k": "uosm_uf01d",
}
CAMERA_DOMAIN = {
    "cbd_building_01_15k": "fastlivo2",
    "retail_street_15k": "fastlivo2",
    "retail_street_uncapped": "fastlivo2",
    "uosm_uf01d_15k": "uosm",
}
ALL_SCENES = list(SCENE_GROUP.keys())


# ---------------------------------------------------------------------------
# Exact metrics matching src/core/gs3d/loss_utils.h
# ---------------------------------------------------------------------------

def _gaussian_1d(window_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def create_ssim_window(window_size: int = 11, channel: int = 3, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    w1d = _gaussian_1d(window_size, 1.5, device).unsqueeze(1)
    w2d = (w1d @ w1d.t()).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channel, 1, window_size, window_size).contiguous()


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    c = img1.shape[1]
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=c)
    mu2 = F.conv2d(img2, window, padding=pad, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    mse = ((img1 - img2) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


# ---------------------------------------------------------------------------
# Fast JET colormap inversion -> normalized depth uint8 [0..255]
# ---------------------------------------------------------------------------

def invert_jet_batch(bgr_uint8_list: List[np.ndarray], device: torch.device) -> List[np.ndarray]:
    lut_np = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_JET).reshape(256, 3)
    lut = torch.from_numpy(lut_np.astype(np.float32)).to(device)
    c_norm = (lut * lut).sum(dim=1).unsqueeze(0)
    out = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(bgr_uint8_list), bs):
            chunk = np.stack(bgr_uint8_list[i : i + bs], axis=0)
            t = torch.from_numpy(chunk).to(device=device, dtype=torch.float32)
            b, h, w, _ = t.shape
            flat = t.reshape(-1, 3)
            res = torch.empty(flat.shape[0], dtype=torch.uint8, device=device)
            step = 512 * 640 * 8
            for s in range(0, flat.shape[0], step):
                sub = flat[s : s + step]
                dist = (sub * sub).sum(dim=1, keepdim=True) + c_norm - 2.0 * (sub @ lut.t())
                res[s : s + step] = dist.argmin(dim=1).to(torch.uint8)
            res_np = res.reshape(b, h, w).cpu().numpy()
            for j in range(b):
                out.append(res_np[j])
    return out


# ---------------------------------------------------------------------------
# Scene Data Loader (multithreaded disk I/O + uint8 RAM cache)
# ---------------------------------------------------------------------------

class SceneData:
    def __init__(self, scene_name: str, load_depth: bool, device: torch.device):
        self.name = scene_name
        self.group = SCENE_GROUP[scene_name]
        self.domain = CAMERA_DOMAIN[scene_name]
        base = os.path.join(DATA_ROOT, scene_name, "gs3d")
        render_dir = os.path.join(base, "render")
        gt_dir = os.path.join(base, "gt")
        depth_dir = os.path.join(base, "render_depth")

        pat = re.compile(r"^(train|test)_(\d+)\.jpg$")
        entries = []
        for fn in os.listdir(render_dir):
            m = pat.match(fn)
            if not m:
                continue
            entries.append((int(m.group(2)), m.group(1), fn))
        entries.sort(key=lambda x: x[0])

        def _read_one(item):
            fid, split, fn = item
            r = cv2.imread(os.path.join(render_dir, fn), cv2.IMREAD_COLOR)
            g = cv2.imread(os.path.join(gt_dir, fn), cv2.IMREAD_COLOR)
            d = cv2.imread(os.path.join(depth_dir, fn), cv2.IMREAD_COLOR) if load_depth else None
            if r is None or g is None:
                return None
            return (fid, split, fn, cv2.cvtColor(r, cv2.COLOR_BGR2RGB), cv2.cvtColor(g, cv2.COLOR_BGR2RGB), d)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            loaded = list(ex.map(_read_one, entries))

        self.frame_ids: List[int] = []
        self.splits: List[str] = []
        self.filenames: List[str] = []
        self.renders: List[np.ndarray] = []
        self.renders_lr2x: List[np.ndarray] = []  # 2x downsampled -> bicubic upsampled (simulates 1/4-pixel rasterization)
        self.gts: List[np.ndarray] = []
        depth_bgrs: List[np.ndarray] = []

        for item in loaded:
            if item is None:
                continue
            fid, split, fn, r, g, d = item
            self.frame_ids.append(fid)
            self.splits.append(split)
            self.filenames.append(fn)
            self.renders.append(r)
            h, w = r.shape[:2]
            lr = cv2.resize(r, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
            self.renders_lr2x.append(up)
            self.gts.append(g)
            if load_depth:
                depth_bgrs.append(d)

        self.depths: Optional[List[np.ndarray]] = invert_jet_batch(depth_bgrs, device) if load_depth else None
        self.depths_lr2x: Optional[List[np.ndarray]] = None
        if self.depths is not None:
            self.depths_lr2x = []
            for dm in self.depths:
                h, w = dm.shape[:2]
                dlr = cv2.resize(dm, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                self.depths_lr2x.append(cv2.resize(dlr, (w, h), interpolation=cv2.INTER_LINEAR))

        self.train_indices = [i for i, s in enumerate(self.splits) if s == "train"]
        self.test_indices = [i for i, s in enumerate(self.splits) if s == "test"]
        self.H, self.W = self.renders[0].shape[:2]

    def get_input_np(
        self, idx: int, input_mode: str, crop: Optional[Tuple[int, int, int]] = None, lr2x: bool = False
    ) -> np.ndarray:
        rgb_src = self.renders_lr2x if lr2x else self.renders
        dep_src = self.depths_lr2x if lr2x else self.depths

        def _rgb(k: int) -> np.ndarray:
            k = max(0, min(len(rgb_src) - 1, k))
            arr = rgb_src[k]
            if crop is not None:
                y0, x0, ps = crop
                arr = arr[y0 : y0 + ps, x0 : x0 + ps]
            return arr.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0)

        def _depth(k: int) -> np.ndarray:
            k = max(0, min(len(dep_src) - 1, k))
            arr = dep_src[k]
            if crop is not None:
                y0, x0, ps = crop
                arr = arr[y0 : y0 + ps, x0 : x0 + ps]
            return arr.astype(np.float32)[None, :, :] * (1.0 / 255.0)

        if input_mode == "rgb":
            return _rgb(idx)
        elif input_mode == "rgbd":
            return np.concatenate([_rgb(idx), _depth(idx)], axis=0)
        elif input_mode == "temporal_rgb":
            return np.concatenate([_rgb(idx - 2), _rgb(idx - 1), _rgb(idx)], axis=0)
        elif input_mode == "temporal_rgbd":
            return np.concatenate(
                [_rgb(idx - 2), _depth(idx - 2), _rgb(idx - 1), _depth(idx - 1), _rgb(idx), _depth(idx)], axis=0
            )
        else:
            raise ValueError(f"Unknown input_mode: {input_mode}")

    def get_gt_np(self, idx: int, crop: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
        arr = self.gts[idx]
        if crop is not None:
            y0, x0, ps = crop
            arr = arr[y0 : y0 + ps, x0 : x0 + ps]
        return arr.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0)


def get_in_channels(input_mode: str) -> int:
    return {"rgb": 3, "rgbd": 4, "temporal_rgb": 9, "temporal_rgbd": 12}[input_mode]


# ---------------------------------------------------------------------------
# Rock-Solid DLSS-style Residual U-Net (GroupNorm + 0.1 ResScale + Bilinear+Conv)
# ---------------------------------------------------------------------------

class StableResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.net(x)


class StableGSRefiner(nn.Module):
    """
    Numerically rock-solid, BatchNorm-free, Checkerboard-free Residual U-Net (~0.71M params).
    """
    def __init__(self, input_mode: str = "rgb", width: int = 32):
        super().__init__()
        self.input_mode = input_mode
        in_ch = get_in_channels(input_mode)
        if input_mode in ("rgb", "rgbd"):
            self.rgb_slice = slice(0, 3)
        elif input_mode == "temporal_rgb":
            self.rgb_slice = slice(6, 9)
        elif input_mode == "temporal_rgbd":
            self.rgb_slice = slice(8, 11)

        c1, c2, c3 = width, width * 2, width * 4
        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.e1 = StableResBlock(c1)
        self.d1 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1), StableResBlock(c2))
        self.d2 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1), StableResBlock(c3))
        self.u2 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, padding=1), StableResBlock(c2))
        self.u1 = nn.Sequential(nn.Conv2d(c2 + c1, c1, 3, padding=1), StableResBlock(c1))
        self.out = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_rgb = x[:, self.rgb_slice]
        f1 = self.e1(self.stem(x))
        f2 = self.d1(f1)
        f3 = self.d2(f2)
        g2 = self.u2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        g1 = self.u1(torch.cat([F.interpolate(g2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        return base_rgb + self.out(g1)


# ---------------------------------------------------------------------------
# Dataset, Training, Evaluation, Oracle Diagnosis & Speed Benchmark
# ---------------------------------------------------------------------------

class PatchDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        samples: List[Tuple[SceneData, int]],
        input_mode: str,
        patch_size: int = 256,
        augment: bool = True,
        lr2x: bool = False,
    ):
        self.samples = samples
        self.input_mode = input_mode
        self.patch_size = patch_size
        self.augment = augment
        self.lr2x = lr2x

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        scene, idx = self.samples[i]
        ps = self.patch_size
        crop = None
        if ps > 0 and (scene.H > ps or scene.W > ps):
            y0 = np.random.randint(0, scene.H - ps + 1)
            x0 = np.random.randint(0, scene.W - ps + 1)
            crop = (y0, x0, ps)
        inp = scene.get_input_np(idx, self.input_mode, crop=crop, lr2x=self.lr2x)
        gt = scene.get_gt_np(idx, crop=crop)
        if self.augment and np.random.rand() < 0.5:
            inp = inp[:, :, ::-1].copy()
            gt = gt[:, :, ::-1].copy()
        return torch.from_numpy(inp), torch.from_numpy(gt)


@torch.no_grad()
def evaluate_scene(
    scene: SceneData,
    indices: List[int],
    model: Optional[nn.Module],
    input_mode: str,
    device: torch.device,
    lpips_fn,
    ssim_window: torch.Tensor,
    lr2x: bool = False,
    save_vis_dir: Optional[str] = None,
    vis_count: int = 4,
) -> Dict[str, float]:
    if model is not None:
        model.eval()

    psnr_sum = 0.0
    ssim_sum = 0.0
    lpips_sum = 0.0
    delta_l1_sum = 0.0
    n = len(indices)

    t_err_sum = 0.0
    t_pairs = 0
    prev_fid = None
    prev_pred = None
    prev_gt = None

    vis_set = set()
    if save_vis_dir is not None and vis_count > 0 and n > 0:
        os.makedirs(save_vis_dir, exist_ok=True)
        for k in np.linspace(0, n - 1, min(vis_count, n), dtype=int):
            vis_set.add(indices[k])

    bs = 16
    for start in range(0, n, bs):
        batch_idxs = indices[start : start + bs]
        inps = np.stack([scene.get_input_np(idx, input_mode, lr2x=lr2x) for idx in batch_idxs], axis=0)
        gts = np.stack([scene.get_gt_np(idx) for idx in batch_idxs], axis=0)

        inp_t = torch.from_numpy(inps).to(device)
        gt_t = torch.from_numpy(gts).to(device).clamp(0.0, 1.0)

        if input_mode in ("rgb", "rgbd"):
            base_t = inp_t[:, :3].clamp(0.0, 1.0)
        elif input_mode == "temporal_rgb":
            base_t = inp_t[:, 6:9].clamp(0.0, 1.0)
        else:
            base_t = inp_t[:, 8:11].clamp(0.0, 1.0)

        if model is None:
            pred_t = base_t
        else:
            pred_t = model(inp_t).clamp(0.0, 1.0)

        psnr_sum += compute_psnr(pred_t, gt_t).sum().item()
        ssim_sum += compute_ssim(pred_t, gt_t, ssim_window).sum().item()
        lpips_sum += lpips_fn(pred_t, gt_t).item()
        delta_l1_sum += (pred_t - base_t).abs().mean(dim=(1, 2, 3)).sum().item() * 255.0

        for j in range(pred_t.shape[0]):
            idx = batch_idxs[j]
            fid = scene.frame_ids[idx]
            cur_p = pred_t[j]
            cur_g = gt_t[j]
            if prev_fid is not None and fid == prev_fid + 1:
                t_err_sum += ((cur_p - prev_pred) - (cur_g - prev_gt)).abs().mean().item()
                t_pairs += 1
            prev_fid = fid
            prev_pred = cur_p
            prev_gt = cur_g

            if idx in vis_set:
                base_rgb = scene.renders_lr2x[idx] if lr2x else scene.renders[idx]
                gt_rgb = scene.gts[idx]
                pred_rgb = (cur_p.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
                err_base = np.abs(base_rgb.astype(np.float32) - gt_rgb.astype(np.float32)).mean(axis=2)
                err_ref = np.abs(pred_rgb.astype(np.float32) - gt_rgb.astype(np.float32)).mean(axis=2)
                err_base_vis = cv2.applyColorMap((err_base * 5.0).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                err_ref_vis = cv2.applyColorMap((err_ref * 5.0).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

                p_b = compute_psnr(base_t[j : j + 1], cur_g.unsqueeze(0)).item()
                p_r = compute_psnr(cur_p.unsqueeze(0), cur_g.unsqueeze(0)).item()

                top = np.concatenate(
                    [
                        cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR),
                        cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR),
                        cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR),
                    ],
                    axis=1,
                )
                diff_gain = np.zeros_like(err_base_vis)
                delta_err = (err_base - err_ref) * 8.0
                diff_gain[:, :, 1] = np.clip(delta_err, 0, 255).astype(np.uint8)
                diff_gain[:, :, 2] = np.clip(-delta_err, 0, 255).astype(np.uint8)
                bot = np.concatenate([err_base_vis, err_ref_vis, diff_gain], axis=1)
                panel = np.concatenate([top, bot], axis=0)
                lbl = "LR2x Bicubic" if lr2x else "3DGS Base"
                cv2.putText(panel, f"{lbl} ({p_b:.2f}dB)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(panel, f"Refined ({p_r:.2f}dB, {p_r - p_b:+.2f})", (652, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(panel, "GT", (1292, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(panel, "Base 5x Err", (12, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(panel, "Refined 5x Err", (652, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(panel, "Green=Better / Red=Worse", (1292, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                cv2.imwrite(os.path.join(save_vis_dir, f"{scene.filenames[idx].replace('.jpg', '')}.png"), panel)

    return {
        "n_views": n,
        "psnr": psnr_sum / max(1, n),
        "ssim": ssim_sum / max(1, n),
        "lpips": lpips_sum / max(1, n),
        "temporal_diff_err": t_err_sum / max(1, t_pairs),
        "mean_delta_255": delta_l1_sum / max(1, n),
    }


def train_refiner(
    train_samples: List[Tuple[SceneData, int]],
    val_samples: List[Tuple[SceneData, int]],
    input_mode: str,
    loss_mode: str,
    width: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    lpips_fn,
    ssim_window: torch.Tensor,
    lr2x: bool = False,
    seed: int = 42,
) -> Tuple[StableGSRefiner, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = StableGSRefiner(input_mode=input_mode, width=width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    val_eval = (
        [val_samples[k] for k in np.linspace(0, len(val_samples) - 1, 64, dtype=int)]
        if len(val_samples) > 64
        else val_samples
    )

    ds = PatchDataset(train_samples, input_mode=input_mode, patch_size=256, augment=True, lr2x=lr2x)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=len(ds) >= batch_size
    )

    # Evaluate step-0 baseline on val so we only pick a checkpoint if it actually improves val
    def _eval_val() -> float:
        model.eval()
        vp_sum, vl_sum = 0.0, 0.0
        with torch.no_grad():
            for k in range(0, len(val_eval), 16):
                chunk = val_eval[k : k + 16]
                vi = torch.from_numpy(np.stack([s.get_input_np(idx, input_mode, lr2x=lr2x) for s, idx in chunk], axis=0)).to(device)
                vg = torch.from_numpy(np.stack([s.get_gt_np(idx) for s, idx in chunk], axis=0)).to(device).clamp(0, 1)
                vp = model(vi).clamp(0.0, 1.0)
                vp_sum += compute_psnr(vp, vg).sum().item()
                if loss_mode == "l1_ssim_lpips":
                    vl_sum += lpips_fn(vp, vg).item()
        vp_mean = vp_sum / max(1, len(val_eval))
        vl_mean = vl_sum / max(1, len(val_eval))
        return vp_mean - (6.0 * vl_mean if loss_mode == "l1_ssim_lpips" else 0.0)

    best_val_score = _eval_val()
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_interval = max(100, steps // 5)

    t0 = time.time()
    step = 0
    while step < steps:
        for inp, gt in loader:
            if step >= steps:
                break
            model.train()
            inp = inp.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(inp)
            l1 = F.l1_loss(pred, gt)
            ssim_val = compute_ssim(pred.clamp(0.0, 1.0), gt, ssim_window).mean()
            loss = l1 + 0.2 * (1.0 - ssim_val)
            if loss_mode == "l1_ssim_lpips":
                lp = lpips_fn(pred.clamp(0.0, 1.0), gt).squeeze() / pred.shape[0]
                loss = loss + 0.05 * lp

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % eval_interval == 0 or step == steps:
                score = _eval_val()
                if score > best_val_score:
                    best_val_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t0
    model.load_state_dict(best_state)
    return model, train_sec


def oracle_error_diagnosis(scene: SceneData, stride: int = 5) -> Dict[str, float]:
    """Quantify unobservable per-frame exposure error and 1-2px pose misalignment error on test set."""
    idxs = scene.test_indices[::stride]
    p_raw, p_exp, p_shift, p_both = [], [], [], []
    for idx in idxs:
        r = scene.renders[idx].astype(np.float32) * (1.0 / 255.0)
        g = scene.gts[idx].astype(np.float32) * (1.0 / 255.0)
        p_raw.append(10.0 * np.log10(1.0 / max(1e-10, float(np.mean((r - g) ** 2)))))

        # Global per-channel affine exposure alignment
        r_exp = np.empty_like(r)
        for c in range(3):
            A = np.stack([r[:, :, c].ravel(), np.ones(r.shape[0] * r.shape[1], np.float32)], axis=1)
            coef, *_ = np.linalg.lstsq(A, g[:, :, c].ravel(), rcond=None)
            r_exp[:, :, c] = np.clip(r[:, :, c] * coef[0] + coef[1], 0.0, 1.0)
        p_exp.append(10.0 * np.log10(1.0 / max(1e-10, float(np.mean((r_exp - g) ** 2)))))

        # Integer 2D shift alignment (-2..+2 px)
        best_m, best_dy, best_dx = 1e9, 0, 0
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                rs = np.roll(np.roll(r, dy, axis=0), dx, axis=1)
                m = float(np.mean((rs[2:-2, 2:-2] - g[2:-2, 2:-2]) ** 2))
                if m < best_m:
                    best_m, best_dy, best_dx = m, dy, dx
        p_shift.append(10.0 * np.log10(1.0 / max(1e-10, best_m)))

        # Both integer shift + affine exposure
        rs_best = np.roll(np.roll(r, best_dy, axis=0), best_dx, axis=1)[2:-2, 2:-2]
        g_crop = g[2:-2, 2:-2]
        rs_exp = np.empty_like(rs_best)
        for c in range(3):
            A = np.stack([rs_best[:, :, c].ravel(), np.ones(rs_best.shape[0] * rs_best.shape[1], np.float32)], axis=1)
            coef, *_ = np.linalg.lstsq(A, g_crop[:, :, c].ravel(), rcond=None)
            rs_exp[:, :, c] = np.clip(rs_best[:, :, c] * coef[0] + coef[1], 0.0, 1.0)
        p_both.append(10.0 * np.log10(1.0 / max(1e-10, float(np.mean((rs_exp - g_crop) ** 2)))))

    return {
        "n_sampled": len(idxs),
        "raw_psnr": float(np.mean(p_raw)),
        "oracle_exp_psnr": float(np.mean(p_exp)),
        "oracle_shift_psnr": float(np.mean(p_shift)),
        "oracle_shift_and_exp_psnr": float(np.mean(p_both)),
    }


@torch.no_grad()
def benchmark_speed(input_mode: str, width: int, device: torch.device, h: int = 512, w: int = 640) -> Dict[str, float]:
    model = StableGSRefiner(input_mode=input_mode, width=width).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, get_in_channels(input_mode), h, w, device=device)

    results = {"params": n_params, "input_mode": input_mode, "width": width}
    for label, use_amp in [("fp32", False), ("bf16", True)]:
        for _ in range(30):
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(x)
            else:
                _ = model(x)
        torch.cuda.synchronize()
        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(x)
            else:
                _ = model(x)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        results[f"{label}_ms"] = dt_ms
        results[f"{label}_fps"] = 1000.0 / dt_ms
    return results


def _collect_disjoint_samples(
    scenes: Dict[str, SceneData], exclude_group: str, same_domain: Optional[str] = None
) -> Tuple[List[Tuple[SceneData, int]], List[Tuple[SceneData, int]]]:
    fit, val = [], []
    for name, sc in scenes.items():
        if sc.group == exclude_group:
            continue
        if same_domain is not None and sc.domain != same_domain:
            continue
        for pos, idx in enumerate(range(len(sc.frame_ids))):
            if pos % 10 == 5:
                val.append((sc, idx))
            else:
                fit.append((sc, idx))
    return fit, val


def _fmt_delta(te: Dict[str, float], base: Dict[str, float]) -> str:
    return (
        f"PSNR={te['psnr']:.2f} ({te['psnr']-base['psnr']:+.2f}) "
        f"SSIM={te['ssim']:.4f} ({te['ssim']-base['ssim']:+.4f}) "
        f"LPIPS={te['lpips']:.4f} ({te['lpips']-base['lpips']:+.4f}) "
        f"tErr={te['temporal_diff_err']:.5f} ({te['temporal_diff_err']-base['temporal_diff_err']:+.5f}) "
        f"|d|={te['mean_delta_255']:.2f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=os.path.join(WORKSPACE_ROOT, "results/gs_refiner_eval"))
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--steps_per_scene", type=int, default=500)
    parser.add_argument("--steps_cross_scene", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Load results_stable.json and skip completed stages")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    print(f"[INFO] Device: {torch.cuda.get_device_name(0)}")
    lpips_fn = torch.jit.load(LPIPS_PATH, map_location=device).eval()
    ssim_window = create_ssim_window(11, 3, device)

    out_json = os.path.join(args.out_dir, "results_stable.json")
    summary = OrderedDict(json.load(open(out_json))) if (args.resume and os.path.exists(out_json)) else OrderedDict()

    def _flush():
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    need_all_scenes = not (args.resume and "per_scene_rgbd" in summary and "baseline" in summary)
    scenes_to_load = ALL_SCENES if need_all_scenes else ["cbd_building_01_15k", "retail_street_15k", "retail_street_uncapped"]

    t_load = time.time()
    scenes: Dict[str, SceneData] = {}
    for s in scenes_to_load:
        print(f"[INFO] Loading scene: {s} ...")
        scenes[s] = SceneData(s, load_depth=True, device=device)
    print(f"[INFO] Loaded {len(scenes)} scenes in {time.time() - t_load:.1f}s")

    # 1. Baseline + Oracle Error Diagnosis
    if "baseline" in summary and "oracle_diagnosis" in summary:
        print("\n========== [1/6] Skipping Baseline & Oracle (loaded from resume) ==========")
        baseline_res = summary["baseline"]
    else:
        print("\n========== [1/6] Baseline 3DGS & Oracle Error Decomposition ==========")
        baseline_res, oracle_res = {}, {}
        for s in ALL_SCENES:
            tr = evaluate_scene(scenes[s], scenes[s].train_indices, None, "rgb", device, lpips_fn, ssim_window)
            te = evaluate_scene(scenes[s], scenes[s].test_indices, None, "rgb", device, lpips_fn, ssim_window)
            ora = oracle_error_diagnosis(scenes[s], stride=5)
            baseline_res[s] = {"train": tr, "test": te}
            oracle_res[s] = ora
            print(
                f"[Baseline] {s:24s} | Train={tr['psnr']:.2f}/{tr['ssim']:.4f}/{tr['lpips']:.4f} "
                f"| Test={te['psnr']:.2f}/{te['ssim']:.4f}/{te['lpips']:.4f} tErr={te['temporal_diff_err']:.5f}"
            )
            print(
                f"[Oracle  ] {s:24s} | Raw={ora['raw_psnr']:.2f} "
                f"| +Exp={ora['oracle_exp_psnr']:.2f} ({ora['oracle_exp_psnr']-ora['raw_psnr']:+.2f}) "
                f"| +IntShift={ora['oracle_shift_psnr']:.2f} ({ora['oracle_shift_psnr']-ora['raw_psnr']:+.2f}) "
                f"| +Both={ora['oracle_shift_and_exp_psnr']:.2f} ({ora['oracle_shift_and_exp_psnr']-ora['raw_psnr']:+.2f})"
            )
        summary["baseline"] = baseline_res
        summary["oracle_diagnosis"] = oracle_res
        _flush()

    # 2. Per-Scene 1:1 Refinement (RGBD, strictly train_* only)
    if "per_scene_rgbd" in summary:
        print("\n========== [2/6] Skipping Per-Scene (loaded from resume) ==========")
    else:
        print("\n========== [2/6] Full-Res 1:1 Per-Scene Refiner (StableGSRefiner, RGBD) ==========")
        per_res = {}
        for s in ALL_SCENES:
            sc = scenes[s]
            base_te = baseline_res[s]["test"]
            tr_idx = sc.train_indices
            val_idx = [tr_idx[i] for i in range(len(tr_idx)) if i % 7 == 3]
            fit_idx = [tr_idx[i] for i in range(len(tr_idx)) if i % 7 != 3]
            per_res[s] = {}
            for lmode in ["l1_ssim", "l1_ssim_lpips"]:
                m, sec = train_refiner(
                    [(sc, i) for i in fit_idx], [(sc, i) for i in val_idx],
                    input_mode="rgbd", loss_mode=lmode, width=args.width,
                    steps=args.steps_per_scene, batch_size=args.batch_size, lr=3e-4,
                    device=device, lpips_fn=lpips_fn, ssim_window=ssim_window,
                )
                vis_dir = os.path.join(args.out_dir, "vis_stable", f"per_{lmode}_{s}") if lmode == "l1_ssim_lpips" else None
                te = evaluate_scene(sc, sc.test_indices, m, "rgbd", device, lpips_fn, ssim_window, save_vis_dir=vis_dir, vis_count=3)
                per_res[s][lmode] = {"train_sec": sec, "test": te}
                print(f"[Per-Scene {lmode:13s}] {s:24s} ({sec:4.1f}s) | {_fmt_delta(te, base_te)}")
        summary["per_scene_rgbd"] = per_res
        _flush()

    # 3. Cross-Scene Same-Camera 1:1 Refinement (FAST-LIVO2 Zero-Shot)
    fastlivo_scenes = ["cbd_building_01_15k", "retail_street_15k", "retail_street_uncapped"]
    if "cross_same_cam_rgbd" in summary:
        print("\n========== [3/6] Skipping Cross-Scene Same-Camera (loaded from resume) ==========")
    else:
        print("\n========== [3/6] Full-Res 1:1 Cross-Scene Zero-Shot (Same-Camera FAST-LIVO2) ==========")
        cross_same_res = {}
        same_cache: Dict[Tuple[str, str], Tuple[StableGSRefiner, float]] = {}
        for s in fastlivo_scenes:
            sc = scenes[s]
            base_te = baseline_res[s]["test"]
            cross_same_res[s] = {}
            for lmode in ["l1_ssim", "l1_ssim_lpips"]:
                ck = (sc.group, lmode)
                if ck not in same_cache:
                    fit, val = _collect_disjoint_samples(scenes, exclude_group=sc.group, same_domain="fastlivo2")
                    same_cache[ck] = train_refiner(
                        fit, val, input_mode="rgbd", loss_mode=lmode, width=args.width,
                        steps=args.steps_cross_scene, batch_size=args.batch_size, lr=3e-4,
                        device=device, lpips_fn=lpips_fn, ssim_window=ssim_window,
                    )
                m, sec = same_cache[ck]
                vis_dir = os.path.join(args.out_dir, "vis_stable", f"cross_same_{lmode}_{s}") if lmode == "l1_ssim_lpips" else None
                te = evaluate_scene(sc, sc.test_indices, m, "rgbd", device, lpips_fn, ssim_window, save_vis_dir=vis_dir, vis_count=3)
                cross_same_res[s][lmode] = {"train_sec": sec, "test": te}
                print(f"[Cross-Same {lmode:13s}] {s:24s} ({sec:4.1f}s) | {_fmt_delta(te, base_te)}")
        summary["cross_same_cam_rgbd"] = cross_same_res
        _flush()

    # 4. Input Modality Ablation (Full-Res 1:1 Cross-Scene Same-Camera on cbd_building_01_15k & retail_street_uncapped)
    print("\n========== [4/6] Input Modality Ablation (RGB / RGBD / Temporal RGB / Temporal RGBD) ==========")
    ablation_res = {}
    for s in ["cbd_building_01_15k", "retail_street_uncapped"]:
        sc = scenes[s]
        base_te = baseline_res[s]["test"]
        fit, val = _collect_disjoint_samples(scenes, exclude_group=sc.group, same_domain="fastlivo2")
        ablation_res[s] = {}
        for imode in ["rgb", "rgbd", "temporal_rgb", "temporal_rgbd"]:
            m, sec = train_refiner(
                fit, val, input_mode=imode, loss_mode="l1_ssim_lpips", width=args.width,
                steps=args.steps_cross_scene, batch_size=args.batch_size, lr=3e-4,
                device=device, lpips_fn=lpips_fn, ssim_window=ssim_window,
            )
            te = evaluate_scene(sc, sc.test_indices, m, imode, device, lpips_fn, ssim_window)
            ablation_res[s][imode] = {"train_sec": sec, "test": te}
            print(f"[Modality {imode:13s}] {s:24s} ({sec:4.1f}s) | {_fmt_delta(te, base_te)}")
    summary["modality_ablation"] = ablation_res
    _flush()

    # 5. True DLSS 2x Super-Resolution Benchmark (320x256 -> 640x512, Cross-Scene Same-Camera Zero-Shot)
    print("\n========== [5/6] True DLSS 2x Super-Resolution (320x256 -> 640x512, Zero-Shot) ==========")
    dlss_res = {}
    dlss_cache: Dict[Tuple[str, str, str], Tuple[StableGSRefiner, float]] = {}
    for s in fastlivo_scenes:
        sc = scenes[s]
        full_te = baseline_res[s]["test"]
        bicubic_te = evaluate_scene(sc, sc.test_indices, None, "rgb", device, lpips_fn, ssim_window, lr2x=True)
        print(
            f"[DLSS LR2x Bicubic    ] {s:24s}         | "
            f"PSNR={bicubic_te['psnr']:.2f} (vsFull {bicubic_te['psnr']-full_te['psnr']:+.2f}) "
            f"SSIM={bicubic_te['ssim']:.4f} (vsFull {bicubic_te['ssim']-full_te['ssim']:+.4f}) "
            f"LPIPS={bicubic_te['lpips']:.4f} (vsFull {bicubic_te['lpips']-full_te['lpips']:+.4f})"
        )
        dlss_res[s] = {"bicubic_lr2x": bicubic_te}
        for imode, lmode in [("rgb", "l1_ssim_lpips"), ("temporal_rgbd", "l1_ssim_lpips"), ("temporal_rgbd", "l1_ssim")]:
            ck = (sc.group, imode, lmode)
            if ck not in dlss_cache:
                fit, val = _collect_disjoint_samples(scenes, exclude_group=sc.group, same_domain="fastlivo2")
                dlss_cache[ck] = train_refiner(
                    fit, val, input_mode=imode, loss_mode=lmode, width=args.width,
                    steps=args.steps_cross_scene, batch_size=args.batch_size, lr=3e-4,
                    device=device, lpips_fn=lpips_fn, ssim_window=ssim_window, lr2x=True,
                )
            m, sec = dlss_cache[ck]
            vis_dir = os.path.join(args.out_dir, "vis_stable", f"dlss2x_{imode}_{lmode}_{s}") if imode == "temporal_rgbd" and lmode == "l1_ssim_lpips" else None
            te = evaluate_scene(sc, sc.test_indices, m, imode, device, lpips_fn, ssim_window, lr2x=True, save_vis_dir=vis_dir, vis_count=3)
            dlss_res[s][f"{imode}__{lmode}"] = {"train_sec": sec, "test": te}
            print(
                f"[DLSS 2x {imode:13s}] {s:24s} ({lmode:13s}) | "
                f"vsBicubic: {_fmt_delta(te, bicubic_te)} | vsFull: PSNR {te['psnr']-full_te['psnr']:+.2f} LPIPS {te['lpips']-full_te['lpips']:+.4f}"
            )
    summary["dlss_2x_sr"] = dlss_res
    _flush()

    # 6. Real-Time Inference Speed Benchmark (640x512)
    print("\n========== [6/6] Real-Time Inference Speed Benchmark (StableGSRefiner, 640x512) ==========")
    speed_res = {}
    for imode in ["rgb", "rgbd", "temporal_rgb", "temporal_rgbd"]:
        sp = benchmark_speed(imode, args.width, device, h=512, w=640)
        speed_res[imode] = sp
        print(
            f"[Speed] {imode:14s} | params={sp['params']/1e6:.3f}M | "
            f"FP32={sp['fp32_ms']:.2f}ms ({sp['fp32_fps']:.0f} FPS) | "
            f"BF16={sp['bf16_ms']:.2f}ms ({sp['bf16_fps']:.0f} FPS)"
        )
    summary["speed_640x512"] = speed_res
    _flush()
    print(f"\n[DONE] All results saved to {out_json}")


if __name__ == "__main__":
    main()
