#!/usr/bin/env python3
"""Offline batched SAM 3 segmentation worker for Lightning-LM 3DGS.

Generates binary uint8 PNG masks (0 / 255) for:
  - sky_out_dir/<stem>.png   : sky regions (to keep 3DGS sky-free, transparent T->1)
  - dyn_out_dir/<stem>.png   : dynamic objects such as pedestrians/people (ignored in
                               coloring, depth, RGB loss, and PlanarAtlas warm-start
                               so static background behind them reconstructs cleanly)

Designed to be invoked from C++ `gs_mapping.cc` via `.venv-sam3/bin/python` with
`HF_HUB_OFFLINE=1`, releasing 100% of GPU VRAM upon exit before Stage-2 3DGS training.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batched SAM 3 sky & pedestrian mask generator")
    p.add_argument("--input_dir", type=str, required=True, help="Directory containing input RGB frames")
    p.add_argument("--sky_out_dir", type=str, required=True, help="Output directory for sky PNG masks")
    p.add_argument("--dyn_out_dir", type=str, required=True, help="Output directory for dynamic/pedestrian PNG masks")
    p.add_argument(
        "--weights",
        type=str,
        default="/data/gaoxiang/Code/starVLA/playground/Pretrained/sam3",
        help="Local HuggingFace SAM 3 checkpoint directory",
    )
    p.add_argument("--sky_prompts", type=str, default="sky", help="Comma-separated text prompts for sky")
    p.add_argument(
        "--dyn_prompts",
        type=str,
        default="person",
        help="Comma-separated text prompts for dynamic pedestrians/people",
    )
    p.add_argument("--sky_thresh", type=float, default=0.30, help="Confidence threshold for sky masks")
    p.add_argument("--dyn_thresh", type=float, default=0.35, help="Confidence threshold for dynamic masks")
    p.add_argument("--dyn_dilate", type=int, default=5, help="Elliptical dilation kernel size (px) for dynamic masks")
    p.add_argument("--batch_size", type=int, default=8, help="Number of images per GPU batch")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (cuda or cpu)")
    p.add_argument("--overwrite", action="store_true", help="Recompute masks even if cached PNG exists")
    return p.parse_args()


def _parse_prompts(raw: str) -> List[str]:
    return [s.strip() for s in raw.split(",") if s.strip()]


def _run_prompt_batch(
    model,
    processor,
    vision_embeds,
    pil_batch: List[Image.Image],
    sizes_hw: List[tuple[int, int]],
    prompt: str,
    threshold: float,
    device: str,
) -> List[np.ndarray]:
    B = len(pil_batch)
    text_inputs = processor(text=[prompt] * B, return_tensors="pt").to(device)
    outputs = model(
        vision_embeds=vision_embeds,
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs["attention_mask"],
    )
    results = processor.post_process_instance_segmentation(
        outputs, threshold=threshold, mask_threshold=0.5, target_sizes=sizes_hw
    )
    out_masks: List[np.ndarray] = []
    for i, res in enumerate(results):
        H, W = sizes_hw[i]
        scores = res["scores"]
        masks = res["masks"]
        if len(scores) > 0:
            m_np = masks.detach().cpu().numpy().astype(bool)
            union = np.any(m_np, axis=0)
        else:
            union = np.zeros((H, W), dtype=bool)
        out_masks.append(union)
    return out_masks


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    in_dir = Path(args.input_dir)
    sky_dir = Path(args.sky_out_dir)
    dyn_dir = Path(args.dyn_out_dir)
    sky_dir.mkdir(parents=True, exist_ok=True)
    dyn_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not all_imgs:
        print(f"[SAM3] No input images found in {in_dir}", flush=True)
        return 0

    sig_file = sky_dir.parent / ".prompts.txt"
    cur_sig = f"sky={args.sky_prompts}|dyn={args.dyn_prompts}|st={args.sky_thresh}|dt={args.dyn_thresh}|dil={args.dyn_dilate}"
    prompts_changed = (not sig_file.exists()) or (sig_file.read_text(encoding="utf-8").strip() != cur_sig)
    force_overwrite = args.overwrite or prompts_changed
    if prompts_changed and sig_file.exists():
        print(f"[SAM3] Prompt config changed, recomputing masks in {sky_dir.parent}", flush=True)

    todo: List[Path] = []
    for p in all_imgs:
        sky_p = sky_dir / f"{p.stem}.png"
        dyn_p = dyn_dir / f"{p.stem}.png"
        if force_overwrite or not (sky_p.exists() and dyn_p.exists()):
            todo.append(p)

    if not todo:
        if not sig_file.exists():
            sig_file.write_text(cur_sig + "\n", encoding="utf-8")
        print(f"[SAM3] All {len(all_imgs)} masks already cached in {sky_dir.parent}, skipping inference.", flush=True)
        return 0

    sky_prompts = _parse_prompts(args.sky_prompts)
    dyn_prompts = _parse_prompts(args.dyn_prompts)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    t0 = time.time()
    from transformers import Sam3Model, Sam3Processor

    processor = Sam3Processor.from_pretrained(args.weights)
    model = Sam3Model.from_pretrained(args.weights).to(device, dtype=dtype).eval()
    t_load = time.time() - t0
    print(
        f"[SAM3] Loaded {args.weights} on {device} in {t_load:.2f}s | "
        f"todo={len(todo)}/{len(all_imgs)} frames, batch={args.batch_size}, "
        f"sky={sky_prompts}, dyn={dyn_prompts}",
        flush=True,
    )

    dil_kernel = None
    if args.dyn_dilate > 1:
        k = args.dyn_dilate if (args.dyn_dilate % 2 == 1) else (args.dyn_dilate + 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    t_inf0 = time.time()
    sky_cov_sum = 0.0
    dyn_cov_sum = 0.0
    dyn_frames = 0
    processed = 0

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.autocast("cpu", enabled=False)
    with torch.inference_mode(), amp_ctx:
        for start in range(0, len(todo), max(1, args.batch_size)):
            batch_paths = todo[start : start + max(1, args.batch_size)]
            pil_batch: List[Image.Image] = []
            sizes_hw: List[tuple[int, int]] = []
            valid_paths: List[Path] = []
            for bp in batch_paths:
                bgr = cv2.imread(str(bp), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sizes_hw.append((rgb.shape[0], rgb.shape[1]))
                pil_batch.append(Image.fromarray(rgb))
                valid_paths.append(bp)
            if not valid_paths:
                continue

            B = len(valid_paths)
            img_inputs = processor(images=pil_batch, return_tensors="pt").to(device)
            pixel_values = img_inputs["pixel_values"].to(dtype)
            # Compute heavy vision backbone ONCE per batch and reuse across all text prompts!
            vision_embeds = model.get_vision_features(pixel_values=pixel_values)

            sky_unions = [np.zeros(sz, dtype=bool) for sz in sizes_hw]
            for sp in sky_prompts:
                ms = _run_prompt_batch(model, processor, vision_embeds, pil_batch, sizes_hw, sp, args.sky_thresh, device)
                for i in range(B):
                    sky_unions[i] |= ms[i]

            dyn_unions = [np.zeros(sz, dtype=bool) for sz in sizes_hw]
            for dp in dyn_prompts:
                ms = _run_prompt_batch(model, processor, vision_embeds, pil_batch, sizes_hw, dp, args.dyn_thresh, device)
                for i in range(B):
                    dyn_unions[i] |= ms[i]

            for i, bp in enumerate(valid_paths):
                sky_u8 = (sky_unions[i].astype(np.uint8)) * 255
                dyn_u8 = (dyn_unions[i].astype(np.uint8)) * 255
                if dil_kernel is not None and np.any(dyn_u8):
                    dyn_u8 = cv2.dilate(dyn_u8, dil_kernel)
                # Dynamic pedestrians take precedence over sky if bounding fringes touch
                if np.any(dyn_u8):
                    sky_u8[dyn_u8 > 0] = 0
                    dyn_frames += 1

                cv2.imwrite(str(sky_dir / f"{bp.stem}.png"), sky_u8)
                cv2.imwrite(str(dyn_dir / f"{bp.stem}.png"), dyn_u8)

                sky_cov_sum += float(np.mean(sky_u8 > 0))
                dyn_cov_sum += float(np.mean(dyn_u8 > 0))
                processed += 1

            if processed % 100 < B or processed == len(todo):
                dt = time.time() - t_inf0
                print(
                    f"[SAM3] Progress {processed}/{len(todo)} ({1000.0 * dt / max(1, processed):.1f} ms/img)",
                    flush=True,
                )

    sig_file.write_text(cur_sig + "\n", encoding="utf-8")
    dt_tot = time.time() - t_inf0
    print(
        f"[SAM3] Done {processed} frames in {dt_tot:.2f}s ({1000.0 * dt_tot / max(1, processed):.1f} ms/img) | "
        f"avg_sky={100.0 * sky_cov_sum / max(1, processed):.1f}%, "
        f"avg_dyn={100.0 * dyn_cov_sum / max(1, processed):.2f}% ({dyn_frames} frames with pedestrians)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
