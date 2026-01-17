#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np
from PIL import Image

# YAML 依赖：pip install pyyaml
import yaml

# 写视频：pip install imageio imageio-ffmpeg
import imageio.v2 as imageio


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_image_rgb(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im


def resize_to_multiple_of_16(im: Image.Image, width: int, height: int) -> Image.Image:
    # enforce exact size from config; assume already multiple of 16
    return im.resize((width, height), resample=Image.BICUBIC)


def pil_to_np_uint8(im: Image.Image) -> np.ndarray:
    arr = np.array(im, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape {arr.shape}")
    return arr


def np_uint8_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def lerp_frames(a: np.ndarray, b: np.ndarray, num_frames: int) -> List[np.ndarray]:
    """Linear interpolate between two uint8 RGB frames."""
    frames = []
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    if num_frames < 2:
        return [a.copy()]
    for t in range(num_frames):
        alpha = t / (num_frames - 1)
        x = (1 - alpha) * a_f + alpha * b_f
        frames.append(np.clip(x, 0, 255).astype(np.uint8))
    return frames


def build_first_last_mask(width: int, height: int, num_frames: int) -> List[np.ndarray]:
    """
    Very simple mask sequence:
    - first frame mask = 1
    - last frame mask = 1
    - middle frames = 0
    Shape: (H, W) uint8 in [0, 255]
    """
    masks = []
    for i in range(num_frames):
        if i == 0 or i == num_frames - 1:
            m = np.ones((height, width), dtype=np.uint8) * 255
        else:
            m = np.zeros((height, width), dtype=np.uint8)
        masks.append(m)
    return masks


def save_frames(frames: List[np.ndarray], out_dir: str, prefix: str = "frame_") -> None:
    ensure_dir(out_dir)
    for i, fr in enumerate(frames, start=1):
        path = os.path.join(out_dir, f"{prefix}{i:04d}.png")
        np_uint8_to_pil(fr).save(path)


def save_masks(masks: List[np.ndarray], out_dir: str, prefix: str = "mask_") -> None:
    ensure_dir(out_dir)
    for i, m in enumerate(masks, start=1):
        path = os.path.join(out_dir, f"{prefix}{i:04d}.png")
        Image.fromarray(m, mode="L").save(path)


def save_mp4(frames: List[np.ndarray], mp4_path: str, fps: int) -> None:
    ensure_dir(os.path.dirname(mp4_path))
    writer = imageio.get_writer(mp4_path, fps=fps)
    try:
        for fr in frames:
            writer.append_data(fr)
    finally:
        writer.close()


# -----------------------------
# (Stub) Wan VACE Inference
# -----------------------------
def wan_vace_infer_stub(
    control_video_frames: List[np.ndarray],
    control_masks: List[np.ndarray],
    prompt_pos: str,
    prompt_neg: str,
    cfg: Dict[str, Any],
) -> List[np.ndarray]:
    """
    Placeholder for real Wan VACE inference.
    For now: returns the control_video itself (so you can test end-to-end IO).
    """
    # In real implementation:
    # - load text encoder / unet / vae / lora
    # - build conditioning from prompts
    # - feed control_video + masks
    # - sample latent sequence, decode to RGB frames
    return control_video_frames


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    ap.add_argument("--dry-run", action="store_true", help="Only build control_video/masks and export them")
    args = ap.parse_args()

    cfg = read_yaml(args.config)

    exp_name = cfg.get("experiment", {}).get("name", "exp")
    seed = cfg.get("experiment", {}).get("seed", 42)

    video_cfg = cfg.get("video", {})
    width = int(video_cfg.get("width", 448))
    height = int(video_cfg.get("height", 448))
    length = int(video_cfg.get("length", 45))
    fps = int(video_cfg.get("fps", 12))

    out_cfg = cfg.get("output", {})
    out_root = out_cfg.get("root", "outputs")
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(out_root, f"{exp_name}_{timestamp}")

    # Inputs
    inp = cfg.get("input", {})
    cv = inp.get("control_video", {})
    first_path = cv.get("first_frame", "")
    last_path = cv.get("last_frame", "")

    if not os.path.exists(first_path):
        raise FileNotFoundError(f"first_frame not found: {first_path}")
    if not os.path.exists(last_path):
        raise FileNotFoundError(f"last_frame not found: {last_path}")

    prompt_pos = (inp.get("text_prompt", {}) or {}).get("positive", "")
    prompt_neg = (inp.get("text_prompt", {}) or {}).get("negative", "")

    # Load + resize
    first_im = resize_to_multiple_of_16(load_image_rgb(first_path), width, height)
    last_im = resize_to_multiple_of_16(load_image_rgb(last_path), width, height)

    first_np = pil_to_np_uint8(first_im)
    last_np = pil_to_np_uint8(last_im)

    # Build control video + masks
    control_video_frames = lerp_frames(first_np, last_np, num_frames=length)
    control_masks = build_first_last_mask(width, height, num_frames=length)

    # Save inputs for reproducibility
    ensure_dir(run_dir)
    save_json(cfg, os.path.join(run_dir, "run_config.json"))
    save_frames(control_video_frames, os.path.join(run_dir, "control_video_frames"))
    save_masks(control_masks, os.path.join(run_dir, "control_masks"))
    save_mp4(control_video_frames, os.path.join(run_dir, "control_video.mp4"), fps=fps)

    print(f"[OK] Built control_video + masks")
    print(f"     run_dir = {run_dir}")
    print(f"     size    = {width}x{height}, frames={length}, fps={fps}")

    if args.dry_run:
        print("[DRY RUN] Skip model inference.")
        return

    # (Stub) inference
    # Replace wan_vace_infer_stub with real wan vace runner later
    out_frames = wan_vace_infer_stub(
        control_video_frames=control_video_frames,
        control_masks=control_masks,
        prompt_pos=prompt_pos,
        prompt_neg=prompt_neg,
        cfg=cfg,
    )

    # Save outputs
    if out_cfg.get("save_frames", True):
        save_frames(out_frames, os.path.join(run_dir, "outputs_frames"))
    if out_cfg.get("save_video", True):
        save_mp4(out_frames, os.path.join(run_dir, "output.mp4"), fps=fps)

    print("[OK] Output saved:")
    print(f"     {os.path.join(run_dir, 'output.mp4')}")


if __name__ == "__main__":
    main()
