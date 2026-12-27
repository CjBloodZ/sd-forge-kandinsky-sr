"""Tiled one-step Kandinsky ImageSR 2.0 upscaling pipeline + flexible Scale Factor & Target Resolution planner."""

from __future__ import annotations

import functools
import math
import time
from typing import Callable

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..kernels import fused
from ..ops import check_interrupted, cuda_device_context, log, memory_management
from .color import apply_oklab_lock
from .loader import ImageSR
from .vae import FluxVAEHandle, resolve_vae_tile_size

CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def tile_grid(height: int, width: int, factor: int, tile_size: int = 1024, overlap: float = 0.25):
    lq_tile = tile_size // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    return (
        lq_tile,
        tile_positions(max(height, lq_tile), lq_tile, stride),
        tile_positions(max(width, lq_tile), lq_tile, stride),
    )


def hann(length: int, start: bool, end: bool, device: torch.device) -> torch.Tensor:
    w = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(length, device=device) / length)
    if start:
        w[: length // 2] = 1.0
    if end:
        w[length // 2 :] = 1.0
    return w


def window(size: int, top: bool, bottom: bool, left: bool, right: bool, device: torch.device) -> torch.Tensor:
    return hann(size, top, bottom, device)[:, None] * hann(size, left, right, device)[None, :]


def estimate_memory(tile_batch: int, tile_size: int = 1024) -> int:
    return tile_batch * (tile_size // 16) ** 2 * 62 * 1024 + 256 * 2**20


@functools.cache
def _fast_available(device_str: str) -> bool:
    dev = torch.device(device_str)
    if not fused.available(dev):
        log.warning("kernels='fast' requires CUDA sm80+ and Triton; falling back to 'exact' on %s", dev)
        return False
    return True


def _flash_wavelet(sr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Five-level undecimated binomial low-pass color match used internally by Kandinsky Flash."""
    k1 = sr.new_tensor([0.25, 0.5, 0.25], dtype=torch.float32)
    kernel = torch.outer(k1, k1)[None, None].repeat(3, 1, 1, 1)
    delta = ref.float() - sr.float()
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r, r, r, r), mode="replicate"), kernel, dilation=r, groups=3)
    return (sr.float() + delta).clamp_(0.0, 1.0)


@torch.inference_mode()
def upscale_tensor_native(
    model: ImageSR,
    vae: FluxVAEHandle,
    image: torch.Tensor,
    factor: int,
    creativity: int = 4,
    tile_batch: int = 1,
    kernels: str = "fast",
    overlap_override: float | None = None,
    vae_tile: int = 0,
    apply_flash_wavelet: bool = True,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """
    Native single-pass Kandinsky ImageSR 2.0 (factor in {1, 2, 4}).
    image: [H, W, 3] float32 in [0, 1] on CPU -> [H * factor, W * factor, 3] float32 on CPU.
    """
    if factor not in (1, 2, 4):
        raise ValueError(f"Native Kandinsky ImageSR factor must be 1, 2, or 4, got {factor}")
    if factor == 1 and not model.supports_x1:
        raise ValueError(
            "Selected Kandinsky ImageSR checkpoint does not have baked 1x timesteps "
            "(1x enhancement requires Prune-2.7B, Flash, or the 28 Nov 2026 release)."
        )
    creativity = max(0, min(8, int(creativity)))
    timestep = CREATIVITY_TIMESTEPS[factor][creativity]

    patcher = model.patcher
    device = patcher.load_device
    fast = kernels == "fast" and _fast_available(str(device))
    dit = patcher.model
    t_index = model.timestep_index(timestep)
    tile_size = model.tile_size
    eff_vae_tile = resolve_vae_tile_size(vae_tile, device, max_tile_side=tile_size)
    scaling = model.scaling_factor
    overlap = float(overlap_override) if overlap_override is not None else model.overlap
    overlap = max(0.05, min(0.75, overlap))

    height, width = image.shape[:2]
    pixels = image.movedim(-1, 0).unsqueeze(0).float().clamp(0.0, 1.0).contiguous()
    lq_tile, tops, lefts = tile_grid(height, width, factor, tile_size, overlap)

    # Dynamic single-tile path for Flash (matches reference run_flash, avoids padding small inputs to 1024px).
    if model.is_flash and max(height, width) <= lq_tile:
        vae_mem = vae.memory_used_decode((1, 16, eff_vae_tile // 8, eff_vae_tile // 8), vae.vae_dtype)
        memory_management.load_models_gpu(
            [patcher, vae.patcher],
            memory_required=max(estimate_memory(1, tile_size), vae_mem),
        )
        check_interrupted()
        ref = pixels.to(device)
        if factor != 1:
            ref = F.interpolate(
                ref,
                size=(height * factor, width * factor),
                mode="bicubic",
                align_corners=False,
            ).clamp_(0.0, 1.0)
        h_out, w_out = ref.shape[-2:]
        pad_r = max(496 - w_out, (-w_out) % 16)
        pad_b = max(496 - h_out, (-h_out) % 16)
        padded = F.pad(ref, (0, pad_r, 0, pad_b), mode="replicate") if (pad_r or pad_b) else ref

        lq = vae.encode_deterministic(padded, tile_size=eff_vae_tile).to(device) * scaling
        with cuda_device_context(device):
            prediction = dit(lq.to(dit.dtype), t_index, fast=fast).float()
        corrected = lq - timestep * prediction

        if fast:
            decoded = vae.decode_fast(corrected / scaling, tile_size=eff_vae_tile).to(device)
        else:
            decoded = vae.decode_exact(corrected / scaling, tile_size=eff_vae_tile).to(device)
        decoded = decoded[..., :h_out, :w_out]
        out = _flash_wavelet(decoded, ref) if apply_flash_wavelet else decoded
        if step_callback is not None:
            step_callback(1, 1)
        return out[0].movedim(0, -1).clamp(0.0, 1.0).cpu()

    pad_h, pad_w = max(0, lq_tile - height), max(0, lq_tile - width)
    if pad_h or pad_w:
        pixels = F.pad(pixels, (0, pad_w, 0, pad_h), mode="replicate")

    out_h, out_w = pixels.shape[-2] * factor, pixels.shape[-1] * factor
    accumulator = torch.zeros(1, 3, out_h, out_w, device=device, dtype=torch.float32)
    weights = torch.zeros(1, 1, out_h, out_w, device=device, dtype=torch.float32)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]

    vae_mem_side = min(tile_size, eff_vae_tile)
    vae_decode_mem = vae.memory_used_decode((tile_batch, 16, vae_mem_side // 8, vae_mem_side // 8), vae.vae_dtype)
    memory_management.load_models_gpu(
        [patcher, vae.patcher],
        memory_required=max(estimate_memory(tile_batch, tile_size), vae_decode_mem),
    )

    total_tiles = len(cells)
    pbar = tqdm(total=total_tiles, desc=f"Kandinsky ImageSR x{factor} ({kernels})", unit="tile", leave=False)
    done_tiles = 0
    try:
        for start in range(0, total_tiles, tile_batch):
            check_interrupted()
            chunk = cells[start : start + tile_batch]
            tiles = [
                F.interpolate(
                    pixels[:, :, tops[r] : tops[r] + lq_tile, lefts[c] : lefts[c] + lq_tile],
                    size=(tile_size, tile_size),
                    mode="bicubic",
                    align_corners=False,
                )
                for r, c in chunk
            ]
            tiles_cat = torch.cat(tiles, dim=0).clamp(0.0, 1.0)

            lq = vae.encode_deterministic(tiles_cat, tile_size=eff_vae_tile).to(device) * scaling
            with cuda_device_context(device):
                prediction = dit(lq.to(dit.dtype), t_index, fast=fast).float()
            corrected = lq - timestep * prediction

            if fast:
                decoded = vae.decode_fast(corrected / scaling, tile_size=eff_vae_tile).to(device)
            else:
                decoded = vae.decode_exact(corrected / scaling, tile_size=eff_vae_tile).to(device)
            if model.is_flash and apply_flash_wavelet:
                decoded = _flash_wavelet(decoded, tiles_cat.to(device))

            for i, (r, c) in enumerate(chunk):
                w = window(
                    tile_size,
                    r == 0,
                    r == len(tops) - 1,
                    c == 0,
                    c == len(lefts) - 1,
                    device,
                )[None, None]
                top, left = tops[r] * factor, lefts[c] * factor
                accumulator[:, :, top : top + tile_size, left : left + tile_size] += decoded[i : i + 1] * w
                weights[:, :, top : top + tile_size, left : left + tile_size] += w

            done_tiles += len(chunk)
            pbar.update(len(chunk))
            if step_callback is not None:
                step_callback(done_tiles, total_tiles)
    finally:
        pbar.close()

    out = (accumulator / weights.clamp_min(1e-6))[:, :, : height * factor, : width * factor]
    return out[0].movedim(0, -1).clamp(0.0, 1.0).cpu()


def compute_target_dimensions(
    in_w: int,
    in_h: int,
    *,
    sizing_mode: str = "scale",
    scale_factor: float = 2.0,
    resolution_mode: str = "shortest_edge",
    target_resolution: int = 2048,
    target_width: int = 2048,
    target_height: int = 2048,
    resize_fit_mode: str = "fit",
) -> tuple[int, int, str]:
    """
    Computes (final_width, final_height, crop_mode) from user settings:
      - sizing_mode == "scale": multiplies input dimensions by scale_factor.
      - sizing_mode == "resolution":
          * resolution_mode == "shortest_edge": scales shortest side to target_resolution.
          * resolution_mode == "longest_edge": scales longest side to target_resolution.
          * resolution_mode == "width_height": uses target_width x target_height with fit / crop / stretch.
    """
    in_w = max(1, int(in_w))
    in_h = max(1, int(in_h))

    if sizing_mode == "scale":
        factor = max(1.0, float(scale_factor))
        out_w = max(1, int(round(in_w * factor)))
        out_h = max(1, int(round(in_h * factor)))
        return out_w, out_h, "none"

    # sizing_mode == "resolution"
    if resolution_mode == "shortest_edge":
        target = max(64, int(target_resolution))
        short_side = min(in_w, in_h)
        ratio = target / float(short_side)
        return max(1, int(round(in_w * ratio))), max(1, int(round(in_h * ratio))), "none"

    if resolution_mode == "longest_edge":
        target = max(64, int(target_resolution))
        long_side = max(in_w, in_h)
        ratio = target / float(long_side)
        return max(1, int(round(in_w * ratio))), max(1, int(round(in_h * ratio))), "none"

    # Exact Width x Height
    tw = max(64, int(target_width))
    th = max(64, int(target_height))
    if resize_fit_mode == "stretch":
        return tw, th, "stretch"
    if resize_fit_mode == "crop":
        return tw, th, "crop"
    # Default "fit" inside tw x th preserving aspect ratio
    ratio = min(tw / float(in_w), th / float(in_h))
    return max(1, int(round(in_w * ratio))), max(1, int(round(in_h * ratio))), "none"


def plan_sr_passes(eff_scale: float, supports_x1: bool = False) -> list[int]:
    """
    Chooses the minimal sequence of native Kandinsky ImageSR passes ({1, 2, 4}) that covers `eff_scale`:
      - <= 1.0  -> [1] if model supports 1x, else [2] (+ Lanczos resize)
      - <= 2.0  -> [2]
      - <= 4.0  -> [4]
      - <= 8.0  -> [4, 2]
      - > 8.0   -> [4, 4]
    """
    if eff_scale <= 1.001 and supports_x1:
        return [1]
    if eff_scale <= 2.001:
        return [2]
    if eff_scale <= 4.001:
        return [4]
    if eff_scale <= 8.001:
        return [4, 2]
    return [4, 4]


def _center_crop_resize(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    scale = max(target_w / float(img.width), target_h / float(img.height))
    resized_w = max(target_w, int(round(img.width * scale)))
    resized_h = max(target_h, int(round(img.height * scale)))
    if (resized_w, resized_h) != img.size:
        img = img.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
    left = max(0, (resized_w - target_w) // 2)
    top = max(0, (resized_h - target_h) // 2)
    return img.crop((left, top, left + target_w, top + target_h))


def run_image_upscale(
    model: ImageSR,
    vae: FluxVAEHandle,
    pil_image: Image.Image,
    *,
    sizing_mode: str = "scale",
    scale_factor: float = 2.0,
    resolution_mode: str = "shortest_edge",
    target_resolution: int = 2048,
    target_width: int = 2048,
    target_height: int = 2048,
    resize_fit_mode: str = "fit",
    creativity: int = 4,
    kernels: str = "fast",
    tile_batch: int = 1,
    overlap_override: float | None = None,
    vae_tile: int = 0,
    color_lock: float = 0.0,
    tone_lock: float = 0.0,
) -> tuple[Image.Image, dict[str, str | int | float]]:
    """
    End-to-end PIL image upscaler supporting:
      - Native 2x / 4x & arbitrary scale factors (1x - 8x+)
      - Target Resolution (Shortest Edge, Longest Edge, or Width x Height)
      - RGBA alpha channel preservation
      - Forge progress bar & interrupt integration
    """
    t0 = time.perf_counter()
    alpha_channel: Image.Image | None = None
    if pil_image.mode == "RGBA":
        alpha_channel = pil_image.getchannel("A")
        rgb_img = pil_image.convert("RGB")
    elif pil_image.mode == "LA":
        alpha_channel = pil_image.getchannel("A")
        rgb_img = pil_image.convert("RGB")
    elif pil_image.mode != "RGB":
        rgb_img = pil_image.convert("RGB")
    else:
        rgb_img = pil_image

    in_w, in_h = rgb_img.size
    final_w, final_h, fit_action = compute_target_dimensions(
        in_w,
        in_h,
        sizing_mode=sizing_mode,
        scale_factor=scale_factor,
        resolution_mode=resolution_mode,
        target_resolution=target_resolution,
        target_width=target_width,
        target_height=target_height,
        resize_fit_mode=resize_fit_mode,
    )

    if fit_action == "crop":
        eff_scale = max(final_w / float(in_w), final_h / float(in_h))
    else:
        eff_scale = max(final_w / float(in_w), final_h / float(in_h))

    passes = plan_sr_passes(eff_scale, supports_x1=model.supports_x1)
    log.info(
        "Upscaling %dx%d -> %dx%d (passes=%s, creativity=%d, kernels=%s)",
        in_w,
        in_h,
        final_w,
        final_h,
        "x -> ".join(str(p) for p in passes) + "x",
        creativity,
        kernels,
    )

    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    curr_tensor = torch.from_numpy(arr)

    def _update_webui_progress(done: int, total: int):
        try:
            from modules import shared

            shared.state.sampling_steps = total
            shared.state.sampling_step = done
        except Exception:
            pass

    use_flash_wavelet = not (color_lock > 0 or tone_lock > 0)
    for pass_factor in passes:
        curr_tensor = upscale_tensor_native(
            model,
            vae,
            curr_tensor,
            factor=pass_factor,
            creativity=creativity,
            tile_batch=tile_batch,
            kernels=kernels,
            overlap_override=overlap_override,
            vae_tile=int(vae_tile),
            apply_flash_wavelet=use_flash_wavelet,
            step_callback=_update_webui_progress,
        )

    out_np = (curr_tensor.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    out_pil = Image.fromarray(out_np, mode="RGB")

    if fit_action == "crop":
        out_pil = _center_crop_resize(out_pil, final_w, final_h)
    elif out_pil.size != (final_w, final_h):
        out_pil = out_pil.resize((final_w, final_h), Image.Resampling.LANCZOS)

    if color_lock > 0 or tone_lock > 0:
        out_pil = apply_oklab_lock(
            rgb_img,
            out_pil,
            color_lock=float(color_lock),
            tone_lock=float(tone_lock),
            fit_action=fit_action,
            device=model.patcher.load_device,
        )

    if alpha_channel is not None:
        if fit_action == "crop":
            up_alpha = _center_crop_resize(alpha_channel.convert("L"), final_w, final_h)
        else:
            up_alpha = alpha_channel.resize((final_w, final_h), Image.Resampling.LANCZOS)
        out_pil = out_pil.convert("RGBA")
        out_pil.putalpha(up_alpha)

    elapsed = time.perf_counter() - t0
    log.info("Finished %dx%d -> %dx%d in %.2fs", in_w, in_h, out_pil.width, out_pil.height, elapsed)

    meta = {
        "input_size": f"{in_w}x{in_h}",
        "output_size": f"{out_pil.width}x{out_pil.height}",
        "passes": "x+".join(str(p) for p in passes) + "x",
        "creativity": creativity,
        "kernels": kernels,
        "vae_tile": int(vae_tile),
        "color_lock": int(round(color_lock)),
        "tone_lock": int(round(tone_lock)),
        "elapsed_sec": round(elapsed, 2),
    }
    return out_pil, meta
