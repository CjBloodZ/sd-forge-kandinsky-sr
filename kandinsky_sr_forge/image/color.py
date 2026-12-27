"""Edge-aware OkLab Color & Tone Lock (GPU PyTorch, zero external deps)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

# Exact sRGB -> Linear -> OkLab -> Linear -> sRGB matrices (Björn Ottosson).
def _srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4),
    )


def _linear_to_srgb(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.clamp(0.0, 1.0)
    return torch.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * rgb.clamp_min(1e-12).pow(1.0 / 2.4) - 0.055,
    )


def _rgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """rgb: [B, 3, H, W] in [0, 1] -> OkLab [B, 3, H, W] (L, a, b)."""
    lin = _srgb_to_linear(rgb)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = torch.sign(l) * l.abs().clamp_min(1e-12).pow(1.0 / 3.0)
    m_ = torch.sign(m) * m.abs().clamp_min(1e-12).pow(1.0 / 3.0)
    s_ = torch.sign(s) * s.abs().clamp_min(1e-12).pow(1.0 / 3.0)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat((L, A, B), dim=1)


def _oklab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """lab: [B, 3, H, W] -> sRGB [B, 3, H, W] clamped to [0, 1]."""
    L, A, B = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]

    l_ = L + 0.3963377774 * A + 0.2158037573 * B
    m_ = L - 0.1055613458 * A - 0.0638541728 * B
    s_ = L - 0.0894841775 * A - 1.2914855480 * B

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return _linear_to_srgb(torch.cat((r, g, b), dim=1)).clamp(0.0, 1.0)


def _box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = 2 * radius + 1
    return F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="replicate"), kernel_size=k, stride=1)


def _fast_guided_filter(
    guide_full: torch.Tensor,
    target_full: torch.Tensor,
    *,
    radius: int = 16,
    eps: float = 1e-2,
    work_max_side: int = 512,
) -> torch.Tensor:
    """
    Edge-aware Fast Guided Filter (He & Sun, 2015).
    Computes smooth linear coefficients (a, b) at working resolution using SR luminance
    as the edge guide, then applies them at full resolution to prevent color halos.
    """
    _, _, h, w = target_full.shape
    max_side = max(h, w)
    if max_side > work_max_side:
        scale = work_max_side / float(max_side)
        wh = max(16, int(round(h * scale)))
        ww = max(16, int(round(w * scale)))
        I = F.interpolate(guide_full, size=(wh, ww), mode="bilinear", align_corners=False)
        p = F.interpolate(target_full, size=(wh, ww), mode="bilinear", align_corners=False)
    else:
        wh, ww = h, w
        I = guide_full
        p = target_full

    r = max(1, min(radius, min(wh, ww) // 4))
    mean_I = _box_filter(I, r)
    mean_p = _box_filter(p, r)
    corr_II = _box_filter(I * I, r)
    corr_Ip = _box_filter(I * p, r)

    var_I = (corr_II - mean_I * mean_I).clamp_min(0.0)
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = _box_filter(a, r)
    mean_b = _box_filter(b, r)

    if (wh, ww) != (h, w):
        mean_a = F.interpolate(mean_a, size=(h, w), mode="bilinear", align_corners=False)
        mean_b = F.interpolate(mean_b, size=(h, w), mode="bilinear", align_corners=False)

    return mean_a * guide_full + mean_b


def _resize_reference_pil(source_rgb: Image.Image, target_size: tuple[int, int], fit_action: str) -> Image.Image:
    if source_rgb.size == target_size:
        return source_rgb
    if fit_action == "crop":
        return ImageOps.fit(source_rgb, target_size, method=Image.Resampling.BICUBIC)
    return source_rgb.resize(target_size, Image.Resampling.BICUBIC)


@torch.inference_mode()
def apply_oklab_lock(
    source_rgb: Image.Image,
    result_rgb: Image.Image,
    *,
    color_lock: float = 0.0,
    tone_lock: float = 0.0,
    fit_action: str = "none",
    device: torch.device | str | None = None,
) -> Image.Image:
    """
    Applies independent edge-aware OkLab Color (a, b) and Tone (L) locking from `source_rgb`
    to `result_rgb`, preserving newly synthesized micro-detail and preventing halos.
    - color_lock: 0..100 (% strength for chroma / hue / white-balance lock)
    - tone_lock:  0..100 (% strength for local luminance / exposure lock)
    """
    w_ab = max(0.0, min(1.0, float(color_lock) / 100.0))
    w_l = max(0.0, min(1.0, float(tone_lock) / 100.0))
    if w_ab <= 0.0 and w_l <= 0.0:
        return result_rgb

    ref_pil = _resize_reference_pil(source_rgb.convert("RGB"), result_rgb.size, fit_action)
    sr_pil = result_rgb.convert("RGB")

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fallback cleanly to CPU if GPU memory is tight on huge outputs.
    def _run_on(target_dev: torch.device) -> Image.Image:
        sr_t = torch.from_numpy(np.asarray(sr_pil, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(target_dev)
        ref_t = torch.from_numpy(np.asarray(ref_pil, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(target_dev)

        sr_lab = _rgb_to_oklab(sr_t)
        ref_lab = _rgb_to_oklab(ref_t)
        delta = ref_lab - sr_lab

        smooth_delta = _fast_guided_filter(sr_lab[:, 0:1], delta, radius=16, eps=1e-2, work_max_side=512)

        out_l = sr_lab[:, 0:1] + w_l * smooth_delta[:, 0:1] if w_l > 0.0 else sr_lab[:, 0:1]
        if w_ab > 0.0:
            out_ab = sr_lab[:, 1:3] + w_ab * smooth_delta[:, 1:3]
        else:
            out_ab = sr_lab[:, 1:3]

        out_rgb = _oklab_to_rgb(torch.cat((out_l, out_ab), dim=1))
        out_np = (out_rgb[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(out_np, mode="RGB")

    try:
        return _run_on(dev)
    except torch.cuda.OutOfMemoryError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            return _run_on(torch.device("cpu"))
        raise


__all__ = ["apply_oklab_lock"]
