"""FLUX.1 VAE loader and deterministic/fast tiled encode & decode for Kandinsky ImageSR 2.0 in Forge Neo."""

from __future__ import annotations

import copy
import math
import os
import torch
from transformers.modeling_utils import no_init_weights

from backend import memory_management
from backend.nn.vae import IntegratedAutoencoderKL
from backend.operations import using_forge_operations
from backend.state_dict import load_state_dict, state_dict_prefix_replace
from ..ops import load_torch_file, log, make_patcher

FLUX1_VAE_CONFIG = {
    "in_channels": 3,
    "out_channels": 3,
    "block_out_channels": [128, 256, 512, 512],
    "layers_per_block": 2,
    "latent_channels": 16,
    "use_quant_conv": False,
    "use_post_quant_conv": False,
}


def resolve_vae_tile_size(vae_tile: int, device: torch.device, max_tile_side: int = 1024) -> int:
    """Resolves 0 ('Auto') into a concrete pixel tile size based on GPU total VRAM."""
    if vae_tile and int(vae_tile) > 0:
        return max(128, int(vae_tile))
    try:
        total_gib = memory_management.get_total_memory(device) / float(2**30)
    except Exception:
        total_gib = 16.0
    if total_gib >= 14.0:
        return max_tile_side
    if total_gib >= 10.0:
        return min(512, max_tile_side)
    return min(256, max_tile_side)


def _vae_hann(length: int, start: bool, end: bool, device: torch.device) -> torch.Tensor:
    w = 0.5 - 0.5 * torch.cos(2.0 * math.pi * torch.arange(length, device=device, dtype=torch.float32) / length)
    if start:
        w[: length // 2] = 1.0
    if end:
        w[length // 2 :] = 1.0
    return w


def _vae_grid(length: int, side: int, overlap: float = 0.25) -> tuple[list[int], int]:
    """Aligned 16px tile starts and shared tile extent covering `length` pixels."""
    if length <= side:
        return [0], length
    side = max(128, (int(side) // 16) * 16)
    count = 1 + math.ceil((length - side) / max(16.0, side * (1.0 - overlap)))
    tile_len = min(side, math.ceil((length + (count - 1) * side * overlap) / count / 16.0) * 16)
    tile_len = max(16, min(length, tile_len))
    if count <= 1 or tile_len >= length:
        return [0], length
    positions = [round(i * (length - tile_len) / (count - 1) / 16.0) * 16 for i in range(count)]
    positions[-1] = length - tile_len
    return positions, tile_len


def _run_tiled_vae(
    fn,
    tensor: torch.Tensor,
    *,
    tile_size: int,
    overlap: float = 0.25,
    encode: bool,
) -> torch.Tensor:
    """Blends overlapping VAE tiles in output coordinates (pixel space for decode, latent space for encode)."""
    if tile_size <= 0:
        return fn(tensor)

    src_scale, dst_scale = (1, 8) if encode else (8, 1)
    h_px = tensor.shape[-2] * src_scale
    w_px = tensor.shape[-1] * src_scale
    ys, th = _vae_grid(h_px, tile_size, overlap)
    xs, tw = _vae_grid(w_px, tile_size, overlap)
    if len(ys) == 1 and len(xs) == 1:
        return fn(tensor)

    b = tensor.shape[0]
    out_c = 16 if encode else 3
    out_h = h_px // dst_scale
    out_w = w_px // dst_scale
    acc = None
    weights = None

    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            chunk = tensor[
                ...,
                y // src_scale : (y + th) // src_scale,
                x // src_scale : (x + tw) // src_scale,
            ]
            tile_out = fn(chunk).float()
            out_dev = tile_out.device
            if acc is None:
                acc = torch.zeros((b, out_c, out_h, out_w), device=out_dev, dtype=torch.float32)
                weights = torch.zeros((1, 1, out_h, out_w), device=out_dev, dtype=torch.float32)
            wh = _vae_hann(th // dst_scale, r == 0, r == len(ys) - 1, out_dev)
            ww = _vae_hann(tw // dst_scale, c == 0, c == len(xs) - 1, out_dev)
            win = (wh[:, None] * ww[None, :])[None, None]
            ry, rx = y // dst_scale, x // dst_scale
            acc[..., ry : ry + tile_out.shape[-2], rx : rx + tile_out.shape[-1]] += tile_out * win
            weights[..., ry : ry + tile_out.shape[-2], rx : rx + tile_out.shape[-1]] += win

    return acc.div_(weights.clamp_min_(1e-8))


def _normalize_flux_vae_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Handles standalone `ae.safetensors`, `first_stage_model.*`, or `vae.*` prefixes."""
    if "encoder.conv_in.weight" in sd and "decoder.conv_in.weight" in sd:
        return sd
    for prefix in ("first_stage_model.", "vae."):
        if any(k.startswith(prefix) for k in sd.keys()):
            sd = state_dict_prefix_replace(dict(sd), {prefix: ""}, filter_keys=True)
            if "encoder.conv_in.weight" in sd:
                return sd
    return sd


class FluxVAEHandle:
    """Wraps IntegratedAutoencoderKL in a Forge ModelPatcher with deterministic posterior-mode encode and fast fp16 decode."""

    def __init__(self, model: IntegratedAutoencoderKL, vae_dtype: torch.dtype, path: str):
        self.first_stage_model = model.eval()
        self.vae_dtype = vae_dtype
        self.latent_channels = int(model.embed_dim)
        self.device = memory_management.vae_device()
        self.offload_device = memory_management.vae_offload_device()
        self.first_stage_model.to(dtype=self.vae_dtype, device=self.offload_device)
        self.patcher = make_patcher(self.first_stage_model, load_device=self.device, offload_device=self.offload_device)
        self.path = path
        self._fast_decoder = None

    def memory_used_decode(self, latent_shape: tuple[int, ...], dtype: torch.dtype | None = None) -> int:
        dtype = dtype or self.vae_dtype
        return int(2178 * latent_shape[2] * latent_shape[3] * 64 * memory_management.dtype_size(dtype))

    @torch.inference_mode()
    def _encode_raw(self, pixels: torch.Tensor) -> torch.Tensor:
        x = (pixels.to(device=self.device) * 2.0 - 1.0).to(dtype=self.vae_dtype)
        z = self.first_stage_model.encoder(x)
        if self.first_stage_model.quant_conv is not None:
            z = self.first_stage_model.quant_conv(z)
        return z[:, : self.latent_channels].float()

    @torch.inference_mode()
    def encode_deterministic(self, pixels: torch.Tensor, tile_size: int = 0) -> torch.Tensor:
        """
        pixels: [B, 3, H, W] float in [0, 1] -> raw latent mean [B, 16, H/8, W/8] float32.
        Uses posterior.mode() (first 16 channels = mean) instead of Forge's posterior.sample().
        """
        return _run_tiled_vae(self._encode_raw, pixels, tile_size=tile_size, overlap=0.25, encode=True)

    @torch.inference_mode()
    def _decode_exact_raw(self, latent: torch.Tensor) -> torch.Tensor:
        z = latent.to(device=self.device, dtype=self.vae_dtype)
        out = self.first_stage_model.decode(z).float()
        return ((out + 1.0) / 2.0).clamp_(0.0, 1.0)

    @torch.inference_mode()
    def decode_exact(self, latent: torch.Tensor, tile_size: int = 0) -> torch.Tensor:
        """raw latents [B, 16, h, w] -> pixels [B, 3, H, W] float32 in [0, 1] in vae_dtype (bf16)."""
        return _run_tiled_vae(self._decode_exact_raw, latent, tile_size=tile_size, overlap=0.25, encode=False)

    def _get_fast_decoder(self):
        if self._fast_decoder is None:
            dec = copy.deepcopy(self.first_stage_model.decoder).to(
                device=self.device,
                dtype=torch.float16,
                memory_format=torch.channels_last,
            )
            dec.eval()
            pqc = None
            if self.first_stage_model.post_quant_conv is not None:
                pqc = copy.deepcopy(self.first_stage_model.post_quant_conv).to(
                    device=self.device,
                    dtype=torch.float16,
                    memory_format=torch.channels_last,
                )
                pqc.eval()
            self._fast_decoder = (dec, pqc)
        else:
            dec, pqc = self._fast_decoder
            if next(dec.parameters()).device != self.device:
                dec.to(device=self.device)
                if pqc is not None:
                    pqc.to(device=self.device)
        return self._fast_decoder

    def clear_fast_cache(self) -> None:
        self._fast_decoder = None

    @torch.inference_mode()
    def _decode_fast_raw(self, latent: torch.Tensor) -> torch.Tensor:
        dec, pqc = self._get_fast_decoder()
        z = latent.to(device=self.device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
        prev_accum = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        try:
            if pqc is not None:
                z = pqc(z)
            out = dec(z).float()
            return ((out + 1.0) / 2.0).clamp_(0.0, 1.0)
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_accum

    @torch.inference_mode()
    def decode_fast(self, latent: torch.Tensor, tile_size: int = 0) -> torch.Tensor:
        """
        Fast CUDA decode in float16 channels-last with fp16 tensor-core accumulation and optional tiling.
        """
        if self.device.type != "cuda":
            return self.decode_exact(latent, tile_size=tile_size)
        return _run_tiled_vae(self._decode_fast_raw, latent, tile_size=tile_size, overlap=0.25, encode=False)


def load_flux_vae(path: str) -> FluxVAEHandle:
    sd = load_torch_file(path, return_metadata=False)
    sd = _normalize_flux_vae_sd(sd)
    if "decoder.conv_in.weight" not in sd:
        raise ValueError(f"{os.path.basename(path)} does not look like a FLUX.1 VAE (ae.safetensors).")
    z_ch = int(sd["decoder.conv_in.weight"].shape[1])
    if z_ch != 16:
        raise ValueError(
            f"{os.path.basename(path)} has {z_ch} latent channels; Kandinsky ImageSR 2.0 requires the 16-channel FLUX.1 VAE (ae.safetensors)."
        )

    vae_dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float32])
    cfg = dict(FLUX1_VAE_CONFIG)
    cfg["use_quant_conv"] = "quant_conv.weight" in sd
    cfg["use_post_quant_conv"] = "post_quant_conv.weight" in sd

    with no_init_weights():
        with using_forge_operations(device=memory_management.cpu, dtype=vae_dtype, extra_dtype="vae"):
            model = IntegratedAutoencoderKL(**cfg)

    load_state_dict(model, sd, ignore_start="loss.", log_name="FluxVAE")
    log.info("Loaded FLUX.1 VAE: %s (%s)", os.path.basename(path), vae_dtype)
    return FluxVAEHandle(model, vae_dtype=vae_dtype, path=path)
