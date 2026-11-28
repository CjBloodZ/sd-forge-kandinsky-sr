"""FLUX.1 VAE loader and deterministic/fast tile encode & decode for Kandinsky ImageSR 2.0 in Forge Neo."""

from __future__ import annotations

import copy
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


def _normalize_flux_vae_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Handles standalone `ae.safetensors`, `first_stage_model.*`, or `vae.*` prefixes."""
    if "encoder.conv_in.weight" in sd and "decoder.conv_in.weight" in sd:
        return sd
    for prefix in ("first_stage_model.", "vae."):
        if any(k.startswith(prefix) for k in sd.keys()):
            sd = state_dict_prefix_replace(dict(sd), {prefix: ""}, filter_keys=True)
            if "encoder.conv_in.weight" in sd:
                return sd
    # BFL raw checkpoint key names fallback (`encoder.down.0...` is already standard in ae.safetensors)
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
        # 2178 * H_lat * W_lat * 64 * elem_bytes (matches Forge's VAE estimator)
        return int(2178 * latent_shape[2] * latent_shape[3] * 64 * memory_management.dtype_size(dtype))

    @torch.inference_mode()
    def encode_deterministic(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        pixels: [B, 3, H, W] float in [0, 1] -> raw latent mean [B, 16, H/8, W/8] float32.
        Uses posterior.mode() (first 16 channels = mean) instead of Forge's posterior.sample(),
        matching ComfyUI's DiagonalGaussianRegularizer(sample=False) and Kandinsky ImageSR's reference.
        """
        x = (pixels.to(device=self.device) * 2.0 - 1.0).to(dtype=self.vae_dtype)
        z = self.first_stage_model.encoder(x)
        if self.first_stage_model.quant_conv is not None:
            z = self.first_stage_model.quant_conv(z)
        return z[:, : self.latent_channels].float()

    @torch.inference_mode()
    def decode_exact(self, latent: torch.Tensor) -> torch.Tensor:
        """raw latents [B, 16, h, w] -> pixels [B, 3, H, W] float32 in [0, 1] in vae_dtype (bf16)."""
        z = latent.to(device=self.device, dtype=self.vae_dtype)
        out = self.first_stage_model.decode(z).float()
        return ((out + 1.0) / 2.0).clamp_(0.0, 1.0)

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
    def decode_fast(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Fast CUDA decode in float16 channels-last with fp16 tensor-core accumulation.
        FLUX.1 decoder activations peak around ~2,100, well inside float16's 65,504 range.
        """
        if self.device.type != "cuda":
            return self.decode_exact(latent)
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
