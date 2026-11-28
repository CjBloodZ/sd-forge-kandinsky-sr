"""Loader for Kandinsky ImageSR 2.0 safetensors (both bf16 and int8_convrot)."""

from __future__ import annotations

import json
import os
import torch

from ..ops import build_operations, load_torch_file, log, make_patcher, memory_management
from .model import KandinskyImageSR


class ImageSR:
    """Loaded KandinskyImageSR transformer inside a Forge ModelPatcher, with metadata settings."""

    def __init__(self, patcher, metadata: dict[str, str], path: str):
        self.patcher = patcher
        self.path = path
        self.baked_timesteps: list[float] = json.loads(metadata["baked_timesteps"])
        self.default_timesteps: dict[int, float] = {int(k): v for k, v in json.loads(metadata["default_timesteps"]).items()}
        self.tile_size: int = int(metadata["tile_size"])
        self.overlap: float = float(metadata["overlap"])
        self.scaling_factor: float = float(metadata["vae_scaling_factor"])

    def timestep_index(self, timestep: float) -> int:
        for i, t in enumerate(self.baked_timesteps):
            if abs(t - timestep) <= 1e-6:
                return i
        raise ValueError(f"Timestep {timestep} is not baked into this model; available: {self.baked_timesteps}")


def load_image_sr(path: str, dtype: torch.dtype | None = None) -> ImageSR:
    load_device = memory_management.get_torch_device()
    offload_device = memory_management.unet_offload_device()
    if dtype is None:
        dtype = torch.bfloat16 if memory_management.should_use_bf16(load_device) else torch.float32

    state_dict, metadata = load_torch_file(path, return_metadata=True)
    if not metadata or metadata.get("model") != "kandinsky_image_sr_2.0":
        raise ValueError(
            f"{os.path.basename(path)} is not a Kandinsky ImageSR 2.0 safetensors file "
            "(expected kandinsky_image_sr_2.0_bf16.safetensors or kandinsky_image_sr_2.0_int8_convrot.safetensors)."
        )

    arch = json.loads(metadata["architecture"])
    if arch.pop("visual_cond", False):
        raise ValueError("visual_cond checkpoints are not supported.")
    arch.pop("baked_latent_size", None)

    size_gb = sum(t.numel() * t.element_size() for t in state_dict.values()) / (2**30)
    operations = build_operations(state_dict, compute_dtype=dtype, load_device=load_device)
    model = KandinskyImageSR(
        **arch,
        num_timesteps=len(json.loads(metadata["baked_timesteps"])),
        device=offload_device,
        dtype=dtype,
        operations=operations,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    patcher = make_patcher(model, load_device=load_device, offload_device=offload_device)
    log.info("Loaded Kandinsky ImageSR 2.0: %s (%.2f GiB, compute=%s)", os.path.basename(path), size_gb, dtype)
    return ImageSR(patcher, metadata, path=path)
