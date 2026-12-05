"""Loader for Kandinsky ImageSR 2.0 safetensors (official, int8_convrot, Prune-2.7B, bf16)."""

from __future__ import annotations

import json
import os
import torch

from ..ops import build_operations, load_torch_file, log, make_patcher, memory_management
from .model import KandinskyImageSR

_RELEASE_CONFIG = {
    "attention_type": "regular",
    "axes_dims": [32, 48, 48],
    "baked_latent_size": 128,
    "baked_timesteps": [
        0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207,
        0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
    ],
    "ff_dim": 10240,
    "in_visual_dim": 16,
    "model_dim": 2560,
    "num_visual_blocks": 50,
    "out_visual_dim": 16,
    "patch_size": [1, 2, 2],
    "time_dim": 512,
    "visual_cond": False,
}

_ARCH_KEYS = (
    "in_visual_dim",
    "out_visual_dim",
    "time_dim",
    "patch_size",
    "model_dim",
    "ff_dim",
    "num_visual_blocks",
    "axes_dims",
)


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

    @property
    def supports_x1(self) -> bool:
        return any(abs(t - 0.05) <= 1e-6 for t in self.baked_timesteps)

    def timestep_index(self, timestep: float) -> int:
        for i, t in enumerate(self.baked_timesteps):
            if abs(t - timestep) <= 1e-6:
                return i
        raise ValueError(f"Timestep {timestep} is not baked into this model; available: {self.baked_timesteps}")


def _is_raw_imagesr_state_dict(state_dict: dict[str, torch.Tensor]) -> bool:
    return all(
        k in state_dict
        for k in (
            "time_embed_table",
            "visual_embeddings.in_layer.weight",
            "out_layer.out_layer.weight",
            "visual_transformer_blocks.0.xattn_bias_table",
        )
    )


def _parse_checkpoint_config(path: str, state_dict: dict[str, torch.Tensor], metadata: dict[str, str]):
    meta = metadata or {}

    # Format 1: PedroMarinhoDev checkpoints (model == "kandinsky_image_sr_2.0")
    if meta.get("model") == "kandinsky_image_sr_2.0":
        arch = json.loads(meta["architecture"])
        if arch.pop("visual_cond", False):
            raise ValueError("visual_cond checkpoints are not supported.")
        arch.pop("baked_latent_size", None)
        return arch, meta

    # Format 2: lvladikov / official single-file checkpoints (format == "kandinsky-imagesr-2.0" or raw release file)
    if meta.get("format") == "kandinsky-imagesr-2.0" or _is_raw_imagesr_state_dict(state_dict):
        beside_cfg = os.path.join(os.path.dirname(path), "config.json")
        if meta.get("config"):
            cfg = json.loads(meta["config"])
        elif os.path.isfile(beside_cfg):
            with open(beside_cfg, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        else:
            cfg = dict(_RELEASE_CONFIG)

        if cfg.get("visual_cond", False):
            raise ValueError("visual_cond checkpoints are not supported.")
        if cfg.get("attention_type", "regular") != "regular":
            raise ValueError(f"Unsupported Kandinsky ImageSR attention_type: {cfg.get('attention_type')!r}")
        if not cfg.get("baked_timesteps"):
            raise ValueError(f"{os.path.basename(path)} is missing baked_timesteps in its config.")

        arch = {k: cfg[k] for k in _ARCH_KEYS if k in cfg}
        normalized_meta = {
            "baked_timesteps": json.dumps(cfg["baked_timesteps"]),
            "default_timesteps": json.dumps({"1": 0.05, "2": 0.15, "4": 0.244}),
            "tile_size": str(int(cfg.get("baked_latent_size", 128)) * 8),
            "overlap": "0.25",
            "vae_scaling_factor": "0.3611",
        }
        return arch, normalized_meta

    raise ValueError(
        f"{os.path.basename(path)} is not a supported Kandinsky ImageSR 2.0 safetensors file "
        "(expected kandinsky_image_sr_2.0 or kandinsky-imagesr-2.0 / Prune-2.7B)."
    )


def load_image_sr(path: str, dtype: torch.dtype | None = None) -> ImageSR:
    load_device = memory_management.get_torch_device()
    offload_device = memory_management.unet_offload_device()
    if dtype is None:
        dtype = torch.bfloat16 if memory_management.should_use_bf16(load_device) else torch.float32

    state_dict, metadata = load_torch_file(path, return_metadata=True)
    arch, normalized_meta = _parse_checkpoint_config(path, state_dict, metadata)

    num_blocks = int(arch.get("num_visual_blocks", 50))
    baked_visual_modulation = "visual_transformer_blocks.0.visual_modulation_table" in state_dict
    block_dims: list[tuple[int, int]] = []
    for i in range(num_blocks):
        prefix = f"visual_transformer_blocks.{i}."
        q_key = prefix + "self_attention.to_query.weight"
        ff_key = prefix + "feed_forward.in_layer.weight"
        if q_key not in state_dict or ff_key not in state_dict:
            raise ValueError(f"Block {i} tensors are missing from {os.path.basename(path)}")
        block_dims.append((int(state_dict[q_key].shape[0]), int(state_dict[ff_key].shape[0])))

    size_gb = sum(t.numel() * t.element_size() for t in state_dict.values()) / (2**30)
    operations = build_operations(state_dict, compute_dtype=dtype, load_device=load_device)
    model = KandinskyImageSR(
        **arch,
        num_timesteps=len(json.loads(normalized_meta["baked_timesteps"])),
        block_dims=block_dims,
        baked_visual_modulation=baked_visual_modulation,
        device=offload_device,
        dtype=dtype,
        operations=operations,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    patcher = make_patcher(model, load_device=load_device, offload_device=offload_device)
    image_sr = ImageSR(patcher, normalized_meta, path=path)

    head_dim = sum(arch.get("axes_dims", (32, 48, 48)))
    first_heads = block_dims[0][0] // head_dim if block_dims else 0
    first_ff = block_dims[0][1] if block_dims else arch.get("ff_dim", 0)
    log.info(
        "Loaded Kandinsky ImageSR 2.0: %s (%.2f GiB, blocks=%d, heads=%d, ff=%d, x1=%s, compute=%s)",
        os.path.basename(path),
        size_gb,
        num_blocks,
        first_heads,
        first_ff,
        image_sr.supports_x1,
        dtype,
    )
    return image_sr
