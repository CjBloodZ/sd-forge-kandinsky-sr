"""Forge Neo backend bridge: operations (bf16 + int8 ConvRot + manual-cast norms), ModelPatcher, and interrupts."""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from backend import memory_management, stream
from backend.operations import ForgeWeights, main_stream_worker, weights_manual_cast
from backend.operations_mixed_precision import mixed_precision_ops
from backend.patcher.base import ModelPatcher
from backend.state_dict import detect_quantization
from backend.utils import load_torch_file

log = logging.getLogger("KandinskySR")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[KandinskySR] %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


class KandinskySRInterrupted(Exception):
    """Raised when the user interrupts generation in Forge WebUI."""


def check_interrupted() -> None:
    """Checks Forge WebUI interruption flags and aborts cleanly if requested."""
    try:
        from modules import shared

        if getattr(shared.state, "interrupted", False) or getattr(shared.state, "stopping_generation", False):
            raise KandinskySRInterrupted("Interrupted by user")
    except KandinskySRInterrupted:
        raise
    except Exception:
        pass


@contextlib.contextmanager
def cuda_device_context(device: torch.device | str | None):
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                yield
                return
    yield


def cast_to_input(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return memory_management.cast_to(weight, dtype=x.dtype, device=x.device)


def cast_bias_weight(
    module: nn.Module,
    input_or_none: torch.Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    bias_dtype: torch.dtype | None = None,
):
    weight, bias, signal = weights_manual_cast(
        module,
        input_or_none,
        dtype=dtype,
        device=device,
        bias_dtype=bias_dtype,
    )
    return weight, bias, signal


@contextlib.contextmanager
def hold_cast_signal(weight, bias, signal):
    with main_stream_worker(weight, bias, signal):
        yield


def _get_disabled_quants(device: torch.device) -> set[str]:
    disabled: set[str] = set()
    if not memory_management.supports_nvfp4_compute(device):
        disabled.add("nvfp4")
    if not memory_management.supports_mxfp8_compute(device):
        disabled.add("mxfp8")
    if not memory_management.supports_fp8_compute(device):
        disabled.add("float8_e4m3fn")
        disabled.add("float8_e5m2")
    if not memory_management.supports_int8_compute(device):
        disabled.add("int8_tensorwise")
        disabled.add("convrot_w4a4")
        disabled.add("asym_w4a8_int8")
        disabled.add("w6a8_int8")
    return disabled


def build_operations(
    state_dict: dict[str, torch.Tensor] | None = None,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    load_device: torch.device | None = None,
):
    """
    Returns an operations namespace whose Linear, Conv2d, Conv3d, LayerNorm, and RMSNorm:
      1. Honour explicit `device` and `dtype` kwargs (unlike ForgeOperations which reads global current_device).
      2. Cast weights/biases per-call to input dtype & device (manual cast), so float32 norms over bf16 weights work.
      3. Natively support int8 ConvRot (`int8_tensorwise` + `convrot=True`) and other Comfy-Kitchen quantized weights.
    """
    load_device = load_device or memory_management.get_torch_device()
    quant_cfg = detect_quantization(state_dict, is_unet=True) if state_dict is not None else None

    if quant_cfg is not None:
        disabled = list(_get_disabled_quants(load_device))
        base_mp_ops = mixed_precision_ops(
            quant_config=quant_cfg,
            compute_dtype=compute_dtype,
            full_precision_mm=False,
            disabled=disabled,
        )
        BaseLinear = base_mp_ops.Linear
    else:
        BaseLinear = None

    class ManualCastOps:
        if BaseLinear is not None:
            Linear = BaseLinear
        else:

            class Linear(nn.Linear, ForgeWeights):
                def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                    super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
                    self.parameters_manual_cast = True

                def reset_parameters(self):
                    return None

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    weight, bias, signal = weights_manual_cast(self, x)
                    with main_stream_worker(weight, bias, signal):
                        return F.linear(x, weight, bias)

        class Conv2d(nn.Conv2d, ForgeWeights):
            def __init__(self, *args, device=None, dtype=None, **kwargs):
                super().__init__(*args, device=device, dtype=dtype, **kwargs)
                self.parameters_manual_cast = True

            def reset_parameters(self):
                return None

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return self._conv_forward(x, weight, bias)

        class Conv3d(nn.Conv3d, ForgeWeights):
            def __init__(self, *args, device=None, dtype=None, **kwargs):
                super().__init__(*args, device=device, dtype=dtype, **kwargs)
                self.parameters_manual_cast = True

            def reset_parameters(self):
                return None

            def _conv_forward(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
                if getattr(memory_management, "NVIDIA_CONV3D_WORKAROUND", False) and weight.dtype in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    out = torch.cudnn_convolution(
                        input,
                        weight,
                        self.padding,
                        self.stride,
                        self.dilation,
                        self.groups,
                        benchmark=False,
                        deterministic=False,
                        allow_tf32=True,
                    )
                    if bias is not None:
                        out += bias.reshape((1, -1) + (1,) * (out.ndim - 2))
                    return out
                return super()._conv_forward(input, weight, bias)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return self._conv_forward(x, weight, bias)

        class GroupNorm(nn.GroupNorm, ForgeWeights):
            def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True, device=None, dtype=None):
                super().__init__(num_groups, num_channels, eps=eps, affine=affine, device=device, dtype=dtype)
                self.parameters_manual_cast = True

            def reset_parameters(self):
                return None

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if not self.affine:
                    return F.group_norm(x, self.num_groups, None, None, self.eps)
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return F.group_norm(x, self.num_groups, weight, bias, self.eps)

        class LayerNorm(nn.LayerNorm, ForgeWeights):
            def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True, bias: bool = True, device=None, dtype=None):
                super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine, bias=bias, device=device, dtype=dtype)
                self.parameters_manual_cast = True

            def reset_parameters(self):
                return None

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if not self.elementwise_affine:
                    return F.layer_norm(x, self.normalized_shape, None, None, self.eps)
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)

        class RMSNorm(nn.RMSNorm, ForgeWeights):
            def __init__(self, normalized_shape, eps: float | None = None, elementwise_affine: bool = True, device=None, dtype=None):
                super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine, device=device, dtype=dtype)
                self.parameters_manual_cast = True
                self.bias = None

            def reset_parameters(self):
                self.bias = None
                return None

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if not self.elementwise_affine or self.weight is None:
                    return F.rms_norm(x, self.normalized_shape, None, self.eps)
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return F.rms_norm(x, self.normalized_shape, weight, self.eps)

    return ManualCastOps


def make_patcher(model: nn.Module, load_device: torch.device | None = None, offload_device: torch.device | None = None) -> ModelPatcher:
    load_device = load_device or memory_management.get_torch_device()
    offload_device = offload_device or memory_management.unet_offload_device()
    return ModelPatcher(model, load_device=load_device, offload_device=offload_device)


__all__ = [
    "KandinskySRInterrupted",
    "ModelPatcher",
    "build_operations",
    "cast_bias_weight",
    "cast_to_input",
    "check_interrupted",
    "cuda_device_context",
    "hold_cast_signal",
    "load_torch_file",
    "log",
    "make_patcher",
    "memory_management",
    "stream",
]
