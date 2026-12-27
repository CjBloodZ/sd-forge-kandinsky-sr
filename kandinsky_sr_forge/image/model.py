"""Kandinsky ImageSR 2.0 transformer: Kandinsky 5 visual DiT with baked per-timestep modulation & xattn tables."""

from __future__ import annotations

import math
import torch
from torch import nn

from backend.operations import scaled_dot_product_attention
from ..kernels import fused
from ..ops import memory_management

RMS_EPS = torch.finfo(torch.float32).eps


def modulated_norm(norm: nn.Module, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (norm(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)


def modulation(mod: "Modulation", time_embed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return mod.out_layer(mod.activation(time_embed).to(dtype))


def gated_sum(x: torch.Tensor, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (x.float() + gate.float() * out.float()).type_as(x)


def rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return (freqs * x.float().unflatten(-1, (-1, 1, 2))).sum(-1).flatten(-2).type_as(x)


def sdpa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # q, k, v: (B, S, heads, head_dim) -> (B, S, heads * head_dim)
    out = scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2).flatten(2)


_NATTEN_STATE: dict[str, bool] = {}


def _neighborhood_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    """Exact non-causal 2D neighborhood attention with shifted edge windows (no external deps)."""
    b, h, w, heads, d = q.shape
    out = torch.empty_like(q)

    def _span(i: int, n: int):
        end = min(i + 16, n)
        starts = (torch.arange(i, end, device=q.device) - window // 2).clamp(0, n - window)
        left = max(0, min(i - window // 2, n - window))
        right = max(window, min(end + window // 2, n))
        delta = torch.arange(left, right, device=q.device)[None, :] - starts[:, None]
        return slice(i, end), slice(left, right), (delta >= 0) & (delta < window)

    def _flat(t: torch.Tensor) -> torch.Tensor:
        return t.flatten(1, 2).transpose(1, 2)

    for i in range(0, h, 16):
        rows, kr, mr = _span(i, h)
        for j in range(0, w, 16):
            cols, kc, mc = _span(j, w)
            mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(mr.size(0) * mc.size(0), -1)
            y = scaled_dot_product_attention(
                _flat(q[:, rows, cols]),
                _flat(k[:, kr, kc]),
                _flat(v[:, kr, kc]),
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
            )
            out[:, rows, cols] = y.transpose(1, 2).reshape(b, mr.size(0), mc.size(0), heads, d)
    return out


def flash_neighborhood_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """q, k, v: (B, H*W, heads, head_dim) -> (B, H*W, heads * head_dim) using 31x31 2D sliding window."""
    h, w = grid
    q2 = q.unflatten(1, (h, w))
    k2 = k.unflatten(1, (h, w))
    v2 = v.unflatten(1, (h, w))
    window = min(31, h, w)
    window -= 1 - window % 2

    if q2.is_cuda and q2.dtype == torch.bfloat16 and window == 31 and _NATTEN_STATE.get("usable", True):
        try:
            from natten.functional import na2d

            options = {}
            if torch.cuda.get_device_capability(q2.device) == (8, 9):
                options = {"backend": "cutlass-fna", "q_tile_shape": (16, 2), "kv_tile_shape": (16, 8)}
            out = na2d(q2, k2, v2.contiguous(), kernel_size=(window, window), dilation=1, **options)
            _NATTEN_STATE["usable"] = True
            return out.flatten(1, 2).flatten(2)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            _NATTEN_STATE["usable"] = False

    return _neighborhood_sdpa(q2, k2, v2, window).flatten(1, 2).flatten(2)


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int], operation_settings: dict):
        super().__init__()
        self.patch_size = patch_size
        operations = operation_settings["operations"]
        self.in_layer = operations.Linear(
            visual_dim,
            model_dim,
            bias=True,
            device=operation_settings.get("device"),
            dtype=operation_settings.get("dtype"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.movedim(1, -1)  # B C T H W -> B T H W C
        B, T, H, W, dim = x.shape
        pt, ph, pw = self.patch_size
        x = (
            x.view(B, T // pt, pt, H // ph, ph, W // pw, pw, dim)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .flatten(4, 7)
        )
        return self.in_layer(x)


class Modulation(nn.Module):
    def __init__(self, time_dim: int, model_dim: int, num_params: int, operation_settings: dict):
        super().__init__()
        self.activation = nn.SiLU()
        operations = operation_settings["operations"]
        self.out_layer = operations.Linear(
            time_dim,
            num_params * model_dim,
            bias=True,
            device=operation_settings.get("device"),
            dtype=operation_settings.get("dtype"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.activation(x))


class SelfAttention(nn.Module):
    def __init__(
        self,
        num_channels: int,
        head_dim: int,
        operation_settings: dict,
        inner_dim: int | None = None,
        fused_qkv: bool = False,
    ):
        super().__init__()
        inner_dim = inner_dim or num_channels
        assert inner_dim % head_dim == 0
        self.num_heads = inner_dim // head_dim
        self.head_dim = head_dim
        self.num_chunks = 2
        self.fused_qkv = bool(fused_qkv)

        operations = operation_settings["operations"]
        device = operation_settings.get("device")
        dtype = operation_settings.get("dtype")

        if self.fused_qkv:
            self.qkv = operations.Linear(num_channels, 3 * inner_dim, bias=True, device=device, dtype=dtype)
            self.to_query = None
            self.to_key = None
            self.to_value = None
        else:
            self.qkv = None
            self.to_query = operations.Linear(num_channels, inner_dim, bias=True, device=device, dtype=dtype)
            self.to_key = operations.Linear(num_channels, inner_dim, bias=True, device=device, dtype=dtype)
            self.to_value = operations.Linear(num_channels, inner_dim, bias=True, device=device, dtype=dtype)
        self.query_norm = operations.RMSNorm(head_dim, device=device, dtype=dtype)
        self.key_norm = operations.RMSNorm(head_dim, device=device, dtype=dtype)
        self.out_layer = operations.Linear(inner_dim, num_channels, bias=True, device=device, dtype=dtype)

    def _norm_and_rope(self, proj: torch.Tensor, freqs: torch.Tensor, norm_fn: nn.Module) -> torch.Tensor:
        result = proj.view(*proj.shape[:-1], self.num_heads, -1)
        return rope(norm_fn(result.float()).type_as(result), freqs)

    def _compute_qk(self, x: torch.Tensor, freqs: torch.Tensor, proj_fn: nn.Module, norm_fn: nn.Module) -> torch.Tensor:
        return self._norm_and_rope(proj_fn(x), freqs, norm_fn)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid: tuple[int, int] | None, neighborhood_attn: bool) -> torch.Tensor:
        if neighborhood_attn:
            if grid is None:
                raise ValueError("grid is required for Flash neighborhood attention.")
            return flash_neighborhood_attention(q, k, v, grid)
        return sdpa_attention(q, k, v)

    def _forward_exact(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        grid: tuple[int, int] | None = None,
        neighborhood_attn: bool = False,
    ) -> torch.Tensor:
        if self.fused_qkv:
            q_raw, k_raw, v_raw = self.qkv(x).chunk(3, dim=-1)
            q = self._norm_and_rope(q_raw, freqs, self.query_norm)
            k = self._norm_and_rope(k_raw, freqs, self.key_norm)
            v = v_raw.view(*x.shape[:-1], self.num_heads, -1)
        else:
            if x.shape[1] > 8192:
                def process_chunks(proj_fn, norm_fn):
                    x_chunks = torch.chunk(x, self.num_chunks, dim=1)
                    f_chunks = torch.chunk(freqs, self.num_chunks, dim=1)
                    return torch.cat([self._compute_qk(xc, fc, proj_fn, norm_fn) for xc, fc in zip(x_chunks, f_chunks)], dim=1)

                q = process_chunks(self.to_query, self.query_norm)
                k = process_chunks(self.to_key, self.key_norm)
            else:
                q = self._compute_qk(x, freqs, self.to_query, self.query_norm)
                k = self._compute_qk(x, freqs, self.to_key, self.key_norm)
            v = self.to_value(x).view(*x.shape[:-1], self.num_heads, -1)
        return self.out_layer(self._attend(q, k, v, grid, neighborhood_attn))

    def forward_fused(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        grid: tuple[int, int] | None = None,
        neighborhood_attn: bool = False,
    ) -> torch.Tensor:
        heads = self.num_heads
        wq = memory_management.cast_to(self.query_norm.weight, dtype=torch.float32, device=x.device)
        wk = memory_management.cast_to(self.key_norm.weight, dtype=torch.float32, device=x.device)
        if self.fused_qkv:
            q_raw, k_raw, v_raw = self.qkv(x).chunk(3, dim=-1)
        else:
            q_raw = self.to_query(x)
            k_raw = self.to_key(x)
            v_raw = self.to_value(x)
        q = fused.rms_rope(q_raw.view(*x.shape[:-1], heads, -1), wq, freqs, RMS_EPS)
        k = fused.rms_rope(k_raw.view(*x.shape[:-1], heads, -1), wk, freqs, RMS_EPS)
        v = v_raw.view(*x.shape[:-1], heads, -1)
        return self.out_layer(self._attend(q, k, v, grid, neighborhood_attn))

    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        grid: tuple[int, int] | None = None,
        neighborhood_attn: bool = False,
    ) -> torch.Tensor:
        return self._forward_exact(x, freqs, grid=grid, neighborhood_attn=neighborhood_attn)


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int, operation_settings: dict):
        super().__init__()
        operations = operation_settings["operations"]
        device = operation_settings.get("device")
        dtype = operation_settings.get("dtype")
        self.in_layer = operations.Linear(dim, ff_dim, bias=False, device=device, dtype=dtype)
        self.activation = nn.GELU()
        self.out_layer = operations.Linear(ff_dim, dim, bias=False, device=device, dtype=dtype)
        self.num_chunks = 4

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.activation(self.in_layer(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8192:
            return torch.cat([self._forward(c) for c in torch.chunk(x, self.num_chunks, dim=1)], dim=1)
        return self._forward(x)


class Block(nn.Module):
    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        operation_settings: dict,
        inner_dim: int | None = None,
        baked_visual_modulation: bool = False,
        fused_qkv: bool = False,
    ):
        super().__init__()
        operations = operation_settings["operations"]
        device = operation_settings.get("device")
        dtype = operation_settings.get("dtype")

        if baked_visual_modulation:
            self.visual_modulation = None
            self.visual_modulation_table = nn.Parameter(
                torch.empty(num_timesteps, 6 * model_dim, device=device, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.visual_modulation = Modulation(time_dim, model_dim, 9, operation_settings=operation_settings)
            self.visual_modulation_table = None
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.self_attention = SelfAttention(
            model_dim,
            head_dim,
            operation_settings=operation_settings,
            inner_dim=inner_dim,
            fused_qkv=fused_qkv,
        )
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)
        self.xattn_bias_table = nn.Parameter(
            torch.empty(num_timesteps, model_dim, device=device, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        time_embed: torch.Tensor,
        freqs: torch.Tensor,
        t_index: int,
        fast: bool = False,
        grid: tuple[int, int] | None = None,
        neighborhood_attn: bool = False,
    ) -> torch.Tensor:
        if self.visual_modulation_table is not None:
            mod = memory_management.cast_to(
                self.visual_modulation_table[t_index], dtype=x.dtype, device=x.device
            ).view(1, 1, -1)
            shift, scale, gate, ff_shift, ff_scale, ff_gate = mod.chunk(6, dim=-1)
        else:
            attn, _, ff = modulation(self.visual_modulation, time_embed, x.dtype).unsqueeze(1).chunk(3, dim=-1)
            shift, scale, gate = attn.chunk(3, dim=-1)
            ff_shift, ff_scale, ff_gate = ff.chunk(3, dim=-1)
        bias = memory_management.cast_to(self.xattn_bias_table[t_index], dtype=torch.float32, device=x.device)
        if fast:
            out = self.self_attention.forward_fused(
                fused.adaln(x, shift, scale, x.dtype),
                freqs,
                grid=grid,
                neighborhood_attn=neighborhood_attn,
            )
            x, out = fused.residual_adaln(x, gate, out, ff_shift, ff_scale, x.dtype, bias=bias)
            return gated_sum(x, self.feed_forward(out), ff_gate)
        out = self.self_attention(
            modulated_norm(self.self_attention_norm, x, shift, scale),
            freqs,
            grid=grid,
            neighborhood_attn=neighborhood_attn,
        )
        x = gated_sum(x, out, gate)
        x = (x.float() + bias).type_as(x)
        out = self.feed_forward(modulated_norm(self.feed_forward_norm, x, ff_shift, ff_scale))
        return gated_sum(x, out, ff_gate)


class OutLayer(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int], operation_settings: dict):
        super().__init__()
        self.patch_size = patch_size
        operations = operation_settings["operations"]
        device = operation_settings.get("device")
        dtype = operation_settings.get("dtype")

        self.modulation = Modulation(time_dim, model_dim, 2, operation_settings=operation_settings)
        self.norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=device, dtype=dtype)
        self.out_layer = operations.Linear(
            model_dim,
            math.prod(patch_size) * visual_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        shift, scale = modulation(self.modulation, time_embed, x.dtype).unsqueeze(1).chunk(2, dim=-1)
        x = self.out_layer(modulated_norm(self.norm, x, shift, scale))
        B, (H, W), (ph, pw) = x.shape[0], grid, self.patch_size[1:]
        return x.view(B, H, W, -1, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(B, -1, H * ph, W * pw)


def rope_freqs(axes_dims: tuple[int, ...], grid: tuple[int, int], device: torch.device) -> torch.Tensor:
    h, w = grid
    args = []
    for axis, (dim, n) in enumerate(zip(axes_dims, (1, h, w))):
        freq = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, dtype=torch.float32) / (dim // 2)).to(device)
        a = torch.outer(torch.arange(n, dtype=torch.float32, device=device), freq)
        shape = [1, 1, 1, dim // 2]
        shape[axis] = n
        args.append(a.view(shape).expand(1, h, w, dim // 2))
    args_cat = torch.cat(args, dim=-1).reshape(1, h * w, 1, -1)
    cos, sin = torch.cos(args_cat), torch.sin(args_cat)
    return torch.stack([cos, -sin, sin, cos], dim=-1).view(*args_cat.shape, 2, 2)


class KandinskyImageSR(nn.Module):
    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: tuple[int, int, int] = (32, 48, 48),
        num_timesteps: int = 19,
        block_dims: list[tuple[int, int]] | None = None,
        baked_visual_modulation: bool = False,
        fused_qkv: bool = False,
        is_flash: bool = False,
        bridge_block_index: int = 35,
        device=None,
        dtype=None,
        operations=None,
    ):
        super().__init__()
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}
        self.patch_size = tuple(patch_size)
        self.axes_dims = tuple(axes_dims)
        self.dtype = dtype
        self.is_flash = bool(is_flash)
        self.bridge_block_index = int(bridge_block_index)

        self.visual_embeddings = VisualEmbeddings(
            math.prod(patch_size) * in_visual_dim,
            model_dim,
            self.patch_size,
            operation_settings=operation_settings,
        )
        if block_dims is None:
            resolved_dims = [(model_dim, ff_dim) for _ in range(num_visual_blocks)]
        else:
            if len(block_dims) != num_visual_blocks:
                raise ValueError(f"Expected {num_visual_blocks} block_dims entries, got {len(block_dims)}")
            resolved_dims = block_dims

        self.visual_transformer_blocks = nn.ModuleList(
            [
                Block(
                    model_dim,
                    time_dim,
                    block_ff_dim,
                    sum(axes_dims),
                    num_timesteps,
                    operation_settings,
                    inner_dim=inner_dim,
                    baked_visual_modulation=baked_visual_modulation,
                    fused_qkv=fused_qkv,
                )
                for inner_dim, block_ff_dim in resolved_dims
            ]
        )
        if self.is_flash:
            self.bridge = operations.Linear(model_dim, model_dim, bias=False, device=device, dtype=dtype)
            self.bridge_bias = nn.Parameter(
                torch.empty(model_dim, device=device, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.bridge = None
            self.bridge_bias = None
        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, self.patch_size, operation_settings=operation_settings)
        self.time_embed_table = nn.Parameter(
            torch.empty(num_timesteps, time_dim, device=device, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor, t_index: int, fast: bool = False) -> torch.Tensor:
        B, _, H, W = x.shape
        grid = (H // self.patch_size[1], W // self.patch_size[2])
        time_embed = memory_management.cast_to(self.time_embed_table[t_index], dtype=torch.float32, device=x.device).expand(B, -1)
        freqs = rope_freqs(self.axes_dims, grid, x.device)
        x = self.visual_embeddings(x.unsqueeze(2)).flatten(1, 3)

        for i, block in enumerate(self.visual_transformer_blocks):
            if self.bridge is not None and i == self.bridge_block_index:
                b_bias = memory_management.cast_to(self.bridge_bias, dtype=torch.float32, device=x.device)
                x = (x.float() + self.bridge(x).float() + b_bias).type_as(x)
            x = block(
                x,
                time_embed,
                freqs,
                t_index,
                fast=fast,
                grid=grid,
                neighborhood_attn=self.is_flash,
            )
        return self.out_layer(x, time_embed, grid)
