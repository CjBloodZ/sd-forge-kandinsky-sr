"""Model discovery and caching for Kandinsky ImageSR 2.0 in Forge / Forge Neo."""

from __future__ import annotations

import gc
import os
from typing import Any

import torch

from backend import memory_management
from .ops import log

EXTENSIONS = (".safetensors", ".sft", ".pt", ".ckpt")


def _extension_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _models_root() -> str:
    try:
        from modules import shared

        if getattr(shared, "models_path", None):
            return shared.models_path
    except Exception:
        pass
    return os.path.abspath(os.path.join(_extension_root(), "..", "..", "models"))


def _get_cmd_opts():
    try:
        from modules import shared

        return getattr(shared, "cmd_opts", None)
    except Exception:
        return None


def _iter_opt_paths(cmd_opts, *attr_names: str) -> list[str]:
    """Extracts string/Path directories from single or list CLI options in shared.cmd_opts."""
    if cmd_opts is None:
        return []
    out: list[str] = []
    for attr in attr_names:
        val = getattr(cmd_opts, attr, None)
        if not val:
            continue
        if isinstance(val, (list, tuple, set)):
            items = val
        else:
            items = [val]
        for item in items:
            if not item:
                continue
            path_str = os.fspath(item).strip()
            if path_str and os.path.isdir(path_str):
                out.append(os.path.abspath(path_str))
    return out


def _append_unique_root(roots: list[tuple[str, str]], seen_dirs: set[str], tag: str, directory: str) -> None:
    if not directory or not os.path.isdir(directory):
        return
    try:
        key = os.path.normcase(os.path.realpath(directory))
    except OSError:
        key = os.path.normcase(os.path.abspath(directory))
    if key in seen_dirs:
        return
    seen_dirs.add(key)
    roots.append((tag, os.path.abspath(directory)))


def get_primary_kandinsky_dir() -> str:
    root = _models_root()
    for name in ("kandinskysr", "kandinsky-sr", "KandinskySR"):
        candidate = os.path.join(root, name)
        if os.path.isdir(candidate):
            return candidate
    default_dir = os.path.join(root, "kandinskysr")
    os.makedirs(default_dir, exist_ok=True)
    return default_dir


def _scan_dir(directory: str) -> list[str]:
    if not os.path.isdir(directory):
        return []
    found: list[str] = []
    for root, _dirs, files in os.walk(directory):
        for fn in sorted(files):
            if fn.lower().endswith(EXTENSIONS):
                found.append(os.path.join(root, fn))
    return found


def _format_label(full_path: str, base_dirs: list[tuple[str, str]]) -> str:
    norm = os.path.abspath(full_path)
    for prefix_tag, base in base_dirs:
        base_abs = os.path.abspath(base)
        if norm.lower().startswith(base_abs.lower() + os.sep.lower()):
            rel = os.path.relpath(norm, base_abs).replace("\\", "/")
            return f"{rel}" if not prefix_tag else f"[{prefix_tag}] {rel}"
    return os.path.basename(norm)


def _extra_kandinsky_roots_from_cmd_opts(cmd_opts) -> list[str]:
    """Finds kandinskysr / kandinsky-sr folders inside --data-dir or --forge-ref-*-home."""
    found: list[str] = []
    for base in _iter_opt_paths(cmd_opts, "data_dir", "forge_ref_comfy_home", "forge_ref_a1111_home"):
        for sub in (
            os.path.join(base, "models", "kandinskysr"),
            os.path.join(base, "models", "kandinsky-sr"),
            os.path.join(base, "models", "KandinskySR"),
            os.path.join(base, "kandinskysr"),
            os.path.join(base, "kandinsky-sr"),
        ):
            if os.path.isdir(sub):
                found.append(sub)
    return found


def scan_image_sr_models() -> dict[str, str]:
    """Returns {display_label: absolute_path} for Kandinsky ImageSR 2.0 checkpoints."""
    root = _models_root()
    k_dir = get_primary_kandinsky_dir()
    ext_models = os.path.join(_extension_root(), "models")
    cmd_opts = _get_cmd_opts()

    search_roots: list[tuple[str, str]] = []
    seen_dirs: set[str] = set()

    # 1. Primary models/kandinskysr/ folder
    _append_unique_root(search_roots, seen_dirs, "", k_dir)

    # 2. kandinskysr folders inside --data-dir / --forge-ref-comfy-home / --forge-ref-a1111-home
    for extra_k in _extra_kandinsky_roots_from_cmd_opts(cmd_opts):
        _append_unique_root(search_roots, seen_dirs, "", extra_k)

    # 3. Standard Forge model folders
    _append_unique_root(search_roots, seen_dirs, "diffusion_models", os.path.join(root, "diffusion_models"))
    _append_unique_root(search_roots, seen_dirs, "unet", os.path.join(root, "unet"))
    _append_unique_root(search_roots, seen_dirs, "Stable-diffusion", os.path.join(root, "Stable-diffusion"))

    # 4. Custom CLI paths from webui-user.bat (--ckpt-dir, --ckpt-dirs, --forge-ref-comfy-home, --forge-ref-comfy-yaml, etc.)
    for cli_dir in _iter_opt_paths(cmd_opts, "ckpt_dir", "ckpt_dirs"):
        tag = os.path.basename(cli_dir.rstrip("\\/")) or "ckpt"
        _append_unique_root(search_roots, seen_dirs, tag, cli_dir)

    # 5. Extension-local models fallback
    _append_unique_root(search_roots, seen_dirs, "ext", ext_models)

    primary_matches: dict[str, str] = {}
    fallback_matches: dict[str, str] = {}
    seen_paths: set[str] = set()

    for tag, folder in search_roots:
        for path in _scan_dir(folder):
            try:
                norm = os.path.normcase(os.path.realpath(path))
            except OSError:
                norm = os.path.normcase(os.path.abspath(path))
            if norm in seen_paths:
                continue
            seen_paths.add(norm)

            low = os.path.basename(path).lower()
            label = _format_label(path, search_roots)

            if "kandinsky_image_sr" in low or "imagesr" in low:
                primary_matches[label] = path
            elif tag == "" and not any(
                excl in low
                for excl in ("vae", "kvae", "ae.safetensors", "ae_", "flux_ae", "vsr", "latent_upscaler")
            ):
                fallback_matches[label] = path

    result = dict(primary_matches)
    for k, v in fallback_matches.items():
        if k not in result:
            result[k] = v
    return result


def scan_image_vae_models() -> dict[str, str]:
    """Returns {display_label: absolute_path} for FLUX.1 VAE (`ae.safetensors`) files."""
    root = _models_root()
    k_dir = get_primary_kandinsky_dir()
    ext_models = os.path.join(_extension_root(), "models")
    cmd_opts = _get_cmd_opts()

    search_roots: list[tuple[str, str]] = []
    seen_dirs: set[str] = set()

    # 1. Primary models/kandinskysr/ folder & referenced kandinskysr folders
    _append_unique_root(search_roots, seen_dirs, "", k_dir)
    for extra_k in _extra_kandinsky_roots_from_cmd_opts(cmd_opts):
        _append_unique_root(search_roots, seen_dirs, "", extra_k)

    # 2. Standard Forge VAE folders
    _append_unique_root(search_roots, seen_dirs, "VAE", os.path.join(root, "VAE"))
    _append_unique_root(search_roots, seen_dirs, "vae", os.path.join(root, "vae"))

    # 3. Custom CLI VAE paths from webui-user.bat (--vae-dir, --vae-dirs, --forge-ref-comfy-home, --forge-ref-comfy-yaml, etc.)
    for cli_dir in _iter_opt_paths(cmd_opts, "vae_dir", "vae_dirs"):
        tag = os.path.basename(cli_dir.rstrip("\\/")) or "VAE"
        _append_unique_root(search_roots, seen_dirs, tag, cli_dir)

    # 4. Extension-local models fallback
    _append_unique_root(search_roots, seen_dirs, "ext", ext_models)

    preferred: dict[str, str] = {}
    other_vaes: dict[str, str] = {}
    seen_paths: set[str] = set()

    for tag, folder in search_roots:
        for path in _scan_dir(folder):
            try:
                norm = os.path.normcase(os.path.realpath(path))
            except OSError:
                norm = os.path.normcase(os.path.abspath(path))
            if norm in seen_paths:
                continue
            seen_paths.add(norm)

            low = os.path.basename(path).lower()
            if any(excl in low for excl in ("kandinsky_image_sr", "imagesr", "kandinsky6_", "kvae", "latent_upscaler")):
                continue

            label = _format_label(path, search_roots)
            if low in ("ae.safetensors", "ae.sft") or "flux" in low or (tag == "" and ("ae" in low or "vae" in low)):
                preferred[label] = path
            else:
                other_vaes[label] = path

    result = dict(preferred)
    for k, v in other_vaes.items():
        if k not in result:
            result[k] = v
    return result


def default_choice(choices: list[str], preferred_substrings: tuple[str, ...] = ()) -> str | None:
    if not choices:
        return None
    for sub in preferred_substrings:
        for item in choices:
            if sub.lower() in item.lower():
                return item
    return choices[0]


def unload_forge_sd_models() -> None:
    """Unloads active Forge checkpoints from VRAM."""
    try:
        import modules.sd_models

        modules.sd_models.unload_model_weights()
    except Exception:
        pass
    try:
        import modules.devices as devices

        devices.torch_gc()
    except Exception:
        pass
    memory_management.soft_empty_cache()


class KandinskyModelCache:
    """Holds loaded ImageSR and FluxVAE handles so consecutive runs are instant."""

    def __init__(self) -> None:
        self._image_sr: tuple[str, Any] | None = None
        self._image_vae: tuple[str, Any] | None = None

    def get_image_sr(self, path: str, force_reload: bool = False):
        from .image.loader import load_image_sr

        norm = os.path.abspath(path)
        if force_reload or self._image_sr is None or self._image_sr[0] != norm:
            self.clear_image_sr()
            self._image_sr = (norm, load_image_sr(norm))
        return self._image_sr[1]

    def get_image_vae(self, path: str, force_reload: bool = False):
        from .image.vae import load_flux_vae

        norm = os.path.abspath(path)
        if force_reload or self._image_vae is None or self._image_vae[0] != norm:
            self.clear_image_vae()
            self._image_vae = (norm, load_flux_vae(norm))
        return self._image_vae[1]

    @staticmethod
    def _evict_handle(handle: Any) -> None:
        patcher = getattr(handle, "patcher", None)
        if patcher is not None:
            try:
                patcher.model.to("cpu")
            except Exception:
                pass
        if hasattr(handle, "clear_fast_cache"):
            try:
                handle.clear_fast_cache()
            except Exception:
                pass

    def clear_image_sr(self) -> None:
        if self._image_sr is not None:
            self._evict_handle(self._image_sr[1])
            self._image_sr = None
            gc.collect()
            memory_management.soft_empty_cache()

    def clear_image_vae(self) -> None:
        if self._image_vae is not None:
            self._evict_handle(self._image_vae[1])
            self._image_vae = None
            gc.collect()
            memory_management.soft_empty_cache()

    def unload_all(self) -> str:
        had_any = self._image_sr is not None or self._image_vae is not None
        if self._image_sr is not None:
            self._evict_handle(self._image_sr[1])
            self._image_sr = None
        if self._image_vae is not None:
            self._evict_handle(self._image_vae[1])
            self._image_vae = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        memory_management.soft_empty_cache()
        msg = "Kandinsky SR models unloaded from memory." if had_any else "No Kandinsky SR models were loaded."
        log.info(msg)
        return msg


GLOBAL_CACHE = KandinskyModelCache()
