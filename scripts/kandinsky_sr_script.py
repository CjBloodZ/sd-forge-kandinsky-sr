"""
Kandinsky ImageSR 2.0 Native Upscaler for Stable Diffusion WebUI Forge / Forge Neo by Cj
Available in txt2img & img2img (Script dropdown) and Extras (postprocessing_kandinsky_sr.py).
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

import gradio as gr
from PIL import Image

from modules import images, processing, scripts, shared
from modules.processing import Processed, StableDiffusionProcessingTxt2Img, create_infotext

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXTENSION_ROOT not in sys.path:
    sys.path.insert(0, EXTENSION_ROOT)

import kandinsky_sr_forge.i18n as _ksr_i18n
import kandinsky_sr_forge.ui_shared as _ksr_ui_shared

importlib.reload(_ksr_i18n)
importlib.reload(_ksr_ui_shared)

from kandinsky_sr_forge.i18n import load_saved_lang, tr
from kandinsky_sr_forge.image import run_image_upscale
from kandinsky_sr_forge.ops import KandinskySRInterrupted, log
from kandinsky_sr_forge.registry import GLOBAL_CACHE, unload_forge_sd_models
from kandinsky_sr_forge.ui_shared import (
    build_lang_switcher,
    build_upscale_sizing_controls,
    render_author_tag,
    resolve_model_paths,
    resolve_scale_factor,
    vae_tile_choices,
)


def _save_ksr_image(out_pil: Image.Image, p, seed_val, prompt_val, infotext: str) -> None:
    """Saves output via Forge's save_image while preventing static `-ksr` overwrites."""
    ext = shared.opts.samples_format
    save_images_add_number = bool(getattr(shared.opts, "save_images_add_number", True))

    if save_images_add_number:
        images.save_image(
            out_pil,
            p.outpath_samples,
            "",
            seed_val,
            prompt_val,
            ext,
            info=infotext,
            p=p,
            suffix="-ksr",
        )
        return

    namegen = images.FilenameGenerator(p, seed_val, prompt_val, out_pil, basename="")
    save_dir = p.outpath_samples
    if getattr(shared.opts, "save_to_dirs", False):
        dir_pattern = getattr(shared.opts, "directories_filename_pattern", None) or "[prompt_words]"
        dirname = namegen.apply(dir_pattern).lstrip(" ").rstrip("\\ /")
        save_dir = os.path.join(save_dir, dirname)

    pattern = None
    if hasattr(p, "override_settings") and p.override_settings:
        pattern = p.override_settings.get("samples_filename_pattern")
    if pattern is None:
        pattern = getattr(shared.opts, "samples_filename_pattern", None) or (
            "[seed]" if getattr(shared.opts, "save_to_dirs", False) else "[seed]-[prompt_spaces]"
        )

    base_name = namegen.apply(pattern).strip() if seed_val is not None else ""
    forced_filename = None

    if not base_name:
        seq = images.get_next_sequence_number(save_dir, "ksr") if os.path.isdir(save_dir) else 0
        candidate = f"ksr-{seq:05d}"
        while os.path.exists(os.path.join(save_dir, f"{candidate}.{ext}")):
            seq += 1
            candidate = f"ksr-{seq:05d}"
        forced_filename = candidate
    else:
        default_stem = f"{base_name}-ksr"
        if os.path.exists(os.path.join(save_dir, f"{default_stem}.{ext}")):
            idx = 2
            while os.path.exists(os.path.join(save_dir, f"{default_stem}-{idx}.{ext}")):
                idx += 1
            forced_filename = f"{default_stem}-{idx}"

    images.save_image(
        out_pil,
        p.outpath_samples,
        "",
        seed_val,
        prompt_val,
        ext,
        info=infotext,
        p=p,
        forced_filename=forced_filename,
        suffix="" if forced_filename else "-ksr",
    )


class KandinskySRScript(scripts.Script):
    def title(self):
        return "Kandinsky SR Native Upscaler"

    def show(self, is_img2img):
        return True

    def ui(self, is_img2img):
        init_lang = load_saved_lang()
        sfx = "i2i" if is_img2img else "t2i"

        with gr.Row(elem_classes=["ksr-top-row"]):
            with gr.Column(scale=5, min_width=180):
                header_md = gr.Markdown(tr(init_lang, "script_header"), elem_classes=["ksr-header-title"])
            lang_radio = build_lang_switcher(init_lang, f"ksr_script_lang_{sfx}")

        ctrls = build_upscale_sizing_controls(f"ksr_script_{sfx}", init_lang)

        with gr.Row():
            unload_sd = gr.Checkbox(label=tr(init_lang, "unload_ckpt"), value=True)
            unload_after = gr.Checkbox(label=tr(init_lang, "unload_after"), value=False)

        with gr.Accordion(tr(init_lang, "adv_accordion"), open=False) as adv_acc:
            bypass_i2i = gr.Checkbox(
                label=tr(init_lang, "bypass_i2i"),
                value=True,
                visible=bool(is_img2img),
            )
            save_original = gr.Checkbox(
                label=tr(init_lang, "save_before_sr"),
                value=False,
                visible=not bool(is_img2img),
            )
            with gr.Row():
                tile_batch = gr.Slider(label=tr(init_lang, "tile_batch"), minimum=1, maximum=8, step=1, value=1)
                tile_overlap = gr.Slider(label=tr(init_lang, "tile_overlap"), minimum=0.10, maximum=0.50, step=0.05, value=0.25)
            with gr.Row():
                color_tone_lock = gr.Slider(
                    label=tr(init_lang, "color_tone_lock"),
                    minimum=0,
                    maximum=100,
                    step=5,
                    value=0,
                    scale=2,
                    elem_id=f"ksr_script_{sfx}_color_tone_lock",
                )
                vae_tile = gr.Radio(
                    label=tr(init_lang, "vae_tile"),
                    choices=vae_tile_choices(init_lang),
                    value=0,
                    scale=2,
                    elem_id=f"ksr_script_{sfx}_vae_tile",
                )

        render_author_tag()

        def _on_script_lang(is_en: bool, cur_sm: str, cur_sp: str, cur_rm: str, cur_fm: str, cur_vt: int):
            lang = "en" if is_en else "ru"
            base_updates = ctrls["make_lang_updates"](lang, cur_sm, cur_sp, cur_rm, cur_fm)
            return [
                gr.update(value=tr(lang, "script_header")),
                *base_updates,
                gr.update(label=tr(lang, "unload_ckpt")),
                gr.update(label=tr(lang, "unload_after")),
                gr.update(label=tr(lang, "adv_accordion")),
                gr.update(label=tr(lang, "bypass_i2i")),
                gr.update(label=tr(lang, "save_before_sr")),
                gr.update(label=tr(lang, "tile_batch")),
                gr.update(label=tr(lang, "tile_overlap")),
                gr.update(label=tr(lang, "color_tone_lock")),
                gr.update(label=tr(lang, "vae_tile"), choices=vae_tile_choices(lang), value=cur_vt),
            ]

        lang_radio.change(
            fn=_on_script_lang,
            inputs=[
                lang_radio,
                ctrls["sizing_mode"],
                ctrls["scale_preset"],
                ctrls["res_mode"],
                ctrls["fit_mode"],
                vae_tile,
            ],
            outputs=[
                header_md,
                *ctrls["lang_targets"],
                unload_sd,
                unload_after,
                adv_acc,
                bypass_i2i,
                save_original,
                tile_batch,
                tile_overlap,
                color_tone_lock,
                vae_tile,
            ],
            show_progress="hidden",
            queue=False,
        )

        return [
            lang_radio,
            ctrls["dit"],
            ctrls["vae"],
            ctrls["sizing_mode"],
            ctrls["scale_preset"],
            ctrls["custom_scale"],
            ctrls["res_mode"],
            ctrls["target_res"],
            ctrls["target_w"],
            ctrls["target_h"],
            ctrls["fit_mode"],
            ctrls["creativity"],
            ctrls["kernels"],
            unload_sd,
            unload_after,
            bypass_i2i,
            save_original,
            tile_batch,
            tile_overlap,
            color_tone_lock,
            vae_tile,
        ]

    def run(
        self,
        p,
        lang_is_en: bool,
        dit_label: str,
        vae_label: str,
        sizing_mode: str,
        scale_preset: str,
        custom_scale: float,
        res_mode: str,
        target_res: int,
        target_w: int,
        target_h: int,
        fit_mode: str,
        creativity: int,
        kernels: str,
        unload_sd: bool,
        unload_after: bool,
        bypass_i2i: bool,
        save_original: bool,
        tile_batch: int,
        tile_overlap: float,
        color_tone_lock: float,
        vae_tile: int,
    ):
        lang = "en" if lang_is_en else "ru"
        is_txt2img = isinstance(p, StableDiffusionProcessingTxt2Img)
        processed_base: Processed | None = None

        if is_txt2img or not bypass_i2i:
            current_script = None
            if p.scripts is not None:
                for s in p.scripts.scripts:
                    if s.title() == self.title():
                        current_script = s
                        break
                if current_script is not None:
                    p.scripts.scripts.remove(current_script)
            try:
                processed_base = processing.process_images(p)
            finally:
                if current_script is not None and p.scripts is not None:
                    p.scripts.scripts.append(current_script)

            if shared.state.interrupted or not processed_base or not processed_base.images:
                return processed_base or Processed(p, [], p.seed, "Interrupted")

            has_grid = len(processed_base.images) > len(processed_base.all_seeds) and len(processed_base.all_seeds) > 0
            start_idx = 1 if has_grid else 0
            source_images = list(processed_base.images[start_idx:])

            if save_original:
                for idx, orig_img in enumerate(source_images):
                    seed_val = processed_base.all_seeds[idx] if idx < len(processed_base.all_seeds) else processed_base.seed
                    prompt_val = processed_base.all_prompts[idx] if idx < len(processed_base.all_prompts) else p.prompt
                    info_val = (
                        processed_base.infotexts[start_idx + idx]
                        if (start_idx + idx) < len(processed_base.infotexts)
                        else processed_base.info
                    )
                    images.save_image(
                        orig_img,
                        p.outpath_samples,
                        "",
                        seed_val,
                        prompt_val,
                        shared.opts.samples_format,
                        info=info_val,
                        p=p,
                        suffix="-base",
                    )
        else:
            if shared.state.interrupted:
                return Processed(p, [], p.seed, "Interrupted")
            if not getattr(p, "init_images", None):
                return Processed(p, [], p.seed, tr(lang, "err_no_img"))
            source_images = list(p.init_images)

        if unload_sd:
            unload_forge_sd_models()

        try:
            dit_path, vae_path = resolve_model_paths(dit_label, vae_label, lang=lang)
            sr_model = GLOBAL_CACHE.get_image_sr(dit_path)
            vae_model = GLOBAL_CACHE.get_image_vae(vae_path)

            eff_scale = resolve_scale_factor(scale_preset, custom_scale)

            upscaled_images: list[Image.Image] = []
            infotexts: list[str] = []

            for idx, src_img in enumerate(source_images):
                out_pil, meta = run_image_upscale(
                    sr_model,
                    vae_model,
                    src_img,
                    sizing_mode=sizing_mode,
                    scale_factor=eff_scale,
                    resolution_mode=res_mode,
                    target_resolution=int(target_res),
                    target_width=int(target_w),
                    target_height=int(target_h),
                    resize_fit_mode=fit_mode,
                    creativity=int(creativity),
                    kernels=kernels,
                    tile_batch=int(tile_batch),
                    overlap_override=float(tile_overlap),
                    vae_tile=int(vae_tile),
                    color_lock=float(color_tone_lock),
                    tone_lock=float(color_tone_lock),
                )

                p.extra_generation_params["Kandinsky SR Model"] = os.path.basename(dit_path)
                p.extra_generation_params["Kandinsky SR VAE"] = os.path.basename(vae_path)
                p.extra_generation_params["Kandinsky SR Size"] = f"{meta['input_size']}->{meta['output_size']}"
                p.extra_generation_params["Kandinsky SR Creativity"] = int(creativity)
                p.extra_generation_params["Kandinsky SR Kernels"] = kernels
                if color_tone_lock > 0:
                    p.extra_generation_params["Kandinsky SR OkLab Lock"] = int(round(color_tone_lock))

                seed_val = (
                    processed_base.all_seeds[idx]
                    if (processed_base is not None and idx < len(processed_base.all_seeds))
                    else (p.seed if p.seed is not None else -1)
                )
                prompt_val = (
                    processed_base.all_prompts[idx]
                    if (processed_base is not None and idx < len(processed_base.all_prompts))
                    else getattr(p, "prompt", "")
                )

                try:
                    if processed_base is not None:
                        infotext = create_infotext(
                            p,
                            processed_base.all_prompts,
                            processed_base.all_seeds,
                            processed_base.all_subseeds,
                            index=idx,
                        )
                    else:
                        infotext = (
                            f"Kandinsky ImageSR 2.0: {os.path.basename(dit_path)}, "
                            f"VAE: {os.path.basename(vae_path)}, "
                            f"Size: {meta['input_size']} -> {meta['output_size']}, "
                            f"Creativity: {creativity}, Kernels: {kernels}"
                        )
                except Exception:
                    infotext = ""

                _save_ksr_image(out_pil, p, seed_val, prompt_val, infotext)
                upscaled_images.append(out_pil)
                infotexts.append(infotext)

            if len(upscaled_images) > 1 and getattr(shared.opts, "return_grid", True) and not getattr(p, "do_not_make_grid", False):
                grid = images.image_grid(upscaled_images, p.batch_size)
                if getattr(shared.opts, "grid_save", False):
                    images.save_image(
                        grid,
                        p.outpath_grids,
                        "grid",
                        processed_base.seed if processed_base else p.seed,
                        p.prompt,
                        shared.opts.grid_format,
                        info=infotexts[0] if infotexts else "",
                        grid=True,
                        p=p,
                    )
                upscaled_images.insert(0, grid)
                infotexts.insert(0, infotexts[0] if infotexts else "")

            final_seed = processed_base.seed if processed_base is not None else p.seed
            final_info = infotexts[0] if infotexts else "Kandinsky SR Upscaled"
            return Processed(
                p,
                upscaled_images,
                final_seed,
                final_info,
                all_prompts=processed_base.all_prompts if processed_base else [getattr(p, "prompt", "")] * len(source_images),
                all_seeds=processed_base.all_seeds if processed_base else [final_seed] * len(source_images),
                infotexts=infotexts,
            )

        except KandinskySRInterrupted:
            log.info("Upscaling interrupted by user.")
            return Processed(p, source_images, p.seed, tr(lang, "msg_interrupted"))
        except Exception as exc:
            traceback.print_exc()
            return Processed(p, source_images if is_txt2img else [], p.seed, f"Kandinsky SR Error: {exc}")
        finally:
            if unload_after:
                GLOBAL_CACHE.unload_all()
