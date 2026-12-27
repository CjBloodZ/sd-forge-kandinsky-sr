"""Kandinsky ImageSR 2.0 integration into Forge's built-in 'Extras' tab (ScriptPostprocessing) by Cj."""

from __future__ import annotations

import importlib
import os
import sys

import gradio as gr
from modules import scripts_postprocessing
from modules.ui_components import InputAccordion

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXTENSION_ROOT not in sys.path:
    sys.path.insert(0, EXTENSION_ROOT)

import kandinsky_sr_forge.i18n as _ksr_i18n
import kandinsky_sr_forge.ui_shared as _ksr_ui_shared

importlib.reload(_ksr_i18n)
importlib.reload(_ksr_ui_shared)

from kandinsky_sr_forge.i18n import load_saved_lang, tr
from kandinsky_sr_forge.image import compute_target_dimensions, run_image_upscale
from kandinsky_sr_forge.registry import GLOBAL_CACHE, unload_forge_sd_models
from kandinsky_sr_forge.ui_shared import (
    build_lang_switcher,
    build_upscale_sizing_controls,
    render_author_tag,
    resolve_model_paths,
    resolve_scale_factor,
    vae_tile_choices,
)


class ScriptPostprocessingKandinskySR(scripts_postprocessing.ScriptPostprocessing):
    name = "Kandinsky SR"
    order = 1050

    def ui(self):
        init_lang = load_saved_lang()

        with InputAccordion(False, label="Kandinsky SR 2.0 Upscaler", elem_id="extras_kandinsky_sr") as enabled:
            with gr.Row(elem_classes=["ksr-top-row"]):
                gr.Markdown("")
                lang_radio = build_lang_switcher(init_lang, "ksr_extras_lang")

            ctrls = build_upscale_sizing_controls("ksr_extras", init_lang)

            with gr.Row():
                unload_sd = gr.Checkbox(label=tr(init_lang, "unload_ckpt"), value=True, elem_id="ksr_extras_unload_sd")
                unload_after = gr.Checkbox(label=tr(init_lang, "unload_after"), value=False, elem_id="ksr_extras_unload_after")

            with gr.Accordion(tr(init_lang, "adv_accordion"), open=False) as adv_acc:
                with gr.Row():
                    tile_batch = gr.Slider(label=tr(init_lang, "tile_batch"), minimum=1, maximum=8, step=1, value=1, elem_id="ksr_extras_tile_batch")
                    tile_overlap = gr.Slider(label=tr(init_lang, "tile_overlap"), minimum=0.10, maximum=0.50, step=0.05, value=0.25, elem_id="ksr_extras_tile_overlap")
                with gr.Row():
                    color_tone_lock = gr.Slider(
                        label=tr(init_lang, "color_tone_lock"),
                        minimum=0,
                        maximum=100,
                        step=5,
                        value=0,
                        scale=2,
                        elem_id="ksr_extras_color_tone_lock",
                    )
                    vae_tile = gr.Radio(
                        label=tr(init_lang, "vae_tile"),
                        choices=vae_tile_choices(init_lang),
                        value=0,
                        scale=2,
                        elem_id="ksr_extras_vae_tile",
                    )

            render_author_tag()

            def _on_extras_lang(is_en: bool, cur_sm: str, cur_sp: str, cur_rm: str, cur_fm: str, cur_vt: int):
                lang = "en" if is_en else "ru"
                base_updates = ctrls["make_lang_updates"](lang, cur_sm, cur_sp, cur_rm, cur_fm)
                return [
                    *base_updates,
                    gr.update(label=tr(lang, "unload_ckpt")),
                    gr.update(label=tr(lang, "unload_after")),
                    gr.update(label=tr(lang, "adv_accordion")),
                    gr.update(label=tr(lang, "tile_batch")),
                    gr.update(label=tr(lang, "tile_overlap")),
                    gr.update(label=tr(lang, "color_tone_lock")),
                    gr.update(label=tr(lang, "vae_tile"), choices=vae_tile_choices(lang), value=cur_vt),
                ]

            lang_radio.change(
                fn=_on_extras_lang,
                inputs=[
                    lang_radio,
                    ctrls["sizing_mode"],
                    ctrls["scale_preset"],
                    ctrls["res_mode"],
                    ctrls["fit_mode"],
                    vae_tile,
                ],
                outputs=[
                    *ctrls["lang_targets"],
                    unload_sd,
                    unload_after,
                    adv_acc,
                    tile_batch,
                    tile_overlap,
                    color_tone_lock,
                    vae_tile,
                ],
                show_progress="hidden",
                queue=False,
            )

        return {
            "enabled": enabled,
            "lang": lang_radio,
            "dit_label": ctrls["dit"],
            "vae_label": ctrls["vae"],
            "sizing_mode": ctrls["sizing_mode"],
            "scale_preset": ctrls["scale_preset"],
            "custom_scale": ctrls["custom_scale"],
            "res_mode": ctrls["res_mode"],
            "target_res": ctrls["target_res"],
            "target_w": ctrls["target_w"],
            "target_h": ctrls["target_h"],
            "fit_mode": ctrls["fit_mode"],
            "creativity": ctrls["creativity"],
            "kernels": ctrls["kernels"],
            "unload_sd": unload_sd,
            "unload_after": unload_after,
            "tile_batch": tile_batch,
            "tile_overlap": tile_overlap,
            "color_tone_lock": color_tone_lock,
            "vae_tile": vae_tile,
        }

    def process_firstpass(
        self,
        pp: scripts_postprocessing.PostprocessedImage,
        enabled=False,
        sizing_mode="scale",
        scale_preset="2x",
        custom_scale=2.0,
        res_mode="shortest_edge",
        target_res=2048,
        target_w=2048,
        target_h=2048,
        fit_mode="fit",
        **_kwargs,
    ):
        if not enabled:
            return
        out_w, out_h, _ = compute_target_dimensions(
            pp.image.width,
            pp.image.height,
            sizing_mode=sizing_mode,
            scale_factor=resolve_scale_factor(scale_preset, custom_scale),
            resolution_mode=res_mode,
            target_resolution=int(target_res),
            target_width=int(target_w),
            target_height=int(target_h),
            resize_fit_mode=fit_mode,
        )
        pp.shared.target_width = out_w
        pp.shared.target_height = out_h

    def process(
        self,
        pp: scripts_postprocessing.PostprocessedImage,
        enabled=False,
        lang_is_en=False,
        dit_label="",
        vae_label="",
        sizing_mode="scale",
        scale_preset="2x",
        custom_scale=2.0,
        res_mode="shortest_edge",
        target_res=2048,
        target_w=2048,
        target_h=2048,
        fit_mode="fit",
        creativity=4,
        kernels="fast",
        unload_sd=True,
        unload_after=False,
        tile_batch=1,
        tile_overlap=0.25,
        color_tone_lock=0,
        vae_tile=0,
    ):
        if not enabled:
            return
        lang = "en" if lang_is_en else "ru"
        if unload_sd:
            unload_forge_sd_models()

        try:
            dit_path, vae_path = resolve_model_paths(dit_label, vae_label, lang=lang)
            sr_model = GLOBAL_CACHE.get_image_sr(dit_path)
            vae_model = GLOBAL_CACHE.get_image_vae(vae_path)

            out_pil, meta = run_image_upscale(
                sr_model,
                vae_model,
                pp.image,
                sizing_mode=sizing_mode,
                scale_factor=resolve_scale_factor(scale_preset, custom_scale),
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

            pp.image = out_pil
            pp.nametags.append("ksr")
            pp.info["Kandinsky SR Model"] = os.path.basename(dit_path)
            pp.info["Kandinsky SR VAE"] = os.path.basename(vae_path)
            pp.info["Kandinsky SR Size"] = f"{meta['input_size']}->{meta['output_size']}"
            pp.info["Kandinsky SR Creativity"] = int(creativity)
            pp.info["Kandinsky SR Kernels"] = kernels
            if color_tone_lock > 0:
                pp.info["Kandinsky SR OkLab Lock"] = int(round(color_tone_lock))
        finally:
            if unload_after:
                GLOBAL_CACHE.unload_all()
