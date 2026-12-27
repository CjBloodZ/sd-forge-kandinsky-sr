"""Shared bilingual Gradio UI builders and model path resolvers for Kandinsky ImageSR 2.0 in Forge Neo."""

from __future__ import annotations

import os
import gradio as gr

from modules.ui import refresh_symbol, switch_values_symbol
from modules.ui_components import ToolButton

from .i18n import (
    AUTHOR_HTML,
    fit_mode_choices,
    load_saved_lang,
    res_mode_choices,
    save_lang,
    scale_preset_choices,
    sizing_mode_choices,
    tr,
    vae_tile_choices,
)
from .registry import (
    GLOBAL_CACHE,
    default_choice,
    get_primary_kandinsky_dir,
    scan_image_sr_models,
    scan_image_vae_models,
)


def resolve_scale_factor(preset: str, custom_val: float) -> float:
    if preset == "1x":
        return 1.0
    if preset == "2x":
        return 2.0
    if preset == "4x":
        return 4.0
    return float(custom_val)


def get_image_choices():
    sr_map = scan_image_sr_models()
    vae_map = scan_image_vae_models()
    sr_list = list(sr_map.keys())
    vae_list = list(vae_map.keys())
    def_sr = default_choice(sr_list, ("int8_convrot", "2.7b", "flash", "bf16", "kandinsky_image_sr", "imagesr"))
    def_vae = default_choice(vae_list, ("ae.safetensors", "ae", "flux"))
    return sr_map, vae_map, sr_list, vae_list, def_sr, def_vae


def resolve_model_paths(dit_label: str, vae_label: str, lang: str = "ru") -> tuple[str, str]:
    sr_map = scan_image_sr_models()
    vae_map = scan_image_vae_models()
    dit_path = sr_map.get(dit_label)
    if not dit_path and dit_label and os.path.isfile(dit_label):
        dit_path = dit_label
    if not dit_path:
        msg = (
            f"Модель Kandinsky ImageSR не найдена ({dit_label!r}). Папка: {get_primary_kandinsky_dir()}"
            if lang == "ru"
            else f"Kandinsky ImageSR model not found ({dit_label!r}). Expected in: {get_primary_kandinsky_dir()}"
        )
        raise FileNotFoundError(msg)

    vae_path = vae_map.get(vae_label)
    if not vae_path and vae_label and os.path.isfile(vae_label):
        vae_path = vae_label
    if not vae_path:
        msg = (
            f"VAE модель не найдена ({vae_label!r}). Папка: {get_primary_kandinsky_dir()}"
            if lang == "ru"
            else f"VAE model not found ({vae_label!r}). Expected in: {get_primary_kandinsky_dir()}"
        )
        raise FileNotFoundError(msg)
    return dit_path, vae_path


def build_lang_switcher(init_lang: str, elem_id: str) -> gr.Checkbox:
    return gr.Checkbox(
        label="",
        value=(init_lang == "en"),
        container=False,
        scale=0,
        min_width=76,
        elem_id=elem_id,
        elem_classes=["ksr-lang-toggle"],
    )


def render_author_tag():
    return gr.HTML(AUTHOR_HTML, elem_classes=["ksr-author-wrap"])


def build_upscale_sizing_controls(elem_prefix: str, init_lang: str):
    """Builds reusable Model + VAE + Scale/Resolution + Quality controls with bilingual update helper."""
    _, _, sr_list, vae_list, def_sr, def_vae = get_image_choices()

    with gr.Row():
        dit_dropdown = gr.Dropdown(
            label=tr(init_lang, "dit_label"),
            choices=sr_list,
            value=def_sr,
            scale=5,
            elem_id=f"{elem_prefix}_dit_model",
        )
        vae_dropdown = gr.Dropdown(
            label=tr(init_lang, "vae_label"),
            choices=vae_list,
            value=def_vae,
            scale=4,
            elem_id=f"{elem_prefix}_vae_model",
        )
        refresh_btn = ToolButton(
            value=refresh_symbol,
            elem_id=f"{elem_prefix}_refresh_btn",
            tooltip=tr(init_lang, "refresh_tip"),
        )
        unload_btn = ToolButton(
            value="🧹",
            elem_id=f"{elem_prefix}_unload_btn",
            tooltip=tr(init_lang, "unload_tip"),
        )

    sizing_mode = gr.Radio(
        label=tr(init_lang, "sizing_mode"),
        choices=sizing_mode_choices(init_lang),
        value="scale",
        elem_id=f"{elem_prefix}_sizing_mode",
    )

    with gr.Group(visible=True) as scale_group:
        with gr.Row():
            scale_preset = gr.Radio(
                label=tr(init_lang, "scale_preset"),
                choices=scale_preset_choices(init_lang),
                value="2x",
                scale=3,
                elem_id=f"{elem_prefix}_scale_preset",
            )
            custom_scale = gr.Slider(
                label=tr(init_lang, "custom_scale"),
                minimum=1.0,
                maximum=8.0,
                step=0.25,
                value=2.0,
                visible=False,
                scale=4,
                elem_id=f"{elem_prefix}_custom_scale",
            )

    with gr.Group(visible=False) as res_group:
        res_mode = gr.Radio(
            label=tr(init_lang, "res_mode"),
            choices=res_mode_choices(init_lang),
            value="shortest_edge",
            elem_id=f"{elem_prefix}_res_mode",
        )
        with gr.Row(visible=True) as single_edge_row:
            target_res = gr.Slider(
                label=tr(init_lang, "target_res"),
                minimum=512,
                maximum=8192,
                step=64,
                value=2048,
                elem_id=f"{elem_prefix}_target_res",
            )
        with gr.Row(visible=False) as wh_row:
            target_w = gr.Slider(
                label=tr(init_lang, "target_w"),
                minimum=256,
                maximum=8192,
                step=8,
                value=2048,
                scale=4,
                elem_id=f"{elem_prefix}_target_w",
            )
            swap_wh_btn = ToolButton(
                value=switch_values_symbol,
                elem_id=f"{elem_prefix}_swap_wh",
                tooltip=tr(init_lang, "swap_wh_tip"),
            )
            target_h = gr.Slider(
                label=tr(init_lang, "target_h"),
                minimum=256,
                maximum=8192,
                step=8,
                value=2048,
                scale=4,
                elem_id=f"{elem_prefix}_target_h",
            )
        with gr.Row(visible=False) as fit_row:
            fit_mode = gr.Radio(
                label=tr(init_lang, "fit_mode"),
                choices=fit_mode_choices(init_lang),
                value="fit",
                elem_id=f"{elem_prefix}_fit_mode",
            )

    with gr.Row():
        creativity = gr.Slider(
            label=tr(init_lang, "creativity"),
            minimum=0,
            maximum=8,
            step=1,
            value=4,
            scale=4,
            elem_id=f"{elem_prefix}_creativity",
        )
        kernels = gr.Radio(
            label=tr(init_lang, "kernels"),
            choices=["fast", "exact"],
            value="fast",
            scale=2,
            elem_id=f"{elem_prefix}_kernels",
        )

    def _on_refresh():
        _, _, s_list, v_list, d_sr, d_vae = get_image_choices()
        return gr.update(choices=s_list, value=d_sr), gr.update(choices=v_list, value=d_vae)

    refresh_btn.click(fn=_on_refresh, inputs=[], outputs=[dit_dropdown, vae_dropdown], show_progress="hidden")
    unload_btn.click(fn=lambda: GLOBAL_CACHE.unload_all(), inputs=[], outputs=[], show_progress="hidden")

    sizing_mode.change(
        fn=lambda m: (gr.update(visible=(m == "scale")), gr.update(visible=(m == "resolution"))),
        inputs=[sizing_mode],
        outputs=[scale_group, res_group],
        show_progress="hidden",
        queue=False,
    )

    scale_preset.change(
        fn=lambda p, cur: gr.update(
            visible=(p == "custom"),
            value=(1.0 if p == "1x" else 2.0 if p == "2x" else 4.0 if p == "4x" else cur),
        ),
        inputs=[scale_preset, custom_scale],
        outputs=[custom_scale],
        show_progress="hidden",
        queue=False,
    )

    res_mode.change(
        fn=lambda rm: (
            gr.update(visible=(rm != "width_height")),
            gr.update(visible=(rm == "width_height")),
            gr.update(visible=(rm == "width_height")),
        ),
        inputs=[res_mode],
        outputs=[single_edge_row, wh_row, fit_row],
        show_progress="hidden",
        queue=False,
    )

    swap_wh_btn.click(
        fn=lambda w, h: (h, w),
        inputs=[target_w, target_h],
        outputs=[target_w, target_h],
        show_progress="hidden",
        queue=False,
    )

    lang_targets = [
        dit_dropdown,
        vae_dropdown,
        sizing_mode,
        scale_preset,
        custom_scale,
        res_mode,
        target_res,
        target_w,
        target_h,
        fit_mode,
        creativity,
        kernels,
    ]

    def make_lang_updates(lang: str, cur_sm: str, cur_sp: str, cur_rm: str, cur_fm: str) -> list:
        save_lang(lang)
        return [
            gr.update(label=tr(lang, "dit_label")),
            gr.update(label=tr(lang, "vae_label")),
            gr.update(label=tr(lang, "sizing_mode"), choices=sizing_mode_choices(lang), value=cur_sm),
            gr.update(label=tr(lang, "scale_preset"), choices=scale_preset_choices(lang), value=cur_sp),
            gr.update(label=tr(lang, "custom_scale")),
            gr.update(label=tr(lang, "res_mode"), choices=res_mode_choices(lang), value=cur_rm),
            gr.update(label=tr(lang, "target_res")),
            gr.update(label=tr(lang, "target_w")),
            gr.update(label=tr(lang, "target_h")),
            gr.update(label=tr(lang, "fit_mode"), choices=fit_mode_choices(lang), value=cur_fm),
            gr.update(label=tr(lang, "creativity")),
            gr.update(label=tr(lang, "kernels")),
        ]

    return {
        "dit": dit_dropdown,
        "vae": vae_dropdown,
        "sizing_mode": sizing_mode,
        "scale_preset": scale_preset,
        "custom_scale": custom_scale,
        "res_mode": res_mode,
        "target_res": target_res,
        "target_w": target_w,
        "target_h": target_h,
        "fit_mode": fit_mode,
        "creativity": creativity,
        "kernels": kernels,
        "lang_targets": lang_targets,
        "make_lang_updates": make_lang_updates,
    }


__all__ = [
    "build_lang_switcher",
    "build_upscale_sizing_controls",
    "get_image_choices",
    "load_saved_lang",
    "render_author_tag",
    "resolve_model_paths",
    "resolve_scale_factor",
    "save_lang",
    "vae_tile_choices",
]
