"""
Kandinsky ImageSR 2.0 Native Upscaler for Stable Diffusion WebUI Forge / Forge Neo by Cj
  1. Script in txt2img & img2img
  2. Dedicated top-level 'Kandinsky SR' tab (Single / Batch Files / Batch Folder)
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

import gradio as gr
from PIL import Image

from modules import images, processing, script_callbacks, scripts, shared
from modules.processing import Processed, StableDiffusionProcessingTxt2Img, create_infotext

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXTENSION_ROOT not in sys.path:
    sys.path.insert(0, EXTENSION_ROOT)

import kandinsky_sr_forge.i18n as _ksr_i18n
import kandinsky_sr_forge.ui_shared as _ksr_ui_shared

importlib.reload(_ksr_i18n)
importlib.reload(_ksr_ui_shared)

from kandinsky_sr_forge.i18n import load_saved_lang, save_lang, tr
from kandinsky_sr_forge.image import compute_target_dimensions, run_image_upscale
from kandinsky_sr_forge.ops import KandinskySRInterrupted, log
from kandinsky_sr_forge.registry import GLOBAL_CACHE, unload_forge_sd_models
from kandinsky_sr_forge.ui_shared import (
    build_lang_switcher,
    build_upscale_sizing_controls,
    render_author_tag,
    resolve_model_paths,
    resolve_scale_factor,
)


# ==============================================================================
# 1. TXT2IMG & IMG2IMG SCRIPT
# ==============================================================================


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

        render_author_tag()

        def _on_script_lang(lang: str, cur_sm: str, cur_sp: str, cur_rm: str, cur_fm: str):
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
            ]

        lang_radio.change(
            fn=_on_script_lang,
            inputs=[
                lang_radio,
                ctrls["sizing_mode"],
                ctrls["scale_preset"],
                ctrls["res_mode"],
                ctrls["fit_mode"],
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
        ]

    def run(
        self,
        p,
        lang: str,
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
    ):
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
                )

                p.extra_generation_params["Kandinsky SR Model"] = os.path.basename(dit_path)
                p.extra_generation_params["Kandinsky SR VAE"] = os.path.basename(vae_path)
                p.extra_generation_params["Kandinsky SR Size"] = f"{meta['input_size']}->{meta['output_size']}"
                p.extra_generation_params["Kandinsky SR Creativity"] = int(creativity)
                p.extra_generation_params["Kandinsky SR Kernels"] = kernels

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

                images.save_image(
                    out_pil,
                    p.outpath_samples,
                    "",
                    seed_val,
                    prompt_val,
                    shared.opts.samples_format,
                    info=infotext,
                    p=p,
                    suffix="-ksr",
                )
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


# ==============================================================================
# 2. DEDICATED TOP-LEVEL TAB: "Kandinsky SR" (IMAGE SR 2.0 ONLY)
# ==============================================================================


def _preview_dimensions(
    lang: str,
    pil_img: Image.Image | None,
    sizing_mode: str,
    scale_preset: str,
    custom_scale: float,
    res_mode: str,
    target_res: int,
    target_w: int,
    target_h: int,
    fit_mode: str,
) -> str:
    if pil_img is None:
        return tr(lang, "preview_empty")
    in_w, in_h = pil_img.size
    out_w, out_h, _ = compute_target_dimensions(
        in_w,
        in_h,
        sizing_mode=sizing_mode,
        scale_factor=resolve_scale_factor(scale_preset, custom_scale),
        resolution_mode=res_mode,
        target_resolution=int(target_res),
        target_width=int(target_w),
        target_height=int(target_h),
        resize_fit_mode=fit_mode,
    )
    mp = (out_w * out_h) / 1_000_000.0
    return tr(lang, "preview_fmt", in_w=in_w, in_h=in_h, out_w=out_w, out_h=out_h, mp=mp)


def _run_tab_image_upscale(
    lang: str,
    tab_mode: int,
    single_image: Image.Image | None,
    batch_files: list | None,
    input_dir: str,
    output_dir: str,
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
    tile_batch: int,
    tile_overlap: float,
    unload_sd: bool,
    unload_after: bool,
):
    shared.state.begin(job="kandinsky_sr_tab")
    try:
        items: list[tuple[Image.Image, str | None]] = []
        if tab_mode == 0:
            if single_image is None:
                return [], tr(lang, "err_no_img")
            items.append((single_image, None))
        elif tab_mode == 1:
            if not batch_files:
                return [], tr(lang, "err_no_files")
            for f in batch_files:
                fpath = f.name if hasattr(f, "name") else str(f)
                img = images.read(os.path.abspath(fpath))
                items.append((img, os.path.splitext(os.path.basename(fpath))[0]))
        else:
            if not input_dir or not os.path.isdir(input_dir):
                return [], tr(lang, "err_no_dir", path=input_dir)
            for fn in shared.listfiles(input_dir):
                try:
                    img = images.read(fn)
                    items.append((img, os.path.splitext(os.path.basename(fn))[0]))
                except Exception:
                    continue
            if not items:
                return [], tr(lang, "err_empty_dir")

        if unload_sd:
            unload_forge_sd_models()

        dit_path, vae_path = resolve_model_paths(dit_label, vae_label, lang=lang)
        sr_model = GLOBAL_CACHE.get_image_sr(dit_path)
        vae_model = GLOBAL_CACHE.get_image_vae(vae_path)

        out_folder = (
            output_dir.strip()
            if (tab_mode == 2 and output_dir and output_dir.strip())
            else (shared.opts.outdir_samples or shared.opts.outdir_extras_samples)
        )
        os.makedirs(out_folder, exist_ok=True)

        eff_scale = resolve_scale_factor(scale_preset, custom_scale)

        results: list[Image.Image] = []
        summary_lines: list[str] = []
        shared.state.job_count = len(items)

        for idx, (src_img, base_name) in enumerate(items):
            shared.state.nextjob()
            if shared.state.interrupted:
                summary_lines.append(tr(lang, "msg_interrupted"))
                break

            params_str, existing_pnginfo = images.read_info_from_image(src_img)
            if params_str:
                existing_pnginfo["parameters"] = params_str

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
            )

            info_str = (
                f"Kandinsky ImageSR 2.0: {os.path.basename(dit_path)}, "
                f"VAE: {os.path.basename(vae_path)}, "
                f"Size: {meta['input_size']} -> {meta['output_size']}, "
                f"Creativity: {creativity}, Kernels: {kernels}"
            )

            fullfn, _ = images.save_image(
                out_pil,
                path=out_folder,
                basename=base_name or "",
                extension=shared.opts.samples_format,
                info=info_str,
                short_filename=True,
                no_prompt=True,
                grid=False,
                pnginfo_section_name="postprocessing",
                existing_info=existing_pnginfo,
                suffix="-ksr",
            )
            results.append(out_pil)
            summary_lines.append(
                f"✅ **#{idx + 1}**: `{meta['input_size']}` ➔ `{meta['output_size']}` (`{meta['elapsed_sec']}s`) — `{fullfn}`"
            )

        return results, "\n\n".join(summary_lines)
    except KandinskySRInterrupted:
        return [], tr(lang, "msg_interrupted")
    except Exception as exc:
        traceback.print_exc()
        return [], f"❌ `{exc}`"
    finally:
        if unload_after:
            GLOBAL_CACHE.unload_all()
        shared.state.end()


def _on_ui_tabs():
    init_lang = load_saved_lang()

    with gr.Blocks(analytics_enabled=False) as ksr_tab:
        with gr.Row(elem_classes=["ksr-top-row"]):
            with gr.Column(scale=5, min_width=200):
                tab_header_md = gr.Markdown(tr(init_lang, "tab_header"), elem_classes=["ksr-header-title"])
            tab_lang_radio = build_lang_switcher(init_lang, "ksr_main_tab_lang")

        with gr.Row():
            with gr.Column(scale=5):
                tab_mode_state = gr.Number(value=0, visible=False, precision=0)
                with gr.Tabs():
                    with gr.Tab(tr(init_lang, "tab_single")) as t_single:
                        single_img = gr.Image(label=tr(init_lang, "in_image"), type="pil", sources=["upload", "clipboard"])
                    with gr.Tab(tr(init_lang, "tab_batch_files")) as t_batch:
                        batch_files = gr.File(label=tr(init_lang, "in_files"), file_count="multiple", file_types=["image"])
                    with gr.Tab(tr(init_lang, "tab_batch_dir")) as t_folder:
                        input_dir = gr.Textbox(label=tr(init_lang, "in_dir"), placeholder=tr(init_lang, "in_dir_ph"))
                        output_dir = gr.Textbox(label=tr(init_lang, "out_dir"), placeholder=tr(init_lang, "out_dir_ph"))

                t_single.select(fn=lambda: 0, outputs=[tab_mode_state], show_progress="hidden")
                t_batch.select(fn=lambda: 1, outputs=[tab_mode_state], show_progress="hidden")
                t_folder.select(fn=lambda: 2, outputs=[tab_mode_state], show_progress="hidden")

                preview_md = gr.Markdown(tr(init_lang, "preview_empty"))
                ctrls = build_upscale_sizing_controls("ksr_tab", init_lang)

                with gr.Row():
                    tab_unload_sd = gr.Checkbox(label=tr(init_lang, "unload_ckpt"), value=True)
                    tab_unload_after = gr.Checkbox(label=tr(init_lang, "unload_after"), value=False)

                with gr.Accordion(tr(init_lang, "adv_accordion"), open=False) as tab_adv_acc:
                    with gr.Row():
                        tab_tile_batch = gr.Slider(label=tr(init_lang, "tile_batch"), minimum=1, maximum=8, step=1, value=1)
                        tab_tile_overlap = gr.Slider(label=tr(init_lang, "tile_overlap"), minimum=0.10, maximum=0.50, step=0.05, value=0.25)

                with gr.Row():
                    run_img_btn = gr.Button(tr(init_lang, "btn_upscale"), variant="primary", scale=4)
                    stop_img_btn = gr.Button(tr(init_lang, "btn_stop"), variant="stop", scale=1)

            with gr.Column(scale=5):
                out_gallery = gr.Gallery(label=tr(init_lang, "out_gallery"), show_label=True, columns=1, height=560, preview=True)
                out_status = gr.Markdown("")

        render_author_tag()

        preview_inputs = [
            tab_lang_radio,
            single_img,
            ctrls["sizing_mode"],
            ctrls["scale_preset"],
            ctrls["custom_scale"],
            ctrls["res_mode"],
            ctrls["target_res"],
            ctrls["target_w"],
            ctrls["target_h"],
            ctrls["fit_mode"],
        ]
        for comp in preview_inputs[1:]:
            comp.change(fn=_preview_dimensions, inputs=preview_inputs, outputs=[preview_md], show_progress="hidden", queue=False)

        def _on_tab_lang(
            lang: str,
            pil_img: Image.Image | None,
            cur_sm: str,
            cur_sp: str,
            cur_cs: float,
            cur_rm: str,
            cur_tr: int,
            cur_tw: int,
            cur_th: int,
            cur_fm: str,
        ):
            save_lang(lang)
            base_updates = ctrls["make_lang_updates"](lang, cur_sm, cur_sp, cur_rm, cur_fm)
            prev_text = _preview_dimensions(lang, pil_img, cur_sm, cur_sp, cur_cs, cur_rm, cur_tr, cur_tw, cur_th, cur_fm)
            return [
                gr.update(value=tr(lang, "tab_header")),
                gr.update(label=tr(lang, "tab_single")),
                gr.update(label=tr(lang, "tab_batch_files")),
                gr.update(label=tr(lang, "tab_batch_dir")),
                gr.update(label=tr(lang, "in_image")),
                gr.update(label=tr(lang, "in_files")),
                gr.update(label=tr(lang, "in_dir"), placeholder=tr(lang, "in_dir_ph")),
                gr.update(label=tr(lang, "out_dir"), placeholder=tr(lang, "out_dir_ph")),
                gr.update(value=prev_text),
                *base_updates,
                gr.update(label=tr(lang, "unload_ckpt")),
                gr.update(label=tr(lang, "unload_after")),
                gr.update(label=tr(lang, "adv_accordion")),
                gr.update(label=tr(lang, "tile_batch")),
                gr.update(label=tr(lang, "tile_overlap")),
                gr.update(value=tr(lang, "btn_upscale")),
                gr.update(value=tr(lang, "btn_stop")),
                gr.update(label=tr(lang, "out_gallery")),
            ]

        tab_lang_radio.change(
            fn=_on_tab_lang,
            inputs=preview_inputs,
            outputs=[
                tab_header_md,
                t_single,
                t_batch,
                t_folder,
                single_img,
                batch_files,
                input_dir,
                output_dir,
                preview_md,
                *ctrls["lang_targets"],
                tab_unload_sd,
                tab_unload_after,
                tab_adv_acc,
                tab_tile_batch,
                tab_tile_overlap,
                run_img_btn,
                stop_img_btn,
                out_gallery,
            ],
            show_progress="hidden",
            queue=False,
        )

        run_img_btn.click(
            fn=_run_tab_image_upscale,
            inputs=[
                tab_lang_radio,
                tab_mode_state,
                single_img,
                batch_files,
                input_dir,
                output_dir,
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
                tab_tile_batch,
                tab_tile_overlap,
                tab_unload_sd,
                tab_unload_after,
            ],
            outputs=[out_gallery, out_status],
        )
        stop_img_btn.click(fn=lambda: shared.state.interrupt(), inputs=[], outputs=[], show_progress="hidden")

    return [(ksr_tab, "Kandinsky SR", "kandinsky_sr_main_tab")]


script_callbacks.on_ui_tabs(_on_ui_tabs)
