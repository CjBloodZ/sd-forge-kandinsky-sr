"""Bilingual (RU / EN) strings and persistent language preference for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import json
import os

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LANG_CONFIG_PATH = os.path.join(_EXT_ROOT, "ui_lang.json")

AUTHOR_HTML = '<div class="ksr-author-tag">by Cj</div>'

LANG_CHOICES: list[tuple[str, str]] = [
    ("🇷🇺 Русский", "ru"),
    ("🇬🇧 English", "en"),
]

STRINGS: dict[str, dict[str, str]] = {
    "ru": {
        "script_header": "### 🔮 Kandinsky ImageSR 2.0",
        "dit_label": "Модель",
        "vae_label": "VAE",
        "refresh_tip": "Обновить список моделей и VAE",
        "unload_tip": "Выгрузить модели Kandinsky SR из памяти",
        "sizing_mode": "Режим размера",
        "mode_scale": "Кратность",
        "mode_res": "Целевое разрешение",
        "scale_preset": "Кратность",
        "preset_custom": "Своя",
        "custom_scale": "Множитель кратности",
        "res_mode": "Расчёт разрешения",
        "res_shortest": "Короткая сторона",
        "res_longest": "Длинная сторона",
        "res_wh": "Ширина × Высота",
        "target_res": "Целевое разрешение (px)",
        "target_w": "Ширина (Width)",
        "target_h": "Высота (Height)",
        "swap_wh_tip": "Поменять ширину и высоту местами",
        "fit_mode": "Пропорции кадра",
        "fit_prop": "Вписать с пропорциями",
        "fit_crop": "Обрезать по центру",
        "fit_stretch": "Растянуть",
        "creativity": "Детализация / Creativity (0 = точность, 4 = стандарт, 8 = максимум деталей)",
        "kernels": "Режим ядер (Kernels)",
        "color_tone_lock": "Сохранение цвета и света (OkLab, %)",
        "vae_tile": "Тайл VAE (VRAM)",
        "vae_tile_auto": "Авто",
        "unload_ckpt": "Выгружать чекпоинт перед апскейлом",
        "save_before_sr": "Сохранять также картинку до апскейла",
        "unload_after": "Выгружать апскейлер после работы",
        "adv_accordion": "Дополнительные настройки",
        "bypass_i2i": "Прямой апскейл входного изображения (без прогона img2img)",
        "tile_batch": "Пакет тайлов (Tile Batch)",
        "tile_overlap": "Перекрытие тайлов (Tile Overlap)",
        "err_no_img": "❌ Загрузите входное изображение.",
        "msg_interrupted": "⏹️ Остановлено пользователем.",
    },
    "en": {
        "script_header": "### 🔮 Kandinsky ImageSR 2.0",
        "dit_label": "Model",
        "vae_label": "VAE",
        "refresh_tip": "Refresh model and VAE lists",
        "unload_tip": "Unload Kandinsky SR models from memory",
        "sizing_mode": "Sizing Mode",
        "mode_scale": "Scale",
        "mode_res": "Target Resolution",
        "scale_preset": "Scale",
        "preset_custom": "Custom",
        "custom_scale": "Scale Multiplier",
        "res_mode": "Resolution Mode",
        "res_shortest": "Shortest Edge",
        "res_longest": "Longest Edge",
        "res_wh": "Width × Height",
        "target_res": "Target Resolution (px)",
        "target_w": "Width",
        "target_h": "Height",
        "swap_wh_tip": "Swap width and height",
        "fit_mode": "Aspect Ratio Mode",
        "fit_prop": "Fit (Keep Aspect Ratio)",
        "fit_crop": "Center Crop",
        "fit_stretch": "Stretch",
        "creativity": "Creativity / Detail (0 = faithful, 4 = default, 8 = max detail)",
        "kernels": "Kernels",
        "color_tone_lock": "Color & Tone Lock (OkLab, %)",
        "vae_tile": "VAE Tile (VRAM)",
        "vae_tile_auto": "Auto",
        "unload_ckpt": "Unload checkpoint before upscale",
        "save_before_sr": "Also save base image before upscale",
        "unload_after": "Unload upscaler after run",
        "adv_accordion": "Advanced Settings",
        "bypass_i2i": "Direct upscale of input image (skip img2img pass)",
        "tile_batch": "Tile Batch Size",
        "tile_overlap": "Tile Overlap",
        "err_no_img": "❌ Please upload an input image.",
        "msg_interrupted": "⏹️ Interrupted by user.",
    },
}


def load_saved_lang() -> str:
    try:
        if os.path.isfile(_LANG_CONFIG_PATH):
            with open(_LANG_CONFIG_PATH, "r", encoding="utf-8") as f:
                lang = json.load(f).get("lang", "ru")
                if lang in ("ru", "en"):
                    return lang
    except Exception:
        pass
    return "ru"


def save_lang(lang: str) -> None:
    if lang not in ("ru", "en"):
        return
    try:
        with open(_LANG_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"lang": lang}, f)
    except Exception:
        pass


def tr(lang: str, key: str, **kwargs) -> str:
    table = STRINGS.get(lang if lang in ("ru", "en") else "ru", STRINGS["ru"])
    text = table.get(key, STRINGS["en"].get(key, key))
    return text.format(**kwargs) if kwargs else text


def sizing_mode_choices(lang: str) -> list[tuple[str, str]]:
    return [(tr(lang, "mode_scale"), "scale"), (tr(lang, "mode_res"), "resolution")]


def scale_preset_choices(lang: str) -> list[tuple[str, str]]:
    return [("1x", "1x"), ("2x", "2x"), ("4x", "4x"), (tr(lang, "preset_custom"), "custom")]


def res_mode_choices(lang: str) -> list[tuple[str, str]]:
    return [
        (tr(lang, "res_shortest"), "shortest_edge"),
        (tr(lang, "res_longest"), "longest_edge"),
        (tr(lang, "res_wh"), "width_height"),
    ]


def fit_mode_choices(lang: str) -> list[tuple[str, str]]:
    return [
        (tr(lang, "fit_prop"), "fit"),
        (tr(lang, "fit_crop"), "crop"),
        (tr(lang, "fit_stretch"), "stretch"),
    ]


def vae_tile_choices(lang: str) -> list[tuple[str, int]]:
    return [
        (tr(lang, "vae_tile_auto"), 0),
        ("1024", 1024),
        ("512", 512),
        ("256", 256),
    ]
