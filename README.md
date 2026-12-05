# 🔮 Kandinsky SR — Native Image Upscaler for SD WebUI Forge NEO

<p align="center">
  <a href="#english">English</a> • <a href="#русский">Русский</a>
</p>

---

## English

**Kandinsky SR** is a native **Kandinsky ImageSR 2.0** upscaler extension for **Stable Diffusion WebUI Forge Neo**. It runs a one-step tiled DiT transformer in FLUX.1 VAE space directly on Forge Neo's backend (`int8_convrot` and `bf16`) with custom Triton `fast` kernels — adding natural skin texture, hair, fabric weave, and fine details without altering the original composition or requiring any `pip` installs.

### Parameters

- **Model & VAE** — choose a Kandinsky ImageSR 2.0 model ([official 4.5B](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr) or lightweight [Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B), `int8_convrot` / `bf16`) and FLUX.1 `ae.safetensors` VAE.
- **Scale / Target Resolution** — upscale or enhance by **Scale** (`1x`, `2x`, `4x`, or custom `1.0x–8.0x`) or set a **Target Resolution** (*Shortest Edge*, *Longest Edge*, or *Width × Height*).
- **Creativity (`0–8`)** — detail synthesis strength (`0` = closest to source, `4` = default, `8` = maximum fine detail).
- **Kernels (`fast` / `exact`)** — `fast` uses fused CUDA/Triton kernels and FP16 VAE decode (~2× faster on RTX GPUs); `exact` runs reference BF16 math.

### Models & Installation

1. Download an ImageSR model ([PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr) or [lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B)) and `ae.safetensors` ([FLUX.1 VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors)), and place them into:
   ```text
   webui/models/kandinskysr/
   ```
   *(If `ae.safetensors` is already in `webui/models/VAE/`, it will be picked up automatically).*
2. Open **Extensions → Install from URL** in Forge Neo, paste this repository URL, click **Install**, then **Apply and restart UI**.

---

## Русский

**Kandinsky SR** — нативный апскейлер изображений **Kandinsky ImageSR 2.0** для **Stable Diffusion WebUI Forge Neo**. Работает в один шаг через тайловый DiT-трансформер и FLUX.1 VAE напрямую на движке Forge Neo (`int8_convrot` и `bf16`) со скоростными Triton-ядрами `fast` — восстанавливает живую фактуру кожи, волосы, ткань и мелкие детали без искажения исходного кадра и без установки сторонних библиотек.

### Параметры

- **Модель и VAE** — выбор модели Kandinsky ImageSR 2.0 ([оригинал 4.5B](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr) или облегчённая [Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B), `int8_convrot` / `bf16`) и `ae.safetensors`.
- **Кратность / Целевое разрешение** — апскейл или детализация по **Кратности** (`1x`, `2x`, `4x` или своя `1.0x–8.0x`) либо под **Целевое разрешение** (*Короткая сторона*, *Длинная сторона* или *Ширина × Высота*).
- **Creativity (`0–8`)** — уровень достраивания микродеталей (`0` — максимально близко к исходнику, `4` — стандарт, `8` — максимум деталей).
- **Kernels (`fast` / `exact`)** — `fast` включает быстрые Triton-ядра и FP16 декодер VAE (~в 2 раза быстрее на картах RTX); `exact` — эталонная точность BF16.

### Модели и установка

1. Скачайте модель ImageSR ([PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr) или [lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B)) и `ae.safetensors` ([FLUX.1 VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors)), затем положите их в папку:
   ```text
   webui/models/kandinskysr/
   ```
   *(Если `ae.safetensors` уже лежит в `webui/models/VAE/`, он подхватится автоматически).*
2. В Forge Neo откройте **Extensions → Install from URL**, вставьте ссылку на репозиторий, нажмите **Install**, а затем **Apply and restart UI**.

---
**Author:** Cj
