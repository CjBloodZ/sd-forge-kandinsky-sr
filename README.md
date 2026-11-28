# 🔮 Kandinsky SR — Native Image Upscaler for SD WebUI Forge NEO

<p align="center">
  <a href="#english">English</a> • <a href="#русский">Русский</a>
</p>

---

## English

**Kandinsky SR** is a native **Kandinsky ImageSR 2.0** upscaler extension for **Stable Diffusion WebUI Forge Neo**. It runs a one-step tiled DiT transformer in FLUX.1 VAE space directly on Forge Neo's backend (`int8_convrot` and `bf16`) with custom Triton `fast` kernels — adding natural skin texture, hair, fabric weave, and fine details without altering the original composition or requiring any `pip` installs.

### Parameters

- **Model & VAE** — choose the `kandinsky_image_sr_2.0` model (`int8_convrot` or `bf16`) and FLUX.1 `ae.safetensors` VAE.
- **Scale / Target Resolution** — upscale by **Scale** (`2x`, `4x`, or custom `1.0x–8.0x`) or set a **Target Resolution** (*Shortest Edge*, *Longest Edge*, or *Width × Height*).
- **Creativity (`0–8`)** — detail synthesis strength (`0` = closest to source, `4` = default, `8` = maximum fine detail).
- **Kernels (`fast` / `exact`)** — `fast` uses fused CUDA/Triton kernels and FP16 VAE decode (~2× faster on RTX GPUs); `exact` runs reference BF16 math.

### Models & Installation

1. Download one ImageSR model from [PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr) and `ae.safetensors` ([FLUX.1 VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors)), and place them into:
   ```text
   webui/models/kandinskysr/
   ```
   *(If `ae.safetensors` is already in `webui/models/VAE/`, it will be picked up automatically).*
2. Open **Extensions → Install from URL** in Forge Neo, paste this repository URL, click **Install**, then **Apply and restart UI**.

---

## Русский

**Kandinsky SR** — нативный апскейлер изображений **Kandinsky ImageSR 2.0** для **Stable Diffusion WebUI Forge Neo**. Работает в один шаг через тайловый DiT-трансформер и FLUX.1 VAE напрямую на движке Forge Neo (`int8_convrot` и `bf16`) со скоростными Triton-ядрами `fast` — восстанавливает живую фактуру кожи, волосы, ткань и мелкие детали без искажения исходного кадра и без установки сторонних библиотек.

### Параметры

- **Модель и VAE** — выбор модели `kandinsky_image_sr_2.0` (`int8_convrot` или `bf16`) и `ae.safetensors`.
- **Кратность / Целевое разрешение** — апскейл по **Кратности** (`2x`, `4x` или своя `1.0x–8.0x`) либо под **Целевое разрешение** (*Короткая сторона*, *Длинная сторона* или *Ширина × Высота*).
- **Creativity (`0–8`)** — уровень достраивания микродеталей (`0` — максимально близко к исходнику, `4` — стандарт, `8` — максимум деталей).
- **Kernels (`fast` / `exact`)** — `fast` включает быстрые Triton-ядра и FP16 декодер VAE (~в 2 раза быстрее на картах RTX); `exact` — эталонная точность BF16.

### Модели и установка

1. Скачайте модель ImageSR со страницы [PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main/diffusion_models/kandinsky-sr) и `ae.safetensors` ([FLUX.1 VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors)), затем положите их в папку:
   ```text
   webui/models/kandinskysr/
   ```
   *(Если `ae.safetensors` уже лежит в `webui/models/VAE/`, он подхватится автоматически).*
2. В Forge Neo откройте **Extensions → Install from URL**, вставьте ссылку на репозиторий, нажмите **Install**, а затем **Apply and restart UI**.

---
**Author:** Cj
