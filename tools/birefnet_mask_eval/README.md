# BiRefNet Manga Text Mask Evaluation Harness

Standalone desktop evaluation harness for [`muscgab/manga-text-mask-birefnet`](https://huggingface.co/muscgab/manga-text-mask-birefnet) (`coverage` and `glyph` variants).

> **Architectural note:** `muscgab/manga-text-mask-birefnet` is a **crop-level pixel segmentation model** (not a full-page text detector). It consumes one `H×W×3` `uint8` RGB crop around a detected text box (resized internally to a 384-px equivalent patch budget) and outputs a binary mask at the crop's original resolution.

This harness lives strictly under `tools/birefnet_mask_eval/` and does not touch any Android/mobile code, Gradle configs, or bundled model assets.

---

## 1. Virtual Environment Setup

Create an isolated virtual environment because `muscgab/manga-text-mask-birefnet` requires `torch>=2.9` and `transformers==5.5.3` (`dinov3_vit`).

### Windows (PowerShell)

```powershell
python -m venv tools/birefnet_mask_eval/.venv
.\tools\birefnet_mask_eval\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r tools/birefnet_mask_eval/requirements.txt
```

For CUDA GPU benchmarking on Windows/Linux, install a CUDA-enabled PyTorch build matching your driver (for example `--index-url https://download.pytorch.org/whl/cu126`) before or alongside `requirements.txt`.

### Linux / macOS

```bash
python3 -m venv tools/birefnet_mask_eval/.venv
source tools/birefnet_mask_eval/.venv/bin/activate
python -m pip install --upgrade pip
pip install -r tools/birefnet_mask_eval/requirements.txt
```

---

## 2. Download Model Weights (`tools/birefnet_mask_eval/weights/`)

`tools/birefnet_mask_eval/weights/` is gitignored. Download the required files using `hf download` or `setup_model.py`:

### Option A: `hf download` CLI

```powershell
hf download muscgab/manga-text-mask-birefnet `
  config.json `
  modeling.py `
  predict.py `
  requirements.txt `
  manga-text-mask-birefnet-coverage.safetensors `
  manga-text-mask-birefnet-glyph.safetensors `
  --local-dir tools/birefnet_mask_eval/weights
```

Optional: if you don't have the mobile ONNX models locally and want to auto-generate detector boxes, baseline masks, or side-by-side AOT-GAN / Hayai-Inpaint Nano previews on desktop:

```powershell
hf download ogkalu/comic-text-and-bubble-detector detector-v4-s_int8.onnx --local-dir tools/birefnet_mask_eval/weights
hf download Kellenok/PP-OCRv6_manga det/manga_det_v0.2_fp16.onnx --revision d090c421598eadd2e179ad62c29ff0767492072c --local-dir tools/birefnet_mask_eval/weights
hf download ogkalu/aot-inpainting aot.onnx --local-dir tools/birefnet_mask_eval/weights
hf download JustANormalTinkerer/hayai-inpaint-nano hayai_inpaint_nano_512.onnx config.json --local-dir tools/birefnet_mask_eval/weights/hayai
```

### Option B: `setup_model.py`

```powershell
# BiRefNet weights only (coverage + glyph)
python tools/birefnet_mask_eval/setup_model.py

# Include detector-v4-s_int8.onnx, manga_det_v0.2_fp16.onnx, aot.onnx, hayai_inpaint_nano_512.onnx, and comic-text-mask-distill-int8.onnx
python tools/birefnet_mask_eval/setup_model.py --all

# Download only Distill UNet-ResNet18 (14.5 MB ONNX) without BiRefNet weights
python tools/birefnet_mask_eval/setup_model.py --variant none --with-distill
```

---

## 3. Detector Boxes JSON Schema

Export detected text bounding boxes from the Android pipeline (or any desktop detector) in pixel coordinates `[x1, y1, x2, y2]` (`text_bubble` label `1` and `text_free` label `2` from `OnnxPageTextDetector`):

```json
[
  {
    "page": "01.png",
    "boxes": [
      [120, 84, 245, 290],
      [512, 410, 680, 520]
    ]
  },
  {
    "page": "02.png",
    "boxes": [
      [90, 140, 210, 360]
    ],
    "labels": [2],
    "baseline_mask": "baseline_masks/02.png"
  }
]
```

- `page` matches either the full path, filename (`01.png`), stem (`01`), or `"*"` (wildcard for single-image tests).
- `labels` (`0 = bubble`, `1 = text_bubble`, `2 = text_free`) and `baseline_mask` are optional.

---

## 4. Running Evaluations

### CPU Benchmark (`--device cpu`)

```powershell
python tools/birefnet_mask_eval/eval_masks.py `
  --input path/to/pages_or_page.png `
  --boxes path/to/boxes.json `
  --output tools/birefnet_mask_eval/outputs/cpu_run `
  --variant both `
  --device cpu `
  --crop-pad 8
```

### CUDA GPU Benchmark (`--device cuda`)

```powershell
python tools/birefnet_mask_eval/eval_masks.py `
  --input path/to/pages_or_page.png `
  --boxes path/to/boxes.json `
  --output tools/birefnet_mask_eval/outputs/cuda_run `
  --variant both `
  --device cuda `
  --crop-pad 8
```

### Optional: Compare Against Current Mobile Pipeline Mask / Auto-Detect

- Compare against exported mobile masks (`--baseline-masks <dir_or_png>`):

```powershell
python tools/birefnet_mask_eval/eval_masks.py `
  --input path/to/pages `
  --boxes path/to/boxes.json `
  --baseline-masks path/to/exported_masks `
  --output tools/birefnet_mask_eval/outputs/with_baseline `
  --variant both `
  --device auto
```

- Or run the repo's existing ONNX detector (`detector-v4-s_int8.onnx`) and PP-OCRv6 DB mask generator (`manga_det_v0.2_fp16.onnx`) directly on desktop (plus optional AOT-GAN preview via `--aot-onnx`):

```powershell
python tools/birefnet_mask_eval/eval_masks.py `
  --input path/to/pages `
  --auto-detect `
  --paddle-det-onnx tools/birefnet_mask_eval/weights/manga_det_v0.2_fp16.onnx `
  --output tools/birefnet_mask_eval/outputs/auto_run `
  --variant both `
  --device auto
```

---

## 5. Outputs

For each page `<stem>`, `<out_dir>/<stem>/` contains:
- `contact_sheet.png`: per-crop horizontal strips `[Original Crop | Current Pipeline (if available) | Coverage Overlay (cyan) | Glyph Overlay (orange)]`.
- `full_overlay_coverage.png` / `full_overlay_glyph.png`: stitched full-page binary masks overlaid on the original page with detector boxes outlined.
- `mask_coverage.png` / `mask_glyph.png`: binary full-page masks (`0`/`255`).
- `<out_dir>/metrics.csv`: per-page/variant load time, crop count, empty-mask fallbacks, min/median/P95/max per-crop latency, total page masking time, peak RAM/VRAM, foreground pixels, and (when a baseline mask is available) pixel IoU and foreground area delta.

---

## 6. Interactive Web Studio (Random Image Testing)

Launch the local studio (uses `.venv`, loads `detector-v4-s_int8.onnx` + `muscgab/manga-text-mask-birefnet`, and lets you drop/paste any random manga page to run **Detect -> Crop -> Mask**):

```powershell
.\tools\birefnet_mask_eval\run_birefnet_eval.bat
```

Or run the server directly:

```powershell
.\tools\birefnet_mask_eval\.venv\Scripts\python.exe tools/birefnet_mask_eval/server.py
```

Open `http://127.0.0.1:8767`.

---

## 7. Smoke Tests (Offline, No Weights Needed)

```powershell
python -m unittest discover -s tools/birefnet_mask_eval -p "test_*.py" -v
```
