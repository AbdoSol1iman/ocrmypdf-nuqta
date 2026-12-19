# ocrmypdf-nuqta

[![PyPI version](https://img.shields.io/pypi/v/ocrmypdf-nuqta.svg)](https://pypi.org/project/ocrmypdf-nuqta/)
[![Python >=3.11](https://img.shields.io/pypi/pyversions/ocrmypdf-nuqta.svg)](https://pypi.org/project/ocrmypdf-nuqta/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

An **alpha** [OCRmyPDF](https://ocrmypdf.readthedocs.io/) engine plugin for [Nuqta OCR](https://github.com/SalahAlHaismawi/nuqta-ocr) — Arabic OCR with faithful *tashkeel* (diacritics) and word-level hOCR output.

**PyPI:** https://pypi.org/project/ocrmypdf-nuqta/

---

## Overview

`ocrmypdf-nuqta` integrates Nuqta OCR into OCRmyPDF (`17.13+`) as an opt-in OCR engine (`--ocr-engine nuqta` or `--nuqta`). For each PDF page, it:

1. Segments the page into lines and runs Nuqta inference (`nuqta.read_lines`).
2. Converts line-level predictions into word-level `ocrx_word` hOCR (`ocrmypdf_nuqta.words.build_hocr`) with RTL/LTR visual slot handling, diacritic-aware character weighting, and multi-word Arabic ligature expansion (such as `ﷺ` and `ﷻ`).
3. Passes validated hOCR back to OCRmyPDF's `fpdf2` renderer to produce a searchable PDF while keeping Tesseract as the default engine whenever Nuqta is not explicitly selected.

---

## What's new in 0.1.1

- Fixed a crash (ValueError) in word-level alignment on dense/long lines; such lines now fall back to proportional word boxes.
- Selecting Nuqta via `--ocr-engine nuqta`, `--nuqta` or `--nuqta-*` no longer requires the `tesseract` binary and no longer applies Tesseract image downsampling.
- Fixed duplicate model loads when mixing `backend='auto'` with an explicit backend.

---

## Project Status (Alpha)

This is an **alpha** release published on [PyPI](https://pypi.org/project/ocrmypdf-nuqta/). It runs end-to-end with the real Nuqta weights to produce searchable PDFs, though output formatting and heuristics may still evolve across releases and scope is currently limited to single-column Arabic pages.

| Aspect | Status |
| --- | --- |
| Release | Alpha on [PyPI](https://pypi.org/project/ocrmypdf-nuqta/) |
| OCRmyPDF compatibility | `ocrmypdf>=17.13,<18` (`fpdf2` renderer; `--pdf-renderer sandwich` unsupported) |
| Nuqta dependency | `nuqta-ocr>=0.3.0` |
| Python support | `>=3.11` (CI tested on Linux, Python 3.11 & 3.12) |
| Default engine | Tesseract — Nuqta is strictly opt-in |
| Concurrency | Forces `--jobs 1` when Nuqta is selected (one model per process) |
| Scope | Single-column Arabic pages |
| Test suite | Passing (1 `xfail` for Arabic-Indic digit order on OCRmyPDF `>=17.14`); uses fake Nuqta |
| Real-model verification | `0.1.1` (from TestPyPI) with `nuqta-0.8b` on Google Colab T4 (3 book pages, `tesseract` uninstalled; `0.1.0` verified earlier) |

### Verified

- End-to-end execution of `0.1.1` (installed from TestPyPI) with real `nuqta-0.8b` weights on a Colab T4 GPU (3 book pages, `tesseract` uninstalled) via `ocrmypdf --nuqta -l ara --nuqta-device cuda --force-ocr`, exiting with code `0` and producing a searchable PDF whose `pdftotext` output matched the printed page for normal vocalized lines (`0.1.0` was verified earlier).
- Copying normally vocalized Arabic lines from the generated PDF matches the printed page in word order, spacing, and *tashkeel*.
- Tesseract remains the default OCR engine unless Nuqta is explicitly requested via `--ocr-engine nuqta`, `--nuqta`, or any `--nuqta-*` flag (and explicit `--ocr-engine tesseract` / `none` overrides `--nuqta-*`).
- Automatic plugin discovery via OCRmyPDF's `ocrmypdf` entry point in a clean environment.
- Offline unit and end-to-end test suite runs without GPU, model downloads, or network access using a fake Nuqta engine.

### Not Yet Verified

- The `4B` model (`nuqta-4b`) and the `vllm` backend end-to-end through the plugin.
- Copy/search behaviour across different PDF readers for lines containing Arabic-Indic digits or mixed Arabic/Latin text.
- Clean GPU throughput measurements for word-level output (recorded CPU measurements are in [MEASUREMENTS.md](MEASUREMENTS.md)).

---

## Requirements

- **Python:** `>=3.11`
- **System packages:**
  - `tesseract-ocr` (`tesseract` binary on `PATH`) — not needed when Nuqta is selected via `--ocr-engine nuqta`, `--nuqta`, or `--nuqta-*` (verified both with a fake Nuqta engine and `PATH` cleared, and with a real `nuqta-0.8b` run of `0.1.1` on Colab T4 with `tesseract` uninstalled). The default path (no Nuqta flag) still uses Tesseract and requires it. Other OCRmyPDF stages or plugins that might invoke `tesseract` are untested.
  - `poppler-utils` (`pdftotext`) — optional, recommended if verifying extracted PDF text layers or running the test/check scripts.
- **Hardware:** An NVIDIA GPU with CUDA is strongly recommended (`--nuqta-device cuda`). CPU inference is functional but orders of magnitude slower.
- **First run:** Downloads the selected Nuqta model weights from Hugging Face (`nuqta-0.8b` by default).

---

## Installation

Install from [PyPI](https://pypi.org/project/ocrmypdf-nuqta/) with the `[layout]` extra (recommended for PDF OCR, as `nuqta.read_lines` requires NumPy and OpenCV for line segmentation):

```bash
pip install "ocrmypdf-nuqta[layout]"
```

### Optional Configurations

- **Without `[layout]` (pure-Python word-splitting only):**

  ```bash
  pip install ocrmypdf-nuqta
  ```

  NumPy and OpenCV remain optional dependencies (matching upstream `nuqta-ocr`). Without `[layout]`, you can import `ocrmypdf_nuqta` and use the pure-Python `ocrmypdf_nuqta.words` module; invoking OCR line segmentation raises a `MissingDependencyError` with installation instructions.

- **With `vllm` backend (CUDA):**

  ```bash
  pip install "ocrmypdf-nuqta[layout]" "nuqta-ocr[vllm]"
  ```

- **From a local source checkout:**

  ```bash
  pip install -e ".[layout]"
  ```

---

## Usage

Once installed, OCRmyPDF discovers `ocrmypdf-nuqta` automatically through its `[project.entry-points."ocrmypdf"]` entry point.

Run OCR with Nuqta on CUDA:

```bash
ocrmypdf --ocr-engine nuqta -l ara --nuqta-device cuda in.pdf out.pdf
```

Or using the `--nuqta` shorthand flag:

```bash
ocrmypdf --nuqta -l ara --nuqta-device cuda in.pdf out.pdf
```

Use `--nuqta-text-layer bare` if you want an unvocalized (harakat-stripped) invisible text layer for easier unvocalized search:

```bash
ocrmypdf --nuqta -l ara --nuqta-device cuda --nuqta-text-layer bare in.pdf out.pdf
```

> [!WARNING]
> Do **not** pass `--plugin ocrmypdf_nuqta` when the package is installed via `pip`. OCRmyPDF loads the entry point automatically, and `pluggy` will fail if the same plugin is passed twice via `--plugin`.

### CLI Options

| Option | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `--ocr-engine` | `auto`, `tesseract`, `none`, `nuqta` | `auto` (Tesseract) | Select `nuqta` to use Nuqta Arabic OCR. |
| `--nuqta` | flag | `False` | Convenience flag to select Nuqta instead of Tesseract. |
| `--nuqta-model` | `0.8B`, `4B`, `nuqta-0.8b`, `nuqta-4b`, HF hub ID, or local path | `nuqta-0.8b` | Nuqta model weights to load. |
| `--nuqta-backend` | `auto`, `transformers`, `vllm` | `auto` | Inference backend (`auto` selects `vllm` on CUDA if installed, else `transformers`). |
| `--nuqta-device` | `auto`, `cpu`, `cuda` | `auto` | Target device (`auto` uses `cuda` when `torch.cuda.is_available()`, else `cpu`). |
| `--nuqta-dtype` | `auto`, `bfloat16`, `float16`, `float32` | `auto` | Weight precision (`auto` picks `bfloat16` if CUDA supports it, `float16` otherwise on CUDA, and `float32` on CPU). |
| `--nuqta-max-new-tokens` | integer (`64`–`8192`) | `1024` | Maximum generated token budget per line. |
| `--nuqta-text-layer` | `as-written`, `bare` | `as-written` | Script written into the invisible text layer (`as-written` keeps *tashkeel*; `bare` strips diacritics). |
| `--nuqta-line-hocr` | flag | `False` | Emit one `ocrx_word` per line (`nuqta.to_hocr`) instead of word-level boxes. |

When Nuqta is selected, the plugin forces `--jobs 1` so only one model instance is loaded per process (lazily cached behind a thread lock). When Tesseract or `none` is active, `--jobs` is left untouched.

---

## Architecture

- [`src/ocrmypdf_nuqta/__init__.py`](src/ocrmypdf_nuqta/__init__.py): OCRmyPDF `pluggy` hooks (`register_options`, `add_options`, `check_options`, `get_ocr_engine`), Pydantic options model (`NuqtaOptions`), thread-safe lazy model caching, and `NuqtaOcrEngine` (`version`, `creator_tag`, `languages`, `get_orientation`, `get_deskew`, `generate_hocr`, `generate_pdf`).
- [`src/ocrmypdf_nuqta/words.py`](src/ocrmypdf_nuqta/words.py): Pure-Python proportional word-box splitter (`split_line_words`) and word-level hOCR builder (`build_hocr`) with UBA visual slot ordering for mixed RTL/LTR/numeric lines, diacritic-zero character weighting, and multi-word ligature expansion. Also provides optional ink-projection + dynamic-programming alignment helpers (`to_word_hocr`, `build_word_lines`) that lazily import NumPy/OpenCV when invoked directly.

---

## Performance (CPU vs. GPU)

- **CPU:** Very slow. A recorded observation on an AMD Ryzen 5 2400G (4 cores / 8 threads, 15 GB RAM, no GPU) with `nuqta-0.8b` (`transformers`, `bfloat16`) took roughly **350 s** for 8 lines (~44 s/line) on a `1024×620` crop — see [MEASUREMENTS.md](MEASUREMENTS.md). The plugin logs a warning whenever it falls back to CPU.
- **GPU:** Use `--nuqta-device cuda` on an NVIDIA GPU for practical throughput.

### GPU Check & Benchmark Scripts

Run [`scripts/colab_check.sh`](scripts/colab_check.sh) on a GPU machine (such as Google Colab) to install dependencies, run OCRmyPDF with Nuqta, time the run, and inspect extracted text with `pdftotext` and PyMuPDF:

```bash
bash scripts/colab_check.sh book.pdf out.pdf nuqta-0.8b
```

For multi-page VRAM sampling and per-page auditing, see [`scripts/gpu_e2e.py`](scripts/gpu_e2e.py).

---

## Known Limitations

- **Single-column pages only:** `nuqta.read_lines` uses a horizontal projection profile; multi-column layouts are read across columns rather than column-by-column.
- **Proportional word boxes:** `ocrx_word` bounding boxes generated by `build_hocr` are proportional character-width splits of each line box rather than pixel-detected word boxes.
- **Arabic-Indic digits and mixed lines:** Arabic-Indic digit runs and mixed Arabic/digit/Latin lines may be extracted in a different order depending on OCRmyPDF's `fpdf2` text renderer and the PDF reader/extractor used.
- **Diacritic-sensitive search:** By default (`--nuqta-text-layer as-written`), the PDF text layer preserves *tashkeel*; unvocalized search queries typically do not match vocalized text in PDF viewers. Use `--nuqta-text-layer bare` if unvocalized search recall is prioritized over faithful vocalized copy/paste.
- **Renderer support:** `--pdf-renderer sandwich` is not supported and raises `NotImplementedError`; use the default `fpdf2` hOCR renderer.
- **Arabic font warning:** If no installed font provides Arabic glyphs, OCRmyPDF warns and writes an invisible text layer that remains searchable and copyable but appears blank when highlighted; installing the `NotoSansArabic` font family fixes rendering.

---

## Development & Testing

Install the package with layout and test dependencies (`poppler-utils` is used by the `pdftotext` extraction tests; `tesseract-ocr` is not required for the test suite when running Nuqta):

```bash
pip install -e ".[layout,dev]"
python -m pytest -q
```

All tests in [`tests/test_plugin.py`](tests/test_plugin.py) and [`tests/test_words.py`](tests/test_words.py) use a fake Nuqta stub so they run cleanly without a GPU, model weights, or network access.

---

## License

- **Plugin code:** [Apache-2.0](LICENSE), matching upstream [Nuqta OCR](https://github.com/SalahAlHaismawi/nuqta-ocr).
- **Model weights:** Licensed separately on Hugging Face by their authors — see [`SalahALHaismawi/Nuqta-Arabic-OCR-0.8B`](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B) and [`SalahALHaismawi/Nuqta-Arabic-OCR-4B`](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B).
