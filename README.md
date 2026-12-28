# ocrmypdf-nuqta

[![PyPI version](https://img.shields.io/pypi/v/ocrmypdf-nuqta.svg)](https://pypi.org/project/ocrmypdf-nuqta/)
[![Python >=3.11](https://img.shields.io/pypi/pyversions/ocrmypdf-nuqta.svg)](https://pypi.org/project/ocrmypdf-nuqta/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

An **alpha** [OCRmyPDF](https://ocrmypdf.readthedocs.io/) engine plugin for
Arabic OCR with fast/accurate page routing:

- **Warqa** (`waraqa==0.1.2`, Apache-2.0, ONNX, no PyTorch) reads a whole page
  quickly. Its ~228 MB models download automatically on first use.
- **Nuqta** (`nuqta-ocr>=0.4.0,<0.5`) is the accurate whole-page fallback, with
  faithful *tashkeel* (diacritics) and word-level hOCR.

Warqa is tried first in the default `auto` mode. A page that looks unreliable
is re-read in full by Nuqta. Lines are never mixed between engines.

**PyPI:** https://pypi.org/project/ocrmypdf-nuqta/

## What's new in 0.1.1

- Fixed a crash (`ValueError`) in word-level alignment on dense/long lines; such lines now fall back to proportional word boxes.
- Selecting Nuqta via `--ocr-engine nuqta`, `--nuqta` or `--nuqta-*` no longer requires the `tesseract` binary and no longer applies Tesseract image downsampling.
- Fixed duplicate model loads when mixing `backend='auto'` with an explicit backend.

## Project status

| Item | Status |
| --- | --- |
| Maturity | Alpha (`0.1.1`) — see [CHANGELOG.md](CHANGELOG.md) |
| Scope | Single-column Arabic pages, one worker (`--jobs 1`) |
| OCRmyPDF | `ocrmypdf>=17.13,<18` (`fpdf2` renderer; `--pdf-renderer sandwich` unsupported) |
| Nuqta | `nuqta-ocr>=0.4.0,<0.5` (CPU llama.cpp fallback or PyTorch/vLLM) |
| Warqa | `waraqa==0.1.2` (included in the base install) |
| Python support | `>=3.11` |
| Default OCR engine | Tesseract; select `--ocr-engine nuqta`, `--nuqta`, or `--nuqta-*` to use this plugin |
| Default routing mode | `auto` (Warqa first, whole-page Nuqta escalation) |
| Test suite | Passing (1 `xfail`: Arabic-Indic digit order on OCRmyPDF `>=17.14`); fake engines and mocked inference, no model download or network |
| Real-model runs | Warqa on text/table/timetable pages; Nuqta `0.1.1` (from TestPyPI) with `nuqta-0.8b` on Colab T4 (3 book pages, `tesseract` uninstalled), plus `llama.cpp` on CPU |

### Verified

- `ocrmypdf --ocr-engine nuqta --nuqta-mode auto -l ara in.pdf out.pdf`
  runs Warqa first and escalates to Nuqta for every firing routing rule or a
  Warqa failure (covered by tests and real-model runs).
- End-to-end execution of `0.1.1` (installed from TestPyPI) with real
  `nuqta-0.8b` weights on a Colab T4 GPU (3 book pages, `tesseract`
  uninstalled) via `ocrmypdf --nuqta -l ara --nuqta-device cuda --force-ocr`,
  exiting with code `0` and producing a searchable PDF whose `pdftotext` output
  matched the printed page for normal vocalized lines.
- Each routing rule is unit-tested: low text volume, empty text on an inked
  page, table region detected, and line-count shortfall.
- A normal text page stays on Warqa; a mocked empty Warqa page escalates to
  Nuqta; a table page goes straight to whole-page Nuqta; a Warqa error
  escalates with the named reason `waraqa_error`.
- Every generated page records the engine that produced it in hOCR and in the
  PDF `/Creator` metadata; the one-line stderr summary reports pages, fast
  pages, escalated pages, errors and escalation reasons.
- An inked page with no text raises `EmptyPageError` and writes no hOCR or text
  for that page; a truly blank page logs a warning and is counted as an error.
- `ocrmypdf-nuqta download-model` fetches the Nuqta GGUF + mmproj files with
  size and SHA-256 checks, partial-download resume and restart rules.
- Tesseract remains the default OCR engine unless Nuqta is explicitly requested
  via `--ocr-engine nuqta`, `--nuqta`, or any `--nuqta-*` flag (and explicit
  `--ocr-engine tesseract` / `none` overrides `--nuqta-*`).
- Automatic plugin discovery via OCRmyPDF's `ocrmypdf` entry point in a clean
  environment.
- The unit and end-to-end tests run against fake engines and mocked inference:
  no GPU, no model download and no network are required.

### Not verified yet

- The `4B` Nuqta model (`nuqta-4b`) and the `vllm` backend through the plugin.
- Copying and searching Arabic-Indic digits or mixed Arabic/Latin text in
  every PDF reader.
- Accuracy loss from 4-bit (`Q4_K_M`) Nuqta quantisation versus the
  full-precision Transformers weights.
- Real-model inference through the `llama-cpp-python` fallback; the measured
  CPU runs used prebuilt `llama-mtmd-cli` (the Python path is covered by
  mocked tests).
- A dense-page CPU timing at every model setting; see
  [MEASUREMENTS.md](MEASUREMENTS.md) for the recorded CPU runs and caveats.

## Modes

Select a mode with `--nuqta-mode {auto,fast,accurate}`. The default is `auto`.

| Mode | Behaviour |
| --- | --- |
| `auto` | Warqa reads the whole page first. If any routing rule fires, or Warqa fails, the **whole page** is re-read by Nuqta. |
| `fast` | Warqa only. Nuqta is never loaded or validated. Fast, but **unsafe for tables and dense layouts** because there is no escalation. |
| `accurate` | Nuqta only. Reads the whole page with Nuqta; Warqa is not loaded. |

### `auto` routing rules

All thresholds live in `src/ocrmypdf_nuqta/routing.py` (`RoutingConfig` /
`DEFAULT_CONFIG`), with their defaults documented alongside the fields. The
rules are pure functions over a `PageObservation` and are unit-tested.

| Reason | Fires when | Default thresholds |
| --- | --- | --- |
| `low_text_volume` | Warqa returned fewer non-whitespace characters than expected from the detected line boxes | `min_chars_ratio=0.35` × (`detected_lines` × `min_chars_per_line=20`) |
| `empty_text_on_inked_page` | Warqa returned empty or near-empty text on a page that has ink | `near_empty_chars=16`, `ink_coverage_threshold=0.005` |
| `table_detected` | Warqa's layout model reports a `table` region at or above the score threshold | `table_score_threshold=0.5` |
| `line_count_shortfall` | Warqa's non-empty line count is far below the detected line count | `line_count_ratio=0.6`, only when detected lines ≥ `min_detected_lines=3` |
| `waraqa_error` | Warqa failed to run or produced no usable page | automatic Nuqta fallback in `auto` |

Detected line boxes come from Nuqta's classical layout detector
(`nuqta.segment_page`); ink coverage is the fraction of dark pixels on the
page. If either optional signal is unavailable, the rules that depend on it
are skipped with a warning rather than guessed.

`auto` always escalates the **whole page**. It never sends line crops or mixes
Warqa and Nuqta lines on one page. If a page produces no text, no silent empty
page is emitted:

- An inked page with no text raises `EmptyPageError`; no hOCR or text output
  is written for that page, the run fails, and the summary counts the error.
- A page with no ink at all is a genuine blank page: a warning is logged, the
  page is blank, and the summary records it under `errors`.

## Provenance and summary

Each page records the engine that produced it:

- **hOCR:** `<meta name="ocr-system" ... page-engine=...>` plus
  `ocr-engine="waraqa"` or `ocr-engine="nuqta"` on every `ocr_line`.
- **PDF `/Creator`:** engine configuration plus per-page engines, for example:

  ```text
  OCRmyPDF 17.15.1 / Nuqta OCR 0.1.1 [backend=llamacpp; runtime=llama-mtmd-cli; model=nuqta-ocr-0.8b-Q4_K_M.gguf; quant=Q4_K_M; mode=auto; waraqa=0.1.2]; pages=000001_ocr:waraqa,000002_ocr:nuqta(escalated:table_detected)
  ```

- **stderr:** one-line cumulative routing summary printed as pages finish:

  ```text
  nuqta routing summary: pages=2 fast=1 escalated=1 errors=0 reasons=table_detected:1
  ```

  `reasons` lists each firing reason with its count (or `none`).

## Comparison: Warqa vs Nuqta vs Tesseract

Comparison of the two engines bundled/supported by this plugin alongside
OCRmyPDF's default **Tesseract** engine. Measured values come from
[MEASUREMENTS.md](MEASUREMENTS.md) and
[bench/results/profile-20261219-110826.md](bench/results/profile-20261219-110826.md)
(AMD Ryzen 5 2400G, 15 GB RAM, no GPU).

| Metric / Feature | Warqa (`--nuqta-mode fast`) | Nuqta (`--nuqta-mode accurate`) | Tesseract (OCRmyPDF default) |
| --- | --- | --- | --- |
| Role in this plugin | Fast first pass in `auto` mode | Accurate whole-page fallback in `auto` mode | Default when no Nuqta flag is passed |
| Runtime & hardware | CPU via ONNX Runtime; no PyTorch or GPU needed | GPU recommended (`transformers` / `vllm`); CPU fallback via `llama.cpp` | Native CPU binary (`tesseract-ocr`); no Python ML stack or GPU |
| Model size / download | ~228 MB ONNX, auto-downloaded on first use | CPU GGUF + mmproj ~765 MB (`ocrmypdf-nuqta download-model`); GPU weights via Hugging Face | System `ara` traineddata package |
| Speed (CPU benchmark) | **4.5–8.3 s/page** | **534–920 s/page** (`llama-mtmd-cli`, `Q4_K_M`) | Not benchmarked in this repo\* |
| Word F1 — business quote | **0.898** | **0.930** | Not benchmarked in this repo\* |
| Word F1 — table | **0.802** | **0.983** | Not benchmarked in this repo\* |
| Dense timetable | Returned no text | Recovered text | Not benchmarked in this repo\* |
| Diacritics (*tashkeel*) | Preserved (1.98%–29.11% share on book pages 19–28) | Trained for faithful *tashkeel* (`as-written` default, `bare` optional) | Not benchmarked in this repo\* |
| Layout / columns | Built-in layout detection (reports `table` / `picture` regions) | Single-column horizontal projection profile | General page layout segmentation (supports multi-column) |
| Word boxes | Proportional splits of line boxes | Proportional splits of line boxes | Native pixel-detected word boxes |
| OCRmyPDF PDF renderer | `fpdf2` hOCR only (`sandwich` unsupported) | `fpdf2` hOCR only (`sandwich` unsupported) | `fpdf2` and `sandwich` |

\* `tesseract` was not installed on the profiling host (`shutil.which("tesseract")` returned nothing), so no Tesseract speed, F1, or diacritic numbers were recorded here. To add local Tesseract baselines on your own machine, install `tesseract-ocr` (with `ara` traineddata) and run `bench/profile_run.py`, which automatically attaches per-page Tesseract comparisons when `tesseract` is on `PATH`.

### Which engine should you pick?

- **`--ocr-engine nuqta --nuqta-mode auto` (recommended for Arabic):** runs
  Warqa first for speed and escalates the whole page to Nuqta whenever a table,
  low text volume, empty inked page, line-count shortfall, or Warqa error is
  detected.
- **`--nuqta-mode fast`:** Warqa only — fastest on clean single-column Arabic
  prose without tables, and requires no PyTorch/GPU. Unsafe for tables and
  dense layouts because it never escalates.
- **`--nuqta-mode accurate`:** Nuqta only — best choice for tables or when
  faithful *tashkeel* matters most; strongly recommended on a CUDA GPU
  (`--nuqta-device cuda`).
- **Tesseract (default):** stays active whenever Nuqta is not requested — use
  it when you want OCRmyPDF's default multi-column/sandwich pipeline, non-Arabic
  languages, or zero Python ML dependencies.

## Measurements: why tables need escalation

Recorded benchmark results on the Arabic documents (see
[MEASUREMENTS.md](MEASUREMENTS.md) for the local development runs and
configuration details):

- **Speed:** Warqa took **4.5–8.3 s/page**, versus **534–920 s/page** for
  Nuqta on CPU.
- **Accuracy (word F1):**
  - Business quote: Warqa **0.898** vs Nuqta **0.930**.
  - Table: Warqa **0.802** vs Nuqta **0.983**.
- **Dense timetable:** Warqa returned **nothing** on the dense timetable
  page, while Nuqta recovered text.

These results are why `auto` is the default and why **`fast` is unsafe for
tables without escalation**: Warqa can miss a dense table or return an empty
page. `auto` catches the table region, near-empty text, low volume and line
shortfalls and hands the whole page to Nuqta.

## Requirements

- Python 3.11 or newer.
- OCRmyPDF `>=17.13,<18`.
- `waraqa==0.1.2` (installed by the base package). It uses ONNX Runtime on CPU
  and does **not** require PyTorch. Its ~228 MB models auto-download on first
  use.
- Nuqta (`nuqta-ocr>=0.4.0,<0.5`) for `auto` escalation or `accurate` mode.
  - On a CUDA GPU: `[torch]` (or `[vllm]`) extra.
  - On a CPU-only machine: `[llamacpp]` extra and the Nuqta GGUF + mmproj
    files, or a prebuilt `llama-mtmd-cli` on `PATH`.
- `tesseract-ocr` (`tesseract` binary on `PATH`) is **not** needed when Nuqta
  is selected via `--ocr-engine nuqta`, `--nuqta`, or `--nuqta-*` (verified
  both with a fake Nuqta engine and `PATH` cleared, and with a real
  `nuqta-0.8b` run of `0.1.1` on Colab T4 with `tesseract` uninstalled). The
  default path (no Nuqta flag) still uses Tesseract and requires it. Other
  OCRmyPDF stages or plugins that might invoke `tesseract` are untested.
- `poppler-utils` (`pdftotext`) is optional, recommended if verifying extracted
  PDF text layers or running the test/check scripts.
- The `layout` extra is optional; its OpenCV/NumPy dependencies are already
  pulled in by the base `opencv-python-headless` requirement.

## Install

Choose the install that matches your hardware and the pages you process:

- **Base install (Warqa fast path on CPU, no PyTorch):**

  ```bash
  pip install ocrmypdf-nuqta
  ```

  Installs Warqa (`waraqa==0.1.2`, ONNX Runtime on CPU) and `ocrmypdf-nuqta`.
  This is enough for `--nuqta-mode fast` and for clean single-column Arabic
  pages in the default `auto` mode. Any page that escalates to Nuqta (tables,
  empty inked pages, low text volume, line-count shortfalls) requires one of
  the Nuqta backends below.

- **CPU Nuqta fallback (`llama.cpp`, no PyTorch):**

  Download the Nuqta `Q4_K_M` GGUF and `mmproj` files (~765 MB, verified by
  size and SHA-256) once:

  ```bash
  ocrmypdf-nuqta download-model
  ```

  You also need **one** `llama.cpp` runtime:
  1. **Preferred:** put a prebuilt `llama-mtmd-cli` binary on `PATH` (no C++
     compiler required, and only the base `pip install ocrmypdf-nuqta` is
     needed).
  2. **Python fallback:** install the `[llamacpp]` extra (builds or installs
     `llama-cpp-python>=0.3.38`, used when `llama-mtmd-cli` is not on `PATH`):

     ```bash
     pip install "ocrmypdf-nuqta[llamacpp]"
     ```

- **CUDA GPU (`transformers` or `vllm`) — when `[torch]` / `[vllm]` is needed:**

  Install `[torch]` (or `[vllm]`) when running Nuqta on an NVIDIA CUDA GPU,
  when using `--nuqta-fallback-model` or `--nuqta-number-check-model` (neither
  flag is supported on CPU `llama.cpp`), or when you want full-precision
  `bfloat16`/`float16` weights instead of the 4-bit `Q4_K_M` GGUF:

  ```bash
  pip install "ocrmypdf-nuqta[torch]"
  # or, for vLLM instead of Transformers:
  pip install "ocrmypdf-nuqta[vllm]"
  ```

- **From a local checkout for development and tests:**

  ```bash
  pip install -e ".[dev]"
  ```

The base install does not install `llama-cpp-python`, PyTorch or vLLM.

### Nuqta models on CPU

`ocrmypdf-nuqta download-model` fetches
`nuqta-ocr-0.8b-Q4_K_M.gguf` and `nuqta-ocr-0.8b-mmproj-f16.gguf` from
Hugging Face into `~/.cache/ocrmypdf-nuqta/` (override with `--cache-dir` or
`OCRMYPDF_NUQTA_CACHE_DIR`). Downloads are resumable and verified by size and
SHA-256.

- If `llama-mtmd-cli` is on `PATH`, it is preferred; otherwise
  `llama-cpp-python` from the `[llamacpp]` extra is used.
- OCR never downloads Nuqta models implicitly. Missing or incomplete files
  fail with the exact `ocrmypdf-nuqta download-model` command to run.
- Explicit paths: `--nuqta-llamacpp-model` and `--nuqta-llamacpp-mmproj`.
- Defaults: `--temp 0`, `-c 8192`, `--image-max-tokens 4096`, and physical
  CPU core count as threads (`--nuqta-image-max-tokens` and
  `--nuqta-threads` override them).
- Accuracy caveat: the CPU GGUF is 4-bit quantised (`Q4_K_M`); its accuracy
  versus the full-precision Transformers weights has not been measured yet.

The Transformers backend downloads its Hugging Face weights on first use.

## Usage

Once installed, the plugin is discovered through the OCRmyPDF entry point.
Tesseract stays the default engine unless you select `--ocr-engine nuqta`,
`--nuqta`, or any `--nuqta-*` option.

```bash
# Default: Warqa first, escalate unreliable pages to Nuqta on CPU
ocrmypdf --ocr-engine nuqta -l ara in.pdf out.pdf

# Explicit modes
ocrmypdf --ocr-engine nuqta --nuqta-mode fast -l ara in.pdf out.pdf
ocrmypdf --ocr-engine nuqta --nuqta-mode accurate -l ara in.pdf out.pdf

# GPU: auto resolves to Transformers when CUDA is detected
ocrmypdf --ocr-engine nuqta --nuqta-device cuda -l ara in.pdf out.pdf

# CPU with explicit local Nuqta files
ocrmypdf --ocr-engine nuqta --nuqta-mode auto -l ara \
  --nuqta-llamacpp-model /path/to/nuqta-ocr-0.8b-Q4_K_M.gguf \
  --nuqta-llamacpp-mmproj /path/to/nuqta-ocr-0.8b-mmproj-f16.gguf \
  in.pdf out.pdf
```

With `--nuqta-backend auto` (the default), the plugin chooses `llamacpp` when
no CUDA GPU is detected and `transformers` when one is, and logs the reason at
INFO level. It does not silently fall back to another backend: a missing
runtime or model file stops the run with an error naming the required extra or
the `ocrmypdf-nuqta download-model` command. Pass `--nuqta-backend
{auto,llamacpp,transformers,vllm}` to choose explicitly.

> Do **not** pass `--plugin ocrmypdf_nuqta` when the package is installed via
> its entry point: OCRmyPDF loads the entry point first and `pluggy` then
> rejects the duplicate plugin.

### Options

```text
  --ocr-engine {auto,tesseract,none,nuqta}
                        OCR engine to use. 'nuqta' uses this Arabic OCR plugin.

Nuqta OCR:
  --nuqta               Use Nuqta/Warqa Arabic OCR instead of Tesseract
                        (or pass --ocr-engine nuqta)
  --nuqta-model NUQTA_MODEL
                        Nuqta model choice (0.8B, 4B, nuqta-0.8b, nuqta-4b),
                        Hugging Face hub id or local path (default: nuqta-0.8b)
  --nuqta-backend {auto,llamacpp,transformers,vllm}
                        Nuqta inference backend; auto picks llama.cpp unless
                        CUDA is detected (default: auto)
  --nuqta-device {auto,cpu,cuda}
                        Inference device for transformers/vLLM
  --nuqta-dtype {auto,bfloat16,float16,float32}
                        Model weight dtype for transformers/vLLM
  --nuqta-llamacpp-model NUQTA_LLAMACPP_MODEL
                        Explicit GGUF model path for llama.cpp
  --nuqta-llamacpp-mmproj NUQTA_LLAMACPP_MMPROJ
                        Explicit mmproj path for llama.cpp
  --nuqta-image-max-tokens NUQTA_IMAGE_MAX_TOKENS
                        maximum image tokens per line crop for llama.cpp;
                        llama.cpp downscales a crop that needs more tokens
                        than this cap, and it counts against the -c 8192
                        context (default: 4096)
  --nuqta-threads NUQTA_THREADS
                        CPU threads for llama.cpp (default: physical core count)
  --nuqta-max-new-tokens NUQTA_MAX_NEW_TOKENS
                        Token budget per line (default: 1024)
  --nuqta-min-dpi DPI   minimum raster DPI floor applied via OCRmyPDF
                        --oversample; opt-in (default: 0 leaves the choice to
                        OCRmyPDF). Try 400 when pages escalate to Nuqta;
                        explicit non-zero --oversample wins. Note: OCRmyPDF
                        always puts "oversample" in model_fields_set, so when
                        --nuqta-min-dpi is non-zero, explicit --oversample 0
                        cannot be distinguished from an omitted flag and will
                        be raised to --nuqta-min-dpi; use --nuqta-min-dpi 0 to
                        disable.
  --nuqta-fallback-model NUQTA_FALLBACK_MODEL
                        optional Nuqta model (0.8B, 4B, nuqta-0.8b, nuqta-4b,
                        hub id or local path) to re-read lines that loop,
                        count, or come back empty on an inked crop
                        (auto/accurate with transformers/vLLM only; loaded
                        lazily; ignored with a warning in fast mode and on
                        CPU llama.cpp)
  --nuqta-number-check-model NUQTA_NUMBER_CHECK_MODEL
                        optional Nuqta model (0.8B, 4B, nuqta-0.8b, nuqta-4b,
                        hub id or local path) to re-read lines containing
                        numbers and log disagreements (auto/accurate with
                        transformers/vLLM only; loaded lazily; ignored with a
                        warning in fast mode and on CPU llama.cpp)
  --nuqta-text-layer {as-written,bare}
                        Script written into the invisible text layer
  --nuqta-line-hocr     Emit one ocrx_word per line instead of word boxes
  --nuqta-mode {auto,fast,accurate}
                        auto: Warqa first, whole-page Nuqta escalation when a
                        routing rule fires (default); fast: Warqa only;
                        accurate: Nuqta only
```

The plugin forces `--jobs 1` when the Nuqta plugin is selected so only one
model instance is loaded per process.

### Resolution trade-off

At the 200 DPI many scans carry, a 10–11 pt Arabic line is only ~28 px tall,
so Warqa has to interpolate it up to its 64 px line height and Nuqta sees a
thin crop. `--nuqta-min-dpi` lets you raise OCRmyPDF's `--oversample` floor
opt-in, and **defaults to `0`** (leave raster DPI to OCRmyPDF).

That default is **measured on real Arabic documents, not theoretical**: in
baseline-vs-400 DPI benchmarks on 200 DPI scans (AMD Ryzen 5 2400G, Warqa
path), raising the raster to 400 DPI quadrupled intermediate pixel counts,
made the Warqa path **22–26% slower** on 3 of 4 rasterized documents, left
dense vocalized book accuracy unchanged (`3.24%` CER / `14.07%` WER), nudged
clean book pages only slightly (`8.73% → 8.35%` CER), and **degraded**
accuracy on both complex layouts — tables (`65.49% → 70.57%` CER, `+5.08 pp`)
and numbers/dates (`29.51% → 33.93%` CER, `+4.42 pp`, turning `[QT-2026-101]`
into `[101-2026-01]` and `(NFC)` into `(NFQ)`). Pure digital vector PDFs were
unaffected because OCRmyPDF already uses `VECTOR_PAGE_DPI = 400`.

Pass `--nuqta-min-dpi 400` when pages escalate to Nuqta and you want to test
sharper crops. When `--nuqta-min-dpi` is non-zero, an explicit non-zero
`--oversample` still wins; because OCRmyPDF always puts `"oversample"` in
`model_fields_set`, an explicit `--oversample 0` cannot be distinguished from
an omitted flag and will still be raised to `--nuqta-min-dpi`, so use
`--nuqta-min-dpi 0` as the actual escape hatch. On the CPU `llama.cpp`
backend, `--nuqta-image-max-tokens` caps each crop's image tokens (downscaling
any crop that exceeds it) and shares the `-c 8192` context window with the
prompt and generated output.

`--nuqta-fallback-model` and `--nuqta-number-check-model` are off by default
and apply only to `auto`/`accurate` mode on the `transformers` and `vllm`
backends; both load lazily so clean pages never pay for them, and per-page
`escalated`, `failed`, and `numbers_disagree` counts are logged at `WARNING`
level. In `--nuqta-mode fast` (Warqa only) or on the CPU `llama.cpp` backend
(which builds no `nuqta.OCR`), setting either flag logs a warning once and
ignores it.

### Downloading models manually

```bash
ocrmypdf-nuqta download-model
# or choose a directory:
ocrmypdf-nuqta download-model --cache-dir /path/to/cache
# re-download both files:
ocrmypdf-nuqta download-model --force
```

## Speed and hardware

- **Warqa (`fast` or first pass of `auto`):** CPU ONNX, no PyTorch, no GPU
  required. Recorded benchmark time is **4.5–8.3 s/page**. Model files
  (~228 MB) download on first use.
- **Nuqta on CPU (`llamacpp`):** practical only for occasional pages. Earlier
  CPU runs took roughly **47 s/line** on an AMD Ryzen 5 2400G (about 237 s for
  a 5-line page); the `auto` table escalation in this repository uses the
  explicit `--nuqta-image-max-tokens 512` option to keep CPU runs bounded.
  See [MEASUREMENTS.md](MEASUREMENTS.md). Recorded full-page CPU benchmark
  times are **534–920 s/page**.
- **Nuqta on GPU:** pass `--nuqta-device cuda` on a CUDA machine; `auto`
  selects `transformers`. This is the practical choice for dense pages and
  tables.

### GPU check and benchmark scripts

Run [`scripts/colab_check.sh`](scripts/colab_check.sh) on a GPU machine (such
as Google Colab) to install dependencies, run OCRmyPDF with Nuqta, time the run,
and inspect extracted text with `pdftotext` and PyMuPDF:

```bash
bash scripts/colab_check.sh book.pdf out.pdf nuqta-0.8b
```

For multi-page VRAM sampling and per-page auditing, see
[`scripts/gpu_e2e.py`](scripts/gpu_e2e.py).

## Architecture

- [`src/ocrmypdf_nuqta/__init__.py`](src/ocrmypdf_nuqta/__init__.py): OCRmyPDF plugin hooks, option validation,
  `auto`/`fast`/`accurate` dispatch, whole-page escalation, empty-page guards,
  per-page provenance, PDF metadata and stderr summary.
- [`src/ocrmypdf_nuqta/routing.py`](src/ocrmypdf_nuqta/routing.py): centralized `RoutingConfig` defaults,
  `PageObservation`, the four pure escalation rules, `decide`,
  `evaluate_page`, `Escalation` and `RunStats`.
- [`src/ocrmypdf_nuqta/backend_waraqa.py`](src/ocrmypdf_nuqta/backend_waraqa.py): Warqa page backend. Runs
  `waraqa <page.png> --page -o <outdir>`, reads `book.txt`, strips
  `--- ص N ---` page separators, parses line boxes and table assets from the
  page JSON, and exposes `read_page` / `read_many`.
- [`src/ocrmypdf_nuqta/backend_llamacpp.py`](src/ocrmypdf_nuqta/backend_llamacpp.py): CPU `llama-mtmd-cli` /
  `llama-cpp-python` backend implementing `read_many`, plus the checked
  resumable model downloader.
- [`src/ocrmypdf_nuqta/words.py`](src/ocrmypdf_nuqta/words.py): proportional word-box splitter and word-level
  hOCR builder, including `ocr-engine` attributes and `ocr-system` metadata.
- [`src/ocrmypdf_nuqta/cli.py`](src/ocrmypdf_nuqta/cli.py) and [`src/ocrmypdf_nuqta/__main__.py`](src/ocrmypdf_nuqta/__main__.py):
  `ocrmypdf-nuqta download-model` console command.
- `tests/`: `test_routing.py` (each rule and config), `test_waraqa.py`
  (page pipeline, separator stripping, parsing, errors), `test_auto_mode.py`
  (mode dispatch, escalation, table routing, summary/provenance and empty-page
  errors), `test_plugin.py`, `test_llamacpp.py`, `test_words.py`.

## Using with JabRef

JabRef invokes OCRmyPDF with a 10-minute per-file timeout
(`OcrUtils.TIMEOUT_MINS = 10`) and the command:

```bash
ocrmypdf --skip-text --ocr-engine nuqta -l ara in.pdf out.pdf
```

Before running OCR through JabRef, pre-download the model weights so the
download does not consume the 10-minute budget (missing weights fail fast
instead of downloading during OCR):

```bash
# Required for Warqa (fast first pass in default auto mode):
ocrmypdf-nuqta download-model --backend waraqa
# Optional, for GPU/forced CPU Nuqta escalation or accurate mode:
ocrmypdf-nuqta download-model --backend nuqta
# Or download both:
ocrmypdf-nuqta download-model --backend all
```

On CPU-only machines (no CUDA GPU), the default `auto` mode stays on Warqa for
the whole document instead of escalating to Nuqta (534–920 s/page on CPU), and
logs the routing reason for every page. Pass `--nuqta-force-escalation` (or set
`OCRMYPDF_NUQTA_FORCE_ESCALATION=1`) or `--nuqta-page-budget SECONDS` (when
`SECONDS >= 920`) to opt back into CPU escalation. On CUDA GPUs, `auto`
escalation keeps its normal behavior.

Measured end-to-end with the exact JabRef command above on a 41-page
single-column Arabic book rasterized at 200 DPI (AMD Ryzen 5 2400G, CPU only,
models pre-cached): **`204.80 s` wall time** (`5.00 s/page`, `41 fast`,
`0 escalated`, `0 errors`, 2 pages kept on Warqa via `gate=cpu_no_cuda`) —
see [MEASUREMENTS.md](MEASUREMENTS.md).

### JabRef limits

- **Single-column Arabic pages only:** line segmentation uses a horizontal
  projection profile; two-column pages are read across columns rather than
  down.
- **Tested on Linux only:** Windows and macOS are untested.
- **Unvocalized search misses vocalized text:** the text layer defaults to
  `as-written`, so unvocalized search queries will not match vocalized text
  (pass `--nuqta-text-layer bare` if unvocalized search recall matters more
  than diacritics).
- **No whole-document benchmark before this run:** prior real-model
  measurements covered only 1–3 pages; the 41-page CPU run recorded in
  [MEASUREMENTS.md](MEASUREMENTS.md) is the first whole-document benchmark.

## Limitations

- **Single-column Arabic pages:** Nuqta's line segmentation uses a horizontal
  projection profile; multi-column pages are read across columns rather than
  down. Warqa handles page layout detection, but `auto` escalates tables to
  Nuqta for accuracy.
- **`fast` has no safety net:** it never escalates, so table pages and dense
  multi-column layouts can lose text; Warqa returned nothing on the dense
  timetable. Use `auto` or `accurate` when tables matter.
- **Proportional word boxes:** `ocrx_word` boxes are proportional splits of
  line boxes by character width, not detected word bounding boxes.
- **Arabic-Indic digits and mixed lines:** digit runs and mixed
  Arabic/digit/Latin lines may be extracted in a different order depending on
  the PDF tool or viewer.
- **Diacritic-sensitive search:** searchable text is vocalized; viewers match
  queries against the text layer, so unvocalized queries do not match
  vocalized text. Use `--nuqta-text-layer bare` if unvocalized search recall is
  prioritized over faithful vocalized copy/paste.
- **Renderer support:** `--pdf-renderer sandwich` is not supported; use the
  default `fpdf2` hOCR renderer.
- **Arabic font warning:** If no installed font provides Arabic glyphs,
  OCRmyPDF warns and writes an invisible text layer that remains searchable and
  copyable but appears blank when highlighted; installing the `NotoSansArabic`
  font family fixes rendering.
- **Pre-downloaded models:** Warqa ONNX weights and Nuqta GGUF weights must be
  fetched before running OCR with
  `ocrmypdf-nuqta download-model --backend waraqa` (or `--backend nuqta` /
  `--backend all`); OCR fails fast if weights are missing instead of
  downloading silently.

## How this plugin was built

This plugin was developed with heavy assistance from an AI coding agent
(code, tests, measurement harness and documentation drafts). The developer
reviewed the code and results. Issues and pull requests are reviewed by a
human.

## Model licenses

The plugin's code is Apache-2.0. The OCR engines and models are licensed
separately by their authors:

- [Waraqa](https://github.com/ieasybooks/waraqa) (`waraqa==0.1.2`, Apache-2.0)
  and its ONNX models at
  [ieasybooks-org/waraqa](https://huggingface.co/ieasybooks-org/waraqa).
- [`SalahALHaismawi/Nuqta-Arabic-OCR-0.8B`](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B)
- [`SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF`](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF)
- [`SalahALHaismawi/Nuqta-Arabic-OCR-4B`](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B)

See each model card for its license and terms of use.

## License

Apache-2.0, matching Nuqta OCR and Warqa.
