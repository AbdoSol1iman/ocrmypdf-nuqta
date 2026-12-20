# Measurements

This is a raw development note, not a benchmark. It records what was measured
so the README does not claim numbers that are not written down anywhere.

## 2026-11-08 — OCRmyPDF plugin on CPU (Nuqta)

- Host: AMD Ryzen 5 2400G (4 cores / 8 threads), 15 GB RAM, no GPU
- OCRmyPDF 17.13.0, plugin 0.1.0, Nuqta 0.8B, `transformers`, bfloat16
- Input: a 1024×620 crop of page 21, eight detected lines
- Model was already cached; the run produced the PDF at 12:48:40 and started
  after 12:42:47, so wall clock was roughly **350 s** for eight lines
  (about 44 s/line including image work). This was not instrumented per line
  and should be treated as an observation, not a benchmark.
- Output: searchable text layer; `٢٤` was extracted as `٤٢` (the known
  single-word RTL reversal).

## 2026-12-17 — llama.cpp CPU backend, real model (Nuqta)

- Host: AMD Ryzen 5 2400G (4 physical cores / 8 threads, AVX2), 15 GB RAM,
  no GPU.
- Environment: Python 3.14.3, OCRmyPDF 17.15.1, plugin working tree `0.1.0`
  (alpha), `nuqta-ocr` 0.4.0; no `torch`/`transformers`, `vllm`, or
  `llama-cpp-python` installed.
- Runtime: prebuilt `llama-mtmd-cli` version 1.2.0-dev (build 13394, commit
  `f3b8dfce8`) found on `PATH`.
- Model: `SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF`, downloaded with
  `python -m ocrmypdf_nuqta download-model --cache-dir /tmp/opencode/nuqta-cache`
  and verified by size and SHA-256:
  - `nuqta-ocr-0.8b-Q4_K_M.gguf`: 559,595,520 bytes, SHA-256
    `e68f6da1531330fa499e30f4b8d240936299ee6e1e2865dd01aa8ec482960f07`
  - `nuqta-ocr-0.8b-mmproj-f16.gguf`: 204,986,688 bytes, SHA-256
    `ca24aaf3a572147676411ba661f754eeadb66aa1daf8d133dc001e556370ed41`
- Backend settings: `auto` resolved to `llamacpp` (no CUDA GPU detected);
  `nuqta.PROMPTS["as-written"]`, `--temp 0`, `-c 8192`,
  `--image-max-tokens 4096`, `-t 4` (physical core count), `-ngl 0`,
  `--no-warmup`, `--jinja`.
- One-page run on `/home/dev911/ocr-bench/data/book/page_23.png`
  (1024×1867, 5 detected lines) with the real model:

  ```bash
  PATH="/tmp/opencode/llama-bin/llama-b13394:$PATH" \
  OCRMYPDF_NUQTA_CACHE_DIR="/tmp/opencode/nuqta-cache" \
  /usr/bin/time -f 'WALL=%e USER=%U SYS=%S MAXRSS=%M' \
    .venv/bin/python -m ocrmypdf -l ara --ocr-engine nuqta --force-ocr \
    --image-dpi 200 --output-type pdf \
    /home/dev911/ocr-bench/data/book/page_23.png /tmp/opencode/page23.pdf
  ```

- Result: `RC=0`, `WALL=237.21 s`, `USER=847.09 s`, `SYS=7.11 s`,
  `MAXRSS=1,414,632 KB` — about **47.4 s per line** including PDF conversion,
  segmentation and hOCR.
- Output metadata (from `pdfinfo`):
  `Creator: OCRmyPDF 17.15.1 / Nuqta OCR 0.1.0 [backend=llamacpp;
  runtime=llama-mtmd-cli; model=nuqta-ocr-0.8b-Q4_K_M.gguf; quant=Q4_K_M]`.
  `pdftotext -enc UTF-8` extracted the 5 lines in order.
- Single-line timing on the dense 23-line page `page_21.png` (same runtime and
  model): line index 2 took **41.805 s** and returned the expected Arabic line.
  A verbose run at `--image-max-tokens 1024` showed the vision path dominating:
  image encode ~23.4 s and image decode ~12.65 s, versus ~1.07 s generation for
  20 tokens (total ~39.8 s). The CLI reloads the model for each line.
- Extrapolation, not a measured full-page run: 23 dense lines at ~42–47 s/line
  is roughly **16–18 minutes** per page on this CPU.
- Accuracy was not systematically evaluated in this run, and 4-bit `Q4_K_M`
  quantisation loss versus the Transformers weights remains unmeasured.
  Real-model inference through the `llama-cpp-python` fallback was not run
  here; only the prebuilt `llama-mtmd-cli` path was measured.

## 2026-12-18 — Warqa fast-page backend and auto routing

- Host and software: same AMD Ryzen 5 2400G (4 physical cores / 8 threads),
  15 GB RAM, no GPU; Python 3.14.3 `.venv`, OCRmyPDF 17.15.1, plugin 0.1.0,
  `waraqa` 0.1.2, `nuqta-ocr` 0.4.0. Warqa uses ONNX Runtime on CPU and needs
  no PyTorch.
- **Benchmark summary recorded for the README:**

  | Metric | Warqa | Nuqta (accurate) |
  | --- | --- | --- |
  | Seconds per page | 4.5–8.3 | 534–920 (CPU) |
  | Word F1, business quote | 0.898 | 0.930 |
  | Word F1, table | 0.802 | 0.983 |
  | Dense timetable | returned no text | recovered text |

  The `auto` rules exist because of the table and timetable results: table
  pages lose accuracy on Warqa, and a dense timetable can return nothing.
  **`fast` is unsafe for tables without escalation.**

- Local warm Warqa CLI (`waraqa <page.png> --page -o <outdir>`) timings on this
  CPU during implementation (first run added model download time and took
  84.54 s):

  | Page | Warm wall time | Warqa lines (non-empty) | Layout assets |
  | --- | --- | --- | --- |
  | `quote/page.png` | 23.85 s | 63 (63) | table 0.992, picture 0.963 |
  | `nabta_table/page.png` | 18.31 s | 45 (42) | table 0.966 |
  | `schedule/page.png` | 17.10 s | 31 (23) | none; `book.txt` empty |
  | `nabta_table_p2.png` | 14.89 s | 84 (84) | table 0.945 |
  | `schedule_top.png` | 11.51 s | 45 (36) | picture 0.944; 8 chars |
  | `book/page_24.png` | 10.70 s | 24 (24) | none; 1016 chars |

  These local timings are slower than the benchmark range above; they are
  recorded separately rather than mixed into the benchmark table.

- `routing.evaluate_page` on those Warqa results (text cleaned with
  `clean_book_text`, detected lines from `nuqta.segment_page`, ink coverage
  from dark-pixel fraction):

  | Page | Warqa chars | Warqa lines | Detected lines | Ink | Table scores | Reasons |
  | --- | ---: | ---: | ---: | ---: | --- | --- |
  | `book/page_24.png` | 1008 | 24 | 23 | 0.056 | none | none (stays on Warqa) |
  | `nabta_table/page.png` | 577 | 41 | 8 | 0.014 | 0.966 | `table_detected` |
  | `quote/page.png` | 1871 | 63 | 28 | 0.133 | 0.992 | `table_detected` |
  | `schedule/page.png` | 0 | 15 | 2 | 0.016 | none | `low_text_volume`, `empty_text_on_inked_page` |
  | `nabta_table_p2.png` | 752 | 84 | 22 | 0.017 | 0.945 | `table_detected` |
  | `schedule_top.png` | 0 | 12 | 3 | 0.031 | none | `low_text_volume`, `empty_text_on_inked_page` |

- Real `ocrmypdf` CLI run on the clean text page `book/page_24.png` with
  `--nuqta-mode auto` (Warqa stayed selected; the Nuqta model was not loaded):

  ```bash
  PATH="/tmp/opencode/llama-bin/llama-b13394:$PATH" \
  OCRMYPDF_NUQTA_CACHE_DIR="/tmp/opencode/nuqta-cache" \
  /usr/bin/time -f 'WALL=%e USER=%U SYS=%S MAXRSS=%M' \
    .venv/bin/ocrmypdf --ocr-engine nuqta --nuqta-mode auto \
    -l ara --output-type pdf --jobs 1 --quiet \
    /home/dev911/ocr-bench/data/book/page_24.png \
    /tmp/opencode/book24_auto.pdf
  ```

  - Result: `RC=0`, `WALL=15.98 s`, `USER=44.68 s`, `SYS=2.16 s`,
    `MAXRSS=1,062,648 KB`.
  - stderr:
    `nuqta routing summary: pages=1 fast=1 escalated=0 errors=0 reasons=none`
  - PDF `/Creator`:
    `OCRmyPDF 17.15.1 / Nuqta OCR 0.1.0 [backend=llamacpp;
    runtime=llama-mtmd-cli; model=nuqta-ocr-0.8b-Q4_K_M.gguf; quant=Q4_K_M;
    mode=auto; waraqa=0.1.2]; pages=000001_ocr:waraqa`
  - `pdftotext` extracted 24 non-empty lines.

- Real `ocrmypdf` CLI run on the table page `nabta_table/page.png` with
  `--nuqta-mode auto` (Warqa detected the table and escalated the whole page
  to Nuqta):

  ```bash
  PATH="/tmp/opencode/llama-bin/llama-b13394:$PATH" \
  OCRMYPDF_NUQTA_CACHE_DIR="/tmp/opencode/nuqta-cache" \
  /usr/bin/time -f 'WALL=%e USER=%U SYS=%S MAXRSS=%M' \
    .venv/bin/ocrmypdf --ocr-engine nuqta --nuqta-mode auto \
    --nuqta-image-max-tokens 512 --image-dpi 200 \
    -l ara --output-type pdf --jobs 1 --quiet \
    /home/dev911/ocr-bench/data/nabta_table/page.png \
    /tmp/opencode/nabta_table_auto.pdf
  ```

  `--image-dpi 200` was supplied because the source PNG has no DPI metadata;
  `--nuqta-image-max-tokens 512` was passed explicitly only for this CPU run
  (plugin default remains 4096, and no code default was changed).

  - Result: `RC=0`, `WALL=189.95 s`, `USER=639.18 s`, `SYS=10.31 s`,
    `MAXRSS=1,359,096 KB`.
  - stderr:
    `nuqta routing summary: pages=1 fast=0 escalated=1 errors=0 reasons=table_detected:1`
  - PDF `/Creator`:
    `OCRmyPDF 17.15.1 / Nuqta OCR 0.1.0 [backend=llamacpp;
    runtime=llama-mtmd-cli; model=nuqta-ocr-0.8b-Q4_K_M.gguf; quant=Q4_K_M;
    mode=auto; waraqa=0.1.2]; pages=000001_ocr:nuqta(escalated:table_detected)`
  - `pdftotext` extracted 8 non-empty lines covering the table rows.
