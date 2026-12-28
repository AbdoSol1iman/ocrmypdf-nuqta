# Changelog

## Unreleased

Changes on this branch after the published `0.1.1` wheel (`7c0cc4d`):

- **CPU-safe `auto` routing:** On CPU-only machines (or with
  `--nuqta-device cpu` / `--nuqta-backend llamacpp`), `auto` mode now stays on
  Warqa instead of escalating to CPU Nuqta (534–920 s/page) unless forced via
  `--nuqta-force-escalation` / `OCRMYPDF_NUQTA_FORCE_ESCALATION=1` or covered
  by `--nuqta-page-budget SECONDS`. Routing decisions are logged per page.
- **Explicit Warqa preflight download:** Added
  `ocrmypdf-nuqta download-model --backend waraqa` (and `--backend all`) and
  made the Warqa OCR path fail fast with `MissingWaraqaModelError` instead of
  downloading weights silently inside an OCR run.
- **Nuqta fallback and number-check models:** Added `--nuqta-fallback-model`
  (re-reads lines that loop, repeat a counting sequence, or return empty on an
  inked crop) and `--nuqta-number-check-model` (re-reads lines containing
  numbers and logs disagreements). Both are off by default, apply to
  `auto`/`accurate` with `transformers` or `vllm`, load lazily so clean pages
  do not pay for them, and log per-page warnings. Passing either flag in
  `--nuqta-mode fast` or on the CPU `llama.cpp` backend logs a warning once and
  ignores it.
- **Opt-in `--nuqta-min-dpi` (default `0`):** Added `--nuqta-min-dpi` to raise
  OCRmyPDF's `--oversample` floor when needed. The default is `0` (leaves the
  choice to OCRmyPDF) because real-document measurements showed raising 200 DPI
  scans to 400 DPI slowed Warqa by 22–26%, left clean/vocalized accuracy
  unchanged, and hurt accuracy on tables and numbers/dates. Try
  `--nuqta-min-dpi 400` when pages escalate to Nuqta.
- **Improved `--nuqta-image-max-tokens` help text:** Clarified that `llama.cpp`
  downscales crops exceeding the cap and that image tokens count against the
  `-c 8192` context window.
- **Fixed escalation-failure routing summary:** When a page escalates to Nuqta
  and loading the backend fails, `nuqta routing summary:` now counts the page
  under `pages`, `escalated`, and `errors`, and records both the escalation
  trigger and `escalation_failed(<ErrorType>)` in `reasons` instead of printing
  `escalated=0 reasons=none`.
- **Upper-bounded `nuqta-ocr` dependency:** Pinned `nuqta-ocr>=0.4.0,<0.5` and
  guarded the lazy `number_check_model` hook against signature changes.

## 0.1.1 — 2026-12-24

`ocrmypdf-nuqta 0.1.1` (tagged `v0.1.1` at commit `7c0cc4d`, matching the
published PyPI wheel `ocrmypdf_nuqta-0.1.1-py3-none-any.whl`) is the first
release that runs out of the box on a plain CPU machine without PyTorch: it
introduces Warqa (`waraqa==0.1.2`, ONNX Runtime on CPU) as the fast whole-page
reader in the default `auto` mode with whole-page Nuqta fallback, adds the CPU
`llama.cpp` backend and `ocrmypdf-nuqta download-model` helper for `nuqta-0.8b`
GGUF weights, caches in-process Warqa ONNX sessions with offline Hugging Face
gating and opt-in `NUQTA_PROFILE=1` instrumentation, removes the `tesseract`
binary requirement when Nuqta is selected, fixes word-level alignment crashes
on dense/long lines, and deduplicates `_MODELS` caching across `auto` and
explicit backends.

- **Fast whole-page reader with automatic routing (`auto` mode):** Added Warqa
  (`waraqa==0.1.2`, ONNX Runtime on CPU, no PyTorch) as the default first pass.
  Unreliable pages (tables, empty inked pages, low text volume, line-count
  shortfalls, or Warqa errors) are escalated in full to Nuqta. Use
  `--nuqta-mode fast` for Warqa only or `--nuqta-mode accurate` for Nuqta only.
- **CPU `llama.cpp` backend (no PyTorch needed):** Added the `llamacpp` backend
  (used automatically when no CUDA GPU is detected) plus
  `ocrmypdf-nuqta download-model` to fetch and verify the `nuqta-0.8b` `Q4_K_M`
  GGUF and `mmproj` files. Works with either a prebuilt `llama-mtmd-cli` binary
  on `PATH` or the `[llamacpp]` extra (`llama-cpp-python`).
- **Performance & profiling:** Added in-process Warqa ONNX session reuse with
  cache-gated `HF_HUB_OFFLINE` defaults and opt-in `NUQTA_PROFILE=1` timing.
- **0.1.1 fixes:** Fixed `ValueError` in word-level alignment on dense/long
  lines, dropped the `tesseract` binary requirement and downsampling when Nuqta
  is selected, and keyed `_MODELS` on the resolved backend.
