# Changelog

## 0.2.0 — 2026-12-25

First release that runs out of the box on a plain CPU machine without PyTorch.
(`0.1.0` on PyPI required PyTorch and had no `llama.cpp` backend.)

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
