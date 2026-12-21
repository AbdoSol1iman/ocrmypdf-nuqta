# Performance — ocrmypdf-nuqta fast path

Machine: AMD Ryzen 5 2400G (**4 physical cores / 8 logical CPUs**), 16 GB RAM, Python 3.14.3, `ocrmypdf 17.15.1`, `waraqa 0.1.2`, `onnxruntime 1.32.0` (`CPUExecutionProvider`).  
Benchmark PDF: `أمراض القلوب وشفاؤها_42392_Foulabook.com_.pdf`, pages 19–28 (`--ocr-engine nuqta --nuqta-mode auto --force-ocr --tagged-pdf-mode ignore -l ara --output-type pdf --jobs 1 --quiet`).  
*Note:* Background desktop processes were active during runs; load averages are recorded for every run.

## 1. Waraqa reader decoder

Waraqa uses a **greedy CTC decoder** (no attention loop or beam search) in `waraqa/ocr.py` lines 187–200 (`Waraqa._decode`): argmax per frame over class logits, blank index `0`, collapsing consecutive repeated indices.

## 2. Changes applied to the fast path

All changes are in `src/ocrmypdf_nuqta/backend_waraqa.py` and `src/ocrmypdf_nuqta/__init__.py` (no changes to `waraqa`, routing, or escalation):

1. **Cache-gated offline HF Hub env** (`_models_cached` + `_apply_waraqa_env`): sets `HF_HUB_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1` when all 5 required model files exist locally under `refs/main`. Isolated `resolve_model_paths()` dropped from **1,750.2 ms** (online HF check + warning) to **149.3 ms** (offline, empty stderr).
2. **Thread cap matching 4 physical cores**: sets `OMP_NUM_THREADS=4` and `intra_op_num_threads=4` on all 6 ONNX Runtime sessions (default ORT spawned up to 66 OS threads across 8 logical CPUs). On `bench_ocr.py` (10 separate CLI processes, subprocess path), total wall dropped **122.690 s → 98.937 s (−19.4%)** and user CPU dropped **406.63 s → 218.07 s (−46.4%)**.
3. **In-process cached sessions (subprocess fallback preserved)**: loads the 6 ONNX models once per document via `load_models_from_paths(..., threads=4)` and runs `waraqa.book.convert.convert([image_path], outdir, models=models, workers=1)`. Falls back to the unchanged subprocess path when a custom `command=` is passed, a subclass overrides `_command_line()`, or `waraqa` is unimportable. Byte-for-byte text & hOCR parity verified (`book/page_23.png` and `pdftotext` on the 10-page PDF).
4. **Disabled ORT CPU memory arena (`enable_cpu_mem_arena=False`)**: kept — the interleaved ABBA comparison (`false_0 → true_0 → true_1 → false_1`) shows it cuts **peak RSS by −865.1 MB (−46.7%)** and **steady-state `VmRSS` by −1,071.7 MB (−62.5%)** — bringing a persistent 10-page document *below* the old subprocess path (`0.99 GB` vs `1.14 GB`) — for essentially **zero wall-time cost (+0.48 s / +0.6%, `+25 ms/page` on `p20–p28`)** and slightly lower user CPU (`207.48 s` vs `211.97 s`; sys CPU rises `7.46 s → 14.18 s` due to kernel alloc/free).
5. **End-of-run session release (`release_inprocess_models()`)**: clears `_INPROCESS_MODELS = None` in `finally` at the end of a run (both after the final page in `generate_hocr` and in `creator_tag`). A second `ocrmypdf.ocr()` call in the same process reloads cleanly and succeeds.
   - *Measured glibc caveat:* On standalone `page_24.png` (`arena=False`), `VmRSS` was `72,244 KB` before load, `553,492 KB` after page 24, and `552,492 KB` after `release_inprocess_models()` + `gc.collect()`. Python releases the ORT session objects, though glibc retains freed arena pages inside the process heap without `malloc_trim(0)` (not added here to keep scope minimal).

## 3. Single-invocation 10-page PDF summary (`--pages 19-28`)

### Interleaved ABBA arena comparison (`false_0 → true_0 → true_1 → false_1`, all 6 sessions verified)

| Run | `enable_cpu_mem_arena` | Wall (s) | User CPU (s) | Sys CPU (s) | Model load (ms) | `p20–p28` sum (ms) | Peak RSS (KB) | End `VmRSS` (KB) | Load (before → after) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `false_0` | `False` | 73.30 | 190.11 | 14.49 | 2,963.3 | 48,583 | 988,592 | 643,980 | `5.29 → 8.30` |
| `true_0` | `True` | 73.97 | 206.87 | 7.73 | 2,723.4 | 51,586 | 1,840,056 | 1,703,068 | `8.30 → 8.78` |
| `true_1` | `True` | 80.02 | 217.07 | 7.20 | 2,673.5 | 56,403 | 1,864,832 | 1,727,664 | `8.78 → 10.53` |
| `false_1` | `False` | 81.65 | 224.84 | 13.87 | 1,469.6 | 59,850 | 986,048 | 643,416 | `10.53 → 11.50` |
| **Mean (`False`, shipped)** | **`False`** | **77.48** | **207.48** | **14.18** | **2,216.5** | **54,216** | **987,320** | **643,698** | — |
| **Mean (`True`)** | **`True`** | **77.00** | **211.97** | **7.46** | **2,698.5** | **53,995** | **1,852,444** | **1,715,366** | — |
| **Δ (`False − True`)** | — | **+0.48 (+0.6%)** | **−4.49 (−2.1%)** | **+6.72** | **−482.0** | **+221 (+0.4%)** | **−865,124 (−46.7%)** | **−1,071,668 (−62.5%)** | — |

### Earlier single runs (for reference)

| Configuration | Wall (s) | Mean / page (s) | User CPU (s) | Sys CPU (s) | Peak RSS (KB) | End `VmRSS` (KB) | Load (before → after) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Subprocess (4 threads, `HF_HUB_OFFLINE=1`) | 86.75 | 8.68 | 213.75 | 17.53 | 1,141,996 | — | `7.48 → 11.04` |
| In-process, `arena=True` (earlier lower-load run) | 59.90 | 5.99 | 178.84 | 5.86 | 1,850,012 | — | `7.84 → 9.03` |
| In-process, `arena=True` (prior non-interleaved run) | 79.47 | 7.95 | 220.46 | 11.91 | 1,799,788 | 1,719,508 | `4.82 → 9.62` |
| In-process, `arena=False` (prior non-interleaved run) | 87.39 | 8.74 | 229.91 | 13.93 | 971,400 | 634,712 | `9.62 → 11.00` |

*Conclusion:* The earlier `+7.92 s (+10.0%)` wall-time gap was non-interleaved load confounding. Under ABBA interleaving, `enable_cpu_mem_arena=False` is kept.

## 4. Per-page stage breakdown (single invocation, pages 19–28)

### Shipped: in-process, `enable_cpu_mem_arena=False` (`intra_op_num_threads=4`)

| Page | `layout.detect` (ms) | `lines.detect` (ms) | `reader.recognize` (ms) | Other / `build_outputs` (ms) | Total (ms) | `VmRSS` (KB) | `VmHWM` (KB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 | 1,467.0 | 308.2 | 5,355.1 | 5,731.9 | **12,862.3** | 615,468 | 937,116 |
| 20 | 1,935.2 | 412.7 | 5,647.6 | 369.7 | **8,365.3** | 615,812 | 937,116 |
| 21 | 1,920.7 | 383.0 | 5,523.7 | 281.5 | **8,109.0** | 601,384 | 937,116 |
| 22 | 1,757.6 | 372.5 | 4,896.8 | 307.0 | **7,333.9** | 629,256 | 965,748 |
| 23 | 2,006.8 | 333.0 | 1,084.5 | 224.5 | **3,648.8** | 646,816 | 965,748 |
| 24 | 1,580.0 | 350.0 | 4,573.7 | 368.2 | **6,871.9** | 630,636 | 967,428 |
| 25 | 1,824.1 | 347.6 | 4,551.4 | 312.8 | **7,035.9** | 631,664 | 970,064 |
| 26 | 1,943.6 | 399.2 | 4,675.9 | 308.4 | **7,327.1** | 632,816 | 970,064 |
| 27 | 1,474.1 | 280.9 | 4,193.3 | 261.4 | **6,209.7** | 633,624 | 970,212 |
| 28 | 1,476.9 | 296.0 | 3,700.5 | 253.8 | **5,727.3** | 634,712 | 971,400 |
| **Total (10 pp)** | **17,386.0** | **3,483.1** | **44,202.5** | **8,419.2** | **73,491.2** | — | — |
| **Mean / page** | **1,738.6** | **348.3** | **4,420.2** | **841.9** | **7,349.1** | — | — |
| **Share of total** | **23.7%** | **4.7%** | **60.1%** | **11.5%** | **100.0%** | — | — |

### Comparison: in-process, `enable_cpu_mem_arena=True` (`intra_op_num_threads=4`)

| Page | `layout.detect` (ms) | `lines.detect` (ms) | `reader.recognize` (ms) | Other / `build_outputs` (ms) | Total (ms) | `VmRSS` (KB) | `VmHWM` (KB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 | 1,558.1 | 379.0 | 4,399.5 | 1,588.5 | **7,925.0** | 1,175,452 | 1,175,452 |
| 20 | 1,293.8 | 348.3 | 4,694.8 | 311.1 | **6,648.1** | 1,344,272 | 1,344,272 |
| 21 | 1,418.6 | 297.0 | 4,191.5 | 270.2 | **6,177.3** | 1,328,660 | 1,434,176 |
| 22 | 1,615.5 | 362.0 | 4,785.6 | 336.9 | **7,100.0** | 1,695,604 | 1,695,604 |
| 23 | 1,777.9 | 383.4 | 906.0 | 196.6 | **3,263.9** | 1,689,468 | 1,788,424 |
| 24 | 1,309.3 | 346.4 | 4,260.5 | 391.2 | **6,307.3** | 1,713,816 | 1,788,424 |
| 25 | 1,388.3 | 294.5 | 4,055.3 | 267.3 | **6,005.3** | 1,716,388 | 1,789,920 |
| 26 | 1,778.0 | 334.7 | 4,468.9 | 258.6 | **6,840.2** | 1,717,468 | 1,792,664 |
| 27 | 1,541.1 | 321.0 | 4,599.8 | 267.2 | **6,729.2** | 1,718,264 | 1,793,416 |
| 28 | 2,108.6 | 333.2 | 4,598.9 | 301.7 | **7,342.3** | 1,719,508 | 1,794,768 |
| **Total (10 pp)** | **15,789.2** | **3,399.5** | **40,960.8** | **4,189.3** | **64,338.6** | — | — |
| **Mean / page** | **1,578.9** | **339.9** | **4,096.1** | **418.9** | **6,433.9** | — | — |
| **Share of total** | **24.5%** | **5.3%** | **63.7%** | **6.5%** | **100.0%** | — | — |

*Takeaway:* Inside the shipped in-process fast path (`arena=False`), **`reader.recognize` dominates (60.2% of total Warqa page time, 4,420.3 ms/page)**, followed by **`layout.detect` (23.7%, 1,738.6 ms/page)** and **`lines.detect` (4.7%, 348.3 ms/page)** (with `other` inflated by `p19`'s `5,731.9 ms` spike; pages 20–28 average `298.6 ms/page`). On the paired `arena=True` run, shares are `reader` 63.7%, `layout` 24.5%, `lines` 5.3%. Note page 23 is sparse (6 lines), where `reader.recognize` drops to `1,084.5 ms` while `layout.detect` remains `2,006.8 ms`.

## 5. Tests

- Added `test_inprocess_disables_arena_and_releases_between_runs` in `tests/test_waraqa.py` (verifies `enable_cpu_mem_arena is False` and `intra_op_num_threads == 4` on all 6 sessions, verifies `_INPROCESS_MODELS is None` after run 1, and verifies a second `ocrmypdf.ocr()` call in the same process succeeds and releases again).
- Full suite: `.venv/bin/pytest -q` → **`130 passed, 1 xfailed in 22.99s`**.
