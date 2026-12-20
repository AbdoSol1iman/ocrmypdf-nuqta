"""Opt-in, zero-default-impact timing instrumentation.

Nothing here runs unless the environment variable ``NUQTA_PROFILE=1`` is set
before the process imports the plugin.  Timings are written as JSON lines to
``NUQTA_PROFILE_OUT`` when that variable is a file path, otherwise they are
printed to stderr with a ``NUQTA_PROFILE`` prefix.  When profiling is off,
``now()`` returns ``None`` and ``record()`` does nothing; output, defaults and
behaviour are unchanged.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

_ENABLED = os.environ.get('NUQTA_PROFILE') == '1'
_OUTPUT = os.environ.get('NUQTA_PROFILE_OUT')
_LOCK = threading.Lock()
_HOOKS_INSTALLED = False


def enabled() -> bool:
    return _ENABLED


def now() -> float | None:
    """Return a perf_counter timestamp when profiling is enabled."""
    return time.perf_counter() if _ENABLED else None


def _emit(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if _OUTPUT:
        with _LOCK:
            with open(_OUTPUT, 'a', encoding='utf-8') as stream:
                stream.write(line + '\n')
    else:
        print(f'NUQTA_PROFILE {line}', file=sys.stderr, flush=True)


def record(stage: str, started: float | None, **fields: Any) -> None:
    """Record elapsed milliseconds since *started* (no-op when disabled)."""
    if not _ENABLED or started is None:
        return
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload: dict[str, Any] = {
        'stage': stage,
        'elapsed_ms': round(elapsed_ms, 3),
    }
    payload.update(fields)
    _emit(payload)


def _wrap_callable(stage: str, original):
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _emit({'stage': stage, 'elapsed_ms': round(elapsed_ms, 3)})

    wrapper.__name__ = getattr(original, '__name__', stage)
    wrapper.__doc__ = getattr(original, '__doc__', None)
    wrapper._nuqta_profile_wrapped = True  # type: ignore[attr-defined]
    return wrapper


def install_ocrmypdf_hooks() -> None:
    """Wrap OCRmyPDF stages that happen outside the plugin engine call.

    Called from ``check_options`` only when ``NUQTA_PROFILE=1``.  Wrappers call
    the original functions with unchanged arguments and return values.
    """
    global _HOOKS_INSTALLED
    if not _ENABLED or _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    try:
        import pikepdf
        import ocrmypdf._pipelines._common as common
        import ocrmypdf._pipelines.ocr as ocr_pipeline
        from ocrmypdf._graft import OcrGrafter
    except Exception:  # pragma: no cover - hooks are best effort instrumentation
        return

    def patch_module(module, name: str, stage: str) -> None:
        original = getattr(module, name, None)
        if original is None or getattr(original, '_nuqta_profile_wrapped', False):
            return
        setattr(module, name, _wrap_callable(stage, original))

    # Input and page preparation (outside the plugin engine call).
    patch_module(ocr_pipeline, 'triage', 'input_triage')
    patch_module(common, 'rasterize', 'page_rasterisation')
    patch_module(common, 'create_ocr_image', 'ocr_image_prepare')
    patch_module(common, 'create_pdf_page_from_image', 'page_image_to_pdf')
    patch_module(common, 'process_page', 'page_preparation_total')
    patch_module(ocr_pipeline, 'process_page', 'page_preparation_total')

    # PDF rendering, save and copy.
    patch_module(common, 'postprocess', 'pdf_postprocess')
    patch_module(ocr_pipeline, 'postprocess', 'pdf_postprocess')
    patch_module(ocr_pipeline, 'copy_final', 'output_copy')

    for attr, stage in (
        ('_parse_hocr_pages', 'hocr_parsing'),
        ('_render_and_graft_fpdf2_pages', 'hocr_to_pdf_render'),
        ('finalize', 'pdf_finalize'),
    ):
        original = getattr(OcrGrafter, attr, None)
        if original is None or getattr(original, '_nuqta_profile_wrapped', False):
            continue
        setattr(OcrGrafter, attr, _wrap_callable(stage, original))

    original_save = pikepdf.Pdf.save
    if not getattr(original_save, '_nuqta_profile_wrapped', False):
        def save_wrapper(self, *args, **kwargs):
            started = time.perf_counter()
            target = None
            try:
                if args and isinstance(args[0], (str, Path)):
                    target = str(args[0])
                elif isinstance(kwargs.get('file'), (str, Path)):
                    target = str(kwargs['file'])
            except Exception:
                target = None
            try:
                return original_save(self, *args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                payload: dict[str, Any] = {
                    'stage': 'pdf_save',
                    'elapsed_ms': round(elapsed_ms, 3),
                }
                if target:
                    payload['target'] = Path(target).name
                _emit(payload)

        save_wrapper._nuqta_profile_wrapped = True  # type: ignore[attr-defined]
        pikepdf.Pdf.save = save_wrapper
