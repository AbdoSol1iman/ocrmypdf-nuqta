"""OCRmyPDF plugin: Nuqta Arabic OCR with faithful tashkeel and word-level hOCR.

OCRmyPDF 17.x hands the engine one PNG per page and expects hOCR whose boxes
are in pixels of that image.  Nuqta segments the page into lines, reads each
line, and writes the boxes back in the original image frame; :mod:`.words`
splits each line box into proportional ``ocrx_word`` elements with RTL/mixed
direction handling and emits the hOCR shape OCRmyPDF's parser and fpdf2
renderer require.

Install the package and OCRmyPDF keeps Tesseract as the default engine unless
the user selects Nuqta via ``--ocr-engine nuqta``, ``--nuqta``, or any
``--nuqta-*`` option.  The model is loaded once per process, lazily, behind a
lock.  Because one model per worker is not affordable, the plugin forces
``--jobs 1`` (one process, one model) when Nuqta is selected.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import inspect
import logging
import os
import sys
import threading
import time
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import Literal

from ocrmypdf import hookimpl
from ocrmypdf.exceptions import ExitCode, ExitCodeException, MissingDependencyError
from ocrmypdf.pluginspec import OcrEngine, OrientationConfidence
from pydantic import BaseModel, Field, field_validator

from . import backend_llamacpp, backend_waraqa, routing
from ._profiling import (
    install_ocrmypdf_hooks as _install_profile_hooks,
    now as _profile_now,
    record as _profile_record,
)
from .words import build_hocr, set_ocr_system

log = logging.getLogger(__name__)

__version__ = '0.1.1'
DEFAULT_MODEL = 'nuqta-0.8b'
DEFAULT_MIN_DPI = 0

MODEL_ALIASES: dict[str, str] = {
    '0.8b': 'nuqta-0.8b',
    'nuqta-0.8b': 'nuqta-0.8b',
    '4b': 'nuqta-4b',
    'nuqta-4b': 'nuqta-4b',
}

_MODELS: dict[tuple, object] = {}
_MODEL_LOCK = threading.Lock()
_WARAQA_BACKENDS: dict[tuple, object] = {}
_WARAQA_LOCK = threading.Lock()
_PAGE_ENGINES: dict[str, str] = {}
_RUN_STATS = routing.RunStats()
_EMPTY_PAGES: int = 0
_EMPTY_INKED: int = 0
_EMPTY_BLANK: int = 0
_EMPTY_ENGINES: Counter[str] = Counter()
_EMPTY_REPORTED: bool = False
_EXPECTED_PAGES: int | None = None
_CPU_WARNED = False
_SAFETY_NETS_WARNED: set[str] = set()


class EmptyPageError(ExitCodeException, RuntimeError):
    """Raised instead of silently emitting a document with no extracted text."""

    exit_code = ExitCode.other_error


class NuqtaOptions(BaseModel):
    """Options exposed as ``--nuqta`` / ``--nuqta-*`` on the OCRmyPDF command line."""

    enabled: bool = Field(
        default=False,
        description='Select Nuqta OCR instead of the default Tesseract engine',
    )
    model: str = Field(
        default=DEFAULT_MODEL,
        description='Nuqta model name (0.8B / 4B / nuqta-0.8b / nuqta-4b), hub id or local path',
    )
    backend: Literal['auto', 'llamacpp', 'transformers', 'vllm'] = Field(
        default='auto',
        description='Inference backend; auto picks llama.cpp on CPU and transformers on CUDA',
    )
    device: Literal['auto', 'cpu', 'cuda'] = Field(default='auto')
    dtype: Literal['auto', 'bfloat16', 'float16', 'float32'] = Field(default='auto')
    llamacpp_model: str | None = Field(
        default=None,
        description='Explicit GGUF model path for the llama.cpp backend',
    )
    llamacpp_mmproj: str | None = Field(
        default=None,
        description='Explicit mmproj path for the llama.cpp backend',
    )
    image_max_tokens: int = Field(default=4096, ge=64, le=32768)
    threads: int | None = Field(default=None, ge=1, le=256)
    max_new_tokens: int = Field(default=1024, ge=64, le=8192)
    min_dpi: int = Field(
        default=DEFAULT_MIN_DPI,
        ge=0,
        le=5000,
        description=(
            'Minimum raster DPI floor applied via OCRmyPDF --oversample; '
            'explicit --oversample wins, and 0 leaves the choice to OCRmyPDF'
        ),
    )
    fallback_model: str | None = Field(
        default=None,
        description=(
            'Optional Nuqta model to re-read lines whose first reading loops, '
            'repeats a counting sequence, or comes back empty on an inked crop '
            '(transformers/vLLM only; loaded lazily)'
        ),
    )
    number_check_model: str | None = Field(
        default=None,
        description=(
            'Optional Nuqta model to re-read lines containing numbers and log '
            'disagreements (transformers/vLLM only; loaded lazily)'
        ),
    )
    text_layer: Literal['as-written', 'bare'] | None = Field(default=None)
    line_hocr: bool = Field(default=False)
    mode: Literal['auto', 'fast', 'accurate'] = Field(
        default='auto',
        description=(
            'auto: Warqa first and whole-page Nuqta escalation when a routing '
            'rule fires and CUDA is available (or forced / within --nuqta-page-budget); '
            'fast: Warqa only; accurate: Nuqta only'
        ),
    )
    force_escalation: bool = Field(
        default=False,
        description=(
            'Allow auto mode to escalate pages to Nuqta even without a CUDA GPU '
            f'(also enabled via {routing.FORCE_ESCALATION_ENV}=1)'
        ),
    )
    page_budget_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            'Optional per-page time budget in seconds; on CPU-only runs, auto '
            f'mode escalates only when this budget is >= {routing.CPU_NUQTA_ESTIMATE_SECONDS:g} s'
        ),
    )

    @field_validator('model')
    @classmethod
    def _normalize_model(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError('model must not be empty')
        return MODEL_ALIASES.get(stripped.lower(), stripped)

    @field_validator('fallback_model', 'number_check_model')
    @classmethod
    def _normalize_optional_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError('model must not be empty')
        return MODEL_ALIASES.get(stripped.lower(), stripped)

    @field_validator('mode', mode='before')
    @classmethod
    def _normalize_mode(cls, value):
        # OCRmyPDF's global OcrOptions has a ``mode`` field (ProcessingMode)
        # that its plugin namespace builder can pass when no --nuqta-mode was
        # given (e.g. the Python API path).  Keep Nuqta's own mode default in
        # that case while still rejecting genuinely invalid explicit values.
        if type(value).__name__ == 'ProcessingMode':
            return 'auto'
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ('auto', 'fast', 'accurate'):
                return normalized
            if normalized in (
                'default',
                'force',
                'force-ocr-no-links',
                'skip',
                'redo',
                'strip',
            ):
                return 'auto'
        return value


_NUQTA_VALUE_ATTRS = (
    'nuqta_model',
    'nuqta_backend',
    'nuqta_device',
    'nuqta_dtype',
    'nuqta_llamacpp_model',
    'nuqta_llamacpp_mmproj',
    'nuqta_image_max_tokens',
    'nuqta_threads',
    'nuqta_max_new_tokens',
    'nuqta_min_dpi',
    'nuqta_fallback_model',
    'nuqta_number_check_model',
    'nuqta_text_layer',
    'nuqta_mode',
    'nuqta_page_budget_seconds',
)
_NUQTA_BOOL_ATTRS = ('nuqta_enabled', 'nuqta_line_hocr', 'nuqta_force_escalation')


def _is_nuqta_selected(options) -> bool:
    """Return True only when the user opted into Nuqta (keep Tesseract default)."""
    if options is None:
        return False
    ocr_engine = getattr(options, 'ocr_engine', 'auto')
    if ocr_engine == 'nuqta':
        return True
    if ocr_engine not in (None, 'auto'):
        return False
    extra = getattr(options, 'extra_attrs', None)
    if isinstance(extra, dict):
        if any(extra.get(attr) for attr in _NUQTA_BOOL_ATTRS):
            return True
        if any(extra.get(attr) is not None for attr in _NUQTA_VALUE_ATTRS):
            return True
    if any(getattr(options, attr, False) for attr in _NUQTA_BOOL_ATTRS):
        return True
    namespace = getattr(options, 'nuqta', None)
    return bool(namespace is not None and getattr(namespace, 'enabled', False))


def _ns(options) -> NuqtaOptions:
    """Return the plugin options namespace, with defaults for plain namespaces."""
    namespace = getattr(options, 'nuqta', None)
    return namespace if namespace is not None else NuqtaOptions()


@hookimpl
def register_options() -> dict[str, type[BaseModel]]:
    return {'nuqta': NuqtaOptions}


@hookimpl
def add_options(parser: ArgumentParser) -> None:
    for action in getattr(parser, '_actions', ()):
        if (
            getattr(action, 'dest', None) == 'ocr_engine'
            and isinstance(getattr(action, 'choices', None), list)
            and 'nuqta' not in action.choices
        ):
            action.choices.append('nuqta')
            if action.help:
                action.help += " 'nuqta' uses Nuqta Arabic OCR."

    group = parser.add_argument_group('Nuqta OCR', 'Arabic OCR engine with faithful tashkeel')
    group.add_argument(
        '--nuqta',
        dest='nuqta_enabled',
        action='store_true',
        default=None,
        help='Use Nuqta Arabic OCR instead of the default Tesseract engine (or pass --ocr-engine nuqta)',
    )
    group.add_argument(
        '--nuqta-model',
        dest='nuqta_model',
        default=None,
        help=(
            'Nuqta model choice (0.8B, 4B, nuqta-0.8b, nuqta-4b), '
            f'Hugging Face hub id or local path (default: {DEFAULT_MODEL})'
        ),
    )
    group.add_argument(
        '--nuqta-backend',
        dest='nuqta_backend',
        default=None,
        choices=['auto', 'llamacpp', 'transformers', 'vllm'],
        help=(
            'Nuqta inference backend; auto picks llama.cpp unless a CUDA GPU '
            'is detected (default: auto)'
        ),
    )
    group.add_argument(
        '--nuqta-device',
        dest='nuqta_device',
        default=None,
        choices=['auto', 'cpu', 'cuda'],
        help='Inference device for transformers/vLLM: auto, cpu or cuda (default: auto)',
    )
    group.add_argument(
        '--nuqta-dtype',
        dest='nuqta_dtype',
        default=None,
        choices=['auto', 'bfloat16', 'float16', 'float32'],
        help='Model weight dtype; auto picks what the device supports (default: auto)',
    )
    group.add_argument(
        '--nuqta-llamacpp-model',
        dest='nuqta_llamacpp_model',
        default=None,
        help='Explicit GGUF model path for the llama.cpp backend',
    )
    group.add_argument(
        '--nuqta-llamacpp-mmproj',
        dest='nuqta_llamacpp_mmproj',
        default=None,
        help='Explicit mmproj path for the llama.cpp backend',
    )
    group.add_argument(
        '--nuqta-image-max-tokens',
        dest='nuqta_image_max_tokens',
        type=int,
        default=None,
        help=(
            'maximum image tokens per line crop for llama.cpp; llama.cpp downscales '
            'a crop that needs more tokens than this cap, and it counts against the '
            f'-c {backend_llamacpp.DEFAULT_N_CTX} context '
            f'(default: {backend_llamacpp.DEFAULT_IMAGE_MAX_TOKENS})'
        ),
    )
    group.add_argument(
        '--nuqta-threads',
        dest='nuqta_threads',
        type=int,
        default=None,
        help='CPU threads for llama.cpp (default: physical core count)',
    )
    group.add_argument(
        '--nuqta-max-new-tokens',
        dest='nuqta_max_new_tokens',
        type=int,
        default=None,
        help='token budget per line (default: 1024)',
    )
    group.add_argument(
        '--nuqta-min-dpi',
        dest='nuqta_min_dpi',
        type=int,
        default=None,
        metavar='DPI',
        help=(
            'minimum raster DPI floor applied via OCRmyPDF --oversample; '
            'opt-in (default: 0 leaves the choice to OCRmyPDF). Try 400 when '
            'pages escalate to Nuqta; explicit non-zero --oversample wins'
        ),
    )
    group.add_argument(
        '--nuqta-fallback-model',
        dest='nuqta_fallback_model',
        default=None,
        help=(
            'optional Nuqta model (0.8B, 4B, nuqta-0.8b, nuqta-4b, hub id or local path) '
            'to re-read lines that loop, count, or come back empty on an inked crop '
            '(auto/accurate with transformers/vLLM only; loaded lazily)'
        ),
    )
    group.add_argument(
        '--nuqta-number-check-model',
        dest='nuqta_number_check_model',
        default=None,
        help=(
            'optional Nuqta model (0.8B, 4B, nuqta-0.8b, nuqta-4b, hub id or local path) '
            'to re-read lines containing numbers and log disagreements '
            '(auto/accurate with transformers/vLLM only; loaded lazily)'
        ),
    )
    group.add_argument(
        '--nuqta-text-layer',
        dest='nuqta_text_layer',
        default=None,
        choices=['as-written', 'bare'],
        help='script written into the invisible text layer (default: as-written)',
    )
    group.add_argument(
        '--nuqta-line-hocr',
        dest='nuqta_line_hocr',
        action='store_true',
        default=None,
        help='emit one ocrx_word per line instead of word-level boxes',
    )
    group.add_argument(
        '--nuqta-mode',
        dest='nuqta_mode',
        default=None,
        choices=['auto', 'fast', 'accurate'],
        help=(
            'auto: Warqa first, whole-page Nuqta escalation when a routing rule '
            'fires and CUDA is available (default; stays on Warqa on CPU unless '
            'forced or budgeted); fast: Warqa only; accurate: Nuqta only'
        ),
    )
    group.add_argument(
        '--nuqta-force-escalation',
        dest='nuqta_force_escalation',
        action='store_true',
        default=None,
        help=(
            'allow auto mode to escalate pages to Nuqta even on CPU without CUDA '
            f'(env: {routing.FORCE_ESCALATION_ENV}=1)'
        ),
    )
    group.add_argument(
        '--nuqta-page-budget',
        dest='nuqta_page_budget_seconds',
        type=float,
        default=None,
        metavar='SECONDS',
        help=(
            'per-page time budget in seconds for auto mode; on CPU, escalation '
            f'is allowed only when SECONDS >= {routing.CPU_NUQTA_ESTIMATE_SECONDS:g}'
        ),
    )


def _module_available(name: str) -> bool:
    """Return True when ``name`` can be imported without importing it.

    ``sys.modules[name] = None`` (used by tests and Python's import system to
    block a module) is treated as unavailable, matching ``import name``.
    """
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _cuda_available() -> bool:
    """Return True when PyTorch is importable and reports a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    except (AttributeError, RuntimeError):
        return False


def resolve_backend_name(options) -> str:
    """Resolve ``auto`` to ``llamacpp`` on CPU or ``transformers`` on CUDA.

    Explicit backends are returned unchanged.  ``auto`` never silently falls
    back to a different runtime: the choice (and why it was made) is logged.
    """
    ns = options if isinstance(options, NuqtaOptions) else _ns(options)
    backend = ns.backend
    if backend != 'auto':
        return backend
    if ns.device == 'cuda':
        log.info('Nuqta backend auto: --nuqta-device cuda; using transformers')
        return 'transformers'
    if ns.device == 'cpu':
        log.info('Nuqta backend auto: --nuqta-device cpu; using llama.cpp')
        return 'llamacpp'
    if _cuda_available():
        log.info('Nuqta backend auto: CUDA GPU detected; using transformers')
        return 'transformers'
    log.info('Nuqta backend auto: no CUDA GPU detected; using llama.cpp on CPU')
    return 'llamacpp'


@hookimpl
def check_options(options) -> None:
    """Validate Nuqta options and keep one worker so only one model loads."""
    if not _is_nuqta_selected(options):
        return  # Tesseract or none stays active; do not alter jobs or require CUDA/vLLM

    _install_profile_hooks()
    if getattr(options, 'ocr_engine', 'auto') in (None, 'auto'):
        options.ocr_engine = 'nuqta'
    ns = _ns(options)
    mode = ns.mode
    _reset_run_state()

    if ns.min_dpi > 0 and not getattr(options, 'oversample', 0):
        log.info(
            'Nuqta: setting OCRmyPDF --oversample floor to %d DPI '
            '(pass --oversample to override or --nuqta-min-dpi 0 to disable)',
            ns.min_dpi,
        )
        options.oversample = ns.min_dpi

    if mode in ('auto', 'fast'):
        backend_waraqa.ensure_available()

    if mode == 'fast':
        _warn_unsupported_safety_nets(ns, reason='with --nuqta-mode fast (Warqa only)')

    # fast never loads Nuqta, so its device/backend options and model files are
    # irrelevant.  auto (which may escalate) and accurate validate them.
    if mode in ('auto', 'accurate'):
        if ns.device == 'cuda':
            if not _module_available('torch'):
                raise MissingDependencyError(
                    '--nuqta-device cuda requested, but PyTorch is not installed; '
                    'install the [torch] extra with `pip install "ocrmypdf-nuqta[torch]"`'
                )
            import torch

            if not torch.cuda.is_available():
                raise MissingDependencyError(
                    '--nuqta-device cuda requested, but CUDA is not available on this machine; '
                    'omit --nuqta-device or pass --nuqta-device cpu'
                )

        backend = ns.backend
        resolved = resolve_backend_name(ns)
        if backend == 'vllm':
            if not _module_available('vllm'):
                raise MissingDependencyError(
                    '--nuqta-backend vllm requested, but vllm is not installed; '
                    'install the [vllm] extra with `pip install "ocrmypdf-nuqta[vllm]"`'
                )
        elif backend == 'transformers':
            if not _module_available('torch'):
                raise MissingDependencyError(
                    '--nuqta-backend transformers needs PyTorch, which is not installed; '
                    'install the [torch] extra with `pip install "ocrmypdf-nuqta[torch]"`'
                )
        elif backend == 'llamacpp':
            # Validate the explicit llama.cpp request now (runtime + model files).
            resolved_paths = backend_llamacpp.resolve_paths(
                model=ns.model,
                llamacpp_model=ns.llamacpp_model,
                llamacpp_mmproj=ns.llamacpp_mmproj,
            )
            backend_llamacpp.ensure_models(resolved_paths)
            backend_llamacpp.ensure_runtime()
        elif resolved == 'transformers' and not _module_available('torch'):
            raise MissingDependencyError(
                '--nuqta-backend auto chose transformers, but PyTorch is not installed; '
                'install the [torch] extra with `pip install "ocrmypdf-nuqta[torch]"`'
            )
        if resolved == 'llamacpp':
            _warn_unsupported_safety_nets(ns, reason='by the CPU llama.cpp backend')
        # Auto on CPU resolves to llama.cpp: runtime/model validation is deferred
        # to `_load_ocr` so configuration parsing does not require the model files.

    jobs = getattr(options, 'jobs', None)
    if jobs != 1:
        log.warning(
            'Nuqta loads one model and is not thread-safe; using --jobs 1 instead of %s',
            'auto' if jobs in (None, 0) else jobs,
        )
        options.jobs = 1


def _resolve_device(device: str) -> str:
    if device != 'auto':
        return device
    try:
        import torch
    except ImportError:  # pragma: no cover - the model runtime needs torch anyway
        return 'cpu'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _resolve_dtype(dtype: str, device: str) -> str:
    """Auto dtype: pick what the device supports (T4-safe default)."""
    if dtype != 'auto':
        return dtype
    try:
        import torch
    except ImportError:  # pragma: no cover - the model runtime needs torch anyway
        return 'float32'
    if device == 'cuda' and torch.cuda.is_available():
        try:
            if torch.cuda.is_bf16_supported():
                return 'bfloat16'
        except (AttributeError, RuntimeError):  # pragma: no cover - driver dependent
            pass
        return 'float16'
    return 'float32'


def _warn_unsupported_safety_nets(ns: NuqtaOptions, *, reason: str) -> None:
    """Warn once per reason when fallback/number-check flags cannot run."""
    ignored = [
        flag
        for flag, value in (
            ('--nuqta-fallback-model', ns.fallback_model),
            ('--nuqta-number-check-model', ns.number_check_model),
        )
        if value
    ]
    if not ignored or reason in _SAFETY_NETS_WARNED:
        return
    _SAFETY_NETS_WARNED.add(reason)
    log.warning(
        '%s %s not supported %s and will be ignored; '
        'use --nuqta-mode auto or accurate with --nuqta-backend transformers or vllm to enable them.',
        ' and '.join(ignored),
        'is' if len(ignored) == 1 else 'are',
        reason,
    )


def _defer_number_checker(ocr) -> None:
    """Keep ``number_check_model`` lazy on pages without numbers.

    In ``nuqta-ocr`` 0.4.x, ``OCR._check_numbers`` evaluates
    ``self.number_checker`` before checking whether any page contains numbers.
    """
    orig = getattr(ocr, '_check_numbers', None)
    if orig is None:
        return
    try:
        inspect.signature(orig).bind(None, None, None, None)
    except (TypeError, ValueError) as exc:
        log.warning(
            'Skipping lazy number_check_model guard: unexpected OCR._check_numbers '
            'signature (%s); leaving upstream implementation unchanged.',
            exc,
        )
        return

    def _lazy_check_numbers(images, pages, prompt, max_new_tokens):
        from nuqta.text import numbers

        if not any(numbers(page.text) and not page.failed for page in pages):
            return None
        return orig(images, pages, prompt, max_new_tokens)

    ocr._check_numbers = _lazy_check_numbers


def _load_ocr(options):
    """Import Nuqta and load the model.  Kept separate so tests can fake it."""
    ns = _ns(options)
    backend = resolve_backend_name(ns)

    if backend == 'llamacpp':
        _warn_unsupported_safety_nets(ns, reason='by the CPU llama.cpp backend')
        return backend_llamacpp.create_backend(
            model=ns.model,
            llamacpp_model=ns.llamacpp_model,
            llamacpp_mmproj=ns.llamacpp_mmproj,
            threads=ns.threads,
            image_max_tokens=ns.image_max_tokens,
        )

    device = _resolve_device(ns.device)
    dtype = _resolve_dtype(ns.dtype, device)
    kwargs: dict = {'dtype': dtype}
    if backend != 'vllm':
        kwargs['device_map'] = 'cuda:0' if device == 'cuda' else 'cpu'
    if ns.fallback_model:
        kwargs['fallback_model'] = ns.fallback_model
    if ns.number_check_model:
        kwargs['number_check_model'] = ns.number_check_model
    if device == 'cpu':
        global _CPU_WARNED
        if not _CPU_WARNED:
            log.warning(
                'Nuqta is running on CPU. A line takes tens of seconds there, so a page '
                'takes many minutes; use --nuqta-device cuda on a machine with an NVIDIA GPU.'
            )
            _CPU_WARNED = True

    try:
        from nuqta import OCR

        ocr = OCR(ns.model, backend=backend, **kwargs)
    except ImportError as exc:
        extra = 'torch' if backend == 'transformers' else 'vllm'
        raise MissingDependencyError(
            f'Nuqta backend {backend} is missing a dependency; install the '
            f'[{extra}] extra with `pip install "ocrmypdf-nuqta[{extra}]"`'
        ) from exc
    if ns.number_check_model:
        _defer_number_checker(ocr)
    return ocr


def _get_model(options):
    ns = _ns(options)
    device = _resolve_device(ns.device)
    backend = resolve_backend_name(ns)
    dtype = _resolve_dtype(ns.dtype, device)
    key = (
        ns.model,
        backend,
        device,
        dtype,
        ns.llamacpp_model,
        ns.llamacpp_mmproj,
        ns.threads,
        ns.image_max_tokens,
        ns.fallback_model,
        ns.number_check_model,
    )
    with _MODEL_LOCK:
        model = _MODELS.get(key)
        if model is None:
            model = _load_ocr(options)
            _MODELS[key] = model
        return model


def _nuqta_version() -> str:
    try:
        return importlib.metadata.version('nuqta-ocr')
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return 'unknown'


def _metadata_value(value) -> str:
    return str(value).replace('\r', ' ').replace('\n', ' ').replace(';', ',')


def _load_waraqa_backend(options):
    """Construct the Warqa page backend.  Separate so tests can fake it."""
    return backend_waraqa.WaraqaBackend()


def _get_waraqa_backend(options):
    with _WARAQA_LOCK:
        backend = _WARAQA_BACKENDS.get(())
        if backend is None:
            backend = _load_waraqa_backend(options)
            _WARAQA_BACKENDS[()] = backend
        return backend


def _reset_run_state() -> None:
    """Clear per-run routing provenance and summary counters."""
    global _RUN_STATS, _EMPTY_PAGES, _EMPTY_INKED, _EMPTY_BLANK, _EMPTY_REPORTED, _EXPECTED_PAGES
    _RUN_STATS = routing.RunStats()
    _PAGE_ENGINES.clear()
    _EMPTY_PAGES = 0
    _EMPTY_INKED = 0
    _EMPTY_BLANK = 0
    _EMPTY_ENGINES.clear()
    _EMPTY_REPORTED = False
    _EXPECTED_PAGES = None


class _RecordingOCR:
    """Proxy passed to ``nuqta.read_lines`` to retain per-line ``Page`` flags."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.pages: list = []

    def read_many(self, srcs, **kwargs):
        readings = self._inner.read_many(srcs, **kwargs)
        for reading in readings:
            self.pages.extend(getattr(reading, 'pages', None) or ())
        return readings

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _log_nuqta_page_diagnostics(input_file, pages) -> None:
    """Log per-page ``nuqta-ocr`` safety-net flags discarded by ``read_lines``."""
    escalated = sum(1 for page in pages if getattr(page, 'escalated', False))
    failed = sum(1 for page in pages if getattr(page, 'failed', False))
    disagreements = [
        pair
        for page in pages
        for pair in (getattr(page, 'numbers_disagree', None) or ())
    ]
    if not (escalated or failed or disagreements):
        return
    name = Path(input_file).name
    if escalated:
        log.warning(
            'Nuqta page %s: %d line(s) escalated to fallback model',
            name,
            escalated,
        )
    if failed:
        log.warning(
            'Nuqta page %s: %d line(s) failed all readings (looped, counting, or empty)',
            name,
            failed,
        )
    if disagreements:
        pairs = ', '.join(f'{ours!r} vs {theirs!r}' for ours, theirs in disagreements)
        log.warning(
            'Nuqta page %s: number check disagreed on %d item(s): %s',
            name,
            len(disagreements),
            pairs,
        )


def _read_full_nuqta(input_file, options):
    """Read one page with full Nuqta (accurate mode and auto escalation)."""
    from nuqta import read_lines

    ocr = _get_model(options)
    recorder = _RecordingOCR(ocr)
    ns = _ns(options)
    mode = ns.text_layer or 'as-written'
    try:
        result = read_lines(
            recorder,
            [str(input_file)],
            mode=mode,
            max_new_tokens=ns.max_new_tokens,
        )[0]
    except ImportError as exc:
        raise MissingDependencyError(
            'Nuqta line segmentation requires NumPy and OpenCV; '
            'install them with `pip install "ocrmypdf-nuqta[layout]"`'
        ) from exc
    _log_nuqta_page_diagnostics(input_file, recorder.pages)
    return result


def _open_page_image(input_file):
    """Return ``(RGB image, dpi)`` for *input_file*."""
    from PIL import Image

    with Image.open(input_file) as image:
        dpi_pair = image.info.get('dpi')
        dpi = round(float(dpi_pair[0])) if dpi_pair else None
        return image.convert('RGB'), dpi


def _write_hocr_and_text(
    result,
    input_file,
    output_hocr,
    output_text,
    options,
    *,
    use_line_hocr: bool = False,
    default_engine: str = 'nuqta',
    page_engine: str | None = None,
) -> None:
    from nuqta import to_hocr as line_to_hocr
    from nuqta import validate_hocr

    ocr_system = _creator_base(options)
    if page_engine:
        ocr_system += f'; page-engine={page_engine}'
    input_path = Path(input_file)
    dpi = _image_dpi(input_path)
    if use_line_hocr:
        document = line_to_hocr(
            result, lang='ara', dpi=dpi, title=input_path.name
        )
        document = set_ocr_system(document, ocr_system)
    else:
        document = build_hocr(
            result,
            lang='ara',
            dpi=dpi,
            title=input_path.name,
            ocr_system=ocr_system,
            default_engine=default_engine,
        )
    validate_hocr(document)
    Path(output_hocr).write_text(document, encoding='utf-8')
    pages = getattr(result, 'pages', None)
    page_text = pages[0].text if pages else ''
    Path(output_text).write_text((page_text or '') + '\n', encoding='utf-8')


def _image_dpi(input_file) -> int | None:
    from PIL import Image

    with Image.open(input_file) as image:
        dpi_pair = image.info.get('dpi')
    return round(float(dpi_pair[0])) if dpi_pair else None


def _page_has_ink(input_file) -> bool | None:
    image, _ = _open_page_image(input_file)
    coverage = routing.ink_coverage(image)
    if coverage is None:
        return None
    return coverage >= routing.DEFAULT_CONFIG.ink_coverage_threshold


def _ensure_page_text(text: str, input_file, engine: str) -> None:
    """Count pages that yielded zero extracted characters without warning per page."""
    global _EMPTY_PAGES, _EMPTY_INKED, _EMPTY_BLANK
    if ''.join(str(text or '').split()):
        return
    inked = _page_has_ink(input_file)
    _EMPTY_PAGES += 1
    _EMPTY_ENGINES[engine] += 1
    if inked is None or inked:
        _EMPTY_INKED += 1
    else:
        _EMPTY_BLANK += 1


def _empty_page_reason() -> str:
    engines = ', '.join(
        f'{name}={count}' for name, count in sorted(_EMPTY_ENGINES.items())
    )
    prefix = f'engine: {engines}; ' if engines else ''
    if _EMPTY_INKED > 0 and _EMPTY_BLANK > 0:
        return (
            f'{prefix}{_EMPTY_INKED} with ink/image content — likely no Arabic on the page, '
            f'or the engine returned nothing; {_EMPTY_BLANK} blank/no ink'
        )
    if _EMPTY_INKED > 0:
        return f'{prefix}likely no Arabic on the page, or the engine returned nothing'
    return f'{prefix}pages appear blank (no ink detected)'


def _finalize_empty_pages() -> None:
    """Emit one end-of-run summary warning for partial empties, or fail if all are empty."""
    global _EMPTY_REPORTED
    total = _RUN_STATS.pages
    if total == 0 or _EMPTY_PAGES == 0:
        return
    if _EMPTY_PAGES >= total:
        _EMPTY_REPORTED = True
        page_word = 'page' if total == 1 else 'pages'
        raise EmptyPageError(
            f'Nuqta OCR produced no text on all {total} {page_word} '
            f'({_empty_page_reason()}); refusing to write an empty PDF'
        )
    if _EMPTY_REPORTED:
        return
    _EMPTY_REPORTED = True
    log.warning(
        'Nuqta OCR produced no text on %d of %d pages (%s).',
        _EMPTY_PAGES,
        total,
        _empty_page_reason(),
    )


def _record_page(
    input_file,
    engine: str,
    escalations=(),
    *,
    error: bool = False,
) -> None:
    label = Path(input_file).stem or Path(input_file).name
    reasons = [escalation.reason for escalation in escalations]
    detail = engine
    if reasons:
        detail += f'(escalated:{",".join(reasons)})'
    _PAGE_ENGINES[label] = detail
    _RUN_STATS.record(
        engine=engine,
        escalated=bool(reasons),
        escalations=escalations,
        error=error,
    )


def _print_summary() -> None:
    print(_RUN_STATS.format(), file=sys.stderr)


def _read_waraqa_page(input_file, options):
    backend = _get_waraqa_backend(options)
    return backend.read_page(input_file)


def _generate_hocr_fast(input_file, output_hocr, output_text, options) -> None:
    fast_started = _profile_now()
    page = _read_waraqa_page(input_file, options)
    _profile_record(
        'fast_reader', fast_started, page=Path(input_file).name, route='fast'
    )
    _ensure_page_text(page.text, input_file, 'waraqa')
    result = backend_waraqa.WaraqaResult(pages=[page])
    writing_started = _profile_now()
    _write_hocr_and_text(
        result,
        input_file,
        output_hocr,
        output_text,
        options,
        use_line_hocr=False,
        default_engine='waraqa',
        page_engine='waraqa',
    )
    _profile_record(
        'text_layer_writing',
        writing_started,
        page=Path(input_file).name,
        route='fast',
        engine='waraqa',
    )
    _record_page(
        input_file,
        'waraqa',
        error=not bool(str(page.text or '').strip()),
    )
    _print_summary()


def _generate_hocr_accurate(input_file, output_hocr, output_text, options) -> None:
    ns = _ns(options)
    model_started = _profile_now()
    result = _read_full_nuqta(input_file, options)
    _profile_record(
        'model_invocation',
        model_started,
        page=Path(input_file).name,
        route='accurate',
        engine='nuqta',
    )
    pages = getattr(result, 'pages', None) or []
    text = str(getattr(pages[0], 'text', '') if pages else '')
    _ensure_page_text(text, input_file, 'nuqta')
    writing_started = _profile_now()
    _write_hocr_and_text(
        result,
        input_file,
        output_hocr,
        output_text,
        options,
        use_line_hocr=bool(ns.line_hocr),
        default_engine='nuqta',
        page_engine='nuqta',
    )
    _profile_record(
        'text_layer_writing',
        writing_started,
        page=Path(input_file).name,
        route='accurate',
        engine='nuqta',
    )
    _record_page(input_file, 'nuqta', error=not bool(text.strip()))
    _print_summary()


def _escalate_page_to_nuqta(
    input_file,
    output_hocr,
    output_text,
    options,
    escalations,
) -> None:
    reasons = [escalation.reason for escalation in escalations]
    model_started = _profile_now()
    try:
        result = _read_full_nuqta(input_file, options)
    except Exception as exc:
        _profile_record(
            'model_invocation',
            model_started,
            page=Path(input_file).name,
            route='escalated',
            engine='nuqta',
            reasons=reasons,
            error=type(exc).__name__,
        )
        failure_reason = f'escalation_failed({type(exc).__name__})'
        _record_page(
            input_file,
            'nuqta',
            [*escalations, routing.Escalation(failure_reason, str(exc))],
            error=True,
        )
        _print_summary()
        raise
    _profile_record(
        'model_invocation',
        model_started,
        page=Path(input_file).name,
        route='escalated',
        engine='nuqta',
        reasons=reasons,
    )
    pages = getattr(result, 'pages', None) or []
    text = str(getattr(pages[0], 'text', '') if pages else '')
    _ensure_page_text(text, input_file, 'nuqta')
    ns = _ns(options)
    writing_started = _profile_now()
    _write_hocr_and_text(
        result,
        input_file,
        output_hocr,
        output_text,
        options,
        use_line_hocr=bool(ns.line_hocr),
        default_engine='nuqta',
        page_engine='nuqta',
    )
    _profile_record(
        'text_layer_writing',
        writing_started,
        page=Path(input_file).name,
        route='escalated',
        engine='nuqta',
        reasons=reasons,
    )
    _record_page(
        input_file,
        'nuqta',
        escalations,
        error=not bool(text.strip()),
    )
    _print_summary()


def _escalation_policy(options) -> tuple[bool, str]:
    """Return ``(allowed, gate_reason)`` for auto-mode Nuqta escalation."""
    ns = options if isinstance(options, NuqtaOptions) else _ns(options)
    cuda_ok = (
        ns.device != 'cpu'
        and ns.backend != 'llamacpp'
        and _cuda_available()
    )
    forced = bool(ns.force_escalation) or routing.env_force_escalation()
    return routing.should_escalate(
        cuda_available=cuda_ok,
        force_escalation=forced,
        page_budget_seconds=ns.page_budget_seconds,
    )


def _generate_hocr_auto(input_file, output_hocr, output_text, options) -> None:
    page_name = Path(input_file).name
    fast_started = _profile_now()
    try:
        page = _read_waraqa_page(input_file, options)
    except backend_waraqa.MissingWaraqaModelError:
        raise
    except Exception as exc:
        _profile_record(
            'fast_reader',
            fast_started,
            page=page_name,
            route='auto',
            error=type(exc).__name__,
        )
        escalations = [routing.Escalation(routing.REASON_WARAQA_ERROR, str(exc))]
        allowed, gate_reason = _escalation_policy(options)
        if allowed:
            log.warning(
                'auto: page %s -> nuqta (escalated; reasons=%s; gate=%s; error=%s)',
                page_name,
                routing.format_reasons(escalations),
                gate_reason,
                exc,
            )
            _escalate_page_to_nuqta(
                input_file, output_hocr, output_text, options, escalations
            )
            return
        log.warning(
            'auto: page %s -> error (waraqa failed and escalation disabled; reasons=%s; gate=%s; error=%s)',
            page_name,
            routing.format_reasons(escalations),
            gate_reason,
            exc,
        )
        raise
    _profile_record(
        'fast_reader', fast_started, page=page_name, route='auto'
    )

    decision_started = _profile_now()
    image, _ = _open_page_image(input_file)
    _observation, escalations = routing.evaluate_page(page, image)
    allowed, gate_reason = (
        _escalation_policy(options) if escalations else (False, 'no_rule_fired')
    )
    will_escalate = bool(escalations) and allowed
    _profile_record(
        'escalation_decision',
        decision_started,
        page=page_name,
        route='auto',
        warqa_line_count=_observation.warqa_line_count,
        detected_line_count=_observation.detected_line_count,
        warqa_chars=_observation.text_chars,
        ink_coverage=_observation.ink_coverage,
        table_scores=list(_observation.table_scores),
        reasons=[escalation.reason for escalation in escalations],
        escalation_allowed=allowed,
        escalation_gate=gate_reason,
        escalated=will_escalate,
    )
    if will_escalate:
        log.info(
            'auto: page %s -> nuqta (escalated; reasons=%s; gate=%s)',
            page_name,
            routing.format_reasons(escalations),
            gate_reason,
        )
        _escalate_page_to_nuqta(
            input_file, output_hocr, output_text, options, escalations
        )
        return
    if escalations:
        log.info(
            'auto: page %s -> waraqa (escalation skipped; reasons=%s; gate=%s)',
            page_name,
            routing.format_reasons(escalations),
            gate_reason,
        )
    else:
        log.info('auto: page %s -> waraqa (reasons=none)', page_name)

    _ensure_page_text(page.text, input_file, 'waraqa')
    result = backend_waraqa.WaraqaResult(pages=[page])
    writing_started = _profile_now()
    _write_hocr_and_text(
        result,
        input_file,
        output_hocr,
        output_text,
        options,
        use_line_hocr=False,
        default_engine='waraqa',
        page_engine='waraqa',
    )
    _profile_record(
        'text_layer_writing',
        writing_started,
        page=page_name,
        route='auto',
        engine='waraqa',
    )
    _record_page(
        input_file,
        'waraqa',
        error=not bool(str(page.text or '').strip()),
    )
    _print_summary()


def engine_metadata(options) -> str:
    """Return single-line metadata: engines, backend, model and quantisation."""
    ns = _ns(options)
    if ns.mode == 'fast':
        return '; '.join(
            (
                'engine=waraqa',
                f'waraqa={backend_waraqa.version()}',
                'mode=fast',
            )
        )
    backend = resolve_backend_name(ns)
    if backend == 'llamacpp':
        model_name, quant = backend_llamacpp.describe_model(
            ns.model, ns.llamacpp_model
        )
        runtime = backend_llamacpp.detect_runtime() or 'unavailable'
        fields = [
            'backend=llamacpp',
            f'runtime={_metadata_value(runtime)}',
            f'model={_metadata_value(model_name)}',
            f'quant={_metadata_value(quant)}',
        ]
    else:
        device = _resolve_device(ns.device)
        dtype = _resolve_dtype(ns.dtype, device)
        fields = [
            f'backend={backend}',
            f'model={_metadata_value(ns.model)}',
            'quant=none',
            f'dtype={_metadata_value(dtype)}',
        ]
    fields.append(f'mode={ns.mode}')
    if ns.mode == 'auto':
        fields.append(f'waraqa={backend_waraqa.version()}')
    return '; '.join(fields)


def _creator_base(options) -> str:
    return f'Nuqta OCR {__version__} [{engine_metadata(options)}]'


def _pages_metadata() -> str:
    return ','.join(
        f'{label}:{_metadata_value(detail)}'
        for label, detail in sorted(_PAGE_ENGINES.items())
    )


class NuqtaOcrEngine(OcrEngine):
    @staticmethod
    def version() -> str:
        return (
            f'ocrmypdf-nuqta {__version__} '
            f'(nuqta-ocr {_nuqta_version()}, waraqa {backend_waraqa.version()})'
        )

    @staticmethod
    def creator_tag(options) -> str:
        try:
            _finalize_empty_pages()
        finally:
            backend_waraqa.release_inprocess_models()
        tag = _creator_base(options)
        pages = _pages_metadata()
        if pages:
            tag += f'; pages={pages}'
        return tag

    def __str__(self) -> str:
        return f'Nuqta OCR {__version__}'

    @staticmethod
    def languages(options) -> set[str]:
        # Nuqta is trained on Arabic (with Latin/digits occurring inline).  The
        # set is deliberately permissive: OCRmyPDF's default is -l eng, and a
        # hard failure there would make the plugin unusable out of the box.
        return {'ara', 'ar', 'eng'}

    @staticmethod
    def get_orientation(input_file: Path, options) -> OrientationConfidence:
        return OrientationConfidence(angle=0, confidence=0.0)

    @staticmethod
    def get_deskew(input_file: Path, options) -> float:
        return 0.0

    @staticmethod
    def generate_hocr(input_file: Path, output_hocr: Path, output_text: Path, options) -> None:
        ns = _ns(options)
        pages_before = _RUN_STATS.pages
        try:
            if ns.mode == 'fast':
                _generate_hocr_fast(input_file, output_hocr, output_text, options)
            elif ns.mode == 'accurate':
                _generate_hocr_accurate(input_file, output_hocr, output_text, options)
            else:
                _generate_hocr_auto(input_file, output_hocr, output_text, options)
        except Exception:
            if _RUN_STATS.pages == pages_before:
                _RUN_STATS.errors += 1
                _print_summary()
            raise
        if _EXPECTED_PAGES is not None and _RUN_STATS.pages >= _EXPECTED_PAGES:
            try:
                _finalize_empty_pages()
            finally:
                backend_waraqa.release_inprocess_models()

    @staticmethod
    def generate_pdf(input_file: Path, output_pdf: Path, output_text: Path, options) -> None:
        raise NotImplementedError(
            'ocrmypdf-nuqta supports the hOCR path only; use --pdf-renderer fpdf2 (the default)'
        )


@hookimpl
def validate(pdfinfo, options) -> None:
    """Record expected page count so end-of-document empty checks can fire."""
    global _EXPECTED_PAGES
    if not _is_nuqta_selected(options):
        return
    if pdfinfo is None or getattr(options, 'pages', None):
        _EXPECTED_PAGES = None
        return
    _EXPECTED_PAGES = len(pdfinfo)


@hookimpl
def get_ocr_engine(options):
    if not _is_nuqta_selected(options):
        return None
    return NuqtaOcrEngine()
