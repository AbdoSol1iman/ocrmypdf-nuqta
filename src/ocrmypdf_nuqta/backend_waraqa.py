"""Warqa page backend for :mod:`ocrmypdf_nuqta`.

Warqa (``waraqa==0.1.2``) is an Apache-2.0 ONNX Arabic OCR engine.  Its
library entry point, ``Waraqa.from_hub().read()``, reads a *line* image and is
almost empty when handed a full page.  This backend therefore uses the page
pipeline:

    waraqa page.png --page -o <outdir>

and reads the cleaned text from ``<outdir>/book.txt``.  The page JSON written
to ``<outdir>/pages/*.json`` supplies line boxes, the layout model's table
assets, and the page dimensions needed by hOCR.

The ``--- ص N ---`` separator that Warqa puts between pages is removed before
the text is used.  The backend exposes the same ``read_many`` shape as the
other backends, plus :meth:`WaraqaBackend.read_page` with the diagnostics the
fast/accurate router needs.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ocrmypdf.exceptions import MissingDependencyError

from ._profiling import now as _profile_now, record as _profile_record

log = logging.getLogger(__name__)

Box = tuple[int, int, int, int]

#: Matches the separator Warqa writes into ``book.txt`` between pages.
PAGE_SEPARATOR_RE = re.compile(r'^\s*---\s*(?:ص|صفحة)\s*\d+\s*---\s*$')

_INSTALL_HINT = (
    'Warqa is not installed; install it with '
    '`pip install "waraqa==0.1.2"` (or reinstall ocrmypdf-nuqta)'
)

_WARAQA_HUB_REPO = 'ieasybooks-org/waraqa'
_WARAQA_AUX_HUB_REPO = 'iw4p/ketab-ocr'
_WARAQA_CONFIG_FILE = 'config.json'
_WARAQA_REQUIRED_READER = 'models/v1.onnx'
_WARAQA_REQUIRED_BOOK_MODELS = (
    'book/lines.onnx',
    'book/layout.onnx',
    'book/couplets.onnx',
    'book/english.onnx',
)
_WARAQA_OPTIONAL_BOOK_MODELS = ('book/tables.onnx',)
DOWNLOAD_COMMAND = 'ocrmypdf-nuqta download-model --backend waraqa'
_WARAQA_THREADS = 4
_INPROCESS_MODELS: Any | None = None
_INPROCESS_LOCK = threading.Lock()
_WARAQA_THREADED_CLI = (
    'import sys, onnxruntime as _ort\n'
    '_orig = _ort.InferenceSession\n'
    'def _sess(path, sess_options=None, *args, **kwargs):\n'
    '    so = _ort.SessionOptions() if sess_options is None else sess_options\n'
    f'    so.intra_op_num_threads = so.intra_op_num_threads or {_WARAQA_THREADS}\n'
    '    return _orig(path, so, *args, **kwargs)\n'
    '_ort.InferenceSession = _sess\n'
    'from waraqa.cli import main\n'
    'raise SystemExit(main(sys.argv[1:]))\n'
)


def _hf_cache_dir(env: Mapping[str, str]) -> Path:
    """Resolve the Hugging Face Hub cache directory from *env* without importing it."""
    if value := env.get('HF_HUB_CACHE'):
        return Path(value)
    if value := env.get('HUGGINGFACE_HUB_CACHE'):
        return Path(value)
    if value := env.get('HF_HOME'):
        return Path(value) / 'hub'
    xdg_cache = env.get('XDG_CACHE_HOME')
    base = Path(xdg_cache) if xdg_cache else Path.home() / '.cache'
    return base / 'huggingface' / 'hub'


def _hf_file_cached(cache_dir: Path, repo_id: str, filename: str) -> bool:
    """Return True if *filename* exists under *repo_id*'s local ``refs/main`` snapshot."""
    repo_dir = cache_dir / f"models--{repo_id.replace('/', '--')}"
    ref_file = repo_dir / 'refs' / 'main'
    try:
        revision = ref_file.read_text(encoding='utf-8').strip()
    except OSError:
        return False
    if not revision or '/' in revision or '\\' in revision or revision in ('.', '..'):
        return False
    return (repo_dir / 'snapshots' / revision / filename).is_file()


def missing_model_files(env: Mapping[str, str] | None = None) -> list[str]:
    """Return missing required Warqa ONNX model entries for the local HF cache."""
    target_env = os.environ if env is None else env
    cache_dir = _hf_cache_dir(target_env)
    missing: list[str] = []
    if not _hf_file_cached(cache_dir, _WARAQA_HUB_REPO, _WARAQA_REQUIRED_READER):
        missing.append(f'{_WARAQA_HUB_REPO}:{_WARAQA_REQUIRED_READER}')
    for filename in _WARAQA_REQUIRED_BOOK_MODELS:
        if not (
            _hf_file_cached(cache_dir, _WARAQA_HUB_REPO, filename)
            or _hf_file_cached(cache_dir, _WARAQA_AUX_HUB_REPO, filename)
        ):
            missing.append(f'{_WARAQA_HUB_REPO}:{filename}')
    return missing


def _models_cached(env: Mapping[str, str]) -> bool:
    """Return True when all required Waraqa ONNX files are present in the local HF cache."""
    return not missing_model_files(env)


class MissingWaraqaModelError(MissingDependencyError):
    """Raised when required Warqa ONNX model files are not cached locally."""


def ensure_models(env: Mapping[str, str] | None = None) -> None:
    """Fail fast when required Warqa ONNX weights are missing locally."""
    target_env = os.environ if env is None else env
    missing = missing_model_files(target_env)
    if not missing:
        return
    cache_dir = _hf_cache_dir(target_env)
    listed = '\n  '.join(missing)
    raise MissingWaraqaModelError(
        'Warqa ONNX model files are missing from the Hugging Face cache '
        f'({cache_dir}):\n  {listed}\n'
        'Download them once before running OCR with:\n'
        f'    {DOWNLOAD_COMMAND}'
    )


def download_models(
    cache_dir: Path | None = None,
    *,
    force: bool = False,
    log: Any = None,
) -> list[Path]:
    """Download Warqa ONNX model files into the Hugging Face Hub cache."""
    from huggingface_hub import hf_hub_download

    emit = log or (lambda _message: None)
    kwargs: dict[str, Any] = {'force_download': force}
    if cache_dir is not None:
        kwargs['cache_dir'] = str(Path(cache_dir).expanduser())

    def _fetch(filename: str, *, allow_aux: bool = False, optional: bool = False) -> Path | None:
        try:
            emit(f'{_WARAQA_HUB_REPO}: {filename}')
            return Path(hf_hub_download(_WARAQA_HUB_REPO, filename, **kwargs))
        except Exception as exc:
            if allow_aux:
                try:
                    emit(f'{_WARAQA_AUX_HUB_REPO}: {filename} (fallback)')
                    return Path(hf_hub_download(_WARAQA_AUX_HUB_REPO, filename, **kwargs))
                except Exception:
                    if optional:
                        emit(f'{filename}: optional file unavailable, skipping')
                        return None
                    raise
            if optional:
                emit(f'{filename}: optional file unavailable, skipping ({exc})')
                return None
            raise

    paths: list[Path] = []
    config_path = _fetch(_WARAQA_CONFIG_FILE)
    if config_path is not None:
        paths.append(config_path)
    reader_path = _fetch(_WARAQA_REQUIRED_READER)
    if reader_path is not None:
        paths.append(reader_path)
    for filename in _WARAQA_REQUIRED_BOOK_MODELS:
        downloaded = _fetch(filename, allow_aux=True)
        if downloaded is not None:
            paths.append(downloaded)
    for filename in _WARAQA_OPTIONAL_BOOK_MODELS:
        downloaded = _fetch(filename, allow_aux=True, optional=True)
        if downloaded is not None:
            paths.append(downloaded)
    return paths


class WaraqaError(RuntimeError):
    """Raised when the Warqa page pipeline fails or returns no usable page."""


@dataclass(frozen=True)
class WaraqaLine:
    """One non-empty line from Warqa's page JSON."""

    text: str
    bbox: Box
    role: str = ''
    reader: str = ''
    ocr_engine: str = 'waraqa'


@dataclass(frozen=True)
class WaraqaPage:
    """A whole page read by Warqa.

    ``text`` is the cleaned ``book.txt`` text (the authoritative page text).
    ``lines`` are the non-empty lines from the page JSON, in reading order,
    used for hOCR boxes.  ``table_scores`` are the layout model's scores for
    assets labelled ``table``.
    """

    text: str
    lines: tuple[WaraqaLine, ...]
    table_scores: tuple[float, ...]
    width: int
    height: int
    dpi: int = 300
    elapsed: float = 0.0
    raw_line_count: int = 0

    @property
    def line_count(self) -> int:
        return len(self.lines)


@dataclass
class WaraqaResult:
    """Result object shaped like ``nuqta.Result`` for ``read_many``."""

    pages: list[WaraqaPage]
    mode: str = 'as-written'

    @property
    def text(self) -> str:
        return '\n\n'.join(page.text for page in self.pages)

    def __str__(self) -> str:
        return self.text


def clean_book_text(raw: str) -> str:
    """Remove Warqa page separators and surrounding blank lines.

    ``book.txt`` begins with ``--- ص 1 ---`` for every page.  The separator is
    metadata, not page text, and must never reach the PDF text layer.
    """
    lines = [line for line in str(raw or '').splitlines() if not PAGE_SEPARATOR_RE.match(line)]
    return '\n'.join(lines).strip()


def _clean_inline(value: Any) -> str:
    return ' '.join(str(value or '').split())


def _parse_box(value: Any, width: int, height: int) -> Box | None:
    if value is None:
        return None
    try:
        if len(value) != 4:
            return None
        x0, y0, x1, y1 = (int(round(float(v))) for v in value)
    except (TypeError, ValueError):
        return None
    x0 = max(0, min(width, x0))
    y0 = max(0, min(height, y0))
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _image_size_and_dpi(path: Path) -> tuple[int, int, int]:
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        dpi_pair = image.info.get('dpi')
    try:
        dpi = round(float(dpi_pair[0])) if dpi_pair else 300
    except (TypeError, ValueError, IndexError):
        dpi = 300
    return int(width), int(height), int(dpi)


def _page_json(outdir: Path) -> dict[str, Any]:
    pages_dir = outdir / 'pages'
    candidates = sorted(pages_dir.glob('*.json')) if pages_dir.is_dir() else []
    if not candidates:
        raise WaraqaError(f'Warqa wrote no page JSON under {pages_dir}')
    try:
        payload = json.loads(candidates[0].read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise WaraqaError(f'Could not read Warqa page JSON {candidates[0]}: {exc}') from exc
    if not isinstance(payload, dict):
        raise WaraqaError(f'Warqa page JSON {candidates[0]} is not an object')
    return payload


def _parse_page(
    payload: dict[str, Any],
    *,
    text: str,
    width: int,
    height: int,
    dpi: int,
    elapsed: float,
) -> WaraqaPage:
    raw_lines = payload.get('lines') or []
    if not isinstance(raw_lines, list):
        raw_lines = []

    order = payload.get('order') or []
    if not isinstance(order, list) or not order:
        order = list(range(len(raw_lines)))

    lines: list[WaraqaLine] = []
    seen: set[int] = set()
    for index in order:
        try:
            index = int(index)
        except (TypeError, ValueError):
            continue
        if index in seen or index < 0 or index >= len(raw_lines):
            continue
        seen.add(index)
        item = raw_lines[index]
        if not isinstance(item, dict):
            continue
        line_text = _clean_inline(item.get('text'))
        if not line_text:
            continue
        box = _parse_box(item.get('box'), width, height)
        if box is None:
            continue
        lines.append(
            WaraqaLine(
                text=line_text,
                bbox=box,
                role=str(item.get('role') or ''),
                reader=str(item.get('reader') or ''),
            )
        )

    table_scores: list[float] = []
    for asset in payload.get('assets') or []:
        if not isinstance(asset, dict) or asset.get('label') != 'table':
            continue
        try:
            score = float(asset.get('score') or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        table_scores.append(score)

    return WaraqaPage(
        text=text,
        lines=tuple(lines),
        table_scores=tuple(table_scores),
        width=width,
        height=height,
        dpi=dpi,
        elapsed=elapsed,
        raw_line_count=len(raw_lines),
    )


def _inprocess_available() -> bool:
    """Return True when ``waraqa`` can be imported in the current Python process."""
    if 'waraqa' in sys.modules:
        return sys.modules['waraqa'] is not None
    try:
        return importlib.util.find_spec('waraqa') is not None
    except (ImportError, ValueError):
        return False


def _apply_waraqa_env(env: dict[str, str] | os._Environ[str]) -> None:
    """Apply thread and cache-gated offline defaults to *env*."""
    env.setdefault('OMP_NUM_THREADS', str(_WARAQA_THREADS))
    if _models_cached(env):
        env.setdefault('HF_HUB_OFFLINE', '1')
        env.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')


def _get_inprocess_models() -> Any:
    """Lazily load and cache all Warqa ONNX sessions once per process."""
    global _INPROCESS_MODELS
    with _INPROCESS_LOCK:
        if _INPROCESS_MODELS is not None:
            return _INPROCESS_MODELS
        ensure_models(os.environ)
        _apply_waraqa_env(os.environ)
        started = _profile_now()
        ort = None
        orig_session = None
        try:
            import onnxruntime as ort
            from waraqa.book.convert import load_models_from_paths, resolve_model_paths

            orig_session = ort.InferenceSession

            def _no_arena_session(path, sess_options=None, *args, **kwargs):
                so = ort.SessionOptions() if sess_options is None else sess_options
                so.enable_cpu_mem_arena = False
                return orig_session(path, so, *args, **kwargs)

            ort.InferenceSession = _no_arena_session
            paths = resolve_model_paths()
            models = load_models_from_paths(paths, threads=_WARAQA_THREADS)
        except ImportError as exc:
            raise MissingDependencyError(_INSTALL_HINT) from exc
        except Exception as exc:
            raise WaraqaError(f'Could not load Warqa models in-process: {exc}') from exc
        finally:
            if ort is not None and orig_session is not None:
                ort.InferenceSession = orig_session
            _profile_record('waraqa_model_load', started, threads=_WARAQA_THREADS)
        _INPROCESS_MODELS = models
        return models


def release_inprocess_models() -> None:
    """Release cached in-process Warqa sessions at the end of a run."""
    global _INPROCESS_MODELS
    with _INPROCESS_LOCK:
        _INPROCESS_MODELS = None


def _resolve_command() -> list[str] | None:
    """Return the command that runs the Warqa page CLI, or ``None``."""
    executable = shutil.which('waraqa')
    if executable:
        return [executable]
    sibling = Path(sys.executable).with_name('waraqa')
    if sibling.is_file():
        return [str(sibling)]
    try:
        available = importlib.util.find_spec('waraqa') is not None
    except (ImportError, ValueError):
        available = False
    if available:
        return [sys.executable, '-m', 'waraqa.cli']
    return None


def ensure_available() -> None:
    """Raise a clear install error when Warqa cannot be run."""
    if _resolve_command() is None:
        raise MissingDependencyError(_INSTALL_HINT)


def version() -> str:
    try:
        return importlib.metadata.version('waraqa')
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return 'unknown'


class WaraqaBackend:
    """Run Warqa's page pipeline for one image at a time."""

    name = 'waraqa'

    def __init__(self, *, command: list[str] | None = None) -> None:
        self._command = command

    def _command_line(self) -> list[str]:
        if self._command is not None:
            return list(self._command)
        command = _resolve_command()
        if command is None:
            raise MissingDependencyError(_INSTALL_HINT)
        if _inprocess_available():
            return [sys.executable, '-c', _WARAQA_THREADED_CLI]
        return command

    def _uses_default_command(self) -> bool:
        return (
            self._command is None
            and type(self)._command_line is WaraqaBackend._command_line
        )

    def _use_inprocess(self) -> bool:
        return self._uses_default_command() and _inprocess_available()

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        _apply_waraqa_env(env)
        return env

    def _run_inprocess(self, image_path: Path, outdir: Path) -> None:
        models = _get_inprocess_models()
        started = _profile_now()
        try:
            from waraqa.book.convert import convert

            convert([image_path], outdir, models=models, workers=1)
        except Exception as exc:
            raise WaraqaError(f'Warqa failed for {image_path}: {exc}') from exc
        finally:
            _profile_record(
                'waraqa_inprocess',
                started,
                image=image_path.name,
                threads=_WARAQA_THREADS,
            )

    def _run(self, image_path: Path, outdir: Path) -> None:
        command = self._command_line() + [str(image_path), '--page', '-o', str(outdir)]
        log.debug('Warqa page command: %s', ' '.join(command))
        started = _profile_now()
        returncode: int | None = None
        try:
            completed = subprocess.run(
                command,
                env=self._subprocess_env(),
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                check=False,
            )
            returncode = completed.returncode
        except FileNotFoundError as exc:
            raise MissingDependencyError(_INSTALL_HINT) from exc
        except OSError as exc:
            raise WaraqaError(f'Could not start Warqa: {exc}') from exc
        finally:
            _profile_record(
                'waraqa_subprocess',
                started,
                argv=command,
                image=image_path.name,
                returncode=returncode,
            )
        if completed.returncode != 0:
            stderr = (completed.stderr or '').strip()
            tail = stderr[-2000:] if stderr else '(no stderr)'
            raise WaraqaError(
                f'Warqa exited with status {completed.returncode} for {image_path}: {tail}'
            )
        if completed.stderr.strip():
            log.debug('Warqa stderr: %s', completed.stderr.strip()[-2000:])

    def read_page(self, input_file: str | Path) -> WaraqaPage:
        """Read one page image and return its cleaned text plus layout facts."""
        image_path = Path(input_file)
        if not image_path.is_file():
            raise FileNotFoundError(f'No such page image: {image_path}')

        started = time.perf_counter()
        if self._uses_default_command():
            ensure_models(os.environ)
        with tempfile.TemporaryDirectory(prefix='ocrmypdf-nuqta-waraqa-') as tmp:
            outdir = Path(tmp)
            if self._use_inprocess():
                self._run_inprocess(image_path, outdir)
            else:
                self._run(image_path, outdir)
            parse_started = _profile_now()
            book_path = outdir / 'book.txt'
            if not book_path.is_file():
                raise WaraqaError(f'Warqa wrote no book.txt under {outdir}')
            try:
                raw_text = book_path.read_text(encoding='utf-8-sig')
            except OSError as exc:
                raise WaraqaError(f'Could not read {book_path}: {exc}') from exc
            text = clean_book_text(raw_text)
            payload = _page_json(outdir)
            width = int(payload.get('width') or 0)
            height = int(payload.get('height') or 0)
            if width <= 0 or height <= 0:
                width, height, dpi = _image_size_and_dpi(image_path)
            else:
                dpi = _image_size_and_dpi(image_path)[2]
            page = _parse_page(
                payload,
                text=text,
                width=width,
                height=height,
                dpi=dpi,
                elapsed=time.perf_counter() - started,
            )
            _profile_record(
                'waraqa_parse',
                parse_started,
                image=image_path.name,
                lines=len(page.lines),
                raw_lines=page.raw_line_count,
            )
        return page

    def read_many(
        self,
        srcs: list[Any],
        *,
        mode: str = 'as-written',
        max_new_tokens: int = 8192,
    ) -> list[WaraqaResult]:
        """Read one page per source, shaped like the other backends' results.

        ``mode`` and ``max_new_tokens`` are accepted for interface parity;
        Warqa's page pipeline has no per-line token budget.
        """
        del max_new_tokens
        return [
            WaraqaResult(pages=[self.read_page(src)], mode=mode)
            for src in srcs
        ]
