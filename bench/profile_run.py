#!/usr/bin/env python3
"""Profile ocrmypdf-nuqta on real pages and write markdown + CSV reports.

The script is both the benchmark orchestrator and (with ``--internal-loop``)
the in-process worker used for the warm-process measurements.  It does not
change any OCRmyPDF or plugin defaults.  The only special plugin environment
variable is the opt-in ``NUQTA_PROFILE=1`` gate that turns on the lightweight
``time.perf_counter`` instrumentation in ``ocrmypdf_nuqta._profiling``.

By default it runs, sequentially:

1. Cold vs warm measurements on ``book/page_24.png``.
2. All image pages under ``--data-dir`` in auto mode, capturing routing,
   wall/user/sys/peak RSS, and per-stage profile events for escalated pages.
3. Diacritics and fast-path plausibility checks on those outputs.
4. Image DPI behaviour on the cheapest successful no-DPI page from step 2
   (omitted flag, ``--image-dpi 200``, ``--image-dpi 300``).

It writes ``bench/results/profile-<timestamp>.md`` and a matching
``profile-<timestamp>.csv``.  Run artifacts and an incremental ``state.json``
are kept under ``--work-dir`` so a run can be resumed or the report regenerated
with ``--report-only``.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent
DEFAULT_DATA_DIR = Path('/home/dev911/ocr-bench/data')
DEFAULT_RESULTS_DIR = REPO_ROOT / 'bench' / 'results'
DEFAULT_LLAMA_BIN_DIR = Path('/tmp/opencode/llama-bin/llama-b13394')
DEFAULT_CACHE_DIR = Path('/tmp/opencode/nuqta-cache')
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
TIME_BIN = '/usr/bin/time'
TIME_FMT = (
    'NUQTA_TIME_WALL=%e NUQTA_TIME_USER=%U NUQTA_TIME_SYS=%S '
    'NUQTA_TIME_MAXRSS_KB=%M NUQTA_TIME_EXIT=%x'
)
BASE_CLI_ARGS = [
    '--ocr-engine', 'nuqta',
    '--nuqta-mode', 'auto',
    '-l', 'ara',
    '--output-type', 'pdf',
    '--jobs', '1',
    '--quiet',
]
LEAF_STAGES = [
    'input_triage',
    'page_rasterisation',
    'ocr_image_prepare',
    'fast_reader',
    'escalation_decision',
    'model_invocation',
    'text_layer_writing',
    'hocr_parsing',
    'hocr_to_pdf_render',
    'pdf_save',
    'output_copy',
]
REQUIRED_ESCALATED_STAGES = [
    'page_rasterisation',
    'fast_reader',
    'escalation_decision',
    'model_invocation',
    'text_layer_writing',
    'pdf_save',
]
ROUTING_RE = re.compile(
    r'nuqta routing summary: pages=(\d+) fast=(\d+) escalated=(\d+) '
    r'errors=(\d+) reasons=(\S*)'
)
TIME_RE = re.compile(r'NUQTA_TIME_(\w+)=([^\s]+)')


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def timestamp_slug() -> str:
    return dt.datetime.now().strftime('%Y%m%d-%H%M%S')


def save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def parse_time_file(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not path.is_file():
        return out
    text = path.read_text(encoding='utf-8', errors='replace').strip()
    for key, value in TIME_RE.findall(text):
        try:
            if key == 'EXIT':
                out[key.lower()] = int(float(value))
            elif key == 'MAXRSS_KB':
                out['maxrss_kb'] = int(float(value))
            else:
                out[key.lower() + '_s'] = float(value)
        except ValueError:
            out[key.lower()] = value
    out['raw'] = text
    return out


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def fmt_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return 'N/A'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, int):
        return f'{value:,}'
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return 'N/A'
        return f'{value:,.{digits}f}'
    return str(value)


def fmt_ms(value: Any) -> str:
    if value is None:
        return 'N/A'
    return f'{value:,.1f}'


def md_escape(value: Any) -> str:
    text = str(value).replace('\n', ' ').replace('\r', ' ').replace('|', '\\|')
    return text


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        '| ' + ' | '.join(md_escape(h) for h in headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(md_escape(cell) for cell in row) + ' |')
    return '\n'.join(lines)


def make_env(args) -> dict[str, str]:
    env = os.environ.copy()
    llama_bin = str(args.llama_bin_dir)
    existing_path = env.get('PATH', '')
    env['PATH'] = llama_bin + (os.pathsep + existing_path if existing_path else '')
    env['OCRMYPDF_NUQTA_CACHE_DIR'] = str(args.cache_dir)
    env.pop('NUQTA_PROFILE', None)
    env.pop('NUQTA_PROFILE_OUT', None)
    return env


def env_display_part(args, profile_out: Path | None) -> str:
    full_path = str(args.llama_bin_dir) + os.pathsep + os.environ.get('PATH', '')
    parts = [
        f"PATH={shlex.quote(full_path)}",
        f"OCRMYPDF_NUQTA_CACHE_DIR={shlex.quote(str(args.cache_dir))}",
    ]
    if profile_out is not None:
        parts.extend([
            'NUQTA_PROFILE=1',
            f'NUQTA_PROFILE_OUT={shlex.quote(str(profile_out))}',
        ])
    return ' '.join(parts)


def build_display_command(
    args,
    cli_args: list[str],
    time_file: Path,
    profile_out: Path | None,
    *,
    executable: Path | None = None,
    all_args: list[str] | None = None,
) -> str:
    exe = executable if executable is not None else (REPO_ROOT / '.venv/bin/ocrmypdf')
    tail_args = all_args if all_args is not None else cli_args
    return (
        f"cd {shlex.quote(str(REPO_ROOT))} && "
        f"{env_display_part(args, profile_out)} "
        f"{TIME_BIN} -f {shlex.quote(TIME_FMT)} -o {shlex.quote(str(time_file))} "
        f"{shlex.join([str(exe), *tail_args])}"
    )


def run_timed_command(
    args,
    argv: list[str],
    *,
    time_file: Path,
    stdout_file: Path,
    stderr_file: Path,
    profile_out: Path | None,
    display_command: str,
    timeout: float | None = None,
) -> dict[str, Any]:
    time_file.parent.mkdir(parents=True, exist_ok=True)
    stdout_file.parent.mkdir(parents=True, exist_ok=True)
    stderr_file.parent.mkdir(parents=True, exist_ok=True)
    for artifact in (time_file, stdout_file, stderr_file):
        if artifact.exists():
            artifact.unlink()
    if profile_out is not None and profile_out.exists():
        profile_out.unlink()
    env = make_env(args)
    if profile_out is not None:
        env['NUQTA_PROFILE'] = '1'
        env['NUQTA_PROFILE_OUT'] = str(profile_out)
    full_argv = [
        TIME_BIN,
        '-f',
        TIME_FMT,
        '-o',
        str(time_file),
        *argv,
    ]
    started = time.perf_counter()
    error = None
    try:
        with stdout_file.open('wb') as out_handle, stderr_file.open('wb') as err_handle:
            completed = subprocess.run(
                full_argv,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=out_handle,
                stderr=err_handle,
                check=False,
                timeout=timeout,
            )
        returncode = completed.returncode
    except subprocess.TimeoutExpired:
        returncode = 124
        error = f'timeout after {timeout}s'
    except Exception as exc:  # pragma: no cover - defensive
        returncode = 125
        error = f'{type(exc).__name__}: {exc}'
    wall_s = time.perf_counter() - started
    time_stats = parse_time_file(time_file)
    return {
        'command': display_command,
        'argv': full_argv,
        'exit_code': returncode,
        'wall_s': wall_s,
        'user_s': time_stats.get('user_s'),
        'sys_s': time_stats.get('sys_s'),
        'maxrss_kb': time_stats.get('maxrss_kb'),
        'time_raw': time_stats.get('raw'),
        'time_exit': time_stats.get('exit'),
        'time_file': str(time_file),
        'stdout_file': str(stdout_file),
        'stderr_file': str(stderr_file),
        'profile_out': str(profile_out) if profile_out else None,
        'error': error,
    }


def image_metadata(path: Path) -> dict[str, Any]:
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        dpi_pair = image.info.get('dpi')
        mode = image.mode
        fmt = image.format
    dpi = None
    has_dpi = False
    if dpi_pair is not None:
        try:
            if isinstance(dpi_pair, (tuple, list)):
                raw = float(dpi_pair[0])
            else:
                raw = float(dpi_pair)
            if math.isfinite(raw) and raw > 0:
                dpi = round(raw)
                has_dpi = True
        except (TypeError, ValueError):
            pass
    return {
        'path': str(path),
        'size_bytes': path.stat().st_size,
        'width': width,
        'height': height,
        'mode': mode,
        'format': fmt,
        'dpi_raw': list(dpi_pair) if isinstance(dpi_pair, (tuple, list)) else dpi_pair,
        'dpi_round': dpi,
        'has_dpi': has_dpi,
    }


def read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            events.append(item)
    return events


def parse_routing_summary(stderr_text: str) -> dict[str, Any] | None:
    matches = ROUTING_RE.findall(stderr_text)
    if not matches:
        return None
    pages, fast, escalated, errors, reasons_raw = matches[-1]
    reasons: dict[str, int] = {}
    if reasons_raw and reasons_raw != 'none':
        for token in reasons_raw.split(','):
            if ':' in token:
                key, val = token.rsplit(':', 1)
                try:
                    reasons[key] = int(val)
                except ValueError:
                    pass
    return {
        'raw': (
            f'pages={pages} fast={fast} escalated={escalated} '
            f'errors={errors} reasons={reasons_raw}'
        ),
        'pages': int(pages),
        'fast': int(fast),
        'escalated': int(escalated),
        'errors': int(errors),
        'reasons': reasons,
    }


def derive_routing(
    events: list[dict[str, Any]],
    stderr_text: str,
    exit_code: int,
) -> dict[str, Any]:
    decision = next((e for e in events if e.get('stage') == 'escalation_decision'), None)
    model = next((e for e in events if e.get('stage') == 'model_invocation'), None)
    fast = next((e for e in events if e.get('stage') == 'fast_reader'), None)
    writer = next((e for e in events if e.get('stage') == 'text_layer_writing'), None)
    summary = parse_routing_summary(stderr_text)

    reasons: list[str] = []
    if decision is not None:
        reasons = list(decision.get('reasons') or [])
    elif model is not None:
        reasons = list(model.get('reasons') or [])
    elif summary and summary.get('reasons'):
        reasons = sorted(summary['reasons'])

    if exit_code != 0:
        route = 'error'
    elif decision is not None:
        route = 'escalated' if decision.get('escalated') else 'fast'
    elif model is not None and model.get('route') in ('escalated', 'accurate'):
        route = str(model['route'])
    elif writer is not None and writer.get('engine') == 'waraqa':
        route = 'fast'
    elif summary is not None and summary['fast'] == 1 and summary['escalated'] == 0:
        route = 'fast'
    else:
        route = 'unknown'

    detected = decision.get('detected_line_count') if decision else None
    return {
        'route': route,
        'reasons': reasons,
        'detected_line_count': detected,
        'warqa_line_count': decision.get('warqa_line_count') if decision else None,
        'warqa_chars': decision.get('warqa_chars') if decision else None,
        'ink_coverage': decision.get('ink_coverage') if decision else None,
        'table_scores': decision.get('table_scores') if decision else None,
        'escalated': bool(decision.get('escalated')) if decision else route == 'escalated',
        'engine': writer.get('engine') if writer else None,
        'summary': summary,
    }


def aggregate_stage_events(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for event in events:
        stage = event.get('stage')
        if not isinstance(stage, str):
            continue
        elapsed = event.get('elapsed_ms')
        if not isinstance(elapsed, (int, float)):
            continue
        grouped.setdefault(stage, []).append(float(elapsed))
    return {
        stage: {
            'count': len(vals),
            'total_ms': sum(vals),
            'mean_ms': sum(vals) / len(vals),
            'values_ms': vals,
        }
        for stage, vals in grouped.items()
    }


def is_arabic_letter(ch: str) -> bool:
    if not unicodedata.category(ch).startswith('L'):
        return False
    return 'ARABIC LETTER' in unicodedata.name(ch, '')


def broken_character_issues(text: str) -> list[dict[str, Any]]:
    allowed_controls = {'\n', '\r', '\t', '\f'}
    allowed_cf = set('\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u061c')
    counts: Counter[tuple[str, str]] = Counter()
    for ch in text:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        reason = None
        if ch == '\ufffd':
            reason = 'U+FFFD replacement character'
        elif cat == 'Cn':
            reason = 'unassigned code point'
        elif cat == 'Co' or 0xE000 <= cp <= 0xF8FF:
            reason = 'private-use code point'
        elif cat == 'Cs':
            reason = 'surrogate code point'
        elif cat == 'Cc' and ch not in allowed_controls:
            reason = 'control character'
        elif cat == 'Cf' and ch not in allowed_cf:
            reason = 'unexpected format character'
        if reason:
            counts[(f'U+{cp:04X}', reason)] += 1
    return [
        {'char': char, 'reason': reason, 'count': count}
        for (char, reason), count in sorted(counts.items())
    ]


def compute_text_metrics(
    text: str,
    detected_lines: int | None,
    pdf_bytes: int | None,
    *,
    tesseract_text: str | None = None,
) -> dict[str, Any]:
    lines = text.splitlines()
    nonempty_lines = [line for line in lines if line.strip()]
    arabic_letters = sum(1 for ch in text if is_arabic_letter(ch))
    diacritics = sum(
        1 for ch in text
        if 0x064B <= ord(ch) <= 0x0652 or ord(ch) == 0x0670
    )
    issues = broken_character_issues(text)
    tolerance = None
    if detected_lines is not None:
        tolerance = max(2.0, 0.2 * detected_lines)
    line_diff = (len(nonempty_lines) - detected_lines) if detected_lines is not None else None
    line_count_ok = None
    if tolerance is not None and line_diff is not None:
        line_count_ok = abs(line_diff) <= tolerance
    nonspace = ''.join(text.split())
    flags: list[str] = []
    if not text.strip():
        flags.append('empty_output')
    if issues:
        flags.append('broken_characters')
    if line_count_ok is False:
        flags.append('line_count_outlier')
    out = {
        'text_chars': len(text),
        'text_nonspace_chars': len(nonspace),
        'text_words': len(text.split()),
        'text_lines_total': len(lines),
        'text_nonempty_lines': len(nonempty_lines),
        'text_line_diff': line_diff,
        'text_line_tolerance': tolerance,
        'text_line_count_ok': line_count_ok,
        'text_nonempty': bool(text.strip()),
        'broken_char_issues': issues,
        'broken_char_count': sum(item['count'] for item in issues),
        'arabic_letters': arabic_letters,
        'diacritics': diacritics,
        'diacritic_share': (diacritics / arabic_letters) if arabic_letters else None,
        'plausibility_flags': flags,
        'looks_wrong': bool(flags),
    }
    if tesseract_text is not None:
        t_letters = sum(1 for ch in tesseract_text if is_arabic_letter(ch))
        t_diacritics = sum(
            1 for ch in tesseract_text
            if 0x064B <= ord(ch) <= 0x0652 or ord(ch) == 0x0670
        )
        out['tesseract_arabic_letters'] = t_letters
        out['tesseract_diacritics'] = t_diacritics
        out['tesseract_diacritic_share'] = (t_diacritics / t_letters) if t_letters else None
        out['tesseract_text_chars'] = len(tesseract_text)
    return out


def extract_pdf_details(pdf_path: Path) -> dict[str, Any]:
    if not pdf_path.is_file():
        return {
            'pdf_exists': False,
            'pdf_bytes': None,
            'pdf_text': '',
            'pdfinfo': '',
            'pdf_pages': None,
            'pdf_creator': None,
            'pdf_page_size': None,
        }
    pdf_bytes = pdf_path.stat().st_size
    pdftotext = shutil.which('pdftotext')
    pdfinfo_bin = shutil.which('pdfinfo')
    text = ''
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, '-enc', 'UTF-8', str(pdf_path), '-'],
            capture_output=True,
            check=False,
        )
        text = proc.stdout.decode('utf-8', errors='replace')
    info_text = ''
    pages = None
    creator = None
    page_size = None
    if pdfinfo_bin:
        proc = subprocess.run([pdfinfo_bin, str(pdf_path)], capture_output=True, check=False)
        info_text = proc.stdout.decode('utf-8', errors='replace')
        for line in info_text.splitlines():
            if line.startswith('Pages:'):
                try:
                    pages = int(line.split(':', 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith('Creator:'):
                creator = line.split(':', 1)[1].strip()
            elif line.startswith('Page size:'):
                page_size = line.split(':', 1)[1].strip()
    return {
        'pdf_exists': True,
        'pdf_bytes': pdf_bytes,
        'pdf_text': text,
        'pdfinfo': info_text,
        'pdf_pages': pages,
        'pdf_creator': creator,
        'pdf_page_size': page_size,
    }


def source_relpath(path: Path, data_dir: Path) -> str:
    try:
        return path.resolve().relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        return path.name


def find_data_pages(data_dir: Path) -> list[Path]:
    pages = [
        p for p in data_dir.rglob('*')
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(pages, key=lambda p: source_relpath(p, data_dir))


def run_page_cli(
    args,
    *,
    input_path: Path,
    output_path: Path,
    run_dir: Path,
    name: str,
    data_dir: Path,
    image_dpi: int | None,
    profile: bool,
    timeout: float | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    profile_out = (run_dir / 'events.jsonl') if profile else None
    cli_args = list(BASE_CLI_ARGS)
    if image_dpi is not None:
        cli_args.extend(['--image-dpi', str(image_dpi)])
    cli_args.extend([str(input_path), str(output_path)])
    ocrmypdf_bin = REPO_ROOT / '.venv/bin/ocrmypdf'
    time_file = run_dir / 'time.txt'
    stdout_file = run_dir / 'stdout.txt'
    stderr_file = run_dir / 'stderr.txt'
    display = build_display_command(
        args,
        cli_args,
        time_file,
        profile_out,
        executable=ocrmypdf_bin,
        all_args=cli_args,
    )
    record = run_timed_command(
        args,
        [str(ocrmypdf_bin), *cli_args],
        time_file=time_file,
        stdout_file=stdout_file,
        stderr_file=stderr_file,
        profile_out=profile_out,
        display_command=display,
        timeout=timeout,
    )
    stderr_text = stderr_file.read_text(encoding='utf-8', errors='replace')
    events = read_jsonl(profile_out) if profile_out else []
    routing = derive_routing(events, stderr_text, record['exit_code'])
    pdf = extract_pdf_details(output_path)
    text_file = run_dir / 'extracted.txt'
    text = pdf.pop('pdf_text')
    if pdf['pdf_exists']:
        text_file.write_text(text, encoding='utf-8')
    else:
        text_file.write_text('', encoding='utf-8')
    metrics = compute_text_metrics(
        text,
        routing.get('detected_line_count'),
        pdf.get('pdf_bytes'),
    )
    record.update({
        'name': name,
        'input': str(input_path),
        'input_rel': source_relpath(input_path, data_dir),
        'output': str(output_path),
        'source_metadata': image_metadata(input_path),
        'image_dpi_arg': image_dpi,
        'profiled': profile,
        'events': events,
        'stages': aggregate_stage_events(events),
        'routing': routing,
        'stderr_text': stderr_text,
        'text_file': str(text_file),
        **pdf,
        'metrics': metrics,
    })
    return record


def run_tesseract_page(tesseract_bin: str, image_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [tesseract_bin, str(image_path), 'stdout', '-l', 'ara'],
            capture_output=True,
            check=False,
        )
        text = completed.stdout.decode('utf-8', errors='replace')
        error = None
        rc = completed.returncode
    except Exception as exc:  # pragma: no cover - optional tool
        text = ''
        rc = 125
        error = f'{type(exc).__name__}: {exc}'
    return {
        'exit_code': rc,
        'wall_s': time.perf_counter() - started,
        'text': text,
        'error': error,
        'command': shlex.join([tesseract_bin, str(image_path), 'stdout', '-l', 'ara']),
    }


def attach_tesseract_if_available(record: dict[str, Any], input_path: Path) -> None:
    tesseract_bin = shutil.which('tesseract')
    if not tesseract_bin:
        record['tesseract'] = {'available': False}
        return
    result = run_tesseract_page(tesseract_bin, input_path)
    text = result.pop('text')
    record['tesseract'] = {'available': True, **result}
    if result['exit_code'] == 0:
        t_letters = sum(1 for ch in text if is_arabic_letter(ch))
        t_diacritics = sum(
            1 for ch in text
            if 0x064B <= ord(ch) <= 0x0652 or ord(ch) == 0x0670
        )
        record['tesseract'].update({
            'text_chars': len(text),
            'arabic_letters': t_letters,
            'diacritics': t_diacritics,
            'diacritic_share': (t_diacritics / t_letters) if t_letters else None,
        })


def run_internal_worker(args) -> int:
    """In-process loop worker used for requirement 1(b)/(c)."""
    from resource import RUSAGE_CHILDREN, RUSAGE_SELF, getrusage

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = Path(args.result_json)
    pages = [Path(p) for p in (args.pages or [])]
    result: dict[str, Any] = {
        'mode': args.mode,
        'pid': os.getpid(),
        'started_at': utc_now(),
        'pages': [str(p) for p in pages],
        'setup_s': None,
        'iterations': [],
        'finished': False,
    }
    setup_started = time.perf_counter()
    import ocrmypdf  # imported before per-iteration timing
    result['setup_s'] = time.perf_counter() - setup_started
    result['ocrmypdf_version'] = getattr(ocrmypdf, '__version__', None)
    save_json_atomic(result_json, result)

    prev_self = getrusage(RUSAGE_SELF)
    prev_child = getrusage(RUSAGE_CHILDREN)
    total_started = time.perf_counter()
    any_failure = False
    for index, page in enumerate(pages):
        output_path = out_dir / f'iter_{index:02d}.pdf'
        if output_path.exists():
            output_path.unlink()
        started = time.perf_counter()
        rc = 0
        error = None
        try:
            rc = ocrmypdf.ocr(
                str(page),
                str(output_path),
                language=['ara'],
                output_type='pdf',
                jobs=1,
                ocr_engine='nuqta',
                nuqta_mode='auto',
                progress_bar=False,
                quiet=True,
            )
        except Exception as exc:
            rc = 1
            error = f'{type(exc).__name__}: {exc}'
        wall_s = time.perf_counter() - started
        cur_self = getrusage(RUSAGE_SELF)
        cur_child = getrusage(RUSAGE_CHILDREN)
        user_delta = ((cur_self.ru_utime - prev_self.ru_utime)
                      + (cur_child.ru_utime - prev_child.ru_utime))
        sys_delta = ((cur_self.ru_stime - prev_self.ru_stime)
                     + (cur_child.ru_stime - prev_child.ru_stime))
        maxrss_self_kb = cur_self.ru_maxrss
        maxrss_children_kb = cur_child.ru_maxrss
        prev_self = cur_self
        prev_child = cur_child
        if rc != 0:
            any_failure = True
        iteration = {
            'index': index,
            'input': str(page),
            'output': str(output_path),
            'exit_code': rc,
            'error': error,
            'wall_s': wall_s,
            'user_delta_s': user_delta,
            'sys_delta_s': sys_delta,
            'cumulative_self_utime_s': cur_self.ru_utime,
            'cumulative_self_stime_s': cur_self.ru_stime,
            'cumulative_self_maxrss_kb': maxrss_self_kb,
            'cumulative_children_utime_s': cur_child.ru_utime,
            'cumulative_children_stime_s': cur_child.ru_stime,
            'cumulative_children_maxrss_kb': maxrss_children_kb,
            'peak_maxrss_kb': max(maxrss_self_kb, maxrss_children_kb),
            'output_bytes': output_path.stat().st_size if output_path.is_file() else None,
        }
        result['iterations'].append(iteration)
        save_json_atomic(result_json, result)
    result['iterations_total_wall_s'] = time.perf_counter() - total_started
    result['finished'] = True
    result['finished_at'] = utc_now()
    save_json_atomic(result_json, result)
    return 1 if any_failure else 0


def run_loop_worker(
    args,
    *,
    mode: str,
    pages: list[Path],
    base_dir: Path,
) -> dict[str, Any]:
    base_dir.mkdir(parents=True, exist_ok=True)
    out_dir = base_dir / 'iterations'
    result_json = base_dir / 'worker_result.json'
    time_file = base_dir / 'time.txt'
    stdout_file = base_dir / 'stdout.txt'
    stderr_file = base_dir / 'stderr.txt'
    worker_args = [
        str(SCRIPT_PATH),
        '--internal-loop',
        '--mode', mode,
        '--output-dir', str(out_dir),
        '--result-json', str(result_json),
    ]
    for page in pages:
        worker_args.extend(['--pages', str(page)])
    display = build_display_command(
        args,
        [],
        time_file,
        None,
        executable=Path(sys.executable).resolve(),
        all_args=worker_args,
    )
    record = run_timed_command(
        args,
        [sys.executable, *worker_args],
        time_file=time_file,
        stdout_file=stdout_file,
        stderr_file=stderr_file,
        profile_out=None,
        display_command=display,
    )
    worker_result = load_json(result_json, {}) or {}
    record['worker_result_file'] = str(result_json)
    record['worker_result'] = worker_result
    return record


def run_requirement_1(args, state: dict[str, Any], work_dir: Path, state_path: Path) -> None:
    data_dir = Path(args.data_dir)
    target = data_dir / 'book/page_24.png'
    if not target.is_file():
        raise FileNotFoundError(f'Missing requirement 1 page: {target}')
    req1 = state.setdefault('req1', {
        'target': str(target),
        'target_rel': source_relpath(target, data_dir),
        'cold': [],
        'warm_same': None,
        'warm_diff': None,
        'different_pages': [str(data_dir / f'book/page_{n}.png') for n in range(19, 29)],
    })
    print(f'[req1] target={target}', flush=True)

    req1_dir = work_dir / 'req1'
    cold = req1['cold']
    for index in range(3):
        marker = f'cold_{index}'
        existing = next((r for r in cold if r.get('name') == marker and r.get('_complete')), None)
        if existing is not None:
            print(f'[req1] {marker} already complete, skipping', flush=True)
            continue
        print(f'[req1] {marker} starting', flush=True)
        record = run_page_cli(
            args,
            input_path=target,
            output_path=req1_dir / 'cold' / f'{marker}.pdf',
            run_dir=req1_dir / 'cold' / marker,
            name=marker,
            data_dir=data_dir,
            image_dpi=None,
            profile=False,
            timeout=args.page_timeout,
        )
        record['_complete'] = True
        cold[:] = [r for r in cold if r.get('name') != marker]
        cold.append(record)
        cold.sort(key=lambda r: r['name'])
        save_json_atomic(state_path, state)
        print(
            f'[req1] {marker} done rc={record["exit_code"]} '
            f'wall={record["wall_s"]:.3f}s rss={record.get("maxrss_kb")}KB',
            flush=True,
        )

    warm_same = req1.get('warm_same')
    if not (warm_same and warm_same.get('_complete')):
        pages = [target] * 10
        print('[req1] warm_same starting (10 iterations, one process)', flush=True)
        record = run_loop_worker(
            args,
            mode='same',
            pages=pages,
            base_dir=req1_dir / 'warm_same',
        )
        record['_complete'] = True
        req1['warm_same'] = record
        save_json_atomic(state_path, state)
        worker = record.get('worker_result') or {}
        print(
            f'[req1] warm_same done rc={record["exit_code"]} '
            f'process_wall={record["wall_s"]:.3f}s '
            f'iterations={len(worker.get("iterations") or [])}',
            flush=True,
        )
    else:
        print('[req1] warm_same already complete, skipping', flush=True)

    warm_diff = req1.get('warm_diff')
    if not (warm_diff and warm_diff.get('_complete')):
        pages = [Path(p) for p in req1['different_pages']]
        print('[req1] warm_diff starting (10 distinct pages, one process)', flush=True)
        record = run_loop_worker(
            args,
            mode='diff',
            pages=pages,
            base_dir=req1_dir / 'warm_diff',
        )
        record['_complete'] = True
        req1['warm_diff'] = record
        save_json_atomic(state_path, state)
        worker = record.get('worker_result') or {}
        print(
            f'[req1] warm_diff done rc={record["exit_code"]} '
            f'process_wall={record["wall_s"]:.3f}s '
            f'iterations={len(worker.get("iterations") or [])}',
            flush=True,
        )
    else:
        print('[req1] warm_diff already complete, skipping', flush=True)


def run_requirement_3(args, state: dict[str, Any], work_dir: Path, state_path: Path) -> None:
    data_dir = Path(args.data_dir)
    pages = find_data_pages(data_dir)
    routing_state = state.setdefault('routing', {
        'data_dir': str(data_dir),
        'pages': {},
        'order': [],
    })
    routing_state['order'] = [source_relpath(p, data_dir) for p in pages]
    routing_state['tesseract_available'] = bool(shutil.which('tesseract'))
    print(
        f'[routing] {len(pages)} pages under {data_dir}; '
        f'tesseract_available={routing_state["tesseract_available"]}',
        flush=True,
    )
    for page in pages:
        rel = source_relpath(page, data_dir)
        existing = routing_state['pages'].get(rel)
        if existing and existing.get('_complete'):
            print(f'[routing] {rel} already complete, skipping', flush=True)
            continue
        src_meta = image_metadata(page)
        dpi_arg = None if src_meta['has_dpi'] else 200
        slug = re.sub(r'[^A-Za-z0-9._-]+', '__', rel)
        run_dir = work_dir / 'routing' / slug
        output_pdf = run_dir / 'out.pdf'
        print(
            f'[routing] {rel} starting dpi_arg={dpi_arg} '
            f'size={src_meta["width"]}x{src_meta["height"]}',
            flush=True,
        )
        record = run_page_cli(
            args,
            input_path=page,
            output_path=output_pdf,
            run_dir=run_dir,
            name=rel,
            data_dir=data_dir,
            image_dpi=dpi_arg,
            profile=True,
            timeout=args.page_timeout,
        )
        attach_tesseract_if_available(record, page)
        record['_complete'] = True
        routing_state['pages'][rel] = record
        save_json_atomic(state_path, state)
        metrics = record.get('metrics') or {}
        print(
            f'[routing] {rel} done rc={record["exit_code"]} '
            f'route={record["routing"]["route"]} '
            f'reasons={",".join(record["routing"]["reasons"]) or "none"} '
            f'wall={record["wall_s"]:.3f}s rss={record.get("maxrss_kb")}KB '
            f'chars={metrics.get("text_nonspace_chars")} '
            f'lines={metrics.get("text_nonempty_lines")}/'
            f'{record["routing"].get("detected_line_count")}',
            flush=True,
        )


def choose_dpi_page(state: dict[str, Any]) -> dict[str, Any]:
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    candidates = []
    rejected = []
    for rel in routing_state.get('order') or sorted(pages):
        rec = pages.get(rel)
        if not rec:
            continue
        src = rec.get('source_metadata') or {}
        if src.get('has_dpi'):
            continue
        metrics = rec.get('metrics') or {}
        if rec.get('exit_code') != 0 or not rec.get('pdf_exists'):
            rejected.append({'rel': rel, 'reason': f'exit {rec.get("exit_code")}'})
            continue
        if not metrics.get('text_nonempty'):
            rejected.append({'rel': rel, 'reason': 'empty output text'})
            continue
        candidates.append({
            'rel': rel,
            'wall_s': rec.get('wall_s'),
            'route': rec.get('routing', {}).get('route'),
            'detected_lines': rec.get('routing', {}).get('detected_line_count'),
            'model_lines': rec.get('stages', {}).get('model_invocation', {}).get('count'),
        })
    candidates.sort(key=lambda c: (c['wall_s'] if c['wall_s'] is not None else float('inf'), c['rel']))
    chosen = candidates[0] if candidates else None
    return {
        'candidates': candidates,
        'rejected': rejected,
        'chosen': chosen,
        'rule': (
            'No-DPI source page from requirement 3 with exit_code=0 and non-empty '
            'extracted text; lowest measured wall time wins.'
        ),
    }


def run_requirement_6(args, state: dict[str, Any], work_dir: Path, state_path: Path) -> None:
    data_dir = Path(args.data_dir)
    dpi_state = state.setdefault('dpi', {})
    selection = choose_dpi_page(state)
    dpi_state['selection'] = selection
    save_json_atomic(state_path, state)
    chosen = selection.get('chosen')
    if chosen is None:
        print('[dpi] no eligible no-DPI page found; skipping requirement 6', flush=True)
        dpi_state['skipped'] = True
        save_json_atomic(state_path, state)
        return
    input_path = data_dir / chosen['rel']
    print(
        f'[dpi] chosen page={chosen["rel"]} (req3 wall={chosen["wall_s"]:.3f}s, '
        f'route={chosen["route"]}, reasons={chosen.get("reasons")})',
        flush=True,
    )
    variants = [
        ('no_flag', None, 'no --image-dpi flag'),
        ('dpi_200', 200, '--image-dpi 200'),
        ('dpi_300', 300, '--image-dpi 300'),
    ]
    dpi_state['chosen'] = chosen
    dpi_state['runs'] = dpi_state.get('runs') or {}
    for key, dpi_value, label in variants:
        existing = dpi_state['runs'].get(key)
        if existing and existing.get('_complete'):
            print(f'[dpi] {key} already complete, skipping', flush=True)
            continue
        print(f'[dpi] {key} ({label}) starting', flush=True)
        run_dir = work_dir / 'dpi' / key
        record = run_page_cli(
            args,
            input_path=input_path,
            output_path=run_dir / 'out.pdf',
            run_dir=run_dir,
            name=key,
            data_dir=data_dir,
            image_dpi=dpi_value,
            profile=False,
            timeout=args.page_timeout,
        )
        record['_complete'] = True
        record['variant_label'] = label
        dpi_state['runs'][key] = record
        save_json_atomic(state_path, state)
        metrics = record.get('metrics') or {}
        print(
            f'[dpi] {key} done rc={record["exit_code"]} '
            f'wall={record["wall_s"]:.3f}s rss={record.get("maxrss_kb")}KB '
            f'pdf_bytes={record.get("pdf_bytes")} '
            f'chars={metrics.get("text_nonspace_chars")} '
            f'lines={metrics.get("text_nonempty_lines")}',
            flush=True,
        )
        if record['exit_code'] != 0:
            err_lines = [
                line for line in (record.get('stderr_text') or '').splitlines()
                if 'Error' in line or 'DPI' in line or 'dpi' in line
            ]
            print(f'[dpi] {key} error lines: {err_lines[-3:]}', flush=True)


def system_snapshot(args) -> dict[str, Any]:
    cpu_model = None
    mem_total_kb = None
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding='utf-8', errors='replace').splitlines():
            if line.startswith('model name') and cpu_model is None:
                cpu_model = line.split(':', 1)[1].strip()
    meminfo = Path('/proc/meminfo')
    if meminfo.is_file():
        for line in meminfo.read_text(encoding='utf-8', errors='replace').splitlines():
            if line.startswith('MemTotal:'):
                try:
                    mem_total_kb = int(line.split(':', 1)[1].strip().split()[0])
                except (ValueError, IndexError):
                    pass
    versions = {}
    for package in ('ocrmypdf', 'nuqta-ocr', 'waraqa', 'ocrmypdf-nuqta'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    git_head = None
    git_status = None
    try:
        git_head = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=str(REPO_ROOT),
            capture_output=True, text=True, check=False,
        ).stdout.strip() or None
        git_status = subprocess.run(
            ['git', 'status', '--short'], cwd=str(REPO_ROOT),
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    except OSError:
        pass
    path_env = make_env(args)['PATH']
    return {
        'timestamp': state_timestamp_placeholder(),
        'platform': platform.platform(),
        'python': sys.version.split()[0],
        'python_executable': sys.executable,
        'cpu_count': os.cpu_count(),
        'cpu_model': cpu_model,
        'mem_total_kb': mem_total_kb,
        'versions': versions,
        'git_head': git_head,
        'git_status': git_status,
        'git_dirty': bool(git_status),
        'llama_bin_dir': str(args.llama_bin_dir),
        'llama_mtmd_cli': shutil.which('llama-mtmd-cli', path=path_env),
        'waraqa_bin': shutil.which('waraqa', path=path_env) or shutil.which(
            'waraqa', path=str(REPO_ROOT / '.venv/bin')
        ),
        'tesseract_bin': shutil.which('tesseract', path=path_env),
        'pdftotext_bin': shutil.which('pdftotext'),
        'pdfinfo_bin': shutil.which('pdfinfo'),
        'cache_dir': str(args.cache_dir),
        'data_dir': str(args.data_dir),
        'repo_root': str(REPO_ROOT),
    }


def state_timestamp_placeholder() -> str:
    return ''


CSV_COLUMNS = [
    'section', 'row_type', 'id', 'label', 'route', 'reasons', 'exit_code',
    'image_dpi_arg', 'iter', 'wall_s', 'user_s', 'sys_s', 'maxrss_kb',
    'pdf_bytes', 'text_chars', 'text_nonspace_chars', 'text_nonempty_lines',
    'detected_lines', 'arabic_letters', 'diacritics', 'diacritic_share',
    'tesseract_available', 'tesseract_arabic_letters', 'tesseract_diacritics',
    'tesseract_diacritic_share', 'stage', 'elapsed_ms', 'flag', 'command',
    'time_file', 'stdout_file', 'stderr_file', 'notes',
]


def row_blank() -> dict[str, Any]:
    return {column: '' for column in CSV_COLUMNS}


def apply_metrics_to_row(row: dict[str, Any], rec: dict[str, Any]) -> None:
    metrics = rec.get('metrics') or {}
    routing = rec.get('routing') or {}
    row.update({
        'route': routing.get('route') or '',
        'reasons': ','.join(routing.get('reasons') or []),
        'exit_code': rec.get('exit_code'),
        'image_dpi_arg': rec.get('image_dpi_arg'),
        'wall_s': rec.get('wall_s'),
        'user_s': rec.get('user_s'),
        'sys_s': rec.get('sys_s'),
        'maxrss_kb': rec.get('maxrss_kb'),
        'pdf_bytes': rec.get('pdf_bytes'),
        'text_chars': metrics.get('text_chars'),
        'text_nonspace_chars': metrics.get('text_nonspace_chars'),
        'text_nonempty_lines': metrics.get('text_nonempty_lines'),
        'detected_lines': routing.get('detected_line_count'),
        'arabic_letters': metrics.get('arabic_letters'),
        'diacritics': metrics.get('diacritics'),
        'diacritic_share': metrics.get('diacritic_share'),
        'tesseract_available': (rec.get('tesseract') or {}).get('available'),
        'tesseract_arabic_letters': (rec.get('tesseract') or {}).get('arabic_letters'),
        'tesseract_diacritics': (rec.get('tesseract') or {}).get('diacritics'),
        'tesseract_diacritic_share': (rec.get('tesseract') or {}).get('diacritic_share'),
        'flag': ','.join(metrics.get('plausibility_flags') or []) or 'ok',
        'command': rec.get('command') or '',
        'time_file': rec.get('time_file') or '',
        'stdout_file': rec.get('stdout_file') or '',
        'stderr_file': rec.get('stderr_file') or '',
        'notes': '',
    })


def compute_req1_derived(state: dict[str, Any]) -> dict[str, Any]:
    req1 = state.get('req1') or {}
    cold = sorted(req1.get('cold') or [], key=lambda r: r.get('name', ''))
    cold_walls = [r['wall_s'] for r in cold if r.get('wall_s') is not None]
    warm_same = req1.get('warm_same') or {}
    same_result = warm_same.get('worker_result') or {}
    same_iters = same_result.get('iterations') or []
    same_walls = [it['wall_s'] for it in same_iters]
    steady_walls = same_walls[1:] if len(same_walls) > 1 else same_walls
    warm_diff = req1.get('warm_diff') or {}
    diff_result = warm_diff.get('worker_result') or {}
    diff_iters = diff_result.get('iterations') or []
    diff_walls = [it['wall_s'] for it in diff_iters]
    cold_mean = mean(cold_walls)
    marginal_mean = mean(steady_walls)
    marginal_median = statistics.median(steady_walls) if steady_walls else None
    fixed = (cold_mean - marginal_mean) if (cold_mean is not None and marginal_mean is not None) else None
    loop_setup_overhead = None
    if warm_same.get('wall_s') is not None and same_walls:
        loop_setup_overhead = warm_same['wall_s'] - sum(same_walls)
    summed_process_minus_iters_same = loop_setup_overhead
    diff_setup_overhead = None
    if warm_diff.get('wall_s') is not None and diff_walls:
        diff_setup_overhead = warm_diff['wall_s'] - sum(diff_walls)
    return {
        'cold': cold,
        'cold_walls': cold_walls,
        'cold_mean': cold_mean,
        'cold_median': statistics.median(cold_walls) if cold_walls else None,
        'cold_min': min(cold_walls) if cold_walls else None,
        'cold_max': max(cold_walls) if cold_walls else None,
        'same': warm_same,
        'same_iters': same_iters,
        'same_walls': same_walls,
        'same_mean_all': mean(same_walls),
        'same_first': same_walls[0] if same_walls else None,
        'same_steady_mean': marginal_mean,
        'same_steady_median': marginal_median,
        'marginal_mean': marginal_mean,
        'marginal_median': marginal_median,
        'fixed': fixed,
        'same_setup_overhead': loop_setup_overhead,
        'diff': warm_diff,
        'diff_iters': diff_iters,
        'diff_walls': diff_walls,
        'diff_mean': mean(diff_walls),
        'diff_first': diff_walls[0] if diff_walls else None,
        'diff_steady_mean': mean(diff_walls[1:]) if len(diff_walls) > 1 else None,
        'diff_setup_overhead': diff_setup_overhead,
    }


def build_csv_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Section 1: cold/warm.
    req1 = state.get('req1') or {}
    derived = compute_req1_derived(state)
    for rec in derived['cold']:
        row = row_blank()
        row.update({
            'section': '1_cold_warm',
            'row_type': 'cold_fresh_process',
            'id': rec.get('name'),
            'label': 'book/page_24.png fresh process',
            'iter': '',
        })
        apply_metrics_to_row(row, rec)
        row['notes'] = f"source_dpi={rec.get('source_metadata', {}).get('dpi_round')}; fresh CLI process"
        rows.append(row)
    for label, rec, iters, result_key in (
        ('warm_same_process', derived['same'], derived['same_iters'], 'same'),
        ('warm_diff_process', derived['diff'], derived['diff_iters'], 'diff'),
    ):
        worker_result = rec.get('worker_result') or {}
        row = row_blank()
        row.update({
            'section': '1_cold_warm',
            'row_type': 'loop_process',
            'id': label,
            'label': label,
            'wall_s': rec.get('wall_s'),
            'user_s': rec.get('user_s'),
            'sys_s': rec.get('sys_s'),
            'maxrss_kb': rec.get('maxrss_kb'),
            'exit_code': rec.get('exit_code'),
            'command': rec.get('command') or '',
            'time_file': rec.get('time_file') or '',
            'stdout_file': rec.get('stdout_file') or '',
            'stderr_file': rec.get('stderr_file') or '',
            'notes': (
                f"iterations={len(iters)}; sum_iter_wall_s={sum(it['wall_s'] for it in iters):.6f}; "
                f"setup_import_s={worker_result.get('setup_s')}; "
                f"process_minus_iter_wall_s={(rec.get('wall_s') - sum(it['wall_s'] for it in iters)) if rec.get('wall_s') is not None else None}"
            ),
        })
        rows.append(row)
        for it in iters:
            irow = row_blank()
            irow.update({
                'section': '1_cold_warm',
                'row_type': 'loop_iteration',
                'id': label,
                'label': Path(it.get('input', '')).name,
                'iter': it.get('index'),
                'exit_code': it.get('exit_code'),
                'wall_s': it.get('wall_s'),
                'user_s': it.get('user_delta_s'),
                'sys_s': it.get('sys_delta_s'),
                'maxrss_kb': it.get('peak_maxrss_kb'),
                'pdf_bytes': it.get('output_bytes'),
                'notes': 'per-iteration wall; user/sys deltas from getrusage SELF+CHILDREN; internal peak RSS (external /usr/bin/time peak is on loop_process row)',
            })
            rows.append(irow)
    for key, value, note in (
        ('implied_fixed_cost_s', derived['fixed'], 'mean(cold fresh wall) - mean(warm same steady iterations 2-10 wall)'),
        ('per_page_marginal_mean_s', derived['marginal_mean'], 'mean wall of warm same page iterations 2-10'),
        ('per_page_marginal_median_s', derived['marginal_median'], 'median wall of warm same page iterations 2-10'),
    ):
        if value is not None:
            row = row_blank()
            row.update({
                'section': '1_summary',
                'row_type': 'derived',
                'id': key,
                'label': key,
                'wall_s': value,
                'notes': note,
            })
            rows.append(row)

    # Section 2: stage breakdown for escalated pages.
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    escalated = [
        (rel, pages[rel]) for rel in (routing_state.get('order') or sorted(pages))
        if pages[rel].get('routing', {}).get('route') == 'escalated'
    ]
    stage_totals_by_stage: dict[str, list[float]] = {}
    for rel, rec in escalated:
        stages = rec.get('stages') or {}
        for stage in LEAF_STAGES:
            info = stages.get(stage)
            if not info:
                continue
            row = row_blank()
            row.update({
                'section': '2_stage_breakdown',
                'row_type': 'escalated_stage',
                'id': rel,
                'label': rel,
                'route': 'escalated',
                'stage': stage,
                'elapsed_ms': info.get('total_ms'),
                'notes': f"events={info.get('count')}; total_ms_per_page={info.get('total_ms')}",
            })
            rows.append(row)
            stage_totals_by_stage.setdefault(stage, []).append(info['total_ms'])
    for stage in LEAF_STAGES:
        vals = stage_totals_by_stage.get(stage)
        if not vals:
            continue
        row = row_blank()
        row.update({
            'section': '2_stage_breakdown',
            'row_type': 'escalated_stage_summary',
            'id': stage,
            'label': stage,
            'stage': stage,
            'elapsed_ms': sum(vals) / len(escalated) if escalated else None,
            'notes': f"mean_ms_per_escalated_page; pages_with_stage={len(vals)}; escalated_pages={len(escalated)}",
        })
        rows.append(row)

    # Sections 3, 4, 5: routing pages and derived metrics.
    order = routing_state.get('order') or sorted(pages)
    for rel in order:
        rec = pages.get(rel)
        if not rec:
            continue
        row = row_blank()
        row.update({
            'section': '3_routing',
            'row_type': 'page',
            'id': rel,
            'label': rel,
        })
        apply_metrics_to_row(row, rec)
        summary = ((rec.get('routing') or {}).get('summary') or {}).get('raw')
        row['notes'] = f"source_size={rec['source_metadata']['width']}x{rec['source_metadata']['height']}; source_dpi={rec['source_metadata'].get('dpi_round')}; stderr_summary={summary}"
        rows.append(row)

        if rec.get('routing', {}).get('route') == 'fast':
            m = rec.get('metrics') or {}
            frow = row_blank()
            frow.update({
                'section': '4_fast_plausibility',
                'row_type': 'fast_page_check',
                'id': rel,
                'label': rel,
                'route': 'fast',
                'exit_code': rec.get('exit_code'),
                'text_nonempty_lines': m.get('text_nonempty_lines'),
                'detected_lines': rec.get('routing', {}).get('detected_line_count'),
                'flag': ','.join(m.get('plausibility_flags') or []) or 'ok',
                'notes': (
                    f"text_nonempty={m.get('text_nonempty')}; nonspace_chars={m.get('text_nonspace_chars')}; "
                    f"broken_chars={m.get('broken_char_count')}; line_diff={m.get('text_line_diff')}; "
                    f"line_tolerance={m.get('text_line_tolerance')}; line_count_ok={m.get('text_line_count_ok')}; "
                    f"looks_wrong={m.get('looks_wrong')}"
                ),
            })
            rows.append(frow)
        drow = row_blank()
        drow.update({
            'section': '5_diacritics',
            'row_type': 'page',
            'id': rel,
            'label': rel,
            'route': rec.get('routing', {}).get('route'),
            'arabic_letters': rec.get('metrics', {}).get('arabic_letters'),
            'diacritics': rec.get('metrics', {}).get('diacritics'),
            'diacritic_share': rec.get('metrics', {}).get('diacritic_share'),
            'tesseract_available': (rec.get('tesseract') or {}).get('available'),
            'tesseract_arabic_letters': (rec.get('tesseract') or {}).get('arabic_letters'),
            'tesseract_diacritics': (rec.get('tesseract') or {}).get('diacritics'),
            'tesseract_diacritic_share': (rec.get('tesseract') or {}).get('diacritic_share'),
            'notes': 'PDF text via pdftotext -enc UTF-8; diacritics=U+064B..U+0652 plus U+0670',
        })
        rows.append(drow)

    # Section 6: image DPI.
    dpi_state = state.get('dpi') or {}
    for key in ('no_flag', 'dpi_200', 'dpi_300'):
        rec = (dpi_state.get('runs') or {}).get(key)
        if not rec:
            continue
        row = row_blank()
        row.update({
            'section': '6_image_dpi',
            'row_type': 'dpi_variant',
            'id': key,
            'label': rec.get('variant_label') or key,
        })
        apply_metrics_to_row(row, rec)
        row['notes'] = (
            f"chosen_page={(dpi_state.get('chosen') or {}).get('rel')}; "
            f"pdf_pages={rec.get('pdf_pages')}; pdf_page_size={rec.get('pdf_page_size')}; "
            f"exit_code={rec.get('exit_code')}"
        )
        rows.append(row)
    runs = dpi_state.get('runs') or {}
    if runs.get('dpi_200') and runs.get('dpi_300'):
        r200, r300 = runs['dpi_200'], runs['dpi_300']
        for metric, key in (
            ('wall_s', 'wall_s'),
            ('pdf_bytes', 'pdf_bytes'),
            ('text_chars', 'text_chars'),
            ('text_nonspace_chars', 'text_nonspace_chars'),
            ('text_nonempty_lines', 'text_nonempty_lines'),
            ('arabic_letters', 'arabic_letters'),
            ('diacritics', 'diacritics'),
        ):
            if metric == 'wall_s':
                v200, v300 = r200.get('wall_s'), r300.get('wall_s')
            else:
                v200 = (r200.get('metrics') or {}).get(metric)
                v300 = (r300.get('metrics') or {}).get(metric)
            if v200 is None or v300 is None:
                continue
            row = row_blank()
            row.update({
                'section': '6_image_dpi',
                'row_type': 'dpi_delta_300_minus_200',
                'id': metric,
                'label': f'300 minus 200: {metric}',
                'notes': f"v200={v200}; v300={v300}; delta={v300 - v200}; pct={(v300 - v200) / v200 * 100 if v200 else None}",
            })
            if metric == 'wall_s':
                row['wall_s'] = v300 - v200
            elif metric == 'pdf_bytes':
                row['pdf_bytes'] = v300 - v200
            elif metric == 'text_chars':
                row['text_chars'] = v300 - v200
            elif metric == 'text_nonspace_chars':
                row['text_nonspace_chars'] = v300 - v200
            elif metric == 'text_nonempty_lines':
                row['text_nonempty_lines'] = v300 - v200
            elif metric == 'arabic_letters':
                row['arabic_letters'] = v300 - v200
            elif metric == 'diacritics':
                row['diacritics'] = v300 - v200
            rows.append(row)
    return rows


def report_environment(state: dict[str, Any]) -> list[str]:
    meta = state.get('meta') or {}
    snap = meta.get('snapshot') or {}
    lines = [
        f"# ocrmypdf-nuqta profile — {meta.get('timestamp', '')}",
        '',
        f"Generated: {meta.get('finished_at') or snap.get('timestamp') or utc_now()}  ",
        f"Work directory: `{meta.get('work_dir', '')}`  ",
        f"Data directory: `{(state.get('routing') or {}).get('data_dir', '')}`  ",
        '',
        '## Environment',
        '',
    ]
    env_rows = [
        ['Platform', snap.get('platform')],
        ['CPU', snap.get('cpu_model')],
        ['CPU count', snap.get('cpu_count')],
        ['Memory total', f"{snap.get('mem_total_kb')} KB" if snap.get('mem_total_kb') else 'N/A'],
        ['Python', f"{snap.get('python')} (`{snap.get('python_executable')}`)"],
        ['ocrmypdf', (snap.get('versions') or {}).get('ocrmypdf')],
        ['nuqta-ocr', (snap.get('versions') or {}).get('nuqta-ocr')],
        ['waraqa', (snap.get('versions') or {}).get('waraqa')],
        ['ocrmypdf-nuqta', (snap.get('versions') or {}).get('ocrmypdf-nuqta')],
        ['llama.cpp `llama-mtmd-cli`', snap.get('llama_mtmd_cli') or 'not found'],
        ['waraqa binary', snap.get('waraqa_bin') or 'not found'],
        ['tesseract binary', snap.get('tesseract_bin') or 'not found'],
        ['pdftotext', snap.get('pdftotext_bin') or 'not found'],
        ['pdfinfo', snap.get('pdfinfo_bin') or 'not found'],
        ['Nuqta cache dir', snap.get('cache_dir')],
        ['Git HEAD', snap.get('git_head')],
        ['Git dirty at run', 'yes' if snap.get('git_dirty') else 'no'],
    ]
    lines.extend(markdown_table(['Item', 'Value'], env_rows).splitlines())
    lines.extend(['', '### Measurement convention', ''])
    lines.extend([
        '- Cold, routing, and DPI runs were fresh CLI processes run sequentially with `--jobs 1`; each was wrapped in `/usr/bin/time` for user/sys/peak RSS, and wall times in the main tables are the parent Python `time.perf_counter()` around the subprocess. Warm-loop iterations were in-process `ocrmypdf.ocr` calls inside one fresh Python process per experiment; their wall times are `perf_counter` around each call, and user/sys are `getrusage(SELF+CHILDREN)` deltas, with process totals from `/usr/bin/time`.',
        '- Plugin instrumentation is opt-in with `NUQTA_PROFILE=1` and writes JSON lines to `NUQTA_PROFILE_OUT`. It was off for requirement 1 and requirement 6, and on for the requirement 3 routing runs (the same runs used for requirement 2 stage times and requirements 4/5 outputs).',
        '- Exact command lines, environment overrides, and output redirect paths are in the CSV and in the appendix below. Commands show the actual PATH and environment values; stdout/stderr were captured to the files recorded in the CSV.',
        '',
    ])
    return lines


def report_req1(state: dict[str, Any]) -> list[str]:
    derived = compute_req1_derived(state)
    lines = [
        '## 1. Cold vs warm on `book/page_24.png`',
        '',
        f"Target: `{(state.get('req1') or {}).get('target')}`",
        '',
        '### 1(a) One page in a fresh process ×3',
        '',
    ]
    row_cold = []
    for rec in derived['cold']:
        m = rec.get('metrics') or {}
        row_cold.append([
            rec.get('name'),
            rec.get('exit_code'),
            fmt_num(rec.get('wall_s'), 3),
            fmt_num(rec.get('user_s'), 2),
            fmt_num(rec.get('sys_s'), 2),
            fmt_num(rec.get('maxrss_kb'), 0),
            fmt_num(rec.get('pdf_bytes'), 0),
            fmt_num(m.get('text_nonempty_lines'), 0),
        ])
    lines.extend(markdown_table(
        ['Run', 'Exit', 'Wall (s)', 'User (s)', 'Sys (s)', 'Peak RSS (KB)', 'PDF bytes', 'Non-empty lines'],
        row_cold,
    ).splitlines())
    lines.extend(['', '### 1(b)/(c) In-process loop process totals', ''])
    process_rows = []
    for label, rec, iters, extra in (
        ('1(b) same page ×10', derived['same'], derived['same_iters'], 'same'),
        ('1(c) 10 different pages (19–28)', derived['diff'], derived['diff_iters'], 'diff'),
    ):
        if not rec:
            continue
        sum_iter = sum(it['wall_s'] for it in iters)
        setup = rec.get('wall_s') - sum_iter if rec.get('wall_s') is not None else None
        process_rows.append([
            label,
            rec.get('exit_code'),
            fmt_num(rec.get('wall_s'), 3),
            fmt_num(rec.get('user_s'), 2),
            fmt_num(rec.get('sys_s'), 2),
            fmt_num(rec.get('maxrss_kb'), 0),
            len(iters),
            fmt_num(sum_iter, 3),
            fmt_num(setup, 3),
        ])
    lines.extend(markdown_table(
        ['Experiment', 'Exit', 'Process wall (s)', 'Process user (s)', 'Process sys (s)', 'Peak RSS (KB)', 'Iters', 'Sum iter wall (s)', 'Process wall − sum iter (s)'],
        process_rows,
    ).splitlines())
    lines.extend([
        '',
        'Per-iteration wall and CPU deltas (user/sys deltas are from `getrusage(RUSAGE_SELF) + getrusage(RUSAGE_CHILDREN)` around each `ocrmypdf.ocr` call; the peak RSS column is the internal `max(self, children)` value, while the process-level peak RSS above comes from `/usr/bin/time`):',
        '',
    ])
    iter_rows = []
    for exp_label, iters in (('1(b) same', derived['same_iters']), ('1(c) diff', derived['diff_iters'])):
        for it in iters:
            iter_rows.append([
                exp_label,
                it.get('index'),
                Path(it.get('input', '')).name,
                it.get('exit_code'),
                fmt_num(it.get('wall_s'), 3),
                fmt_num(it.get('user_delta_s'), 3),
                fmt_num(it.get('sys_delta_s'), 3),
                fmt_num(it.get('peak_maxrss_kb'), 0),
                fmt_num(it.get('output_bytes'), 0),
            ])
    lines.extend(markdown_table(
        ['Experiment', 'Iter', 'Page', 'Exit', 'Wall (s)', 'User Δ (s)', 'Sys Δ (s)', 'Internal peak RSS (KB)', 'PDF bytes'],
        iter_rows,
    ).splitlines())
    lines.extend(['', '### Implied fixed cost and per-page marginal cost', ''])
    cost_rows = [
        ['Cold fresh mean wall (n=3)', fmt_num(derived['cold_mean'], 3), 'mean of 1(a)'],
        ['Cold fresh median wall', fmt_num(derived['cold_median'], 3), 'median of 1(a)'],
        ['Warm same first iteration wall', fmt_num(derived['same_first'], 3), 'includes any first-call/plugin warmup'],
        ['Per-page marginal mean wall', fmt_num(derived['marginal_mean'], 3), '1(b) iterations 2–10 mean'],
        ['Per-page marginal median wall', fmt_num(derived['marginal_median'], 3), '1(b) iterations 2–10 median'],
        ['Implied fixed cost per fresh process', fmt_num(derived['fixed'], 3), 'cold fresh mean − per-page marginal mean'],
        ['Warm same process total wall', fmt_num((derived['same'] or {}).get('wall_s'), 3), 'external `/usr/bin/time`'],
        ['Warm same process setup/other wall', fmt_num(derived['same_setup_overhead'], 3), 'process wall − sum of 10 iteration walls'],
        ['Warm different-pages mean per page', fmt_num(derived['diff_mean'], 3), 'mean of 1(c) 10 iteration walls'],
        ['Warm different-pages process total wall', fmt_num((derived['diff'] or {}).get('wall_s'), 3), 'external `/usr/bin/time`'],
    ]
    lines.extend(markdown_table(['Quantity', 'Seconds', 'Basis'], cost_rows).splitlines())
    lines.extend([
        '',
        'The implied fixed cost above is the difference between a fresh single-page process and the steady-state in-process per-page marginal cost. The warm loop additionally reports its directly measured process setup/other time (process wall minus iteration walls).',
        '',
    ])
    return lines


def report_req2(state: dict[str, Any]) -> list[str]:
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    order = routing_state.get('order') or sorted(pages)
    escalated = [
        (rel, pages[rel]) for rel in order
        if pages.get(rel, {}).get('routing', {}).get('route') == 'escalated'
    ]
    lines = [
        '## 2. Per-stage breakdown — escalated path',
        '',
        'Instrumentation (`NUQTA_PROFILE=1`) records `time.perf_counter()` elapsed milliseconds around the plugin/OCRmyPDF stages. Only the escalated pages from requirement 3 are summarized here; the raw stage totals for every routed page are in the CSV.',
        '',
    ]
    stage_per_page: dict[str, dict[str, float]] = {}
    per_page_rows = []
    for rel, rec in escalated:
        stages = rec.get('stages') or {}
        vals: dict[str, float] = {}
        for stage in LEAF_STAGES:
            if stage in stages:
                vals[stage] = stages[stage]['total_ms']
        stage_per_page[rel] = vals
        leaf_sum = sum(vals.values())
        row = [rel, fmt_num(rec.get('wall_s'), 3)]
        for stage in REQUIRED_ESCALATED_STAGES:
            row.append(fmt_ms(vals.get(stage)))
        row.append(fmt_ms(leaf_sum))
        per_page_rows.append(row)
    lines.extend(markdown_table(
        ['Page', 'Wall (s)'] + [
            stage.replace('_', ' ') + ' (ms)' for stage in REQUIRED_ESCALATED_STAGES
        ] + ['All measured leaf stages sum (ms)'],
        per_page_rows,
    ).splitlines())
    lines.extend([
        '',
        'Per-stage summary across all escalated pages (`ms/stage/page` = summed stage ms divided by the number of escalated pages; `pdf_save` sums every `pikepdf.Pdf.save` call per page):',
        '',
    ])
    summary_rows = []
    grand_total = sum(sum(vals.values()) for vals in stage_per_page.values())
    for stage in LEAF_STAGES:
        totals = [stage_per_page.get(rel, {}).get(stage) for rel, _ in escalated]
        present = [v for v in totals if v is not None]
        if not present:
            continue
        total_ms = sum(present)
        mean_ms = total_ms / len(escalated) if escalated else None
        median_ms = statistics.median(present)
        event_count = sum(((pages[rel].get('stages') or {}).get(stage) or {}).get('count', 0) for rel, _ in escalated)
        share = (total_ms / grand_total * 100.0) if grand_total else None
        summary_rows.append([
            stage,
            f'{len(present)}/{len(escalated)}',
            event_count,
            fmt_ms(total_ms),
            fmt_ms(mean_ms),
            fmt_ms(median_ms),
            f'{share:.2f}%' if share is not None else 'N/A',
        ])
    lines.extend(markdown_table(
        ['Stage', 'Pages with stage', 'Events', 'Total ms', 'Mean ms/stage/page', 'Median ms/page', 'Share of measured leaf total'],
        summary_rows,
    ).splitlines())
    lines.extend([
        '',
        'Notes: `fast_reader` includes the Warqa page subprocess and parsing; `escalation_decision` is the routing gate including layout line-count detection; `model_invocation` is the whole Nuqta page read (line segmentation/model CLI calls), not just inference kernels; `text_layer_writing` covers hOCR build plus sidecar text write; `pdf_save` aggregates all pikepdf save calls (including a small untargeted save emitted before `input_triage`); `hocr_parsing`/`hocr_to_pdf_render` are the separate hOCR parse/render stages. Top-level nested timers (`page_preparation_total`, `pdf_finalize`, `pdf_postprocess`) are excluded to avoid double counting.',
        '',
    ])
    return lines


def report_req3(state: dict[str, Any]) -> list[str]:
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    order = routing_state.get('order') or sorted(pages)
    route_counts = Counter()
    reason_counts = Counter()
    reason_pages: dict[str, list[str]] = {}
    failures = []
    rows = []
    for rel in order:
        rec = pages.get(rel)
        if not rec:
            continue
        routing = rec.get('routing') or {}
        metrics = rec.get('metrics') or {}
        route = routing.get('route') or 'unknown'
        reasons = list(routing.get('reasons') or [])
        route_counts[route] += 1
        for reason in reasons:
            reason_counts[reason] += 1
            reason_pages.setdefault(reason, []).append(rel)
        if rec.get('exit_code') != 0:
            failures.append((rel, rec.get('exit_code'), rec.get('stderr_text', '')[-400:]))
        flags = ', '.join(metrics.get('plausibility_flags') or []) or 'ok'
        rows.append([
            rel,
            route,
            ', '.join(reasons) or '—',
            str(rec.get('image_dpi_arg')) if rec.get('image_dpi_arg') is not None else 'none (source has DPI)',
            routing.get('detected_line_count'),
            f"{routing.get('warqa_line_count')} / {routing.get('warqa_chars')}",
            fmt_num(rec.get('wall_s'), 3),
            fmt_num(rec.get('user_s'), 2),
            fmt_num(rec.get('sys_s'), 2),
            fmt_num(rec.get('maxrss_kb'), 0),
            rec.get('exit_code'),
            fmt_num(rec.get('pdf_bytes'), 0),
            fmt_num(metrics.get('text_nonspace_chars'), 0),
            fmt_num(metrics.get('text_nonempty_lines'), 0),
            flags,
        ])
    lines = [
        '## 3. Routing over all `data/` pages',
        '',
        f"Total image pages: **{len(order)}**. Route counts: " + ', '.join(
            f'**{route}**={count}' for route, count in sorted(route_counts.items())
        ) + '.',
        '',
    ]
    summary_rows = [
        ['fast', route_counts.get('fast', 0)],
        ['escalated', route_counts.get('escalated', 0)],
        ['error', route_counts.get('error', 0)],
        ['other/unknown', sum(v for k, v in route_counts.items() if k not in ('fast', 'escalated', 'error'))],
    ]
    lines.extend(markdown_table(['Route', 'Pages'], summary_rows).splitlines())
    lines.extend(['', 'Escalation reason counts (a page can contribute more than one reason):', ''])
    defined_reasons = [
        'low_text_volume', 'empty_text_on_inked_page', 'table_detected',
        'line_count_shortfall', 'waraqa_error',
    ]
    reason_rows = []
    for reason in defined_reasons + sorted(set(reason_counts) - set(defined_reasons)):
        if reason_counts.get(reason):
            reason_rows.append([reason, reason_counts[reason], ', '.join(reason_pages.get(reason, []))])
    if reason_rows:
        lines.extend(markdown_table(['Escalation reason', 'Pages', 'Pages list'], reason_rows).splitlines())
    else:
        lines.append('None.')
    lines.extend([
        '',
        'Per-page routing and run measurements (all runs: `--ocr-engine nuqta --nuqta-mode auto -l ara --output-type pdf --jobs 1 --quiet`; `--image-dpi 200` was added only when the source image had no DPI metadata, as shown):',
        '',
    ])
    lines.extend(markdown_table(
        ['Page', 'Route', 'Reasons', 'Image DPI arg', 'Detected lines', 'Warqa lines / chars', 'Wall (s)', 'User (s)', 'Sys (s)', 'Peak RSS (KB)', 'Exit', 'PDF bytes', 'Output nonspace chars', 'Output non-empty lines', 'Plausibility flags'],
        rows,
    ).splitlines())
    if failures:
        lines.extend(['', '### Routing run failures', ''])
        for rel, rc, tail in failures:
            lines.append(f"- `{rel}` exit={rc}: `{tail.strip()}`")
    lines.append('')
    return lines


def report_req4(state: dict[str, Any]) -> list[str]:
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    order = routing_state.get('order') or sorted(pages)
    lines = [
        '## 4. Fast-path plausibility',
        '',
        'Checks applied to every page that stayed on the fast Warqa path:',
        '',
        '- **Output non-empty:** `pdftotext -enc UTF-8` output contains at least one non-whitespace character.',
        '- **No obviously broken characters:** no U+FFFD replacement characters, no unassigned (`Cn`), private-use (`Co`), or surrogate (`Cs`) code points, no control characters other than newline/carriage-return/tab/form-feed, and no unexpected Unicode format characters (normal bidi control marks emitted by `pdftotext` are allowed).',
        '- **Line count in reasonable range:** `|(extracted non-empty lines) − (page line boxes from `nuqta.segment_page`)| <= max(2, 0.2 × detected_line_count)`.',
        '',
    ]
    fast_rows = []
    wrong = []
    other_flagged = []
    for rel in order:
        rec = pages.get(rel)
        if not rec:
            continue
        route = rec.get('routing', {}).get('route')
        m = rec.get('metrics') or {}
        if route != 'fast':
            if m.get('looks_wrong'):
                other_flagged.append((rel, route, m.get('plausibility_flags') or []))
            continue
        detected = rec.get('routing', {}).get('detected_line_count')
        nonempty = m.get('text_nonempty')
        broken_count = m.get('broken_char_count', 0)
        broken_detail = '; '.join(
            f"{item['char']} {item['reason']} ×{item['count']}"
            for item in (m.get('broken_char_issues') or [])
        ) or '—'
        verdict = 'looks right' if not m.get('looks_wrong') else 'WRONG: ' + ', '.join(m.get('plausibility_flags') or [])
        if m.get('looks_wrong'):
            wrong.append((rel, m.get('plausibility_flags') or [], m))
        fast_rows.append([
            rel,
            ('yes' if nonempty else 'no') + f" ({fmt_num(m.get('text_nonspace_chars'), 0)} nonspace chars)",
            f'{broken_count}' + (f' ({broken_detail})' if broken_count else ''),
            m.get('text_nonempty_lines'),
            detected,
            abs(m.get('text_line_diff')) if m.get('text_line_diff') is not None else None,
            fmt_num(m.get('text_line_tolerance'), 1),
            'yes' if m.get('text_line_count_ok') else 'no',
            verdict,
        ])
    lines.extend(markdown_table(
        ['Fast page', 'Non-empty output', 'Broken chars', 'Extracted non-empty lines', 'Detected line boxes', 'Abs diff', 'Tolerance', 'Within tolerance', 'Verdict'],
        fast_rows,
    ).splitlines())
    lines.extend(['', '**Fast pages that look wrong:** ' + ('none.' if not wrong else '')])
    if wrong:
        for rel, flags, metrics in wrong:
            lines.append(
                f"- `{rel}`: flags={', '.join(flags)}; "
                f"nonspace={metrics.get('text_nonspace_chars')}; "
                f"broken={metrics.get('broken_char_count')}; "
                f"lines={metrics.get('text_nonempty_lines')} vs detected={metrics.get('text_line_diff')} diff (tolerance {metrics.get('text_line_tolerance')})"
            )
    if other_flagged:
        lines.extend(['', 'For completeness, non-fast pages with plausibility flags:'])
        for rel, route, flags in other_flagged:
            lines.append(f"- `{rel}` ({route}): {', '.join(flags)}")
    lines.append('')
    return lines


def report_req5(state: dict[str, Any]) -> list[str]:
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    order = routing_state.get('order') or sorted(pages)
    tesseract_available = bool(routing_state.get('tesseract_available'))
    lines = [
        '## 5. Arabic diacritics in output',
        '',
        'Diacritics are code points U+064B–U+0652 plus U+0670. The share denominator is Arabic letters in the extracted text (Unicode category starting `L` whose Unicode name contains `ARABIC LETTER`). Text is extracted from each output PDF with `pdftotext -enc UTF-8`; a page with no Arabic letters has share N/A.',
        '',
    ]
    rows = []
    for rel in order:
        rec = pages.get(rel)
        if not rec:
            continue
        m = rec.get('metrics') or {}
        share = m.get('diacritic_share')
        row = [
            rel,
            rec.get('routing', {}).get('route'),
            fmt_num(m.get('arabic_letters'), 0),
            fmt_num(m.get('diacritics'), 0),
            f'{share * 100:.2f}%' if share is not None else 'N/A',
        ]
        if tesseract_available:
            t = rec.get('tesseract') or {}
            tshare = t.get('diacritic_share')
            row.extend([
                fmt_num(t.get('arabic_letters'), 0) if t.get('exit_code') == 0 else 'N/A',
                fmt_num(t.get('diacritics'), 0) if t.get('exit_code') == 0 else 'N/A',
                f'{tshare * 100:.2f}%' if tshare is not None else 'N/A',
            ])
        rows.append(row)
    headers = ['Page', 'Route', 'Arabic letters', 'Diacritics (U+064B–U+0652, U+0670)', 'Diacritics share']
    if tesseract_available:
        headers.extend(['Tesseract Arabic letters', 'Tesseract diacritics', 'Tesseract share'])
    lines.extend(markdown_table(headers, rows).splitlines())
    lines.append('')
    if not tesseract_available:
        lines.extend([
            '**Tesseract comparison:** N/A — `tesseract` is not installed / not on PATH on this machine (`shutil.which("tesseract")` returned nothing). No Tesseract run was performed and Tesseract was not installed.',
            '',
        ])
    else:
        lines.extend([
            f"**Tesseract comparison:** available at `{(state.get('meta') or {}).get('snapshot', {}).get('tesseract_bin') or 'tesseract'}`; per-page Tesseract counts use `tesseract <page> stdout -l ara`.",
            '',
        ])
    return lines


def report_req6(state: dict[str, Any]) -> list[str]:
    dpi_state = state.get('dpi') or {}
    lines = [
        '## 6. Image DPI on a no-DPI PNG',
        '',
    ]
    if dpi_state.get('skipped'):
        lines.extend(['No eligible no-DPI page was available; requirement 6 was skipped.', ''])
        return lines
    selection = dpi_state.get('selection') or {}
    chosen = dpi_state.get('chosen') or selection.get('chosen') or {}
    lines.extend([
        f"**Page chosen:** `{chosen.get('rel')}` — {selection.get('rule', '')} It was not forced to a particular file; the choice was made from the real requirement 3 results.",
        '',
    ])
    cands = selection.get('candidates') or []
    if cands:
        lines.extend(markdown_table(
            ['No-DPI candidate (successful, non-empty)', 'Req 3 wall (s)', 'Route', 'Detected lines', 'Nuqta model events'],
            [
                [c.get('rel'), fmt_num(c.get('wall_s'), 3), c.get('route'), c.get('detected_lines'), c.get('model_lines')]
                for c in cands
            ],
        ).splitlines())
        lines.append('')
    if selection.get('rejected'):
        lines.append('Rejected no-DPI candidates: ' + '; '.join(
            f"`{r.get('rel')}` ({r.get('reason')})" for r in selection['rejected']
        ) + '.')
        lines.append('')
    runs = dpi_state.get('runs') or {}
    noflag = runs.get('no_flag') or {}
    lines.extend([
        '### Default behaviour when the PNG has no DPI metadata (no `--image-dpi`)',
        '',
        f"Actual result: exit code **{noflag.get('exit_code')}**, wall **{fmt_num(noflag.get('wall_s'), 3)} s**, PDF produced: **{'yes' if noflag.get('pdf_exists') else 'no'}**. OCRmyPDF rejected the no-DPI input before OCR.",
        '',
    ])
    stderr_lines = (noflag.get('stderr_text') or '').splitlines()
    relevant = [
        line for line in stderr_lines
        if 'DpiError' in line or 'DPI' in line or 'dpi' in line or 'image-dpi' in line
    ]
    shown = relevant[-8:] if relevant else stderr_lines[-10:]
    if shown:
        lines.extend(['```text', *shown, '```', ''])
    variant_rows = []
    for key in ('no_flag', 'dpi_200', 'dpi_300'):
        rec = runs.get(key)
        if not rec:
            continue
        m = rec.get('metrics') or {}
        variant_rows.append([
            rec.get('variant_label') or key,
            rec.get('exit_code'),
            fmt_num(rec.get('wall_s'), 3),
            fmt_num(rec.get('user_s'), 2),
            fmt_num(rec.get('sys_s'), 2),
            fmt_num(rec.get('maxrss_kb'), 0),
            fmt_num(rec.get('pdf_bytes'), 0),
            fmt_num(m.get('text_chars'), 0),
            fmt_num(m.get('text_nonspace_chars'), 0),
            fmt_num(m.get('text_nonempty_lines'), 0),
            fmt_num(m.get('arabic_letters'), 0),
            fmt_num(m.get('diacritics'), 0),
            rec.get('pdf_page_size') or 'N/A',
        ])
    lines.extend(markdown_table(
        ['Variant', 'Exit', 'Wall (s)', 'User (s)', 'Sys (s)', 'Peak RSS (KB)', 'PDF bytes', 'Text chars (raw)', 'Nonspace chars', 'Non-empty lines', 'Arabic letters', 'Diacritics', 'PDF page size'],
        variant_rows,
    ).splitlines())
    lines.extend([
        '',
        '### Time and output-length differences (`--image-dpi 200` vs `--image-dpi 300`)',
        '',
    ])
    r200 = runs.get('dpi_200')
    r300 = runs.get('dpi_300')
    if r200 and r300:
        diff_rows = []
        metric_defs = [
            ('Wall time (s)', lambda r: r.get('wall_s'), 3),
            ('User CPU (s)', lambda r: r.get('user_s'), 2),
            ('Sys CPU (s)', lambda r: r.get('sys_s'), 2),
            ('Peak RSS (KB)', lambda r: r.get('maxrss_kb'), 0),
            ('PDF bytes', lambda r: r.get('pdf_bytes'), 0),
            ('Extracted text chars (raw)', lambda r: (r.get('metrics') or {}).get('text_chars'), 0),
            ('Nonspace chars', lambda r: (r.get('metrics') or {}).get('text_nonspace_chars'), 0),
            ('Non-empty lines', lambda r: (r.get('metrics') or {}).get('text_nonempty_lines'), 0),
            ('Arabic letters', lambda r: (r.get('metrics') or {}).get('arabic_letters'), 0),
            ('Diacritics', lambda r: (r.get('metrics') or {}).get('diacritics'), 0),
        ]
        for label, getter, digits in metric_defs:
            v200 = getter(r200)
            v300 = getter(r300)
            if v200 is None or v300 is None:
                diff_rows.append([label, fmt_num(v200, digits), fmt_num(v300, digits), 'N/A', 'N/A'])
                continue
            delta = v300 - v200
            pct = (delta / v200 * 100.0) if v200 else None
            if digits == 0:
                delta_s = f'{delta:+,.0f}'
            else:
                delta_s = f'{delta:+,.{digits}f}'
            diff_rows.append([
                label,
                fmt_num(v200, digits),
                fmt_num(v300, digits),
                delta_s,
                f'{pct:+.2f}%' if pct is not None else 'N/A',
            ])
        lines.extend(markdown_table(
            ['Metric', '`--image-dpi 200`', '`--image-dpi 300`', 'Delta (300 − 200)', 'Delta %'],
            diff_rows,
        ).splitlines())
    else:
        lines.append('One of the DPI 200/300 runs is missing; differences cannot be computed.')
    lines.extend([
        '',
        'The no-flag run fails without producing a PDF, so there is no successful time/output baseline for it; the table and differences above compare the two succeeding settings. Timing for these three runs had profiling off (same CLI defaults otherwise).',
        '',
    ])
    return lines


def collect_commands(state: dict[str, Any]) -> list[tuple[str, str]]:
    commands: list[tuple[str, str]] = []
    req1 = state.get('req1') or {}
    for rec in sorted(req1.get('cold') or [], key=lambda r: r.get('name', '')):
        if rec.get('command'):
            commands.append((f"1(a) {rec.get('name')}", rec['command']))
    if (req1.get('warm_same') or {}).get('command'):
        commands.append(('1(b) warm same worker process', req1['warm_same']['command']))
    if (req1.get('warm_diff') or {}).get('command'):
        commands.append(('1(c) warm diff worker process', req1['warm_diff']['command']))
    routing_state = state.get('routing') or {}
    pages = routing_state.get('pages') or {}
    for rel in routing_state.get('order') or sorted(pages):
        rec = pages.get(rel)
        if rec and rec.get('command'):
            commands.append((f'3 routing {rel}', rec['command']))
    dpi_runs = (state.get('dpi') or {}).get('runs') or {}
    for key in ('no_flag', 'dpi_200', 'dpi_300'):
        rec = dpi_runs.get(key)
        if rec and rec.get('command'):
            commands.append((f"6 DPI {rec.get('variant_label') or key}", rec['command']))
    return commands


def report_commands(state: dict[str, Any]) -> list[str]:
    lines = [
        '## Exact command lines',
        '',
        'Commands below are the argv actually executed (with environment assignments shown as a shell-equivalent prefix and the work-directory paths used). The harness redirected stdout/stderr to the files recorded in the CSV; the `/usr/bin/time` output went to each `-o` time file.',
        '',
    ]
    for label, command in collect_commands(state):
        lines.extend([f'### {label}', '', '```bash', command, '```', ''])
    return lines


def report_notes(state: dict[str, Any]) -> list[str]:
    lines = [
        '## Notes and limitations',
        '',
        '- All numbers come from real runs on this machine in this benchmark invocation; no stage was estimated. The per-process loop measurements use one process per experiment and record per-iteration `perf_counter` walls plus cumulative resource deltas.',
        '- Requirement 2 stage timings are from the requirement 3 escalated runs themselves; no escalated page was run twice for profiling. Faster Warqa pages also emitted stage events, but only the escalated path is summarized in the stage table (raw numbers for all pages are in the CSV).',
        '- A small `pdf_save` event with no target appears before `input_triage` (likely internal PDF creation); it is included in the per-page `pdf_save` totals rather than silently dropped.',
        '- Requirement 6 uses a no-DPI PNG selected from the requirement 3 runs by the stated rule; the no-flag variant fails in OCRmyPDF before OCR, so only the 200 and 300 variants yield time/output comparisons.',
        '- Tesseract is not installed on this machine, so requirement 5 reports N/A for Tesseract and does not install it.',
        '- No OCRmyPDF or plugin defaults, outputs, routing thresholds, or existing files were changed by the benchmark script. Plugin timing hooks are guarded by `NUQTA_PROFILE=1` and are inactive otherwise.',
        '',
    ]
    return lines


def generate_report(state: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    lines: list[str] = []
    lines.extend(report_environment(state))
    lines.extend(report_req1(state))
    lines.extend(report_req2(state))
    lines.extend(report_req3(state))
    lines.extend(report_req4(state))
    lines.extend(report_req5(state))
    lines.extend(report_req6(state))
    lines.extend(report_notes(state))
    lines.extend(report_commands(state))
    return '\n'.join(lines).rstrip() + '\n', build_csv_rows(state)


def write_report_files(state: dict[str, Any], out_dir: Path, timestamp: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_text, csv_rows = generate_report(state)
    md_path = out_dir / f'profile-{timestamp}.md'
    csv_path = out_dir / f'profile-{timestamp}.csv'
    md_path.write_text(md_text, encoding='utf-8')
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in csv_rows:
            clean = {column: ('' if row.get(column) is None else row.get(column)) for column in CSV_COLUMNS}
            writer.writerow(clean)
    return md_path, csv_path


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--work-dir', type=Path, default=None)
    parser.add_argument('--timestamp', default=None)
    parser.add_argument('--llama-bin-dir', type=Path, default=DEFAULT_LLAMA_BIN_DIR)
    parser.add_argument('--cache-dir', type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        '--page-timeout',
        type=float,
        default=None,
        help='optional per-page subprocess timeout in seconds (default: none)',
    )
    parser.add_argument('--resume', action='store_true', help='resume from existing state.json')
    parser.add_argument('--report-only', action='store_true', help='regenerate report from existing state.json')
    parser.add_argument('--internal-loop', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=['same', 'diff'], default='same', help=argparse.SUPPRESS)
    parser.add_argument('--pages', action='append', default=[], help=argparse.SUPPRESS)
    parser.add_argument('--output-dir', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--result-json', default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.internal_loop:
        if not args.output_dir or not args.result_json:
            raise SystemExit('--internal-loop requires --output-dir and --result-json')
        return run_internal_worker(args)

    timestamp = args.timestamp or timestamp_slug()
    work_dir = args.work_dir or (Path('/tmp/opencode') / f'profile-{timestamp}')
    state_path = work_dir / 'state.json'
    state: dict[str, Any] | None = None
    if state_path.is_file():
        if args.resume or args.report_only:
            state = load_json(state_path)
            timestamp = state.get('meta', {}).get('timestamp', timestamp)
            work_dir = Path(state.get('meta', {}).get('work_dir', str(work_dir)))
            state_path = work_dir / 'state.json'
            print(f'[main] resuming state from {state_path}', flush=True)
        else:
            raise SystemExit(
                f'{state_path} already exists; pass --resume to continue it or choose a new --work-dir'
            )
    elif args.report_only:
        raise SystemExit(f'--report-only needs existing state at {state_path}')

    if args.report_only:
        md_path, csv_path = write_report_files(state, args.out_dir, timestamp)
        print(f'[main] report: {md_path}', flush=True)
        print(f'[main] csv: {csv_path}', flush=True)
        return 0

    if state is None:
        work_dir.mkdir(parents=True, exist_ok=True)
        snapshot = system_snapshot(args)
        snapshot['timestamp'] = utc_now()
        state = {
            'meta': {
                'timestamp': timestamp,
                'started_at': utc_now(),
                'updated_at': utc_now(),
                'work_dir': str(work_dir),
                'out_dir': str(args.out_dir),
                'command_script': str(SCRIPT_PATH),
                'base_cli_args': BASE_CLI_ARGS,
                'time_format': TIME_FMT,
                'snapshot': snapshot,
            },
        }
        save_json_atomic(state_path, state)
    else:
        state['meta']['resumed_at'] = utc_now()
        state['meta']['updated_at'] = utc_now()

    print(
        f'[main] start timestamp={timestamp} work_dir={work_dir} '
        f'out_dir={args.out_dir} data_dir={args.data_dir}',
        flush=True,
    )
    try:
        run_requirement_1(args, state, work_dir, state_path)
        run_requirement_3(args, state, work_dir, state_path)
        run_requirement_6(args, state, work_dir, state_path)
    finally:
        state.setdefault('meta', {})['updated_at'] = utc_now()
        save_json_atomic(state_path, state)
    state['meta']['finished_at'] = utc_now()
    save_json_atomic(state_path, state)
    md_path, csv_path = write_report_files(state, args.out_dir, timestamp)
    print(f'[main] finished', flush=True)
    print(f'[main] report: {md_path}', flush=True)
    print(f'[main] csv: {csv_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
