#!/usr/bin/env python3
"""Repeatable OCR benchmark over N consecutive pages of a PDF.

Runs OCRmyPDF page-by-page over ``[start_page, start_page + count - 1]``,
times each page independently with ``time.perf_counter()``, and prints:
- per-page table (wall, user CPU, sys CPU, peak RSS, exit code)
- first page separately from pages 2..N
- total and mean per page across all N pages
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TIME_BIN = '/usr/bin/time'
TIME_FMT = (
    'BENCH_WALL=%e BENCH_USER=%U BENCH_SYS=%S '
    'BENCH_MAXRSS_KB=%M BENCH_EXIT=%x'
)
TIME_RE = re.compile(r'BENCH_(\w+)=([^\s]+)')


def _parse_time(path: Path) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    if not path.is_file():
        return out
    for key, val in TIME_RE.findall(path.read_text(encoding='utf-8', errors='replace')):
        if key in ('WALL', 'USER', 'SYS'):
            out[key.lower()] = float(val)
        elif key in ('MAXRSS_KB', 'EXIT'):
            out[key.lower()] = int(val)
    return out


def _load_avg() -> str:
    try:
        return subprocess.check_output(['uptime'], text=True).strip()
    except Exception:
        return 'unknown'


def _default_ocrmypdf() -> str:
    sibling = Path(sys.executable).with_name('ocrmypdf')
    if sibling.is_file():
        return str(sibling)
    repo_venv = Path(__file__).resolve().parent / '.venv' / 'bin' / 'ocrmypdf'
    if repo_venv.is_file():
        return str(repo_venv)
    return 'ocrmypdf'


def main() -> int:
    parser = argparse.ArgumentParser(description='Time OCRmyPDF page-by-page over N consecutive PDF pages.')
    parser.add_argument('pdf', type=Path, help='Path to input PDF')
    parser.add_argument('-n', '--pages', type=int, default=10, help='Number of consecutive pages (default: 10)')
    parser.add_argument('--start-page', type=int, default=1, help='1-based first page number (default: 1)')
    parser.add_argument('--mode', default='auto', choices=['auto', 'fast', 'accurate'], help='Nuqta mode (default: auto)')
    parser.add_argument('--lang', default='ara', help='Language flag -l (default: ara)')
    parser.add_argument('--force-ocr', action='store_true', help='Pass --force-ocr (for PDFs with existing text)')
    parser.add_argument('--ocrmypdf', default=_default_ocrmypdf(), help='Path to ocrmypdf executable')
    parser.add_argument('--label', default='run', help='Label printed in the header')
    parser.add_argument('--json-out', type=Path, default=None, help='Optional path to write raw JSON results')
    args = parser.parse_args()

    pdf = args.pdf.resolve()
    if not pdf.is_file():
        print(f'Error: PDF not found: {pdf}', file=sys.stderr)
        return 2
    if args.pages < 1 or args.start_page < 1:
        print('Error: --pages and --start-page must be >= 1', file=sys.stderr)
        return 2

    page_nums = list(range(args.start_page, args.start_page + args.pages))
    load_before = _load_avg()
    env = os.environ.copy()
    env.pop('NUQTA_PROFILE', None)
    env.pop('NUQTA_PROFILE_OUT', None)

    rows: list[dict] = []
    use_time = Path(TIME_BIN).is_file()
    with tempfile.TemporaryDirectory(prefix='bench-ocr-') as tmp:
        tmp_dir = Path(tmp)
        for pnum in page_nums:
            out_pdf = tmp_dir / f'page_{pnum}.pdf'
            time_file = tmp_dir / f'page_{pnum}.time'
            err_file = tmp_dir / f'page_{pnum}.stderr'
            ocrmypdf_cmd = [
                args.ocrmypdf,
                '--ocr-engine', 'nuqta',
                '--nuqta-mode', args.mode,
                '-l', args.lang,
                '--output-type', 'pdf',
                '--jobs', '1',
                '--quiet',
                '--pages', str(pnum),
            ]
            if args.force_ocr:
                ocrmypdf_cmd.extend(['--force-ocr', '--tagged-pdf-mode', 'ignore'])
            ocrmypdf_cmd.extend([str(pdf), str(out_pdf)])
            cmd = (
                [TIME_BIN, '-f', TIME_FMT, '-o', str(time_file), *ocrmypdf_cmd]
                if use_time
                else ocrmypdf_cmd
            )
            t0 = time.perf_counter()
            with open(err_file, 'w', encoding='utf-8') as ef:
                proc = subprocess.run(cmd, env=env, stdout=ef, stderr=ef, check=False)
            wall_s = time.perf_counter() - t0
            tinfo = _parse_time(time_file) if use_time else {}
            rows.append({
                'page': pnum,
                'exit': proc.returncode,
                'wall_s': round(wall_s, 3),
                'user_s': tinfo.get('user'),
                'sys_s': tinfo.get('sys'),
                'maxrss_kb': tinfo.get('maxrss_kb'),
                'pdf_bytes': out_pdf.stat().st_size if out_pdf.is_file() else None,
                'stderr_tail': err_file.read_text(encoding='utf-8', errors='replace').strip()[-300:],
            })

    load_after = _load_avg()
    walls = [r['wall_s'] for r in rows]
    total_s = sum(walls)
    mean_s = statistics.mean(walls)
    first = rows[0]
    rest = rows[1:]
    rest_walls = [r['wall_s'] for r in rest]
    rest_total_s = sum(rest_walls) if rest_walls else 0.0
    rest_mean_s = statistics.mean(rest_walls) if rest_walls else None

    print(f'=== bench_ocr [{args.label}] ===')
    print(f'PDF: {pdf.name} (pages {page_nums[0]}..{page_nums[-1]}, n={len(rows)}, mode={args.mode}, force_ocr={args.force_ocr})')
    print(f'Load before: {load_before}')
    print(f'Load after:  {load_after}')
    print()
    print(f'{"Page":>6} | {"Exit":>4} | {"Wall (s)":>9} | {"User (s)":>9} | {"Sys (s)":>8} | {"RSS (KB)":>10} | {"PDF bytes":>10}')
    print('-' * 72)
    for r in rows:
        user_str = f'{r["user_s"]:9.2f}' if r['user_s'] is not None else f'{"-":>9}'
        sys_str = f'{r["sys_s"]:8.2f}' if r['sys_s'] is not None else f'{"-":>8}'
        rss_str = f'{r["maxrss_kb"]:10,}' if r['maxrss_kb'] is not None else f'{"-":>10}'
        bytes_str = f'{r["pdf_bytes"]:10,}' if r['pdf_bytes'] is not None else f'{"-":>10}'
        print(f'{r["page"]:>6} | {r["exit"]:>4} | {r["wall_s"]:>9.3f} | {user_str} | {sys_str} | {rss_str} | {bytes_str}')
    print('-' * 72)
    print(f'First page (p{first["page"]}): {first["wall_s"]:.3f} s')
    if rest_mean_s is not None:
        print(f'Rest (p{rest[0]["page"]}..p{rest[-1]["page"]}, n={len(rest)}): total={rest_total_s:.3f} s, mean={rest_mean_s:.3f} s')
    print(f'All pages (n={len(rows)}): total={total_s:.3f} s, mean={mean_s:.3f} s')

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    'label': args.label,
                    'pdf': str(pdf),
                    'start_page': args.start_page,
                    'pages': args.pages,
                    'mode': args.mode,
                    'force_ocr': args.force_ocr,
                    'load_before': load_before,
                    'load_after': load_after,
                    'rows': rows,
                    'total_s': round(total_s, 3),
                    'mean_s': round(mean_s, 3),
                    'first_page_s': first['wall_s'],
                    'rest_total_s': round(rest_total_s, 3),
                    'rest_mean_s': round(rest_mean_s, 3) if rest_mean_s is not None else None,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding='utf-8',
        )
    return 0 if all(r['exit'] == 0 for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
