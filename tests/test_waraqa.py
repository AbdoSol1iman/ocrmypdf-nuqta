from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from ocrmypdf.exceptions import MissingDependencyError
from PIL import Image

from ocrmypdf_nuqta import backend_waraqa
from ocrmypdf_nuqta.backend_waraqa import (
    WaraqaBackend,
    WaraqaError,
    clean_book_text,
)

FAKE_WARAQA = r'''
import json
import sys
from pathlib import Path

args = sys.argv[1:]
out = Path(args[args.index("-o") + 1])
image = next(Path(arg) for arg in args if arg.endswith(".png"))
assert "--page" in args
assert image.is_file()
if "--fail" in args:
    sys.stderr.write("model exploded\n")
    raise SystemExit(3)
pages = out / "pages"
pages.mkdir(parents=True, exist_ok=True)
if "--no-book" not in args:
    (out / "book.txt").write_text(
        "--- ص 1 ---\n" + "سطر أول\n--- ص ٢ ---\nسطر ثاني\n",
        encoding="utf-8",
    )
page = {
    "width": 400,
    "height": 500,
    "lines": [
        {"box": [10, 40, 300, 70], "text": "سطر ثاني", "role": "body", "reader": "waraqa"},
        {"box": [10, 10, 300, 35], "text": " سطر أول ", "role": "body", "reader": "waraqa"},
        {"box": [10, 80, 300, 90], "text": "   ", "role": "body", "reader": "waraqa"},
        {"box": [300, 100, 300, 120], "text": "مكسور", "role": "body", "reader": "waraqa"},
    ],
    "order": [1, 0, 2, 3],
    "assets": [
        {"label": "table", "score": 0.93, "box": [0, 0, 5, 5]},
        {"label": "picture", "score": 0.99, "box": [0, 0, 5, 5]},
        {"label": "table", "score": "0.41", "box": [0, 0, 5, 5]},
    ],
}
(pages / "p0001.json").write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
'''


@pytest.fixture
def fake_waraqa(tmp_path):
    script = tmp_path / 'fake_waraqa.py'
    script.write_text(FAKE_WARAQA, encoding='utf-8')
    image = tmp_path / 'page.png'
    Image.new('RGB', (400, 500), 'white').save(image)
    return script, image


def test_clean_book_text_strips_page_separators():
    raw = '--- ص 1 ---\nالسطر الأول\n--- ص ٢ ---\n\nالسطر الثاني\n--- صفحة 3 ---\n'
    assert clean_book_text(raw) == 'السطر الأول\n\nالسطر الثاني'
    assert clean_book_text('--- ص 1 ---\n') == ''
    assert clean_book_text('نص عادي') == 'نص عادي'


def test_read_page_uses_page_cli_and_reads_book_and_page_json(fake_waraqa):
    script, image = fake_waraqa
    backend = WaraqaBackend(command=[sys.executable, str(script)])
    page = backend.read_page(image)
    assert page.text == 'سطر أول\nسطر ثاني'
    assert page.width == 400 and page.height == 500
    assert page.line_count == 2
    assert [line.text for line in page.lines] == ['سطر أول', 'سطر ثاني']
    assert [line.bbox for line in page.lines] == [(10, 10, 300, 35), (10, 40, 300, 70)]
    assert all(line.ocr_engine == 'waraqa' for line in page.lines)
    assert page.table_scores == (0.93, 0.41)
    assert page.raw_line_count == 4
    assert page.elapsed >= 0


def test_read_many_has_the_same_result_interface(fake_waraqa):
    script, image = fake_waraqa
    backend = WaraqaBackend(command=[sys.executable, str(script)])
    results = backend.read_many([image, image], mode='bare', max_new_tokens=10)
    assert len(results) == 2
    assert all(result.pages[0].text.startswith('سطر أول') for result in results)
    assert all(result.mode == 'bare' for result in results)
    assert results[0].text.startswith('سطر أول')


def test_read_page_raises_on_cli_failure_with_stderr(fake_waraqa):
    script, image = fake_waraqa

    class FailingBackend(WaraqaBackend):
        def _command_line(self):
            return [sys.executable, str(script), '--fail']

    with pytest.raises(WaraqaError, match='model exploded'):
        FailingBackend().read_page(image)


def test_read_page_raises_when_book_txt_is_missing(fake_waraqa):
    script, image = fake_waraqa

    class NoBookBackend(WaraqaBackend):
        def _command_line(self):
            return [sys.executable, str(script), '--no-book']

    with pytest.raises(WaraqaError, match='book.txt'):
        NoBookBackend().read_page(image)


def test_missing_warqa_raises_install_hint(monkeypatch):
    monkeypatch.setattr(backend_waraqa, '_resolve_command', lambda: None)
    with pytest.raises(MissingDependencyError, match=r'waraqa==0\.1\.2'):
        backend_waraqa.ensure_available()
    with pytest.raises(MissingDependencyError, match=r'waraqa==0\.1\.2'):
        WaraqaBackend()._command_line()


def test_parse_box_clamps_and_rejects_degenerate_boxes():
    assert backend_waraqa._parse_box([-5, -2, 50, 60], 40, 50) == (0, 0, 40, 50)
    assert backend_waraqa._parse_box([10, 10, 10, 20], 40, 50) is None
    assert backend_waraqa._parse_box([1, 2, 3], 40, 50) is None
    assert backend_waraqa._parse_box(None, 40, 50) is None


def test_hf_offline_env_set_only_when_models_are_cached(monkeypatch, tmp_path):
    cache_dir = tmp_path / 'hub'
    monkeypatch.setenv('HF_HUB_CACHE', str(cache_dir))
    monkeypatch.delenv('HF_HUB_OFFLINE', raising=False)
    monkeypatch.delenv('HF_HUB_DISABLE_TELEMETRY', raising=False)

    backend = WaraqaBackend()
    missing_env = backend._subprocess_env()
    assert 'HF_HUB_OFFLINE' not in missing_env
    assert 'HF_HUB_DISABLE_TELEMETRY' not in missing_env

    # Populate refs/main and all required model files in the fake local cache.
    repo_dir = cache_dir / 'models--ieasybooks-org--waraqa'
    rev = 'deadbeef'
    (repo_dir / 'refs').mkdir(parents=True)
    (repo_dir / 'refs' / 'main').write_text(rev, encoding='utf-8')
    snap_dir = repo_dir / 'snapshots' / rev
    for rel in (
        'models/v1.onnx',
        'book/lines.onnx',
        'book/layout.onnx',
        'book/couplets.onnx',
        'book/english.onnx',
    ):
        target = snap_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'ok')

    cached_env = backend._subprocess_env()
    assert cached_env['HF_HUB_OFFLINE'] == '1'
    assert cached_env['HF_HUB_DISABLE_TELEMETRY'] == '1'

    # Removing one required file must leave the subprocess online.
    (snap_dir / 'book/layout.onnx').unlink()
    incomplete_env = backend._subprocess_env()
    assert 'HF_HUB_OFFLINE' not in incomplete_env
    assert 'HF_HUB_DISABLE_TELEMETRY' not in incomplete_env
