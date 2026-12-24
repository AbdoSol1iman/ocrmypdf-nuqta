from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import ocrmypdf
import pytest
from nuqta import Line, LinePage, LineResult
from ocrmypdf.cli import get_options_and_plugins
from ocrmypdf.exceptions import MissingDependencyError
from PIL import Image, ImageDraw

import ocrmypdf_nuqta as plugin
from ocrmypdf_nuqta import backend_waraqa, routing
from ocrmypdf_nuqta.backend_waraqa import WaraqaLine, WaraqaPage

XHTML = '{http://www.w3.org/1999/xhtml}'


@pytest.fixture(autouse=True)
def clear_state():
    plugin._MODELS.clear()
    plugin._WARAQA_BACKENDS.clear()
    plugin._reset_run_state()
    yield
    plugin._MODELS.clear()
    plugin._WARAQA_BACKENDS.clear()
    plugin._reset_run_state()


def options(**overrides):
    base = {
        'ocr_engine': 'auto',
        'jobs': 0,
        'nuqta': plugin.NuqtaOptions(enabled=True),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def page_image(path: Path) -> None:
    image = Image.new('RGB', (600, 800), 'white')
    draw = ImageDraw.Draw(image)
    for y in (100, 200, 300):
        for x in range(80, 520, 20):
            draw.rectangle((x, y, x + 8, y + 30), fill='black')
    image.save(path, dpi=(300, 300))


def normal_page() -> WaraqaPage:
    lines = tuple(
        WaraqaLine('سطر عربي عادي طويل', (10, 10 + 40 * i, 580, 35 + 40 * i))
        for i in range(3)
    )
    return WaraqaPage(
        text='سطر عربي عادي طويل بما يكفي لعدم إثارة أي قاعدة\n' * 3,
        lines=lines,
        table_scores=(),
        width=600,
        height=800,
        dpi=300,
    )


def table_page() -> WaraqaPage:
    page = normal_page()
    return WaraqaPage(
        text=page.text,
        lines=page.lines,
        table_scores=(0.98,),
        width=page.width,
        height=page.height,
        dpi=page.dpi,
    )


def empty_page() -> WaraqaPage:
    return WaraqaPage(
        text='',
        lines=(),
        table_scores=(),
        width=600,
        height=800,
        dpi=300,
    )


class FakeWaraqaBackend:
    name = 'waraqa'

    def __init__(self, page_or_pages, error=None):
        self._page_or_pages = page_or_pages
        self._error = error
        self.calls: list[str] = []

    def read_page(self, input_file):
        self.calls.append(str(input_file))
        if self._error is not None:
            raise self._error
        if callable(self._page_or_pages):
            return self._page_or_pages(Path(input_file))
        return self._page_or_pages


def nuqta_result(text: str) -> LineResult:
    lines = [Line(text, (10, 10, 580, 40))] if text else []
    return LineResult(
        pages=[LinePage(text=text, lines=lines, width=600, height=800, dpi=300)],
        mode='as-written',
    )


def hocr_lines(path: Path) -> list[ET.Element]:
    root = ET.fromstring(path.read_text(encoding='utf-8'))
    return root.findall(f'.//{XHTML}span[@class="ocr_line"]')


def hocr_system(path: Path) -> str:
    root = ET.fromstring(path.read_text(encoding='utf-8'))
    meta = root.find(f'.//{XHTML}meta[@name="ocr-system"]')
    assert meta is not None
    return meta.get('content', '')


def last_summary(stderr: str) -> str:
    lines = [line for line in stderr.strip().splitlines() if line.strip()]
    assert lines
    return lines[-1]


def test_modes_default_and_cli_choices():
    assert plugin.NuqtaOptions().mode == 'auto'
    for mode in ('auto', 'fast', 'accurate'):
        opts, _ = get_options_and_plugins(
            ['--nuqta-mode', mode, 'in.pdf', 'out.pdf']
        )
        assert opts.nuqta.mode == mode
    with pytest.raises(Exception):
        plugin.NuqtaOptions(mode='hybrid')
    with pytest.raises(Exception):
        plugin.NuqtaOptions(mode='nuqta')
    with pytest.raises(SystemExit):
        get_options_and_plugins(['--nuqta-mode', 'bogus', 'in.pdf', 'out.pdf'])


def test_check_options_modes_require_right_engines(monkeypatch):
    monkeypatch.setattr(
        plugin.backend_waraqa,
        'ensure_available',
        lambda: (_ for _ in ()).throw(MissingDependencyError('need waraqa')),
    )
    for mode in ('auto', 'fast'):
        with pytest.raises(MissingDependencyError, match='need waraqa'):
            plugin.check_options(
                options(nuqta=plugin.NuqtaOptions(enabled=True, mode=mode))
            )
    # accurate never needs Warqa
    plugin.check_options(
        options(nuqta=plugin.NuqtaOptions(enabled=True, mode='accurate'))
    )

    # fast never validates Nuqta's device/backend
    monkeypatch.setattr(plugin.backend_waraqa, 'ensure_available', lambda: None)
    monkeypatch.setitem(plugin.sys.modules, 'torch', None)
    opts = options(
        jobs=4,
        nuqta=plugin.NuqtaOptions(
            enabled=True, mode='fast', device='cuda', backend='vllm'
        ),
    )
    plugin.check_options(opts)
    assert opts.jobs == 1


def test_auto_normal_text_page_stays_on_warqa(tmp_path, monkeypatch, capsys):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    backend = FakeWaraqaBackend(normal_page())
    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(
        plugin,
        '_load_ocr',
        lambda opts: (_ for _ in ()).throw(AssertionError('Nuqta must not load')),
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    hocr_path, text_path = tmp_path / 'page.hocr', tmp_path / 'page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)

    lines = hocr_lines(hocr_path)
    assert len(lines) == 3
    assert [line.get('ocr-engine') for line in lines] == ['waraqa'] * 3
    assert 'page-engine=waraqa' in hocr_system(hocr_path)
    assert text_path.read_text(encoding='utf-8') == normal_page().text + '\n'
    assert last_summary(capsys.readouterr().err) == (
        'nuqta routing summary: pages=1 fast=1 escalated=0 errors=0 reasons=none'
    )
    assert 'pages=page:waraqa' in plugin.NuqtaOcrEngine.creator_tag(opts)


def test_auto_mocked_empty_warqa_escalates_to_nuqta(tmp_path, monkeypatch, capsys):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    backend = FakeWaraqaBackend(empty_page())
    nuqta_calls = []

    def fake_nuqta(input_file, opts):
        nuqta_calls.append(input_file)
        return nuqta_result('نص نُقطة للصفحة')

    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(plugin, '_read_full_nuqta', fake_nuqta)
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 4)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.08)

    hocr_path, text_path = tmp_path / 'page.hocr', tmp_path / 'page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)

    assert len(nuqta_calls) == 1
    lines = hocr_lines(hocr_path)
    assert [line.get('ocr-engine') for line in lines] == ['nuqta']
    assert 'page-engine=nuqta' in hocr_system(hocr_path)
    assert text_path.read_text(encoding='utf-8') == 'نص نُقطة للصفحة\n'
    summary = last_summary(capsys.readouterr().err)
    assert 'pages=1' in summary
    assert 'escalated=1' in summary
    assert 'low_text_volume:1' in summary
    assert 'empty_text_on_inked_page:1' in summary
    assert 'line_count_shortfall:1' in summary
    tag = plugin.NuqtaOcrEngine.creator_tag(opts)
    assert 'pages=page:nuqta(escalated:' in tag
    assert 'empty_text_on_inked_page' in tag


def test_auto_table_page_goes_straight_to_nuqta(tmp_path, monkeypatch, capsys):
    image_path = tmp_path / 'table_page.png'
    page_image(image_path)
    backend = FakeWaraqaBackend(table_page())
    nuqta_calls = []

    def fake_nuqta(input_file, opts):
        nuqta_calls.append(input_file)
        return nuqta_result('جدول نُقطة')

    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(plugin, '_read_full_nuqta', fake_nuqta)
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    hocr_path, text_path = tmp_path / 'table_page.hocr', tmp_path / 'table_page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)

    assert len(nuqta_calls) == 1
    assert [line.get('ocr-engine') for line in hocr_lines(hocr_path)] == ['nuqta']
    assert text_path.read_text(encoding='utf-8') == 'جدول نُقطة\n'
    summary = last_summary(capsys.readouterr().err)
    assert 'escalated=1' in summary
    assert 'table_detected:1' in summary
    assert 'pages=table_page:nuqta(escalated:table_detected)' in plugin.NuqtaOcrEngine.creator_tag(opts)


def test_auto_warqa_failure_escalates_with_named_reason(tmp_path, monkeypatch, capsys):
    image_path = tmp_path / 'broken.png'
    page_image(image_path)
    backend = FakeWaraqaBackend(None, error=RuntimeError('warqa crashed'))
    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(
        plugin,
        '_read_full_nuqta',
        lambda input_file, opts: nuqta_result('نص احتياطي'),
    )
    hocr_path, text_path = tmp_path / 'broken.hocr', tmp_path / 'broken.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)
    assert text_path.read_text(encoding='utf-8') == 'نص احتياطي\n'
    summary = last_summary(capsys.readouterr().err)
    assert 'escalated=1' in summary
    assert 'waraqa_error:1' in summary


def test_fast_mode_uses_warqa_only_and_never_loads_nuqta(tmp_path, monkeypatch, capsys):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    backend = FakeWaraqaBackend(normal_page())
    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(
        plugin,
        '_load_ocr',
        lambda opts: (_ for _ in ()).throw(AssertionError('Nuqta must not load')),
    )
    hocr_path, text_path = tmp_path / 'page.hocr', tmp_path / 'page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='fast'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)
    assert [line.get('ocr-engine') for line in hocr_lines(hocr_path)] == ['waraqa'] * 3
    summary = last_summary(capsys.readouterr().err)
    assert 'pages=1 fast=1 escalated=0' in summary


def test_fast_mode_empty_inked_page_fails_at_end_of_document(
    tmp_path, monkeypatch, capsys
):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    backend = FakeWaraqaBackend(empty_page())
    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)
    hocr_path, text_path = tmp_path / 'page.hocr', tmp_path / 'page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='fast'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)
    assert 'errors=1' in last_summary(capsys.readouterr().err)
    with pytest.raises(plugin.EmptyPageError, match='all 1 page'):
        plugin.NuqtaOcrEngine.creator_tag(opts)


def test_accurate_mode_uses_nuqta_only(tmp_path, monkeypatch, capsys):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    monkeypatch.setattr(
        plugin,
        '_load_waraqa_backend',
        lambda opts: (_ for _ in ()).throw(AssertionError('Warqa must not load')),
    )
    monkeypatch.setattr(
        plugin,
        '_read_full_nuqta',
        lambda input_file, opts: nuqta_result('نص دقيق'),
    )
    hocr_path, text_path = tmp_path / 'page.hocr', tmp_path / 'page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='accurate'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)
    assert [line.get('ocr-engine') for line in hocr_lines(hocr_path)] == ['nuqta']
    summary = last_summary(capsys.readouterr().err)
    assert 'pages=1 fast=0 escalated=0 errors=0 reasons=none' in summary
    assert 'pages=page:nuqta' in plugin.NuqtaOcrEngine.creator_tag(opts)


def test_auto_empty_nuqta_after_escalation_fails_at_end_of_document(
    tmp_path, monkeypatch, capsys
):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    monkeypatch.setattr(
        plugin, '_load_waraqa_backend', lambda opts: FakeWaraqaBackend(empty_page())
    )
    monkeypatch.setattr(
        plugin, '_read_full_nuqta', lambda input_file, opts: nuqta_result('')
    )
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.07)
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    hocr_path, text_path = tmp_path / 'page.hocr', tmp_path / 'page.txt'
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    plugin.NuqtaOcrEngine.generate_hocr(image_path, hocr_path, text_path, opts)
    assert 'errors=1' in last_summary(capsys.readouterr().err)
    with pytest.raises(plugin.EmptyPageError, match='all 1 page'):
        plugin.NuqtaOcrEngine.creator_tag(opts)


def test_run_summary_and_pdf_metadata_accumulate_per_page(
    tmp_path, monkeypatch, capsys
):
    pages = {'page1.png': normal_page(), 'page2.png': table_page()}
    backend = FakeWaraqaBackend(lambda path: pages[path.name])
    monkeypatch.setattr(plugin, '_load_waraqa_backend', lambda opts: backend)
    monkeypatch.setattr(
        plugin,
        '_read_full_nuqta',
        lambda input_file, opts: nuqta_result('صفحة جدول'),
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    for name in ('page1.png', 'page2.png'):
        image_path = tmp_path / name
        page_image(image_path)
        plugin.NuqtaOcrEngine.generate_hocr(
            image_path,
            tmp_path / f'{name}.hocr',
            tmp_path / f'{name}.txt',
            opts,
        )

    summary = last_summary(capsys.readouterr().err)
    assert summary == (
        'nuqta routing summary: pages=2 fast=1 escalated=1 errors=0 '
        'reasons=table_detected:1'
    )
    tag = plugin.NuqtaOcrEngine.creator_tag(opts)
    assert 'pages=page1:waraqa,page2:nuqta(escalated:table_detected)' in tag
    assert '\n' not in tag


def _make_multipage_pdf(path: Path, count: int) -> None:
    images = []
    for _ in range(count):
        image = Image.new('RGB', (600, 800), 'white')
        draw = ImageDraw.Draw(image)
        for y in (100, 200, 300):
            for x in range(80, 520, 20):
                draw.rectangle((x, y, x + 8, y + 30), fill='black')
        images.append(image)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        resolution=200.0,
    )


def test_partial_empty_document_warns_once_and_keeps_exit_code_zero(
    tmp_path, monkeypatch, caplog
):
    input_pdf = tmp_path / 'partial.pdf'
    output_pdf = tmp_path / 'out.pdf'
    _make_multipage_pdf(input_pdf, 3)

    page_map = {
        '000001_ocr.png': normal_page(),
        '000002_ocr.png': empty_page(),
        '000003_ocr.png': normal_page(),
    }
    monkeypatch.setattr(backend_waraqa, 'ensure_available', lambda: None)
    monkeypatch.setattr(
        plugin,
        '_load_waraqa_backend',
        lambda opts: FakeWaraqaBackend(lambda path: page_map[Path(path).name]),
    )
    monkeypatch.setattr(
        plugin,
        '_read_full_nuqta',
        lambda input_file, opts: nuqta_result(''),
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    with caplog.at_level(logging.WARNING):
        exit_code = ocrmypdf.ocr(
            input_pdf,
            output_pdf,
            ocr_engine='nuqta',
            nuqta_mode='auto',
            language=['ara'],
            output_type='pdf',
            jobs=1,
            progress_bar=False,
        )

    assert exit_code == ocrmypdf.ExitCode.ok
    assert output_pdf.is_file()
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name == 'ocrmypdf_nuqta'
    ]
    assert len(warnings) == 1
    assert '1 of 3 pages' in warnings[0]
    assert 'engine: nuqta=1' in warnings[0]
    assert 'no Arabic on the page' in warnings[0]
    assert 'engine returned nothing' in warnings[0]


def test_all_empty_document_fails_loudly_without_writing_pdf(
    tmp_path, monkeypatch, caplog
):
    input_pdf = tmp_path / 'all_empty.pdf'
    output_pdf = tmp_path / 'out.pdf'
    _make_multipage_pdf(input_pdf, 3)

    monkeypatch.setattr(backend_waraqa, 'ensure_available', lambda: None)
    monkeypatch.setattr(
        plugin,
        '_load_waraqa_backend',
        lambda opts: FakeWaraqaBackend(empty_page()),
    )
    monkeypatch.setattr(
        plugin,
        '_read_full_nuqta',
        lambda input_file, opts: nuqta_result(''),
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(plugin.EmptyPageError) as exc_info:
            ocrmypdf.ocr(
                input_pdf,
                output_pdf,
                ocr_engine='nuqta',
                nuqta_mode='auto',
                language=['ara'],
                output_type='pdf',
                jobs=1,
                progress_bar=False,
            )

    message = str(exc_info.value)
    assert 'all 3 pages' in message
    assert 'engine: nuqta=3' in message
    assert 'no Arabic on the page' in message
    assert 'engine returned nothing' in message
    assert 'refusing to write an empty PDF' in message
    assert not output_pdf.exists()
    empty_warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.name == 'ocrmypdf_nuqta'
        and 'produced no text' in record.getMessage()
    ]
    assert empty_warnings == []


def test_auto_empty_warqa_then_nuqta_success_keeps_empty_counter_zero(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'page.png'
    page_image(image_path)
    monkeypatch.setattr(
        plugin, '_load_waraqa_backend', lambda opts: FakeWaraqaBackend(empty_page())
    )
    monkeypatch.setattr(
        plugin, '_read_full_nuqta', lambda input_file, opts: nuqta_result('نص ناجح')
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.08)

    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    plugin.NuqtaOcrEngine.generate_hocr(
        image_path, tmp_path / 'page.hocr', tmp_path / 'page.txt', opts
    )
    assert plugin._RUN_STATS.pages == 1
    assert plugin._RUN_STATS.escalated == 1
    assert plugin._EMPTY_PAGES == 0
    assert plugin._EMPTY_ENGINES == {}


def test_reset_runs_before_validate_preserving_expected_pages(
    tmp_path, monkeypatch
):
    input_pdf = tmp_path / 'two.pdf'
    output_pdf = tmp_path / 'out.pdf'
    _make_multipage_pdf(input_pdf, 2)

    seen_in_generate: list[int | None] = []
    reset_calls: list[int] = []
    orig_reset = plugin._reset_run_state
    orig_generate = plugin._generate_hocr_fast

    def tracked_reset():
        reset_calls.append(1)
        return orig_reset()

    def tracked_fast(inp, out_hocr, out_text, opts):
        seen_in_generate.append(plugin._EXPECTED_PAGES)
        return orig_generate(inp, out_hocr, out_text, opts)

    monkeypatch.setattr(plugin, '_reset_run_state', tracked_reset)
    monkeypatch.setattr(plugin, '_generate_hocr_fast', tracked_fast)
    monkeypatch.setattr(backend_waraqa, 'ensure_available', lambda: None)
    monkeypatch.setattr(
        plugin, '_load_waraqa_backend', lambda opts: FakeWaraqaBackend(normal_page())
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    exit_code = ocrmypdf.ocr(
        input_pdf,
        output_pdf,
        ocr_engine='nuqta',
        nuqta_mode='fast',
        language=['ara'],
        output_type='pdf',
        jobs=1,
        progress_bar=False,
    )
    assert exit_code == ocrmypdf.ExitCode.ok
    assert len(reset_calls) == 1
    assert seen_in_generate == [2, 2]
    assert plugin._EXPECTED_PAGES == 2


def test_fast_mode_partial_empty_reports_waraqa_engine_name(
    tmp_path, monkeypatch, caplog
):
    input_pdf = tmp_path / 'fast_partial.pdf'
    output_pdf = tmp_path / 'out.pdf'
    _make_multipage_pdf(input_pdf, 2)

    page_map = {
        '000001_ocr.png': normal_page(),
        '000002_ocr.png': empty_page(),
    }
    monkeypatch.setattr(backend_waraqa, 'ensure_available', lambda: None)
    monkeypatch.setattr(
        plugin,
        '_load_waraqa_backend',
        lambda opts: FakeWaraqaBackend(lambda path: page_map[Path(path).name]),
    )
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    with caplog.at_level(logging.WARNING):
        exit_code = ocrmypdf.ocr(
            input_pdf,
            output_pdf,
            ocr_engine='nuqta',
            nuqta_mode='fast',
            language=['ara'],
            output_type='pdf',
            jobs=1,
            progress_bar=False,
        )

    assert exit_code == ocrmypdf.ExitCode.ok
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name == 'ocrmypdf_nuqta'
    ]
    assert len(warnings) == 1
    assert '1 of 2 pages' in warnings[0]
    assert 'engine: waraqa=1' in warnings[0]


def test_auto_escalation_backend_load_failure_is_counted_with_reason(
    tmp_path, monkeypatch, capsys
):
    image_path = tmp_path / 'table.png'
    page_image(image_path)
    monkeypatch.setattr(
        plugin, '_load_waraqa_backend', lambda opts: FakeWaraqaBackend(table_page())
    )
    monkeypatch.setattr(
        plugin,
        '_load_ocr',
        lambda opts: (_ for _ in ()).throw(
            MissingDependencyError('missing llama-mtmd-cli')
        ),
    )
    monkeypatch.setattr(routing, 'detected_line_count', lambda image: 3)
    monkeypatch.setattr(routing, 'ink_coverage', lambda image: 0.05)

    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, mode='auto'))
    with pytest.raises(MissingDependencyError, match='missing llama-mtmd-cli'):
        plugin.NuqtaOcrEngine.generate_hocr(
            image_path, tmp_path / 'table.hocr', tmp_path / 'table.txt', opts
        )

    summary = last_summary(capsys.readouterr().err)
    assert summary == (
        'nuqta routing summary: pages=1 fast=0 escalated=1 errors=1 '
        'reasons=escalation_failed(MissingDependencyError):1,table_detected:1'
    )
    assert plugin._RUN_STATS.pages == 1
    assert plugin._RUN_STATS.escalated == 1
    assert plugin._RUN_STATS.errors == 1
