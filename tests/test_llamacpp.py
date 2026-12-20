from __future__ import annotations

import base64
import hashlib
import logging
import os
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
from ocrmypdf.cli import get_options_and_plugins
from ocrmypdf.exceptions import MissingDependencyError
from PIL import Image, ImageDraw

import ocrmypdf_nuqta as plugin
import ocrmypdf_nuqta.backend_llamacpp as backend
from ocrmypdf_nuqta import cli

XHTML = '{http://www.w3.org/1999/xhtml}'


class _FakeCuda:
    def __init__(self, available=True, bf16=True):
        self._available = available
        self._bf16 = bf16

    def is_available(self):
        return self._available

    def is_bf16_supported(self):
        return self._bf16


class _FakeTorch:
    def __init__(self, cuda):
        self.cuda = cuda


@pytest.fixture(autouse=True)
def clear_model_cache():
    plugin._MODELS.clear()
    yield
    plugin._MODELS.clear()


def options(**overrides):
    base = {'ocr_engine': 'auto', 'jobs': 0, 'nuqta': plugin.NuqtaOptions(enabled=True)}
    base.update(overrides)
    return SimpleNamespace(**base)


def _files(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / 'model.gguf'
    mmproj = tmp_path / 'mmproj.gguf'
    model.write_bytes(b'GGUF')
    mmproj.write_bytes(b'MMPROJ')
    return model, mmproj


def _image(tmp_path: Path) -> Path:
    path = tmp_path / 'line.png'
    image = Image.new('RGB', (240, 80), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 25, 220, 45), fill='black')
    image.save(path)
    return path


# --- Option parsing and extras ---------------------------------------------


def test_cli_options_expose_llamacpp_flags():
    opts, _ = get_options_and_plugins(
        [
            '--nuqta-backend',
            'llamacpp',
            '--nuqta-llamacpp-model',
            '/models/custom.gguf',
            '--nuqta-llamacpp-mmproj',
            '/models/mmproj.gguf',
            '--nuqta-image-max-tokens',
            '2048',
            '--nuqta-threads',
            '3',
            'in.pdf',
            'out.pdf',
        ]
    )
    ns = opts.nuqta
    assert ns.backend == 'llamacpp'
    assert ns.llamacpp_model == '/models/custom.gguf'
    assert ns.llamacpp_mmproj == '/models/mmproj.gguf'
    assert ns.image_max_tokens == 2048
    assert ns.threads == 3
    defaults = plugin.NuqtaOptions()
    assert defaults.backend == 'auto'
    assert defaults.image_max_tokens == 4096
    assert defaults.threads is None


def test_backend_choices_accept_expected_values():
    for value in ('auto', 'llamacpp', 'transformers', 'vllm'):
        assert plugin.NuqtaOptions(backend=value).backend == value
    opts, _ = get_options_and_plugins(['--nuqta-backend', 'auto', 'in.pdf', 'out.pdf'])
    assert opts.nuqta.backend == 'auto'


def test_pyproject_extras_and_console_script():
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text(encoding='utf-8')
    )
    base_deps = ' '.join(pyproject['project']['dependencies']).lower()
    assert 'waraqa==0.1.2' in base_deps
    assert 'llama-cpp-python' not in base_deps
    assert 'torch' not in base_deps
    assert 'transformers' not in base_deps
    assert 'vllm' not in base_deps
    extras = pyproject['project']['optional-dependencies']
    assert any('llama-cpp-python' in dep for dep in extras['llamacpp'])
    assert any('torch' in dep for dep in extras['torch'])
    assert any('vllm' in dep for dep in extras['vllm'])
    assert pyproject['project']['scripts']['ocrmypdf-nuqta'] == 'ocrmypdf_nuqta.cli:main'


# --- Backend selection ------------------------------------------------------


def test_resolve_backend_auto_cpu_is_llamacpp(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, 'torch', None)
    with caplog.at_level(logging.INFO, logger='ocrmypdf_nuqta'):
        assert plugin.resolve_backend_name(plugin.NuqtaOptions(device='auto', backend='auto')) == 'llamacpp'
    assert any('no CUDA' in record.message and 'llama.cpp' in record.message for record in caplog.records)


def test_resolve_backend_auto_explicit_cpu_is_llamacpp_even_with_cuda(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch(_FakeCuda(available=True)))
    with caplog.at_level(logging.INFO, logger='ocrmypdf_nuqta'):
        assert plugin.resolve_backend_name(plugin.NuqtaOptions(device='cpu')) == 'llamacpp'
    assert any('--nuqta-device cpu' in record.message for record in caplog.records)


def test_resolve_backend_auto_cuda_is_transformers(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch(_FakeCuda(available=True)))
    with caplog.at_level(logging.INFO, logger='ocrmypdf_nuqta'):
        assert plugin.resolve_backend_name(plugin.NuqtaOptions(device='auto')) == 'transformers'
    assert any('CUDA GPU detected' in record.message for record in caplog.records)


def test_resolve_backend_explicit_values_are_not_overridden(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch(_FakeCuda(available=True)))
    assert plugin.resolve_backend_name(plugin.NuqtaOptions(backend='llamacpp', device='cuda')) == 'llamacpp'
    monkeypatch.setitem(sys.modules, 'torch', None)
    assert plugin.resolve_backend_name(plugin.NuqtaOptions(backend='transformers', device='cpu')) == 'transformers'
    assert plugin.resolve_backend_name(plugin.NuqtaOptions(backend='vllm', device='auto')) == 'vllm'


def test_cuda_available_handles_missing_and_broken_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    assert plugin._cuda_available() is False
    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch(_FakeCuda(available=True)))
    assert plugin._cuda_available() is True

    class BrokenCuda:
        @staticmethod
        def is_available():
            raise RuntimeError('driver missing')

    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch(BrokenCuda()))
    assert plugin._cuda_available() is False


# --- check_options ----------------------------------------------------------


def test_check_options_explicit_llamacpp_missing_model_names_download_command(tmp_path, monkeypatch):
    monkeypatch.setenv('OCRMYPDF_NUQTA_CACHE_DIR', str(tmp_path / 'cache'))

    def forbidden(*args, **kwargs):
        raise AssertionError('model download must not happen during option checking')

    monkeypatch.setattr(backend, 'urlopen', forbidden)
    monkeypatch.setattr(backend, 'download_models', forbidden)
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, backend='llamacpp'))
    with pytest.raises(backend.MissingModelError, match=r'ocrmypdf-nuqta download-model'):
        plugin.check_options(opts)


def test_check_options_explicit_llamacpp_validates_runtime_and_does_not_load_model(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: None)
    monkeypatch.setattr(backend, 'python_runtime_available', lambda: False)

    def should_not_run(*args, **kwargs):
        raise AssertionError('check_options must not run inference')

    monkeypatch.setattr(backend.subprocess, 'run', should_not_run)
    opts = options(
        jobs=4,
        nuqta=plugin.NuqtaOptions(
            enabled=True,
            backend='llamacpp',
            llamacpp_model=str(model),
            llamacpp_mmproj=str(mmproj),
        ),
    )
    with pytest.raises(MissingDependencyError, match=r'\[llamacpp\]'):
        plugin.check_options(opts)

    monkeypatch.setattr(backend, 'get_cli_path', lambda: '/usr/bin/llama-mtmd-cli')
    opts = options(
        jobs=4,
        nuqta=plugin.NuqtaOptions(
            enabled=True,
            backend='llamacpp',
            llamacpp_model=str(model),
            llamacpp_mmproj=str(mmproj),
        ),
    )
    plugin.check_options(opts)
    assert opts.jobs == 1


def test_check_options_auto_cpu_defers_llamacpp_validation(tmp_path, monkeypatch):
    monkeypatch.setenv('OCRMYPDF_NUQTA_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setitem(sys.modules, 'torch', None)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: None)
    monkeypatch.setattr(backend, 'python_runtime_available', lambda: False)
    opts = options(jobs=4)
    plugin.check_options(opts)
    assert opts.jobs == 1


def test_check_options_transformers_missing_dependency_names_torch_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, backend='transformers', device='cpu'))
    with pytest.raises(MissingDependencyError, match=r'\[torch\]'):
        plugin.check_options(opts)


def test_check_options_vllm_missing_dependency_names_vllm_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vllm', None)
    opts = options(nuqta=plugin.NuqtaOptions(enabled=True, backend='vllm'))
    with pytest.raises(MissingDependencyError, match=r'\[vllm\]'):
        plugin.check_options(opts)


# --- Backend loading and no silent fallbacks / downloads --------------------


def test_load_ocr_auto_cpu_calls_llamacpp_with_configured_values(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, 'torch', None)
    sentinel = object()
    seen = {}

    def fake_create_backend(**kwargs):
        seen.update(kwargs)
        return sentinel

    monkeypatch.setattr(backend, 'create_backend', fake_create_backend)
    monkeypatch.setattr(plugin, '_CPU_WARNED', False)
    ns = plugin.NuqtaOptions(
        enabled=True,
        backend='auto',
        device='auto',
        image_max_tokens=2048,
        threads=3,
    )
    with caplog.at_level(logging.INFO, logger='ocrmypdf_nuqta'):
        result = plugin._load_ocr(SimpleNamespace(nuqta=ns))
    assert result is sentinel
    assert seen == {
        'model': 'nuqta-0.8b',
        'llamacpp_model': None,
        'llamacpp_mmproj': None,
        'threads': 3,
        'image_max_tokens': 2048,
    }
    assert plugin._CPU_WARNED is False
    assert any('llama.cpp' in record.message for record in caplog.records)


def test_load_ocr_missing_model_raises_exact_command_without_download_or_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv('OCRMYPDF_NUQTA_CACHE_DIR', str(tmp_path / 'empty-cache'))
    monkeypatch.setitem(sys.modules, 'torch', None)
    called = {'ocr': False}

    import nuqta

    def fail_ocr(*args, **kwargs):
        called['ocr'] = True
        raise AssertionError('CPU auto must not silently fall back to transformers')

    def forbidden(*args, **kwargs):
        raise AssertionError('OCR must never download models implicitly')

    monkeypatch.setattr(nuqta, 'OCR', fail_ocr)
    monkeypatch.setattr(backend, 'urlopen', forbidden)
    monkeypatch.setattr(backend, 'download_models', forbidden)
    monkeypatch.setattr(backend, 'download_file', forbidden)

    opts = SimpleNamespace(nuqta=plugin.NuqtaOptions(enabled=True, backend='auto', device='cpu'))
    with pytest.raises(backend.MissingModelError) as excinfo:
        plugin._load_ocr(opts)
    message = str(excinfo.value)
    assert 'ocrmypdf-nuqta download-model' in message
    assert str(tmp_path / 'empty-cache' / backend.DEFAULT_MODEL_FILENAME) in message
    assert called['ocr'] is False


def test_load_ocr_explicit_llamacpp_missing_runtime_names_extra(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: None)
    monkeypatch.setattr(backend, 'python_runtime_available', lambda: False)
    called = {'ocr': False}

    import nuqta

    def fail_ocr(*args, **kwargs):
        called['ocr'] = True
        raise AssertionError('explicit llama.cpp must not fall back')

    monkeypatch.setattr(nuqta, 'OCR', fail_ocr)
    ns = plugin.NuqtaOptions(
        enabled=True,
        backend='llamacpp',
        llamacpp_model=str(model),
        llamacpp_mmproj=str(mmproj),
    )
    with pytest.raises(MissingDependencyError, match=r'\[llamacpp\]'):
        plugin._load_ocr(SimpleNamespace(nuqta=ns))
    assert called['ocr'] is False


def test_load_ocr_auto_cuda_uses_transformers(monkeypatch, caplog):
    cuda = _FakeCuda(available=True, bf16=False)
    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch(cuda))
    seen = {}

    import nuqta

    class FakeOCR:
        def __init__(self, model, backend='transformers', **kwargs):
            seen.update(kwargs, model=model, backend=backend)

    monkeypatch.setattr(nuqta, 'OCR', FakeOCR)
    opts = SimpleNamespace(nuqta=plugin.NuqtaOptions(device='auto', backend='auto'))
    with caplog.at_level(logging.INFO, logger='ocrmypdf_nuqta'):
        result = plugin._load_ocr(opts)
    assert isinstance(result, FakeOCR)
    assert seen == {
        'model': 'nuqta-0.8b',
        'backend': 'transformers',
        'dtype': 'float16',
        'device_map': 'cuda:0',
    }
    assert any('CUDA GPU detected' in record.message for record in caplog.records)


def test_load_ocr_transformers_import_error_names_torch_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    import nuqta

    def raising_ocr(*args, **kwargs):
        raise ImportError('No module named torch')

    monkeypatch.setattr(nuqta, 'OCR', raising_ocr)
    opts = SimpleNamespace(
        nuqta=plugin.NuqtaOptions(backend='transformers', device='cpu', dtype='float32')
    )
    with pytest.raises(MissingDependencyError, match=r'\[torch\]'):
        plugin._load_ocr(opts)


def test_load_ocr_vllm_import_error_names_vllm_extra(monkeypatch):
    import nuqta

    def raising_ocr(*args, **kwargs):
        raise ImportError('No module named vllm')

    monkeypatch.setattr(nuqta, 'OCR', raising_ocr)
    opts = SimpleNamespace(
        nuqta=plugin.NuqtaOptions(backend='vllm', device='cpu', dtype='float32')
    )
    with pytest.raises(MissingDependencyError, match=r'\[vllm\]'):
        plugin._load_ocr(opts)


# --- Runtime selection and llama-mtmd-cli invocation ------------------------


class _FakeProcess:
    def __init__(self, returncode=0, stdout='', stderr=''):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_runtime_prefers_cli_then_python_then_errors(monkeypatch):
    monkeypatch.setattr(backend, 'get_cli_path', lambda: '/usr/bin/llama-mtmd-cli')
    monkeypatch.setattr(backend, 'python_runtime_available', lambda: True)
    assert backend.detect_runtime() == backend.CLI_RUNTIME

    monkeypatch.setattr(backend, 'get_cli_path', lambda: None)
    assert backend.detect_runtime() == backend.PYTHON_RUNTIME

    monkeypatch.setattr(backend, 'python_runtime_available', lambda: False)
    assert backend.detect_runtime() is None
    with pytest.raises(MissingDependencyError, match=r'\[llamacpp\]'):
        backend.ensure_runtime()


def test_mtmd_cli_invocation_flags_and_prompt(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    image = _image(tmp_path)
    cli_path = str(tmp_path / 'llama-mtmd-cli')
    monkeypatch.setattr(backend, 'get_cli_path', lambda: cli_path)
    monkeypatch.setattr(backend, 'physical_core_count', lambda: 4)
    recorded = {}

    def fake_run(command, **kwargs):
        recorded['command'] = command
        recorded['kwargs'] = kwargs
        return _FakeProcess(stdout='  السَّلَامُ عَلَيْكُمْ  \n', stderr='loaded model')

    monkeypatch.setattr(backend.subprocess, 'run', fake_run)
    runner = backend.LlamaCppBackend(
        model_path=model,
        mmproj_path=mmproj,
        threads=None,
        image_max_tokens=2048,
        runtime=backend.CLI_RUNTIME,
    )
    results = runner.read_many([str(image)], mode='as-written', max_new_tokens=321)

    command = recorded['command']
    assert command[0] == cli_path

    def value(flag):
        return command[command.index(flag) + 1]

    assert value('-m') == str(model)
    assert value('--mmproj') == str(mmproj)
    assert value('--image').endswith('.png')
    assert value('-p') == backend_prompt('as-written')
    assert value('--temp') == '0'
    assert value('-c') == '8192'
    assert value('--image-max-tokens') == '2048'
    assert value('-n') == '321'
    assert value('-t') == '4'
    assert value('-ngl') == '0'
    assert '--no-warmup' in command
    assert '--jinja' in command
    assert recorded['kwargs']['capture_output'] is True
    assert recorded['kwargs']['text'] is True
    assert [result.text for result in results] == ['السَّلَامُ عَلَيْكُمْ']
    assert [result.mode for result in results] == ['as-written']


def backend_prompt(mode: str) -> str:
    import nuqta

    return nuqta.PROMPTS[mode]


def test_mtmd_cli_defaults_image_max_tokens_4096_and_uses_physical_cores(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    image = _image(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: '/fake/llama-mtmd-cli')
    monkeypatch.setattr(backend, 'physical_core_count', lambda: 4)
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return _FakeProcess(stdout='نَصٌّ')

    monkeypatch.setattr(backend.subprocess, 'run', fake_run)
    runner = backend.LlamaCppBackend(
        model_path=model,
        mmproj_path=mmproj,
        runtime=backend.CLI_RUNTIME,
    )
    assert runner.threads == 4
    runner.read_many([str(image)], mode='bare', max_new_tokens=64)
    command = commands[0]

    def value(flag):
        return command[command.index(flag) + 1]

    assert value('-t') == '4'
    assert value('--image-max-tokens') == '4096'
    assert value('--temp') == '0'
    assert value('-c') == '8192'
    assert value('-p') == backend_prompt('bare')


def backend_prompt(mode: str) -> str:
    import nuqta

    return nuqta.PROMPTS[mode]


def test_mtmd_cli_nonzero_exit_reports_stderr(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    image = _image(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: '/fake/llama-mtmd-cli')

    def fake_run(command, **kwargs):
        return _FakeProcess(returncode=2, stderr='unknown argument --bad')

    monkeypatch.setattr(backend.subprocess, 'run', fake_run)
    runner = backend.LlamaCppBackend(
        model_path=model,
        mmproj_path=mmproj,
        runtime=backend.CLI_RUNTIME,
    )
    with pytest.raises(RuntimeError, match='unknown argument --bad'):
        runner.read_many([str(image)])


def test_read_many_rejects_unknown_mode(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: '/fake/llama-mtmd-cli')
    runner = backend.LlamaCppBackend(
        model_path=model,
        mmproj_path=mmproj,
        runtime=backend.CLI_RUNTIME,
    )
    with pytest.raises(ValueError, match='mode'):
        runner.read_many([str(_image(tmp_path))], mode='bogus')


def test_read_many_cleans_output_and_applies_ordinary_script(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    image = _image(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: '/fake/llama-mtmd-cli')

    def fake_run(command, **kwargs):
        return _FakeProcess(stdout='  نَصٌّ  \n')

    monkeypatch.setattr(backend.subprocess, 'run', fake_run)
    import nuqta

    monkeypatch.setattr(nuqta, 'to_ordinary_script', lambda text: f'ordinary:{text}')
    runner = backend.LlamaCppBackend(
        model_path=model,
        mmproj_path=mmproj,
        runtime=backend.CLI_RUNTIME,
    )
    results = runner.read_many([str(image)], ordinary_script=True)
    assert results[0].text == 'ordinary:نَصٌّ'


# --- llama-cpp-python runtime ----------------------------------------------


class _FakeMTMDCpp:
    def __init__(self):
        self.proxy = None

    def mtmd_context_params_default(self):
        return SimpleNamespace(
            image_max_tokens=0,
            use_gpu=True,
            print_timings=True,
            n_threads=0,
            flash_attn_type=0,
        )

    def mtmd_default_marker(self):
        return b'<__media__>'


def _install_fake_llama_cpp(monkeypatch):
    created = {}
    mtmd_cpp = _FakeMTMDCpp()

    class FakeMTMDChatHandler:
        def __init__(self, clip_model_path, verbose=True, use_gpu=True):
            created['handler_args'] = {
                'clip_model_path': clip_model_path,
                'verbose': verbose,
                'use_gpu': use_gpu,
            }
            self.clip_model_path = clip_model_path
            self._mtmd_cpp = mtmd_cpp
            created['handler'] = self

    class FakeLlama:
        def __init__(self, **kwargs):
            created['llama_kwargs'] = kwargs
            self.chat_handler = kwargs['chat_handler']
            self.chat_calls = []
            created['llama'] = self

        def create_chat_completion(self, **kwargs):
            self.chat_calls.append(kwargs)
            return {'choices': [{'message': {'content': '  الجَوَابُ  '}}]}

    package = ModuleType('llama_cpp')
    package.__path__ = []
    package.Llama = FakeLlama
    chat_format = ModuleType('llama_cpp.llama_chat_format')
    chat_format.MTMDChatHandler = FakeMTMDChatHandler
    package.llama_chat_format = chat_format
    monkeypatch.setitem(sys.modules, 'llama_cpp', package)
    monkeypatch.setitem(sys.modules, 'llama_cpp.llama_chat_format', chat_format)
    return created, mtmd_cpp


def test_llama_cpp_python_runtime_configures_handler_and_inference(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    image = _image(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: None)
    monkeypatch.setattr(backend, 'python_runtime_available', lambda: True)
    created, mtmd_cpp = _install_fake_llama_cpp(monkeypatch)

    assert backend.detect_runtime() == backend.PYTHON_RUNTIME
    runner = backend.LlamaCppBackend(
        model_path=model,
        mmproj_path=mmproj,
        threads=3,
        image_max_tokens=2048,
        runtime=backend.PYTHON_RUNTIME,
    )
    assert created['handler_args'] == {
        'clip_model_path': str(mmproj),
        'verbose': False,
        'use_gpu': False,
    }
    llama_kwargs = created['llama_kwargs']
    assert llama_kwargs['model_path'] == str(model)
    assert llama_kwargs['n_ctx'] == 8192
    assert llama_kwargs['n_threads'] == 3
    assert llama_kwargs['n_threads_batch'] == 3
    assert llama_kwargs['n_gpu_layers'] == 0
    assert llama_kwargs['verbose'] is False
    handler = created['handler']
    proxy = handler._mtmd_cpp
    assert isinstance(proxy, backend._MTMDCppProxy)
    assert proxy.mtmd_context_params_default().image_max_tokens == 2048
    assert proxy.mtmd_default_marker() == b'<__media__>'

    results = runner.read_many([str(image)], mode='as-written', max_new_tokens=77)
    call = created['llama'].chat_calls[0]
    assert call['max_tokens'] == 77
    assert call['temperature'] == 0.0
    assert call['top_k'] == 1
    assert call['repeat_penalty'] == 1.0
    assert call['frequency_penalty'] == 0.0
    assert call['presence_penalty'] == 0.0
    message = call['messages'][0]
    assert message['role'] == 'user'
    image_part, text_part = message['content']
    assert image_part['type'] == 'image_url'
    prefix = 'data:image/png;base64,'
    assert image_part['image_url']['url'].startswith(prefix)
    decoded = base64.b64decode(image_part['image_url']['url'][len(prefix):])
    assert decoded.startswith(b'\x89PNG\r\n\x1a\n')
    assert text_part == {'type': 'text', 'text': backend_prompt('as-written')}
    assert results[0].text == 'الجَوَابُ'


def test_llama_cpp_python_missing_bindings_names_extra(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    monkeypatch.setitem(sys.modules, 'llama_cpp', None)
    monkeypatch.setitem(sys.modules, 'llama_cpp.llama_chat_format', None)
    with pytest.raises(MissingDependencyError, match=r'\[llamacpp\]'):
        backend.LlamaCppBackend(
            model_path=model,
            mmproj_path=mmproj,
            runtime=backend.PYTHON_RUNTIME,
        )


def test_create_backend_uses_explicit_files_and_python_runtime(tmp_path, monkeypatch):
    model, mmproj = _files(tmp_path)
    monkeypatch.setattr(backend, 'get_cli_path', lambda: None)
    monkeypatch.setattr(backend, 'python_runtime_available', lambda: True)
    created, _ = _install_fake_llama_cpp(monkeypatch)
    runner = backend.create_backend(
        llamacpp_model=str(model),
        llamacpp_mmproj=str(mmproj),
        threads=2,
        image_max_tokens=1024,
    )
    assert isinstance(runner, backend.LlamaCppBackend)
    assert runner.runtime == backend.PYTHON_RUNTIME
    assert created['llama_kwargs']['n_threads'] == 2


# --- Download command and resumable downloader ------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FakeResponse:
    def __init__(self, data: bytes, status=200, headers=None):
        self._data = data
        self.status = status
        self.headers = headers or {}
        self._pos = 0

    def getcode(self):
        return self.status

    def read(self, size=-1):
        if size < 0:
            size = len(self._data) - self._pos
        chunk = self._data[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_cache_dir_default_and_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv('OCRMYPDF_NUQTA_CACHE_DIR', raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    assert backend.cache_dir() == tmp_path / '.cache' / 'ocrmypdf-nuqta'
    monkeypatch.setenv('OCRMYPDF_NUQTA_CACHE_DIR', str(tmp_path / 'custom'))
    assert backend.cache_dir() == tmp_path / 'custom'


def test_download_file_fresh_and_verified(tmp_path, monkeypatch):
    data = b'x' * 50
    destination = tmp_path / 'model.gguf'
    requests = []

    def fake_urlopen(request, timeout=None):
        requests.append(request)
        return _FakeResponse(data, headers={'Content-Length': str(len(data))})

    monkeypatch.setattr(backend, 'urlopen', fake_urlopen)
    messages = []
    result = backend.download_file(
        'https://example.test/model.gguf',
        destination,
        expected_size=len(data),
        expected_sha256=_sha256(data),
        log=messages.append,
    )
    assert result == destination
    assert destination.read_bytes() == data
    assert not destination.with_name(destination.name + '.part').exists()
    assert len(requests) == 1
    assert requests[0].get_header('Range') is None
    assert any('downloading' in message for message in messages)
    assert any('complete' in message for message in messages)


def test_download_file_skips_network_for_valid_existing_file(tmp_path, monkeypatch):
    data = b'complete'
    destination = tmp_path / 'model.gguf'
    destination.write_bytes(data)

    def forbidden(*args, **kwargs):
        raise AssertionError('network should not be used for a valid file')

    monkeypatch.setattr(backend, 'urlopen', forbidden)
    result = backend.download_file(
        'https://example.test/model.gguf',
        destination,
        expected_size=len(data),
        expected_sha256=_sha256(data),
    )
    assert result == destination


def test_download_file_resumes_partial_file_with_range(tmp_path, monkeypatch):
    data = b'0123456789' * 10
    offset = 37
    destination = tmp_path / 'model.gguf'
    part = destination.with_name(destination.name + '.part')
    part.write_bytes(data[:offset])
    requests = []

    def fake_urlopen(request, timeout=None):
        requests.append(request)
        range_header = request.get_header('Range')
        assert range_header == f'bytes={offset}-'
        body = data[offset:]
        return _FakeResponse(
            body,
            status=206,
            headers={
                'Content-Range': f'bytes {offset}-{len(data) - 1}/{len(data)}',
                'Content-Length': str(len(body)),
            },
        )

    monkeypatch.setattr(backend, 'urlopen', fake_urlopen)
    messages = []
    backend.download_file(
        'https://example.test/model.gguf',
        destination,
        expected_size=len(data),
        expected_sha256=_sha256(data),
        log=messages.append,
    )
    assert destination.read_bytes() == data
    assert not part.exists()
    assert len(requests) == 1
    assert any(f'resuming at {offset}' in message for message in messages)


def test_download_file_restarts_when_server_ignores_range(tmp_path, monkeypatch):
    data = b'abcdefghijklmnopqrstuvwxyz'
    destination = tmp_path / 'model.gguf'
    part = destination.with_name(destination.name + '.part')
    part.write_bytes(data[:11])
    messages = []

    def fake_urlopen(request, timeout=None):
        assert request.get_header('Range') == 'bytes=11-'
        return _FakeResponse(data, status=200, headers={'Content-Length': str(len(data))})

    monkeypatch.setattr(backend, 'urlopen', fake_urlopen)
    backend.download_file(
        'https://example.test/model.gguf',
        destination,
        expected_size=len(data),
        expected_sha256=_sha256(data),
        log=messages.append,
    )
    assert destination.read_bytes() == data
    assert any('ignored Range' in message for message in messages)


def test_download_file_rejects_wrong_hash_and_size(tmp_path, monkeypatch):
    data = b'abcdef'
    destination = tmp_path / 'model.gguf'
    monkeypatch.setattr(
        backend,
        'urlopen',
        lambda request, timeout=None: _FakeResponse(
            data, headers={'Content-Length': str(len(data))}
        ),
    )
    with pytest.raises(RuntimeError, match='sha256 mismatch'):
        backend.download_file(
            'https://example.test/model.gguf',
            destination,
            expected_size=len(data),
            expected_sha256='0' * 64,
        )
    assert not destination.exists()
    assert not destination.with_name(destination.name + '.part').exists()

    with pytest.raises(RuntimeError, match='size mismatch'):
        backend.download_file(
            'https://example.test/model.gguf',
            destination,
            expected_size=len(data) + 1,
        )
    assert not destination.exists()


def test_download_file_errors_on_bad_content_range_and_short_response(tmp_path, monkeypatch):
    data = b'abcdefghij'
    destination = tmp_path / 'model.gguf'
    part = destination.with_name(destination.name + '.part')
    part.write_bytes(data[:4])

    def bad_range(request, timeout=None):
        return _FakeResponse(
            data,
            status=206,
            headers={
                'Content-Range': f'bytes 0-{len(data) - 1}/{len(data)}',
                'Content-Length': str(len(data)),
            },
        )

    monkeypatch.setattr(backend, 'urlopen', bad_range)
    with pytest.raises(RuntimeError, match='Content-Range'):
        backend.download_file(
            'https://example.test/model.gguf',
            destination,
            expected_size=len(data),
        )

    part.write_bytes(data[:4])
    monkeypatch.setattr(
        backend,
        'urlopen',
        lambda request, timeout=None: _FakeResponse(
            data[4:8],
            status=206,
            headers={
                'Content-Range': f'bytes 4-{len(data) - 1}/{len(data)}',
                'Content-Length': str(len(data) - 4),
            },
        ),
    )
    with pytest.raises(RuntimeError, match='interrupted'):
        backend.download_file(
            'https://example.test/model.gguf',
            destination,
            expected_size=len(data),
        )
    # The partial file stays on disk so a later invocation can resume.
    assert part.read_bytes() == data[:8]


def test_download_models_uses_huggingface_urls_and_verifies_both_files(tmp_path, monkeypatch):
    calls = []

    def fake_download_file(url, destination, **kwargs):
        calls.append((url, Path(destination), kwargs))
        return Path(destination)

    monkeypatch.setattr(backend, 'download_file', fake_download_file)
    paths = backend.download_models(tmp_path, force=True, log=lambda message: None)
    assert [path.name for path in paths] == [
        backend.DEFAULT_MODEL_FILENAME,
        backend.DEFAULT_MMPROJ_FILENAME,
    ]
    assert [url for url, _, _ in calls] == [
        backend.HF_BASE_URL + backend.DEFAULT_MODEL_FILENAME,
        backend.HF_BASE_URL + backend.DEFAULT_MMPROJ_FILENAME,
    ]
    first_kwargs = calls[0][2]
    second_kwargs = calls[1][2]
    assert first_kwargs['expected_size'] == 559_595_520
    assert first_kwargs['expected_sha256'] == (
        'e68f6da1531330fa499e30f4b8d240936299ee6e1e2865dd01aa8ec482960f07'
    )
    assert second_kwargs['expected_size'] == 204_986_688
    assert second_kwargs['expected_sha256'] == (
        'ca24aaf3a572147676411ba661f754eeadb66aa1daf8d133dc001e556370ed41'
    )
    assert first_kwargs['force'] is True
    assert second_kwargs['force'] is True
    assert first_kwargs['log'] is second_kwargs['log']


def test_download_model_cli_success_and_failure(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_download_models(target, *, force=False, log=None):
        seen.update(target=target, force=force, log=log)
        target.mkdir(parents=True, exist_ok=True)
        paths = [target / backend.DEFAULT_MODEL_FILENAME, target / backend.DEFAULT_MMPROJ_FILENAME]
        for path in paths:
            path.write_bytes(b'x')
        return paths

    monkeypatch.setattr(backend, 'download_models', fake_download_models)
    target = tmp_path / 'cache'
    assert cli.main(['download-model', '--cache-dir', str(target), '--force']) == 0
    assert seen['target'] == target
    assert seen['force'] is True
    output = capsys.readouterr().out
    assert str(target) in output
    assert backend.DEFAULT_MODEL_FILENAME in output
    assert backend.DEFAULT_MMPROJ_FILENAME in output

    def fail_download(target, *, force=False, log=None):
        raise RuntimeError('connection reset')

    monkeypatch.setattr(backend, 'download_models', fail_download)
    assert cli.main(['download-model', '--cache-dir', str(target)]) == 1
    captured = capsys.readouterr()
    assert 'connection reset' in captured.err
    assert captured.out == ''


def test_download_model_cli_uses_default_cache_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('OCRMYPDF_NUQTA_CACHE_DIR', str(tmp_path / 'default-cache'))
    seen = {}

    def fake_download_models(target, *, force=False, log=None):
        seen['target'] = target
        seen['force'] = force
        return []

    monkeypatch.setattr(backend, 'download_models', fake_download_models)
    assert cli.main(['download-model']) == 0
    assert seen['target'] == tmp_path / 'default-cache'
    assert seen['force'] is False


def test_missing_and_incomplete_model_files_command(tmp_path, monkeypatch):
    model = tmp_path / backend.DEFAULT_MODEL_FILENAME
    mmproj = tmp_path / backend.DEFAULT_MMPROJ_FILENAME
    resolved = backend.resolve_paths(directory=tmp_path)
    with pytest.raises(backend.MissingModelError, match='ocrmypdf-nuqta download-model'):
        backend.ensure_models(resolved)

    model.write_bytes(b'short')
    mmproj.write_bytes(b'also short')
    with pytest.raises(backend.MissingModelError, match='ocrmypdf-nuqta download-model'):
        backend.ensure_models(resolved)


def test_physical_core_count_is_positive_and_bounded():
    cores = backend.physical_core_count()
    assert 1 <= cores <= (os.cpu_count() or cores)


# --- Metadata/hOCR ----------------------------------------------------------


def test_creator_tag_records_llamacpp_backend_model_and_quantisation(monkeypatch):
    monkeypatch.setattr(backend, 'detect_runtime', lambda: 'llama-mtmd-cli')
    tag = plugin.NuqtaOcrEngine.creator_tag(
        options(nuqta=plugin.NuqtaOptions(backend='llamacpp'))
    )
    assert '\n' not in tag
    assert f'Nuqta OCR {plugin.__version__}' in tag
    assert 'backend=llamacpp' in tag
    assert 'runtime=llama-mtmd-cli' in tag
    assert 'model=nuqta-ocr-0.8b-Q4_K_M.gguf' in tag
    assert 'quant=Q4_K_M' in tag


def test_creator_tag_uses_explicit_gguf_filename_and_quant(monkeypatch):
    monkeypatch.setattr(backend, 'detect_runtime', lambda: None)
    tag = plugin.NuqtaOcrEngine.creator_tag(
        options(
            nuqta=plugin.NuqtaOptions(
                backend='llamacpp',
                llamacpp_model='/models/custom-Q8_0.gguf',
            )
        )
    )
    assert 'runtime=unavailable' in tag
    assert 'model=custom-Q8_0.gguf' in tag
    assert 'quant=Q8_0' in tag


def test_creator_tag_records_transformers_metadata(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', None)
    ns = plugin.NuqtaOptions(
        backend='transformers', device='cpu', dtype='float16'
    )
    tag = plugin.NuqtaOcrEngine.creator_tag(options(nuqta=ns))
    assert 'backend=transformers' in tag
    assert 'model=nuqta-0.8b' in tag
    assert 'quant=none' in tag
    assert 'dtype=float16' in tag
    assert '\n' not in tag


@pytest.mark.parametrize('line_hocr', [False, True])
def test_generate_hocr_records_metadata_in_ocr_system(tmp_path, monkeypatch, line_hocr):
    import nuqta

    image = tmp_path / 'page.png'
    Image.new('RGB', (600, 800), 'white').save(image, dpi=(300, 300))
    monkeypatch.setattr(plugin, '_load_ocr', lambda opts: object())

    line = nuqta.Line('سَطْرٌ عَرَبِيٌّ', (100, 100, 500, 140))
    page = nuqta.LinePage('سَطْرٌ عَرَبِيٌّ', [line], 600, 800, 300)
    result = nuqta.LineResult([page], 'as-written')
    monkeypatch.setattr(nuqta, 'read_lines', lambda *args, **kwargs: [result])
    monkeypatch.setattr(backend, 'detect_runtime', lambda: 'llama-mtmd-cli')

    ns = plugin.NuqtaOptions(
        enabled=True,
        backend='llamacpp',
        model='nuqta-0.8b',
        line_hocr=line_hocr,
        mode='accurate',
    )
    hocr = tmp_path / 'page.hocr'
    text = tmp_path / 'page.txt'
    plugin.NuqtaOcrEngine.generate_hocr(image, hocr, text, options(nuqta=ns))
    root = ET.fromstring(hocr.read_text(encoding='utf-8'))
    meta = root.find(f'.//{XHTML}meta[@name="ocr-system"]')
    assert meta is not None
    content = meta.get('content')
    assert 'backend=llamacpp' in content
    assert 'model=nuqta-ocr-0.8b-Q4_K_M.gguf' in content
    assert 'quant=Q4_K_M' in content
    assert '\n' not in content
    assert text.read_text(encoding='utf-8') == 'سَطْرٌ عَرَبِيٌّ\n'
