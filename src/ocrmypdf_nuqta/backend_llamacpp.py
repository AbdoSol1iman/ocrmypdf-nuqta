"""CPU-friendly llama.cpp backend for :mod:`ocrmypdf_nuqta`.

The plugin normally calls the same ``read_many`` interface that
:class:`nuqta.OCR` exposes, so ``nuqta.read_lines`` does not need to know which
runtime produces the text.  This backend prefers the ``llama-mtmd-cli`` binary
when it is on ``PATH`` and otherwise uses ``llama-cpp-python`` from the
``[llamacpp]`` extra.  It never falls back to another backend and never
downloads a model implicitly; the :command:`ocrmypdf-nuqta download-model`
command prepares the cache once.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ocrmypdf.exceptions import MissingDependencyError

log = logging.getLogger(__name__)

HF_REPO = "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF"
HF_BASE_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/"

DEFAULT_MODEL_FILENAME = "nuqta-ocr-0.8b-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILENAME = "nuqta-ocr-0.8b-mmproj-f16.gguf"
DEFAULT_QUANTISATION = "Q4_K_M"
DEFAULT_IMAGE_MAX_TOKENS = 4096
DEFAULT_N_CTX = 8192
DEFAULT_MAX_NEW_TOKENS = 1024

CLI_RUNTIME = "llama-mtmd-cli"
PYTHON_RUNTIME = "llama-cpp-python"

DOWNLOAD_COMMAND = "ocrmypdf-nuqta download-model"


@dataclass(frozen=True)
class ModelFile:
    filename: str
    size: int
    sha256: str


GGUF_MODEL = ModelFile(
    filename=DEFAULT_MODEL_FILENAME,
    size=559_595_520,
    sha256="e68f6da1531330fa499e30f4b8d240936299ee6e1e2865dd01aa8ec482960f07",
)
MMPROJ_MODEL = ModelFile(
    filename=DEFAULT_MMPROJ_FILENAME,
    size=204_986_688,
    sha256="ca24aaf3a572147676411ba661f754eeadb66aa1daf8d133dc001e556370ed41",
)
MODEL_FILES: tuple[ModelFile, ...] = (GGUF_MODEL, MMPROJ_MODEL)


class MissingModelError(MissingDependencyError):
    """Raised when the GGUF model or mmproj file is not available locally."""


class UnsupportedModelError(ValueError):
    """Raised when the llama.cpp backend is asked for a model it cannot load."""


@dataclass(frozen=True)
class ResolvedPaths:
    model_path: Path
    mmproj_path: Path
    model_file: ModelFile | None = None
    mmproj_file: ModelFile | None = None


def cache_dir() -> Path:
    """Directory holding downloaded GGUF files (``~/.cache/ocrmypdf-nuqta``)."""
    override = os.environ.get("OCRMYPDF_NUQTA_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "ocrmypdf-nuqta"


def _default_cache(directory: Path | None) -> Path:
    return Path(directory).expanduser() if directory is not None else cache_dir()


def default_model_path(directory: Path | None = None) -> Path:
    return _default_cache(directory) / DEFAULT_MODEL_FILENAME


def default_mmproj_path(directory: Path | None = None) -> Path:
    return _default_cache(directory) / DEFAULT_MMPROJ_FILENAME


def physical_core_count() -> int:
    """Return the number of physical CPU cores available to this process.

    Hyper-threaded siblings are counted once.  Falls back to the logical CPU
    count when the topology cannot be read.
    """
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = list(range(os.cpu_count() or 1))

    pairs: set[tuple[str, str]] = set()
    for cpu in allowed:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (base / "physical_package_id").read_text().strip()
            core = (base / "core_id").read_text().strip()
        except OSError:
            pairs.clear()
            break
        pairs.add((package, core))
    if pairs:
        return max(1, len(pairs))

    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return max(1, os.cpu_count() or 1)

    current: dict[str, str] = {}
    for line in [*text.splitlines(), ""]:
        if not line.strip():
            if "physical id" in current and "core id" in current:
                pairs.add((current["physical id"], current["core id"]))
            current = {}
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip().lower()
            if key in ("physical id", "core id"):
                current[key] = value.strip()
    return max(1, len(pairs)) if pairs else max(1, os.cpu_count() or 1)


def get_cli_path() -> str | None:
    return shutil.which(CLI_RUNTIME)


def python_runtime_available() -> bool:
    if "llama_cpp" in sys.modules:
        return sys.modules["llama_cpp"] is not None
    try:
        return importlib.util.find_spec("llama_cpp") is not None
    except (ImportError, ValueError):
        return False


def detect_runtime() -> str | None:
    """Pick ``llama-mtmd-cli`` when present, otherwise ``llama-cpp-python``."""
    if get_cli_path():
        return CLI_RUNTIME
    if python_runtime_available():
        return PYTHON_RUNTIME
    return None


def ensure_runtime() -> str:
    runtime = detect_runtime()
    if runtime is None:
        raise MissingDependencyError(
            "Nuqta's llama.cpp backend needs a llama.cpp runtime: put `llama-mtmd-cli` "
            "on PATH or install the [llamacpp] extra with "
            '`pip install "ocrmypdf-nuqta[llamacpp]"`'
        )
    return runtime


def quantisation_from_filename(filename: str) -> str | None:
    match = re.search(
        r"(?i)(?:^|[-_])(I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)(?=[-_.]|$)",
        filename,
    )
    return match.group(1).upper() if match else None


def describe_model(model: str, explicit_model: str | None = None) -> tuple[str, str]:
    """Return ``(model file/name, quantisation)`` for metadata strings."""
    if explicit_model:
        name = Path(explicit_model).name
        return name, quantisation_from_filename(name) or "unknown"
    value = model.strip()
    if value.lower() in ("0.8b", "nuqta-0.8b"):
        return DEFAULT_MODEL_FILENAME, DEFAULT_QUANTISATION
    name = Path(value).name
    return name, quantisation_from_filename(name) or "none"


def resolve_paths(
    *,
    model: str = "nuqta-0.8b",
    llamacpp_model: str | None = None,
    llamacpp_mmproj: str | None = None,
    directory: Path | None = None,
) -> ResolvedPaths:
    cache = _default_cache(directory)

    if llamacpp_model:
        model_path = Path(llamacpp_model).expanduser()
        model_spec = None
    else:
        value = model.strip()
        normalized = value.lower()
        if normalized in ("0.8b", "nuqta-0.8b"):
            model_path = cache / GGUF_MODEL.filename
            model_spec = GGUF_MODEL
        else:
            candidate = Path(value).expanduser()
            if (
                normalized.endswith(".gguf")
                or "/" in value
                or "\\" in value
                or candidate.exists()
            ):
                model_path = candidate
                model_spec = None
            else:
                raise UnsupportedModelError(
                    "Nuqta's llama.cpp backend provides the 0.8B Q4_K_M GGUF only "
                    f"(got model {model!r}). Use --nuqta-model nuqta-0.8b, pass "
                    "--nuqta-llamacpp-model /path/to/model.gguf, or run "
                    f"`{DOWNLOAD_COMMAND}` for the 0.8B files."
                )

    if llamacpp_mmproj:
        mmproj_path = Path(llamacpp_mmproj).expanduser()
        mmproj_spec = None
    else:
        mmproj_path = cache / MMPROJ_MODEL.filename
        mmproj_spec = MMPROJ_MODEL

    return ResolvedPaths(
        model_path=model_path,
        mmproj_path=mmproj_path,
        model_file=model_spec,
        mmproj_file=mmproj_spec,
    )


def _missing_files_message(missing: list[Path]) -> str:
    listed = "\n  ".join(str(path) for path in missing)
    return (
        "Nuqta llama.cpp model files are missing:\n  "
        f"{listed}\n"
        "Download them once with:\n"
        f"    {DOWNLOAD_COMMAND}"
    )


def ensure_models(resolved: ResolvedPaths) -> None:
    missing = [
        path for path in (resolved.model_path, resolved.mmproj_path) if not path.is_file()
    ]
    if missing:
        raise MissingModelError(_missing_files_message(missing))

    for path, spec in (
        (resolved.model_path, resolved.model_file),
        (resolved.mmproj_path, resolved.mmproj_file),
    ):
        if spec is None:
            continue
        actual = path.stat().st_size
        if actual != spec.size:
            raise MissingModelError(
                f"Nuqta llama.cpp model file {path} is incomplete "
                f"({actual} of {spec.size} bytes).\n"
                "Download or repair it with:\n"
                f"    {DOWNLOAD_COMMAND}"
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_file(path: Path, expected_size: int, expected_sha256: str | None) -> bool:
    try:
        if path.stat().st_size != expected_size:
            return False
    except OSError:
        return False
    return expected_sha256 is None or _sha256(path) == expected_sha256


def download_file(
    url: str,
    destination: str | Path,
    *,
    expected_size: int,
    expected_sha256: str | None = None,
    force: bool = False,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Download ``url`` to ``destination`` with size checks and HTTP resume."""
    destination = Path(destination).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    emit = log or (lambda _message: None)
    part = destination.with_name(destination.name + ".part")

    if not force and destination.is_file() and _matches_file(
        destination, expected_size, expected_sha256
    ):
        emit(f"{destination.name}: already downloaded ({expected_size} bytes)")
        return destination

    if force:
        destination.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    elif destination.exists():
        # A truncated or corrupt final file cannot be resumed reliably; start over.
        destination.unlink(missing_ok=True)

    offset = 0
    if not force and part.is_file():
        part_size = part.stat().st_size
        if part_size > expected_size or (
            part_size == expected_size
            and not _matches_file(part, expected_size, expected_sha256)
        ):
            part.unlink()
        elif part_size == expected_size:
            part.replace(destination)
            emit(f"{destination.name}: finished from partial file")
            return destination
        else:
            offset = part_size

    while True:
        headers = {
            "User-Agent": "ocrmypdf-nuqta",
            "Accept-Encoding": "identity",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = Request(url, headers=headers)
        try:
            response = urlopen(request)
        except HTTPError as exc:
            if exc.code == 416 and offset:
                part.unlink(missing_ok=True)
                offset = 0
                continue
            raise RuntimeError(
                f"download failed for {url}: HTTP {exc.code} {exc.reason}"
            ) from exc

        with response:
            status = getattr(response, "status", None) or response.getcode()
            if status == 206:
                content_range = response.headers.get("Content-Range", "")
                match = re.match(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
                if not match or int(match.group(1)) != offset:
                    raise RuntimeError(
                        f"unexpected Content-Range for {destination.name}: "
                        f"{content_range!r} (wanted byte offset {offset})"
                    )
                if match.group(3) != "*" and int(match.group(3)) != expected_size:
                    raise RuntimeError(
                        f"size mismatch for {destination.name}: server reports "
                        f"{match.group(3)} bytes, expected {expected_size}"
                    )
                mode = "ab"
            elif status == 200:
                if offset:
                    emit(f"{destination.name}: server ignored Range; restarting download")
                offset = 0
                mode = "wb"
            else:
                raise RuntimeError(
                    f"unexpected HTTP status {status} while downloading {destination.name}"
                )

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                expected_response = expected_size - offset
                if int(content_length) != expected_response:
                    raise RuntimeError(
                        f"size mismatch for {destination.name}: server reports "
                        f"{content_length} bytes, expected {expected_response}"
                    )

            if offset:
                emit(
                    f"{destination.name}: resuming at {offset} / {expected_size} bytes"
                )
            else:
                emit(f"{destination.name}: downloading {expected_size} bytes")

            written = offset
            next_report = 0.1
            with part.open(mode) as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    written += len(chunk)
                    if expected_size and written / expected_size >= next_report:
                        emit(
                            f"{destination.name}: {written * 100 // expected_size}%"
                        )
                        next_report += 0.1

        if written > expected_size:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"download for {destination.name} exceeded expected size "
                f"{expected_size} bytes"
            )
        if written < expected_size:
            raise RuntimeError(
                f"download interrupted for {destination.name}: got {written} of "
                f"{expected_size} bytes; re-run to resume"
            )
        break

    if expected_sha256 and _sha256(part) != expected_sha256:
        actual = _sha256(part)
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"sha256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}"
        )

    part.replace(destination)
    emit(f"{destination.name}: complete")
    return destination


def download_models(
    directory: Path | None = None,
    *,
    force: bool = False,
    log: Callable[[str], None] | None = None,
    base_url: str = HF_BASE_URL,
) -> list[Path]:
    """Download the 0.8B Q4_K_M GGUF and mmproj f16 into ``directory``."""
    target = _default_cache(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in MODEL_FILES:
        url = base_url.rstrip("/") + "/" + quote(spec.filename)
        paths.append(
            download_file(
                url,
                target / spec.filename,
                expected_size=spec.size,
                expected_sha256=spec.sha256,
                force=force,
                log=log,
            )
        )
    return paths


class _MTMDCppProxy:
    """Wrap ``llama_cpp.mtmd_cpp`` to set ``image_max_tokens`` on its params."""

    def __init__(self, module, image_max_tokens: int):
        self._module = module
        self._image_max_tokens = image_max_tokens

    def __getattr__(self, name: str):
        return getattr(self._module, name)

    def mtmd_context_params_default(self):
        params = self._module.mtmd_context_params_default()
        if hasattr(params, "image_max_tokens"):
            params.image_max_tokens = self._image_max_tokens
        return params


class LlamaCppBackend:
    """``read_many`` adapter over ``llama-mtmd-cli`` or ``llama-cpp-python``."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        mmproj_path: str | Path,
        threads: int | None = None,
        image_max_tokens: int = DEFAULT_IMAGE_MAX_TOKENS,
        n_ctx: int = DEFAULT_N_CTX,
        runtime: str | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        self.mmproj_path = Path(mmproj_path).expanduser()
        missing = [
            path for path in (self.model_path, self.mmproj_path) if not path.is_file()
        ]
        if missing:
            raise MissingModelError(_missing_files_message(missing))

        self.threads = int(threads) if threads else physical_core_count()
        self.image_max_tokens = int(image_max_tokens)
        self.n_ctx = int(n_ctx)
        self.runtime = runtime or ensure_runtime()
        self.cli_path: str | None = None
        self._llama = None

        if self.runtime == CLI_RUNTIME:
            self.cli_path = get_cli_path()
            if self.cli_path is None:
                raise MissingDependencyError(
                    "`llama-mtmd-cli` was requested but is no longer on PATH; install "
                    'the [llamacpp] extra with `pip install "ocrmypdf-nuqta[llamacpp]"`'
                )
        elif self.runtime == PYTHON_RUNTIME:
            self._llama = self._init_python_runtime()
        else:
            raise ValueError(f"unknown llama.cpp runtime: {self.runtime!r}")

    def _init_python_runtime(self):
        try:
            import llama_cpp
            from llama_cpp import Llama
        except ImportError as exc:
            raise MissingDependencyError(
                "Nuqta's llama.cpp backend needs llama-cpp-python; install the "
                '[llamacpp] extra with `pip install "ocrmypdf-nuqta[llamacpp]"`'
            ) from exc

        handler_cls = None
        try:
            from llama_cpp.llama_chat_format import MTMDChatHandler as handler_cls
        except (ImportError, AttributeError):
            try:
                from llama_cpp.llama_multimodal import (
                    GenericMTMDChatHandler as handler_cls,
                )
            except (ImportError, AttributeError) as exc:
                raise MissingDependencyError(
                    "The installed llama-cpp-python has no multimodal MTMD handler; "
                    "install the [llamacpp] extra with "
                    '`pip install "ocrmypdf-nuqta[llamacpp]"`'
                ) from exc

        try:
            handler = handler_cls(
                clip_model_path=str(self.mmproj_path),
                verbose=False,
                use_gpu=False,
            )
        except TypeError:
            handler = handler_cls(
                clip_model_path=str(self.mmproj_path), verbose=False
            )

        mtmd_cpp = getattr(handler, "_mtmd_cpp", None)
        if mtmd_cpp is None:
            try:
                import llama_cpp.mtmd_cpp as mtmd_cpp
            except ImportError as exc:
                raise MissingDependencyError(
                    "The installed llama-cpp-python has no MTMD bindings; install the "
                    '[llamacpp] extra with `pip install "ocrmypdf-nuqta[llamacpp]"`'
                ) from exc
        handler._mtmd_cpp = _MTMDCppProxy(mtmd_cpp, self.image_max_tokens)

        n_batch = min(self.n_ctx, 2048)
        return Llama(
            model_path=str(self.model_path),
            chat_handler=handler,
            n_ctx=self.n_ctx,
            n_batch=n_batch,
            n_ubatch=min(512, n_batch),
            n_threads=self.threads,
            n_threads_batch=self.threads,
            n_gpu_layers=0,
            verbose=False,
        )

    def _generate_cli(self, image_path: Path, prompt: str, max_new_tokens: int) -> str:
        assert self.cli_path is not None
        command = [
            self.cli_path,
            "-m",
            str(self.model_path),
            "--mmproj",
            str(self.mmproj_path),
            "--image",
            str(image_path),
            "-p",
            prompt,
            "--temp",
            "0",
            "-c",
            str(self.n_ctx),
            "--image-max-tokens",
            str(self.image_max_tokens),
            "-n",
            str(max_new_tokens),
            "-t",
            str(self.threads),
            "-ngl",
            "0",
            "--no-warmup",
            "--jinja",
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or "").strip()[-2000:]
            raise RuntimeError(
                f"{CLI_RUNTIME} failed with exit code {completed.returncode}"
                + (f": {detail}" if detail else "")
            )
        return completed.stdout or ""

    def _generate_python(self, png_bytes: bytes, prompt: str, max_new_tokens: int) -> str:
        if self._llama is None:
            raise RuntimeError("llama-cpp-python runtime is not initialized")
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        response = self._llama.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            repeat_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
        )
        try:
            return response["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"unexpected llama-cpp-python response shape: {response!r}"
            ) from exc

    def read_many(
        self,
        srcs: list,
        mode: str = "as-written",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        *,
        ordinary_script: bool = False,
        **_kwargs,
    ):
        """Read images with Nuqta's prompt and return :class:`nuqta.Result` objects."""
        from nuqta import (
            MODES,
            PROMPTS,
            Page,
            Result,
            read_fields,
            to_ordinary_script,
        )
        from nuqta.preprocess import load_image, prepare
        from nuqta.text import clean

        if mode not in MODES + ("id",):
            raise ValueError(f"mode must be one of {MODES + ('id',)}")
        prompt = PROMPTS["markdown" if mode == "id" else mode]

        images = [prepare(load_image(src)) for src in srcs]
        texts: list[str] = []

        if self.runtime == CLI_RUNTIME:
            with tempfile.TemporaryDirectory(prefix="ocrmypdf-nuqta-") as work:
                for index, image in enumerate(images):
                    image_path = Path(work) / f"line-{index}.png"
                    image.save(image_path, format="PNG")
                    raw = self._generate_cli(image_path, prompt, max_new_tokens)
                    texts.append(clean(raw))
        else:
            for image in images:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                raw = self._generate_python(
                    buffer.getvalue(), prompt, max_new_tokens
                )
                texts.append(clean(raw))

        results = []
        for text in texts:
            if ordinary_script:
                text = to_ordinary_script(text)
            results.append(Result([Page(text)], mode))
        if mode == "id":
            for result in results:
                result.fields = read_fields(result.text)
        return results


def create_backend(
    *,
    model: str = "nuqta-0.8b",
    llamacpp_model: str | None = None,
    llamacpp_mmproj: str | None = None,
    threads: int | None = None,
    image_max_tokens: int = DEFAULT_IMAGE_MAX_TOKENS,
    n_ctx: int = DEFAULT_N_CTX,
    directory: Path | None = None,
) -> LlamaCppBackend:
    """Validate model files/runtime and construct a :class:`LlamaCppBackend`."""
    resolved = resolve_paths(
        model=model,
        llamacpp_model=llamacpp_model,
        llamacpp_mmproj=llamacpp_mmproj,
        directory=directory,
    )
    ensure_models(resolved)
    runtime = ensure_runtime()
    return LlamaCppBackend(
        model_path=resolved.model_path,
        mmproj_path=resolved.mmproj_path,
        threads=threads,
        image_max_tokens=image_max_tokens,
        n_ctx=n_ctx,
        runtime=runtime,
    )
