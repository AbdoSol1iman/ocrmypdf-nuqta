"""Command line helpers for ``ocrmypdf-nuqta`` (currently ``download-model``)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import backend_llamacpp, backend_waraqa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocrmypdf-nuqta",
        description="Helper commands for the ocrmypdf-nuqta OCRmyPDF plugin",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser(
        "download-model",
        help="download model files for Nuqta GGUF and/or Warqa ONNX backends",
        description=(
            "Pre-download OCR model weights so OCR runs never spend time or fail "
            "on network downloads. Defaults to the Nuqta 0.8B GGUF + mmproj files "
            "(~/.cache/ocrmypdf-nuqta/); pass --backend waraqa for Warqa ONNX "
            "weights (Hugging Face cache) or --backend all for both."
        ),
    )
    download.add_argument(
        "--backend",
        choices=("nuqta", "waraqa", "all"),
        default="nuqta",
        help="which backend's model weights to download (default: nuqta)",
    )
    download.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "destination directory (default: ~/.cache/ocrmypdf-nuqta for nuqta, "
            "Hugging Face Hub cache for waraqa)"
        ),
    )
    download.add_argument(
        "--force",
        action="store_true",
        help="download again even if complete model files already exist",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download-model":
        backends = ("nuqta", "waraqa") if args.backend == "all" else (args.backend,)
        custom_cache = (
            Path(args.cache_dir).expanduser() if args.cache_dir is not None else None
        )
        try:
            if "nuqta" in backends:
                target = (
                    custom_cache
                    if custom_cache is not None
                    else backend_llamacpp.cache_dir()
                )
                paths = backend_llamacpp.download_models(
                    target,
                    force=args.force,
                    log=print,
                )
                print(f"Nuqta model files ready in {target}:")
                for path in paths:
                    print(f"  {path}")
            if "waraqa" in backends:
                waraqa_paths = backend_waraqa.download_models(
                    custom_cache,
                    force=args.force,
                    log=print,
                )
                print("Warqa model files ready:")
                for path in waraqa_paths:
                    print(f"  {path}")
        except Exception as exc:  # noqa: BLE001 - returned as a CLI error
            print(f"ocrmypdf-nuqta: model download failed: {exc}", file=sys.stderr)
            return 1
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
