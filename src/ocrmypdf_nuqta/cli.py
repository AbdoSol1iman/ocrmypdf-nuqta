"""Command line helpers for ``ocrmypdf-nuqta`` (currently ``download-model``)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import backend_llamacpp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocrmypdf-nuqta",
        description="Helper commands for the ocrmypdf-nuqta OCRmyPDF plugin",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser(
        "download-model",
        help="download the Nuqta 0.8B Q4_K_M GGUF and mmproj f16 files",
        description=(
            "Download the 0.8B Nuqta GGUF model and mmproj f16 projector used by "
            "the llama.cpp backend into ~/.cache/ocrmypdf-nuqta/ (or --cache-dir). "
            "Downloads are resumable and verified by size and SHA-256."
        ),
    )
    download.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="destination directory (default: ~/.cache/ocrmypdf-nuqta)",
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
        target = (
            Path(args.cache_dir).expanduser()
            if args.cache_dir is not None
            else backend_llamacpp.cache_dir()
        )
        try:
            paths = backend_llamacpp.download_models(
                target,
                force=args.force,
                log=print,
            )
        except Exception as exc:  # noqa: BLE001 - returned as a CLI error
            print(f"ocrmypdf-nuqta: model download failed: {exc}", file=sys.stderr)
            return 1
        print(f"Nuqta model files ready in {target}:")
        for path in paths:
            print(f"  {path}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
