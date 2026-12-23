"""Command-line interface for aperture-style-lab."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .config import DEFAULT_PROFILE, get_system_info
from .dataset.matcher import match_folders
from .dataset.store import DatasetStore


def _cmd_info(_args: argparse.Namespace) -> int:
    print(json.dumps(get_system_info(), ensure_ascii=False, indent=2))
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    dataset = match_folders(
        raw_dir=Path(args.raw),
        edited_dir=Path(args.edited),
        dataset_name=args.name,
        profile=args.profile,
        auto_threshold=args.auto_threshold,
        review_threshold=args.review_threshold,
        recursive=not args.no_recursive,
    )
    store = DatasetStore()
    out_path = store.save(dataset)
    print(f"Saved dataset to: {out_path}")
    print(json.dumps(dataset["summary"], ensure_ascii=False, indent=2))
    if dataset["warnings"]:
        print(f"Warnings ({len(dataset['warnings'])}):")
        for w in dataset["warnings"][:10]:
            print(f"  - [{w['error_code']}] {w['filename']}: {w['message']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    url = f"http://{args.host}:{args.port}"
    if args.open:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    print(f"Starting aperture-style-lab studio on {url}")
    uvicorn.run("aperture_style_lab.web.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aperture-style-lab",
        description="Local AI color/tone style training studio for Aperture World Portrait HD",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print environment, GPU, codec, and contract diagnostics")
    p_info.set_defaults(func=_cmd_info)

    p_scan = sub.add_parser("scan", help="Auto-match raw and edited folders and save dataset.json")
    p_scan.add_argument("--name", required=True, help="Dataset name")
    p_scan.add_argument("--raw", required=True, help="Path to raw/original folder (촬영사진모음)")
    p_scan.add_argument("--edited", required=True, help="Path to edited/reference folder (보정후)")
    p_scan.add_argument("--profile", choices=("core13", "full40"), default=DEFAULT_PROFILE)
    p_scan.add_argument("--auto-threshold", type=float, default=0.76)
    p_scan.add_argument("--review-threshold", type=float, default=0.54)
    p_scan.add_argument("--no-recursive", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_serve = sub.add_parser("serve", help="Run the local darkroom review studio web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="Open browser automatically")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
