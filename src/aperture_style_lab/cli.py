"""Command-line interface for aperture-style-lab."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .config import DEFAULT_PROFILE, EXPORTS_DIR, get_system_info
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


def _cmd_golden_verify(args: argparse.Namespace) -> int:
    from .renderer.golden_verify import run_golden_verification

    report = run_golden_verification()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(f"=== Golden Verification: {status} ===")
        print(f"Gate 1 — 68D Feature Parity (limit < {report['limits']['feature_max_abs_err']:.1e}):")
        for r in report["feature_parity"]:
            tag = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [{tag}] {r['name']:<28} max_err={r['max_abs_err']:.3e}  heuristic_match={r['heuristic_base_match']}"
            )
        print(
            f"Gate 2 — Renderer Parity (tone < {report['limits']['tone_mae_u8']} u8, "
            f"full < {report['limits']['full_mae_u8']} u8):"
        )
        for r in report["renderer_parity"]:
            tag = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [{tag}] {r['name']:<28} ({r['profile']}) "
                f"tone_mae={r['tone_mae_u8']:.4f} (PSNR {r['tone_psnr_db']} dB)  "
                f"full_mae={r['full_mae_u8']:.4f} (PSNR {r['full_psnr_db']} dB)  "
                f"smooth_mae={r['smooth_full_mae_u8']:.4f}"
            )
    return 0 if report["passed"] else 1


def _cmd_fit(args: argparse.Namespace) -> int:
    from .renderer.inverse_fit import fit_dataset

    store = DatasetStore()

    def _on_progress(cur: int, total: int, name: str) -> None:
        print(f"[{cur}/{total}] Fitting {name} ...", flush=True)

    payload = fit_dataset(
        store,
        args.dataset,
        profile=args.profile,
        steps=args.steps,
        resolution=args.resolution,
        prior_weight=args.prior_weight,
        reg_weight=args.reg_weight,
        device=args.device,
        progress_cb=_on_progress,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .training.train import train_style_model

    store = DatasetStore()

    def _on_progress(stage: str, cur: int, total: int, val: float) -> None:
        label = "Stage A val_mae" if stage == "stage_a" else "Stage B e2e_loss"
        print(f"[{stage}] {cur}/{total}  {label}={val:.4f}", flush=True)

    report = train_style_model(
        store,
        args.dataset,
        args.style,
        profile=args.profile,
        epochs=args.epochs,
        e2e_epochs=args.e2e_epochs,
        prior_weight=args.prior_weight,
        device=args.device,
        exports_dir=Path(args.out_dir),
        run_golden=args.run_golden,
        progress_cb=_on_progress,
    )
    print(json.dumps({"metrics": report["metrics"], "export": report["export"]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from .io.manifest import TrainingStats
    from .training.export_onnx import export_style_package
    from .training.model import load_checkpoint

    model, meta = load_checkpoint(Path(args.checkpoint), device="cpu")
    stats = TrainingStats.model_validate(meta.get("training_stats", {})) if meta.get("training_stats") else None
    info = export_style_package(
        model,
        args.style,
        out_root=Path(args.out_dir),
        training_stats=stats,
        opset=17,
        verify=True,
    )
    print(json.dumps({k: v for k, v in info.items() if k != "manifest"}, ensure_ascii=False, indent=2))
    return 0


def _cmd_tune_dpo(args: argparse.Namespace) -> int:
    from .training.preference import tune_model_with_preferences

    store = DatasetStore()
    res = tune_model_with_preferences(
        store,
        args.dataset,
        args.style,
        profile=args.profile,
        steps=args.steps,
        beta=args.beta,
        device=args.device,
        exports_dir=Path(args.out_dir),
    )
    print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, ensure_ascii=False, indent=2))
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

    p_gv = sub.add_parser("golden-verify", help="Verify 68D feature and 3-sample JS/PyTorch renderer parity")
    p_gv.add_argument("--json", action="store_true", help="Output raw JSON report")
    p_gv.set_defaults(func=_cmd_golden_verify)

    p_fit = sub.add_parser("fit", help="Inverse-fit Aperture sliders on confirmed pairs of a dataset")
    p_fit.add_argument("--dataset", required=True, help="Saved dataset name")
    p_fit.add_argument("--profile", choices=("core13", "full40"), default=DEFAULT_PROFILE)
    p_fit.add_argument("--steps", type=int, default=220)
    p_fit.add_argument("--resolution", type=int, default=384)
    p_fit.add_argument("--prior-weight", type=float, default=0.08)
    p_fit.add_argument("--reg-weight", type=float, default=0.004)
    p_fit.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_fit.set_defaults(func=_cmd_fit)

    p_train = sub.add_parser("train", help="Train StylePredictorMLP (2-stage) and export <100KB ONNX + manifest")
    p_train.add_argument("--dataset", required=True, help="Saved dataset name")
    p_train.add_argument("--style", required=True, help="Output style package name")
    p_train.add_argument("--profile", choices=("core13", "full40"), default=DEFAULT_PROFILE)
    p_train.add_argument("--epochs", type=int, default=180)
    p_train.add_argument("--e2e-epochs", type=int, default=30)
    p_train.add_argument("--prior-weight", type=float, default=0.05)
    p_train.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_train.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_train.add_argument("--run-golden", action="store_true", help="Embed live golden verification stats")
    p_train.set_defaults(func=_cmd_train)

    p_exp = sub.add_parser("export", help="Export a saved .pt checkpoint to ONNX + style_manifest.json")
    p_exp.add_argument("--checkpoint", required=True, help="Path to model.pt checkpoint")
    p_exp.add_argument("--style", required=True, help="Output style package name")
    p_exp.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_exp.set_defaults(func=_cmd_export)

    p_dpo = sub.add_parser("tune-dpo", help="Fine-tune model via DPO on workspace feedback_logs.jsonl")
    p_dpo.add_argument("--dataset", required=True, help="Saved dataset name")
    p_dpo.add_argument("--style", required=True, help="Style package name")
    p_dpo.add_argument("--profile", choices=("core13", "full40"), default=DEFAULT_PROFILE)
    p_dpo.add_argument("--steps", type=int, default=60)
    p_dpo.add_argument("--beta", type=float, default=2.0)
    p_dpo.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p_dpo.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_dpo.set_defaults(func=_cmd_tune_dpo)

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
