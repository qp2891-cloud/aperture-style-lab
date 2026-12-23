"""Command-line interface for aperture-style-lab."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .config import DEFAULT_PROFILE, EXPORTS_DIR, PROJECT_ROOT, get_system_info
from .dataset.matcher import match_folders
from .dataset.store import DatasetStore


def _cmd_info(_args: argparse.Namespace) -> int:
    print(json.dumps(get_system_info(), ensure_ascii=False, indent=2))
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    raw_dir = args.raw.strip().strip('"').strip("'").strip()
    edited_dir = args.edited.strip().strip('"').strip("'").strip()
    dataset = match_folders(
        raw_dir=Path(raw_dir),
        edited_dir=Path(edited_dir),
        dataset_name=args.name,
        profile=args.profile,
        auto_threshold=args.auto_threshold,
        review_threshold=args.review_threshold,
        recursive=not args.no_recursive,
        full_visual_scan=bool(args.full_visual_scan),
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
        if "hd_feature_parity" in report:
            print(f"Gate 3 — 36D HD Feature Parity (limit < {report['limits']['hd_feature_max_abs_err']:.1e}):")
            for r in report["hd_feature_parity"]:
                tag = "PASS" if r["passed"] else "FAIL"
                print(
                    f"  [{tag}] {r['name']:<28} max_err={r['max_abs_err']:.3e}  "
                    f"baseline_match={r['baseline_policy_match']}"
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


def _cmd_train_hd_policy(args: argparse.Namespace) -> int:
    from .hd.policy_train import train_hd_policy_model

    store = DatasetStore()

    def _on_progress(cur: int, total: int, val_mae: float) -> None:
        print(f"[hd_policy] {cur}/{total}  val_mae={val_mae:.4f}", flush=True)

    rep = train_hd_policy_model(
        store,
        args.dataset,
        args.policy,
        profile=args.profile,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        device=args.device,
        exports_dir=Path(args.out_dir),
        progress_cb=_on_progress,
    )
    print(json.dumps({"metrics": rep["metrics"], "export": rep["export"]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_tune_hd_dpo(args: argparse.Namespace) -> int:
    from .hd.policy_train import tune_hd_policy_with_preferences

    store = DatasetStore()
    res = tune_hd_policy_with_preferences(
        store,
        args.dataset,
        args.policy,
        profile=args.profile,
        steps=args.steps,
        beta=args.beta,
        device=args.device,
        exports_dir=Path(args.out_dir),
    )
    print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, ensure_ascii=False, indent=2))
    return 0


def _cmd_train_hd_pixel(args: argparse.Namespace) -> int:
    from .hd.pixel_train import train_hd_pixel_model

    store = DatasetStore()

    def _on_progress(cur: int, total: int, loss: float) -> None:
        print(f"[hd_pixel] {cur}/{total}  loss={loss:.5f}", flush=True)

    rep = train_hd_pixel_model(
        store,
        args.dataset,
        args.model,
        arch=args.arch,
        preset=args.preset,
        steps=args.steps,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        real_pair_ratio=args.real_pair_ratio,
        perceptual_mode=args.perceptual,
        warm_start_checkpoint=args.warm_start,
        device=args.device,
        exports_dir=Path(args.out_dir),
        progress_cb=_on_progress,
    )
    print(
        json.dumps(
            {
                "metrics": rep["metrics"],
                "export": rep["export"],
                "verification": rep["verification"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if rep["verification"].get("passed", False) else 1


def _cmd_export_hd_pixel(args: argparse.Namespace) -> int:
    from .hd.pixel_export import export_hd_pixel_package
    from .hd.pixel_models import load_hd_pixel_checkpoint

    model, meta = load_hd_pixel_checkpoint(Path(args.checkpoint), device="cpu")
    info = export_hd_pixel_package(
        model,
        args.model,
        out_root=Path(args.out_dir),
        training_stats=meta.get("training_stats"),
        opset=17,
        verify=True,
    )
    print(json.dumps({k: v for k, v in info.items() if k != "manifest"}, ensure_ascii=False, indent=2))
    return 0 if info["verification"].get("passed", False) else 1


def _cmd_verify_hd(args: argparse.Namespace) -> int:
    from .hd.pixel_export import verify_exported_hd_onnx
    from .hd.pixel_models import load_hd_pixel_checkpoint

    model, _ = load_hd_pixel_checkpoint(Path(args.checkpoint), device="cpu")
    res = verify_exported_hd_onnx(Path(args.onnx), model)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["passed"] else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from .web.auth import resolve_pin_config, validate_pin_format
    from .web.qr_terminal import format_mobile_startup_banner

    explicit_pin = getattr(args, "pin", None)
    require_local = bool(getattr(args, "pin_require_local", False))
    show_qr = bool(getattr(args, "qr", False)) or args.host in ("0.0.0.0", "::")

    if explicit_pin is not None and explicit_pin != "":
        try:
            clean_pin = validate_pin_format(explicit_pin)
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        os.environ["APERTURE_MOBILE_PIN"] = clean_pin

    if require_local:
        os.environ["APERTURE_PIN_BYPASS_LOCAL"] = "0"

    eff_pin, _ = resolve_pin_config(
        PROJECT_ROOT,
        explicit_pin=explicit_pin,
        explicit_bypass_local=(False if require_local else None),
    )
    if eff_pin:
        try:
            validate_pin_format(eff_pin)
        except ValueError as exc:
            print(f"[ERROR] Invalid PIN in .env / environment: {exc}", file=sys.stderr)
            return 2

    open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{open_host}:{args.port}"
    if args.open:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()

    if show_qr:
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        print(
            format_mobile_startup_banner(
                host=args.host,
                port=args.port,
                pin_enabled=bool(eff_pin),
            ),
            flush=True,
        )
    else:
        print(f"Starting aperture-style-lab studio on {url}", flush=True)

    uvicorn.run(
        "aperture_style_lab.web.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aperture-style-lab",
        description="Local AI color/tone style & Track 2 HD training studio for Aperture World Portrait HD",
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
    p_scan.add_argument(
        "--full-visual-scan",
        action="store_true",
        help="Disable fast filename-first scan and visually scan every raw image",
    )
    p_scan.set_defaults(func=_cmd_scan)

    p_gv = sub.add_parser("golden-verify", help="Verify 68D features, 3-sample renderer, and 36D HD parity")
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

    p_hdp = sub.add_parser("train-hd-policy", help="Train Track 2-A HD policy MLP (<100KB FP32 ONNX)")
    p_hdp.add_argument("--dataset", required=True, help="Saved dataset name")
    p_hdp.add_argument("--policy", required=True, help="Output HD policy package name")
    p_hdp.add_argument("--profile", choices=("hd_core9", "hd_full15"), default="hd_core9")
    p_hdp.add_argument("--epochs", type=int, default=160)
    p_hdp.add_argument("--hidden-dim", type=int, default=64)
    p_hdp.add_argument("--device", default="auto")
    p_hdp.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_hdp.set_defaults(func=_cmd_train_hd_policy)

    p_hddpo = sub.add_parser("tune-hd-dpo", help="Tune Track 2-A HD policy via Cauchy DPO")
    p_hddpo.add_argument("--dataset", required=True, help="Saved dataset name")
    p_hddpo.add_argument("--policy", required=True, help="HD policy package name")
    p_hddpo.add_argument("--profile", choices=("hd_core9", "hd_full15"), default="hd_core9")
    p_hddpo.add_argument("--steps", type=int, default=60)
    p_hddpo.add_argument("--beta", type=float, default=2.0)
    p_hddpo.add_argument("--device", default="auto")
    p_hddpo.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_hddpo.set_defaults(func=_cmd_tune_hd_dpo)

    p_hdx = sub.add_parser("train-hd-pixel", help="Fine-tune Track 2-B HD pixel model (FP16 ONNX)")
    p_hdx.add_argument("--dataset", required=True, help="Saved dataset name")
    p_hdx.add_argument("--model", required=True, help="Output HD pixel model package name")
    p_hdx.add_argument("--arch", choices=("nafnet_lite_1x", "span_lite_2x"), default="nafnet_lite_1x")
    p_hdx.add_argument("--preset", choices=("light", "medium", "heavy"), default="medium")
    p_hdx.add_argument("--steps", type=int, default=80)
    p_hdx.add_argument("--batch-size", type=int, default=4)
    p_hdx.add_argument("--patch-size", type=int, default=128)
    p_hdx.add_argument("--real-pair-ratio", type=float, default=0.0)
    p_hdx.add_argument("--perceptual", choices=("auto", "lpips", "torchvision", "builtin"), default="auto")
    p_hdx.add_argument("--warm-start", default=None, help="Optional .pt checkpoint path")
    p_hdx.add_argument("--device", default="auto")
    p_hdx.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_hdx.set_defaults(func=_cmd_train_hd_pixel)

    p_hde = sub.add_parser("export-hd-pixel", help="Export Track 2-B checkpoint to FP16 ONNX + hd_manifest.json")
    p_hde.add_argument("--checkpoint", required=True)
    p_hde.add_argument("--model", required=True)
    p_hde.add_argument("--out-dir", default=str(EXPORTS_DIR))
    p_hde.set_defaults(func=_cmd_export_hd_pixel)

    p_hdv = sub.add_parser("verify-hd", help="Run 4-stage browser compatibility verification on HD FP16 ONNX")
    p_hdv.add_argument("--onnx", required=True)
    p_hdv.add_argument("--checkpoint", required=True)
    p_hdv.set_defaults(func=_cmd_verify_hd)

    p_serve = sub.add_parser("serve", help="Run the local darkroom review studio web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="Open browser automatically")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.add_argument("--pin", default=None, help="Optional 4-6 digit PIN lock for LAN/external access")
    p_serve.add_argument("--qr", action="store_true", help="Print LAN mobile URL and scannable terminal QR code")
    p_serve.add_argument(
        "--pin-require-local",
        action="store_true",
        help="Also enforce PIN on localhost (127.0.0.1); by default localhost skips PIN",
    )
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
