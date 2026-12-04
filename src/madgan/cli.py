"""Unified CLI entry point for ``madgan run | sweep | eval | status | finish | report``."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from typing import Any

from madgan.core.config import parse_cli_overrides
from madgan.experiments.evaluate import evaluate_checkpoint
from madgan.experiments.report import generate_report
from madgan.experiments.runner import (
    build_model_from_cfg,
    build_optimizer_for_model,
    finish,
    format_status_table,
    resolve_config_and_guard,
    run,
    status,
)
from madgan.experiments.study import (
    _filter_sweep_runs,
    _load_sweep_spec,
    apply_trial_overrides,
    run_study,
)
from madgan.losses.reconstruction import build_loss
from madgan.optim.factories import build_scheduler


def _dry_run_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate config and wire model, loss, optimizer, and scheduler without training."""
    dry_cfg = copy.deepcopy(cfg)
    if dry_cfg.get("trials"):
        dry_cfg = apply_trial_overrides(dry_cfg, dry_cfg["trials"][0])
    if str(dry_cfg["model"].get("type", "")) == "resnet18":
        dry_cfg["model"]["pretrained"] = False

    model = build_model_from_cfg(dry_cfg)
    loss_cfg = dry_cfg.get("loss") or (
        {"type": "vae_elbo"}
        if dry_cfg.get("task") == "vae"
        else ({"type": "ae_mse"} if dry_cfg.get("task") in ("ae", "vaegan") else {"type": "cross_entropy"})
    )
    loss_fn = build_loss(loss_cfg)
    optimizer = build_optimizer_for_model(model, dry_cfg) or model.configure_optimizers()
    opt_obj = optimizer[0] if isinstance(optimizer, tuple) else optimizer
    if isinstance(opt_obj, dict):
        opt_obj = next(iter(opt_obj.values()))
    sched = build_scheduler(opt_obj, dry_cfg.get("scheduler"), total_steps=10)
    del sched
    return {
        "run_id": str(dry_cfg["run_id"]),
        "task": str(dry_cfg["task"]),
        "model": type(model).__name__,
        "loss": type(loss_fn).__name__,
        "num_params": int(model.num_parameters()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="madgan",
        description="Unified CLI for madgan training, sweeps, evaluation, monitoring, and reporting.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # madgan run
    p_run = sub.add_parser("run", help="Run or resume a single experiment config or trial suite.")
    p_run.add_argument("config", help="Path to experiment YAML config.")
    p_run.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Dotted config override in key=value form (repeatable).",
    )
    p_run.add_argument("--data-root", default=None, help="Project root containing data/.")
    p_run.add_argument("--results-root", default=None, help="Directory for results/ outputs.")
    p_run.add_argument("--member", default=None, help="Team member name for run telemetry.")
    p_run.add_argument("--ae-checkpoint", default=None, help="AE/VAE checkpoint path.")
    p_run.add_argument("--device", default="auto", help="Device ('auto', 'cpu', 'cuda', ...).")
    p_run.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard logging.")
    p_run.add_argument("--no-live-plot", action="store_true", help="Disable live notebook figure.")
    p_run.add_argument("--dry-run", action="store_true", help="Validate config & wiring only.")

    # madgan sweep
    p_sweep = sub.add_parser("sweep", help="Execute a YAML-defined sweep in-process.")
    p_sweep.add_argument("sweep_yaml", help="Path to sweep YAML (e.g. configs/sweeps/m1_ae_sweep.yaml).")
    p_sweep.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Filter sweep runs by run_id, stem, filename, or config path.",
    )
    p_sweep.add_argument(
        "--partial",
        action="store_true",
        help="Allow summarizing completed runs when other sweep runs have not run yet.",
    )
    p_sweep.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Dotted config override in key=value form (repeatable).",
    )
    p_sweep.add_argument("--data-root", default=None, help="Project root containing data/.")
    p_sweep.add_argument("--results-root", default=None, help="Directory for results/ outputs.")
    p_sweep.add_argument("--member", default=None, help="Team member name for run telemetry.")
    p_sweep.add_argument("--ae-checkpoint", default=None, help="AE/VAE checkpoint path.")
    p_sweep.add_argument("--device", default="auto", help="Device ('auto', 'cpu', 'cuda', ...).")
    p_sweep.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard logging.")
    p_sweep.add_argument("--no-live-plot", action="store_true", help="Disable live notebook figure.")
    p_sweep.add_argument("--dry-run", action="store_true", help="Validate sweep configs & wiring only.")

    # madgan eval
    p_eval = sub.add_parser("eval", help="Evaluate any saved checkpoint on VAL or TEST.")
    p_eval.add_argument("checkpoint", help="Path to .pt file or checkpoint_id in checkpoints.csv.")
    p_eval.add_argument("--split", required=True, choices=["val", "test"], help="Evaluation split.")
    p_eval.add_argument("--verify-sha256", action="store_true", help="Verify SHA-256 against checkpoints.csv.")
    p_eval.add_argument("--save-cm", action="store_true", help="Save confusion matrix TXT/PNG.")
    p_eval.add_argument(
        "--update-run-record",
        action="store_true",
        help="Update results/runs/<run_id>.json with evaluated split metrics.",
    )
    p_eval.add_argument("--data-root", default=None, help="Project root containing data/.")
    p_eval.add_argument("--results-root", default=None, help="Directory for results/ outputs.")
    p_eval.add_argument("--device", default="auto", help="Device ('auto', 'cpu', 'cuda', ...).")

    # madgan status
    p_status = sub.add_parser("status", help="Inspect running, interrupted, and completed runs.")
    p_status.add_argument("--results-root", default=None, help="Directory for results/ outputs.")
    p_status.add_argument("--data-root", default=None, help="Project root containing data/.")
    p_status.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # madgan finish
    p_finish = sub.add_parser("finish", help="Finalize an interrupted run from best.pt or last.pt.")
    p_finish.add_argument("run_id", help="Run identifier inside results/artifacts/<run_id>.")
    p_finish.add_argument("--results-root", default=None, help="Directory for results/ outputs.")
    p_finish.add_argument("--data-root", default=None, help="Project root containing data/.")
    p_finish.add_argument("--device", default="auto", help="Device ('auto', 'cpu', 'cuda', ...).")

    # madgan report
    p_report = sub.add_parser("report", help="Generate adaptive CSV and Markdown comparison reports.")
    p_report.add_argument("--results-root", default=None, help="Directory for results/ outputs.")
    p_report.add_argument("--output-dir", default=None, help="Report output directory.")
    p_report.add_argument("--data-root", default=None, help="Project root containing data/.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        overrides = parse_cli_overrides(args.override)
        if args.dry_run:
            cfg, _ = resolve_config_and_guard(args.config, overrides=overrides or None)
            info = _dry_run_config(cfg)
            print(json.dumps({"dry_run": True, **info}, indent=2))
            return 0
        res = run(
            args.config,
            overrides=overrides or None,
            data_root=args.data_root,
            results_root=args.results_root,
            member=args.member,
            ae_checkpoint=args.ae_checkpoint,
            device=args.device,
            enable_tensorboard=not args.no_tensorboard,
            live_plot=not args.no_live_plot,
        )
        print(
            json.dumps(
                {
                    "run_id": res.run_id,
                    "status": res.status,
                    "metrics": res.metrics,
                    "checkpoint_path": res.checkpoint_path,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "sweep":
        overrides = parse_cli_overrides(args.override)
        if args.dry_run:
            sweep = _load_sweep_spec(args.sweep_yaml)
            selected = _filter_sweep_runs(list(sweep.get("runs") or []), args.only)
            validated = []
            for entry in selected:
                cfg, _ = resolve_config_and_guard(entry, overrides=overrides or None)
                validated.append(_dry_run_config(cfg))
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "sweep_id": sweep.get("sweep_id"),
                        "runs": validated,
                    },
                    indent=2,
                )
            )
            return 0
        summary = run_study(
            args.sweep_yaml,
            overrides=overrides or None,
            only=args.only,
            partial=args.partial,
            data_root=args.data_root,
            results_root=args.results_root,
            ae_checkpoint=args.ae_checkpoint,
            member=args.member,
            device=args.device,
            enable_tensorboard=not args.no_tensorboard,
            live_plot=not args.no_live_plot,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "eval":
        res = evaluate_checkpoint(
            args.checkpoint,
            split=args.split,
            verify_sha256=args.verify_sha256,
            save_cm=args.save_cm,
            update_run_record=args.update_run_record,
            data_root=args.data_root,
            results_root=args.results_root,
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "status":
        rows = status(results_root=args.results_root, data_root=args.data_root)
        if args.as_json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_status_table(rows))
        return 0

    if args.command == "finish":
        res = finish(
            args.run_id,
            results_root=args.results_root,
            data_root=args.data_root,
            device=args.device,
        )
        print(
            json.dumps(
                {
                    "run_id": res.run_id,
                    "status": res.status,
                    "metrics": res.metrics,
                    "checkpoint_path": res.checkpoint_path,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "report":
        from madgan.experiments.runner import _resolve_results_root

        res_root = _resolve_results_root(
            results_root=args.results_root, data_root=args.data_root
        )
        rep = generate_report(
            res_root,
            output_dir=args.output_dir,
            data_root=args.data_root,
        )
        print(json.dumps(rep, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
