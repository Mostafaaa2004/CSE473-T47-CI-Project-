"""Thin wrapper forwarding study/single-run invocations to ``madgan.cli``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _resolve_single_run_config(run_ref: str) -> str:
    """Resolve a single run config by path, filename, or ``run_id`` stem."""
    candidates = [
        Path(run_ref).expanduser(),
        PROJECT_ROOT / run_ref,
        PROJECT_ROOT / "configs" / run_ref,
        PROJECT_ROOT / "configs" / f"{run_ref}.yaml",
    ]
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            try:
                return resolved.relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                return str(resolved)
    raise FileNotFoundError(f"Run config not found for --run {run_ref!r}.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a YAML-defined experiment sweep or single --run config via madgan.cli."
    )
    parser.add_argument("--sweep", default=None, help="Path to sweep YAML (e.g. configs/sweeps/m1_ae_sweep.yaml).")
    parser.add_argument(
        "--run",
        default=None,
        help="Run a single experiment by run_id, filename, or config path (works with or without --sweep).",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Allow summarizing incomplete sweeps when other sweep runs have not run.",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Dotted config override in key=value form (repeatable).",
    )
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument("--results-root", default=None, help="Optional results/ directory.")
    parser.add_argument("--member", default=None, help="Team member name passed to run records.")
    parser.add_argument("--ae-checkpoint", default=None, help="Optional AE/VAE checkpoint path.")
    parser.add_argument("--device", default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--dry-run", action="store_true", help="Validate config/wiring without training.")
    args = parser.parse_args(argv)
    if not args.sweep and not args.run:
        parser.error("Provide --sweep, --run, or both.")
    return args


def build_cli_argv(args: argparse.Namespace) -> list[str]:
    """Translate ``run_study.py`` flags into unified ``madgan.cli`` arguments."""
    if args.sweep:
        cmd: list[str] = ["sweep", str(args.sweep)]
        if args.run:
            cmd.extend(["--only", str(args.run), "--partial"])
        elif args.partial:
            cmd.append("--partial")
    else:
        cfg_path = _resolve_single_run_config(str(args.run))
        cmd = ["run", cfg_path]

    for ov in args.override:
        cmd.extend(["-o", str(ov)])
    if args.data_root:
        cmd.extend(["--data-root", str(args.data_root)])
    if args.results_root:
        cmd.extend(["--results-root", str(args.results_root)])
    if args.member:
        cmd.extend(["--member", str(args.member)])
    if args.ae_checkpoint:
        cmd.extend(["--ae-checkpoint", str(args.ae_checkpoint)])
    if args.device and args.device != "auto":
        cmd.extend(["--device", str(args.device)])
    if args.dry_run:
        cmd.append("--dry-run")
    return cmd


def main(argv: list[str] | None = None) -> int:
    from madgan.cli import main as cli_main

    args = parse_args(argv)
    cli_argv = build_cli_argv(args)
    return cli_main(cli_argv)


if __name__ == "__main__":
    sys.exit(main())
