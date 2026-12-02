"""OS-agnostic Python sweep launcher chaining CLI experiments from YAML sweep definitions."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_sweep_commands(
    sweep_path: str | Path,
    data_root: str | None = None,
    results_root: str | None = None,
    member: str | None = None,
    ae_checkpoint: str | None = None,
    dry_run_children: bool = False,
) -> list[list[str]]:
    """Build subprocess commands for every run listed in a sweep YAML file."""
    path = Path(sweep_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Sweep YAML not found: {path}")

    sweep = yaml.safe_load(path.read_text(encoding="utf-8"))
    entrypoint = sweep["entrypoint"]
    runs = sweep["runs"]

    commands: list[list[str]] = []
    for cfg_rel in runs:
        cmd = [sys.executable, "-u", "-m", entrypoint, "--config", str(cfg_rel)]
        if data_root:
            cmd.extend(["--data-root", data_root])
        if results_root:
            cmd.extend(["--results-root", results_root])
        if member:
            cmd.extend(["--member", member])
        if ae_checkpoint and entrypoint == "src.cli.train_cls":
            cmd.extend(["--ae-checkpoint", ae_checkpoint])
        if dry_run_children:
            cmd.append("--dry-run")
        commands.append(cmd)
    return commands


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a YAML-defined experiment sweep.")
    parser.add_argument("--sweep", required=True, help="Path to sweep YAML (e.g. configs/sweeps/m1_ae_sweep.yaml).")
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument("--results-root", default=None, help="Optional results/ directory.")
    parser.add_argument("--member", default=None, help="Team member name passed to child runs.")
    parser.add_argument("--ae-checkpoint", default=None, help="Optional AE checkpoint forwarded to src.cli.train_cls.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    commands = build_sweep_commands(
        sweep_path=args.sweep,
        data_root=args.data_root,
        results_root=args.results_root,
        member=args.member,
        ae_checkpoint=args.ae_checkpoint,
    )
    for cmd in commands:
        printable = " ".join(shlex.quote(part) for part in cmd)
        print(f"[run_study] {printable}")
        if not args.dry_run:
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    if not args.dry_run:
        sweep_path = Path(args.sweep).expanduser()
        if not sweep_path.is_absolute():
            sweep_path = (PROJECT_ROOT / sweep_path).resolve()
        else:
            sweep_path = sweep_path.resolve()
        sweep = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
        if sweep.get("entrypoint") == "src.cli.train_ae" and sweep.get("selection"):
            from src.engine.ae_trainer import summarize_ae_sweep
            from src.utils.config import get_paths

            res_root = (
                Path(args.results_root).expanduser().resolve()
                if args.results_root
                else get_paths(args.data_root)["results_dir"]
            )
            summary = summarize_ae_sweep(sweep_path, results_root=res_root)
            winner = summary["winner"]
            summary_json = (
                res_root / "artifacts" / summary["sweep_id"] / f"{summary['sweep_id']}_summary.json"
            )
            print(
                f"[run_study] AE sweep '{summary['sweep_id']}' winner "
                f"({summary['selection_metric']}): {winner['run_id']} "
                f"| val_mse={winner['best_val_mse']:.6f} "
                f"| ckpt={winner.get('best_checkpoint_rel_path') or winner.get('best_checkpoint_path')} "
                f"| summary={summary_json}"
            )


if __name__ == "__main__":
    main()
