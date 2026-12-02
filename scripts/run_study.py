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


_TASK_TO_ENTRYPOINT = {
    "ae": "src.cli.train_ae",
    "probe": "src.cli.train_cls",
    "classifier": "src.cli.train_cls",
}


def _resolve_single_run_config(run_ref: str) -> tuple[str, str]:
    """Resolve a single run config by path, filename, or run_id stem and infer its CLI entrypoint."""
    candidates = [
        Path(run_ref).expanduser(),
        PROJECT_ROOT / run_ref,
        PROJECT_ROOT / "configs" / run_ref,
        PROJECT_ROOT / "configs" / f"{run_ref}.yaml",
    ]
    resolved: Path | None = None
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            break
    if resolved is None:
        raise FileNotFoundError(f"Run config not found for --run {run_ref!r}.")

    cfg = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    task = str(cfg.get("task", "")).lower()
    if task not in _TASK_TO_ENTRYPOINT:
        raise ValueError(
            f"Unsupported task {task!r} in {resolved}. Expected one of {sorted(_TASK_TO_ENTRYPOINT)}."
        )
    entrypoint = _TASK_TO_ENTRYPOINT[task]
    try:
        cfg_arg = resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        cfg_arg = str(resolved)
    return entrypoint, cfg_arg


def _match_run_in_sweep(runs: list[str], run_filter: str) -> list[str]:
    """Filter sweep run paths by exact config path, filename, stem, or YAML run_id."""
    norm_filter = Path(run_filter).as_posix()
    matched: list[str] = []
    for cfg_rel in runs:
        p = Path(cfg_rel)
        if cfg_rel == run_filter or p.as_posix() == norm_filter or p.name == run_filter or p.stem == run_filter:
            matched.append(cfg_rel)
            continue
        cfg_file = p if p.is_absolute() else (PROJECT_ROOT / p)
        if cfg_file.is_file():
            cfg_data = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            if str(cfg_data.get("run_id", "")) == run_filter:
                matched.append(cfg_rel)
    if not matched:
        raise ValueError(
            f"--run {run_filter!r} did not match any run in sweep ({runs})."
        )
    return matched


def build_sweep_commands(
    sweep_path: str | Path | None = None,
    data_root: str | None = None,
    results_root: str | None = None,
    member: str | None = None,
    ae_checkpoint: str | None = None,
    dry_run_children: bool = False,
    run_filter: str | None = None,
) -> list[list[str]]:
    """Build subprocess commands for a sweep YAML (optionally filtered) or a single --run config."""
    if sweep_path is not None:
        path = Path(sweep_path).expanduser()
        if not path.exists() and not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Sweep YAML not found: {path}")

        sweep = yaml.safe_load(path.read_text(encoding="utf-8"))
        entrypoint = sweep["entrypoint"]
        runs = list(sweep["runs"])
        if run_filter:
            runs = _match_run_in_sweep(runs, run_filter)
    elif run_filter:
        entrypoint, cfg_str = _resolve_single_run_config(run_filter)
        runs = [cfg_str]
    else:
        raise ValueError("Either --sweep or --run must be provided.")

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
    parser = argparse.ArgumentParser(description="Run a YAML-defined experiment sweep or single --run config.")
    parser.add_argument("--sweep", default=None, help="Path to sweep YAML (e.g. configs/sweeps/m1_ae_sweep.yaml).")
    parser.add_argument(
        "--run",
        default=None,
        help="Run a single experiment by run_id, filename, or config path (works with or without --sweep).",
    )
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument("--results-root", default=None, help="Optional results/ directory.")
    parser.add_argument("--member", default=None, help="Team member name passed to child runs.")
    parser.add_argument("--ae-checkpoint", default=None, help="Optional AE checkpoint forwarded to src.cli.train_cls.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)
    if not args.sweep and not args.run:
        parser.error("Provide --sweep, --run, or both.")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    commands = build_sweep_commands(
        sweep_path=args.sweep,
        data_root=args.data_root,
        results_root=args.results_root,
        member=args.member,
        ae_checkpoint=args.ae_checkpoint,
        run_filter=args.run,
    )
    for cmd in commands:
        printable = " ".join(shlex.quote(part) for part in cmd)
        print(f"[run_study] {printable}")
        if not args.dry_run:
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    if not args.dry_run and args.sweep and not args.run:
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
