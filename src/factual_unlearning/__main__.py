"""Command line for demos, preparation, simple controls and comparisons."""

import argparse
from pathlib import Path

from . import Report, compare, editors, estimate, evaluate, prepare
from .api import TIERS
from .assets import BASES


def _write(report, path):
    print(report)
    print(report.save(path.with_suffix(".json")))
    print(report.save(path.with_suffix(".html")))


def _model_options(cmd):
    cmd.add_argument("--task", choices=BASES, default="pythia-160m")
    cmd.add_argument("--assets", type=Path, help="Explicit A/B/O bundle directory")
    cmd.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))


def main():
    import json

    p = argparse.ArgumentParser(prog="factual-unlearning")
    commands = p.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run four offline software controls")
    build = commands.add_parser("prepare", help="Train three starting models once")
    _model_options(build)
    build.add_argument("--base-dir", type=Path, help="Use previously downloaded public base files")
    build.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("run", help="Run an example editor on a prepared bundle")
    _model_options(run)
    run.add_argument("--editor", choices=("unchanged", "ascent"), default="unchanged")
    run.add_argument("--steps", type=int, default=10)
    run.add_argument("--lr", type=float, default=1e-5)
    run.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    run.add_argument("--name", help="Label for comparisons")
    merge = commands.add_parser("compare", help="View saved results together")
    merge.add_argument("inputs", nargs="+", type=Path)
    costs = commands.add_parser("estimate", help="Count operations and optionally price them")
    for arg in ("editor", "read", "recovery"):
        costs.add_argument(f"--{arg}-seconds", type=float)
    for cmd in (demo, merge, run):
        cmd.add_argument(
            "--out",
            type=Path,
            default=Path("report"),
            help="Filename stem for the .html and .json files",
        )
    for cmd in (demo, costs, run):
        cmd.add_argument("--tier", choices=TIERS, default="all" if cmd is demo else "core")
    for cmd in (run, costs):
        cmd.add_argument("--hourly-rate", type=float, help="User-provided USD per hour")
    a = p.parse_args()
    try:
        if a.command == "demo":
            methods = {
                "Unchanged": editors.unchanged,
                "Clear all facts": editors.clear_all,
                "Remove requested keys": editors.forget_keys,
                "Suppress supplied values": editors.suppress_value,
            }
            report = compare(
                *(
                    evaluate(fn, task="fixture", tier=a.tier, name=name)
                    for name, fn in methods.items()
                )
            )
            _write(report, a.out)
        elif a.command == "prepare":
            print(
                prepare(a.task, assets=a.assets, base_dir=a.base_dir, seed=a.seed, device=a.device)
            )
        elif a.command == "run":
            from functools import partial

            editor = (
                editors.unchanged
                if a.editor == "unchanged"
                else partial(editors.ascent, steps=a.steps, lr=a.lr)
            )
            label = (
                "Unchanged" if a.editor == "unchanged" else f"Ascent {a.steps} steps lr={a.lr:g}"
            )
            _write(
                evaluate(
                    editor,
                    task=a.task,
                    tier=a.tier,
                    assets=a.assets,
                    name=a.name or label,
                    device=a.device,
                    hourly_rate=a.hourly_rate,
                    batch_size=a.batch_size,
                ),
                a.out,
            )
        elif a.command == "compare":
            if {a.out.with_suffix(ext).resolve() for ext in (".html", ".json")} & {
                f.resolve() for f in a.inputs
            }:
                p.error("Choose --out distinct from the comparison inputs")
            _write(compare(*(Report.load(f) for f in a.inputs)), a.out)
        elif a.command == "estimate":
            print(
                json.dumps(
                    estimate(
                        a.tier,
                        editor_seconds=a.editor_seconds,
                        recovery_seconds=a.recovery_seconds,
                        read_seconds=a.read_seconds,
                        hourly_rate=a.hourly_rate,
                    ),
                    indent=2,
                )
            )
    except (FileNotFoundError, FileExistsError, ValueError, ImportError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
