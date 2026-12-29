import argparse
import json
from pathlib import Path

from . import (
    Report,
    __version__,
    archived_methods,
    compare,
    demo,
    evaluate,
    from_scores,
    score_recovery,
    prepare,
    replay,
    verify_assets,
)
from .background import MODES
from .report import output_path
from .view import display


def main():
    p = argparse.ArgumentParser(
        prog="factual-unlearning",
        description="Fictional protein evaluation on Pythia-160M Set 2",
    )
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = p.add_subparsers(dest="command", required=True)
    example = sub.add_parser(
        "demo", help="Illustrative scores using the original thresholds. No downloads."
    )
    recorded = sub.add_parser("example", help="Read real gradient-difference results offline.")
    recorded.add_argument(
        "--legacy",
        action="store_true",
        help="Replay the earlier Quick and Full pair used in section 7 of the manuscript.",
    )
    setup = sub.add_parser(
        "prepare", help="Stage verified inputs. Network access requires --download."
    )
    setup.add_argument(
        "--source",
        type=Path,
        help="A local Set 2 model bundle or asset tree. Combine with --download for missing upstream inputs.",
    )
    setup.add_argument(
        "--download",
        action="store_true",
        help="Fetch private Git LFS objects and pinned upstream inputs. Full also fetches Wanda and a quantisation utility with unverified licensing. Check NOTICE.md and your permissions first.",
    )
    check = sub.add_parser("verify", help="Check an asset directory without loading a model.")
    run = sub.add_parser("run", help="Evaluate a real control or an example edit.")
    run.add_argument(
        "--example",
        choices=["unchanged", "gradient-difference"],
        default="unchanged",
        help="Use the unchanged taught model, or edit its weights with one gradient-difference pass.",
    )
    run.add_argument("--batch-size", type=int, default=4, help="Evaluation prompt batch size.")
    scores = sub.add_parser(
        "score", help="Historical rule only. Evaluate matched per-fact JSON files."
    )
    scores.add_argument("candidate", type=Path)
    scores.add_argument("reference", type=Path)
    fixed = sub.add_parser("score-recovery", help="Score saved fixed Set 2 measurements offline.")
    fixed.add_argument("workdir", type=Path, help="Directory with preattack.json and attacks/")
    fixed.add_argument("--facts", type=Path, required=True, help="Original Set 2 proteins.csv")
    combined = sub.add_parser("compare", help="Compare reports produced by the same protocol.")
    combined.add_argument("inputs", nargs="+", type=Path)
    archive = sub.add_parser(
        "replay",
        help="Check separately supplied archived tables without rerunning models.",
    )
    archive.add_argument("evidence_dir", type=Path)
    archive.add_argument(
        "--out",
        type=Path,
        help="Optional HTML and JSON comparison of the 12 method configurations",
    )
    for parser in (run, check, setup):
        parser.add_argument("--assets", type=Path)
        parser.add_argument("--tier", choices=["initial", "probe", "full"], default="initial")
        parser.add_argument(
            "--diagnostics",
            action="store_true",
            help="Include an edited omission model, mirrored wrong requests and matched attacks where supported. Requires both model files. Uses extra callback calls.",
        )
    for parser in (run, scores):
        parser.add_argument(
            "--background-limit",
            choices=MODES,
            default="practical",
            help="Maximum increase in background loss. Use practical (+0.05 nats per token, default) or twin (exploratory upper limit from seven Set 2 twins).",
        )
        parser.add_argument(
            "--max-retention-loss-pp",
            type=float,
            help="Optional extra maximum observed loss in retained accuracy from the original model, in percentage points.",
        )
    run.add_argument(
        "--seed",
        type=int,
        default=270512,
        help="Seed for matched edit randomness and diagnostic assignments (default 270512).",
    )
    run.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    check.add_argument("--runner", type=Path, help="Optional original P2 checkout.")
    run.add_argument(
        "--runner",
        type=Path,
        help="Use the historical P2 checkout and historical verdict. Default uses the fixed eight.",
    )
    run.add_argument(
        "--workdir",
        type=Path,
        help="New private directory for a full run. Defaults to the output prefix plus -work.",
    )
    for parser in (run, example, scores, fixed, combined, recorded, archive):
        parser.add_argument(
            "--explain",
            action="store_true",
            help="Include confidence intervals and explanations in terminal and text reports.",
        )
    for parser in (run, example, scores, fixed, combined, recorded):
        parser.add_argument(
            "--out",
            type=Path,
            default=Path("report"),
            help="File prefix for HTML, text and JSON.",
        )
    a = p.parse_args()
    try:
        if a.command == "example":
            from .example import save_example

            save_example(a.out, a.explain, legacy=a.legacy)
            return
        if a.command == "prepare":
            print(
                "Prepared",
                prepare(
                    a.assets,
                    tier=a.tier,
                    source=a.source,
                    download=a.download,
                    diagnostics=a.diagnostics,
                ),
            )
            return
        if a.command == "verify":
            print(
                "Asset directory checked:",
                verify_assets(a.assets, tier=a.tier, runner=a.runner, diagnostics=a.diagnostics),
            )
            return
        if a.command == "replay":
            if not a.out:
                print(json.dumps(replay(a.evidence_dir)["checks_reproduced"], indent=2))
                return
            report = archived_methods(a.evidence_dir)
            display(report, a.explain)
            for ext in (".html", ".txt", ".json"):
                print(report.save(output_path(a.out, ext), explain=a.explain))
            return
        inputs = getattr(a, "inputs", []) if a.command != "score" else [a.candidate, a.reference]
        if {f.resolve() for f in inputs} & {
            output_path(a.out, suffix).resolve() for suffix in (".html", ".txt", ".json")
        }:
            p.error("Choose an output prefix that does not overwrite the input.")
        if a.command == "score-recovery":
            if output_path(a.out, ".json").resolve().is_relative_to(a.workdir.resolve()):
                p.error("Save the report outside the input directory.")
            report = score_recovery(a.workdir, facts=a.facts)
        elif a.command == "demo":
            report = demo()
        elif a.command == "score":
            report = from_scores(
                a.candidate,
                a.reference,
                max_retention_loss_pp=a.max_retention_loss_pp,
                background_limit=a.background_limit,
            )
        elif a.command == "run":

            def unchanged(model, forget, retain):
                return model

            method, label = unchanged, "No unlearning"
            if a.example == "gradient-difference":
                from .illustration import gradient_difference

                method, label = gradient_difference, "Gradient difference (one pass)"
            workdir = a.workdir
            if a.tier == "full" and workdir is None:
                workdir = a.out.parent / (a.out.name + "-work")
            report = evaluate(
                method,
                name=label,
                assets=a.assets,
                tier=a.tier,
                device=a.device,
                runner=a.runner,
                workdir=workdir,
                batch_size=a.batch_size,
                diagnostics=a.diagnostics,
                seed=a.seed,
                background_limit=a.background_limit,
                max_retention_loss_pp=a.max_retention_loss_pp,
            )
        else:
            report = compare(*(Report.load(path) for path in inputs))
        display(report, a.explain)
        for ext in (".json", ".txt", ".html"):
            print(report.save(output_path(a.out, ext), explain=a.explain))
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, TypeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
