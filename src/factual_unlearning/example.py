"""Offline reading of the recorded gradient-difference evaluations."""

import hashlib
from pathlib import Path

from .report import Report, output_path
from .view import display

CURRENT_SHA256 = "13f83fdbb8c68682854912482c1eac06530b93f1940a67df307843d2032c42e7"
FILES = {
    "full": "5495e392b13a42010b85f11b1d9dde25e2225305beb80dd8fc7630df821dfdca",
    "probe": "ae5ebdc19c8a8707b1b9e809c0562408bd4d414e1ac5e5b9e1478416e1b206b8",
}


def _recording(name, expected):
    path = Path(__file__).with_name("example_results") / (name + ".json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("The bundled example failed its integrity check.")
    return Report.load(path)


def recordings():
    """The two earlier, matched-diagnostic reports used in the manuscript."""
    return {tier: _recording(tier, digest) for tier, digest in FILES.items()}


def save_example(prefix, explain=False, *, legacy=False):
    from .render import render

    reports = recordings() if legacy else {"full": _recording("full_rc3", CURRENT_SHA256)}
    if not legacy:
        print("Recorded evaluation · STFU-Bench 0.2.0rc3 · No model runs here.")
    display(reports["full"], explain)
    if legacy:
        print("Quick and Full are separate recorded evaluations. Switch between them in HTML.")
    for tier, report in reports.items():
        for suffix in (".json", ".txt"):
            path = output_path(prefix, suffix)
            if tier == "probe":
                path = path.with_name(path.stem + "-quick" + suffix)
            print(report.save(path, explain=explain))
    # These reports have different tiers, so never pool them into a comparison.
    page = output_path(prefix, ".html")
    page.write_text(render([r.runs[0] for r in reports.values()], example=True), encoding="utf8")
    print(page.resolve())
