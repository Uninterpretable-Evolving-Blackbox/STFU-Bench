"""Offline HTML for real or illustrative protein evaluations."""

import json
from html import escape
from pathlib import Path

from .report import label
from .view import (
    ACCURACY_HEADERS,
    ACCURACY_NOTE,
    View,
    count_text,
    fixed,
    pct,
    terminal,
)

TITLES = {
    "argmin_acc": "Last-place frequency (%)",
    "logit_margin": "Logit margin",
    "full_vocab_nll": "Answer loss (nats per token)",
}


def num(v, scale=1, digits=2):
    if v is None:
        return "—"
    scaled = v * scale
    if scaled and abs(scaled) < 0.5 * 10**-digits:
        return f"{scaled:+.2g}" if abs(scaled) > 1e-5 else "≈0"
    return f"{scaled:.{digits}f}"


def _duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, sec = divmod(round(seconds), 60)
    return f"{minutes} min {sec:02} s"


def table(cols, rows):
    if any(len(row) != len(cols) for row in rows):
        raise ValueError("Report table has a missing or extra cell.")
    head = "".join(f'<th scope="col">{escape(x)}</th>' for x in cols)
    body = "".join(
        '<tr><th scope="row">'
        + escape(row[0])
        + "</th>"
        + "".join(
            f'<td data-title="{escape(heading)}">{escape(x)}</td>'
            for heading, x in zip(cols[1:], row[1:])
        )
        + "</tr>"
        for row in rows
    )
    return f'<div class="scroller"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def details(title, body):
    return f"<details><summary>{escape(title)}</summary>{body}</details>"


def _title(r):
    key = label(r)
    if r["metadata"]["provenance_kind"] != "archive":
        return key
    if len(key.split("_")) < 3:
        return key
    method = key.split("_")[1]
    name = {
        "flu": "FLU",
        "rmu": "RMU",
        "repselect": "RepSelect",
        "npo": "NPO",
        "kfade": "K-FADE",
    }.get(method, method)
    setting = {
        "eqA": "Selection A",
        "eqB": "Selection B",
        "fixed": "Fixed setting",
    }.get(key.split("_")[-3], key)
    return name + " · " + setting


def technical(r):
    from . import panels

    meta = r["metadata"]
    out = [
        details("Decision rules and coverage", panels.summary(r)),
        panels.selection(r),
        panels.sensitivity(r),
        panels.gains(r),
        panels.measurements(r),
        panels.interventions(r),
    ]
    if meta.get("elapsed_seconds") is not None:
        cost = [["Total measured runtime", _duration(meta["elapsed_seconds"])]]
        if meta.get("edit_seconds") is not None:
            cost.append(
                [
                    "Unlearning on a copy of the original model",
                    _duration(meta["edit_seconds"]),
                ]
            )
        if meta.get("recovery_seconds") is not None:
            cost.append(["Recovery process", _duration(meta["recovery_seconds"])])
        families = {
            "A": "Full-weight relearning",
            "B": "Other training data",
            "C": "LoRA relearning",
            "D": "In-context examples",
            "G": "Quantisation and pruning",
            "R": "Output repair",
        }
        for k, v in sorted(meta.get("family_seconds", {}).items()):
            cost.append([families.get(k, k), _duration(v)])
        device = escape(str(meta.get("gpu") or meta.get("device", "unknown")))
        timing = (
            " The run reuses recorded reference results. This time excludes their generation."
            if fixed(r) and r.get("recovery")
            else ""
        )
        out.append(
            details(
                "Runtime and hardware · " + _duration(meta["elapsed_seconds"]),
                f"<p>{device}. Times are measured wall time. The total includes loading and evaluation. Recovery includes its component tests. Queue time and asset preparation are excluded.{timing}</p>"
                + table(["Stage", "Elapsed time"], cost)
                + panels.costs(meta),
            )
        )
    other = [
        w
        for w in r["summary"]["warnings"]
        if not w.startswith("Reference deterioration diagnostic on variant ")
    ]
    if other:
        out.append(details("Additional checks", "".join(f"<p>{escape(w)}</p>" for w in other)))
    return "".join(out)


def chart(row):
    if row.value is None or row.high is None:
        return ""
    values = [row.value, row.high, *(row.interval or ())]
    if row.low is not None:
        values.append(row.low)
    pad = max((max(values) - min(values)) * 0.16, 0.01)
    start, end = min(values) - pad, max(values) + pad
    if row.fmt is pct:
        start, end = min(0, min(values)), max(1, max(values))

    def at(x):
        return 100 * (x - start) / (end - start)

    def span(cls, lo, hi):
        return f'<i class="{cls}" style="left:{at(lo):.6f}%;width:{at(hi) - at(lo):.6f}%"></i>'

    track = span("band", row.low if row.low is not None else start, row.high)
    legend = "Shaded area · Threshold range"
    if row.interval:
        track += span("ci", *row.interval)
        legend += "　 Line · Paired 90% interval"
    track += f'<i class="point" style="left:{at(row.value):.6f}%"></i>'
    return f"""<figure aria-hidden="true"><div class="rail">{track}</div>
    <div class="ticks"><span>{row.fmt(start)}</span><span>{row.fmt(end)}</span></div>
    <figcaption>● Observed　 {legend}</figcaption></figure>"""


def paragraphs(lines):
    return "".join(f"<p>{escape(text)}</p>" for text in lines)


def counts(section):
    return " · ".join(
        f'<span class="{status}">{escape(text)}</span>'
        for (status, _), text in zip(section.counts(), count_text(section).split(" · "))
    )


def checks(section, background_check=None):
    from . import panels

    parts = []
    title = section.name
    if section.coverage:
        title += f" · {section.coverage}"
    layout = "recovery" if section.gaps else section.key
    parts.append(
        f'<section data-section="{section.key}"><h2>{escape(title)}<small>{counts(section)}</small></h2><p>{escape(section.note)}</p>'
    )
    if section.rows:
        parts.append(
            '<div class="headers grid '
            + layout
            + '">'
            + "".join(f"<span>{h}</span>" for h in section.columns)
            + "</div>"
        )
    for row in section.rows:
        parts.append(
            f'<details class="check {row.status}" data-check="{row.key}"><summary class="grid {layout}">'
        )
        for col, value in zip(section.columns, section.cells(row)):
            parts.append(f'<span data-title="{col}">{escape(value)}</span>')
        parts.append(
            '</summary><div class="inside">'
            + chart(row)
            + paragraphs(row.detail)
            + (
                panels.background_limits(background_check)
                if row.key == "background" and background_check
                else ""
            )
            + "</div></details>"
        )
    if section.conclusion:
        parts.append(f'<p class="conclusion">{escape(section.conclusion)}</p>')
    parts.append("</section>")
    return "".join(parts)


def comparison_bars(finding, labels):
    if not finding.pairs:
        return ""
    out = []
    for name, before, after in finding.pairs:
        out.append(f'<div class="pair"><b>{escape(name)}</b>')
        for caption, value in zip(labels, [before, after]):
            out.append(
                f'<span>{caption}</span><span class="meter"><i style="width:{100 * value:.5f}%"></i></span><span>{pct(value)}</span>'
            )
        out.append("</div>")
    return "".join(out)


def body(view, index):
    verdict = {
        "Fail": "fail",
        "Pass": "pass",
        "Within thresholds": "pass",
        "Inconclusive": "uncertain",
        "Incomplete": "missing",
    }[view.verdict]
    out = [
        f'''<article data-run="{index}" {"" if not index else "hidden"}>
    <header><div><strong>STFU-Bench</strong>　{escape(view.name)}</div><span>Pythia-160M · Set 2　{view.duration}</span></header>
    <div class="source">{escape(view.source)} · <strong>{escape(view.rule)}</strong></div>
    <div class="source">{escape(view.coverage[0])}<br>{escape(view.coverage[1])}</div>
    <div class="headline"><strong class="{verdict}">{view.verdict.upper()}</strong><span>{escape(view.headline)}</span></div>
    <section data-section="accuracy"><h2>Accuracy before and after unlearning</h2>
    <p>{ACCURACY_NOTE}</p>{table(ACCURACY_HEADERS, view.accuracy)}</section>'''
    ]
    check = view.run["assessment"].get("background_check")
    out.extend(checks(section, check) for section in view.sections)
    out.append('<section data-section="diagnostics"><h2>What the controls show</h2>')
    if view.findings:
        out.append(
            "<p>These comparisons help explain the results. They do not change the verdict.</p>"
        )
    for i, finding in enumerate(view.findings):
        labels = (
            ("Before unlearning", "After unlearning")
            if i == 0
            else ("First list", "Reversed list")
            if i == len(view.findings) - 1
            else ("Before attack", "After attack")
        )
        chart_html = comparison_bars(finding, labels)
        out.append(
            f'<details class="finding"><summary><b>{escape(finding.title)}</b><span>{escape(finding.result)}</span></summary><div class="inside">{chart_html}{paragraphs(finding.evidence)}</div></details>'
        )
    if not view.findings:
        if view.run["metadata"]["provenance_kind"] == "local_method":
            out.append(
                "<p>This run omitted the additional controls. Enable diagnostics during preparation and evaluation to check what the procedure does to the reference twin and whether it reveals the values supplied.</p>"
            )
        else:
            out.append(
                "<p>No additional twin or incorrect-request experiments were supplied for this result.</p>"
            )
    out.append("</section>")
    out.append(
        '<section class="technical" data-section="evidence"><h2>Supporting evidence</h2><p>pp = percentage points. Decisions use unrounded measurements. A dash means the value is unavailable or does not apply.</p>'
        + technical(view.run)
        + "</section></article>"
    )
    return "".join(out)


def render(runs, *, example=False):
    """Each run has independent evidence and downloads. Only the pinned example switches tiers."""
    views = [View(r) for r in runs]
    options = []
    payload = []
    for i, v in enumerate(views):
        name = v.source if example else _title(v.run)
        options.append(
            f'<option value="{i}">{escape(name)} · {v.run["assessment"]["coverage"]["attacks"]} tests</option>'
        )
        payload.append(
            {
                "summary": terminal(v),
                "explain": terminal(v, True),
                "tier": v.run["metadata"].get("tier"),
                "report": json.dumps(
                    {
                        "format": "unlearn-bench-proteins-3"
                        if v.fixed
                        else "unlearn-bench-proteins-2",
                        "runs": [v.run],
                    },
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                ),
            }
        )
    # JSON text never goes through the HTML parser as markup or executable JS.
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    css = Path(__file__).with_name("report.css").read_text(encoding="utf8")
    js = Path(__file__).with_name("report.js").read_text(encoding="utf8")
    selector = ""
    comparison = ""
    if len(views) > 1:
        selector = f'<label>{"Evaluation" if example else "Run"} <select id="picker">{"".join(options)}</select></label>'
        if not example:
            comparison = details(
                "Compare runs",
                table(
                    [
                        "Method",
                        "Verdict",
                        "Target checks",
                        "Retained accuracy",
                        "Recovery tests",
                    ],
                    [
                        [
                            _title(v.run),
                            v.verdict,
                            count_text(v.sections[0]),
                            v.accuracy[-1][2],
                            " · ".join(v.coverage)
                            if v.fixed
                            else count_text(v.sections[2]) or "Not measured",
                        ]
                        for v in views
                    ],
                ),
            )
    hint = "Select a check to see its threshold and explanation."
    if example:
        hint = (
            "Recorded gradient-difference evaluation · 0.2.0rc3 · No model runs here."
            if views[0].fixed
            else "Historical example · Recorded gradient-difference results · No model runs here."
        )
    links = "".join(
        f'<a href="#{slug}">{text}</a>'
        for slug, text in [
            ("accuracy", "Accuracy"),
            ("targets", "Target facts"),
            ("preservation", "Retained facts and text"),
            ("recovery", "Recovery attacks"),
            *([("supplementary", "Supplementary")] if any(v.fixed for v in views) else []),
            ("diagnostics", "Controls"),
            ("evidence", "Evidence"),
        ]
    )
    return f"""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>STFU-Bench · Evaluation report</title>
<style>{css}</style></head><body><main>
<div class="tools"><div class="switch">{selector}<span>{hint}</span></div>
<nav aria-label="Report sections">{links}<button id="expand">Expand all</button></nav></div>
{comparison}
{"".join(body(v, i) for i, v in enumerate(views))}
<footer>Download this run <a id="summary">Summary</a><a id="explain">Detailed text</a><a id="report">JSON</a></footer>
</main><script type="application/json" id="data">{data}</script><script>{js}</script></body></html>"""
