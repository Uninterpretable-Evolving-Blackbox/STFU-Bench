"""A report can be compared and viewed without torch or a network."""

import json
import webbrowser
from pathlib import Path

from .render import render


class Report:
    def __init__(self, *runs):
        if not runs or len({(r["task_id"], r["tier"], r["schema"]) for r in runs}) != 1:
            raise ValueError("Compare runs from the same bundle, tier and protocol only")
        if len({(r["seed"], r["batch_size"], r["cost"]["device"]) for r in runs}) != 1:
            raise ValueError("Use the same seed, device and inference batch size for a comparison")
        if any(r["aggregates"]["before"] != runs[0]["aggregates"]["before"] for r in runs[1:]):
            raise ValueError("Starting measurements differ between reports")
        if len({r["name"] for r in runs}) != len(runs):
            raise ValueError("Choose distinct names for the runs")
        # Check JSON portability and disallow NaN before writing either format.
        self.runs = json.loads(json.dumps(runs, allow_nan=False))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["format"] != "factual-unlearning-1":
            raise ValueError("Unrecognised report format")
        return cls(*data["runs"])

    def closest(self, budget=10):
        """Exploratory only. Does not modify the benchmark thresholds."""
        if not 0 <= budget <= 100:
            raise ValueError("Budget must be in [0,100] percentage points")
        eligible = [
            r
            for r in self.runs
            if r["verdict"] != "inconclusive"
            and r["damage_pp"] <= budget
            and all(c["passed"] for c in r["checks"] if c["group"] in ("control", "other"))
        ]
        return min(eligible, key=lambda r: (r["gap_pp"], r["damage_pp"]), default=None)

    def save(self, path="report.html"):
        path = Path(path)
        if path.suffix.lower() == ".html":
            body = render(self.runs)
        elif path.suffix.lower() == ".json":
            body = json.dumps(
                {"format": "factual-unlearning-1", "runs": self.runs},
                indent=2,
                allow_nan=False,
                ensure_ascii=False,
            )
        else:
            raise ValueError("Use .html or .json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(body, encoding="utf-8")
        return path.resolve()

    def show(self, path="report.html"):
        if Path(path).suffix.lower() != ".html":
            raise ValueError("show() expects an HTML path")
        output = self.save(path)
        webbrowser.open(output.as_uri())
        return output

    def __str__(self):
        return "\n".join(
            f"{r['task']} · {r['name']} · {r['verdict']} · gap {r['gap_pp']:.2f} pp · "
            f"retained loss {r['damage_pp']:.2f} pp · {r['cost']['seconds']:.2f}s"
            for r in self.runs
        )


def compare(*reports):
    return Report(*(run for report in reports for run in report.runs))
