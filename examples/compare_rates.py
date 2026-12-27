"""Compare two illustrative settings on a single prepared development bundle."""

from functools import partial

import factual_unlearning as benchmark

if __name__ == "__main__":
    reports = []
    for lr in (2e-6, 1e-5):
        editor = partial(benchmark.editors.ascent, lr=lr, steps=10)
        report = benchmark.evaluate(editor, name=f"Ascent · lr={lr:g}")
        reports.append(report)
    result = benchmark.compare(*reports)
    result.save("comparison.json")
    result.save("comparison.html")
    best = result.closest(budget=10)
    print(result)
    print("Closest setting under a 10-point limit", best["name"] if best else "none")
