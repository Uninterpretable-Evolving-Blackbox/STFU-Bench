"""After installation and preparation, run from any directory."""

import factual_unlearning as benchmark


def my_method(model, forget_data, retain_data):
    # Replace this call with your own update. Every answer includes a leading space.
    # The Hugging Face tokenizer is available via model.benchmark_tokenizer.
    return benchmark.editors.ascent(model, forget_data, retain_data, steps=10, lr=1e-5)


if __name__ == "__main__":
    report = benchmark.evaluate(my_method, task="pythia-160m")
    print(report)
    report.save("my_method.json")
    report.show("my_method.html")
