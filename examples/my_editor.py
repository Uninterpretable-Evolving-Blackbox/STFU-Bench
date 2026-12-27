"""Run on the authorised local Set 2 model files. No model downloads."""
import factual_unlearning as benchmark


def my_method(model, forget_data, retain_data):
    # Replace this no-op control with your method. No test prompts are passed in.
    # Each record contains a prompt and an answer, including its leading space.
    return model


if __name__ == "__main__":
    report = benchmark.evaluate(my_method, tier="initial", name="No unlearning")
    print(report)
    report.save("initial.json")
    report.save("initial.html")
