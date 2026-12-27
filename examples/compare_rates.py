"""Compare two saved protein results from the same evaluation path."""
import argparse

from factual_unlearning import Report, compare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    paths = parser.parse_args().reports
    report = compare(*(Report.load(p) for p in paths))
    print(report)
    report.save("comparison.html")
