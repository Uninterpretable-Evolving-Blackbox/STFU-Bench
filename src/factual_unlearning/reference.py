"""Exact Set 2 omission reference. Both supported layouts have pinned content."""

import hashlib
import json
from pathlib import Path

from ._protein.calibration import sha256_file
from ._protein.constants import DEFAULT_LRS, PRIMARY_VARIANTS

# No paths, pass decisions, unrelated experiments or raw training trajectories
# are needed in the portable reference. Array order matters for the bootstrap.
PORTABLE = "f809bcbfa2d33874953fbf5fbe28f9b0f0957984a8984fefb4b9556a86f0daa0"
ORIGINAL = "8d2b561e348314b5721f56f6952dd412fbd45acb0b33d61d212603cd4cde039a"
REFERENCE = "att/O_s2_0/reference.json"


def trajectories():
    """Files required by the original P2 cross-fit, plus the facts each one scores."""
    for prefix, family, suffix, two in (
        ("strong_lr", "A", "", True),
        ("other_lr", "B", "_other", True),
        ("web_lr", "B", "_web", False),
        ("rtrain_lr", "B", "", False),
        ("lora_lr", "C", "", True),
        ("repair_head_lr", "R", "", False),
        ("repair_rows_lr", "R", "", False),
    ):
        for lr in DEFAULT_LRS[family]:
            for tag in ("", "_swap") if two else ("",):
                yield (
                    f"{prefix}{lr}/rtt_F{tag}{suffix}.json",
                    (("T" if tag else "V") if two else "F"),
                )


def verify(directory):
    directory = Path(directory)
    portable = directory / "reference.json"
    if portable.is_file():
        if sha256_file(portable) != PORTABLE:
            raise ValueError("Set 2 reference.json checksum mismatch.")
        return PORTABLE
    paths = ["compress.json", "incontext.json", *(p for p, _ in trajectories())]
    checksum = hashlib.sha256()
    for rel in sorted(paths):
        f = directory / rel
        if not f.is_file():
            raise FileNotFoundError(
                f"Missing Set 2 reference.json or original reference input {rel}."
            )
        checksum.update(f"{sha256_file(f)}  {rel}\n".encode())
    if checksum.hexdigest() != ORIGINAL:
        raise ValueError("The original Set 2 reference files have changed.")
    return ORIGINAL


CONTROL_SHA = "c9da3a51e07f6b48902f7912089a765994efbb7397db18403681ed82ca1892c9"


def control_metadata():
    """Only selection metadata and aggregate retained changes, derived from the pinned O archive."""
    from ._protein.constants import DEFAULT_CALIBRATION_PATH

    raw = DEFAULT_CALIBRATION_PATH.with_name("reference_controls.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTROL_SHA:
        raise ValueError("Changed reference control metadata.")
    obj = json.loads(raw)
    if (
        obj["reference"] != PORTABLE
        or obj["source"] != ORIGINAL
        or obj["excluded_steps"]
        or set(obj["variants"]) != set(PRIMARY_VARIANTS)
    ):
        raise ValueError("Unexpected source for recovery controls.")
    return obj["variants"]


def expand(directory, splits):
    """Rebuild just the maps consumed by the original paired evaluator."""
    raw = (Path(directory) / "reference.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PORTABLE:
        raise ValueError("Set 2 reference.json checksum mismatch.")
    data = json.loads(raw)
    if data["format"] != "pythia-set2-reference-v1" or set(data["variants"]) != set(
        PRIMARY_VARIANTS
    ):
        raise ValueError("Incomplete Set 2 reference.")
    groups = {k: [row["name"] for row in splits[k]] for k in ("F", "T", "V", "Rh")}
    selections = control_metadata()
    variants = {}
    for key, entry in data["variants"].items():
        order = groups["F"] if key.startswith("G_") else groups["T"] + groups["V"]
        variants[key] = {
            "cross": dict(zip(order, entry["after"], strict=True)),
            "before": dict(zip(order, entry["before"], strict=True)),
            "post_web_by_fold": entry["post_web_by_fold"],
            **selections[key],
        }
    return {
        "variants": variants,
        "kbefore_per_fact": dict(zip(groups["Rh"], data["retained_before"], strict=True)),
        "source_meta": None,
        "missing_variants": [],
        "dropped_nonfinite_steps": [],
    }
