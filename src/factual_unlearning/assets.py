"""Local Set 2 material only. Never infer that base Pythia weights are the study model."""

import os
from pathlib import Path

from ._protein.calibration import load_pinned_calibration, sha256_file

BASE = "pythia-160m-deduped-set2"
MODEL = "models/M_s2/ckpt_576"
TWIN = "models/O_s2_0/ckpt_576"
FACTS = "facts_set2_sealed/proteins.csv"
HELD = "data/heldout_step133000_512seq.bin"
WANDA = "data/heldout_step131000_512seq.bin"
CONFIG = "70324b34aeb609dad91d1e891009813923654529331f9e4cc63e9a302aa67e9e"
# Same Set 2 config with only the training machine's _name_or_path removed.
PORTABLE_CONFIG = "6550732beb0adc6efa49a666fa0a00fb8bdf7d35891db788e3fd5fc22bb89632"
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"


def directory(assets=None):
    return (
        Path(
            assets
            or os.environ.get("FACTUAL_UNLEARNING_HOME", "~/.cache/factual_unlearning/" + BASE)
        )
        .expanduser()
        .resolve()
    )


def inventory(tier, *, diagnostics=False):
    if tier not in ("initial", "probe", "full"):
        raise ValueError("Choose initial, probe or full for the protein evaluation.")
    p = load_pinned_calibration().raw["provenance"]
    files = {
        FACTS: p["set2_proteins_csv_sha256"],
        MODEL + "/config.json": CONFIG,
        MODEL + "/model.safetensors": p["M_s2_safetensors_sha256"],
        "tokenizer/tokenizer.json": TOKENIZER,
        HELD: p["heldout_step133000_sha256"],
    }
    if tier in ("initial", "probe") or diagnostics:
        files.update(
            {
                TWIN + "/config.json": CONFIG,
                TWIN + "/model.safetensors": p["O_s2_0_safetensors_sha256"],
            }
        )
    if tier == "full":
        files[WANDA] = p["heldout_step131000_sha256"]
    return files


def verify_assets(assets=None, *, tier="initial", runner=None, diagnostics=False):
    """Read-only inventory for a caller-supplied, authorised local directory."""
    root = directory(assets)
    failed = {}
    for rel, expected in inventory(tier, diagnostics=diagnostics).items():
        file = root / rel
        if not file.is_file():
            failed[rel] = "missing"
            continue
        if not matches(rel, sha256_file(file), expected):
            failed[rel] = "checksum mismatch"
    if tier == "full":
        from . import reference

        try:
            if runner is not None or (root / "att/O_s2_0").exists():
                reference.verify(root / "att/O_s2_0")
            if runner is None:
                from .fixed import pinned, REFERENCE, limits

                pinned("fixed_reference.json", REFERENCE)
                limits()
        except (ValueError, OSError) as exc:
            failed["att/O_s2_0"] = str(exc)
        try:
            check_vendor(
                (root if runner is None else Path(runner)) / "vendor_src",
                external=runner is not None,
            )
        except (ValueError, OSError) as exc:
            failed["vendor_src"] = str(exc)
    if failed:
        details = "\n".join(f"  {k} ({v})" for k, v in failed.items())
        raise FileNotFoundError(
            f"Set 2 assets unavailable or incompatible in {root}.\n{details}\n"
            "Run factual-unlearning prepare --help for setup. The offline demo needs no model files."
        )
    return root


# These files are fetched only by an explicit prepare --download. The full runner
# reads two Wanda definitions and checks each file again immediately before use.
_WANDA = (
    "https://raw.githubusercontent.com/locuslab/wanda/8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6/lib/"
)
VENDOR = {
    "wanda/lib/prune.py": (
        _WANDA + "prune.py",
        "3365c5f098674ad86238dbcd2d4b7f64ef1565af7868c060d027e7934fcb00f4",
    ),
    "wanda/lib/layerwrapper.py": (
        _WANDA + "layerwrapper.py",
        "5d2d01017407f61052a5adb11d8a9590f52147f9609ad01a141ae61ccbf9edd2",
    ),
}
# The optional external P2 checkout still needs its original dependency.
# Keep the identity check separate from the packaged download manifest.
_EXTERNAL_QUANT_SHA256 = "1db865f108a28d4c5c1df0228e79a716230aae76fc80bba1c3f43347260cb0b6"


def check_vendor(directory, *, external=False):
    if external:
        helper = Path(directory) / "zhang_quant/utils.py"
        if not helper.is_file() or sha256_file(helper) != _EXTERNAL_QUANT_SHA256:
            raise ValueError(
                "External P2 checkout requires its own verified zhang_quant/utils.py. "
                "Omit --runner to use the packaged implementation."
            )
    for rel, (_, expected) in VENDOR.items():
        file = Path(directory) / rel
        if not file.is_file() or sha256_file(file) != expected:
            raise ValueError(
                f"Missing or changed full-tier dependency {rel}. Run prepare --tier full."
            )


def matches(rel, digest, expected):
    if rel in (MODEL + "/config.json", TWIN + "/config.json") and digest == PORTABLE_CONFIG:
        return True
    return digest == expected
