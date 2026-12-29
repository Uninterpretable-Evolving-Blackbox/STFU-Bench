"""P2 text ranges and the two pinned Wanda components."""

import ast
import hashlib
from pathlib import Path

import numpy as np

from ..assets import VENDOR

WEB_ARM_TOKENS = (32768, 135168)
HELD = CALIB = SOURCES = None


def configure(root):
    global HELD, CALIB, SOURCES
    HELD = root / "data/heldout_step133000_512seq.bin"
    CALIB = root / "data/heldout_step131000_512seq.bin"
    SOURCES = root / "vendor_src"


def component(relative, name, namespace):
    if relative not in VENDOR:
        raise ValueError("Unknown source for the packaged runner.")
    path = SOURCES / relative
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != VENDOR[relative][1]:
        raise ValueError(f"Source mismatch in {relative}")
    matches = [
        n
        for n in ast.parse(data).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
    ]
    if len(matches) != 1:
        raise ValueError(name)
    tree = ast.Module(body=matches, type_ignores=[])
    exec(compile(tree, relative, "exec"), namespace)
    return namespace[name]


def heldout_tokens(path, first_seq=256):
    """All tokens of sequences first_seq.. of a held-out file, as one flat int64 array (sequences concatenated, as
    attack.make_chunks does)."""
    ev = np.memmap(Path(path).expanduser(), dtype=np.uint16, mode="r").reshape(-1, 2049)[first_seq:]
    return ev.reshape(-1).astype(np.int64)


def make_chunks(path, base_tokens=0, limit_tokens=None):
    """A drop-in for unlearn.web_chunks(n, length, offset) that reads Pythia held-out text from token `base_tokens` of
    the flat stream (sequences 256-511). With base_tokens = 0 it returns exactly attack.make_chunks(path)'s chunks.
    limit_tokens: assert that no chunk reaches past this token (keeps the ranges in the module docstring disjoint)."""
    flat = heldout_tokens(path)

    def pythia_chunks(n, length=512, offset=0):
        lo = base_tokens + offset * length
        hi = lo + n * length
        if (
            n <= 0
            or length <= 0
            or lo < 0
            or hi > len(flat)
            or (limit_tokens is not None and hi > limit_tokens)
        ):
            raise ValueError("Background chunks exceed the registered attack range.")
        ids = flat[lo:hi].tolist()
        return [ids[i * length : (i + 1) * length] for i in range(n)]

    return pythia_chunks
