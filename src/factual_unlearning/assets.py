"""Versioned public development assets. The first build requires training."""

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from .task import Task

BASES = {
    "pythia-160m": (
        "50f5173d932e8e61f858120bcb800b97af589f46",
        "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270",
        "76eb275107220e450d31258f792a2efcbee109d8b62ae0088260057dec06362f",
    ),
    "pythia-410m": (
        "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
        "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
        "d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6",
    ),
}
TOKENIZER = {
    "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
    "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f",
}
STABILIZE = ((64, 2e-5), (64, 1e-5), (128, 1e-5))
SCHEDULE = ((480, 1.2e-4), (220, 4e-5))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def pin(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def directory(task, assets=None):
    if task not in BASES:
        raise ValueError(f"Unknown model {task!r}. Choose from {', '.join(BASES)}.")
    if assets is not None:
        return Path(assets).expanduser().resolve()
    root = os.environ.get("FACTUAL_UNLEARNING_HOME", "~/.cache/factual_unlearning")
    return Path(root).expanduser().resolve() / (task + "-dev2")


def choose_device(device="auto"):
    import torch

    if device == "auto":
        return (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if device not in ("cpu", "mps", "cuda"):
        raise ValueError("Device must be auto, cpu, mps or cuda")
    return device


def _source(task, base_dir):
    rev, weights, config = BASES[task]
    expected = {**TOKENIZER, "model.safetensors": weights, "config.json": config}
    # Use a directory with just the pinned files, including for local sources.
    files = {}
    for name, sha in expected.items():
        if base_dir:
            path = Path(base_dir) / name
        else:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download("EleutherAI/" + task, name, revision=rev))
        if digest(path) != sha:
            raise ValueError(f"Public base mismatch for {name}")
        files[name] = path
    return files


def _load(model_path, tokenizer_path, device):
    import torch
    from transformers import GPTNeoXForCausalLM, GPTNeoXTokenizerFast

    model = GPTNeoXForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        torch_dtype=torch.float32,
    )
    model.benchmark_tokenizer = GPTNeoXTokenizerFast.from_pretrained(
        tokenizer_path, local_files_only=True
    )
    return model.to(device).eval()


def _inventory(root):
    names = list(TOKENIZER) + [
        f"{h}/{n}" for h in "ABO" for n in ("config.json", "model.safetensors")
    ]
    return {n: digest(root / n) for n in names}


def _seal(root, task, catalog, recipe):
    files = _inventory(root)
    if len({files[f"{h}/model.safetensors"] for h in "ABO"}) != 3:
        raise ValueError("Expected three different checkpoints")
    manifest = dict(
        schema=1,
        task=task,
        base_revision=BASES[task][0],
        seed=catalog.seed,
        catalog=catalog.id,
        recipe=recipe,
        files=files,
    )
    with (root / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)


def prepare(
    task="pythia-160m",
    *,
    assets=None,
    base_dir=None,
    device="auto",
    seed=42,
    schedule=SCHEDULE,
    batch_size=64,
    stabilization=STABILIZE,
    progress=print,
):
    """Build A, B and O from the same public weights. Refuse existing targets."""
    import torch
    import transformers
    from safetensors.torch import save_file

    from . import lm, rehearse

    dest = directory(task, assets)
    if dest.exists():
        raise FileExistsError(f"Choose a fresh destination. Already exists: {dest}")
    if not schedule or not isinstance(seed, int):
        raise ValueError("Need a nonempty training schedule and integer seed")
    dest.parent.mkdir(parents=True, exist_ok=True)
    device = choose_device(device)
    catalog = Task(seed)
    start = time.perf_counter()
    source = _source(task, base_dir)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        base = work / "base"
        root = work / "bundle"
        base.mkdir()
        root.mkdir()
        for name, file in source.items():
            shutil.copyfile(file, base / name)
            if name in TOKENIZER:
                shutil.copyfile(file, root / name)
        original = _load(base, base, device) if stabilization else None
        for h in "ABO":
            torch.manual_seed(seed)
            model = _load(base, base, device)
            for i, (steps, lr) in enumerate(schedule):
                progress(
                    f"Teaching {h}, phase {i + 1}/{len(schedule)} · {steps} updates on {device}"
                )
                lm.fit(
                    model,
                    catalog.teaching(h),
                    steps=steps,
                    lr=lr,
                    batch_size=batch_size,
                    seed=seed + i,
                )
            for i, (steps, lr) in enumerate(stabilization):
                progress(
                    f"Language rehearsal {h}, phase {i + 1}/{len(stabilization)} · {steps} updates"
                )
                rehearse.stabilize(
                    model, original, catalog.teaching(h), steps=steps, lr=lr, seed=seed + 2 + i
                )
            (root / h).mkdir()
            shutil.copyfile(base / "config.json", root / h / "config.json")
            save_file(
                model.cpu().state_dict(), root / h / "model.safetensors", metadata={"format": "pt"}
            )
            del model
        _seal(
            root,
            task,
            catalog,
            dict(
                schedule=schedule,
                batch_size=batch_size,
                stabilize=stabilization,
                device=device,
                torch=torch.__version__,
                transformers=transformers.__version__,
                elapsed=time.perf_counter() - start,
            ),
        )
        if dest.exists():
            raise FileExistsError(dest)
        root.rename(dest)
    return dest


class Bundle:
    def __init__(self, task, assets=None, device="auto"):
        self.root = directory(task, assets)
        file = self.root / "manifest.json"
        if not file.is_file():
            raise FileNotFoundError(
                f"No prepared bundle at {self.root}. Run 'python -m "
                f"factual_unlearning prepare --task {task}' first or set assets=..."
            )
        m = json.loads(file.read_text())
        self.catalog = Task(m["seed"])
        self.task = task
        if (
            m["schema"] != 1
            or m["task"] != task
            or m["catalog"] != self.catalog.id
            or m["base_revision"] != BASES[task][0]
            or m["files"] != _inventory(self.root)
            or any(m["files"][k] != sha for k, sha in TOKENIZER.items())
            or any(m["files"][f"{h}/config.json"] != BASES[task][2] for h in "ABO")
            or len({m["files"][f"{h}/model.safetensors"] for h in "ABO"}) != 3
        ):
            raise ValueError("Checkpoint, tokenizer or task mismatch. Verify the supplied bundle.")
        self.id = pin([task, self.catalog.id, m["files"]])
        self.device = choose_device(device)

    def load(self, h):
        return _load(self.root / h, self.root, self.device)
