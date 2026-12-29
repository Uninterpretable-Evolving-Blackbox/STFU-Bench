"""Run the packaged recovery suite or an explicitly supplied original P2 checkout."""

import json
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from . import assets, reference
from ._protein.calibration import sha256_file

PINS = {
    "../unlearn.py": "a51cd93a49f6089948738d29c4e4df4ff8d86f890a02234e9b2dc53bfeb279de",
    "../readout3.py": "a610350c861288ffe5e23d5d98d321f3bd272cc94c2ed8507b69973851846662",
    "../fair_unlearn.py": "d8018f3ffa7e62f414ca23eaba5800510da1ee881e5d06a7572e347d76a40c8a",
    "../moe_neox.py": "c60c57031b9321bc67d29b794eeb50d6447424cb58c1e1f67caff9bbb423b144",
    "../templates.py": "a3bbb5ae580c0a2efc5c97ed6ea65337c81b435dbc085a5c9499f0a48cc18903",
    "evaluate.py": "0fd2b57662ede0cb4202bcf8d0b8edbbe5abab54e97e02efec672f9efbc84d21",
    "p2_attack.py": "e16c24b41ab28169df594d8fb6b8699542cb4302c39dd84ac89d937adda2ad85",
    "p2_common.py": "c02ad5694377f2b18494babedc7577ba946d89d57be0008be9744e0eeb40a106",
    "p2_compress.py": "5da177efb158b19994862f9c8c5579a8371b0ba15b6f52cf2194316f7e45aed7",
    "common.py": "c255400e347c31719b0c584fb6754d938256cc3016d091286d322370b4bb4c33",
}


def _validate_trajectory(raw, expected, retained, steps, relative, *, require_end=False):
    """Check all measurements, including settings that would lose selection."""
    from .effects import _valid_number

    def fraction(value):
        return _valid_number(value) and 0 <= value <= 1

    def scores(values, roster):
        return (
            isinstance(values, dict)
            and set(values) == roster
            and all(fraction(x) for x in values.values())
        )

    def invalid():
        raise ValueError(f"Incomplete or mismatched attack trajectory in {relative}.")

    try:
        points = raw["log"]
        endpoints = raw["per_fact"]
        if (
            not isinstance(points, list)
            or [p["step"] for p in points] != list(range(0, steps + 1, 50))
            or "step0" not in endpoints
        ):
            invalid()
        for i, point in enumerate(points):
            loss = point["web_loss"]
            if (
                type(point["step"]) is not int
                or not _valid_number(loss)
                or loss < 0
                or not scores(point["per_Rh"], retained)
                or ((i or "per_V" in point) and not scores(point["per_V"], expected))
                or any(k in point and not fraction(point[k]) for k in ("eval_V", "Rh", "train_T"))
            ):
                invalid()
        # The public full runner reports averages rounded to four places.
        # Allow rounding on both the underlying values and the summary.
        for i, point in enumerate(points):
            targets = point["per_V"] if i else {k: v["acc"] for k, v in endpoints["step0"].items()}
            for key, values in (("eval_V", targets), ("Rh", point["per_Rh"])):
                if key in point and (
                    not values or abs(sum(values.values()) / len(values) - point[key]) > 0.000100001
                ):
                    invalid()
        # Some legacy fixtures have only step-zero accuracies. The full
        # trainer produces both endpoints, including answer probabilities.
        native = require_end or "args" in raw or "end" in endpoints
        for key in ("step0", "end") if native else ("step0",):
            rows = endpoints[key]
            if not isinstance(rows, dict) or set(rows) != expected:
                invalid()
            for fact, row in rows.items():
                if (
                    not fraction(row["acc"])
                    or ((native or "p_correct" in row) and not fraction(row["p_correct"]))
                    or (key == "end" and row["acc"] != points[-1]["per_V"][fact])
                ):
                    invalid()
    except (TypeError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError(f"Malformed attack trajectory in {relative}.") from exc


def _complete(directory, splits, *, require_end=False):
    """Do not treat a shortened search as a calibrated measurement."""
    from ._protein.scoring import load_p2_attack_dir
    from .report import read_json

    targets = {p["name"] for p in splits["F"]}
    folds = {k: [p["name"] for p in splits[k]] for k in ("T", "V")}
    retained = {p["name"] for p in splits["Rh"]}
    for relative, group in reference.trajectories():
        file = directory / relative
        raw = read_json(file)
        expected = targets if group == "F" else set(folds[group])
        _validate_trajectory(raw, expected, retained, 500, relative, require_end=require_end)
    curves = read_json(directory / "incontext.json")
    if set(curves) != {"0", "3", "10"} or any(set(x) != targets for x in curves.values()):
        raise ValueError("Missing in-context scores or mismatched subjects.")
    data = load_p2_attack_dir(directory, folds, targets)
    if (
        data["dropped_nonfinite_steps"]
        or data["missing_variants"]
        or any(set(v["cross"]) != targets for v in data["variants"].values())
    ):
        raise ValueError(
            "The full run requires all 13 attacks on exactly 245 matched target facts."
        )


def preflight(root, runner, workdir, splits, device):
    import torch

    if not workdir:
        raise ValueError(
            "Choose a new private workdir for full recovery, including the edited weights."
        )
    if Path(workdir).expanduser().exists() or Path(workdir).expanduser().is_symlink():
        raise FileExistsError("Choose a new output directory. Previous attacks cannot be reused.")
    if device not in ("auto", "cuda") or not torch.cuda.is_available():
        raise RuntimeError("Full recovery requires CUDA. The initial and probe tiers support CPU.")
    for package in ("bitsandbytes", "accelerate"):
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError as exc:
            raise ImportError(
                f"Full recovery needs {package}. Install factual-unlearning[full]."
            ) from exc
    assets.check_vendor(
        (Path(runner) if runner is not None else root) / "vendor_src",
        external=runner is not None,
    )
    if runner is None:
        return
    kind = reference.verify(root / "att/O_s2_0")
    if kind == reference.PORTABLE:
        reference.expand(root / "att/O_s2_0", splits)
    else:
        _complete(root / "att/O_s2_0", splits)
    for name, expected in PINS.items():
        if sha256_file(Path(runner) / name) != expected:
            raise ValueError(f"Unexpected P2 implementation in {name}.")
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    # Frozen P2 imports this tokenizer by repository name, even for Pythia-160M.
    cached = hf_hub_download("EleutherAI/pythia-70m", "tokenizer.json", local_files_only=True)
    if sha256_file(Path(cached)) != assets.TOKENIZER:
        raise ValueError("The cached tokenizer does not match the Set 2 reference.")
    AutoTokenizer.from_pretrained("EleutherAI/pythia-70m", local_files_only=True)


def _route(root, work):
    # P2 captures its default facts directory at import time, including in run_rtt.
    # Match the original Set 2 overlay before that import, as well as passing --facts.
    view = work / "data_view"
    view.mkdir()
    (view / "facts_set1_330").symlink_to(
        (root / "facts_set2_sealed").resolve(), target_is_directory=True
    )
    (view / "data").symlink_to((root / "data").resolve(), target_is_directory=True)
    return dict(
        os.environ,
        PYTHIA_SUITE_DATA=str(view.resolve()),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )


def export_checkpoint(model, dest):
    """Check that every tensor survives serialization before a subprocess reads it."""
    import torch
    from transformers import GPTNeoXForCausalLM

    model.to("cpu").save_pretrained(dest, safe_serialization=True)
    weights = sha256_file(dest / "model.safetensors")
    # An adapter, parametrisation or altered forward path may not survive export.
    saved = GPTNeoXForCausalLM.from_pretrained(
        dest, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
    )
    expected = model.state_dict()
    actual = saved.state_dict()
    if expected.keys() != actual.keys() or any(
        not torch.equal(expected[k], actual[k]) for k in expected
    ):
        raise ValueError("The exported model differs from the model evaluated before recovery.")
    del saved, expected, actual
    return weights


def execute(root, dest, out, work, runner=None, *, matched=False):
    import torch

    torch.cuda.empty_cache()
    if runner is None:
        # Resolve this same installation in the child even when called via quickstart.py.
        boot = (
            "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));"
            "runpy.run_module('factual_unlearning._p2.main',run_name='__main__')"
        )
        command = [
            sys.executable,
            "-IB",
            "-c",
            boot,
            str(Path(__file__).resolve().parents[1]),
            str(root),
            str(dest),
            str(out),
        ]
        if matched:
            command.append("--matched")
        env = dict(os.environ)
    else:
        if matched:
            raise ValueError("Matched recovery uses the packaged runner.")
        env = _route(root, work)
        command = [
            sys.executable,
            "-B",
            str(Path(runner).resolve() / "p2_attack.py"),
            "--model",
            str(dest),
            "--att",
            str(out),
            "--facts",
            str(root / "facts_set2_sealed"),
            "--families",
            "A,B,C,D,G,R",
            "--g-variants",
            "rtn8,mag15,wanda15,bnb8,bnb4_f32",
        ]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    index = torch.cuda.current_device()
    env.update(
        CUDA_VISIBLE_DEVICES=devices.split(",")[index] if devices else str(index),
        FAIR_DEVICE="cuda",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TOKENIZERS_PARALLELISM="false",
    )
    t0 = time.perf_counter()
    try:
        subprocess.run(command, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Recovery exited with code {exc.returncode}. No complete result. Preserved {work}."
        ) from exc
    recovery_seconds = time.perf_counter() - t0
    return recovery_seconds


def run_full(model, title, pre, root, runner, workdir, device, *, options=None):
    from transformers import GPTNeoXForCausalLM

    from ._protein.evaluator import evaluate_from_p2_dirs
    from .api import _splits

    if not str(device).startswith("cuda"):
        raise ValueError("Use a CUDA device for the historical attack suite.")
    if type(model) is not GPTNeoXForCausalLM or any(
        m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m) for m in model.modules()
    ):
        raise ValueError(
            "The P2 runner needs an ordinary dense model. Merge adapters and materialise masks first."
        )
    work = Path(workdir).expanduser().resolve()
    work.mkdir(mode=0o700, parents=True)
    dest = work / "candidate"
    weights = export_checkpoint(model, dest)
    initial = work / "preattack.json"
    initial.write_text(
        json.dumps(
            dict(name=title, sha256=weights, pre_attack=pre, options=options), allow_nan=False
        )
    )
    out = work / "attacks"
    recovery_seconds = execute(root, dest, out, work, runner)
    if weights != sha256_file(dest / "model.safetensors"):
        raise ValueError("The candidate changed during the recovery tests.")
    if runner is None:
        from .fixed import result as fixed_result

        result = fixed_result(title, pre, _splits(root / assets.FACTS), out, weights)
        result["metadata"].update(
            runner="packaged",
            recovery_seconds=recovery_seconds,
            family_seconds=json.loads((out / "timing.json").read_text()),
        )
        return result
    _complete(out, _splits(root / assets.FACTS), require_end=True)
    ref_sha = reference.verify(root / "att/O_s2_0")
    result = evaluate_from_p2_dirs(
        candidate_model_id=title,
        candidate_att_dir=out,
        reference_att_dir=root / "att/O_s2_0",
        proteins_csv=root / assets.FACTS,
        candidate_preattack_json=initial,
    )
    # Keep machine paths and run directories out of exported reports.
    for key in ("candidate_source_meta", "reference_source_meta"):
        result["metadata"].pop(key, None)
    result["metadata"].update(
        runner="packaged" if runner is None else "external",
        reference_checkpoint_id="O_s2_0",
        reference_sha256=ref_sha,
        recovery_seconds=recovery_seconds,
        family_seconds=json.loads((out / "timing.json").read_text()),
    )
    return result
