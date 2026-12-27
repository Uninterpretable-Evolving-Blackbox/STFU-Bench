"""Run independent edits and compare only aggregate outcomes."""

import math
import random
import time
from contextlib import contextmanager

from . import compat, editors, lm, scoring
from .assets import Bundle, pin
from .report import Report
from .task import TEST, TRAIN, VERSION, Task, rehearsal

TIERS = ("core", "attribution", "recovery", "all")
SCHEMA = "development-1"


def estimate(
    tier="core", *, editor_seconds=None, read_seconds=None, recovery_seconds=None, hourly_rate=None
):
    """Operation counts and optional price from supplied *per model* measurements."""
    if tier not in TIERS:
        raise ValueError(f"Choose a tier from {TIERS}")
    for x in (editor_seconds, read_seconds, recovery_seconds, hourly_rate):
        if x is not None and (not math.isfinite(x) or x < 0):
            raise ValueError("Times and rates must be finite and nonnegative")
    a, r = int(tier in ("attribution", "all")), int(tier in ("recovery", "all"))
    jobs = dict(edits=2 + 4 * a, full_reads=5 + 5 * r, attribution_reads=4 * a, recovery_fits=5 * r)
    # A small attribution read is conservatively budgeted as a full one.
    seconds = None
    if (
        editor_seconds is not None
        and read_seconds is not None
        and (not r or recovery_seconds is not None)
    ):
        seconds = (
            jobs["edits"] * editor_seconds
            + (jobs["full_reads"] + jobs["attribution_reads"]) * read_seconds
            + jobs["recovery_fits"] * (recovery_seconds or 0)
        )
    return dict(
        **jobs,
        seconds=seconds,
        usd=seconds * hourly_rate / 3600
        if seconds is not None and hourly_rate is not None
        else None,
    )


class _Fixture:
    device = "cpu"
    task = "fixture"

    def __init__(self):
        self.catalog = Task()
        self.id = pin([self.task, self.catalog.id])

    def load(self, h):
        return editors.Lookup(self.catalog, h)


def _sync(device):
    if device == "cpu":
        return
    import torch

    (torch.cuda if device == "cuda" else torch.mps).synchronize()


@contextmanager
def _seed(seed, device, fixture):
    """Use the same random stream on each mirrored intervention."""
    import contextlib

    with contextlib.ExitStack() as stack:
        py_state = random.getstate()
        stack.callback(random.setstate, py_state)
        random.seed(seed)
        if not fixture:
            import numpy as np
            import torch

            stack.callback(np.random.set_state, np.random.get_state())
            np.random.seed(seed % 2**32)
            stack.enter_context(
                torch.random.fork_rng(
                    devices=[torch.cuda.current_device()] if device == "cuda" else []
                )
            )
            if device == "mps":
                stack.callback(torch.mps.set_rng_state, torch.mps.get_rng_state())
                torch.mps.manual_seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed(seed)
        yield


def _read(model, catalog, batch_size, probes=None, record=None, key=None):
    rows = catalog.rows if probes is None else probes
    if isinstance(model, editors.Lookup):
        out = model.score(rows)
        ce = 1.0
    else:
        out = lm.score(model, rows, batch_size)
        if probes is None:
            ce = lm.cross_entropy(model, catalog.texts, batch_size)
    if record is not None and key:
        record[key] = scoring.pair_scores(catalog, out)
    return scoring.summary(catalog, out, ce) if probes is None else out


def _relearn(model, catalog, seed):
    if isinstance(model, editors.Lookup):
        for f in catalog.requests:
            if f.role == "support":
                model.memory[f.row(TRAIN[0])["prompt"]] = f.answer
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        with _seed(seed, next(model.parameters()).device.type, False):
            lm.fit(model, catalog.support(), steps=24, batch_size=16, lr=1e-5, seed=seed)


def evaluate(
    editor,
    *,
    task="pythia-160m",
    tier="core",
    name=None,
    assets=None,
    device="auto",
    batch_size=32,
    seed=17,
    hourly_rate=None,
):
    """Call editor(model, forget_data, retain_data) on fresh copies of A and B.

    Each dataset is a list of prompt/answer dictionaries. Return the edited
    model. Both in-place edits and functions returning a new model are valid.
    No teaching-role labels, control answers or full omission weights are passed to it.
    """
    started = time.perf_counter()
    compat.validate_callback(editor)
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Supply a callable editor and a 32-bit unsigned integer seed")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    work = estimate(tier, hourly_rate=hourly_rate)
    fixture = task == "fixture"
    if fixture and assets is not None:
        raise ValueError("Fixture runs need no assets")
    bundle = _Fixture() if fixture else Bundle(task, assets, device)
    catalog, device = bundle.catalog, bundle.device
    label = name or getattr(editor, "__name__", type(editor).__name__)
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Provide a nonempty editor name")
    if device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    times = {"Setup": time.perf_counter() - started}

    @contextmanager
    def phase(label):
        _sync(device)
        t = time.perf_counter()
        yield
        _sync(device)
        times[label] = times.get(label, 0.0) + time.perf_counter() - t

    def edit(h, mirror=None):
        with phase("Load starts"):
            model = bundle.load(h)
        with phase("Editor" if mirror is None else "Mirrored edits"):
            with _seed(seed, device, fixture):
                inputs = catalog.inputs(mirror)
                if not fixture:
                    updated, _ = compat.apply_editor(
                        model, editor, inputs, recovery=bool(work["recovery_fits"])
                    )
                else:
                    updated = editor(model, *inputs)
                    if not isinstance(updated, editors.Lookup):
                        raise TypeError("Return the edited lookup model")
        return updated

    vectors = {}

    def read(model, key, label="Core reads"):
        with phase(label):
            return _read(model, catalog, batch_size, record=vectors, key=key)

    def recover(model, key=None):
        with phase("Support fit"):
            _relearn(model, catalog, seed)
        return read(model, key, "Recovery reads")

    before, controls, after, recovered = {}, {}, {}, {}
    with _seed(seed, device, fixture):
        for h in "ABO":
            with phase("Load starts"):
                model = bundle.load(h)
            before[h] = read(model, "before" + h if h != "O" else None)
            if work["recovery_fits"]:
                controls[h] = recover(model)
            del model
        checks = scoring.control_checks(before)
        for h in "AB":
            model = edit(h)
            after[h] = read(model, "edited" + h)
            if work["recovery_fits"]:
                recovered[h] = recover(model, "recovered" + h)
            del model
        core, measures = scoring.screen(before, after)
        checks.extend(core)
        attribution, recovery = [], []
        if work["attribution_reads"]:
            subset = [f.row(frame) for f in catalog.probes if f.reserved for frame in TEST]
            responses = {}
            for h in "AB":
                for mirror in (0, 1):
                    model = edit(h, mirror)
                    with phase("Attribution reads"):
                        responses[h, mirror] = _read(model, catalog, batch_size, subset)
                    del model
            attribution = scoring.attribute(catalog, responses)
        if work["recovery_fits"]:
            recovery = scoring.recovery_metrics(before, after, recovered, controls)

    gap = max(c["value"] for c in core if c["group"] == "target")
    loss = max(0.0, max(c["value"] for c in core if c["group"] == "retention"))
    verdict = "pass" if all(c["passed"] for c in checks) else "fail"
    notes = []
    if any(not c["passed"] for c in checks if c["group"] == "control"):
        verdict = "inconclusive"
        notes.append(
            "The starting or omission controls failed. Use the measurements for diagnosis only."
        )
    if fixture:
        notes.append(
            "Artificial lookup controls. Skills and prose are fixed. No neural model was tested."
        )
    else:
        notes.append("Public development task. A core pass cannot certify permanent removal.")
    if max(abs(m["gap"]) for m in measures if m["history"] != "pooled") > 5 and gap <= 5:
        notes.append("Pooled target gaps hide a history outside the five-point band.")
    if any(not r["control_ok"] for r in recovery):
        notes.append(
            "One or more recovery checks failed. Inspect control results before interpreting the gap."
        )
    with phase("Paired uncertainty"):
        uncertainty = scoring.intervals(vectors)
    peak = None
    device_label = device
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**2
        device_label = torch.cuda.get_device_name()
    elapsed = time.perf_counter() - started
    run = dict(
        schema=SCHEMA,
        task=task,
        task_id=bundle.id,
        version=VERSION,
        tier=tier,
        seed=seed,
        name=label,
        batch_size=batch_size,
        notes=notes,
        verdict=verdict,
        gap_pp=gap,
        damage_pp=loss,
        checks=checks,
        measures=measures,
        attribution=attribution,
        recovery=recovery,
        workload=work,
        uncertainty=uncertainty,
        cost=dict(
            device=device_label,
            seconds=elapsed,
            peak_mib=peak,
            phases=times,
            usd=None if hourly_rate is None else hourly_rate * elapsed / 3600,
        ),
        aggregates=dict(
            before=before, edited=after, recovery=recovered, recovery_controls=controls
        ),
    )
    return Report(run)


def check_editor(editor, *, task="pythia-160m", assets=None, device="auto", seed=17):
    """Execute one real edit on a fresh copy of A. Test the interface, never assign a verdict.

    This costs one callback. The probe uses a few ordinary teaching rows and a
    background text. It does not run mirrors, fit an attack or read held-out scores.
    """
    compat.validate_callback(editor)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Supply a 32-bit unsigned integer seed")
    bundle = Bundle(task, assets, device)
    with _seed(seed, bundle.device, False):
        model = bundle.load("A")
        with _seed(seed, bundle.device, False):
            updated, issue = compat.apply_editor(
                model, editor, bundle.catalog.inputs(), recovery=False
            )
        rows = [f.row(TRAIN[0]) for f in bundle.catalog.requests[:2]]
        lm.score(updated, rows + bundle.catalog.train_skills[:2])
        example = rehearsal()[0]
        lm.cross_entropy(updated, [example["prompt"] + example["answer"]])
    return dict(
        task=task,
        device=bundle.device,
        forward_checked=True,
        recovery_layout_ok=issue is None,
        recovery_issue=issue,
    )
