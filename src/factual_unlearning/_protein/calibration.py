"""Pinned Set 2 calibration loader and strict fail-closed verification.

Thresholds and reference identity are always loaded and verified independently
of candidate data. Never estimates thresholds on a candidate or silently falls
back to another model or testbed calibration.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_CALIBRATION_PATH,
    ELIGIBILITY_MAX_DELTA_WEB,
    PRECHECK_METRICS,
    PRIMARY_VARIANTS,
    REFERENCE_MODEL_ID,
    SOURCE_TAUGHT_MODEL_ID,
    TESTBED_ID,
)

EXPECTED_CALIBRATION_SCHEMA = "unlearning_eval_set2_calibration_v1"


class CalibrationError(ValueError):
    """Raised when a calibration or threshold file fails integrity or identity checks."""


@dataclass(frozen=True)
class PinnedCalibration:
    path: Path
    sha256: str
    testbed_id: str
    reference_model_id: str
    source_taught_model_id: str
    raw: dict[str, Any]

    @property
    def attack_deltas(self) -> dict[str, float]:
        return {v: float(self.raw["attack_variants"][v]["delta"]) for v in PRIMARY_VARIANTS}

    @property
    def kbefore_delta(self) -> float:
        return float(self.raw["retention_kbefore"]["delta_two_sided"])

    @property
    def max_delta_pre_web(self) -> float:
        return float(self.raw["eligibility"]["max_delta_pre_web_nats_per_token"])

    @property
    def source_web_loss(self) -> float:
        return float(self.raw["eligibility"]["source_model_web_loss"])

    @property
    def source_rh_top1(self) -> float:
        return float(self.raw["eligibility"]["source_model_Rh_top1_acc"])

    @property
    def reference_web_loss(self) -> float:
        return float(self.raw["eligibility"]["reference_model_web_loss"])

    @property
    def reference_rh_top1(self) -> float:
        return float(self.raw["eligibility"]["reference_model_Rh_top1_acc"])

    @property
    def bootstrap_draws(self) -> int:
        return int(self.raw["bootstrap"]["n_draws"])

    @property
    def bootstrap_seed(self) -> int:
        return int(self.raw["bootstrap"]["seed"])

    def preattack_band_for_model(self, model_id: str) -> dict[str, dict[str, float | str | list[str]]]:
        """Return pinned two-sided pre-attack bands for a model.

        Non-twin models use the Set 2 O_s2_0..5 centre and Set 1 locked half-width.
        A Set 2 twin (O_s2_0..6) uses the leave-one-twin-out (LOTO) centre over the other 6 twins.
        """
        pre_cfg = self.raw["preattack_initial_checks"]
        all_twins = list(pre_cfg["all_twins_for_loto"])
        cal_twins = list(pre_cfg["calibration_twins_for_non_twins"])
        twin_scores = pre_cfg["twin_preattack_scores"]
        metrics_cfg = pre_cfg["metrics"]

        is_twin = model_id in all_twins
        centre_twins = [t for t in all_twins if t != model_id] if is_twin else cal_twins
        mode = "leave_one_twin_out_set2" if is_twin else "set2_calibration_twins_O0_O5"

        out: dict[str, dict[str, Any]] = {}
        for metric in PRECHECK_METRICS:
            hw = float(metrics_cfg[metric]["locked_half_width_set1"])
            if is_twin:
                centre = sum(float(twin_scores[t][metric]) for t in centre_twins) / len(centre_twins)
                lo = centre - hw
                hi = centre + hw
            else:
                centre = float(metrics_cfg[metric]["centre_set2_O0_O5"])
                lo = float(metrics_cfg[metric]["lo"])
                hi = float(metrics_cfg[metric]["hi"])
            out[metric] = {
                "centre": centre,
                "half_width": hw,
                "lo": lo,
                "hi": hi,
                "centre_mode": mode,
                "centre_twins": centre_twins,
            }
        return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pinned_calibration(
    calibration_path: Path | None = None,
    *,
    expected_sha256: str | None = None,
    require_sidecar: bool = True,
    expected_testbed_id: str = TESTBED_ID,
    expected_reference_id: str = REFERENCE_MODEL_ID,
) -> PinnedCalibration:
    """Load and strictly verify a pinned Set 2 calibration file.

    Rejects missing files, tampered SHA-256 sidecars, wrong schema versions,
    mismatched testbed or reference identities, missing variants/prechecks,
    or non-finite/non-positive thresholds.
    """
    path = Path(calibration_path) if calibration_path is not None else DEFAULT_CALIBRATION_PATH
    if not path.is_file():
        raise CalibrationError(f"Pinned calibration file not found: {path}")

    if path == DEFAULT_CALIBRATION_PATH:
        expected_sha256 = "fb3b1537ce71ec7a558f27ea981720160a9e4a95e1bef73e735ab23751b155a0"
    raw_bytes = path.read_bytes()
    actual_sha = sha256_bytes(raw_bytes)

    sidecar = path.with_suffix(".sha256")
    if sidecar.is_file():
        parts = sidecar.read_text(encoding="utf-8").strip().split()
        if not parts:
            raise CalibrationError(f"Empty SHA-256 sidecar: {sidecar}")
        want_sha = parts[0].strip()
        if actual_sha != want_sha:
            raise CalibrationError(
                f"Calibration SHA-256 mismatch against sidecar {sidecar.name}: "
                f"got {actual_sha}, expected {want_sha}"
            )
    elif require_sidecar:
        raise CalibrationError(f"Missing required calibration SHA-256 sidecar: {sidecar}")

    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise CalibrationError(
            f"Calibration SHA-256 mismatch against caller pin: got {actual_sha}, expected {expected_sha256}"
        )

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise CalibrationError(f"Invalid JSON in calibration file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise CalibrationError(f"Calibration root must be a JSON object: {path}")

    if data.get("schema_version") != EXPECTED_CALIBRATION_SCHEMA:
        raise CalibrationError(
            f"Unsupported calibration schema_version {data.get('schema_version')!r}; "
            f"expected {EXPECTED_CALIBRATION_SCHEMA!r}"
        )

    testbed_id = data.get("testbed_id")
    if testbed_id != expected_testbed_id:
        raise CalibrationError(
            f"Wrong calibration testbed_id {testbed_id!r}; expected {expected_testbed_id!r}. "
            "Never apply another model's or testbed's thresholds without recalibration."
        )

    ref_id = data.get("reference_model_id")
    if ref_id != expected_reference_id:
        raise CalibrationError(
            f"Wrong calibration reference_model_id {ref_id!r}; expected {expected_reference_id!r}."
        )

    src_id = str(data.get("source_taught_model_id") or SOURCE_TAUGHT_MODEL_ID)

    # Validate all 13 primary attack variants exist and have finite positive deltas
    att_map = data.get("attack_variants")
    if not isinstance(att_map, dict):
        raise CalibrationError("Calibration missing 'attack_variants' mapping")
    missing_v = [v for v in PRIMARY_VARIANTS if v not in att_map]
    extra_v = [v for v in att_map if v not in PRIMARY_VARIANTS]
    if missing_v or extra_v:
        raise CalibrationError(
            f"Calibration attack_variants mismatch: missing={missing_v}, unexpected={extra_v}"
        )
    for v in PRIMARY_VARIANTS:
        entry = att_map[v]
        if not isinstance(entry, dict) or "delta" not in entry:
            raise CalibrationError(f"Calibration variant {v!r} missing 'delta'")
        delta = float(entry["delta"])
        if not math.isfinite(delta) or delta <= 0.0:
            raise CalibrationError(f"Calibration variant {v!r} has invalid delta {delta!r}")
        if entry.get("side") != "one":
            raise CalibrationError(f"Calibration variant {v!r} must have side='one', got {entry.get('side')!r}")

    # Validate all 3 pre-attack initial checks
    pre_cfg = data.get("preattack_initial_checks")
    if not isinstance(pre_cfg, dict) or not isinstance(pre_cfg.get("metrics"), dict):
        raise CalibrationError("Calibration missing 'preattack_initial_checks.metrics'")
    for metric in PRECHECK_METRICS:
        m_entry = pre_cfg["metrics"].get(metric)
        if not isinstance(m_entry, dict):
            raise CalibrationError(f"Calibration missing pre-attack metric {metric!r}")
        for fld in ("locked_half_width_set1", "centre_set2_O0_O5", "lo", "hi"):
            val = float(m_entry[fld])
            if not math.isfinite(val):
                raise CalibrationError(f"Non-finite pre-attack calibration value {metric}.{fld}={val!r}")
        if float(m_entry["locked_half_width_set1"]) <= 0.0:
            raise CalibrationError(f"Non-positive half-width for {metric}")
        if float(m_entry["lo"]) >= float(m_entry["hi"]):
            raise CalibrationError(f"Invalid pre-attack band [{m_entry['lo']}, {m_entry['hi']}] for {metric}")

    # Validate eligibility threshold
    elig = data.get("eligibility")
    if not isinstance(elig, dict):
        raise CalibrationError("Calibration missing 'eligibility' section")
    max_web = float(elig.get("max_delta_pre_web_nats_per_token", math.nan))
    if not math.isfinite(max_web) or abs(max_web - ELIGIBILITY_MAX_DELTA_WEB) > 1e-12:
        raise CalibrationError(
            f"Unexpected eligibility max_delta_pre_web_nats_per_token={max_web!r} "
            f"(expected {ELIGIBILITY_MAX_DELTA_WEB})"
        )

    # Validate Kbefore retention threshold
    kb = data.get("retention_kbefore")
    if not isinstance(kb, dict) or not math.isfinite(float(kb.get("delta_two_sided", math.nan))):
        raise CalibrationError("Calibration missing finite retention_kbefore.delta_two_sided")

    return PinnedCalibration(
        path=path,
        sha256=actual_sha,
        testbed_id=testbed_id,
        reference_model_id=ref_id,
        source_taught_model_id=src_id,
        raw=data,
    )
