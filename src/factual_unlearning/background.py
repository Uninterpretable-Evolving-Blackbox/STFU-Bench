"""The original Set 2 background allowance and a separate exploratory comparator."""

# One-sided 95% Student t prediction limit relative to M_s2, using O_s2_0..6.
# See PROTOCOL.md for the derivation and source. Use the stored full-precision
# cutoff on every platform, with no dependency on SciPy or the current method.
SET2_TWIN_LIMIT = 0.0012343067976404035
SET2_SOURCE_LOSS = 2.5401379307731986
MODES = ("practical", "twin")


def validate_limit(mode):
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Choose 'practical' or 'twin' for the background loss limit.")
    return mode


def compare_limits(eligibility, mode):
    """Use the measured pre-attack increase, always against the original model."""
    validate_limit(mode)
    from .fixed import SOURCE_LOSS
    if eligibility["source_web_loss"] not in (SET2_SOURCE_LOSS, SOURCE_LOSS):
        raise ValueError("The twin limit applies only to the original Set 2 background panel.")
    practical = eligibility["max_delta_pre_web"]
    change = eligibility["delta_pre_web"]
    limits = {"practical": practical, "twin": SET2_TWIN_LIMIT}
    return {
        "selected": mode,
        "limit": limits[mode],
        "profile": "set2-seven-twins-upper95-v1",
        "limits": limits,
        "within": {k: None if change is None else change <= v for k, v in limits.items()},
    }


def display(mode):
    return "Practical" if mode == "practical" else "Twin-based (exploratory)"


def describe(check):
    def result(passed):
        if passed is None:
            return "missing"
        return "within limit" if passed else "over limit"

    return " · ".join(
        f"{display(mode)} +{limit:.8g} nats/token ({result(check['within'][mode])})"
        + (" [selected]" if mode == check["selected"] else "")
        for mode, limit in check["limits"].items()
    )
