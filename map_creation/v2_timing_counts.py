"""Shared timing count decisions for v2 generation."""

from numbers import Real

import numpy as np

from tools.config import config


def _unit_config(name):
    value = getattr(config, name, 0.)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value < 1):
        raise ValueError(f"{name} must be a finite numeric value within [0, 1)")
    return float(value)


def double_margin():
    """Active single-to-double count margin, or zero when playability is off."""
    if not config.v2_playability_enabled:
        return 0.
    return _unit_config("v2_timing_double_margin")


def forward_playability_enabled(playability_mode=None):
    """Use the resolved mode for runs and built-in settings for standalone calls."""
    if not config.v2_playability_enabled:
        return False
    if playability_mode is not None:
        return playability_mode == "forward"
    return (getattr(config, "v2_note_postprocessing_mode", "search") == "forward"
            and not getattr(config, "v2_cleanup_note_heuristics", True)
            and (getattr(config, "v2_playability_priority", False)
                 or getattr(config, "v2_playability_reach", False)))


def double_gate(playability_mode=None):
    """Evidence floors for margin promotions in playability-enabled forward maps."""
    if not forward_playability_enabled(playability_mode):
        return 0., 0.
    return (_unit_config("v2_timing_double_ratio_floor"), _unit_config("v2_timing_double_mass_floor"))


def _double_labels(p1, p2, margin, gate):
    if margin == 0. or gate == (0., 0.):
        return p2 + margin > p1
    ratio_floor, mass_floor = gate
    evidence = p2 >= mass_floor
    if ratio_floor:
        mass = p1 + p2
        evidence = evidence & (mass > 0.) & (p2 >= ratio_floor * mass)
    return (p2 > p1) | ((p2 + margin > p1) & evidence)


def event_counts(probabilities, bias, margin, gate=(0., 0.)):
    """Decode per-frame note counts without changing the event-frame decision."""
    probabilities = np.asarray(probabilities)
    base = (probabilities + [0, bias, bias]).argmax(axis=-1)
    counts = np.where(base > 0, 1 + _double_labels(probabilities[:, 1], probabilities[:, 2], margin, gate), 0)
    return counts.astype(np.int32)


def fill_count(row, margin, gate=(0., 0.)):
    """Decode the count label of one timing-fill insertion."""
    return 1 + int(_double_labels(row[1], row[2], margin, gate))
