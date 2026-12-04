"""Shared timing count decisions for v2 generation."""

from numbers import Real

import numpy as np

from tools.config import config


def double_margin():
    """Active single-to-double count margin, or zero when playability is off."""
    if not config.v2_playability_enabled:
        return 0.
    value = getattr(config, "v2_timing_double_margin", 0.)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value < 1):
        raise ValueError("v2_timing_double_margin must be a finite numeric value within [0, 1)")
    return float(value)


def event_counts(probabilities, bias, margin):
    """Decode per-frame note counts without changing the event-frame decision."""
    probabilities = np.asarray(probabilities)
    base = (probabilities + [0, bias, bias]).argmax(axis=-1)
    counts = np.where(base > 0, 1 + (probabilities[:, 2] + margin > probabilities[:, 1]), 0)
    return counts.astype(np.int32)


def fill_count(row, margin):
    """Decode the count label of one timing-fill insertion."""
    return 1 + int(row[2] + margin > row[1])
