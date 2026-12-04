"""Center-view visibility rule shared by v2 note decoding and postprocessing."""

import bisect
from numbers import Real

import numpy as np

from tools.config import config

CENTER_CELLS = frozenset({(1, 1), (2, 1)})
CENTER_CATEGORIES = (6, 7)


def gap_seconds():
    """Active either-hand center-view follower horizon."""
    if not config.v2_playability_enabled:
        return 0.
    value = getattr(config, "v2_center_view_gap_seconds", 0.)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError("v2_center_view_gap_seconds must be a finite nonnegative numeric value")
    return float(value)


def is_center(note):
    """Whether a colored note occupies a middle-row center cell."""
    return note.get("kind") != "chain_sample" and (note["x"], note["y"]) in CENTER_CELLS


def onset_times(notes):
    """Sorted colored-note onset times; chain samples never participate."""
    return sorted(float(note["time"]) for note in notes if note.get("kind") != "chain_sample")


def has_follower(time, times, gap):
    """Whether a later onset inside the inclusive center-view window exists."""
    if gap <= 0:
        return False
    ordered = sorted(float(value) for value in times)
    index = bisect.bisect_right(ordered, float(time) + config.min_time_diff)
    return index < len(ordered) and ordered[index] <= float(time) + gap + 1e-9


def mask_positions(outputs):
    """Zero middle-row center categories in both hands and renormalize.

    A hand with no remaining note-cell mass keeps its original distribution as
    the decode fallback; the returned count is the number of such hands.
    """
    masked, fallbacks = {}, 0
    for hand in ("red", "blue"):
        row = np.array(outputs[hand], dtype=np.float32, copy=True)
        candidate = row.copy()
        candidate[:, list(CENTER_CATEGORIES)] = 0
        if candidate[:, 1:].sum() <= 0:
            fallbacks += 1
        else:
            candidate /= candidate.sum(axis=-1, keepdims=True)
            row = candidate
        masked[hand] = row
    return masked, fallbacks
