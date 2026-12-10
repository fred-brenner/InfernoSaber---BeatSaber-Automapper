"""Chart-relative local density for the player's fast-horizontal wording.

"Fast pattern" here means this local swing-density rule, distinct from the
fixed same-hand gap controlled by ``v2_fast_gap_seconds``.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from tools.config import config

STATE_KEY = "_fast_horizontal_profile"
HORIZONTAL = (2, 3)
WINDOW_SECONDS = 1.
_SETTING = "v2_fast_horizontal_bps_percentile"
_TOL = 1e-9


def _validate(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not 0 <= value <= 100 or not isfinite(value):
        raise ValueError(f"{_SETTING} must be a finite number between 0 and 100")
    return float(value)


def validated_percentile() -> float:
    return _validate(getattr(config, _SETTING))


@dataclass(frozen=True)
class DensityProfile:
    events: np.ndarray
    cutoff: float
    percentile: float
    window: float
    dense_event_share: float

    def local_bps(self, times) -> np.ndarray:
        return _local_bps(self.events, times, self.window)

    def dense_mask(self, times) -> np.ndarray:
        return self.local_bps(times) > self.cutoff + _TOL

    def is_dense(self, time) -> bool:
        return bool(self.dense_mask(time))


def _local_bps(events, times, window):
    times = np.asarray(times, dtype=np.float64)
    radius = window / 2.
    # Keep a swing at either exact boundary on the intended side despite roundoff.
    return (np.searchsorted(events, times + radius - _TOL, side="left")
            - np.searchsorted(events, times - radius - _TOL, side="left")) / window


def swing_event_times(notes, eps=None) -> np.ndarray:
    if eps is None:
        eps = config.min_time_diff
    hand_times = ([], [])
    for note in notes:
        hand = note.get("hand")
        if hand in (0, 1) and note.get("kind") != "chain_sample":
            hand_times[hand].append(note["time"])
    groups = []
    for times in hand_times:
        times = np.sort(np.asarray(times, dtype=np.float64))
        if times.size:
            groups.append(times[np.r_[True, np.diff(times) > eps + _TOL]])
    if not groups:
        return np.asarray([], dtype=np.float64)
    return np.sort(np.concatenate(groups))


def build_profile(notes, percentile=None, window=WINDOW_SECONDS) -> DensityProfile | None:
    percentile = validated_percentile() if percentile is None else _validate(percentile)
    if percentile >= 100.:
        return None
    events = swing_event_times(notes)
    if events.size < 2 or events[-1] == events[0]:
        return None
    events.setflags(write=False)
    per_event = _local_bps(events, events, window)
    cutoff = float(np.percentile(per_event, percentile))
    share = float(np.count_nonzero(per_event > cutoff + _TOL) / events.size)
    return DensityProfile(events, cutoff, float(percentile), float(window), share)


def dense_ids(notes, profile) -> set:
    if profile is None:
        return set()
    notes = list(notes)
    if not notes:
        return set()
    mask = profile.dense_mask([note["time"] for note in notes])
    return {note["id"] for note, dense in zip(notes, mask) if dense}


def dense_horizontal_ids(notes, profile) -> list:
    if profile is None:
        return []
    candidates = [note for note in notes
                  if note["hand"] in (0, 1) and note["d"] in HORIZONTAL
                  and note.get("kind") != "chain_sample"]
    if not candidates:
        return []
    mask = profile.dense_mask([note["time"] for note in candidates])
    accepted = [note for note, dense in zip(candidates, mask) if dense]
    return [note["id"] for note in sorted(accepted, key=lambda note: (note["time"], note["id"]))]


def summary(profile, seconds=0.) -> dict:
    if profile is None:
        return {"active": False}
    return {"active": True, "percentile": float(profile.percentile),
            "cutoff_bps": float(profile.cutoff), "events": int(len(profile.events)),
            "dense_event_share": float(profile.dense_event_share),
            "seconds": float(seconds)}
