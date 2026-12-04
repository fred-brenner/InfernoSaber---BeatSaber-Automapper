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
    """Whether a sorted onset sequence has a later onset inside the inclusive window."""
    if gap <= 0:
        return False
    index = bisect.bisect_right(times, float(time) + config.min_time_diff)
    return index < len(times) and times[index] <= float(time) + gap + 1e-9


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


def enforce_center_view(notes, index):
    """Move or drop center notes that hide a close follower of either hand."""
    from map_creation.v2_forward_directions import _findings, _gates, _overlap_conflicts
    from map_creation.v2_playability_reach import forbidden_cut

    stats = {"checked": 0, "moved": 0, "dropped": 0, "dropped_notes": []}
    gap = gap_seconds()
    if gap <= 0 or not notes:
        return stats
    times = onset_times(notes)
    eps, flow_on, _, fast, counter_on, _, same_hand, cross = _gates()
    dropped = set()

    def flow_sets(window):
        flow, counter = _findings(window, eps, flow_on, eps, fast, counter_on)
        return set(flow), set(counter)

    for note in sorted(list(notes), key=lambda item: (item["time"], item["id"])):
        if note["id"] in dropped or not is_center(note) or not has_follower(note["time"], times, gap):
            continue
        stats["checked"] += 1
        window = sorted((item for item in notes
                         if item["hand"] == note["hand"]
                         and item["id"] not in dropped and item["id"] not in index._dropped
                         and abs(float(item["time"]) - float(note["time"])) <= 1.0),
                        key=lambda item: (item["time"], item["id"]))
        before_flow, before_counter = flow_sets(window)
        out = note["x"] - 1 if note["hand"] == 0 else note["x"] + 1
        candidates = []
        if out not in (1, 2):
            candidates.append((out, 1))
        if note["d"] not in (0, 4, 5):
            candidates.extend(((note["x"], 0), (out, 0)))
        accepted = False
        low, high = (0, 2) if note["hand"] == 0 else (1, 3)
        for x, y in candidates:
            trial = dict(note, x=x, y=y)
            if not low <= x <= high or not index.accepts(trial) or forbidden_cut(trial):
                continue
            if _overlap_conflicts(index, trial, dropped | index._dropped, same_hand, cross):
                continue
            trial_window = sorted((trial if item["id"] == note["id"] else item
                                   for item in window),
                                  key=lambda item: (item["time"], item["id"]))
            trial_flow, trial_counter = flow_sets(trial_window)
            if trial_flow - before_flow or trial_counter - before_counter:
                continue
            note["x"], note["y"] = x, y
            stats["moved"] += 1
            accepted = True
            break
        if not accepted:
            dropped.add(note["id"])
            index.remove_ids({note["id"]})
            stats["dropped"] += 1
            if len(stats["dropped_notes"]) < 20:
                stats["dropped_notes"].append({key: note[key] for key in ("id", "time", "hand", "x", "y", "d")})
    notes[:] = [note for note in notes if note["id"] not in dropped]
    return stats


def blocks_view(existing, proposed):
    """Whether proposed additions create a center-note/follower pair."""
    gap = gap_seconds()
    proposed = list(proposed)
    if gap <= 0 or not proposed:
        return False
    eps = float(config.min_time_diff)
    proposed_times = [float(note["time"]) for note in proposed]
    low = min(proposed_times) - gap - eps - 1e-9
    high = max(proposed_times) + gap + eps + 1e-9
    nearby = [note for note in existing
              if note.get("kind") != "chain_sample" and low <= float(note["time"]) <= high]
    existing_times = onset_times(nearby)
    merged_times = onset_times([*nearby, *proposed])
    for note in proposed:
        if is_center(note) and has_follower(note["time"], merged_times, gap):
            return True
    for note in nearby:
        if (is_center(note) and not has_follower(note["time"], existing_times, gap)
                and has_follower(note["time"], merged_times, gap)):
            return True
    return False
