"""Note-neutral accent doubles: spend weak subdivision singles on strong hits.

The timing model's count probabilities carry no usable evidence at fill
positions (2026-12-05 measurement), so doubles are not promoted by count
evidence at all. Instead a strong detected onset on an existing single
becomes a double and one nearby weak synthetic subdivision single is spent
— the timing note count is preserved exactly and no timestamp moves."""

from numbers import Real

import numpy as np

from tools.config import config

from .v2_timing_counts import forward_playability_enabled

SUBDIVISION, MODEL, COVERAGE, STRUCTURAL = 1, 2, 4, 8

_MATCH_WINDOW = 2 * 512 / 44100  # two onset-envelope hops at 44.1 kHz
_TOL = 1e-9


def accent_fraction(playability_mode=None):
    """Opt-in chart-wide accent cap fraction; zero outside forward playability and Single Mode."""
    if getattr(config, "single_notes_only_flag", False) or not forward_playability_enabled(playability_mode):
        return 0.
    value = getattr(config, "v2_accent_double_fraction", 0.)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("v2_accent_double_fraction must be a finite numeric value within [0, 1]")
    return float(value)


def _inside(time, intervals, inclusive):
    for lo, hi in intervals:
        if inclusive and lo - _TOL <= time <= hi + _TOL:
            return True
        if not inclusive and lo - _TOL <= time < hi - _TOL:
            return True
    return False


def exchange(candidates, peaks, strengths, *, bpm, fraction, strong_quantile,
             intro_until, entry_windows, silent_spans, entry_gap, max_gap):
    """Promote strong-onset singles by spending weak subdivision donors nearby.

    Pure: input rows are copied, never mutated. Rows carry ``time``, ``count``
    and the ``_accent_origin`` provenance mask; promoted rows gain
    ``accent_double``. Returns ``(rows, report)`` with exact timing note
    conservation in ``timing_notes_before``/``timing_notes_after``."""
    result = sorted((dict(item) for item in candidates), key=lambda item: item["time"])
    notes = sum(int(item["count"]) for item in result)
    report = {"eligible": 0, "promoted": 0, "unserved": 0, "removed_subdivision_singles": 0,
              "timing_notes_before": notes, "timing_notes_after": notes, "reason": None}
    if fraction <= 0 or len(result) < 2:
        return result, report
    if not np.isfinite(bpm) or bpm <= 0:
        report["reason"] = "invalid bpm"
        return result, report
    peaks = np.asarray(peaks, dtype=np.float64)
    strengths = np.asarray(strengths, dtype=np.float64)
    if len(peaks) != len(strengths):
        report["reason"] = "mismatched onset evidence"
        return result, report
    if not len(peaks):
        report["reason"] = "no onsets"
        return result, report
    if not (np.isfinite(peaks).all() and np.isfinite(strengths).all()):
        report["reason"] = "nonfinite onset evidence"
        return result, report

    times = np.asarray([item["time"] for item in result], np.float64)
    entry_windows = sorted((float(lo), float(hi)) for lo, hi in entry_windows)
    silent_spans = sorted((float(lo), float(hi)) for lo, hi in silent_spans)

    def protected(time):
        return (time < intro_until - _TOL or _inside(time, entry_windows, inclusive=False)
                or _inside(time, silent_spans, inclusive=True))

    def same_segment(a, b):
        lo, hi = min(a, b), max(a, b)
        return not any(lo < start + _TOL and end < hi + _TOL
                       for start, end in [*entry_windows, *silent_spans])

    # strongest (then earliest) peak per candidate; equidistant peaks prefer the earlier candidate
    matched = {}
    for peak, strength in zip(peaks, strengths):
        index = int(np.searchsorted(times, peak))
        near = [i for i in (index - 1, index) if 0 <= i < len(times)]
        if not near:
            continue
        nearest = min(near, key=lambda i: (abs(times[i] - peak), times[i]))
        if abs(times[nearest] - peak) <= _MATCH_WINDOW + _TOL:
            current = matched.get(nearest)
            if current is None or (strength, -peak) > (current[0], -current[1]):
                matched[nearest] = (float(strength), float(peak))

    threshold = float(np.quantile(strengths, min(max(strong_quantile, 0.), 1.)))
    cap = int(fraction * len(result))
    if cap <= 0:
        return result, report

    frozen = {float(times[0]), float(times[-1])}
    if entry_gap > 0:
        for index, gap in enumerate(np.diff(times)):
            if gap >= entry_gap - _TOL:
                frozen.add(float(times[index]))
                frozen.add(float(times[index + 1]))

    beat, bar = 60. / bpm, 240. / bpm
    live = list(times)  # surviving times, sorted — adjacency is always read from here
    removed = set()
    promoted_times = []

    def deletion_legal(time):
        index = live.index(time)
        if index == 0 or index == len(live) - 1:
            return False
        gap = live[index + 1] - live[index - 1]
        if entry_gap > 0 and gap >= entry_gap - _TOL:
            return False
        if max_gap > 0 and gap > max_gap + _TOL:
            return False
        return True

    recipients = []
    for index, item in enumerate(result):
        evidence = matched.get(index)
        if (item["count"] == 1 and evidence is not None and 0 < evidence[0] and evidence[0] >= threshold
                and item.get("_accent_origin", 0) & (MODEL | COVERAGE) and not protected(item["time"])):
            recipients.append((item, item["time"], evidence[0]))
    report["eligible"] = len(recipients)
    recipients.sort(key=lambda row: (-row[2], row[1]))

    for item, time, strength in recipients:
        if report["promoted"] >= cap:
            break
        if any(abs(time - other) < beat - _TOL for other in promoted_times):
            continue
        donors = []
        for other, row in enumerate(result):
            donor_time = row["time"]
            if (row is item or row["count"] != 1 or row.get("_accent_origin", 0) != SUBDIVISION
                    or donor_time in removed or donor_time in frozen or protected(donor_time)):
                continue
            if abs(donor_time - time) > bar + _TOL or not same_segment(donor_time, time):
                continue
            evidence = matched.get(other)
            donor_strength = evidence[0] if evidence is not None else None
            if donor_strength is not None and (donor_strength >= threshold or donor_strength >= strength):
                continue
            donors.append((donor_strength if donor_strength is not None else -1.,
                           abs(donor_time - time), donor_time))
        donors.sort()
        for _strength, _distance, donor_time in donors:
            if not deletion_legal(donor_time):
                continue
            item["count"] = 2
            item["accent_double"] = True
            live.remove(donor_time)
            removed.add(donor_time)
            promoted_times.append(time)
            report["promoted"] += 1
            report["removed_subdivision_singles"] += 1
            break

    result = [item for item in result if item["time"] not in removed]
    report["unserved"] = report["eligible"] - report["promoted"]
    report["timing_notes_after"] = sum(int(item["count"]) for item in result)
    return result, report
