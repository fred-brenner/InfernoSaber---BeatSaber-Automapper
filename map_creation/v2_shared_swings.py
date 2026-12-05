"""Guarded matching-arrow recuts on fast doubles.

Human fast passages often carry both hands through the same vertical swing.
This pass tries the two vertical pairs (0/0 up, 1/1 down) on exact-time
directed doubles whose preceding same-hand onset is close, and accepts a
recut only when every guard still holds: physical clearance, flow and
counter legality on both edges, speed-cap arrivals, forbidden cuts and
no increase in any style-cost component. Both edits commit atomically or
not at all; positions and times never change. Entirely opt-in via
``v2_shared_fast_swings`` and never runs in search or Single Mode.
"""

from tools.config import config
from map_creation import v2_forward_flow as flow
from map_creation.v2_forward_clearance import LocalNoteIndex

_TOL = 1e-9
_PROPOSALS = ((0, 0), (1, 1))


def enabled():
    # the run-mode gate lives in _note_cleanup (playability_mode == "forward");
    # the config postprocessing mode is resolved independently of it
    return (bool(getattr(config, "v2_shared_fast_swings", False))
            and getattr(config, "v2_playability_enabled", False)
            and not getattr(config, "single_notes_only_flag", False))


def _ordinary(note):
    return note.get("kind") != "chain_sample" and note.get("d") in range(8)


def _pairs(notes):
    by_time = {}
    for note in notes:
        if note.get("kind") == "chain_sample":
            continue
        by_time.setdefault(float(note["time"]), []).append(note)
    for time in sorted(by_time):
        group = by_time[time]
        if len(group) == 2 and {note["hand"] for note in group} == {0, 1} \
                and all(_ordinary(note) for note in group):
            yield time, sorted(group, key=lambda note: note["hand"])


def _predecessor(context, note, eps, fast):
    """Unambiguous directed predecessor inside the fast gap, or None."""
    previous = context.previous(note)
    if previous is None:
        return None
    gap = float(note["time"]) - float(previous["time"])
    if not (eps < gap < fast):
        return None
    members = list(context.group(previous))
    if len(members) != 1 or members[0]["d"] == 8:
        return None
    return members[0]


def _successor(context, note, eps):
    """(unambiguous directed successor or None, group is unambiguous)."""
    following = context.following(note)
    if following is None:
        return None, True
    if float(following["time"]) - float(note["time"]) <= eps:
        return None, False
    members = list(context.group(following))
    if len(members) != 1 or members[0]["d"] == 8:
        return None, False
    return members[0], True


def _violations_by_hand(notes):
    bad = set()
    for hand in (0, 1):
        members = sorted((n for n in notes if n["hand"] == hand
                          and n.get("kind") != "chain_sample"),
                         key=lambda n: (float(n["time"]), n["id"]))
        bad |= flow._violations(members)
    return bad


def align_fast_doubles(notes, *, cap=None):
    """Recut fast exact-time doubles into shared vertical swings when safe."""
    from map_creation import v2_postprocessing as post
    from map_creation.v2_forward_patterns import _cap_factor
    from map_creation.v2_playability_reach import forbidden_cut

    report = {"eligible": 0, "matched_before": 0, "recut": 0, "no_legal_pair": 0,
              "matched_after_cleanup": 0, "recuts": []}
    if cap is None:
        from map_creation.v2_forward_postprocessing import _default_cap
        cap = _default_cap(notes)
    eps = flow._eps()
    fast = float(getattr(config, "v2_fast_gap_seconds", .2) or 0.)
    if fast <= eps:
        return report
    same_hand_gap = max(eps, float(getattr(config, "v2_cleanup_same_dir_gap", .1) or 0.))
    index = LocalNoteIndex(notes)

    for time, pair in _pairs(notes):
        context = flow.FlowContext(notes)
        predecessors = [_predecessor(context, note, eps, fast) for note in pair]
        if any(previous is None for previous in predecessors):
            continue
        successors, clear = [], True
        for note in pair:
            successor, ok = _successor(context, note, eps)
            if not ok:
                clear = False
                break
            successors.append(successor)
        if not clear:
            continue
        report["eligible"] += 1
        if pair[0]["d"] == pair[1]["d"]:
            report["matched_before"] += 1
            continue

        before_bad = _violations_by_hand(notes)
        boundary_ids = {note["id"] for note in pair}
        for edge in (*predecessors, *(s for s in successors if s is not None)):
            boundary_ids.add(edge["id"])
        base_costs = {}
        for note in notes:
            if note["id"] in boundary_ids:
                base_costs[note["id"]] = flow.style_cost(
                    note, context.previous(note), context.following(note), context.group(note))
        old_arrivals = {}
        for note, previous in zip(pair, predecessors):
            old_arrivals[note["id"]] = flow._arrival([previous], note)
        for note, successor in zip(pair, successors):
            if successor is not None:
                old_arrivals[successor["id"]] = flow._arrival([note], successor)

        candidates = []
        for directions in _PROPOSALS:
            steps = [post._step_distance(note["d"], directions[i]) for i, note in enumerate(pair)]
            if any(step > 1 for step in steps):
                continue
            edits = sum(int(note["d"] != directions[i]) for i, note in enumerate(pair))
            candidates.append((edits, sum(steps), directions[0], directions))
        candidates.sort()

        chosen = None
        for _edits, _steps, _first, directions in candidates:
            edits = {}
            for i, note in enumerate(pair):
                trial = dict(note)
                trial["d"] = directions[i]
                edits[note["id"]] = trial
            if any(forbidden_cut(trial) for trial in edits.values()):
                continue
            ignore = tuple(note["id"] for note in pair)
            if not index.accepts_many(list(edits.values()), ignore_ids=ignore):
                continue
            legal = True
            for i, note in enumerate(pair):
                trial = edits[note["id"]]
                pred = flow._pred_tuple(context, note)
                if not post._flow_legal(trial["d"], pred, note["x"], note["y"],
                                        float(note["time"]), same_hand_gap):
                    legal = False
                    break
                successor = successors[i]
                if successor is not None and not post._flow_legal(
                        successor["d"], (float(note["time"]), note["x"], note["y"], trial["d"]),
                        successor["x"], successor["y"], float(successor["time"]), same_hand_gap):
                    legal = False
                    break
            if not legal:
                continue
            trial_all = [edits.get(note["id"], note) for note in notes]
            if not _violations_by_hand(trial_all) <= before_bad:
                continue
            speed_ok = True
            for i, note in enumerate(pair):
                trial = edits[note["id"]]
                previous = predecessors[i]
                dt = float(note["time"]) - float(previous["time"])
                arrival = flow._arrival([previous], trial)
                if arrival > max(cap(note) * _cap_factor(dt), old_arrivals[note["id"]]) + _TOL:
                    speed_ok = False
                    break
                successor = successors[i]
                if successor is not None:
                    succ_gap = float(successor["time"]) - float(note["time"])
                    succ_arrival = flow._arrival([trial], successor)
                    if succ_arrival > max(cap(successor) * _cap_factor(succ_gap),
                                          old_arrivals[successor["id"]]) + _TOL:
                        speed_ok = False
                        break
            if not speed_ok:
                continue
            trial_context = flow.FlowContext(trial_all)
            worse = False
            for trial_note in trial_all:
                if trial_note["id"] not in base_costs:
                    continue
                new_cost = flow.style_cost(trial_note, trial_context.previous(trial_note),
                                           trial_context.following(trial_note),
                                           trial_context.group(trial_note))
                if any(n_ > o_ + _TOL for n_, o_ in zip(new_cost, base_costs[trial_note["id"]])):
                    worse = True
                    break
            if worse:
                continue
            chosen = (directions, edits)
            break

        if chosen is None:
            report["no_legal_pair"] += 1
            continue
        directions, edits = chosen
        for i, note in enumerate(pair):
            note["d"] = directions[i]
        report["recut"] += 1
        report["recuts"].append({"ids": tuple(note["id"] for note in pair), "time": time,
                                 "directions": tuple(directions)})

    final_context = flow.FlowContext(notes)
    for time, pair in _pairs(notes):
        if pair[0]["d"] == pair[1]["d"]:
            predecessors = [_predecessor(final_context, note, eps, fast) for note in pair]
            if all(previous is not None for previous in predecessors):
                report["matched_after_cleanup"] += 1
    report["recuts"] = tuple(report["recuts"])
    return report
