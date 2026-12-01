"""Deterministic pre-fetching of bounded evidence before arbiter round 1.

Plans small, non-overlapping memory and video requests from the case state already known at
`t_bound` (never reading future entries or frames). Controlled by `arbiter.prefetch` in
`configs/default.yaml` (off by default so lazy round-1 evidence gathering and historical
API caches remain unchanged).
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Mapping

from matchlive.memory.store import MatchMemory
from matchlive.memory.types import Event, Time

PREFETCH_CONSTRAINTS = frozenset({
    "restart_after_foul",
    "infringement_before_free_kick",
    "replay_unlocated",
    "ambiguous_match",
    "recheck_unresolved",
})


def plan_evidence(mem: MatchMemory, case_id: str, sources: Mapping[str, Mapping[str, Any]],
                  t_bound: Time) -> list[dict[str, Any]]:
    """Return bounded tool requests (`why`, `list_events`, `get_frames`) to pre-fetch for `case_id`."""
    past = mem.at(t_bound).mem
    case = past.cases.get(case_id)
    if case is None or case.constraint not in PREFETCH_CONSTRAINTS:
        return []
    half, bound = t_bound
    members = [eid for eid in case.members
               if isinstance(past.entries.get(eid), Event) and past.entries[eid].t_interval[0][0] == half][:3]
    requests: list[dict[str, Any]] = [
        {"tool": "why", "args": {"entry": eid}, "reason": "member_provenance"} for eid in members
    ]
    active = [eid for eid in members if past.status(eid) != "retracted"]
    if not active:
        return requests

    ranges: list[tuple[float, float, str]] = []

    def add_span(lo: float, hi: float, reason: str) -> None:
        lo, hi = max(0.0, lo), min(bound, hi)
        if len(ranges) >= 3 or not lo < hi or any(lo >= a and hi <= b for a, b, _ in ranges):
            return
        ranges.append((lo, hi, reason))

    def sightings(eid: str):
        for _, j in past.justifications[eid]:
            cand = sources.get(j.obs_id, {}).get("candidate", {})
            second = cand.get("second")
            if past.holds(j) and isinstance(second, (int, float)) and not isinstance(second, bool) \
                    and isfinite(second) and 0.0 <= second <= bound:
                yield float(second), bool(cand.get("replay"))

    if case.constraint == "replay_unlocated":
        for eid in active:
            event = past.entries[eid]
            lo, hi = event.t_interval[0][1], event.t_interval[1][1]
            replay = next((t for t, is_replay in sightings(eid) if is_replay), None)
            if replay is None:
                continue
            add_span(replay - 5.0, replay + 7.0, "replay_sighting")
            # A penalty or goal can be the live action behind a replay labelled as a shot.
            family = {event.type} | ({"goal", "penalty", "shot"} if event.type in {"goal", "penalty", "shot"} else set())
            alternatives: list[tuple[float, str]] = []
            for other, e in past.entries.items():
                if (other in members or not isinstance(e, Event) or e.type not in family
                        or past.status(other) != "confirmed" or e.t_interval[0][0] != half
                        or (e.team is not None and event.team is not None and e.team != event.team)):
                    continue
                live_times = [t for t, is_replay in sightings(other) if not is_replay and lo <= t < replay]
                if live_times:
                    alternatives.append((max(live_times), other))
            used: list[float] = []
            for t, _ in sorted(alternatives, reverse=True):
                if any(abs(t - u) < 6.0 for u in used):
                    continue
                used.append(t)
                add_span(t - 6.0, t + 6.0, "earlier_compatible_live_sighting")
            if not alternatives:
                add_span(max(lo, replay - 60.0), replay - 5.0, "earlier_live_search")
            requests.append({"tool": "list_events",
                             "args": {"half": half, "start": max(0.0, lo), "end": min(bound, hi)},
                             "reason": "replay_lookback_memory"})
    else:
        for eid in active:
            live = sorted({t for t, is_replay in sightings(eid) if not is_replay})
            if not live:
                continue  # Never invent an action second from an interval midpoint.
            anchor = live[len(live) // 2]
            add_span(anchor - 6.0, anchor + 7.0, "reported_live_sighting")
            if case.constraint == "restart_after_foul":
                add_span(anchor + 7.0, anchor + 35.0, "possible_restart_early")
                add_span(anchor + 35.0, anchor + 60.0, "possible_restart_late")
            elif case.constraint == "infringement_before_free_kick":
                add_span(anchor - 35.0, anchor - 6.0, "possible_infringement")
        if ranges:
            requests.append({"tool": "list_events",
                             "args": {"half": half, "start": min(r[0] for r in ranges),
                                      "end": max(r[1] for r in ranges)},
                             "reason": "nearby_memory"})

    return requests + [
        {"tool": "get_frames", "args": {"half": half, "start": a, "end": b},
         "reason": reason, "frame_limit": 8}
        for a, b, reason in ranges
    ]
