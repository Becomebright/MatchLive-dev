"""Consistency check (DESIGN.md §6.4): pure rules that turn event candidates into memory ops.

Every candidate goes through two steps:
  1. Match it to existing entries — same type, same half, compatible team, overlapping event
     time; never an entry from the same answer (two events the model told apart), nor, for a
     substitution, one naming other players (another change). One match: the candidate becomes
     another justification of that entry. None: a new entry. Several: a new entry plus a case
     for the arbiter to say which one it was.
  2. Check the constraints. A new entry that excludes standing ones (two goals by one team with
     no time for a kick-off, the same player carded twice within a minute) opens a case with the
     new entry as its member and the standing ones as context; an invalid substitution, a player
     back on after leaving, or two sources naming different players open a case with those
     beliefs as members. A missing partner (a foul with no restart after it, a free
     kick with no infringement before it) is only judged once enough match time has passed
     for the partner to have been analysed — see `tick()`.
Perception proposes beliefs too (loop.state_to_perception): a number read on the pitch that
belongs to a player memory has off it — see `off_roster_read()`.

A foul and the free kick that restarts play after it confirm each other: each one's first
observation is added as a justification of the other, since two independent sources agree —
holding only while the entry's own first observation does.

A justification is sufficient (DESIGN.md §6.4) when a second, independent source agrees with
the entry (only while that source holds too: memory checks it on every read,
MatchMemory.status), or when a re-check of a lone live sighting sees it again (`recheck()`, loop.recheck:
the same analyzer on the same footage — not independent, a precision-for-recall trade); a
single sighting otherwise leaves it pending. Who did it is not part of this: the players
behind an event come from the Identity entries, which carry their own status.

Status is never written here, and cases are never closed here (that is the arbiter's call,
DESIGN.md §6.6): memory derives status from the justifications and open cases. No LLM is
called. The memory instance is passed in on every call by the runtime; this module keeps
none (DESIGN.md §8).
"""

from __future__ import annotations

from typing import Any, Sequence

from matchlive.events.analyzer import Candidate
from matchlive.memory.store import MatchMemory, resolve_players
from matchlive.memory.types import Event, Identity, Justification, Participant, Time

# The two mutually exclusive rows of the §6.4 table that compare an entry with its
# neighbours: (constraint, event types, config key of the gap, must be the same player).
# After a goal play restarts with a kick-off, so one team cannot score twice within the gap
# (one of the two is almost always a replay seen as new). The same player carded twice
# within the gap is far likelier one card reported twice — and two yellows would send them off.
EXCLUSIONS = (("kickoff_after_goal", ("goal",), "kickoff_gap", False),
              ("duplicate_card", ("yellow_card", "red_card"), "card_gap", True))

# Infringement and restart pairing (§6.4): type -> (partner types, window as multiples of
# pair_window relative to the event, constraint opened when the partner is missing or None).
# Offsides and penalties pair too, but only a foul and a free kick have a missing-partner rule.
PARTNERS = {"foul": (("free_kick", "penalty"), (0, 1), "restart_after_foul"),
            "offside": (("free_kick",), (0, 1), None),
            "free_kick": (("foul", "offside"), (-1, 0), "infringement_before_free_kick"),
            "penalty": (("foul",), (-1, 0), None)}


class ConsistencyChecker:
    def __init__(self, config: dict[str, Any], substitution_limit: int | None = None):
        # `config` is the whole config: the `consistency` and `events` sections, and the
        # loop.consistency switch (off = the v2 baseline, every candidate confirmed as is).
        self.cfg = config["consistency"]
        # Substitutions per team: the match's own limit if its metadata.json states one
        # (Match.prematch), else consistency.substitution_limit; None checks no count.
        self.substitution_limit = self.cfg["substitution_limit"] if substitution_limit is None else substitution_limit
        self.live_margin = config["events"]["live_margin"]
        self.replay_lookback = config["events"]["replay_lookback"]
        self.enabled = config["loop"]["consistency"]
        self.replay = config["loop"]["replay"]
        # The confidence-gating baseline (DESIGN.md §10), None for the method.
        self.gate = self.cfg.get("gate")

    # ---- step 1 + 2 for one candidate ----

    def propose(self, mem: MatchMemory, t_known: Time, half: int, window: tuple[float, float],
                cand: Candidate, obs_id: str, players: Sequence[str | None]) -> str:
        """Write one candidate (its participants' voted players in `players`) into memory at
        knowledge time `t_known`; return the id of the entry it now supports (None if the
        confidence gate dropped it)."""
        if self.gate is not None and (cand.confidence is None or cand.confidence < self.gate):
            # The confidence-gating baseline: an unsure sighting is not written at all.
            return None
        # Participants' identities first: a track an event references gets an Identity entry,
        # justified by the perception vote (which needs two clear reads, so it suffices).
        for (_, key), player in zip(cand.participants, players):
            if player:
                self._identity(mem, t_known, key, player)

        event = self._event(half, window, cand)

        if not self.enabled:
            return mem.add_entry(t_known, event, Justification(obs_id, "observation", True))

        events = live_events(mem)
        track_players = mem.track_players()
        call = obs_id.rsplit("#", 1)[0]
        # Two candidates of one answer are two events the model told apart, and a substitution
        # naming other players is another change (several are often made at once): neither is a
        # sighting of the other.
        matches = [m for m in matching(events, event)
                   if not any(j.obs_id.rsplit("#", 1)[0] == call for _, j in mem.justifications[m])
                   and not (event.type == "substitution" and _disagree(mem.entries[m], event, track_players))]
        if self.gate is not None:
            # The confidence-gating baseline (MemTX-like): a confident sighting is taken as true
            # at once — joined to the entry it matches, or a new confirmed entry; no constraints.
            if matches:
                mem.add_justification(t_known, matches[0], Justification(obs_id, "observation", True))
                return matches[0]
            return mem.add_entry(t_known, event, Justification(obs_id, "observation", True))
        if len(matches) == 1:
            self._join(mem, t_known, matches[0], event, obs_id, "observation", None)
            return matches[0]

        # A single sighting never suffices on its own (DESIGN.md §6.4).
        eid = mem.add_entry(t_known, event, Justification(obs_id, "observation", False))
        if len(matches) > 1:
            # Which entry it is a sighting of is the arbiter's call; the constraints on a new entry
            # would only find the same entries again (a second case on the same members).
            mem.open_case(t_known, [*matches, eid], "ambiguous_match", [obs_id])
            return eid
        self._check_new(mem, t_known, eid, events)
        return eid

    def recheck(self, mem: MatchMemory, t_known: Time, eid: str, half: int, window: tuple[float, float],
                cand: Candidate, obs_id: str, players: Sequence[str | None]) -> bool:
        """One candidate of the re-check of entry `eid` (DESIGN.md §6.4): if it is a sighting of
        that entry by step 1's rule, it joins the entry as a "recheck" justification, sufficient
        unless it names other players. Returns whether it joined. Whatever else the re-check saw
        is not proposed: the regular windows have analysed that footage already."""
        event = self._event(half, window, cand)
        if not matching([(eid, mem.entries[eid])], event):
            return False
        for (_, key), player in zip(cand.participants, players):
            if player:
                self._identity(mem, t_known, key, player)
        # It re-checks the entry's lone sighting, and holds only while that does (DESIGN.md §5.2).
        self._join(mem, t_known, eid, event, obs_id, "recheck", mem.justifications[eid][0][1].obs_id)
        return True

    def _event(self, half: int, window: tuple[float, float], cand: Candidate) -> Event:
        """The event a candidate claims, with its event-time interval (DESIGN.md §5.2, §6.5)."""
        # loop.replay off: the replay flag is ignored and the sighting is taken as live.
        if cand.replay and self.replay:
            interval = ((half, max(0.0, window[0] - self.replay_lookback)), (half, window[1]))
        else:
            margin = self.live_margin.get(cand.type, self.live_margin["default"])
            interval = ((half, max(0.0, cand.second - margin)), (half, cand.second + margin))
        return Event(cand.type, cand.team, interval,
                     tuple(Participant(role, track_key=key) for role, key in cand.participants))

    def _join(self, mem: MatchMemory, t_known: Time, eid: str, event: Event, obs_id: str, kind: str,
              of: str | None) -> None:
        """A sighting of entry `eid` becomes one more justification of it (step 1)."""
        clash = _disagree(mem.entries[eid], event, mem.track_players())
        # Claims that agree pool their participants: who this sighting saw joins the entry
        # (DESIGN.md §6.4 step 1), so a player only the second window identified is not lost.
        mem.add_justification(t_known, eid, Justification(obs_id, kind, not clash,
                                                          () if clash else event.participants, of))
        if clash:
            mem.open_case(t_known, [eid, obs_id], "claims_disagree", [obs_id])

    def _identity(self, mem: MatchMemory, t_known: Time, key: tuple, player: str) -> None:
        vote = "vote:" + "/".join(map(str, key)) + ":" + player
        # A vote the arbiter has ruled out is no claim. With loop.state_to_perception off, identity
        # keeps voting for that player on the track whatever memory says; writing it again would
        # give an entry born retracted and a case holding the track's confirmed identity pending.
        if vote in mem.rejected:
            return
        claims = [(eid, e) for eid, e in mem.entries.items()
                  if isinstance(e, Identity) and e.track_key == key and mem.status(eid) != "retracted"]
        if any(e.player_id == player for _, e in claims):
            return
        eid = mem.add_entry(t_known, Identity(key, player), Justification(vote, "observation", True))
        # The gating baseline and loop.consistency off have no cases: the later claim wins.
        if claims and self.enabled and self.gate is None:
            mem.open_case(t_known, [c for c, _ in claims] + [eid], "claims_disagree")

    # ---- constraints on a new entry ----

    def _check_new(self, mem: MatchMemory, t_known: Time, eid: str, events: list[tuple[str, Event]]) -> None:
        # `events` is the entry list from before `eid` was added.
        e = mem.entries[eid]
        half, t = e.t_interval[1]
        track_players = mem.track_players()
        players = _by_role(e, track_players)

        for constraint, types, gap, same_player in EXCLUSIONS:
            if e.type not in types:
                continue
            clash = [oid for oid, o in events if o.type in types and o.t_interval[1][0] == half and _same_team(o, e)
                     and abs(o.t_interval[1][1] - t) < self.cfg[gap]
                     and (not same_player or _by_role(o, track_players).get("player") == players.get("player"))]
            if clash:
                # Only the new entry is in doubt: the standing ones go with the case as context (the
                # arbiter may still reject their observations), and stay as they are meanwhile.
                mem.open_case(t_known, [eid], constraint, clash)

        if e.type == "substitution" or (e.type not in ("yellow_card", "red_card") and any(players.values())):
            # The lineups as known now, just before this event.
            before = mem.at((half, t - 0.01), known_by=t_known)
            on_field, bench = sum(before.on_field.values(), []), sum(before.bench.values(), [])
            if e.type == "substitution":
                out, sub = players.get("out"), players.get("in")
                made = len(before.events(type="substitution", team=e.team, status="confirmed")) if e.team else 0
                if (out and out not in on_field) or (sub and sub not in bench) \
                        or (self.substitution_limit is not None and made >= self.substitution_limit):
                    mem.open_case(t_known, [eid], "substitution_invalid")
            elif any(p in mem.roster and p not in on_field and p not in bench for p in players.values() if p):
                # A player who was sent off or substituted is neither on the pitch nor on the
                # bench; they cannot take part in play again (cards can go to anyone).
                mem.open_case(t_known, [eid], "player_off_pitch")

        # An infringement and the restart after it confirm each other.
        partner = self._partner(events, e)
        if partner is not None:
            for a, b in ((eid, partner), (partner, eid)):
                first, own = mem.justifications[b][0][1].obs_id, mem.justifications[a][0][1].obs_id
                if all(j.obs_id != first for _, j in mem.justifications[a]):
                    # It confirms this entry only while the entry's own sighting holds: rejecting
                    # that leaves no entry standing on a sighting of another event.
                    mem.add_justification(t_known, a, Justification(first, "observation", True, (), own))
            # A partner that turns up after its absence was already judged is new evidence
            # for that case; closing it is the arbiter's call.
            for c in (mem.cases[cid] for x in (eid, partner) for cid in mem.open_cases(x)):
                if c.constraint in ("restart_after_foul", "infringement_before_free_kick"):
                    mem.add_evidence(t_known, c.case_id, [first])

    def _partner(self, events: list[tuple[str, Event]], e: Event) -> str | None:
        """The nearest entry among `events` that pairs with `e` (PARTNERS), taken by the other
        team — the infringing side never takes the free kick."""
        if e.type not in PARTNERS:
            return None
        types, (lo, hi), _ = PARTNERS[e.type]
        w = self.cfg["pair_window"]
        half, t = e.t_interval[1]
        found = [(abs(o.t_interval[1][1] - t), oid) for oid, o in events
                 if o.type in types and o.t_interval[1][0] == half and lo * w <= o.t_interval[1][1] - t <= hi * w
                 and (o.team is None or e.team is None or o.team != e.team)]
        return min(found)[1] if found else None

    # ---- evidence from perception (loop.state_to_perception) ----

    def off_roster_read(self, mem: MatchMemory, t_known: Time, obs_id: str, player: str) -> str | None:
        """A track keeps reading as `player`, whom memory has off the pitch (the observation
        `obs_id`, see runtime.runner.off_roster_obs). It contradicts the lineup — a missed
        substitution, or misreads — so it joins the open off_roster_read case of that player
        (opening one if there is none) as one more independent source. Returns the case id
        when the case has just reached `off_roster_k` sources: per-frame perception conflicts
        go to the arbiter only then, so one misread never does (DESIGN.md §6.4)."""
        if not self.enabled or self.gate is not None:
            return None
        case = next((c for c in mem.cases.values() if c.status == "open" and c.constraint == "off_roster_read"
                     and c.members[0].endswith(":" + player)), None)
        if case is None:
            case_id = mem.open_case(t_known, [obs_id], "off_roster_read", [obs_id])
        else:
            case_id = case.case_id
            mem.add_evidence(t_known, case_id, [obs_id])
        return case_id if len(mem.cases[case_id].evidence) == self.cfg["off_roster_k"] else None

    # ---- missing-partner constraints, judged once time has passed ----

    def tick(self, mem: MatchMemory, t_known: Time) -> None:
        """Open a case for every foul with no restart after it, and every free kick with no
        infringement before it, once `missing_wait` s of match time have passed since the
        event (so the partner's window has been analysed and its result has arrived)."""
        if not self.enabled or self.gate is not None:
            return
        events = live_events(mem)
        cased = {(m, c.constraint) for c in mem.cases.values() for m in c.members}
        for eid, e in events:
            constraint = PARTNERS.get(e.type, (None, None, None))[2]
            half, t = e.t_interval[1]
            if constraint and (half, t + self.cfg["missing_wait"]) <= t_known \
                    and (eid, constraint) not in cased and self._partner(events, e) is None:
                mem.open_case(t_known, [eid], constraint)


def matching(events: list[tuple[str, Event]], event: Event) -> list[str]:
    """Step 1 (DESIGN.md §6.4): the entries among `events` that a sighting of `event` belongs
    to — same type and half, overlapping time, compatible team."""
    return [eid for eid, e in events
            if e.type == event.type and _overlaps(e.t_interval, event.t_interval) and _same_team(e, event)]


def live_events(mem: MatchMemory) -> list[tuple[str, Event]]:
    """The event entries that still stand (not retracted)."""
    return [(eid, e) for eid, e in mem.entries.items() if isinstance(e, Event) and mem.status(eid) != "retracted"]


def _by_role(event: Event, track_players: dict[tuple, str]) -> dict[str, str | None]:
    return dict(zip((p.role for p in event.participants), resolve_players(event, track_players)))


def _disagree(a: Event, b: Event, track_players: dict[tuple, str]) -> bool:
    """Two claims about one event disagree when they name different identified players in the same role."""
    old, new = _by_role(a, track_players), _by_role(b, track_players)
    return any(old[r] and new[r] and old[r] != new[r] for r in old.keys() & new.keys())


def _overlaps(a: tuple[Time, Time], b: tuple[Time, Time]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _same_team(a: Event, b: Event) -> bool:
    return a.team is None or b.team is None or a.team == b.team
