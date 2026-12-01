"""Phase-2 consistency check (DESIGN.md §6.4): each rule fires on the situation it exists
for, and not on ordinary play.

Each test feeds a short script of event candidates, as the analyzer would, into a memory
with a small synthetic roster: home h1-h3 start with h4 on the bench, away a1-a3 start with
a4 on the bench. Times are seconds of the first half.
"""

import copy

from matchlive.common.config import load_config
from matchlive.events.analyzer import Candidate
from matchlive.events.consistency import ConsistencyChecker
from matchlive.memory.store import MatchMemory
from matchlive.memory.types import Event, Justification

ROSTER = ([{"hash": f"h{i}", "team_side": "home", "starting": i <= 3} for i in range(1, 5)]
          + [{"hash": f"a{i}", "team_side": "away", "starting": i <= 3} for i in range(1, 5)])
CONFIG = load_config()


def setup(consistency=True, replay=True):
    config = copy.deepcopy(CONFIG)
    config["loop"]["consistency"] = consistency
    config["loop"]["replay"] = replay
    return Feed(MatchMemory(ROSTER), ConsistencyChecker(config))


class Feed:
    """Feeds candidates as analyzer answers arriving at `t_known`; each call is one source."""

    def __init__(self, mem, checker):
        self.mem, self.checker, self.n = mem, checker, 0

    def __call__(self, t_known, type, team, second, replay=False, window=None, **players):
        # players: role=(track_id, player_id or None); tracks live in shot 1 of half 1.
        self.n += 1
        parts = tuple((role, (1, 1, track)) for role, (track, _) in players.items())
        cand = Candidate(type, team, second, parts, replay)
        window = window or (second - 15, second + 15)
        self.checker.tick(self.mem, (1, t_known))
        return self.checker.propose(self.mem, (1, t_known), 1, window, cand, f"obs:call{self.n}#0",
                                    [p for _, p in players.values()])


def cases(mem, constraint=None):
    return [c for c in mem.cases.values() if c.status == "open" and (constraint is None or c.constraint == constraint)]


def test_second_sighting_joins_the_entry_and_confirms_it():
    feed = setup(); mem, checker = feed.mem, feed.checker
    g = feed(130, "goal", "home", 100, player=(7, "h1"))
    assert mem.status(g) == "pending"                          # one source is not enough
    # The next window overlaps and sees the same goal: same entry, now confirmed.
    assert feed(155, "goal", "home", 104, player=(7, "h1")) == g
    assert mem.status(g) == "confirmed"
    assert mem.at((1, 160)).score == {"home": 1, "away": 0}


def test_event_is_confirmed_even_when_its_actor_is_unidentified():
    # Whether it happened and who did it are separate beliefs (DESIGN.md §6.4): two windows
    # agreeing on a goal confirm it, and the score counts it, with no scorer identified.
    feed = setup(); mem, checker = feed.mem, feed.checker
    g = feed(130, "goal", "away", 100, player=(7, None))
    feed(155, "goal", "away", 104, player=(9, None))
    assert mem.status(g) == "confirmed"
    assert mem.at((1, 160)).score == {"home": 0, "away": 1}


def test_player_only_the_second_sighting_identified_joins_the_entry():
    # Liverpool match, 1H 37:58: one window saw a Chelsea corner with no taker, the next saw
    # Willian take it. The second sighting supports the entry and brings its taker along.
    feed = setup(); mem, checker = feed.mem, feed.checker
    c = feed(130, "corner", "home", 100)
    assert feed(155, "corner", "home", 104, player=(9, "h2")) == c
    assert mem.event_players(c) == ("h2",)
    assert mem.at((1, 160)).player_stats["h2"]["corner"] == 1
    # Ruling that sighting out takes its taker out again.
    mem.reject_observation((1, 170), "obs:call2#0")
    assert mem.event_players(c) == ()


def test_unidentified_actor_is_resolved_through_another_sightings_track():
    # Both windows saw the shooter, on different tracks; only the second track is identified.
    feed = setup(); mem, checker = feed.mem, feed.checker
    s = feed(130, "shot", "away", 100, player=(7, None))
    feed(155, "shot", "away", 104, player=(9, "a1"))
    assert mem.event_players(s) == ("a1",)
    assert mem.at((1, 160)).player_stats["a1"]["shot"] == 1


def test_one_player_in_two_roles_names_neither():
    # Manchester United match, 2H 9': one window's substitution had its "in" and "out" tracks
    # both identified as the same player. Pooled into the entry, that names nobody.
    feed = setup(); mem, checker = feed.mem, feed.checker
    s = feed(130, "substitution", "home", 100, **{"in": (7, None)})
    feed(155, "substitution", "home", 104, **{"in": (8, "h2"), "out": (9, "h2")})
    assert mem.event_players(s) == (None, None)


def test_replay_candidate_matches_the_goal_it_repeats():
    feed = setup(); mem, checker = feed.mem, feed.checker
    g = feed(130, "goal", "home", 100, player=(7, "h1"))
    # Seen again 50 s later in a replay: its interval reaches back W seconds, so it matches.
    assert feed(190, "goal", "home", 150, replay=True, window=(140, 170), player=(9, "h1")) == g
    assert not cases(mem)


def test_replay_off_takes_the_replay_for_a_second_goal():
    # loop.replay off (DESIGN.md §7): the same replay is a live sighting 50 s after the goal,
    # so it is not matched to it — it becomes a second goal, which only the kick-off rule catches.
    feed = setup(replay=False); mem, checker = feed.mem, feed.checker
    g = feed(130, "goal", "home", 100, player=(7, "h1"))
    assert feed(190, "goal", "home", 150, replay=True, window=(140, 170), player=(9, "h1")) != g
    [case] = cases(mem, "kickoff_after_goal")
    assert g in case.evidence and g not in case.members


def test_two_shots_in_one_window_stay_two_events():
    feed = setup(); mem, checker = feed.mem, feed.checker
    a = feed(130, "shot", "home", 100)
    b = feed(130, "shot", "away", 122)
    assert a != b


def test_unflagged_goal_replay_opens_a_kickoff_case():
    # The duplicate that cost precision in results.md §11: a replay 30 s after the goal,
    # not recognised as one, arrives as a second live goal.
    feed = setup(); mem, checker = feed.mem, feed.checker
    g1 = feed(130, "goal", "home", 100, player=(7, "h1"))
    feed(145, "goal", "home", 100, player=(7, "h1"))          # confirmed by a second window
    g2 = feed(170, "goal", "home", 130)
    [case] = cases(mem, "kickoff_after_goal")
    # Only the new goal is in doubt; the standing one goes with the case as context and still counts.
    assert set(case.members) == {g2} and g1 in case.evidence
    assert mem.at((1, 200)).score["home"] == 1
    # A goal after a real restart is no conflict.
    feed(400, "goal", "home", 380)
    assert len(cases(mem, "kickoff_after_goal")) == 1


def test_duplicate_card_is_caught_before_it_becomes_a_red():
    feed = setup(); mem, checker = feed.mem, feed.checker
    y1 = feed(130, "yellow_card", "home", 100, player=(5, "h2"))
    y2 = feed(155, "yellow_card", "home", 125, player=(6, "h2"))
    [case] = cases(mem, "duplicate_card")
    assert set(case.members) == {y2} and y1 in case.evidence
    assert not any(c.derived for c in mem.at((1, 200)).cards)   # no red card inferred
    # Two different identified players carded close together is ordinary play.
    feed(300, "yellow_card", "away", 280, player=(8, "a1"))
    feed(320, "yellow_card", "away", 300, player=(9, "a2"))
    assert len(cases(mem, "duplicate_card")) == 1


def test_foul_and_its_free_kick_confirm_each_other():
    feed = setup(); mem, checker = feed.mem, feed.checker
    f = feed(130, "foul", "away", 100)
    k = feed(175, "free_kick", "home", 140)                     # 40 s later: the next window
    assert mem.status(f) == "confirmed" and mem.status(k) == "confirmed"
    checker.tick(mem, (1, 1000))
    assert not cases(mem)


def test_missing_partners_open_cases_only_after_the_wait():
    feed = setup(); mem, checker = feed.mem, feed.checker
    f = feed(130, "foul", "away", 100)
    checker.tick(mem, (1, 200))                                 # the restart could still be coming
    assert not cases(mem, "restart_after_foul")
    checker.tick(mem, (1, 300))                                 # 110 + 150 s: no restart came
    assert [c.members for c in cases(mem, "restart_after_foul")] == [(f,)]
    k = feed(700, "free_kick", "home", 660)                     # long after: not that foul's restart
    checker.tick(mem, (1, 1000))
    assert [c.members for c in cases(mem, "infringement_before_free_kick")] == [(k,)]
    # The infringing side never takes the free kick: a same-team pair is not a pair.
    feed2 = setup(); mem2, checker2 = feed2.mem, feed2.checker
    feed2(130, "foul", "away", 100)
    feed2(175, "free_kick", "away", 140)
    checker2.tick(mem2, (1, 1000))
    assert len(cases(mem2)) == 2


def test_substitution_must_take_a_player_off_the_pitch_and_on_from_the_bench():
    feed = setup(); mem, checker = feed.mem, feed.checker
    feed(130, "substitution", "home", 100, out=(1, "h1"), **{"in": (2, "h4")})
    feed(160, "substitution", "home", 100, out=(1, "h1"), **{"in": (2, "h4")})   # confirmed
    assert not cases(mem, "substitution_invalid")
    # h4 is already on and h1 already off: the same swap again is impossible.
    # (Lineups follow confirmed entries only, so the first swap had to be confirmed.)
    s2 = feed(900, "substitution", "home", 870, out=(3, "h1"), **{"in": (4, "h4")})
    assert [c.members for c in cases(mem, "substitution_invalid")] == [(s2,)]


def test_player_who_left_cannot_take_part_again():
    feed = setup(); mem, checker = feed.mem, feed.checker
    feed(130, "substitution", "home", 100, out=(1, "h1"), **{"in": (2, "h4")})
    feed(160, "substitution", "home", 100, out=(1, "h1"), **{"in": (2, "h4")})   # confirmed
    shot = feed(600, "shot", "home", 570, player=(3, "h1"))
    assert [c.members for c in cases(mem, "player_off_pitch")] == [(shot,)]
    # A card is not play: a substituted player can still be booked.
    feed(700, "yellow_card", "home", 670, player=(4, "h1"))
    assert len(cases(mem, "player_off_pitch")) == 1


def test_sources_naming_different_players_disagree():
    feed = setup(); mem, checker = feed.mem, feed.checker
    g = feed(130, "goal", "home", 100, player=(7, "h1"))
    feed(150, "goal", "home", 104, player=(8, "h2"))
    [case] = cases(mem, "claims_disagree")
    assert g in case.members and mem.status(g) == "pending"


def test_consistency_off_is_the_v2_baseline():
    feed = setup(consistency=False); mem, checker = feed.mem, feed.checker
    feed(130, "goal", "home", 100)
    feed(170, "goal", "home", 130)
    checker.tick(mem, (1, 1000))
    assert not mem.cases
    assert mem.at((1, 200)).score["home"] == 2                  # the replay counted as a goal


def test_a_sighting_matching_two_entries_opens_one_case():
    feed = setup(); mem = feed.mem
    feed(130, "goal", "home", 100)
    feed(150, "goal", "home", 125)                              # no time for a kick-off: one case
    c = feed(170, "goal", "home", 112)                           # overlaps both
    # Which of the two it is a sighting of is the arbiter's call, in one case.
    assert [x.constraint for x in mem.cases.values() if c in x.members] == ["ambiguous_match"]


def test_two_events_in_one_answer_and_two_changes_at_once_stay_apart():
    feed = setup(); mem, checker = feed.mem, feed.checker
    # One answer reports two shots by one side 4 s apart: the model told them apart.
    a = checker.propose(mem, (1, 130), 1, (90, 120), Candidate("shot", "home", 100, (), False), "obs:one#0", [])
    b = checker.propose(mem, (1, 130), 1, (90, 120), Candidate("shot", "home", 104, (), False), "obs:one#1", [])
    assert a != b and mem.status(a) == mem.status(b) == "pending"
    # Two home changes a few seconds apart, each going-off player named: two substitutions.
    s1 = feed(300, "substitution", "home", 280, out=(5, "h1"))
    s2 = feed(310, "substitution", "home", 285, out=(6, "h2"))
    assert s1 != s2 and not cases(mem, "claims_disagree")


def test_a_foul_and_its_free_kick_stand_on_their_own_sightings():
    feed = setup(); mem = feed.mem
    foul = feed(130, "foul", "away", 100)
    kick = feed(150, "free_kick", "home", 110)
    assert mem.status(foul) == mem.status(kick) == "confirmed"   # each the other's second source
    # The free kick was no free kick: it falls, and the foul is back to its own lone sighting.
    mem.reject_observation((1, 300), "obs:call2#0")
    assert mem.status(kick) == "retracted" and mem.status(foul) == "pending"


def test_with_the_check_off_there_are_no_cases_and_a_change_counts_once():
    feed = setup(consistency=False); mem = feed.mem
    feed(130, "shot", "home", 100, player=(7, "h1"))
    feed(150, "shot", "home", 104, player=(7, "h2"))             # the same track read as another player
    assert not mem.cases
    # Every candidate is its own entry: the same change reported twice fields the substitute once.
    feed(300, "substitution", "home", 280, out=(5, "h1"), **{"in": (6, "h4")})
    feed(330, "substitution", "home", 285, out=(5, "h1"), **{"in": (6, "h4")})
    on = mem.at((1, 600)).on_field["home"]
    assert on.count("h4") == 1 and "h1" not in on


def recheck(feed, eid, t_known, type, team, second, **players):
    """A re-check's candidate for entry `eid` (DESIGN.md §6.4)."""
    feed.n += 1
    parts = tuple((role, (1, 1, track)) for role, (track, _) in players.items())
    cand = Candidate(type, team, second, parts, False)
    return feed.checker.recheck(feed.mem, (1, t_known), eid, 1, (second - 15, second + 15), cand,
                                f"obs:call{feed.n}#0", [p for _, p in players.values()])


def test_recheck_that_sees_a_lone_sighting_again_confirms_it():
    feed = setup(); mem = feed.mem
    c = feed(130, "corner", "home", 100)
    assert mem.status(c) == "pending"
    assert recheck(feed, c, 200, "corner", "home", 101)
    assert mem.status(c) == "confirmed"
    assert [j.kind for _, j in mem.justifications[c]] == ["observation", "recheck"]


def test_recheck_that_sees_something_else_leaves_it_pending():
    feed = setup(); mem = feed.mem
    c = feed(130, "corner", "home", 100)
    assert not recheck(feed, c, 200, "shot", "home", 100)          # another type
    assert not recheck(feed, c, 200, "corner", "away", 100)        # the other team
    assert not recheck(feed, c, 200, "corner", "home", 140)        # another time
    assert mem.status(c) == "pending" and len(mem.justifications[c]) == 1
    assert len(mem.entries) == 1                                # nothing else it saw is proposed


def test_recheck_naming_another_player_disagrees():
    feed = setup(); mem = feed.mem
    y = feed(130, "yellow_card", "home", 100, player=(7, "h1"))
    assert recheck(feed, y, 200, "yellow_card", "home", 101, player=(8, "h2"))
    [case] = cases(mem, "claims_disagree")
    assert y in case.members and mem.status(y) == "pending"


def test_recheck_falls_with_the_sighting_it_rechecks():
    # Liverpool match, 1H 17:08: a replay of Lovren's goal taken for a new live goal; the arbiter
    # rejected that sighting, and a re-check of the same replay arrived after. The re-check
    # looked at the same footage, so it cannot keep the goal standing (DESIGN.md §5.2).
    feed = setup(); mem = feed.mem
    g = feed(130, "goal", "away", 100)
    mem.reject_observation((1, 150), "obs:call1#0")
    assert recheck(feed, g, 170, "goal", "away", 101)
    assert mem.status(g) == "retracted"
    assert mem.at((1, 200)).score == {"home": 0, "away": 0}
    # And the other way round: rejected after the re-check confirmed it.
    c = feed(230, "corner", "home", 200)
    assert recheck(feed, c, 260, "corner", "home", 201) and mem.status(c) == "confirmed"
    mem.reject_observation((1, 290), f"obs:call{feed.n - 1}#0")
    assert mem.status(c) == "retracted"


# ---- two sightings confirm only while both hold (action_plan Phase 0 item 3) ----

def test_two_sightings_confirm_only_while_both_hold():
    # Either of the two ruled out (e.g. the first was a replay taken for live play) leaves one
    # lone sighting: the entry is pending again, not confirmed on it.
    for rejected in ("obs:call1#0", "obs:call2#0"):
        feed = setup(); mem = feed.mem
        g = feed(130, "goal", "home", 100)
        feed(155, "goal", "home", 104)
        assert mem.status(g) == "confirmed"
        mem.reject_observation((1, 300), rejected)
        assert mem.status(g) == "pending"
        assert mem.at((1, 300)).score == {"home": 0, "away": 0}
        # Earlier knowledge is untouched: by 200 it was confirmed.
        assert mem.at((1, 200)).score == {"home": 1, "away": 0}


def test_three_sightings_stay_confirmed_while_two_hold():
    feed = setup(); mem = feed.mem
    c = feed(130, "corner", "home", 100)
    feed(155, "corner", "home", 104)
    feed(180, "corner", "home", 106)
    mem.reject_observation((1, 300), "obs:call1#0")
    assert mem.status(c) == "confirmed"
    mem.reject_observation((1, 310), "obs:call3#0")
    assert mem.status(c) == "pending"


def test_a_verdict_a_paired_partner_and_a_recheck_still_confirm():
    # A verdict suffices on its own: ruling out the sighting it supports leaves it standing ...
    feed = setup(); mem = feed.mem
    g = feed(130, "goal", "home", 100)
    mem.add_justification((1, 200), g, Justification("verdict:C9", "verdict", True))
    mem.reject_observation((1, 210), "obs:call1#0")
    assert mem.status(g) == "confirmed"
    # ... but a sighting that joined an entry the arbiter added does not, once that verdict is overturned.
    s = mem.add_entry((1, 220), Event("shot", "away", ((1, 190), (1, 210))), Justification("verdict:C8", "verdict", True))
    feed(240, "shot", "away", 205)
    assert mem.status(s) == "confirmed"
    mem.reject_observation((1, 250), "verdict:C8")
    assert mem.status(s) == "pending"

    # A foul confirmed by its free kick stays confirmed when a second sighting of it is ruled out:
    # the pairing stands on the foul's first sighting, which holds.
    feed = setup(); mem = feed.mem
    foul = feed(130, "foul", "away", 100)
    kick = feed(175, "free_kick", "home", 140)
    assert feed(180, "foul", "away", 104) == foul
    mem.reject_observation((1, 300), "obs:call3#0")
    assert mem.status(foul) == mem.status(kick) == "confirmed"

    # A re-check confirms a lone sighting; with that sighting ruled out, a later one alone does not.
    feed = setup(); mem = feed.mem
    c = feed(130, "corner", "home", 100)
    assert recheck(feed, c, 200, "corner", "home", 101) and mem.status(c) == "confirmed"
    feed(220, "corner", "home", 103)
    mem.reject_observation((1, 300), "obs:call1#0")
    assert mem.status(c) == "pending"


# ---- the substitution limit (action_plan Phase 0 item 4) ----

# Five starters and five substitutes a side, so a team can make more than three changes.
SQUAD = ([{"hash": f"h{i}", "team_side": "home", "starting": i <= 5} for i in range(1, 11)]
         + [{"hash": f"a{i}", "team_side": "away", "starting": i <= 5} for i in range(1, 11)])


def squad_feed(limit=None, **overrides):
    config = copy.deepcopy(CONFIG)
    config["consistency"].update(overrides)
    return Feed(MatchMemory(SQUAD), ConsistencyChecker(config, limit))


def change(feed, n, out, sub):
    """The n-th home change (n = 0, 1, ...) seen by two windows, so it is confirmed."""
    t = 100 + 300 * n
    for dt in (0, 4):
        eid = feed(t + 30 + 6 * dt, "substitution", "home", t + dt, out=(10 * n + 1, out), **{"in": (10 * n + 2, sub)})
    return eid


def test_by_default_any_number_of_changes_is_valid():
    assert CONFIG["consistency"]["substitution_limit"] is None
    feed = squad_feed(); mem = feed.mem
    for n in range(5):
        change(feed, n, f"h{n + 1}", f"h{n + 6}")
    assert not cases(mem, "substitution_invalid")
    assert set(mem.at((1, 2000)).on_field["home"]) == {f"h{i}" for i in range(6, 11)}
    # The lineup checks still hold: h1 is no longer on the pitch, h6 no longer on the bench.
    s1 = feed(2000, "substitution", "home", 1970, out=(91, "h1"), **{"in": (92, "h7")})
    s2 = feed(2300, "substitution", "home", 2270, out=(93, "h8"), **{"in": (94, "h6")})
    assert [c.members for c in cases(mem, "substitution_invalid")] == [(s1,), (s2,)]


def test_a_limit_set_in_the_config_is_checked():
    feed = squad_feed(substitution_limit=3); mem = feed.mem
    for n in range(3):
        change(feed, n, f"h{n + 1}", f"h{n + 6}")
    assert not cases(mem, "substitution_invalid")
    fourth = feed(1100, "substitution", "home", 1000, out=(41, "h4"), **{"in": (42, "h9")})
    assert [c.members for c in cases(mem, "substitution_invalid")] == [(fourth,)]


def test_a_limit_in_the_match_metadata_overrides_the_config():
    from matchlive.common.match import prematch
    metadata = {"home_team_side": "left", "teams": {"home": "Home", "away": "Away"},
                "jersey_colors": {"home": ["blue", "#0000ff"], "away": ["red", "#ff0000"]},
                "tactics": {"home": "1-2-2", "away": "1-2-2"}, "game_date": "16/09/2016 - 22:00",
                "players": [{**p, "name": p["hash"], "short_name": p["hash"], "long_name": p["hash"],
                             "jersey_number": i, "position": None, "country": "-"}
                            for i, p in enumerate(SQUAD, 1)]}
    assert prematch(metadata)["substitution_limit"] is None             # not stated: the config's
    known = prematch({**metadata, "substitution_limit": 2})
    feed = squad_feed(known["substitution_limit"], substitution_limit=5); mem = feed.mem
    for n in range(2):
        change(feed, n, f"h{n + 1}", f"h{n + 6}")
    assert not cases(mem, "substitution_invalid")
    third = feed(800, "substitution", "home", 700, out=(31, "h3"), **{"in": (32, "h8")})
    assert [c.members for c in cases(mem, "substitution_invalid")] == [(third,)]
