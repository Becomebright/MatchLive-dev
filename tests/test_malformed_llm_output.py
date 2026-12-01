"""A malformed model answer never stops a match (action_plan Phase 0 item 1).

The analyzer's and the arbiter's answers are cached, so an answer that raised once would raise
on every re-run at the same place. Malformed fields (an id given as a list or an object, a
missing field, a value of the wrong type) drop what they belong to: an analyzer answer gives
fewer candidates, a verdict is void and its case stays open. Last, run_live itself turns
anything that still raises into no candidates / a void verdict and carries on.
"""

import copy
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import matchlive.arbiter.verdict
import matchlive.events.analyzer
import matchlive.runtime.runner as runner
from matchlive.arbiter.verdict import apply_verdict
from matchlive.common.cache import load_perceived, save_perception
from matchlive.common.config import load_config
from matchlive.events.analyzer import Request, parse_candidates
from matchlive.memory.store import MatchMemory
from matchlive.memory.types import Event, Identity, Justification

CONFIG = load_config()
ROSTER = ([{"hash": f"h{i}", "team_side": "home", "starting": i <= 3, "jersey_number": i, "short_name": f"H{i}"}
           for i in range(1, 5)]
          + [{"hash": f"a{i}", "team_side": "away", "starting": i <= 3, "jersey_number": i, "short_name": f"A{i}"}
             for i in range(1, 5)])


# ---- the event analyzer's answer ----

REQUEST = Request([], {"P1": (1, 4, 7)}, [10.0, 10.5, 11.0])


def answer(*events, **extra):
    return json.dumps({"events": list(events), **extra})


@pytest.mark.parametrize("text", [
    None, "", "not json", "[]", '"events"', "42", json.dumps({"events": {"type": "goal"}}),
    json.dumps({"events": "goal"}), json.dumps({"events": None}),
    answer("junk", 3, None, ["goal"]),
    answer({"type": ["goal"], "frame": 1}, {"type": {"goal": 1}, "frame": 1}, {"type": None, "frame": 1}),
    answer({"type": "goal", "frame": "2"}, {"type": "goal", "frame": [2]}, {"type": "goal", "frame": 2.0},
           {"type": "goal", "frame": True}, {"type": "goal"}, {"type": "goal", "frame": 99}),
])
def test_analyzer_answer_of_the_wrong_shape_gives_no_candidate(text):
    assert parse_candidates(text, REQUEST) == []


def test_analyzer_participant_with_a_malformed_id_is_dropped_not_the_event():
    # The crash seen live: an ID given as a list (unhashable) was looked up in the ID table.
    text = answer({"type": "goal", "team": "home", "frame": 2, "replay": False, "participants": [
        {"role": "player", "id": ["P1"]}, {"role": "player", "id": {"P1": 1}}, {"role": "player", "id": 1},
        {"role": "player"}, "P1", ["P1"], {"role": "fouled", "id": "P1"}]})
    [c] = parse_candidates(text, REQUEST)
    assert (c.type, c.team, c.second, c.participants) == ("goal", "home", 10.5, (("fouled", (1, 4, 7)),))
    # Participants that are no list at all, and a team, replay flag or confidence of the wrong type.
    for parts in (5, "P1", {"role": "player", "id": "P1"}, None):
        text = answer({"type": "shot", "frame": 1, "participants": parts, "team": ["home"], "confidence": "high"})
        [c] = parse_candidates(text, REQUEST)
        assert c.participants == () and c.team is None and c.confidence is None


# ---- the arbiter's verdict ----

def disputed():
    """Memory with one open case on a goal seen once; returns (memory, case id, goal id)."""
    mem = MatchMemory(ROSTER)
    goal = mem.add_entry((1, 130), Event("goal", "home", ((1, 90), (1, 110))), Justification("obs:w1#0", "observation", False))
    case = mem.open_case((1, 130), [goal], "kickoff_after_goal")
    return mem, case, goal


def rule(mem, case, verdict):
    return apply_verdict(mem, (1, 300), case, verdict, ["ev1"], (1, 200), CONFIG["events"]["live_margin"],
                         lambda key: True, lambda a, b: False)


@pytest.mark.parametrize("verdict", [
    None, [], "reject everything", {"actions": "reject"}, {"actions": {"op": "reject"}}, {"summary": "no actions"},
    {"actions": ["reject", 3, None]},
    # Ids of the wrong type: unhashable ones used to raise inside set() / `in`.
    {"actions": [{"op": "reject", "observation": ["obs:w1#0"], "evidence": ["ev1"]}]},
    {"actions": [{"op": "reject", "observation": {"id": "obs:w1#0"}, "evidence": ["ev1"]}]},
    {"actions": [{"op": "support", "entry": ["E1"], "evidence": ["ev1"]}]},
    {"actions": [{"op": "support", "entry": {"E1": 1}, "evidence": ["ev1"]}]},
    {"actions": [{"op": "support", "evidence": ["ev1"]}]},
    {"actions": [{"op": "support", "entry": "E1", "evidence": [["ev1"]]}]},
    {"actions": [{"op": "support", "entry": "E1", "evidence": [{"id": "ev1"}]}]},
    {"actions": [{"op": "support", "entry": "E1", "evidence": "ev1"}]},
    {"actions": [{"op": ["support"], "entry": "E1", "evidence": ["ev1"]}]},
    # Tracks and times that are no numbers, or no finite ones.
    {"actions": [{"op": "identity", "track": [1, float("nan"), 2], "player": "h1", "evidence": ["ev1"]}]},
    {"actions": [{"op": "identity", "track": [1, float("inf"), 2], "player": "h1", "evidence": ["ev1"]}]},
    {"actions": [{"op": "identity", "track": "1/4/7", "player": "h1", "evidence": ["ev1"]}]},
    {"actions": [{"op": "identity", "track": [1, [4], 7], "player": "h1", "evidence": ["ev1"]}]},
    {"actions": [{"op": "identity", "track": [1, 4], "player": "h1", "evidence": ["ev1"]}]},
    {"actions": [{"op": "identity", "track": [1, 4, 7], "evidence": ["ev1"]}]},
    {"actions": [{"op": "identity", "track": [1, 4, 7], "player": ["h1"], "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": ["foul"], "team": "away", "half": 1, "second": 80, "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": ["away"], "half": 1, "second": 80, "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": float("inf"), "second": 80,
                  "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": float("nan"),
                  "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 0, "second": 80, "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "second": 80, "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": 80,
                  "participants": [{"role": "player", "track": [1, 4]}], "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": 80,
                  "participants": [{"role": "player", "track": [1, float("inf"), 7]}], "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": 80,
                  "participants": ["player"], "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": 80,
                  "participants": 5, "evidence": ["ev1"]}]},
    {"actions": [{"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": 80,
                  "participants": [{"role": "player", "player": ["a1"]}], "evidence": ["ev1"]}]},
])
def test_malformed_verdict_is_void_and_changes_nothing(verdict):
    mem, case, goal = disputed()
    ops = len(mem.ops)
    void = rule(mem, case, verdict)
    assert isinstance(void, str)
    assert len(mem.ops) == ops and mem.cases[case].status == "open" and mem.status(goal) == "pending"


def test_a_well_formed_write_after_a_malformed_one_is_not_applied_either():
    # All or nothing: one malformed write voids the whole verdict.
    mem, case, goal = disputed()
    void = rule(mem, case, {"actions": [{"op": "support", "entry": goal, "evidence": ["ev1"]},
                                        {"op": "reject", "observation": ["obs:w1#0"], "evidence": ["ev1"]}]})
    assert void and mem.cases[case].status == "open" and mem.status(goal) == "pending"
    # The same verdict, well formed, applies.
    assert rule(mem, case, {"actions": [{"op": "support", "entry": goal, "evidence": ["ev1"]}]}) is None
    assert mem.status(goal) == "confirmed"


# ---- run_live carries on ----

class Capture:
    """A video of blank frames."""

    def grab(self):
        return True

    def retrieve(self):
        return True, np.zeros((54, 96, 3), np.uint8)

    def release(self):
        pass


class Client:
    """The analyzer and the arbiter, scripted: `windows` is the analyzer's answer for each window
    in call order (then no events); the arbiter asks for one tool, then gives `verdict`."""

    def __init__(self, windows, verdict):
        self.windows, self.verdict, self.calls = list(windows), verdict, []

    def generate(self, parts, json_output=True, **kwargs):
        if parts[0].startswith("You are the arbiter"):
            role = "arbiter"
            text = json.dumps({"verdict": self.verdict} if any(isinstance(p, str) and p.startswith("[ev1]") for p in parts)
                              else {"requests": [{"tool": "list_events", "args": {"half": 1, "start": 0, "end": 40}}]})
        else:
            role = "analyzer"
            text = self.windows.pop(0) if self.windows else answer()
        self.calls.append(role)
        return SimpleNamespace(text=text, latency=1.0, call_id=f"c{len(self.calls)}", model="scripted", cached=True)


@pytest.fixture
def match(tmp_path, monkeypatch):
    """A 40 s match per half with nothing tracked (windows 0-30 s and 25-40 s): only the scripted
    model's answers make anything happen."""
    fps, n = 25.0, 1000
    arrays = {"shot_id": np.zeros(n, np.int32), "det": np.zeros((0, 7), np.float32),
              "track": np.zeros((0, 8), np.float32), "jersey": np.zeros((0, 2), np.float32),
              "color": np.zeros((0, 3), np.float32)}
    for half in (1, 2):
        save_perception(tmp_path / f"half{half}.npz", arrays, {"fps": fps, "n_frames": n})
    monkeypatch.setattr(runner, "cache_path", lambda config, video, name, half, start, n: tmp_path / f"half{half}.npz")
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    prematch = {"teams": {"home": "Home", "away": "Away"},
                "jersey_colors": {"home": ["blue", "#0000ff"], "away": ["red", "#ff0000"]},
                "sides": {1: {"home": "left", "away": "right"}, 2: {"home": "right", "away": "left"}},
                "players": ROSTER}
    return SimpleNamespace(name="scripted", prematch=prematch, video_path=lambda half: tmp_path / f"video{half}.mp4")


def live(match, client, out_dir):
    config = load_config(overrides=["loop.recheck=false"])
    mem = runner.run_live(config, match, out_dir, client)
    rows = [json.loads(line) for line in open(out_dir / "windows.jsonl")]
    return mem, rows, json.loads((out_dir / "cases.json").read_text())


# Two home goals 32 s apart, one per window of the first half: no time for a kick-off, so a case.
FIRST = answer({"type": "goal", "team": "home", "frame": 5, "replay": False,
                "participants": [{"role": "player", "id": ["P1"]}, {"role": "player", "id": {"P1": 1}}]},
               {"type": ["goal"], "frame": 3}, "junk")
SECOND = answer({"type": "goal", "team": "home", "frame": 20, "replay": False, "participants": 5})
MALFORMED_VERDICT = {"summary": "?", "actions": [{"op": "reject", "observation": ["obs:c1#0"], "evidence": ["ev1"]}]}


def test_run_live_survives_malformed_answers_and_verdicts(match, tmp_path):
    mem, rows, cases = live(match, Client([FIRST, SECOND], MALFORMED_VERDICT), tmp_path / "run")
    # Every window answered; the malformed fields were dropped, the goals kept.
    assert len(rows) == 4 and all("error" not in r for r in rows)
    assert [len(r["candidates"]) for r in rows] == [1, 1, 0, 0]
    assert all(c["participants"] == [] for r in rows for c in r["candidates"])
    # The verdict was void, as was the one more try it gets; the case stays open.
    [case] = mem.cases.values()
    assert case.constraint == "kickoff_after_goal" and case.status == "open"
    assert [c["retry"] for c in cases] == [False, True] and all(c["void"].startswith("reject:") for c in cases)
    # The frames each half's windows were shown are saved as JSON (common.cache.save_perceived), no pickle.
    run = tmp_path / "run"
    assert len(load_perceived(run / "perceived_half1.json")) == 80 and not list(run.glob("*.pkl"))


def test_run_live_turns_what_still_raises_into_no_candidates_and_a_void_verdict(match, tmp_path, monkeypatch):
    parse = matchlive.events.analyzer.parse_candidates
    calls = []

    def parse_or_raise(text, request):
        calls.append(text)
        if len(calls) == 3:                 # the first window of the second half
            raise TypeError("unhashable type: 'list'")
        return parse(text, request)

    def check_raises(*args, **kwargs):      # something in a verdict no check foresaw
        raise TypeError("unhashable type: 'dict'")

    monkeypatch.setattr(matchlive.events.analyzer, "parse_candidates", parse_or_raise)
    monkeypatch.setattr(matchlive.arbiter.verdict, "live_events", check_raises)
    good = {"summary": "the second goal stands", "actions": []}
    mem, rows, cases = live(match, Client([FIRST, SECOND, FIRST], good), tmp_path / "run")
    assert len(rows) == 4 and [len(r["candidates"]) for r in rows] == [1, 1, 0, 0]
    [case] = mem.cases.values()
    assert case.status == "open"
    assert len(cases) == 2 and all(c["void"].startswith("malformed verdict (TypeError") for c in cases)


def test_a_bug_while_writing_a_checked_verdict_stops_the_run(match, tmp_path, monkeypatch):
    # Only malformed input is void; an error in memory's own writes is a bug, never hidden as a void
    # verdict retried on top of a half-written one.
    def broken(self, *args, **kwargs):
        raise RuntimeError("bug in close_case")

    monkeypatch.setattr(MatchMemory, "close_case", broken)
    with pytest.raises(RuntimeError, match="bug in close_case"):
        live(match, Client([FIRST, SECOND], {"summary": "dismissed", "actions": []}), tmp_path / "run")


def test_a_verdict_is_checked_whole_before_anything_is_written(monkeypatch):
    # Valid writes before a malformed one: the check fails, nothing at all is written.
    mem, case, goal = disputed()
    mem.add_entry((1, 140), Identity((1, 4, 7), "h1"), Justification("vote:1/4/7:h1", "observation", True))
    ops = len(mem.ops)
    verdict = {"actions": [{"op": "support", "entry": goal, "evidence": ["ev1"]},
                           {"op": "reject", "observation": "obs:w1#0", "evidence": ["ev1"]},
                           {"op": "identity", "track": [1, 4, 7], "player": "h2", "evidence": ["ev1"]},
                           {"op": "add_event", "type": "foul", "team": "away", "half": 1, "second": 80,
                            "participants": [{"role": "player", "track": [1, 4]}], "evidence": ["ev1"]}]}
    assert rule(mem, case, verdict) == "add_event: unknown track"
    assert len(mem.ops) == ops and mem.cases[case].status == "open"
    # A check that raises (input no check foresaw) is void the same way, memory untouched.
    def matching(*args):
        raise KeyError("x")

    monkeypatch.setattr(matchlive.arbiter.verdict, "matching", matching)
    verdict["actions"][3]["participants"] = []
    assert rule(mem, case, verdict).startswith("malformed verdict (KeyError")
    assert len(mem.ops) == ops and mem.cases[case].status == "open"


def test_an_error_while_writing_is_raised_not_turned_void(monkeypatch):
    mem, case, goal = disputed()

    def broken(*args, **kwargs):
        raise RuntimeError("bug in add_justification")

    monkeypatch.setattr(mem, "add_justification", broken)
    with pytest.raises(RuntimeError, match="bug in add_justification"):
        rule(mem, case, {"actions": [{"op": "support", "entry": goal, "evidence": ["ev1"]}]})


def test_a_retried_case_is_seen_as_it_stood_when_it_opened(match, tmp_path, monkeypatch):
    # The case opens at 1H 41 s (the second window's answer lands); its verdict is void and lands at
    # 43 s, when the arbiter tries again. The retry's tools and packet stay bounded at 41 s.
    from matchlive.runtime.evidence import EvidenceTools
    bounds, call = [], EvidenceTools.call

    def spy(self, mem, t_bound, tool, args, **kwargs):
        bounds.append(t_bound)
        return call(self, mem, t_bound, tool, args, **kwargs)

    monkeypatch.setattr(EvidenceTools, "call", spy)
    client = Client([FIRST, SECOND], MALFORMED_VERDICT)
    generate = client.generate
    packets = []

    def recording(parts, **kwargs):
        if parts[0].startswith("You are the arbiter"):
            packets.append(parts[1])
        return generate(parts, **kwargs)

    client.generate = recording
    _, _, cases = live(match, client, tmp_path / "run")
    assert [(c["retry"], tuple(c["opened"])) for c in cases] == [(False, (1, 41.0)), (True, (1, 41.0))]
    assert len(bounds) == 2 and set(bounds) == {(1, 41.0)}
    assert all("The case opened at half 1, 00:41.0." in p for p in packets) and len(packets) == 4
