"""Raw events can guide video inspection without granting access to revised memory."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from matchlive.app.qa import QAAgent, events_tools_instructions, instructions
from matchlive.common.config import load_config
from matchlive.memory.store import MatchMemory
from matchlive.memory.types import Event, Justification
from matchlive.runtime.qa_tools import QATools

VIDEO_TOOLS = ("get_frames", "get_event_evidence", "get_current_view")
NOW = (1, 1.5)


@pytest.fixture
def scene(monkeypatch):
    selected = []

    class Capture:
        def get(self, key):
            return 25.0

        def set(self, key, value):
            selected.append(value)

        def read(self):
            return True, np.zeros((80, 120, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    config = load_config(overrides=["loop.consistency=false"])
    prematch = {"players": [], "teams": {"home": "Home", "away": "Away"},
                "jersey_colors": {"home": ["blue", "#0000ff"], "away": ["red", "#ff0000"]}}
    match = SimpleNamespace(name="match", prematch=prematch, video_path=lambda half: "video")
    mem = MatchMemory([])
    entry = mem.add_entry((1, 1.0), Event("shot", "home", ((1, 0.5), (1, 1.0))),
                          Justification("live", "observation", True))
    future = mem.add_entry((1, 2.0), Event("goal", "away", ((1, 1.5), (1, 2.0))),
                           Justification("later", "observation", True))
    perceived = {h: {s: ([], None, [], 0) for s in (0.0, 0.5, 1.0, 1.5, 2.0)} for h in (1, 2)}
    return QATools(config, match, mem, perceived, {}), entry, future, selected


def test_raw_events_and_all_video_tools_stay_within_now(scene):
    tools, entry, future, selected = scene
    log = tools.dump_log(NOW, status=False)
    assert entry in log and future not in log and "[confirmed]" not in log
    requests = [("get_frames", {"half": 1, "start": 0, "end": 99}),
                ("get_event_evidence", {"entry": entry}), ("get_current_view", {})]
    for tool, args in requests:
        evidence = tools.call(NOW, tool, args, allowed=VIDEO_TOOLS, status=False)
        assert evidence.images and max(evidence.seconds) <= NOW[1]
        assert "[confirmed]" not in evidence.text
        assert "[pending]" not in evidence.text
    assert all(frame / 25 <= NOW[1] for frame in selected)
    assert 37 in selected and 38 not in selected
    # The original mode still includes the status on exactly the same event.
    assert "[confirmed]" in tools.call(NOW, "get_event_evidence", {"entry": entry}).text
    assert "Score (confirmed goals)" in tools.call(NOW, "get_state", {}).text


@pytest.mark.parametrize("tool", ["get_state", "get_player", "why", "list_events"])
def test_memory_tools_are_unavailable(scene, tool):
    tools, entry, _, selected = scene
    result = tools.call(NOW, tool, {"entry": entry, "name": "Home"}, allowed=VIDEO_TOOLS, status=False)
    assert result.text == f"error: tool {tool!r} is not available in this mode"
    assert not result.images and not selected


def test_future_video_and_events_are_unavailable(scene):
    tools, _, future, selected = scene
    for tool, args in [("get_frames", {"half": 1, "start": 2, "end": 3}),
                       ("get_frames", {"half": 2, "start": 0, "end": 1}),
                       ("get_event_evidence", {"entry": future})]:
        result = tools.call(NOW, tool, args, allowed=VIDEO_TOOLS, status=False)
        assert result.text.startswith("error:") and not result.images
    assert not selected


@pytest.mark.parametrize("raw_events", [False, True])
def test_video_evidence_drives_multiround_answer(scene, raw_events):
    tools, entry, _, _ = scene
    requests = [("get_frames", {"half": 1, "start": 0, "end": 99}),
                ("get_event_evidence", {"entry": entry}), ("get_current_view", {})]
    question = "Who shot?\nA. Home\nB. Away"
    context = tools.dump_log(NOW, status=False)
    seen = []

    def generate(parts):
        seen.append(parts)
        r = len(seen)
        expected = events_tools_instructions(tools.cfg, r) if raw_events else instructions(tools.cfg, r)
        assert parts[:3 if raw_events else 2] == ([expected, context, question] if raw_events else [expected, question])
        if r == 1:
            reply = {"requests": [{"tool": tool, "args": args} for tool, args in requests]}
        else:
            assert sum(isinstance(p, bytes) for p in parts) > 0
            text = "\n".join(p for p in parts if isinstance(p, str))
            assert ("[confirmed]" not in text) if raw_events else ("[confirmed]" in text)
            reply = {"answer": "A"}
        return SimpleNamespace(text=json.dumps(reply), latency=0.1)

    def call_tool(tool, args):
        return tools.call(NOW, tool, args, allowed=VIDEO_TOOLS, status=False) if raw_events else tools.call(NOW, tool, args)

    extra = {"context": context, "instructions_for": lambda r: events_tools_instructions(tools.cfg, r)} if raw_events else {}
    answer = QAAgent(tools.cfg, generate).answer(question, ["A", "B"], call_tool, **extra)
    assert answer.choice == "A" and answer.calls == 2
    assert answer.tools == list(VIDEO_TOOLS)


def test_clock_carries_into_the_next_minute():
    from matchlive.events.analyzer import clock
    assert clock(59.96) == "01:00.0" and clock(119.99) == "02:00.0"
    assert clock(0) == "00:00.0" and clock(65.25) == "01:05.2" and clock(1830.5) == "30:30.5"


def test_list_events_shows_every_event_of_a_long_span():
    # A count over the second half needs every shot, not the last 80 of them.
    config = load_config(overrides=["loop.consistency=false"])
    prematch = {"players": [], "teams": {"home": "Home", "away": "Away"},
                "jersey_colors": {"home": ["blue", "#0000ff"], "away": ["red", "#ff0000"]}}
    mem = MatchMemory([])
    for k in range(120):
        t = 10.0 + 20 * k
        mem.add_entry((2, t), Event("shot", "home", ((2, t - 10), (2, t))), Justification(f"obs:{k}#0", "observation", True))
    perceived = {h: {0.0: ([], None, [], 0), 2700.0: ([], None, [], 0)} for h in (1, 2)}
    tools = QATools(config, SimpleNamespace(name="match", prematch=prematch, video_path=lambda half: "video"),
                    mem, perceived, {})
    text = tools.call((2, 2500.0), "list_events", {"type": "shot", "half": 2}).text
    assert text.startswith("120 events:") and len(text.splitlines()) == 121
