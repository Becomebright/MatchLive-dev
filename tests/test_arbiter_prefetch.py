"""Arbiter evidence pre-fetching stays time-bounded and lets round 1 rule directly."""

import json
from types import SimpleNamespace

import numpy as np

from matchlive.arbiter.agent import Arbiter, Evidence, instructions
from matchlive.arbiter.prefetch import plan_evidence
from matchlive.common.config import load_config
from matchlive.memory.store import MatchMemory
from matchlive.memory.types import Event, Justification
from matchlive.runtime.evidence import EvidenceTools


def test_default_arbiter_without_prefetch_sends_original_round1():
    cfg = load_config()["arbiter"]
    assert cfg["prefetch"] is False
    seen = []

    def generate(parts):
        seen.append(parts)
        return SimpleNamespace(text=json.dumps({"verdict": {"writes": [], "summary": "ok"}}), latency=0.1)

    decision = Arbiter(cfg, generate).decide("CASE PACKET", lambda tool, args: Evidence("unused"))
    assert decision.calls == 1 and decision.verdict == {"writes": [], "summary": "ok"}
    assert seen == [[instructions(cfg, 1), "CASE PACKET"]]


def test_prefetch_allows_single_round_verdict_citing_initial_evidence():
    cfg = load_config()["arbiter"]
    tool_calls = []

    def generate(parts):
        assert any("[ev1] provenance text" in p for p in parts if isinstance(p, str))
        assert any(isinstance(p, bytes) for p in parts)
        return SimpleNamespace(text=json.dumps({
            "verdict": {"writes": [{"op": "reject_observation", "obs_id": "obs:1#0", "evidence": ["ev1", "ev2"]}],
                        "summary": "replay of earlier shot"}
        }), latency=0.2)

    initial = [Evidence("provenance text"), Evidence("frames text", [b"jpeg-bytes"])]
    decision = Arbiter(cfg, generate).decide("CASE PACKET", lambda t, a: tool_calls.append((t, a)) or Evidence(""),
                                             initial_evidence=initial)
    assert decision.calls == 1 and not tool_calls
    assert decision.evidence_ids == ["ev1", "ev2"]


def test_plan_evidence_bounds_replay_and_foul_cases_within_t_bound():
    mem = MatchMemory([])
    live_shot = mem.add_entry((1, 100.0), Event("shot", "home", ((1, 90.0), (1, 110.0))),
                              Justification("obs:live1", "observation", True))
    mem.add_justification((1, 105.0), live_shot, Justification("obs:live2", "observation", True))
    replay_shot = mem.add_entry((1, 160.0), Event("shot", "home", ((1, 80.0), (1, 165.0))),
                                Justification("obs:rep", "observation", True))
    case_id = mem.open_case((1, 165.0), [replay_shot], "replay_unlocated")
    # Later observation after t_bound must not be visible when planning at (1, 165.0).
    mem.add_justification((1, 200.0), replay_shot, Justification("obs:future", "observation", True))

    sources = {
        "obs:live1": {"candidate": {"second": 100.0, "replay": False}},
        "obs:live2": {"candidate": {"second": 102.0, "replay": False}},
        "obs:rep": {"candidate": {"second": 162.0, "replay": True}},
        "obs:future": {"candidate": {"second": 195.0, "replay": False}},
    }
    plan = plan_evidence(mem, case_id, sources, (1, 165.0))
    frame_reqs = [r for r in plan if r["tool"] == "get_frames"]
    assert any(r["tool"] == "why" and r["args"]["entry"] == replay_shot for r in plan)
    assert any(r["tool"] == "list_events" and r["args"]["end"] <= 165.0 for r in plan)
    assert len(frame_reqs) == 2
    assert all(r["frame_limit"] == 8 and 0.0 <= r["args"]["start"] < r["args"]["end"] <= 165.0 for r in frame_reqs)
    # Unsupported constraint returns nothing.
    other = mem.open_case((1, 205.0), [live_shot], "off_roster_read")
    assert plan_evidence(mem, other, sources, (1, 205.0)) == []


def test_evidence_tools_frame_limit_caps_prefetched_frames(monkeypatch):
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

    monkeypatch.setattr("cv2.VideoCapture", lambda path: Capture())
    tools = EvidenceTools.__new__(EvidenceTools)
    tools._load = lambda half: None
    tools.fps = {1: 25.0}
    tools.rows = {1: np.empty((0, 8))}
    tools.cfg = {"max_frames": 16}
    tools.match = SimpleNamespace(video_path=lambda half: "video")

    ev = tools._frames((1, 100.0), 1, 50.0, 90.0, frame_limit=8)
    assert len(ev.images) == 8 and all(f / 25.0 <= 100.0 for f in selected)
