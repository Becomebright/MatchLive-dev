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


def test_plan_evidence_bounds_foul_cases_within_t_bound():
    mem = MatchMemory([])
    foul = mem.add_entry((1, 110.0), Event("foul", "away", ((1, 90.0), (1, 110.0))),
                         Justification("obs:live1", "observation", False))
    case_id = mem.open_case((1, 130.0), [foul], "restart_after_foul")
    # Later observation after t_bound must not be visible when planning at (1, 130.0).
    mem.add_justification((1, 200.0), foul, Justification("obs:future", "observation", True))

    sources = {
        "obs:live1": {"candidate": {"second": 100.0, "replay": False}},
        "obs:future": {"candidate": {"second": 125.0, "replay": False}},
    }
    plan = plan_evidence(mem, case_id, sources, (1, 130.0))
    frame_reqs = [r for r in plan if r["tool"] == "get_frames"]
    assert any(r["tool"] == "why" and r["args"]["entry"] == foul for r in plan)
    assert any(r["tool"] == "list_events" and r["args"]["end"] <= 130.0 for r in plan)
    # Around the sighting, and the restart that should follow it, cut at the case's opening (the
    # later restart span lies wholly after it).
    assert [(r["args"]["start"], r["args"]["end"]) for r in frame_reqs] == [(94.0, 107.0), (107.0, 130.0)]
    assert all(r["frame_limit"] == 8 for r in frame_reqs)
    # Unsupported constraint returns nothing.
    other = mem.open_case((1, 205.0), [foul], "off_roster_read")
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
    tools.match = SimpleNamespace(name="match", video_path=lambda half: "video")

    ev = tools._frames((1, 100.0), 1, 50.0, 90.0, frame_limit=8)
    assert len(ev.images) == 8 and all(f / 25.0 <= 100.0 for f in selected)
