"""commentary.perception_mode=assisted allows visual naming while still blocking track IDs."""

import json
from types import SimpleNamespace

import pytest

from matchlive.app.commentary import ASSISTED_PERCEPTION_RULE, Commentator
from matchlive.common.config import load_config

PLAYERS = [
    {"hash": "p1", "short_name": "Willian", "long_name": "Willian Borges", "team_side": "home",
     "starting": True, "position": "wing"},
    {"hash": "p2", "short_name": "Hazard", "long_name": "Eden Hazard", "team_side": "home",
     "starting": True, "position": "wing"},
]


def _run_commentator(mode: str):
    cfg = dict(load_config()["commentary"], perception_mode=mode)
    seen = []

    def generate(parts):
        seen.append(parts[0])
        reply = {"script": [
            {"frame": 1, "say": "Willian drives inside.", "energy": "lively", "material": None, "fact": None},
            {"frame": 2, "say": "Hazard strikes from the edge!", "energy": "excited", "material": None, "fact": None},
            {"frame": 3, "say": "P3 clears it away.", "energy": "lively", "material": None, "fact": None},
        ]}
        return SimpleNamespace(text=json.dumps(reply), latency=0.1, call_id="c1")

    frames = SimpleNamespace(
        text="P1: Chelsea (home), #22 Willian\nBall at a player's feet: 1:P1",
        images=[b"img1", b"img2", b"img3"],
        seconds=[10.0, 10.5, 11.0],
    )
    phrases, _, _ = Commentator(cfg, generate, PLAYERS, {}, "Chelsea: Willian, Hazard").script(
        1, [], frames, "1H 00:10.0, 0-0", [], [], {}
    )
    return [p.text for p in phrases], seen[0]


def test_strict_mode_is_default_and_drops_unlabelled_names_and_track_ids():
    assert load_config()["commentary"]["perception_mode"] == "strict"
    kept, prompt = _run_commentator("strict")
    assert ASSISTED_PERCEPTION_RULE not in prompt
    assert "Name a player only when the text with the pictures identifies him" in prompt
    assert kept == ["Willian drives inside."]


def test_assisted_mode_keeps_visual_name_but_still_drops_track_ids():
    kept, prompt = _run_commentator("assisted")
    assert ASSISTED_PERCEPTION_RULE in prompt
    assert "Name a player only when the text with the pictures identifies him" not in prompt
    assert kept == ["Willian drives inside.", "Hazard strikes from the edge!"]


def test_invalid_perception_mode_raises():
    with pytest.raises(ValueError):
        _run_commentator("freeform")
