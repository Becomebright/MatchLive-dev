"""The API cache replays on any machine, and a local server's passing trouble never retires it.

An image the models are shown is keyed by what it shows (common.api.Image: video, frame, what is
drawn on it, size, quality), not by its JPEG bytes, which differ between OpenCV / libjpeg builds.
No call here reaches the network: the SDK call is replaced by a scripted answer.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from matchlive.common.api import APIClient, Image, _out_of_quota
from matchlive.common.types import Track
from matchlive.events.analyzer import labelled_frames
from matchlive.perception.visualization import to_jpeg

FRAME = {"video": "match/half1", "frame": 1234, "ids": [["P1", [10.0, 20.0, 30.0, 60.0]]]}


def client(tmp_path):
    """An APIClient whose SDK call answers "ok" and counts the calls made."""
    c = APIClient({"model": "m", "cache": "api", "endpoint": "no-such-endpoints.yaml"}, tmp_path)
    c.made = 0

    def call(fn):
        c.made += 1
        return (SimpleNamespace(model="m", usage=None), "ok"), 1.0, SimpleNamespace(base_url="http://test")

    c._call = call
    return c


def test_the_same_picture_encoded_differently_hits_the_same_cache_entry(tmp_path):
    c = client(tmp_path)
    first = c.generate(["Frame 1", Image(b"jpeg bytes from one libjpeg", FRAME)])
    again = c.generate(["Frame 1", Image(b"other bytes from another build", FRAME)])
    assert again.cached and again.call_id == first.call_id and c.made == 1


@pytest.mark.parametrize("change", [{"frame": 1235}, {"video": "match/half2"},
                                    {"ids": [["P1", [11.0, 20.0, 30.0, 60.0]]]}, {"ids": [["P2", [10.0, 20.0, 30.0, 60.0]]]},
                                    {"overlay": [[[10.0, 20.0, 30.0, 60.0], "player", 3, [255, 0, 0], ["7", "Hazard"]]]}])
def test_a_different_frame_or_drawing_is_a_different_request(tmp_path, change):
    c = client(tmp_path)
    a = c.generate(["Frame 1", Image(b"same bytes", FRAME)])
    b = c.generate(["Frame 1", Image(b"same bytes", {**FRAME, **change})])
    assert not b.cached and a.call_id != b.call_id and c.made == 2


def test_size_and_quality_are_part_of_the_key():
    image = np.full((90, 160, 3), 128, np.uint8)
    base = to_jpeg(image, FRAME)
    assert to_jpeg(image, FRAME).key == base.key
    assert to_jpeg(image, FRAME, quality=85).key != base.key
    assert to_jpeg(image, FRAME, size=(480, 270)).key != base.key
    assert not isinstance(to_jpeg(image, None), Image)          # no key: the bytes are the key


def test_pictures_without_a_logical_key_are_keyed_by_their_bytes(tmp_path):
    c = client(tmp_path)
    a = c.generate(["Frame 1", b"one"])
    b = c.generate(["Frame 1", b"two"])
    assert a.call_id != b.call_id and c.made == 2
    assert c.generate(["Frame 1", b"one"]).cached


def test_an_answer_cached_under_the_jpeg_bytes_is_found_and_refiled(tmp_path):
    c = client(tmp_path)
    old = c.generate(["Frame 1", b"bytes as encoded here"])                   # cached before logical keys
    new = c.generate(["Frame 1", Image(b"bytes as encoded here", FRAME)])
    assert new.cached and new.text == old.text and c.made == 1
    assert new.call_id != old.call_id and (tmp_path / "api" / f"{new.call_id}.json").exists()
    # From then on the logical key finds it whatever the bytes.
    assert c.generate(["Frame 1", Image(b"another build's bytes", FRAME)]).cached


def test_analyzer_frames_carry_their_frame_and_labels():
    track = Track(3, "player", 7, (100.0, 50.0, 40.0, 90.0), 1.0, team="home")
    perceived = {s: ([track], None, [None], 3) for s in (1.0, 1.5)}
    prematch = {"players": [], "teams": {"home": "H", "away": "A"},
                "jersey_colors": {"home": ["blue", "#0000ff"], "away": ["red", "#ff0000"]}}
    image = np.zeros((72, 128, 3), np.uint8)
    source = {"video": "match/half1", "fps": 25.0}

    def key(seconds, overlay=False, src=source, tracks=None):
        frames = [(s, image) for s in seconds]
        p = perceived if tracks is None else {s: (tracks, None, [None] * len(tracks), 3) for s in seconds}
        _, parts, _ = labelled_frames(frames, p, prematch, overlay, src)
        return [x.key for x in parts if isinstance(x, Image)]

    assert key([1.0]) == key([1.0])
    assert key([1.0]) != key([1.5])                                          # another frame
    assert key([1.0]) != key([1.0], overlay=True)                           # overlay_full draws more
    assert key([1.0]) != key([1.0], tracks=[track, Track(3, "player", 8, (0.0, 0.0, 9.0, 9.0), 1.0)])
    assert key([1.0]) != key([1.0], src={"video": "match/half2", "fps": 25.0})
    # 1.5 s at 25 fps is frame 37 (floor), the same frame as 1.49 s.
    assert key([1.5]) == key([1.49], tracks=[track])
    _, parts, _ = labelled_frames([(1.0, image)], perceived, prematch, False)
    assert not isinstance(parts[1], Image)                                   # no source: keyed by bytes


# ---- quota ----

class Refused(Exception):
    def __init__(self, text, status_code=None):
        super().__init__(text)
        self.status_code = status_code


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "10.0.3.7", "192.168.1.20"])
def test_a_local_servers_resource_errors_are_not_out_of_quota(host):
    for text in ("Insufficient KV cache blocks to schedule the request", "CUDA out of memory",
                 "insufficient resources, try again", "quota of running requests exceeded"):
        assert not _out_of_quota(Refused(text, 503), host)
    assert _out_of_quota(Refused("invalid api key", 401), host)             # a wrong key stays wrong


def test_only_billing_errors_retire_a_remote_endpoint():
    host = "api.example.com"
    assert not _out_of_quota(Refused("insufficient KV cache blocks", 503), host)
    assert not _out_of_quota(Refused("Service overloaded", 529), host)
    assert _out_of_quota(Refused("You exceeded your current quota (insufficient_quota)", 429), host)
    assert _out_of_quota(Refused("Insufficient balance", 400), host)
    assert _out_of_quota(Refused("账户余额不足", 400), host)
    assert _out_of_quota(Refused("forbidden", 403), host)


def test_a_local_vllm_with_its_kv_cache_full_stays_in_use(tmp_path):
    c = APIClient({"model": "m", "cache": "api", "endpoint": "-", "max_attempts": 3, "max_backoff": 0}, tmp_path)
    local = SimpleNamespace(base_url=SimpleNamespace(host="127.0.0.1"))
    c._clients = [local]
    attempts = []

    def call(sdk):
        attempts.append(sdk)
        if len(attempts) < 3:
            raise Refused("Insufficient KV cache blocks", 500)
        return "answer"

    assert c._call(call)[0] == "answer" and len(attempts) == 3 and not c._out


def test_insufficient_funds_retires_a_remote_endpoint_but_not_a_local_one():
    for text in ("Insufficient funds", "insufficient_funds: top up your account", "insufficient_quota",
                 "insufficient_balance", "Insufficient credits remaining"):
        assert _out_of_quota(Refused(text, 400), "api.example.com")
        assert not _out_of_quota(Refused(text, 400), "127.0.0.1")
    # "insufficient" alone is no billing word: a remote server's own resources run short too.
    assert not _out_of_quota(Refused("insufficient KV cache blocks", 503), "api.example.com")
    assert not _out_of_quota(Refused("insufficient KV cache blocks", 503), "localhost")
