"""Perception results are stored safely and keyed by everything they depend on.

- The raw perception cache's name changes with the inference backend in effect (the execution
  providers the machine actually has, fp16 only under TensorRT), so a TensorRT fp16 cache is
  never written by a CUDA or CPU fp32 run; the backend every existing cache was made with keeps
  its old names.
- A live run's view of the sampled frames is JSON (common.cache.save_perceived), never pickle,
  and reads back exactly as it was held.
- A time maps to a frame by floor everywhere (common.match.frame_index).
"""

import copy
import json

import pytest

import matchlive.common.cache as cache
from matchlive.common.cache import load_perceived, perception_key, save_perceived
from matchlive.common.config import load_config
from matchlive.common.match import frame_index
from matchlive.common.types import Track

CONFIG = load_config()


ALL = {"TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"}
NO_TENSORRT = {"CUDAExecutionProvider", "CPUExecutionProvider"}
CPU_ONLY = {"CPUExecutionProvider"}


@pytest.fixture
def key(monkeypatch, tmp_path):
    # The files' own identities are not what is tested: give every file a fixed one.
    monkeypatch.setattr(cache, "_file_id", lambda path: [path.name])

    def key(available=ALL, **changes):
        config = copy.deepcopy(CONFIG)
        for dotted, value in changes.items():
            model, field = dotted.split("__")
            config["perception"][model][field] = value
        monkeypatch.setattr(cache, "available_providers", lambda: set(available))
        return perception_key(config, [tmp_path / "half1.mkv"])
    return key


def test_the_backend_in_effect_is_part_of_the_perception_key(key):
    # Where TensorRT runs, the default config keeps the key every existing cache was made under
    # (the backend stays out of it), whatever else the machine offers.
    legacy = key()
    assert key(ALL | {"ROCMExecutionProvider"}) == legacy
    assert key(detection__providers=["tensorrt", "cuda", "cpu"], jersey__fp16=True) == legacy
    # The same config on a machine without TensorRT runs CUDA or CPU, in fp32: another key each.
    assert len({legacy, key(NO_TENSORRT), key(CPU_ONLY)}) == 3
    # fp16 means nothing without TensorRT, so it does not split the CUDA fallback's key.
    assert key(NO_TENSORRT, detection__fp16=False, jersey__fp16=False) == key(NO_TENSORRT)
    # Asking for another backend where TensorRT runs is another key too.
    variants = [key(detection__providers=["cuda", "cpu"]), key(detection__providers=["cpu"]),
                key(detection__fp16=False), key(jersey__providers=["cpu"]), key(jersey__fp16=False)]
    assert legacy not in variants and len(set(variants)) == len(variants)
    # A CUDA run is a CUDA run, whether TensorRT was missing or not asked for.
    assert key(NO_TENSORRT) == key(detection__providers=["cuda", "cpu"], jersey__providers=["cuda", "cpu"])


def test_session_providers_follow_the_same_resolution(monkeypatch, tmp_path):
    from matchlive.perception import detection
    monkeypatch.setattr(detection, "available_providers", lambda: NO_TENSORRT)
    monkeypatch.setattr(detection.ort, "preload_dlls", lambda: None)
    section = copy.deepcopy(CONFIG["perception"]["detection"])
    assert detection.session_providers(section, tmp_path / "m.onnx", tmp_path) == ["CUDAExecutionProvider",
                                                                                   "CPUExecutionProvider"]
    assert cache.effective_backend(section, NO_TENSORRT) == {"providers": ["CUDAExecutionProvider",
                                                                          "CPUExecutionProvider"], "fp16": False}


def test_a_machine_without_tensorrt_reads_but_never_writes_the_tensorrt_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_file_id", lambda path: [path.name])
    config = copy.deepcopy(CONFIG)
    config["paths"]["cache"] = tmp_path
    video = tmp_path / "half1.mkv"

    def path(available):
        monkeypatch.setattr(cache, "available_providers", lambda: set(available))
        return cache.cache_path(config, video, "m", 1, 0, None)

    made_with_tensorrt, own = path(ALL), path(NO_TENSORRT)
    assert own != made_with_tensorrt                      # what it makes goes under its own name
    made_with_tensorrt.parent.mkdir(parents=True)
    made_with_tensorrt.touch()
    assert path(NO_TENSORRT) == made_with_tensorrt        # the results the config asks for are read
    own.touch()
    assert path(NO_TENSORRT) == own                       # its own, once it has made them


def test_a_time_is_the_frame_at_or_before_it():
    assert frame_index(1.5, 25) == 37 and frame_index(1.52, 25) == 38 and frame_index(1.539, 25) == 38
    assert frame_index(0.0, 25) == 0 and frame_index(-0.3, 25) == 0
    assert frame_index(10.0, 29.97) == 299


def perceived():
    full = Track(5, "player", 7, (44.6875, 234.931640625, 126.71875, 227.63671875), 1.0, team="home",
                 player_id="abc123", identity_source="entry")
    keeper = Track(5, "goalkeeper", 2, (0.1 + 0.2, 1 / 3, 1e-7, 1234.5678901234567), 0.87654321, team="away",
                   identity_source="vote")
    bare = Track(6, "player", 0, (1.0, 2.0, 3.0, 4.0), 1.0)
    return {0.0: ([], None, [], 0),                                 # a close-up: nothing tracked
            0.5: ([full, keeper], (5, 7), ["10", None], 5),
            1.0: ([bare], None, [None], 6),
            2700.5: ([keeper, bare, full], (6, 0), [None, "1", "10"], 6)}


def test_perceived_frames_read_back_exactly(tmp_path):
    path = tmp_path / "perceived_half1.json"
    save_perceived(path, perceived())
    assert load_perceived(path) == perceived()
    loaded = load_perceived(path)
    assert isinstance(loaded[0.5][1], tuple) and isinstance(loaded[0.5][0][0].bbox_ltwh, tuple)
    # Plain JSON: nothing in it builds an object when read.
    d = json.loads(path.read_text())
    assert d["format"] == 1 and len(d["frames"]) == 4
    assert not list(tmp_path.glob("*.tmp.json"))


def test_an_empty_half_and_an_unknown_format(tmp_path):
    path = tmp_path / "perceived_half2.json"
    save_perceived(path, {})
    assert load_perceived(path) == {}
    path.write_text(json.dumps({"format": 99, "frames": []}))
    with pytest.raises(ValueError):
        load_perceived(path)
