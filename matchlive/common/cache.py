"""Raw perception cache: one compressed .npz per (match, half, frame range).

This is the config-independent layer of DESIGN.md §2 principle 8 — everything that needs
the video pixels or a model — so identity voting and later phases recompute from it
instead of re-running the models. Arrays (row order = frame order):

  shot_id  int32   (n_frames,)       shot id of each frame
  det      float32 (N, 7)            frame, l, t, w, h, score, class_id — the detector's
                                     output (its confidence cut applied, referees dropped);
                                     the ball is selected from these at load time
  track    float32 (M, 8)            frame, shot_id, role (0 goalkeeper, 1 player),
                                     track_id, l, t, w, h
  jersey   float32 (M, 2)            each track row's jersey read, on every frame: the most
                                     likely label (jersey.label_to_number) and its probability;
                                     NaN where the box was too small to crop
  color    float32 (M, 3)            mean LAB kit colour of each track row's crop
                                     (identity.kit_color); NaN where there was no crop

`frame` is the frame index within the half. The file name carries a hash of everything
the arrays depend on (video, model files, perception parameters, inference backend, format
version), so a change to any of them writes a new file instead of reusing a stale one.

A live run's view of the sampled frames (runtime.runner.run_live: second -> tracks with
identity, ball carrier, clear number reads, shot) is saved as JSON by save_perceived(): plain
data, safe to load from anyone and readable whatever the code's class names become.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from matchlive.common.types import Track

FORMAT_VERSION = 5                      # 5: the top jersey label and its probability, not all 101
# ONNX Runtime's execution provider for each name a config lists (perception.*.providers).
PROVIDERS = {"tensorrt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
# The inference backend every cache made before the backend entered the key was made with
# (TensorRT fp16, CUDA and CPU behind it); it stays out of the key, so those caches keep their
# names. Any other backend actually in effect is in the key: a TensorRT fp16 run and a CUDA or
# CPU fp32 one never share a file, whatever the config asked for.
DEFAULT_BACKEND = {"providers": [PROVIDERS["tensorrt"], PROVIDERS["cuda"], PROVIDERS["cpu"]], "fp16": True}
ROLE_CODE = {"goalkeeper": 0, "player": 1}
ROLE_NAME = {code: role for role, code in ROLE_CODE.items()}


def _file_id(path: Path) -> list:
    # Name, size and a hash of the first and last MiB identify a video or model file without
    # hashing hundreds of MB. Unlike a modification time they survive a download to another
    # machine, so a shared cache stays valid there; re-exporting a model changes its bytes.
    size = path.stat().st_size
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        h.update(f.read(1 << 20))
    return [path.name, size, h.hexdigest()[:16]]


def available_providers() -> set[str]:
    """The execution providers ONNX Runtime can use on this machine; TensorRT only with the
    pip tensorrt wheel's libraries present, without which perception.detection.session_providers
    skips it."""
    import onnxruntime as ort
    available = set(ort.get_available_providers())
    if importlib.util.find_spec("tensorrt_libs") is None:
        available.discard(PROVIDERS["tensorrt"])
    return available


def effective_backend(section: dict[str, Any], available: set[str]) -> dict[str, Any]:
    """The backend a model's session actually gets from its config section (`providers` in order
    of preference, `fp16`) on a machine with `available` providers: the preferred ones it has
    (CPU always), and fp16 only when TensorRT is among them (CUDA and CPU run fp32).
    perception.detection.session_providers builds its sessions from this list."""
    providers = [PROVIDERS[n] for n in section["providers"] if n == "cpu" or PROVIDERS.get(n) in available]
    return {"providers": providers, "fp16": bool(section["fp16"]) and PROVIDERS["tensorrt"] in providers}


def perception_key(config: dict[str, Any], sources: list[Path], available: set[str] | None = None) -> str:
    """Hash of everything the cached arrays depend on: the input files (`sources`, e.g.
    the video), both model files, the perception parameters, the inference backend in effect on
    a machine with `available` providers (default: this one) and the format version."""
    available = available_providers() if available is None else available
    perception = config["perception"]
    ckpt = config["paths"]["checkpoints"]
    depends_on = {
        "format": FORMAT_VERSION,
        "sources": [_file_id(p) for p in sources],
        "detector": _file_id(ckpt / perception["detection"]["model"]),
        "jersey": _file_id(ckpt / perception["jersey"]["model"]),
        "confidence": perception["detection"]["confidence"],
        "shots": perception["shots"],
        "tracking": perception["tracking"],
    }
    backend = {model: effective_backend(perception[model], available) for model in ("detection", "jersey")}
    if any(b != DEFAULT_BACKEND for b in backend.values()):
        depends_on["backend"] = backend
    return hashlib.sha1(json.dumps(depends_on, sort_keys=True).encode()).hexdigest()[:10]


def cache_path(config: dict[str, Any], video: Path, match_name: str, half: int,
               start_frame: int, n_frames: int | None) -> Path:
    """The cache file for these inputs under the backend in effect on this machine. A machine
    lacking a provider the config prefers (e.g. no TensorRT) writes under a key of its own, but
    still reads a cache made where every preferred provider ran, if there is one: those are the
    results the config asks for."""
    span = "all" if n_frames is None else f"{start_frame}+{n_frames}"
    folder = config["paths"]["cache"] / "perception" / match_name
    path = folder / f"half{half}_{span}_{perception_key(config, [video])}.npz"
    if not path.exists():
        preferred = folder / f"half{half}_{span}_{perception_key(config, [video], set(PROVIDERS.values()))}.npz"
        if preferred.exists():
            return preferred
    return path


def save_perception(path: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name first so an interrupted run never leaves a file that
    # looks complete.
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=np.asarray(json.dumps(meta)), **arrays)
    tmp.replace(path)


def load_perception(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files if k != "meta"}
        meta = json.loads(str(data["meta"]))
    return arrays, meta


def iter_frames(arrays: dict[str, np.ndarray]) -> Iterator[tuple[int, list[Track], np.ndarray, np.ndarray, np.ndarray]]:
    """Decode cached arrays frame by frame, in frame order: (frame_idx, tracks, jersey,
    color, det) — the frame's Tracks (score 1.0: not cached), their jersey-read and
    colour rows, and its detection rows (l, t, w, h, score, class_id). Frames with neither
    tracks nor detections are skipped."""
    track, jersey, color, det = arrays["track"], arrays["jersey"], arrays["color"], arrays["det"]
    # Rows are written in frame order, so each frame's rows form one contiguous run.
    frames = sorted(set(track[:, 0].astype(int)) | set(det[:, 0].astype(int)))
    t_start = np.searchsorted(track[:, 0], frames, side="left")
    t_end = np.searchsorted(track[:, 0], frames, side="right")
    d_start = np.searchsorted(det[:, 0], frames, side="left")
    d_end = np.searchsorted(det[:, 0], frames, side="right")
    for f, ts, te, ds, de in zip(frames, t_start, t_end, d_start, d_end):
        tracks = [Track(int(r[1]), ROLE_NAME[int(r[2])], int(r[3]), tuple(float(v) for v in r[4:8]), 1.0)
                  for r in track[ts:te]]
        yield f, tracks, jersey[ts:te], color[ts:te], det[ds:de, 1:]


PERCEIVED_FORMAT = 1


def save_perceived(path: Path, perceived: Mapping[float, tuple[list[Track], tuple | None, list[str | None], int]]) -> None:
    """Write a live run's sampled frames of one half (second -> (tracks with identity, key of the
    ball carrier's track or None, number read clearly off each track or None, shot)) as JSON:
    one record per frame, each track as [shot_id, role, track_id, [l, t, w, h], score, team,
    player_id, identity_source]. Python floats survive JSON exactly, so load_perceived gives
    back the same frames."""
    frames = [{"second": float(s), "shot": int(shot), "carrier": None if carrier is None else [int(x) for x in carrier],
               "numbers": list(numbers),
               "tracks": [[int(t.shot_id), t.role, int(t.track_id), [float(v) for v in t.bbox_ltwh], float(t.score),
                           t.team, t.player_id, t.identity_source] for t in tracks]}
              for s, (tracks, carrier, numbers, shot) in sorted(perceived.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"format": PERCEIVED_FORMAT, "frames": frames}))
    tmp.replace(path)


def load_perceived(path: Path) -> dict[float, tuple[list[Track], tuple | None, list[str | None], int]]:
    """save_perceived's frames back, as run_live held them."""
    d = json.loads(Path(path).read_text())
    if d.get("format") != PERCEIVED_FORMAT:
        raise ValueError(f"{path}: perceived format {d.get('format')!r}, expected {PERCEIVED_FORMAT}")
    return {f["second"]: ([Track(sid, role, tid, tuple(box), score, team, pid, source)
                           for sid, role, tid, box, score, team, pid, source in f["tracks"]],
                          None if f["carrier"] is None else tuple(f["carrier"]), f["numbers"], f["shot"])
            for f in d["frames"]}
