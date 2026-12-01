"""All-role SoccerNet-Tracking evaluation keeps four classes without changing live defaults."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from matchlive.common.config import REPO_ROOT
from matchlive.perception.detection import ALL_CLASS_ID_TO_ROLE, to_detections
from matchlive.perception.tracking import PlayerTracker


class _FakeTracker:
    """Assigns local IDs 1..N per frame so two independent trackers emit overlapping track IDs."""

    def __init__(self, **kwargs):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def update(self, detections, frame=None):
        n = len(detections.xyxy)
        return SimpleNamespace(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            tracker_id=np.arange(1, n + 1, dtype=np.int32),
        )


def _install_fake_trackers(monkeypatch):
    class _Detections:
        def __init__(self, xyxy, confidence, class_id):
            self.xyxy, self.confidence, self.class_id = xyxy, confidence, class_id

        @classmethod
        def empty(cls):
            return cls(np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int32))

    monkeypatch.setitem(sys.modules, "supervision", SimpleNamespace(Detections=_Detections))
    monkeypatch.setitem(sys.modules, "trackers", SimpleNamespace(BoTSORTTracker=_FakeTracker,
                                                                 ByteTrackTracker=_FakeTracker))


def test_default_pipeline_still_drops_referee_and_ball(monkeypatch):
    _install_fake_trackers(monkeypatch)
    boxes = np.asarray([[0, 0, 10, 10], [20, 0, 10, 20], [40, 0, 10, 20], [60, 0, 10, 20]], dtype=np.float32)
    scores = np.asarray([0.9, 0.9, 0.9, 0.9], dtype=np.float32)
    classes = np.asarray([0, 1, 2, 3], dtype=np.int32)  # ball, goalkeeper, referee, player

    live_dets = to_detections(boxes, scores, classes, 0.15)
    assert [d.role for d in live_dets] == ["ball", "goalkeeper", "player"]

    tracker = PlayerTracker({"algorithm": "botsort", "botsort": {}}, frame_rate=25.0)
    tracks = tracker.update(live_dets, np.zeros((32, 32, 3), dtype=np.uint8), shot_id=0)
    assert [t.role for t in tracks] == ["goalkeeper", "player"]


def test_all_roles_dual_tracker_keeps_four_roles_with_disjoint_ids(monkeypatch, tmp_path):
    _install_fake_trackers(monkeypatch)
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import eval_tracking_soccernet as sn

    # Create two dummy frames; raw candidates include all four classes on both frames.
    import cv2
    images = []
    for idx in (1, 2):
        p = tmp_path / f"{idx:06d}.jpg"
        cv2.imwrite(str(p), np.zeros((32, 32, 3), dtype=np.uint8))
        images.append(p)
    raw = np.asarray([
        [1, 0, 0, 6, 6, 0.8, 0],     # ball
        [1, 10, 0, 10, 20, 0.9, 1],  # goalkeeper
        [1, 30, 0, 10, 20, 0.85, 2], # referee
        [1, 50, 0, 10, 20, 0.95, 3], # player
        [2, 1, 0, 6, 6, 0.8, 0],
        [2, 11, 0, 10, 20, 0.9, 1],
        [2, 31, 0, 10, 20, 0.85, 2],
        [2, 51, 0, 10, 20, 0.95, 3],
    ], dtype=np.float32)

    all_dets = to_detections(raw[:4, 1:5], raw[:4, 5], raw[:4, 6], 0.15, class_id_to_role=ALL_CLASS_ID_TO_ROLE)
    assert [d.role for d in all_dets] == ["ball", "goalkeeper", "referee", "player"]

    lines, stats = sn.track_sequence(images, 25.0, raw, 0.15, {"algorithm": "botsort", "botsort": {}},
                                     cut_threshold=0.3, all_roles=True)
    assert stats["roles"] == {"ball": 2, "goalkeeper": 2, "referee": 2, "player": 2}
    # Both branches emit local track_id=1 on frame 1; unified MOT IDs must still be 4 unique IDs per frame.
    frame1_ids = [int(line.split(",")[1]) for line in lines if line.startswith("1,")]
    assert len(frame1_ids) == 4 and len(set(frame1_ids)) == 4


def test_soccernet_gt_normalization_maps_class_minus_one_to_one(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import eval_tracking_soccernet as sn

    seq_dir = tmp_path / "SNMOT-116"
    (seq_dir / "gt").mkdir(parents=True)
    (seq_dir / "gt" / "gt.txt").write_text("1,1,10,20,30,40,1,-1,-1,-1\n1,2,50,60,10,10,1,-1,-1,-1\n")
    gt_out = tmp_path / "gt_norm"
    count = sn.write_ground_truth(seq_dir, gt_out)
    assert count == 2
    assert (gt_out / "SNMOT-116.txt").read_text().splitlines() == [
        "1,1,10,20,30,40,1,1,-1,-1",
        "1,2,50,60,10,10,1,1,-1,-1",
    ]
