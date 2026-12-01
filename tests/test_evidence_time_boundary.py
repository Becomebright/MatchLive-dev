"""25fps frame selection must not round a bounded timestamp into the future."""

from types import SimpleNamespace

import numpy as np

from matchlive.runtime.evidence import EvidenceTools
from matchlive.runtime.qa_tools import QATools


class Capture:
    def __init__(self, selected):
        self.selected = selected

    def get(self, key):
        return 25.0

    def set(self, key, value):
        self.selected.append(value)

    def read(self):
        return True, np.zeros((80, 120, 3), dtype=np.uint8)

    def release(self):
        pass


def test_qa_half_frame_timestamp_uses_earlier_source_frame(monkeypatch):
    selected = []
    monkeypatch.setattr("cv2.VideoCapture", lambda path: Capture(selected))
    tools = QATools.__new__(QATools)
    tools.match = SimpleNamespace(video_path=lambda half: "video")
    tools._read(1, [1.5])
    assert selected == [37]  # round(37.5) would expose frame 38 at 1.52s.


def test_arbiter_last_requested_frame_stays_before_case_opening(monkeypatch):
    selected = []
    monkeypatch.setattr("cv2.VideoCapture", lambda path: Capture(selected))
    tools = EvidenceTools.__new__(EvidenceTools)
    tools._load = lambda half: None
    tools.fps = {1: 25.0}
    tools.rows = {1: np.empty((0, 8))}
    tools.cfg = {"max_frames": 4}
    tools.match = SimpleNamespace(video_path=lambda half: "video")
    result = tools._frames((1, 1.5), 1, 0, 99)
    assert result.images and selected[-1] == 37
    assert all(f / 25 <= 1.5 for f in selected)
