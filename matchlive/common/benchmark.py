"""Read legacy JSONL and v2 half-based QA into the runtime's (half, second) time key.

Reference answers stay in the returned records for scoring, never in question_text.
The dataset namespace, half ID and question ID together identify a v2 sample.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable


def load_questions(path: Path, match_key: str, *, dataset_id: str | None = None,
                   match_time: Callable | None = None) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        candidates = [p for p in path.glob("*.jsonl") if p.stem.endswith(match_key)]
        if len(candidates) != 1:
            raise ValueError(f"expected one benchmark file for {match_key!r}, found {len(candidates)}")
        path = candidates[0]
    namespace = dataset_id or path.stem
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if data.get("task") != "streaming_vqa" or str(data.get("version")) != "2.0":
            raise ValueError("expected a version 2.0 streaming_vqa dataset")
        groups = [g for g in data["data"] if g["metadata"]["match_key"] == match_key]
        if not groups:
            raise ValueError(f"no v2 match_key {match_key!r}; select it with --benchmark-match")
        rows = []
        for group in groups:
            half = group["metadata"]["half"]
            for q in group["streaming_vqa"]:
                ids = [o["id"] for o in q["options"]]
                if not 2 <= len(ids) <= 26 or len(ids) != len(set(ids)):
                    raise ValueError(f"invalid options in {group['id']}/{q['id']}")
                answer = q.get("correct_option_id")
                if answer is not None and answer not in ids:
                    raise ValueError(f"invalid reference answer in {group['id']}/{q['id']}")
                rows.append({
                    "line": len(rows), "sample_id": [namespace, group["id"], q["id"]],
                    "half": half, "second": q["position_ms"] / 1000,
                    "question": q["question"],
                    "options": [f"{chr(65 + i)}. {o['text']}" for i, o in enumerate(q["options"])],
                    "correct_choice": chr(65 + ids.index(answer)) if answer is not None else None,
                    "category": q["metadata"]["category"],
                    "subcategory": q["metadata"]["subcategory"],
                    "game_time": q["metadata"]["game_time"],
                })
    else:
        if match_time is None:
            raise ValueError("legacy benchmark timestamps require the match's offset mapping")
        rows = []
        for i, line in enumerate(path.read_text().splitlines()):
            if not line.strip():
                continue
            q = json.loads(line)
            if "question" not in q or q.get("match_key", match_key) != match_key:
                continue
            half, second = match_time(q["timestamp"])
            rows.append({**q, "line": i, "sample_id": [namespace, match_key, str(i)],
                         "half": half, "second": second})
    if not rows:
        raise ValueError("benchmark selection contains no questions")
    seen = set()
    for q in rows:
        if q["half"] not in (1, 2) or not math.isfinite(q["second"]) or q["second"] < 0:
            raise ValueError(f"invalid question time for {q['sample_id']}")
        key = tuple(q["sample_id"])
        if key in seen:
            raise ValueError(f"duplicate sample ID: {key}")
        seen.add(key)
    return rows
