"""Multi-object tracking metrics on the SoccerNet-Tracking test set.

Runs our perception front end — RF-DETR detections, shot-cut resets, and BoT-SORT or
ByteTrack — over every SoccerNet-Tracking test sequence and scores against the complete
official MOT ground truth (HOTA / DetA / AssA / MOTA / IDF1):
  default:     the live pipeline's player + goalkeeper tracker (referees and ball dropped).
  --all-roles: retains all four detector classes: player, goalkeeper and referee share one
               tracker, while the ball uses a separate tracker with identical parameters.
               Output MOT IDs are assigned per (branch, shot_id, track_id) so the two
               trackers never collide. Production VQA/commentary tracking is unchanged.

Raw detector candidates (score > 0.01) are cached per sequence under
outputs/soccernet_tracking_eval/<detector model stem>_raw/<sequence>.npz so tracking
options can be re-evaluated without re-running the detector.

    python scripts/eval_tracking_soccernet.py --algorithm botsort --all-roles
    python scripts/eval_tracking_soccernet.py --algorithm botsort --dataset /path/to/test --name people_only
"""

from __future__ import annotations

import argparse
import configparser
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from matchlive.common.config import REPO_ROOT, load_config
from matchlive.perception.detection import ALL_CLASS_ID_TO_ROLE, CLASS_ID_TO_ROLE, RFDETRDetector, to_detections
from matchlive.perception.shots import ShotDetector
from matchlive.perception.tracking import PlayerTracker

DEFAULT_DATASET = REPO_ROOT / "dataset/SoccerNetTracking/test"


def write_ground_truth(seq_dir: Path, gt_dir: Path) -> int:
    """Copy a sequence's official MOT gt.txt with class column -1 mapped to 1.

    SoccerNet-Tracking stores class -1 for every annotated object (players, goalkeepers,
    referees, ball, other). `trackers.eval.evaluate_mot_sequences` scores class 1 rows, so
    normalizing class -1 -> 1 matches official TrackEval (DO_PREPROC=False) on every box
    without modifying the source dataset.
    """
    src = seq_dir / "gt" / "gt.txt"
    out_lines: list[str] = []
    for raw in src.read_text().splitlines():
        if not raw.strip():
            continue
        cols = [c.strip() for c in raw.split(",")]
        if len(cols) < 8:
            raise ValueError(f"Expected >= 8 MOT columns in {src}: {raw!r}")
        if int(float(cols[6])) != 1:
            raise ValueError(f"Unexpected consider flag in {src}: {raw!r}")
        if int(float(cols[7])) == -1:
            cols[7] = "1"
        out_lines.append(",".join(cols))
    gt_dir.mkdir(parents=True, exist_ok=True)
    (gt_dir / f"{seq_dir.name}.txt").write_text("\n".join(out_lines) + "\n")
    return len(out_lines)


def _sequence_images(seq_dir: Path) -> tuple[float, list[Path]]:
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    info = ini["Sequence"]
    fps = float(info["frameRate"])
    expected = int(info["seqLength"])
    images = sorted((seq_dir / info.get("imDir", "img1")).glob("*" + info.get("imExt", ".jpg")))
    if len(images) != expected:
        raise ValueError(f"{seq_dir.name}: expected {expected} frames, found {len(images)}")
    return fps, images


def load_sequence_candidates(seq_dir: Path, images: list[Path], detector_holder: list,
                             config: dict, raw_dir: Path) -> np.ndarray:
    """Cached raw detector rows (frame_idx, l, t, w, h, score, class_id) for one sequence."""
    cache_path = raw_dir / f"{seq_dir.name}.npz"
    if cache_path.exists():
        return np.load(cache_path)["candidates"]
    if not detector_holder:
        paths = config["paths"]
        detector_holder.append(RFDETRDetector(config["perception"]["detection"], paths["checkpoints"], paths["cache"]))
    detector = detector_holder[0]
    chunks: list[np.ndarray] = []
    for idx, image_path in enumerate(images, start=1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Failed to read {image_path}")
        boxes, scores, class_ids = detector.predict_raw(frame)
        keep = scores > 0.01
        if np.any(keep):
            chunks.append(np.column_stack((
                np.full(int(keep.sum()), idx, dtype=np.float32),
                boxes[keep], scores[keep], class_ids[keep],
            )).astype(np.float32))
    raw = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 7), dtype=np.float32)
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, candidates=raw)
    return raw


def track_sequence(images: list[Path], fps: float, raw: np.ndarray, confidence: float,
                   tracking: dict, cut_threshold: float, *, all_roles: bool) -> tuple[list[str], dict]:
    """Track one sequence from cached raw candidates and return MOT prediction lines + stats."""
    role_map = ALL_CLASS_ID_TO_ROLE if all_roles else CLASS_ID_TO_ROLE
    if all_roles:
        branches = [
            ("people", PlayerTracker(tracking, fps, roles=("player", "goalkeeper", "referee"),
                                     class_id_to_role=role_map)),
            ("ball", PlayerTracker(tracking, fps, roles=("ball",), class_id_to_role=role_map)),
        ]
    else:
        branches = [("people", PlayerTracker(tracking, fps, roles=("player", "goalkeeper"),
                                             class_id_to_role=role_map))]

    rows_by_frame: dict[int, list[np.ndarray]] = defaultdict(list)
    for row in raw[raw[:, 5] > confidence]:
        rows_by_frame[int(row[0])].append(row[1:])

    shots = ShotDetector(cut_threshold)
    mot_id: dict[tuple[str, int, int], int] = {}
    role_counts: dict[str, int] = defaultdict(int)
    lines: list[str] = []
    track_seconds = 0.0

    for idx, image_path in enumerate(images, start=1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Failed to read {image_path}")
        shot_id = shots.update(frame)
        frame_rows = np.asarray(rows_by_frame[idx]).reshape(-1, 6) if rows_by_frame[idx] else np.empty((0, 6))
        detections = to_detections(frame_rows[:, :4], frame_rows[:, 4], frame_rows[:, 5],
                                   confidence, class_id_to_role=role_map)
        t0 = time.perf_counter()
        for branch, tracker in branches:
            for tr in tracker.update(detections, frame, shot_id):
                tid = mot_id.setdefault((branch, *tr.key), len(mot_id) + 1)
                l, t, w, h = tr.bbox_ltwh
                lines.append(f"{idx},{tid},{l:.2f},{t:.2f},{w:.2f},{h:.2f},{tr.score:.4f},-1,-1,-1")
                role_counts[tr.role] += 1
        track_seconds += time.perf_counter() - t0

    return lines, {
        "frames": len(images),
        "cuts": shots.shot_id,
        "tracks": len(mot_id),
        "boxes": len(lines),
        "roles": dict(role_counts),
        "track_seconds": track_seconds,
    }


def evaluate_predictions(gt_dir: Path, pred_dir: Path) -> tuple[dict[str, float], object]:
    """Evaluate MOT prediction text files against normalized SoccerNet-Tracking GT."""
    from trackers.eval import evaluate_mot_sequences
    result = evaluate_mot_sequences(gt_dir, pred_dir, metrics=["CLEAR", "HOTA", "Identity"])
    agg = result.aggregate
    metrics = {
        "HOTA": agg.HOTA.HOTA, "DetA": agg.HOTA.DetA, "AssA": agg.HOTA.AssA,
        "IDF1": agg.Identity.IDF1, "MOTA": agg.CLEAR.MOTA, "IDSW": agg.CLEAR.IDSW,
    }
    return metrics, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml", help="configuration file")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                    help="SoccerNet-Tracking split directory containing SNMOT-*/seqinfo.ini")
    ap.add_argument("--algorithm", choices=["botsort", "bytetrack"], default="botsort")
    ap.add_argument("--all-roles", action="store_true",
                    help="track player/goalkeeper/referee together and ball in a separate same-parameter tracker")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one tracker parameter of the chosen algorithm")
    ap.add_argument("--config-set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a config setting, e.g. perception.detection.model=rfdetr-2xl-1019.onnx")
    ap.add_argument("--name", help="run name (default: <algorithm>[_all_roles])")
    ap.add_argument("--eval-only", type=Path, default=None,
                    help="skip inference and evaluate an existing directory of {sequence}.txt predictions")
    args = ap.parse_args()

    config = load_config(args.config, overrides=args.config_set)
    tracking = config["perception"]["tracking"]
    tracking["algorithm"] = args.algorithm
    for item in args.set:
        key, value = item.split("=", 1)
        tracking[args.algorithm][key] = yaml.safe_load(value)

    seq_dirs = sorted(p.parent for p in args.dataset.glob("*/seqinfo.ini"))
    if not seq_dirs:
        raise FileNotFoundError(f"No SoccerNet-Tracking sequences found under {args.dataset}")

    run_name = args.name or (f"{args.algorithm}_all_roles" if args.all_roles else args.algorithm)
    out_dir = config["paths"]["outputs"] / "soccernet_tracking_eval"
    run_dir = out_dir / "tracking" / run_name
    gt_dir = out_dir / "gt"
    pred_dir = args.eval_only or (run_dir / "predictions")
    run_dir.mkdir(parents=True, exist_ok=True)

    gt_boxes = sum(write_ground_truth(seq_dir, gt_dir) for seq_dir in seq_dirs)
    summary: dict = {
        "dataset": str(args.dataset),
        "sequences": len(seq_dirs),
        "gt_boxes": gt_boxes,
        "all_roles": args.all_roles,
        "algorithm": args.algorithm,
        "params": tracking[args.algorithm],
    }

    if args.eval_only is None:
        pred_dir.mkdir(parents=True, exist_ok=True)
        model_stem = Path(config["perception"]["detection"]["model"]).stem
        raw_dir = out_dir / f"{model_stem}_raw"
        confidence = config["perception"]["detection"]["confidence"]
        cut_threshold = config["perception"]["shots"]["cut_threshold"]
        detector_holder: list = []
        total_frames = total_cuts = 0
        track_seconds = 0.0
        role_totals: dict[str, int] = defaultdict(int)

        for seq_dir in seq_dirs:
            fps, images = _sequence_images(seq_dir)
            raw = load_sequence_candidates(seq_dir, images, detector_holder, config, raw_dir)
            lines, stats = track_sequence(images, fps, raw, confidence, tracking, cut_threshold,
                                          all_roles=args.all_roles)
            (pred_dir / f"{seq_dir.name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            total_frames += stats["frames"]
            total_cuts += stats["cuts"]
            track_seconds += stats["track_seconds"]
            for role, count in stats["roles"].items():
                role_totals[role] += count
            print(f"{seq_dir.name}: {stats['cuts']} cuts, {stats['tracks']} tracks, {stats['boxes']} boxes", flush=True)

        summary.update({
            "detector": config["perception"]["detection"]["model"],
            "confidence": confidence,
            "cut_threshold": cut_threshold,
            "frames": total_frames,
            "detected_cuts": total_cuts,
            "track_ms_per_frame": 1000 * track_seconds / max(total_frames, 1),
            "predicted_by_role": dict(role_totals),
        })

    metrics, result = evaluate_predictions(gt_dir, pred_dir)
    summary["metrics"] = metrics
    result.save(run_dir / "metrics.json")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n[{run_name}] sequences={len(seq_dirs)} gt_boxes={gt_boxes} all_roles={args.all_roles}")
    print(f"HOTA {100*metrics['HOTA']:5.1f}  DetA {100*metrics['DetA']:5.1f}  AssA {100*metrics['AssA']:5.1f}  "
          f"IDF1 {100*metrics['IDF1']:5.1f}  MOTA {100*metrics['MOTA']:5.1f}  IDSW {metrics['IDSW']}")


if __name__ == "__main__":
    main()
