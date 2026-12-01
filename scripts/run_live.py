"""Play a whole match live through the event loop (runtime.runner.run_live).

    python scripts/run_live.py --match "2016-09-16 - 22-00 Chelsea 1 - 2 Liverpool" [--name full]
        [--set loop.arbiter=false ...]

Needs the raw perception cache of both halves (scripts/run_perception.py). The live system is
given only the pre-match facts (Match.prematch: team names, squads with shirt numbers,
starting flags and positions, kit colours, the ends each team defends); memory, windows and
cases are written to outputs/live/<match>/<name>/ for scripts/run_qa.py. API calls are cached
(cache/api/), so a re-run with the same config replays in minutes.

--set changes a setting of configs/default.yaml for this run (an ablation turns a loop switch
off, DESIGN.md §7); it is recorded in run.json, and the scripts reading the run apply it too.
"""

from __future__ import annotations

import argparse
import json
import math
import time

from matchlive.common.api import APIClient
from matchlive.common.config import load_config
from matchlive.common.match import Match
from matchlive.runtime.runner import run_live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--until", nargs=2, type=float, metavar=("HALF", "SECOND"),
                    help="stop at this match time, e.g. --until 1 60 for a small trial")
    ap.add_argument("--cache-only", action="store_true", help="stop on a cache miss without connecting")
    ap.add_argument("--inspect-first-request", action="store_true",
                    help="save the first actual event-analyzer input and stop without a model call")
    ap.add_argument("--name", default="full", help="run name (e.g. an ablation)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a config setting, e.g. loop.arbiter=false (repeatable)")
    args = ap.parse_args()

    if args.until and (args.until[0] not in (1, 2) or not math.isfinite(args.until[1]) or args.until[1] < 0):
        ap.error("--until requires half 1 or 2 and a finite nonnegative second")
    until = (int(args.until[0]), args.until[1]) if args.until else None
    config = load_config(args.config, overrides=args.set)
    match = Match(config, args.match)
    out_dir = config["paths"]["outputs"] / "live" / args.match / args.name
    if not out_dir.resolve().is_relative_to(config["paths"]["outputs"].resolve()):
        raise ValueError("live output resolves outside configured outputs; use an isolated output root")
    out_dir.mkdir(parents=True, exist_ok=False)
    run = {"set": args.set, "loop": config["loop"], "model": config["api"]["model"],
           "until": until, "cache_only": args.cache_only, "status": "running"}
    # Written first, so the QA can read a run's settings while it is still playing.
    (out_dir / "run.json").write_text(json.dumps(run, indent=1))
    t0 = time.time()
    class RequestCaptured(BaseException):
        pass

    class CaptureClient:
        def generate(self, parts, **kwargs):
            folder = out_dir / "event_request"
            folder.mkdir()
            request, n = [], 0
            for part in parts:
                if isinstance(part, str):
                    request.append({"text": part})
                else:
                    name = f"frame_{n:03d}.jpg"
                    (folder / name).write_bytes(part)
                    request.append({"image": name})
                    n += 1
            (folder / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            raise RequestCaptured()

    api = dict(config["api"])
    if args.cache_only:
        api["endpoint"] = str(out_dir / "no-endpoint.yaml")
    client = CaptureClient() if args.inspect_first_request else APIClient(api, config["paths"]["cache"])
    try:
        mem = run_live(config, match, out_dir, client, until=until)
        run["status"] = "completed" if until is None else "partial_completed"
    except RequestCaptured:
        run["status"], run["external_requests"] = "first_request_prepared", 0
        print(out_dir / "event_request/request.json")
        return
    except BaseException as e:
        run["status"], run["error_type"] = "failed", type(e).__name__
        raise
    finally:
        (out_dir / "run.json").write_text(json.dumps(run | {"wall_s": time.time() - t0}, indent=1))

    print(out_dir)
    print(f"wall {time.time() - t0:.0f} s; score in memory at stop time {mem.at(until or (3, 0.0)).score}")
    print(f"summary: python scripts/eval_live.py --match \"{args.match}\" --run {args.name}")


if __name__ == "__main__":
    main()
